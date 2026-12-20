"""Language identification component backed by Whisper (faster-whisper).

Model loading is kept strictly separate from prediction so weights are loaded
once at startup and reused across requests. Initialization and inference failures
are handled gracefully so the API never crashes on model errors.

Score semantics & threshold selection:
    Whisper language detection returns a probability distribution over language
    tokens for the first 30 seconds of 16 kHz audio. The top probability is an
    uncalibrated language score in `[0.0, 1.0]`.

    Clean single-language speech typically scores well above 0.45, whereas short,
    ambiguous (code-switched or closely related languages), or noisy speech
    disperses probability mass across multiple candidates. Accordingly:
      - `min_confidence` defaults to `0.45` (`LANGUAGE_MIN_CONFIDENCE`): rejects
        uncertain predictions to `"unknown"` even when audio quality is `"good"`.
      - `min_margin` defaults to `0.05` (`LANGUAGE_MIN_MARGIN`): rejects narrow
        top-1 vs top-2 ties (ambiguous predictions) to `"unknown"`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import re
import threading
from typing import Any

import numpy as np

from app.audio import AudioData, TARGET_SR, normalize_waveform

logger = logging.getLogger(__name__)

DEFAULT_LANGUAGE_MODEL_SOURCE = "small"
DEFAULT_LANGUAGE_DEVICE = "cpu"
DEFAULT_LANGUAGE_COMPUTE_TYPE = "int8"
DEFAULT_MIN_CONFIDENCE = 0.45
DEFAULT_MIN_MARGIN = 0.05
WHISPER_LID_MAX_SAMPLES = TARGET_SR * 30
_ALLOWED_WHISPER_SIZES = frozenset(
    {
        "tiny",
        "tiny.en",
        "base",
        "base.en",
        "small",
        "small.en",
        "medium",
        "medium.en",
        "large",
        "large-v1",
        "large-v2",
        "large-v3",
        "distil-small.en",
        "distil-medium.en",
        "distil-large-v2",
        "distil-large-v3",
    }
)

_ISO_CODE_RE = re.compile(r"^[a-z]{2,3}$")
_CANONICAL_ISO_ALIASES: dict[str, str] = {
    "iw": "he",  # Legacy code for Hebrew -> ISO 639-1 'he'
    "jw": "jv",  # Whisper / legacy code for Javanese -> ISO 639-1 'jv'
}


def _default_savedir() -> str:
    explicit = os.getenv("WHISPER_CACHE_DIR", "").strip()
    if explicit:
        return explicit
    hf_home = os.getenv("HF_HOME", ".cache/huggingface")
    return str(Path(hf_home) / "whisper")


def _default_compute_type() -> str:
    return os.getenv("LANGUAGE_COMPUTE_TYPE", DEFAULT_LANGUAGE_COMPUTE_TYPE).strip() or DEFAULT_LANGUAGE_COMPUTE_TYPE


def _parse_supported_codes(raw: str | None) -> frozenset[str] | None:
    if not raw or not raw.strip():
        return None
    codes = frozenset(
        _CANONICAL_ISO_ALIASES.get(part.strip().lower(), part.strip().lower())
        for part in raw.split(",")
        if part.strip()
    )
    return codes or None


def _resolve_model_source(raw: str | None) -> str:
    source = (raw or DEFAULT_LANGUAGE_MODEL_SOURCE).strip() or DEFAULT_LANGUAGE_MODEL_SOURCE
    if source in _ALLOWED_WHISPER_SIZES:
        return source
    if Path(source).exists():
        return source
    logger.warning(
        "Unsupported LANGUAGE_MODEL_SOURCE=%s; falling back to Whisper '%s'",
        source,
        DEFAULT_LANGUAGE_MODEL_SOURCE,
    )
    return DEFAULT_LANGUAGE_MODEL_SOURCE


@dataclass(frozen=True, slots=True)
class LanguageConfig:
    """Configurable thresholds and runtime options for language identification.

    Environment variables:
      - `LANGUAGE_MODEL_SOURCE`: Whisper size (`tiny`, `base`, `small`, `medium`, ...)
        or a local CTranslate2 model directory
      - `WHISPER_CACHE_DIR`: local cache directory for downloaded Whisper weights
      - `LANGUAGE_DEVICE`: faster-whisper device (`cpu` by default)
      - `LANGUAGE_COMPUTE_TYPE`: CTranslate2 compute type (`int8` by default)
      - `LANGUAGE_MIN_CONFIDENCE`: minimum language probability to accept a prediction
        (falls back to `LANGUAGE_LOW_CONFIDENCE_THRESHOLD` if set; default 0.45)
      - `LANGUAGE_MIN_MARGIN`: minimum top-1 minus top-2 margin (default 0.05)
      - `LANGUAGE_SUPPORTED_CODES`: optional comma-separated ISO allowlist
    """

    model_source: str = DEFAULT_LANGUAGE_MODEL_SOURCE
    savedir: str = field(default_factory=_default_savedir)
    device: str = DEFAULT_LANGUAGE_DEVICE
    compute_type: str = DEFAULT_LANGUAGE_COMPUTE_TYPE
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    min_margin: float = DEFAULT_MIN_MARGIN
    supported_languages: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if not (0.0 <= self.min_confidence <= 1.0):
            raise ValueError(f"min_confidence must be in [0.0, 1.0], got {self.min_confidence}")
        if not (0.0 <= self.min_margin <= 1.0):
            raise ValueError(f"min_margin must be in [0.0, 1.0], got {self.min_margin}")

    @classmethod
    def from_env(cls) -> LanguageConfig:
        min_conf_raw = os.getenv(
            "LANGUAGE_MIN_CONFIDENCE",
            os.getenv("LANGUAGE_LOW_CONFIDENCE_THRESHOLD", str(DEFAULT_MIN_CONFIDENCE)),
        )
        return cls(
            model_source=_resolve_model_source(os.getenv("LANGUAGE_MODEL_SOURCE")),
            savedir=_default_savedir(),
            device=os.getenv("LANGUAGE_DEVICE", DEFAULT_LANGUAGE_DEVICE),
            compute_type=_default_compute_type(),
            min_confidence=float(min_conf_raw),
            min_margin=float(os.getenv("LANGUAGE_MIN_MARGIN", str(DEFAULT_MIN_MARGIN))),
            supported_languages=_parse_supported_codes(os.getenv("LANGUAGE_SUPPORTED_CODES")),
        )


@dataclass(frozen=True, slots=True)
class LanguagePrediction:
    """Language identification output with unknown-gating and score diagnostics.

    - When accepted: `language` is a canonical ISO-639 code (e.g. `'en'`) and
      `confidence` is the Whisper language probability in `[min_confidence, 1.0]`.
    - When rejected (insufficient audio, invalid output, low confidence, ambiguity,
      or unsupported language): `language` is `'unknown'`, `confidence` is `0.0`,
      and `rejection_reason` explains why (while `raw_language` / `raw_confidence`
      retain any valid model output for diagnostics).
    """

    language: str
    label: str
    confidence: float
    log_score: float | None = None
    low_confidence: bool = True
    margin: float | None = None
    score_meaning: str = "whisper_language_probability"
    top_scores: dict[str, float] = field(default_factory=dict)
    raw_language: str = "unknown"
    raw_confidence: float = 0.0
    rejection_reason: str | None = None


def _parse_language_code(raw_label: str) -> str:
    """Extract and canonicalize an ISO-639 code from labels like `'en'` or `'en: English'`."""
    cleaned = raw_label.strip()
    if not cleaned:
        return "unknown"
    code = cleaned.split(":", 1)[0].strip().lower()
    code = _CANONICAL_ISO_ALIASES.get(code, code)
    if not _ISO_CODE_RE.match(code):
        return "unknown"
    return code


def _is_valid_probability(value: float) -> bool:
    return math.isfinite(value) and 0.0 <= value <= 1.0


def _compute_confidence_from_log_score(raw_log_score: float | None) -> tuple[float, float | None, bool]:
    """Convert a log-probability into `(confidence, validated_log_score, is_valid)`.

    Kept for diagnostic helpers and older tests that still convert log scores.
    Rejects `NaN`, `+/-Inf`, and impossible positive log values (> 1e-4).
    """
    if raw_log_score is None or not math.isfinite(raw_log_score) or raw_log_score > 1e-4:
        return 0.0, None, False

    prob = math.exp(min(0.0, raw_log_score))
    if not math.isfinite(prob):
        return 0.0, None, False

    clamped = max(0.0, min(1.0, prob))
    return clamped, raw_log_score, True


def _unknown_prediction(
    reason: str,
    *,
    raw_language: str = "unknown",
    raw_confidence: float = 0.0,
    log_score: float | None = None,
    margin: float | None = None,
    top_scores: dict[str, float] | None = None,
) -> LanguagePrediction:
    return LanguagePrediction(
        language="unknown",
        label="unknown",
        confidence=0.0,
        log_score=log_score,
        low_confidence=True,
        margin=margin,
        top_scores=top_scores or {},
        raw_language=raw_language,
        raw_confidence=raw_confidence,
        rejection_reason=reason,
    )


def _clip_for_whisper(waveform_16k: np.ndarray) -> np.ndarray:
    audio = np.ascontiguousarray(waveform_16k, dtype=np.float32)
    if audio.size > WHISPER_LID_MAX_SAMPLES:
        return audio[:WHISPER_LID_MAX_SAMPLES]
    return audio


def _extract_top_scores(all_language_probs: Any, top_k: int = 5) -> tuple[dict[str, float], bool]:
    """Convert Whisper `(code, probability)` pairs into top-k `{code: score}`."""
    if not all_language_probs:
        return {}, False

    best: dict[str, float] = {}
    for item in all_language_probs:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            return {}, False
        code = _parse_language_code(str(item[0]))
        try:
            prob = float(item[1])
        except (TypeError, ValueError):
            return {}, False
        if code == "unknown" or not _is_valid_probability(prob):
            return {}, False
        if code not in best or prob > best[code]:
            best[code] = prob

    ranked = sorted(best.items(), key=lambda pair: pair[1], reverse=True)[:top_k]
    scores = {code: round(prob, 6) for code, prob in ranked}
    return scores, True


class LanguageIdentifier:
    """Encapsulates Whisper language-detection loading, CPU inference, and unknown gating."""

    def __init__(
        self,
        source: str | None = None,
        savedir: str | None = None,
        device: str | None = None,
        low_confidence_threshold: float | None = None,
        min_confidence: float | None = None,
        min_margin: float | None = None,
        supported_languages: frozenset[str] | set[str] | None = None,
        config: LanguageConfig | None = None,
        compute_type: str | None = None,
    ) -> None:
        base_cfg = config or LanguageConfig.from_env()
        effective_min_conf = (
            min_confidence
            if min_confidence is not None
            else (low_confidence_threshold if low_confidence_threshold is not None else base_cfg.min_confidence)
        )
        effective_supported = (
            frozenset(c.strip().lower() for c in supported_languages if c.strip())
            if supported_languages is not None
            else base_cfg.supported_languages
        )
        self.config = LanguageConfig(
            model_source=_resolve_model_source(source or base_cfg.model_source),
            savedir=savedir or base_cfg.savedir,
            device=device or base_cfg.device,
            compute_type=compute_type or base_cfg.compute_type,
            min_confidence=effective_min_conf,
            min_margin=min_margin if min_margin is not None else base_cfg.min_margin,
            supported_languages=effective_supported,
        )
        self.source = self.config.model_source
        self.savedir = self.config.savedir
        self.device = self.config.device
        self.compute_type = self.config.compute_type
        self.low_confidence_threshold = self.config.min_confidence
        self._classifier: Any | None = None
        self._load_error: str | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._classifier is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def load(self, force: bool = False) -> bool:
        """Load the pretrained Whisper model once; returns True if ready."""
        if self._classifier is not None and not force:
            return True

        with self._lock:
            if self._classifier is not None and not force:
                return True
            if self._load_error is not None and not force:
                return False

            try:
                from faster_whisper import WhisperModel

                Path(self.savedir).mkdir(parents=True, exist_ok=True)
                model = WhisperModel(
                    self.source,
                    device=self.device,
                    compute_type=self.compute_type,
                    download_root=self.savedir,
                )
                self._classifier = model
                self._load_error = None
                logger.info(
                    "Loaded language identification model source=%s device=%s compute_type=%s min_confidence=%.2f min_margin=%.2f",
                    self.source,
                    self.device,
                    self.compute_type,
                    self.config.min_confidence,
                    self.config.min_margin,
                )
                return True
            except Exception as exc:
                self._classifier = None
                self._load_error = str(exc)
                logger.exception("Failed to initialize language identification model")
                return False

    def _run_classifier(self, waveform_16k: np.ndarray) -> LanguagePrediction:
        """Run Whisper language detection and validate scores, label, confidence, and ambiguity."""
        audio = _clip_for_whisper(waveform_16k)
        language, language_probability, all_language_probs = self._classifier.detect_language(audio=audio)

        raw_label = str(language) if language is not None else "unknown"
        lang_code = _parse_language_code(raw_label)

        try:
            raw_confidence = float(language_probability)
        except (TypeError, ValueError):
            raw_confidence = float("nan")

        score_valid = _is_valid_probability(raw_confidence)
        log_score = math.log(raw_confidence) if score_valid and raw_confidence > 0.0 else None

        top_scores, out_prob_valid = _extract_top_scores(all_language_probs)
        if score_valid and lang_code != "unknown" and lang_code not in top_scores:
            top_scores = {lang_code: round(raw_confidence, 6), **top_scores}

        if not score_valid or not out_prob_valid or lang_code == "unknown":
            logger.warning(
                "Invalid or non-finite language model output (probability=%s, label=%s)",
                language_probability,
                raw_label,
            )
            return _unknown_prediction("invalid_model_output")

        sorted_top = sorted(top_scores.values(), reverse=True)
        margin = round(sorted_top[0] - sorted_top[1], 6) if len(sorted_top) >= 2 else None

        if (
            self.config.supported_languages is not None
            and lang_code not in self.config.supported_languages
        ):
            logger.info(
                "Predicted language '%s' is outside supported allowlist; returning unknown",
                lang_code,
            )
            return _unknown_prediction(
                "unsupported_language",
                raw_language=lang_code,
                raw_confidence=raw_confidence,
                log_score=log_score,
                margin=margin,
                top_scores=top_scores,
            )

        if raw_confidence < self.config.min_confidence:
            logger.info(
                "Uncertain language prediction (candidate=%s confidence=%.4f < min_confidence=%.2f); returning unknown",
                lang_code,
                raw_confidence,
                self.config.min_confidence,
            )
            return _unknown_prediction(
                "below_confidence_threshold",
                raw_language=lang_code,
                raw_confidence=raw_confidence,
                log_score=log_score,
                margin=margin,
                top_scores=top_scores,
            )

        if margin is not None and margin < self.config.min_margin:
            logger.info(
                "Ambiguous language prediction (candidate=%s confidence=%.4f margin=%.4f < min_margin=%.2f); returning unknown",
                lang_code,
                raw_confidence,
                margin,
                self.config.min_margin,
            )
            return _unknown_prediction(
                "ambiguous_prediction",
                raw_language=lang_code,
                raw_confidence=raw_confidence,
                log_score=log_score,
                margin=margin,
                top_scores=top_scores,
            )

        return LanguagePrediction(
            language=lang_code,
            label=raw_label,
            confidence=raw_confidence,
            log_score=log_score,
            low_confidence=False,
            margin=margin,
            top_scores=top_scores,
            raw_language=lang_code,
            raw_confidence=raw_confidence,
            rejection_reason=None,
        )

    def predict(self, wave: np.ndarray, sr: int = TARGET_SR) -> LanguagePrediction:
        """Predict spoken language from a waveform, returning `'unknown'` when unreliable."""
        if self._classifier is None:
            if not self.load():
                return _unknown_prediction("model_unavailable")

        try:
            if (
                not isinstance(wave, np.ndarray)
                or wave.ndim != 1
                or wave.dtype != np.float32
                or sr != TARGET_SR
                or not np.isfinite(wave).all()
            ):
                standardized, _ = normalize_waveform(wave, orig_sr=sr, target_sr=TARGET_SR)
            else:
                standardized = wave

            if standardized.size == 0:
                return _unknown_prediction("empty_waveform")

            return self._run_classifier(standardized)
        except Exception:
            logger.exception("Language inference failed")
            return _unknown_prediction("inference_error")

    def predict_audio(self, audio_data: AudioData) -> LanguagePrediction:
        """Predict spoken language from shared `AudioData`, gating out insufficient audio."""
        if audio_data.quality == "insufficient":
            return _unknown_prediction("insufficient_audio_quality")
        return self.predict(audio_data.waveform, audio_data.sample_rate)
