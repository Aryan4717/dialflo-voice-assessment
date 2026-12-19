"""Language identification component backed by SpeechBrain VoxLingua107 ECAPA-TDNN.

Model loading is kept strictly separate from prediction so weights are loaded
once at startup and reused across requests. Initialization and inference failures
are handled gracefully so the API never crashes on model errors.

Score semantics & threshold selection:
    In `speechbrain/lang-id-voxlingua107-ecapa`, `Xvector.Classifier` ends with
    `Softmax(apply_log=True)`, so `classify_batch()` outputs log-softmax values
    (`<= 0`). Converting `score` via `exp(score)` yields an uncalibrated softmax
    posterior score in `[0.0, 1.0]` across 107 classes (uniform baseline ~0.0093).

    Clean single-language speech typically scores 0.65-0.99, whereas short,
    ambiguous (code-switched or closely related languages), or unsupported
    (outside the 107 VoxLingua107 classes) speech disperses probability mass
    across multiple candidates. Accordingly:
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
import torch

from app.audio import AudioData, TARGET_SR, normalize_waveform

logger = logging.getLogger(__name__)

DEFAULT_LANGUAGE_MODEL_SOURCE = "speechbrain/lang-id-voxlingua107-ecapa"
DEFAULT_LANGUAGE_DEVICE = "cpu"
DEFAULT_MIN_CONFIDENCE = 0.45
DEFAULT_MIN_MARGIN = 0.05
_LOG_PROB_TOLERANCE = 1e-4

_ISO_CODE_RE = re.compile(r"^[a-z]{2,3}$")
_CANONICAL_ISO_ALIASES: dict[str, str] = {
    "iw": "he",  # Legacy VoxLingua107 code for Hebrew -> ISO 639-1 'he'
    "jw": "jv",  # Legacy VoxLingua107 code for Javanese -> ISO 639-1 'jv'
}


def _default_savedir() -> str:
    base = os.getenv("SPEECHBRAIN_CACHE_DIR", ".cache/speechbrain")
    return str(Path(base) / "lang-id-voxlingua107-ecapa")


def _parse_supported_codes(raw: str | None) -> frozenset[str] | None:
    if not raw or not raw.strip():
        return None
    codes = frozenset(
        _CANONICAL_ISO_ALIASES.get(part.strip().lower(), part.strip().lower())
        for part in raw.split(",")
        if part.strip()
    )
    return codes or None


@dataclass(frozen=True, slots=True)
class LanguageConfig:
    """Configurable thresholds and runtime options for language identification.

    Environment variables:
      - `LANGUAGE_MODEL_SOURCE`: Hugging Face repo or local path
      - `SPEECHBRAIN_CACHE_DIR`: local cache directory for model artifacts
      - `LANGUAGE_DEVICE`: PyTorch execution device (`cpu` by default)
      - `LANGUAGE_MIN_CONFIDENCE`: minimum softmax score to accept a prediction
        (falls back to `LANGUAGE_LOW_CONFIDENCE_THRESHOLD` if set; default 0.45)
      - `LANGUAGE_MIN_MARGIN`: minimum top-1 minus top-2 margin (default 0.05)
      - `LANGUAGE_SUPPORTED_CODES`: optional comma-separated ISO allowlist
    """

    model_source: str = DEFAULT_LANGUAGE_MODEL_SOURCE
    savedir: str = field(default_factory=_default_savedir)
    device: str = DEFAULT_LANGUAGE_DEVICE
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
            model_source=os.getenv("LANGUAGE_MODEL_SOURCE", DEFAULT_LANGUAGE_MODEL_SOURCE),
            savedir=_default_savedir(),
            device=os.getenv("LANGUAGE_DEVICE", DEFAULT_LANGUAGE_DEVICE),
            min_confidence=float(min_conf_raw),
            min_margin=float(os.getenv("LANGUAGE_MIN_MARGIN", str(DEFAULT_MIN_MARGIN))),
            supported_languages=_parse_supported_codes(os.getenv("LANGUAGE_SUPPORTED_CODES")),
        )


@dataclass(frozen=True, slots=True)
class LanguagePrediction:
    """Language identification output with unknown-gating and score diagnostics.

    - When accepted: `language` is a canonical ISO-639 code (e.g. `'en'`) and
      `confidence` is the uncalibrated softmax posterior in `[min_confidence, 1.0]`.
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
    score_meaning: str = "uncalibrated_softmax_posterior"
    top_scores: dict[str, float] = field(default_factory=dict)
    raw_language: str = "unknown"
    raw_confidence: float = 0.0
    rejection_reason: str | None = None


def _parse_language_code(raw_label: str) -> str:
    """Extract and canonicalize an ISO-639 code from labels like `'en: English'`."""
    cleaned = raw_label.strip()
    if not cleaned:
        return "unknown"
    code = cleaned.split(":", 1)[0].strip().lower()
    code = _CANONICAL_ISO_ALIASES.get(code, code)
    if not _ISO_CODE_RE.match(code):
        return "unknown"
    return code


def _is_valid_log_softmax_value(value: float) -> bool:
    """Return True if `value` is finite and lies within valid log-softmax range (-inf, 0]."""
    return math.isfinite(value) and value <= _LOG_PROB_TOLERANCE


def _compute_confidence_from_log_score(raw_log_score: float | None) -> tuple[float, float | None, bool]:
    """Convert a log-softmax score into `(confidence, validated_log_score, is_valid)`.

    Rejects `NaN`, `+/-Inf`, and impossible positive log-softmax values (> 1e-4).
    """
    if raw_log_score is None or not _is_valid_log_softmax_value(raw_log_score):
        return 0.0, None, False

    prob = math.exp(min(0.0, raw_log_score))
    if not math.isfinite(prob):
        return 0.0, None, False

    clamped = max(0.0, min(1.0, prob))
    return clamped, raw_log_score, True


def _extract_top_scores(
    classifier: Any,
    log_probs_1d: torch.Tensor,
    top_k: int = 5,
) -> tuple[dict[str, float], bool]:
    """Convert log-softmax tensor `[N_class]` into top-k `{code: score}` and validity flag."""
    if log_probs_1d.ndim != 1 or log_probs_1d.numel() == 0:
        return {}, False
    if not torch.isfinite(log_probs_1d).all():
        return {}, False
    if bool((log_probs_1d > _LOG_PROB_TOLERANCE).any().item()):
        return {}, False

    probs = torch.clamp(torch.clamp(log_probs_1d, max=0.0).exp(), min=0.0, max=1.0)
    k = min(top_k, int(probs.numel()))
    values, indices = torch.topk(probs, k=k)

    label_encoder = getattr(getattr(classifier, "hparams", None), "label_encoder", None)
    ind2lab = getattr(label_encoder, "ind2lab", None)

    scores: dict[str, float] = {}
    for prob_val, idx_val in zip(values.tolist(), indices.tolist()):
        if isinstance(ind2lab, dict) and idx_val in ind2lab:
            key = _parse_language_code(str(ind2lab[idx_val]))
            if key == "unknown":
                key = str(idx_val)
        else:
            key = str(idx_val)
        scores[key] = round(float(prob_val), 6)
    return scores, True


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


class LanguageIdentifier:
    """Encapsulates SpeechBrain VoxLingua107 loading, CPU/GPU inference, and unknown gating."""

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
            model_source=source or base_cfg.model_source,
            savedir=savedir or base_cfg.savedir,
            device=device or base_cfg.device,
            min_confidence=effective_min_conf,
            min_margin=min_margin if min_margin is not None else base_cfg.min_margin,
            supported_languages=effective_supported,
        )
        self.source = self.config.model_source
        self.savedir = self.config.savedir
        self.device = self.config.device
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
        """Load the pretrained SpeechBrain classifier once; returns True if ready."""
        if self._classifier is not None and not force:
            return True

        with self._lock:
            if self._classifier is not None and not force:
                return True
            if self._load_error is not None and not force:
                return False

            try:
                from speechbrain.inference.classifiers import EncoderClassifier

                Path(self.savedir).mkdir(parents=True, exist_ok=True)
                classifier = EncoderClassifier.from_hparams(
                    source=self.source,
                    savedir=self.savedir,
                    run_opts={"device": self.device},
                )
                self._classifier = classifier
                self._load_error = None
                logger.info(
                    "Loaded language identification model source=%s device=%s min_confidence=%.2f min_margin=%.2f",
                    self.source,
                    self.device,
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
        """Run forward inference and validate scores, label, confidence, and ambiguity."""
        wav_tensor = torch.from_numpy(np.ascontiguousarray(waveform_16k, dtype=np.float32)).unsqueeze(0)
        if self.device != "cpu":
            wav_tensor = wav_tensor.to(self.device)

        with torch.inference_mode():
            out_prob, score, index, text_lab = self._classifier.classify_batch(wav_tensor)

        raw_label = str(text_lab[0]) if text_lab else "unknown"
        lang_code = _parse_language_code(raw_label)

        raw_log_score: float | None = None
        if score is not None and score.numel() > 0:
            raw_log_score = float(score[0].item())
        elif out_prob is not None and index is not None and index.numel() > 0:
            idx = int(index[0].item())
            if 0 <= idx < out_prob.shape[-1]:
                raw_log_score = float(out_prob[0, idx].item())

        raw_confidence, validated_log_score, score_valid = _compute_confidence_from_log_score(raw_log_score)

        top_scores: dict[str, float] = {}
        out_prob_valid = True
        if out_prob is not None and out_prob.ndim == 2 and out_prob.shape[0] >= 1:
            top_scores, out_prob_valid = _extract_top_scores(self._classifier, out_prob[0])

        if not score_valid or not out_prob_valid or lang_code == "unknown":
            logger.warning(
                "Invalid or non-finite language model output (raw_log_score=%s, label=%s)",
                raw_log_score,
                raw_label,
            )
            return _unknown_prediction("invalid_model_output")

        sorted_top = list(top_scores.values())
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
                log_score=validated_log_score,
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
                log_score=validated_log_score,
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
                log_score=validated_log_score,
                margin=margin,
                top_scores=top_scores,
            )

        return LanguagePrediction(
            language=lang_code,
            label=raw_label,
            confidence=raw_confidence,
            log_score=validated_log_score,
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
