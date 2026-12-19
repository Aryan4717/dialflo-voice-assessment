"""Language identification component backed by SpeechBrain VoxLingua107 ECAPA-TDNN.

Model loading is kept strictly separate from prediction so weights are loaded
once at startup and reused across requests. Initialization and inference failures
are handled gracefully so the API never crashes on model errors.

Score semantics:
    In `speechbrain/lang-id-voxlingua107-ecapa`, the classification head
    (`speechbrain.lobes.models.Xvector.Classifier`) ends with
    `Softmax(apply_log=True)`. Therefore `classify_batch()` returns:
      - `out_prob`: log-softmax scores of shape `[batch, 107]` (values <= 0)
      - `score`: top class log-softmax score `max(out_prob, dim=-1)`
    Converting `score` with `exp(score)` yields the model's uncalibrated softmax
    posterior score in `[0.0, 1.0]`. Because neural softmax outputs can be
    overconfident on noisy, short, or out-of-domain audio, this confidence is
    an uncalibrated model score rather than a guaranteed probability.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np
import torch

from app.audio import AudioData, TARGET_SR, normalize_waveform

logger = logging.getLogger(__name__)

DEFAULT_LANGUAGE_MODEL_SOURCE = "speechbrain/lang-id-voxlingua107-ecapa"
DEFAULT_LANGUAGE_DEVICE = "cpu"
DEFAULT_LOW_CONFIDENCE_THRESHOLD = float(os.getenv("LANGUAGE_LOW_CONFIDENCE_THRESHOLD", "0.45"))
_LOG_PROB_TOLERANCE = 1e-4


def _default_savedir() -> str:
    base = os.getenv("SPEECHBRAIN_CACHE_DIR", ".cache/speechbrain")
    return str(Path(base) / "lang-id-voxlingua107-ecapa")


@dataclass(frozen=True, slots=True)
class LanguagePrediction:
    """Language identification output with converted model confidence metadata.

    `confidence` is `exp(log_score)` from the model's log-softmax output,
    representing an uncalibrated softmax posterior score in `[0.0, 1.0]`
    (not a guaranteed probability of correctness).
    """

    language: str
    label: str
    confidence: float
    log_score: float | None = None
    low_confidence: bool = True
    margin: float | None = None
    score_meaning: str = "uncalibrated_softmax_posterior"
    top_scores: dict[str, float] = field(default_factory=dict)


def _parse_language_code(raw_label: str) -> str:
    cleaned = raw_label.strip()
    if not cleaned:
        return "unknown"
    code = cleaned.split(":", 1)[0].strip().lower()
    return code or "unknown"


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
        else:
            key = str(idx_val)
        scores[key] = round(float(prob_val), 6)
    return scores, True


class LanguageIdentifier:
    """Encapsulates SpeechBrain VoxLingua107 loading and CPU/GPU inference."""

    def __init__(
        self,
        source: str | None = None,
        savedir: str | None = None,
        device: str | None = None,
        low_confidence_threshold: float = DEFAULT_LOW_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.source = source or os.getenv("LANGUAGE_MODEL_SOURCE", DEFAULT_LANGUAGE_MODEL_SOURCE)
        self.savedir = savedir or _default_savedir()
        self.device = device or os.getenv("LANGUAGE_DEVICE", DEFAULT_LANGUAGE_DEVICE)
        if not (0.0 <= low_confidence_threshold <= 1.0):
            raise ValueError(
                f"low_confidence_threshold must be in [0.0, 1.0], got {low_confidence_threshold}"
            )
        self.low_confidence_threshold = low_confidence_threshold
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
                    "Loaded language identification model source=%s device=%s",
                    self.source,
                    self.device,
                )
                return True
            except Exception as exc:
                self._classifier = None
                self._load_error = str(exc)
                logger.exception("Failed to initialize language identification model")
                return False

    def _run_classifier(self, waveform_16k: np.ndarray) -> LanguagePrediction:
        """Run forward inference on a standardized 1D 16 kHz float32 waveform."""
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

        confidence, validated_log_score, score_valid = _compute_confidence_from_log_score(raw_log_score)

        top_scores: dict[str, float] = {}
        out_prob_valid = True
        if out_prob is not None and out_prob.ndim == 2 and out_prob.shape[0] >= 1:
            top_scores, out_prob_valid = _extract_top_scores(self._classifier, out_prob[0])

        if not score_valid or not out_prob_valid or lang_code == "unknown":
            logger.warning(
                "Invalid or non-finite language model score encountered (raw_log_score=%s, label=%s)",
                raw_log_score,
                raw_label,
            )
            return LanguagePrediction(
                language="unknown",
                label="unknown",
                confidence=0.0,
                log_score=None,
                low_confidence=True,
                margin=None,
                top_scores={},
            )

        sorted_top = list(top_scores.values())
        margin = round(sorted_top[0] - sorted_top[1], 6) if len(sorted_top) >= 2 else None
        low_confidence = confidence < self.low_confidence_threshold
        if low_confidence:
            logger.info(
                "Low-confidence language prediction lang=%s confidence=%.4f threshold=%.2f",
                lang_code,
                confidence,
                self.low_confidence_threshold,
            )

        return LanguagePrediction(
            language=lang_code,
            label=raw_label,
            confidence=confidence,
            log_score=validated_log_score,
            low_confidence=low_confidence,
            margin=margin,
            top_scores=top_scores,
        )

    def predict(self, wave: np.ndarray, sr: int = TARGET_SR) -> LanguagePrediction:
        """Predict spoken language from a waveform (standardizing if needed)."""
        if self._classifier is None:
            if not self.load():
                return LanguagePrediction(language="unknown", label="unknown", confidence=0.0)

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
                return LanguagePrediction(language="unknown", label="unknown", confidence=0.0)

            return self._run_classifier(standardized)
        except Exception:
            logger.exception("Language inference failed")
            return LanguagePrediction(language="unknown", label="unknown", confidence=0.0)

    def predict_audio(self, audio_data: AudioData) -> LanguagePrediction:
        """Predict spoken language directly from shared preprocessing `AudioData`."""
        return self.predict(audio_data.waveform, audio_data.sample_rate)
