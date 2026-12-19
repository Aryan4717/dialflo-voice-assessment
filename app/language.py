"""Language identification component backed by SpeechBrain VoxLingua107 ECAPA-TDNN.

Model loading is kept strictly separate from prediction so weights are loaded
once at startup and reused across requests. Initialization and inference failures
are handled gracefully so the API never crashes on model errors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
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


def _default_savedir() -> str:
    base = os.getenv("SPEECHBRAIN_CACHE_DIR", ".cache/speechbrain")
    return str(Path(base) / "lang-id-voxlingua107-ecapa")


@dataclass(frozen=True, slots=True)
class LanguagePrediction:
    """Structured language identification output including actual model scores."""

    language: str
    label: str
    confidence: float
    log_score: float | None = None
    top_scores: dict[str, float] = field(default_factory=dict)


def _parse_language_code(raw_label: str) -> str:
    cleaned = raw_label.strip()
    if not cleaned:
        return "unknown"
    code = cleaned.split(":", 1)[0].strip().lower()
    return code or "unknown"


def _extract_top_scores(
    classifier: Any,
    log_probs_1d: torch.Tensor,
    top_k: int = 5,
) -> dict[str, float]:
    """Convert log-posterior tensor [N_class] into top-k `{code: probability}` scores."""
    probs = torch.clamp(log_probs_1d.exp(), min=0.0, max=1.0)
    k = min(top_k, int(probs.numel()))
    if k <= 0:
        return {}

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
    return scores


class LanguageIdentifier:
    """Encapsulates SpeechBrain VoxLingua107 loading and CPU/GPU inference."""

    def __init__(
        self,
        source: str | None = None,
        savedir: str | None = None,
        device: str | None = None,
    ) -> None:
        self.source = source or os.getenv("LANGUAGE_MODEL_SOURCE", DEFAULT_LANGUAGE_MODEL_SOURCE)
        self.savedir = savedir or _default_savedir()
        self.device = device or os.getenv("LANGUAGE_DEVICE", DEFAULT_LANGUAGE_DEVICE)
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

        raw_log_score = float(score[0].item()) if score is not None and score.numel() > 0 else None
        if score is not None and score.numel() > 0:
            confidence = float(torch.clamp(score[0].exp(), min=0.0, max=1.0).item())
        elif out_prob is not None and index is not None and index.numel() > 0:
            idx = int(index[0].item())
            raw_log_score = float(out_prob[0, idx].item())
            confidence = float(torch.clamp(out_prob[0, idx].exp(), min=0.0, max=1.0).item())
        else:
            confidence = 0.0

        top_scores: dict[str, float] = {}
        if out_prob is not None and out_prob.ndim == 2 and out_prob.shape[0] >= 1:
            top_scores = _extract_top_scores(self._classifier, out_prob[0])

        return LanguagePrediction(
            language=lang_code,
            label=raw_label,
            confidence=confidence,
            log_score=raw_log_score,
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
