"""Perceived vocal gender classification component backed by `JaesungHuh/voice-gender-classifier`.

Attribution & License:
    The `ECAPA_gender` neural architecture is adapted from
    https://huggingface.co/JaesungHuh/voice-gender-classifier and
    https://github.com/JaesungHuh/voice-gender-classifier (derived from
    TaoRuijie/ECAPA-TDNN), both distributed under the permissive **MIT License**.
    Public weights (`model.safetensors`, ~61.9 MB) are loaded via
    `huggingface_hub.PyTorchModelHubMixin` without paid APIs or private tokens.

Ethical & Score Semantics:
    This model estimates **perceived vocal gender categories** (`"male"`,
    `"female"`) from acoustic features learned on VoxCeleb2; it does **not**
    determine a person's actual gender identity, and VoxCeleb2 training biases
    may affect accuracy across demographics.

    `ECAPA_gender.forward()` outputs 2 raw unnormalized logits (`[batch, 2]`)
    mapped to `{0: "male", 1: "female"}`. Applying `softmax(logits, dim=-1)`
    produces uncalibrated softmax scores in `[0.0, 1.0]` (not a guaranteed
    probability of correctness). Predictions below `GENDER_MIN_CONFIDENCE`
    (default `0.60`), on `insufficient` audio, or with invalid/non-finite
    outputs fall back cleanly to `"unknown"` (`0.0`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import threading
from typing import Any, Literal

from huggingface_hub import PyTorchModelHubMixin
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from app.audio import AudioData, TARGET_SR, normalize_waveform

logger = logging.getLogger(__name__)

DEFAULT_GENDER_MODEL_SOURCE = "JaesungHuh/voice-gender-classifier"
DEFAULT_GENDER_DEVICE = "cpu"
DEFAULT_GENDER_MIN_CONFIDENCE = 0.60
DEFAULT_GENDER_DEGRADED_MIN_CONFIDENCE = 0.75

OutputScoreKind = Literal["logits", "probabilities"]
GenderLabel = Literal["male", "female", "unknown"]
_ALLOWED_GENDER_CATEGORIES: frozenset[str] = frozenset({"male", "female"})
_INDEX_TO_GENDER: dict[int, Literal["male", "female"]] = {0: "male", 1: "female"}


def _default_cache_dir() -> str:
    return os.getenv("HF_HOME", ".cache/huggingface")


class _SEModule(nn.Module):
    def __init__(self, channels: int, bottleneck: int = 128) -> None:
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, bottleneck, kernel_size=1, padding=0),
            nn.ReLU(),
            nn.Conv1d(bottleneck, channels, kernel_size=1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.se(x)


class _Bottle2neck(nn.Module):
    def __init__(
        self,
        inplanes: int,
        planes: int,
        kernel_size: int,
        dilation: int,
        scale: int = 8,
    ) -> None:
        super().__init__()
        width = int(math.floor(planes / scale))
        self.conv1 = nn.Conv1d(inplanes, width * scale, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(width * scale)
        self.nums = scale - 1
        num_pad = math.floor(kernel_size / 2) * dilation
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(width, width, kernel_size=kernel_size, dilation=dilation, padding=num_pad)
                for _ in range(self.nums)
            ]
        )
        self.bns = nn.ModuleList([nn.BatchNorm1d(width) for _ in range(self.nums)])
        self.conv3 = nn.Conv1d(width * scale, planes, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU()
        self.width = width
        self.se = _SEModule(planes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.bn1(self.relu(self.conv1(x)))
        spx = torch.split(out, self.width, 1)
        sp = spx[0]
        parts: list[torch.Tensor] = []
        for i in range(self.nums):
            sp = spx[i] if i == 0 else sp + spx[i]
            sp = self.bns[i](self.relu(self.convs[i](sp)))
            parts.append(sp)
        parts.append(spx[self.nums])
        out = torch.cat(parts, 1)
        out = self.se(self.bn3(self.relu(self.conv3(out))))
        return out + residual


_MEL_SPEC = torchaudio.transforms.MelSpectrogram(
    sample_rate=TARGET_SR,
    n_fft=512,
    win_length=400,
    hop_length=160,
    f_min=20,
    f_max=7600,
    window_fn=torch.hamming_window,
    n_mels=80,
)
_PREEMPH_FILTER = torch.tensor([-0.97, 1.0], dtype=torch.float32).view(1, 1, 2)


class ECAPA_gender(nn.Module, PyTorchModelHubMixin):
    """MIT-licensed ECAPA-TDNN perceived vocal gender classifier (`male` / `female`)."""

    def __init__(self, C: int = 1024) -> None:
        super().__init__()
        self.C = C
        self.conv1 = nn.Conv1d(80, C, kernel_size=5, stride=1, padding=2)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm1d(C)
        self.layer1 = _Bottle2neck(C, C, kernel_size=3, dilation=2, scale=8)
        self.layer2 = _Bottle2neck(C, C, kernel_size=3, dilation=3, scale=8)
        self.layer3 = _Bottle2neck(C, C, kernel_size=3, dilation=4, scale=8)
        self.layer4 = nn.Conv1d(3 * C, 1536, kernel_size=1)
        self.attention = nn.Sequential(
            nn.Conv1d(4608, 256, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Tanh(),
            nn.Conv1d(256, 1536, kernel_size=1),
            nn.Softmax(dim=2),
        )
        self.bn5 = nn.BatchNorm1d(3072)
        self.fc6 = nn.Linear(3072, 192)
        self.bn6 = nn.BatchNorm1d(192)
        self.fc7 = nn.Linear(192, 2)
        self.pred2gender = dict(_INDEX_TO_GENDER)

    def logtorchfbank(self, x: torch.Tensor) -> torch.Tensor:
        filt = _PREEMPH_FILTER.to(x.device)
        x = F.pad(x.unsqueeze(1), (1, 0), "reflect")
        x = F.conv1d(x, filt).squeeze(1)

        mel_transform = _MEL_SPEC if x.device.type == "cpu" else _MEL_SPEC.to(x.device)
        mel = mel_transform(x) + 1e-6
        mel = mel.log()
        return mel - torch.mean(mel, dim=-1, keepdim=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.logtorchfbank(x)
        x = self.bn1(self.relu(self.conv1(x)))
        x1 = self.layer1(x)
        x2 = self.layer2(x + x1)
        x3 = self.layer3(x + x1 + x2)

        x = self.relu(self.layer4(torch.cat((x1, x2, x3), dim=1)))
        t = x.size(-1)
        mean_rep = torch.mean(x, dim=2, keepdim=True).repeat(1, 1, t)
        std_rep = torch.sqrt(torch.var(x, dim=2, keepdim=True).clamp(min=1e-4)).repeat(1, 1, t)
        w = self.attention(torch.cat((x, mean_rep, std_rep), dim=1))

        mu = torch.sum(x * w, dim=2)
        sg = torch.sqrt((torch.sum((x ** 2) * w, dim=2) - mu ** 2).clamp(min=1e-4))
        x = self.bn5(torch.cat((mu, sg), 1))
        x = self.relu(self.bn6(self.fc6(x)))
        return self.fc7(x)


@dataclass(frozen=True, slots=True)
class GenderConfig:
    """Configurable options for perceived vocal gender classification.

    Note on thresholds:
      - In 2-class softmax (`p_male + p_female = 1.0`), `min_confidence = 0.60`
        implies at least a `0.20` margin between classes (`0.60` vs `0.40`).
      - `degraded_min_confidence = 0.75` raises the evidence bar on `degraded`
        audio (noisy, quiet, short, or mildly clipped) where formant cues are
        partially masked.
      - `output_kind = "logits"` reflects `ECAPA_gender.forward()`, which returns
        raw unnormalized logits from `fc7 = nn.Linear(192, 2)` and therefore
        requires `softmax` conversion.
    """

    model_source: str = DEFAULT_GENDER_MODEL_SOURCE
    cache_dir: str = field(default_factory=_default_cache_dir)
    device: str = DEFAULT_GENDER_DEVICE
    min_confidence: float = DEFAULT_GENDER_MIN_CONFIDENCE
    degraded_min_confidence: float = DEFAULT_GENDER_DEGRADED_MIN_CONFIDENCE
    output_kind: OutputScoreKind = "logits"

    def __post_init__(self) -> None:
        if not (0.0 <= self.min_confidence <= 1.0):
            raise ValueError(f"min_confidence must be in [0.0, 1.0], got {self.min_confidence}")
        if not (0.0 <= self.degraded_min_confidence <= 1.0):
            raise ValueError(
                f"degraded_min_confidence must be in [0.0, 1.0], got {self.degraded_min_confidence}"
            )

    @classmethod
    def from_env(cls) -> GenderConfig:
        return cls(
            model_source=os.getenv("GENDER_MODEL_SOURCE", DEFAULT_GENDER_MODEL_SOURCE),
            cache_dir=_default_cache_dir(),
            device=os.getenv("GENDER_DEVICE", DEFAULT_GENDER_DEVICE),
            min_confidence=float(os.getenv("GENDER_MIN_CONFIDENCE", str(DEFAULT_GENDER_MIN_CONFIDENCE))),
            degraded_min_confidence=float(
                os.getenv("GENDER_DEGRADED_MIN_CONFIDENCE", str(DEFAULT_GENDER_DEGRADED_MIN_CONFIDENCE))
            ),
        )


def _validate_gender_category(raw_category: object) -> Literal["male", "female"] | None:
    """Validate that a model output label is one of the allowed binary categories."""
    if not isinstance(raw_category, str):
        return None
    normalized = raw_category.strip().lower()
    if normalized in _ALLOWED_GENDER_CATEGORIES:
        return normalized  # type: ignore[return-value]
    return None


def _scores_from_model_output(
    row: torch.Tensor,
    *,
    output_kind: OutputScoreKind = "logits",
) -> tuple[float, float, tuple[float, float] | None] | None:
    """Convert raw model outputs to `(p_male, p_female, raw_logits)` only when needed.

    - If `output_kind == "logits"`: applies `torch.softmax(row, dim=-1)`.
    - If `output_kind == "probabilities"`: validates probabilities lie in `[0, 1]`
      and sum to ~`1.0` without applying a second redundant softmax.
    Returns `None` if scores are non-finite or out of valid bounds.
    """
    if row.ndim != 1 or row.numel() != 2 or not torch.isfinite(row).all():
        return None

    if output_kind == "logits":
        raw_logits = (round(float(row[0].item()), 6), round(float(row[1].item()), 6))
        probs = torch.softmax(row, dim=-1)
        if not torch.isfinite(probs).all():
            return None
        p0, p1 = float(probs[0].item()), float(probs[1].item())
    elif output_kind == "probabilities":
        raw_logits = None
        p0, p1 = float(row[0].item()), float(row[1].item())
        if not (0.0 <= p0 <= 1.0 and 0.0 <= p1 <= 1.0):
            return None
        if abs((p0 + p1) - 1.0) > 1e-2:
            return None
    else:
        return None

    if not (math.isfinite(p0) and math.isfinite(p1)) or not (0.0 <= p0 <= 1.0 and 0.0 <= p1 <= 1.0):
        return None
    return p0, p1, raw_logits


@dataclass(frozen=True, slots=True)
class GenderPrediction:
    """Perceived vocal gender output and uncalibrated softmax scores."""

    gender: GenderLabel
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)
    raw_logits: tuple[float, float] | None = None
    score_meaning: str = "uncalibrated_softmax_posterior"
    raw_gender: GenderLabel = "unknown"
    raw_confidence: float = 0.0
    rejection_reason: str | None = None


def _unknown_gender(
    reason: str,
    *,
    raw_gender: GenderLabel = "unknown",
    raw_confidence: float = 0.0,
    scores: dict[str, float] | None = None,
    raw_logits: tuple[float, float] | None = None,
) -> GenderPrediction:
    return GenderPrediction(
        gender="unknown",
        confidence=0.0,
        scores=scores or {},
        raw_logits=raw_logits,
        raw_gender=raw_gender,
        raw_confidence=raw_confidence,
        rejection_reason=reason,
    )


class GenderClassifier:
    """Thread-safe one-time loader and CPU/GPU predictor for perceived vocal gender."""

    def __init__(
        self,
        source: str | None = None,
        cache_dir: str | None = None,
        device: str | None = None,
        min_confidence: float | None = None,
        degraded_min_confidence: float | None = None,
        output_kind: OutputScoreKind | None = None,
        config: GenderConfig | None = None,
    ) -> None:
        base = config or GenderConfig.from_env()
        self.config = GenderConfig(
            model_source=source or base.model_source,
            cache_dir=cache_dir or base.cache_dir,
            device=device or base.device,
            min_confidence=min_confidence if min_confidence is not None else base.min_confidence,
            degraded_min_confidence=(
                degraded_min_confidence
                if degraded_min_confidence is not None
                else base.degraded_min_confidence
            ),
            output_kind=output_kind or base.output_kind,
        )
        self.source = self.config.model_source
        self.cache_dir = self.config.cache_dir
        self.device = self.config.device
        self._model: ECAPA_gender | Any | None = None
        self._load_error: str | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def load(self, force: bool = False) -> bool:
        """Load the pretrained ECAPA_gender model once; returns True if ready."""
        if self._model is not None and not force:
            return True

        with self._lock:
            if self._model is not None and not force:
                return True
            if self._load_error is not None and not force:
                return False

            try:
                Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
                model = ECAPA_gender.from_pretrained(self.source, cache_dir=self.cache_dir)
                model.eval()
                model.to(self.device)
                self._model = model
                self._load_error = None
                logger.info(
                    "Loaded perceived gender model source=%s device=%s min_confidence=%.2f",
                    self.source,
                    self.device,
                    self.config.min_confidence,
                )
                return True
            except Exception as exc:
                self._model = None
                self._load_error = str(exc)
                logger.exception("Failed to initialize gender classification model")
                return False

    def _run_model(self, waveform_16k: np.ndarray, *, audio_quality: str = "good") -> GenderPrediction:
        wav_tensor = torch.from_numpy(np.ascontiguousarray(waveform_16k, dtype=np.float32)).unsqueeze(0)
        if self.device != "cpu":
            wav_tensor = wav_tensor.to(self.device)

        with torch.inference_mode():
            raw_output = self._model(wav_tensor)

        if not isinstance(raw_output, torch.Tensor) or raw_output.ndim != 2 or raw_output.shape[0] < 1:
            return _unknown_gender("invalid_model_output")

        parsed = _scores_from_model_output(raw_output[0], output_kind=self.config.output_kind)
        if parsed is None:
            return _unknown_gender("invalid_model_output")

        p_male, p_female, raw_logits = parsed
        scores = {
            "male": round(p_male, 6),
            "female": round(p_female, 6),
        }

        label_map = getattr(self._model, "pred2gender", _INDEX_TO_GENDER)
        top_idx = 0 if p_male >= p_female else 1
        raw_category = label_map.get(top_idx) if isinstance(label_map, dict) else _INDEX_TO_GENDER.get(top_idx)
        validated_label = _validate_gender_category(raw_category)
        if validated_label is None:
            logger.warning("Rejected invalid gender output category=%r", raw_category)
            return _unknown_gender("invalid_output_category", scores=scores, raw_logits=raw_logits)

        raw_conf = p_male if top_idx == 0 else p_female
        required_conf = (
            max(self.config.min_confidence, self.config.degraded_min_confidence)
            if audio_quality == "degraded"
            else self.config.min_confidence
        )

        if raw_conf < required_conf:
            reason = "low_quality_uncertain" if audio_quality == "degraded" else "below_confidence_threshold"
            logger.info(
                "Abstaining on perceived gender prediction (candidate=%s confidence=%.4f < required=%.2f quality=%s); returning unknown",
                validated_label,
                raw_conf,
                required_conf,
                audio_quality,
            )
            return _unknown_gender(
                reason,
                raw_gender=validated_label,
                raw_confidence=raw_conf,
                scores=scores,
                raw_logits=raw_logits,
            )

        return GenderPrediction(
            gender=validated_label,
            confidence=raw_conf,
            scores=scores,
            raw_logits=raw_logits,
            raw_gender=validated_label,
            raw_confidence=raw_conf,
            rejection_reason=None,
        )

    def predict(
        self,
        wave: np.ndarray,
        sr: int = TARGET_SR,
        *,
        audio_quality: str = "good",
    ) -> GenderPrediction:
        """Estimate perceived vocal gender from a waveform, returning `'unknown'` when unreliable."""
        if audio_quality == "insufficient":
            return _unknown_gender("insufficient_audio_quality")

        if self._model is None:
            if not self.load():
                return _unknown_gender("model_unavailable")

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
                return _unknown_gender("empty_waveform")

            return self._run_model(standardized, audio_quality=audio_quality)
        except Exception:
            logger.exception("Gender inference failed")
            return _unknown_gender("inference_error")

    def predict_audio(self, audio_data: AudioData) -> GenderPrediction:
        """Run inference directly on shared preprocessing `AudioData`."""
        if audio_data.quality == "insufficient":
            return _unknown_gender("insufficient_audio_quality")
        return self.predict(
            audio_data.waveform,
            audio_data.sample_rate,
            audio_quality=audio_data.quality,
        )
