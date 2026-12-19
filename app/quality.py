"""Lightweight signal-processing audio quality assessment.

Evaluates standardized 16 kHz mono waveforms across duration, silence/energy,
clipping, background noise (SNR & spectral flatness), speech-band energy, and
frame-level speech activity so unusable recordings are flagged before inference.

All thresholds are configurable via `QualityThresholds` or `QUALITY_*` env vars.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Literal

import numpy as np

QualityCategory = Literal["good", "degraded", "insufficient"]


@dataclass(frozen=True, slots=True)
class QualityThresholds:
    """Configurable thresholds for audio usability classification.

    Defaults are calibrated for 16 kHz voice AI utterances:
    - `min_duration_sec` (0.5s) / `good_duration_sec` (1.5s):
      ECAPA-TDNN / acoustic embeddings require ~0.5s minimum context and
      stabilize around >=1.5s of speech.
    - `min_speech_duration_sec` (0.4s) / `good_speech_duration_sec` (1.0s) &
      `min_speech_ratio` (0.20) / `good_speech_ratio` (0.35):
      Ensures long clips filled mostly with silence do not pass as reliable.
    - `silence_rms_threshold` (1e-4, ~-80 dBFS) & `silence_peak_threshold` (5e-4, ~-66 dBFS):
      Catches digital silence, muted mics, and near-zero noise floors.
    - `low_volume_rms_threshold` (0.005, ~-46 dBFS):
      Flags very quiet / distant recordings as `degraded`.
    - `speech_frame_min_rms` (0.0008, ~-62 dBFS) & `vad_noise_multiplier` (1.8):
      Lightweight adaptive energy threshold over 20 ms frames for speech activity.
    - `clipping_amplitude` (0.99), `degraded_clipping_ratio` (0.01), `max_clipping_ratio` (0.15):
      <=1% clipped samples is normal; 1%-15% degrades formants; >15% is insufficient.
    - `min_snr_db` (8.0 dB) & `insufficient_snr_db` (2.5 dB):
      Measured between 90th- and 10th-percentile frame RMS when quiet pauses exist.
    - `degraded_flatness` (0.45) & `insufficient_flatness` (0.50):
      Wiener entropy; tonal/voiced speech is <0.25 while broadband white noise is >0.50.
    - `min_speech_band_ratio` (0.35) & `insufficient_speech_band_ratio` (0.15):
      Fraction of power within 80-4000 Hz telephony/speech band; rejects pure sub-bass hum or ultrasonic hiss.
    - `frame_ms` (20.0 ms):
      Standard short-time speech frame duration (~2-4 pitch periods).
    """

    min_duration_sec: float = 0.5
    good_duration_sec: float = 1.5
    min_speech_duration_sec: float = 0.4
    good_speech_duration_sec: float = 1.0
    min_speech_ratio: float = 0.20
    good_speech_ratio: float = 0.35

    silence_rms_threshold: float = 1e-4
    silence_peak_threshold: float = 5e-4
    low_volume_rms_threshold: float = 0.005
    speech_frame_min_rms: float = 0.0008
    vad_noise_multiplier: float = 1.8

    clipping_amplitude: float = 0.99
    degraded_clipping_ratio: float = 0.01
    max_clipping_ratio: float = 0.15

    min_snr_db: float = 8.0
    insufficient_snr_db: float = 2.5
    degraded_flatness: float = 0.45
    insufficient_flatness: float = 0.50
    min_speech_band_ratio: float = 0.35
    insufficient_speech_band_ratio: float = 0.15
    frame_ms: float = 20.0

    @classmethod
    def from_env(cls) -> QualityThresholds:
        """Build thresholds using optional `QUALITY_*` environment overrides."""
        defaults = cls()
        return cls(
            min_duration_sec=float(os.getenv("QUALITY_MIN_DURATION_SEC", defaults.min_duration_sec)),
            good_duration_sec=float(os.getenv("QUALITY_GOOD_DURATION_SEC", defaults.good_duration_sec)),
            min_speech_duration_sec=float(
                os.getenv("QUALITY_MIN_SPEECH_DURATION_SEC", defaults.min_speech_duration_sec)
            ),
            good_speech_duration_sec=float(
                os.getenv("QUALITY_GOOD_SPEECH_DURATION_SEC", defaults.good_speech_duration_sec)
            ),
            min_speech_ratio=float(os.getenv("QUALITY_MIN_SPEECH_RATIO", defaults.min_speech_ratio)),
            good_speech_ratio=float(os.getenv("QUALITY_GOOD_SPEECH_RATIO", defaults.good_speech_ratio)),
            silence_rms_threshold=float(os.getenv("QUALITY_SILENCE_RMS", defaults.silence_rms_threshold)),
            silence_peak_threshold=float(os.getenv("QUALITY_SILENCE_PEAK", defaults.silence_peak_threshold)),
            low_volume_rms_threshold=float(os.getenv("QUALITY_LOW_VOLUME_RMS", defaults.low_volume_rms_threshold)),
            speech_frame_min_rms=float(os.getenv("QUALITY_SPEECH_FRAME_MIN_RMS", defaults.speech_frame_min_rms)),
            vad_noise_multiplier=float(os.getenv("QUALITY_VAD_NOISE_MULTIPLIER", defaults.vad_noise_multiplier)),
            clipping_amplitude=float(os.getenv("QUALITY_CLIPPING_AMPLITUDE", defaults.clipping_amplitude)),
            degraded_clipping_ratio=float(
                os.getenv("QUALITY_DEGRADED_CLIPPING_RATIO", defaults.degraded_clipping_ratio)
            ),
            max_clipping_ratio=float(os.getenv("QUALITY_MAX_CLIPPING_RATIO", defaults.max_clipping_ratio)),
            min_snr_db=float(os.getenv("QUALITY_MIN_SNR_DB", defaults.min_snr_db)),
            insufficient_snr_db=float(os.getenv("QUALITY_INSUFFICIENT_SNR_DB", defaults.insufficient_snr_db)),
            degraded_flatness=float(os.getenv("QUALITY_DEGRADED_FLATNESS", defaults.degraded_flatness)),
            insufficient_flatness=float(os.getenv("QUALITY_INSUFFICIENT_FLATNESS", defaults.insufficient_flatness)),
            min_speech_band_ratio=float(
                os.getenv("QUALITY_MIN_SPEECH_BAND_RATIO", defaults.min_speech_band_ratio)
            ),
            insufficient_speech_band_ratio=float(
                os.getenv("QUALITY_INSUFFICIENT_SPEECH_BAND_RATIO", defaults.insufficient_speech_band_ratio)
            ),
            frame_ms=float(os.getenv("QUALITY_FRAME_MS", defaults.frame_ms)),
        )


DEFAULT_QUALITY_THRESHOLDS = QualityThresholds.from_env()


@dataclass(frozen=True, slots=True)
class QualityReport:
    """Detailed acoustic diagnostics alongside the final usability category."""

    quality: QualityCategory
    duration_sec: float
    active_speech_sec: float
    speech_ratio: float
    rms: float
    peak: float
    clipping_ratio: float
    estimated_snr_db: float | None
    spectral_flatness: float
    speech_band_ratio: float
    reasons: tuple[str, ...]


def _spectral_metrics(wave: np.ndarray, sr: int) -> tuple[float, float]:
    """Return `(spectral_flatness, speech_band_ratio)` using a single FFT pass."""
    n = min(wave.size, 32768)
    if n < 16 or sr <= 0:
        return 1.0, 0.0

    segment = wave[:n].astype(np.float64)
    window = np.hanning(n)
    spectrum = np.abs(np.fft.rfft(segment * window)) ** 2
    total_power = float(np.sum(spectrum))
    if spectrum.size == 0 or total_power <= 1e-18:
        return 1.0, 0.0

    psd = np.maximum(spectrum, 1e-18)
    geom_mean = float(np.exp(np.mean(np.log(psd))))
    arith_mean = float(np.mean(psd))
    flatness = float(min(1.0, geom_mean / arith_mean))

    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    speech_mask = (freqs >= 80.0) & (freqs <= 4000.0)
    speech_power = float(np.sum(spectrum[speech_mask]))
    speech_band_ratio = float(min(1.0, speech_power / total_power))
    return flatness, speech_band_ratio


def _frame_activity_and_snr(
    wave: np.ndarray,
    sr: int,
    thresholds: QualityThresholds,
    flatness: float,
    speech_band_ratio: float,
) -> tuple[float, float, float | None]:
    """Estimate active speech duration, speech ratio, and SNR (dB) over short frames."""
    frame_len = max(1, int((thresholds.frame_ms / 1000.0) * sr))
    n_frames = wave.size // frame_len
    if n_frames == 0:
        return 0.0, 0.0, None

    frames = wave[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1) + 1e-12)

    noise_floor = float(np.percentile(frame_rms, 10))
    speech_level = float(np.percentile(frame_rms, 90))
    has_quiet_gaps = n_frames >= 5 and noise_floor < 0.5 * speech_level

    estimated_snr_db: float | None = None
    if has_quiet_gaps and speech_level > thresholds.silence_rms_threshold:
        estimated_snr_db = float(20.0 * np.log10((speech_level + 1e-9) / (noise_floor + 1e-9)))
        vad_threshold = max(thresholds.speech_frame_min_rms, noise_floor * thresholds.vad_noise_multiplier)
    elif flatness <= thresholds.degraded_flatness and speech_band_ratio >= thresholds.insufficient_speech_band_ratio:
        # Continuous tonal/voiced signal with no quiet pauses
        vad_threshold = thresholds.speech_frame_min_rms
    else:
        # Broadband noise or out-of-band signal without speech structure
        return 0.0, 0.0, None

    active_mask = frame_rms >= vad_threshold
    speech_ratio = float(np.mean(active_mask))
    active_speech_sec = speech_ratio * (float(n_frames * frame_len) / float(sr))
    return active_speech_sec, speech_ratio, estimated_snr_db


def assess_quality_report(
    wave: np.ndarray,
    sr: int,
    thresholds: QualityThresholds | None = None,
) -> QualityReport:
    """Evaluate waveform usability and return a detailed `QualityReport`."""
    cfg = thresholds or DEFAULT_QUALITY_THRESHOLDS

    if not isinstance(wave, np.ndarray) or wave.size == 0 or sr <= 0 or not np.isfinite(wave).all():
        return QualityReport(
            quality="insufficient",
            duration_sec=0.0,
            active_speech_sec=0.0,
            speech_ratio=0.0,
            rms=0.0,
            peak=0.0,
            clipping_ratio=0.0,
            estimated_snr_db=None,
            spectral_flatness=1.0,
            speech_band_ratio=0.0,
            reasons=("invalid_or_empty_waveform",),
        )

    duration_sec = float(wave.size) / float(sr)
    rms = float(np.sqrt(np.mean(np.square(wave, dtype=np.float64))))
    peak = float(np.max(np.abs(wave)))
    clipping_ratio = float(np.mean(np.abs(wave) >= cfg.clipping_amplitude))
    flatness, speech_band_ratio = _spectral_metrics(wave, sr)
    active_speech_sec, speech_ratio, snr_db = _frame_activity_and_snr(
        wave, sr, cfg, flatness, speech_band_ratio
    )

    insufficient_reasons: list[str] = []
    degraded_reasons: list[str] = []

    if duration_sec < cfg.min_duration_sec:
        insufficient_reasons.append("too_short")
    elif duration_sec < cfg.good_duration_sec:
        degraded_reasons.append("short_duration")

    if rms < cfg.silence_rms_threshold or peak < cfg.silence_peak_threshold:
        insufficient_reasons.append("silence_or_near_silence")
    elif rms < cfg.low_volume_rms_threshold:
        degraded_reasons.append("low_volume")

    if clipping_ratio > cfg.max_clipping_ratio:
        insufficient_reasons.append("severe_clipping")
    elif clipping_ratio > cfg.degraded_clipping_ratio:
        degraded_reasons.append("moderate_clipping")

    if flatness > cfg.insufficient_flatness:
        insufficient_reasons.append("extremely_noisy_broadband")
    elif flatness > cfg.degraded_flatness:
        degraded_reasons.append("elevated_spectral_flatness")

    if speech_band_ratio < cfg.insufficient_speech_band_ratio:
        insufficient_reasons.append("out_of_speech_band")
    elif speech_band_ratio < cfg.min_speech_band_ratio:
        degraded_reasons.append("low_speech_band_energy")

    if snr_db is not None:
        if snr_db < cfg.insufficient_snr_db:
            insufficient_reasons.append("severe_background_noise")
        elif snr_db < cfg.min_snr_db:
            degraded_reasons.append("background_noise")

    if not insufficient_reasons:
        if active_speech_sec < cfg.min_speech_duration_sec or speech_ratio < cfg.min_speech_ratio:
            insufficient_reasons.append("insufficient_speech_activity")
        elif active_speech_sec < cfg.good_speech_duration_sec or speech_ratio < cfg.good_speech_ratio:
            degraded_reasons.append("limited_speech_activity")

    if insufficient_reasons:
        quality: QualityCategory = "insufficient"
        reasons = tuple(insufficient_reasons + degraded_reasons)
    elif degraded_reasons:
        quality = "degraded"
        reasons = tuple(degraded_reasons)
    else:
        quality = "good"
        reasons = ()

    return QualityReport(
        quality=quality,
        duration_sec=duration_sec,
        active_speech_sec=active_speech_sec,
        speech_ratio=speech_ratio,
        rms=rms,
        peak=peak,
        clipping_ratio=clipping_ratio,
        estimated_snr_db=snr_db,
        spectral_flatness=flatness,
        speech_band_ratio=speech_band_ratio,
        reasons=reasons,
    )


def assess_quality(
    wave: np.ndarray,
    sr: int,
    thresholds: QualityThresholds | None = None,
) -> QualityCategory:
    """Assess signal usability and return 'good' | 'degraded' | 'insufficient'."""
    return assess_quality_report(wave, sr, thresholds=thresholds).quality
