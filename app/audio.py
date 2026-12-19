"""Audio loading, validation, decoding, normalization, and quality assessment helpers.

Designed to be reusable across HTTP multipart uploads (`POST /analyze`),
future WebSocket chunked streaming, and multiple downstream models (language,
gender, etc.) without writing permanent files to disk or coupling to ML runtime code.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np
from scipy import signal

logger = logging.getLogger(__name__)

TARGET_SR = 16000
MAX_AUDIO_BYTES = int(os.getenv("MAX_AUDIO_BYTES", str(25 * 1024 * 1024)))  # 25 MB default
FFMPEG_TIMEOUT_SECONDS = float(os.getenv("FFMPEG_TIMEOUT_SECONDS", "15.0"))

_MIN_AUDIO_DURATION_SEC = 0.5
_GOOD_AUDIO_DURATION_SEC = 1.5
_SILENCE_RMS_THRESHOLD = 1e-4
_QUIET_RMS_THRESHOLD = 0.005
_CLIPPING_AMPLITUDE = 0.99
_MAX_CLIPPING_RATIO = 0.15
_DEGRADED_CLIPPING_RATIO = 0.01
_MIN_SNR_DB = 8.0

_NON_AUDIO_MAGIC_PREFIXES: tuple[bytes, ...] = (
    b"\x89PNG\x0d\x0a\x1a\x0a",  # PNG image
    b"\xff\xd8\xff",             # JPEG image
    b"GIF87a",             # GIF image
    b"GIF89a",             # GIF image
    b"%PDF-",              # PDF document
    b"PK\x03\x04",         # ZIP / Office archive
    b"\x7fELF",            # ELF binary
    b"<!DOCTYPE",          # HTML
    b"<html",              # HTML
    b"<svg",               # SVG
    b"<?xml",              # XML
)


class AudioValidationError(ValueError):
    """Raised when uploaded bytes or waveforms cannot be validated or decoded."""


class EmptyAudioError(AudioValidationError):
    """Raised when uploaded audio payload is empty."""


class AudioTooLargeError(AudioValidationError):
    """Raised when uploaded audio exceeds the maximum allowed byte size."""


class UnsupportedAudioError(AudioValidationError):
    """Raised when uploaded bytes are not a supported audio format."""


class CorruptedAudioError(AudioValidationError):
    """Raised when an audio container/stream is corrupted or truncated."""


class InvalidWaveformError(AudioValidationError):
    """Raised when a waveform array has invalid shape, dtype, sample rate, or non-finite values."""


@dataclass(frozen=True, slots=True)
class AudioData:
    """Standardized 16 kHz mono float32 waveform and acoustic metadata."""

    waveform: np.ndarray
    sample_rate: int
    duration_sec: float
    quality: str
    num_samples: int = 0
    channels: int = 1
    rms: float = 0.0
    peak: float = 0.0


def _has_known_non_audio_magic(raw: bytes) -> bool:
    head = raw[:64]
    stripped = head.lstrip()
    if any(head.startswith(prefix) for prefix in _NON_AUDIO_MAGIC_PREFIXES):
        return True
    if any(stripped.lower().startswith(prefix.lower()) for prefix in (b"<!doctype", b"<html", b"<svg", b"<?xml")):
        return True
    # Reject plain JSON/text payloads quickly when no binary audio magic exists
    if stripped.startswith((b"{", b"[")) and b"\x00" not in head:
        return True
    return False


def _is_mp4_or_m4a(raw: bytes) -> bool:
    return len(raw) >= 12 and raw[4:8] == b"ftyp"


def _is_streaming_wav(raw: bytes) -> bool:
    return len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE" and raw[4:8] == b"\xff\xff\xff\xff"


def _ensure_ffmpeg_available() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg executable not found on PATH")
    return ffmpeg_bin


def _build_ffmpeg_command(input_target: str, target_sr: int, strict: bool = True) -> list[str]:
    cmd = [
        _ensure_ffmpeg_available(),
        "-hide_banner",
        "-loglevel",
        "error",
    ]
    if strict:
        cmd.append("-xerror")
    cmd.extend(
        [
            "-i",
            input_target,
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-c:a",
            "pcm_f32le",
            "-ar",
            str(target_sr),
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    return cmd


def _decode_via_temp_file(raw: bytes, target_sr: int) -> subprocess.CompletedProcess[bytes]:
    """Decode seekable containers (e.g. non-faststart M4A) via an ephemeral temp file."""
    fd, temp_path = tempfile.mkstemp(prefix="voice_attr_", suffix=".audio")
    try:
        os.chmod(temp_path, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        return subprocess.run(
            _build_ffmpeg_command(temp_path, target_sr=target_sr, strict=True),
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
            check=False,
        )
    finally:
        try:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
        except OSError:
            logger.warning("Failed to remove temporary decode file", exc_info=True)


def validate_audio_bytes(raw: bytes, max_bytes: int = MAX_AUDIO_BYTES) -> None:
    """Validate raw byte payload size and reject obvious non-audio content."""
    if not raw:
        raise EmptyAudioError("Uploaded audio payload is empty")
    if len(raw) > max_bytes:
        raise AudioTooLargeError(f"Uploaded audio exceeds maximum size of {max_bytes} bytes")
    if _has_known_non_audio_magic(raw):
        raise UnsupportedAudioError("Uploaded content is not a supported audio format")


def _to_float32_samples(wave: np.ndarray) -> np.ndarray:
    """Convert supported integer or floating PCM samples to nominal [-1.0, 1.0] float32."""
    if not isinstance(wave, np.ndarray):
        raise InvalidWaveformError("Waveform must be a numpy.ndarray")
    if wave.size == 0:
        raise InvalidWaveformError("Waveform is empty")
    if wave.ndim not in (1, 2):
        raise InvalidWaveformError(f"Waveform must be 1D or 2D, got {wave.ndim}D")

    dtype = wave.dtype
    if dtype == np.uint8:
        return ((wave.astype(np.float32) - 128.0) / 128.0)
    if dtype == np.int8:
        return wave.astype(np.float32) / 128.0
    if dtype == np.int16:
        return wave.astype(np.float32) / 32768.0
    if dtype == np.int32:
        return wave.astype(np.float32) / 2147483648.0
    if np.issubdtype(dtype, np.floating):
        if not np.isfinite(wave).all():
            raise InvalidWaveformError("Waveform contains NaN or Inf values")
        out = wave.astype(np.float32, copy=False)
        if not np.isfinite(out).all():
            raise InvalidWaveformError("Waveform overflows float32 finite range")
        return out

    raise InvalidWaveformError(f"Unsupported waveform dtype: {dtype}")


def _to_mono(wave: np.ndarray, channel_axis: int | None = None) -> np.ndarray:
    """Collapse stereo or multichannel waveforms to 1D mono by averaging channels."""
    if wave.ndim == 1:
        return wave
    if wave.ndim != 2:
        raise InvalidWaveformError(f"Expected 1D or 2D waveform, got {wave.ndim}D")

    if channel_axis is not None:
        axis = channel_axis % 2
    elif wave.shape[0] <= 16 and wave.shape[1] > wave.shape[0]:
        axis = 0  # (channels, samples)
    else:
        axis = 1  # (samples, channels)

    if wave.shape[axis] == 0:
        raise InvalidWaveformError("Waveform channel dimension is empty")
    if wave.shape[axis] == 1:
        return np.squeeze(wave, axis=axis)
    return np.mean(wave, axis=axis, dtype=np.float32)


def _resample_waveform(wave: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D mono waveform from `orig_sr` to `target_sr` using polyphase filtering."""
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    if max(up, down) <= 2000:
        resampled = signal.resample_poly(wave, up, down)
    else:
        num_out = max(1, int(round(wave.size * float(target_sr) / float(orig_sr))))
        resampled = signal.resample(wave, num_out)
    return np.asarray(resampled, dtype=np.float32)


def normalize_waveform(
    wave: np.ndarray,
    orig_sr: int,
    target_sr: int = TARGET_SR,
    channel_axis: int | None = None,
) -> tuple[np.ndarray, int]:
    """Standardize a waveform to mono float32 at `target_sr` in [-1.0, 1.0].

    Model-independent: skips resampling when `orig_sr == target_sr` and keeps
    quiet/silent signals unboosted so quality assessment remains accurate.
    """
    if orig_sr <= 0 or target_sr <= 0:
        raise InvalidWaveformError(f"Sample rates must be positive, got orig_sr={orig_sr}, target_sr={target_sr}")

    samples = _to_float32_samples(wave)
    mono = _to_mono(samples, channel_axis=channel_axis)

    if mono.size == 0 or not np.isfinite(mono).all():
        raise InvalidWaveformError("Waveform is empty or contains non-finite values")

    if orig_sr != target_sr:
        mono = _resample_waveform(mono, orig_sr=orig_sr, target_sr=target_sr)
        if mono.size == 0 or not np.isfinite(mono).all():
            raise InvalidWaveformError("Resampled waveform is empty or contains non-finite values")

    peak = float(np.max(np.abs(mono)))
    if peak > 1.2:
        # Unscaled floating-point PCM (e.g. [-32768.0, 32767.0]); scale down to [-1.0, 1.0]
        mono = mono / peak
    elif peak > 1.0:
        # Clamp minor resampling/filter overshoot cleanly without distorting quiet signals
        mono = np.clip(mono, -1.0, 1.0)

    return np.ascontiguousarray(mono, dtype=np.float32), target_sr


def load_audio(
    raw: bytes,
    target_sr: int = TARGET_SR,
    max_bytes: int = MAX_AUDIO_BYTES,
) -> tuple[np.ndarray, int]:
    """Validate and decode raw audio bytes into a standardized mono float32 waveform at `target_sr`.

    Uses FFmpeg over in-memory pipes (`pipe:0` / `pipe:1`) by default (decoding directly
    to mono `target_sr` float32 in one pass) and falls back to an immediately-deleted
    ephemeral file only for seekable containers (such as non-faststart M4A/MP4).
    """
    validate_audio_bytes(raw, max_bytes=max_bytes)
    if target_sr <= 0:
        raise InvalidWaveformError(f"target_sr must be positive, got {target_sr}")

    strict = not _is_streaming_wav(raw)
    try:
        result = subprocess.run(
            _build_ffmpeg_command("pipe:0", target_sr=target_sr, strict=strict),
            input=raw,
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
            check=False,
        )
        if result.returncode != 0 and _is_mp4_or_m4a(raw):
            result = _decode_via_temp_file(raw, target_sr=target_sr)
    except subprocess.TimeoutExpired as exc:
        raise CorruptedAudioError("Audio decoding timed out") from exc

    if result.returncode != 0:
        err_msg = result.stderr.decode("utf-8", errors="replace").strip()
        if "Stream map" in err_msg and "matches no streams" in err_msg:
            raise UnsupportedAudioError("Input contains no audio stream")
        if "Invalid data found" in err_msg and len(raw) < 64:
            raise UnsupportedAudioError("Uploaded content is not valid audio")
        raise CorruptedAudioError(f"Failed to decode audio stream: {err_msg or 'unknown error'}")

    pcm_bytes = result.stdout
    if not pcm_bytes or len(pcm_bytes) % 4 != 0:
        raise CorruptedAudioError("Decoded audio stream produced no valid PCM samples")

    raw_waveform = np.frombuffer(pcm_bytes, dtype=np.float32).copy()
    try:
        return normalize_waveform(raw_waveform, orig_sr=target_sr, target_sr=target_sr)
    except InvalidWaveformError as exc:
        raise CorruptedAudioError(str(exc)) from exc


def _spectral_flatness(wave: np.ndarray) -> float:
    """Compute Wiener entropy (geometric/arithmetic mean of power spectrum) in [0, 1]."""
    n = min(wave.size, 32768)
    if n < 16:
        return 1.0
    segment = wave[:n].astype(np.float64)
    window = np.hanning(n)
    spectrum = np.abs(np.fft.rfft(segment * window)) ** 2
    if spectrum.size == 0 or float(np.mean(spectrum)) <= 1e-18:
        return 1.0
    psd = np.maximum(spectrum, 1e-18)
    geom_mean = float(np.exp(np.mean(np.log(psd))))
    arith_mean = float(np.mean(psd))
    return float(min(1.0, geom_mean / arith_mean))


def _is_noisy_signal(wave: np.ndarray, sr: int) -> bool:
    frame_len = max(1, int(0.02 * sr))  # 20 ms frames
    n_frames = wave.size // frame_len
    if n_frames >= 5:
        frames = wave[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
        noise_floor = float(np.percentile(frame_rms, 10))
        speech_level = float(np.percentile(frame_rms, 90))
        # When silent/quiet gaps exist, require >= MIN_SNR_DB above noise floor;
        # when signal is continuous (no quiet gaps), fall through to spectral flatness.
        has_quiet_gaps = noise_floor < 0.5 * speech_level
        if has_quiet_gaps and speech_level > _SILENCE_RMS_THRESHOLD:
            snr_db = float(20.0 * np.log10((speech_level + 1e-9) / (noise_floor + 1e-9)))
            if snr_db < _MIN_SNR_DB:
                return True

    return _spectral_flatness(wave) > 0.45


def assess_quality(wave: np.ndarray, sr: int) -> str:
    """Assess signal usability and return 'good' | 'degraded' | 'insufficient'."""
    if wave.size == 0 or sr <= 0 or not np.isfinite(wave).all():
        return "insufficient"

    duration_sec = float(wave.size) / float(sr)
    if duration_sec < _MIN_AUDIO_DURATION_SEC:
        return "insufficient"

    rms = float(np.sqrt(np.mean(np.square(wave, dtype=np.float64))))
    peak = float(np.max(np.abs(wave)))
    if rms < _SILENCE_RMS_THRESHOLD or peak < 5e-4:
        return "insufficient"

    clipping_ratio = float(np.mean(np.abs(wave) >= _CLIPPING_AMPLITUDE))
    if clipping_ratio > _MAX_CLIPPING_RATIO:
        return "insufficient"

    if (
        duration_sec < _GOOD_AUDIO_DURATION_SEC
        or rms < _QUIET_RMS_THRESHOLD
        or clipping_ratio > _DEGRADED_CLIPPING_RATIO
        or _is_noisy_signal(wave, sr)
    ):
        return "degraded"

    return "good"


def preprocess_waveform(
    wave: np.ndarray,
    orig_sr: int,
    target_sr: int = TARGET_SR,
    channel_axis: int | None = None,
) -> AudioData:
    """Standardize an in-memory waveform and compute quality + metadata.

    Reusable for WebSocket PCM streams or unit-level callers without re-decoding.
    """
    standardized, sr = normalize_waveform(
        wave,
        orig_sr=orig_sr,
        target_sr=target_sr,
        channel_axis=channel_axis,
    )
    quality = assess_quality(standardized, sr)
    duration_sec = float(standardized.size) / float(sr)
    rms = float(np.sqrt(np.mean(np.square(standardized, dtype=np.float64))))
    peak = float(np.max(np.abs(standardized)))
    return AudioData(
        waveform=standardized,
        sample_rate=sr,
        duration_sec=duration_sec,
        quality=quality,
        num_samples=int(standardized.size),
        channels=1,
        rms=rms,
        peak=peak,
    )


def ingest_audio(
    raw: bytes,
    target_sr: int = TARGET_SR,
    max_bytes: int = MAX_AUDIO_BYTES,
) -> AudioData:
    """Reusable pipeline: decode, standardize to 16 kHz mono float32, and assess quality."""
    waveform, sr = load_audio(raw, target_sr=target_sr, max_bytes=max_bytes)
    quality = assess_quality(waveform, sr)
    duration_sec = float(waveform.size) / float(sr)
    rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
    peak = float(np.max(np.abs(waveform)))
    return AudioData(
        waveform=waveform,
        sample_rate=sr,
        duration_sec=duration_sec,
        quality=quality,
        num_samples=int(waveform.size),
        channels=1,
        rms=rms,
        peak=peak,
    )
