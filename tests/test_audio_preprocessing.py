"""Focused tests for the audio preprocessing and quality pipeline.

Every test uses deterministic synthetic audio fixtures and asserts actual
waveform properties (shape, dtype, contiguity, sample rate, RMS/peak,
dominant FFT frequency, clipping ratio, and temp-resource cleanup).
"""
from __future__ import annotations

import glob
import io
import os
import subprocess
import tempfile
import wave

import numpy as np
import pytest

from app.audio import (
    CorruptedAudioError,
    EmptyAudioError,
    InvalidWaveformError,
    TARGET_SR,
    UnsupportedAudioError,
    ingest_audio,
    normalize_waveform,
    preprocess_waveform,
)


def _make_mono_wav(
    duration_sec: float = 2.0,
    sr: int = 16000,
    amplitude: float = 0.5,
    freq: float = 440.0,
) -> bytes:
    n_samples = int(round(duration_sec * sr))
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    signal = amplitude * np.sin(2.0 * np.pi * freq * t)
    pcm16 = np.clip(np.round(signal * 32767.0), -32768, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _make_stereo_wav(
    left: np.ndarray,
    right: np.ndarray,
    sr: int = 44100,
) -> bytes:
    interleaved = np.column_stack([left, right]).reshape(-1)
    pcm16 = np.clip(np.round(interleaved * 32767.0), -32768, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _dominant_frequency_hz(waveform: np.ndarray, sr: int) -> float:
    spectrum = np.abs(np.fft.rfft(waveform.astype(np.float64) * np.hanning(waveform.size)))
    freqs = np.fft.rfftfreq(waveform.size, d=1.0 / float(sr))
    return float(freqs[int(np.argmax(spectrum))])


def _transcode_ffmpeg(wav_bytes: bytes, ext: str, args: list[str]) -> bytes:
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "in.wav")
        out_path = os.path.join(tmpdir, f"out.{ext}")
        with open(in_path, "wb") as fh:
            fh.write(wav_bytes)
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", in_path, *args, out_path],
            check=True,
        )
        with open(out_path, "rb") as fh:
            return fh.read()


def test_mono_wav_preserves_waveform_properties():
    wav_bytes = _make_mono_wav(duration_sec=2.0, sr=16000, amplitude=0.5, freq=440.0)
    data = ingest_audio(wav_bytes)

    assert data.sample_rate == TARGET_SR
    assert data.channels == 1
    assert data.waveform.ndim == 1
    assert data.waveform.dtype == np.float32
    assert data.waveform.flags["C_CONTIGUOUS"]
    assert np.isfinite(data.waveform).all()
    assert data.num_samples == data.waveform.size == 32000
    assert abs(data.duration_sec - 2.0) < 0.01
    # Expected RMS of 0.5-amplitude sine is 0.5 / sqrt(2) ~= 0.3536
    assert abs(data.rms - (0.5 / np.sqrt(2.0))) < 0.01
    assert abs(data.peak - 0.5) < 0.01
    assert abs(_dominant_frequency_hz(data.waveform, data.sample_rate) - 440.0) < 2.0
    assert data.quality == "good"


def test_stereo_wav_downmixes_channels_to_mono():
    sr = 44100
    t = np.arange(int(2.0 * sr), dtype=np.float64) / float(sr)
    tone = 0.6 * np.sin(2.0 * np.pi * 350.0 * t)

    # Asymmetric stereo: signal in left channel, silence in right -> FFmpeg uses
    # power-preserving 1/sqrt(2) stereo->mono downmix (peak ~ 0.6/sqrt(2) = 0.4243, rms ~ 0.30)
    asym_wav = _make_stereo_wav(tone, np.zeros_like(tone), sr=sr)
    asym_data = ingest_audio(asym_wav)
    assert asym_data.sample_rate == TARGET_SR
    assert asym_data.channels == 1
    assert asym_data.waveform.ndim == 1
    assert asym_data.waveform.dtype == np.float32
    assert abs(asym_data.num_samples - 32000) <= 64
    assert abs(asym_data.peak - (0.6 / np.sqrt(2.0))) < 0.02
    assert abs(asym_data.rms - 0.3) < 0.01
    assert abs(_dominant_frequency_hz(asym_data.waveform, asym_data.sample_rate) - 350.0) < 2.0

    # Anti-phase stereo (+tone, -tone) cancels out on mono averaging
    antiphase_wav = _make_stereo_wav(tone, -tone, sr=sr)
    antiphase_data = ingest_audio(antiphase_wav)
    assert antiphase_data.rms < 1e-4
    assert antiphase_data.quality == "insufficient"


@pytest.mark.parametrize("orig_sr", [8000, 11025, 16000, 22050, 44100, 48000, 96000])
def test_different_input_sample_rates_standardize_to_16khz(orig_sr):
    wav_bytes = _make_mono_wav(duration_sec=2.0, sr=orig_sr, amplitude=0.4, freq=500.0)
    data = ingest_audio(wav_bytes)

    assert data.sample_rate == TARGET_SR
    assert data.waveform.ndim == 1
    assert data.waveform.dtype == np.float32
    assert abs(data.num_samples - 32000) <= 64
    assert abs(data.duration_sec - 2.0) < 0.02
    assert abs(_dominant_frequency_hz(data.waveform, TARGET_SR) - 500.0) < 2.5
    assert abs(data.rms - (0.4 / np.sqrt(2.0))) < 0.02


@pytest.mark.parametrize("orig_sr", [8000, 22050, 44100, 48000])
def test_in_memory_resampling_preserves_duration_energy_and_frequency(orig_sr):
    duration_sec = 2.0
    t = np.arange(int(duration_sec * orig_sr), dtype=np.float32) / float(orig_sr)
    wave_in = (0.45 * np.sin(2.0 * np.pi * 620.0 * t)).astype(np.float32)

    data = preprocess_waveform(wave_in, orig_sr=orig_sr, target_sr=TARGET_SR)
    assert data.sample_rate == TARGET_SR
    assert data.waveform.shape == (int(duration_sec * TARGET_SR),)
    assert data.waveform.dtype == np.float32
    assert np.isfinite(data.waveform).all()
    assert float(np.max(np.abs(data.waveform))) <= 1.0
    assert abs(data.rms - (0.45 / np.sqrt(2.0))) < 0.01
    assert abs(_dominant_frequency_hz(data.waveform, TARGET_SR) - 620.0) < 2.0
    assert data.quality == "good"


@pytest.mark.parametrize("duration_sec", [0.05, 0.2, 0.45])
def test_very_short_recordings_preserve_shape_and_flag_insufficient(duration_sec):
    wav_bytes = _make_mono_wav(duration_sec=duration_sec, sr=44100, amplitude=0.5, freq=440.0)
    data = ingest_audio(wav_bytes)

    assert data.sample_rate == TARGET_SR
    assert data.waveform.ndim == 1
    assert data.waveform.dtype == np.float32
    expected_samples = int(round(duration_sec * TARGET_SR))
    assert abs(data.num_samples - expected_samples) <= 64
    assert data.quality == "insufficient"
    assert data.quality_report is not None
    assert "too_short" in data.quality_report.reasons


def test_silence_produces_near_zero_waveform_and_insufficient_quality():
    silent_wav = _make_mono_wav(duration_sec=2.0, sr=16000, amplitude=0.0)
    data = ingest_audio(silent_wav)

    assert data.sample_rate == TARGET_SR
    assert data.waveform.shape == (32000,)
    assert np.allclose(data.waveform, 0.0, atol=1e-5)
    assert data.rms < 1e-4
    assert data.peak < 5e-4
    assert data.quality == "insufficient"
    assert data.quality_report is not None
    assert "silence_or_near_silence" in data.quality_report.reasons


def test_low_amplitude_audio_is_not_boosted_and_flags_degraded():
    # Amplitude 0.003 -> RMS ~ 0.0021 (< 0.005 low-volume threshold, > 1e-4 silence threshold)
    low_wav = _make_mono_wav(duration_sec=2.0, sr=16000, amplitude=0.003, freq=300.0)
    data = ingest_audio(low_wav)

    assert data.sample_rate == TARGET_SR
    assert data.waveform.shape == (32000,)
    assert data.peak < 0.01  # must not be artificially peak-normalized up to 1.0
    assert 0.001 < data.rms < 0.005
    assert data.quality == "degraded"
    assert data.quality_report is not None
    assert "low_volume" in data.quality_report.reasons


def test_clipped_audio_detects_moderate_and_severe_clipping():
    sr = 16000
    t = np.arange(2 * sr, dtype=np.float64) / float(sr)
    base = 0.4 * np.sin(2.0 * np.pi * 250.0 * t)

    # Moderate clipping (~4% of samples at full-scale +1.0) -> degraded
    mod = base.copy()
    mod[: int(0.04 * mod.size)] = 1.0
    mod_wav = _make_stereo_wav(mod, mod, sr=sr)
    mod_data = ingest_audio(mod_wav)
    assert mod_data.peak >= 0.99
    assert mod_data.quality == "degraded"
    assert mod_data.quality_report is not None
    assert "moderate_clipping" in mod_data.quality_report.reasons

    # Severe clipping (>30% of samples saturated at +/-1.0) -> insufficient
    severe = np.clip(4.0 * np.sin(2.0 * np.pi * 250.0 * t), -1.0, 1.0)
    severe_wav = _make_stereo_wav(severe, severe, sr=sr)
    severe_data = ingest_audio(severe_wav)
    assert severe_data.peak >= 0.99
    assert severe_data.quality == "insufficient"
    assert severe_data.quality_report is not None
    assert "severe_clipping" in severe_data.quality_report.reasons


def test_corrupted_and_unsupported_inputs_raise_validation_errors():
    wav_bytes = _make_mono_wav(duration_sec=2.0, sr=44100)
    mp3_bytes = _transcode_ffmpeg(wav_bytes, "mp3", ["-c:a", "libmp3lame"])
    m4a_bytes = _transcode_ffmpeg(wav_bytes, "m4a", ["-c:a", "aac"])

    with pytest.raises(EmptyAudioError):
        ingest_audio(b"")

    with pytest.raises(CorruptedAudioError):
        ingest_audio(wav_bytes[:44])  # header only

    with pytest.raises(CorruptedAudioError):
        ingest_audio(wav_bytes[:120])  # truncated WAV

    with pytest.raises(CorruptedAudioError):
        ingest_audio(mp3_bytes[:64] + b"\xff\x00\xab\xcd" * 80)

    with pytest.raises(CorruptedAudioError):
        ingest_audio(m4a_bytes[:120])

    png_bytes = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=16x16:d=0.1",
            "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1",
        ],
        capture_output=True,
        check=True,
    ).stdout

    with pytest.raises(UnsupportedAudioError):
        ingest_audio(png_bytes)

    with pytest.raises(UnsupportedAudioError):
        ingest_audio(b'{"not": "audio"}')

    with pytest.raises(InvalidWaveformError):
        normalize_waveform(np.array([0.1, np.nan, 0.2], dtype=np.float32), orig_sr=16000)


def test_temporary_resources_cleaned_up_on_success_and_failure():
    wav_bytes = _make_mono_wav(duration_sec=2.0, sr=44100)
    m4a_bytes = _transcode_ffmpeg(wav_bytes, "m4a", ["-c:a", "aac"])

    before = set(glob.glob(os.path.join(tempfile.gettempdir(), "voice_attr_*")))

    # Successful M4A decode (uses ephemeral temp file fallback for non-faststart moov)
    data = ingest_audio(m4a_bytes)
    assert data.sample_rate == TARGET_SR
    assert data.waveform.dtype == np.float32
    assert data.quality == "good"

    after_success = set(glob.glob(os.path.join(tempfile.gettempdir(), "voice_attr_*")))
    assert after_success == before

    # Failed M4A decode (corrupted moov atom) must also clean up ephemeral temp file
    with pytest.raises(CorruptedAudioError):
        ingest_audio(m4a_bytes[:160])

    after_failure = set(glob.glob(os.path.join(tempfile.gettempdir(), "voice_attr_*")))
    assert after_failure == before
