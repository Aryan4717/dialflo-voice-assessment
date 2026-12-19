"""Tests for health check, audio ingestion pipeline, and /analyze API contract."""
from __future__ import annotations

import glob
import io
import os
import subprocess
import tempfile
import wave

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.audio import (
    CorruptedAudioError,
    EmptyAudioError,
    TARGET_SR,
    UnsupportedAudioError,
    assess_quality,
    ingest_audio,
    load_audio,
)
import app.main as main_module
from app.main import app

client = TestClient(app)


def _make_wav_bytes(
    duration_sec: float = 2.0,
    sr: int = 44100,
    channels: int = 1,
    amplitude: float = 0.5,
    freq: float = 440.0,
) -> bytes:
    n_samples = int(duration_sec * sr)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    mono = amplitude * np.sin(2.0 * np.pi * freq * t)
    if channels > 1:
        signal = np.column_stack([mono] * channels).reshape(-1)
    else:
        signal = mono
    pcm16 = np.clip(signal * 32767.0, -32768, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _transcode_via_ffmpeg(wav_bytes: bytes, output_ext: str, extra_args: list[str]) -> bytes:
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "in.wav")
        out_path = os.path.join(tmpdir, f"out.{output_ext}")
        with open(in_path, "wb") as fh:
            fh.write(wav_bytes)
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", in_path, *extra_args, out_path],
            check=True,
        )
        with open(out_path, "rb") as fh:
            return fh.read()


def _make_png_bytes() -> bytes:
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=red:s=16x16:d=0.1",
            "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    return proc.stdout


def _make_silent_video_mp4_bytes() -> bytes:
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "video_only.mp4")
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=16x16:d=0.5",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", out_path,
            ],
            check=True,
        )
        with open(out_path, "rb") as fh:
            return fh.read()


def _assert_contract_shape(body: dict) -> None:
    expected_keys = {"contact_id", "gender", "age_bracket", "language", "processing_ms", "audio_quality"}
    assert expected_keys <= body.keys()
    assert body["audio_quality"] in {"good", "degraded", "insufficient"}
    for attr_key in ("gender", "age_bracket", "language"):
        assert set(body[attr_key].keys()) == {"prediction", "confidence"}


def test_healthz():
    res = client.get("/healthz")
    assert res.status_code == 200
    assert res.json()["ok"] is True


def test_analyze_valid_wav():
    wav_bytes = _make_wav_bytes(duration_sec=2.0, sr=44100, channels=2)
    res = client.post("/analyze", files={"audio": ("sample.wav", wav_bytes, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["audio_quality"] == "good"


def test_analyze_valid_audio_ignores_misleading_filename_and_mime():
    wav_bytes = _make_wav_bytes(duration_sec=2.0)
    res = client.post(
        "/analyze",
        files={"audio": ("recording_without_audio_ext.bin", wav_bytes, "application/octet-stream")},
    )
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["audio_quality"] == "good"


def test_analyze_valid_mp3():
    mp3_bytes = _transcode_via_ffmpeg(_make_wav_bytes(duration_sec=2.0), "mp3", ["-c:a", "libmp3lame"])
    res = client.post("/analyze", files={"audio": ("sample.mp3", mp3_bytes, "audio/mpeg")})
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["audio_quality"] == "good"


def test_analyze_valid_m4a_and_no_temp_file_leak():
    m4a_bytes = _transcode_via_ffmpeg(_make_wav_bytes(duration_sec=2.0), "m4a", ["-c:a", "aac"])
    before = set(glob.glob(os.path.join(tempfile.gettempdir(), "voice_attr_*")))
    res = client.post("/analyze", files={"audio": ("sample.m4a", m4a_bytes, "audio/mp4")})
    after = set(glob.glob(os.path.join(tempfile.gettempdir(), "voice_attr_*")))
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["audio_quality"] == "good"
    assert after == before


def test_analyze_valid_webm_opus():
    webm_bytes = _transcode_via_ffmpeg(_make_wav_bytes(duration_sec=2.0), "webm", ["-c:a", "libopus"])
    res = client.post("/analyze", files={"audio": ("recording.webm", webm_bytes, "audio/webm")})
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["audio_quality"] == "good"


def test_analyze_empty_file_returns_insufficient():
    res = client.post("/analyze", files={"audio": ("empty.wav", b"", "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["audio_quality"] == "insufficient"


def test_analyze_missing_audio_field_returns_422():
    res = client.post("/analyze")
    assert res.status_code == 422


@pytest.mark.parametrize(
    ("filename", "content_type", "payload_fn"),
    [
        ("fake.wav", "audio/wav", lambda: b"plain text masquerading as wav"),
        ("fake.mp3", "audio/mpeg", lambda: b'{"not": "audio"}'),
        ("image.wav", "audio/wav", _make_png_bytes),
        ("silent_video.m4a", "audio/mp4", _make_silent_video_mp4_bytes),
    ],
)
def test_analyze_unsupported_or_non_audio_returns_insufficient(filename, content_type, payload_fn):
    res = client.post("/analyze", files={"audio": (filename, payload_fn(), content_type)})
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["audio_quality"] == "insufficient"


def test_analyze_corrupted_recordings_return_insufficient():
    wav_bytes = _make_wav_bytes(duration_sec=2.0)
    mp3_bytes = _transcode_via_ffmpeg(wav_bytes, "mp3", ["-c:a", "libmp3lame"])
    m4a_bytes = _transcode_via_ffmpeg(wav_bytes, "m4a", ["-c:a", "aac"])

    corrupt_samples = [
        ("header_only.wav", wav_bytes[:44], "audio/wav"),
        ("truncated.wav", wav_bytes[:120], "audio/wav"),
        ("corrupt.mp3", mp3_bytes[:64] + b"\xff\x00\xab\xcd" * 100, "audio/mpeg"),
        ("corrupt.m4a", m4a_bytes[:120], "audio/mp4"),
    ]
    for filename, payload, mime in corrupt_samples:
        res = client.post("/analyze", files={"audio": (filename, payload, mime)})
        assert res.status_code == 200
        body = res.json()
        _assert_contract_shape(body)
        assert body["audio_quality"] == "insufficient"


def test_analyze_oversized_upload_returns_413(monkeypatch):
    monkeypatch.setattr(main_module, "MAX_AUDIO_BYTES", 512)
    wav_bytes = _make_wav_bytes(duration_sec=1.0)
    res = client.post("/analyze", files={"audio": ("big.wav", wav_bytes, "audio/wav")})
    assert res.status_code == 413


def test_audio_module_reusable_pipeline_and_errors():
    wav_bytes = _make_wav_bytes(duration_sec=2.0, sr=48000, channels=2)
    data = ingest_audio(wav_bytes)
    assert data.sample_rate == TARGET_SR
    assert data.waveform.dtype == np.float32
    assert data.waveform.ndim == 1
    assert data.quality == "good"
    assert abs(data.duration_sec - 2.0) < 0.05

    wave_arr, sr = load_audio(wav_bytes)
    assert sr == TARGET_SR
    assert wave_arr.shape == data.waveform.shape

    with pytest.raises(EmptyAudioError):
        ingest_audio(b"")

    with pytest.raises(UnsupportedAudioError):
        ingest_audio(_make_png_bytes())

    with pytest.raises(CorruptedAudioError):
        ingest_audio(wav_bytes[:120])


def test_assess_quality_tiers():
    sr = TARGET_SR
    t_long = np.arange(int(2.0 * sr), dtype=np.float32) / sr
    good_tone = 0.3 * np.sin(2.0 * np.pi * 220.0 * t_long).astype(np.float32)
    assert assess_quality(good_tone, sr) == "good"

    # Short (0.8s) -> degraded
    assert assess_quality(good_tone[: int(0.8 * sr)], sr) == "degraded"

    # Too short (0.2s) -> insufficient
    assert assess_quality(good_tone[: int(0.2 * sr)], sr) == "insufficient"

    # Silence -> insufficient
    assert assess_quality(np.zeros(2 * sr, dtype=np.float32), sr) == "insufficient"

    # Heavy clipping -> insufficient
    clipped = np.ones(2 * sr, dtype=np.float32)
    assert assess_quality(clipped, sr) == "insufficient"

    # Pure wideband white noise -> degraded
    rng = np.random.default_rng(42)
    white_noise = (0.2 * rng.standard_normal(2 * sr)).astype(np.float32)
    assert assess_quality(white_noise, sr) == "degraded"
