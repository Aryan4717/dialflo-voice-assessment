"""Tests for health check, audio ingestion pipeline, and /analyze API contract."""
from __future__ import annotations

import glob
import io
import os
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
import uuid
import wave

from fastapi.testclient import TestClient
import numpy as np
import pytest
import torch

from app.audio import (
    CorruptedAudioError,
    EmptyAudioError,
    InvalidWaveformError,
    TARGET_SR,
    UnsupportedAudioError,
    assess_quality,
    ingest_audio,
    load_audio,
    normalize_waveform,
    preprocess_waveform,
)
import app.audio as audio_module
import app.main as main_module
from app.main import app
from app.models import AgeBracketAttribute, Attribute, GenderAttribute, LanguageAttribute
from app.quality import QualityThresholds, assess_quality_report

client = TestClient(app)


@pytest.fixture(autouse=True)
def _mock_predictor_for_ingestion_tests(monkeypatch):
    """Keep ingestion/quality tests deterministic and independent of model weight downloads."""
    monkeypatch.setattr(
        main_module.predictor,
        "predict_audio",
        lambda audio_data: {
            "gender": GenderAttribute(),
            "age_bracket": AgeBracketAttribute(),
            "language": LanguageAttribute(prediction="en", confidence=0.9),
        },
    )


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


def _make_speech_like_wav_bytes(duration_sec: float = 2.5, sr: int = 16000) -> bytes:
    """Synthesize a harmonic formant-like waveform with a natural pause."""
    n_samples = int(duration_sec * sr)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    speech = (
        0.24 * np.sin(2.0 * np.pi * 145.0 * t)
        + 0.16 * np.sin(2.0 * np.pi * 290.0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 580.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 1160.0 * t)
    )
    # Envelope modulation + brief pause to mimic natural syllable cadence
    speech *= 0.65 + 0.35 * np.sin(2.0 * np.pi * 3.0 * t)
    speech[int(0.8 * sr) : int(1.05 * sr)] = 0.0
    pcm16 = np.clip(speech * 32767.0, -32768, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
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
    assert expected_keys == set(body.keys())
    uuid.UUID(body["contact_id"])
    assert isinstance(body["processing_ms"], int) and body["processing_ms"] >= 0
    assert body["audio_quality"] in {"good", "degraded", "insufficient"}
    for attr_key in ("gender", "age_bracket", "language"):
        assert set(body[attr_key].keys()) == {"prediction", "confidence"}
    assert body["gender"]["prediction"] in {"male", "female", "unknown"}
    assert 0.0 <= body["gender"]["confidence"] <= 1.0
    assert body["age_bracket"] == {"prediction": "unknown", "confidence": 0.0}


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

    # Clean speech-like harmonic signal with brief pause -> good
    clean_speech = (
        0.25 * np.sin(2.0 * np.pi * 150.0 * t_long)
        + 0.15 * np.sin(2.0 * np.pi * 300.0 * t_long)
        + 0.10 * np.sin(2.0 * np.pi * 600.0 * t_long)
    ).astype(np.float32)
    clean_speech[sr // 2 : int(0.75 * sr)] = 0.0  # natural 250ms pause
    clean_report = assess_quality_report(clean_speech, sr)
    assert clean_report.quality == "good"
    assert clean_report.active_speech_sec >= 1.5
    assert clean_report.reasons == ()

    # Short (0.8s) -> degraded
    short_report = assess_quality_report(clean_speech[: int(0.8 * sr)], sr)
    assert short_report.quality == "degraded"
    assert "short_duration" in short_report.reasons

    # Too short (0.2s) -> insufficient
    assert assess_quality(clean_speech[: int(0.2 * sr)], sr) == "insufficient"

    # Silence and near-silence -> insufficient
    assert assess_quality(np.zeros(2 * sr, dtype=np.float32), sr) == "insufficient"
    near_silence = (5e-5 * np.sin(2.0 * np.pi * 220.0 * t_long)).astype(np.float32)
    assert assess_quality(near_silence, sr) == "insufficient"

    # Very low-volume (quiet) speech -> degraded
    quiet_speech = clean_speech * 0.01  # rms ~ 0.002
    quiet_report = assess_quality_report(quiet_speech, sr)
    assert quiet_report.quality == "degraded"
    assert "low_volume" in quiet_report.reasons

    # Moderate clipping (~3% of samples) -> degraded
    mod_clipped = clean_speech.copy()
    mod_clipped[: int(0.03 * mod_clipped.size)] = 1.0
    mod_clip_report = assess_quality_report(mod_clipped, sr)
    assert mod_clip_report.quality == "degraded"
    assert "moderate_clipping" in mod_clip_report.reasons

    # Severe clipping (>15% of samples) -> insufficient
    clipped = np.ones(2 * sr, dtype=np.float32)
    assert assess_quality(clipped, sr) == "insufficient"

    # Speech with significant background noise (low SNR) -> degraded
    rng = np.random.default_rng(42)
    noisy_speech = (clean_speech + 0.12 * rng.standard_normal(2 * sr)).astype(np.float32)
    noisy_report = assess_quality_report(noisy_speech, sr)
    assert noisy_report.quality == "degraded"
    assert "background_noise" in noisy_report.reasons

    # Pure wideband white noise (no speech structure) -> insufficient
    white_noise = (0.2 * rng.standard_normal(2 * sr)).astype(np.float32)
    white_report = assess_quality_report(white_noise, sr)
    assert white_report.quality == "insufficient"
    assert "extremely_noisy_broadband" in white_report.reasons

    # Mostly silence with only a 0.2s burst -> insufficient speech activity
    sparse = np.zeros(2 * sr, dtype=np.float32)
    sparse[: int(0.2 * sr)] = clean_speech[: int(0.2 * sr)]
    sparse_report = assess_quality_report(sparse, sr)
    assert sparse_report.quality == "insufficient"
    assert "insufficient_speech_activity" in sparse_report.reasons

    # Sub-bass 30 Hz hum outside speech band -> insufficient
    hum = (0.3 * np.sin(2.0 * np.pi * 30.0 * t_long)).astype(np.float32)
    hum_report = assess_quality_report(hum, sr)
    assert hum_report.quality == "insufficient"
    assert "out_of_speech_band" in hum_report.reasons


def test_quality_thresholds_are_configurable(monkeypatch):
    sr = TARGET_SR
    t = np.arange(int(2.0 * sr), dtype=np.float32) / sr
    tone = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    assert assess_quality(tone, sr) == "good"

    strict = QualityThresholds(good_duration_sec=3.0)
    assert assess_quality(tone, sr, thresholds=strict) == "degraded"

    monkeypatch.setenv("QUALITY_GOOD_DURATION_SEC", "2.5")
    env_cfg = QualityThresholds.from_env()
    assert env_cfg.good_duration_sec == 2.5
    assert assess_quality(tone, sr, thresholds=env_cfg) == "degraded"


def test_insufficient_audio_does_not_call_predictor(monkeypatch):
    predict_calls = 0

    def _spy_predict(*args, **kwargs):
        nonlocal predict_calls
        predict_calls += 1
        return {
            "gender": Attribute(),
            "age_bracket": Attribute(),
            "language": Attribute(),
        }

    monkeypatch.setattr(main_module.predictor, "predict", _spy_predict)
    monkeypatch.setattr(main_module.predictor, "predict_audio", _spy_predict)

    # Silence WAV
    silent_wav = _make_wav_bytes(duration_sec=2.0, amplitude=0.0)
    res_silent = client.post("/analyze", files={"audio": ("silent.wav", silent_wav, "audio/wav")})
    assert res_silent.status_code == 200
    assert res_silent.json()["audio_quality"] == "insufficient"

    # Too-short WAV
    short_wav = _make_wav_bytes(duration_sec=0.2)
    res_short = client.post("/analyze", files={"audio": ("short.wav", short_wav, "audio/wav")})
    assert res_short.status_code == 200
    assert res_short.json()["audio_quality"] == "insufficient"

    # Corrupted WAV
    res_corrupt = client.post("/analyze", files={"audio": ("bad.wav", silent_wav[:100], "audio/wav")})
    assert res_corrupt.status_code == 200
    assert res_corrupt.json()["audio_quality"] == "insufficient"

    assert predict_calls == 0


@pytest.mark.parametrize("orig_sr", [8000, 11025, 16000, 22050, 44100, 48000, 96000])
def test_wav_sample_rates_convert_to_16khz_mono(orig_sr):
    wav_bytes = _make_wav_bytes(duration_sec=2.0, sr=orig_sr, channels=1)
    data = ingest_audio(wav_bytes)
    assert data.sample_rate == TARGET_SR
    assert data.channels == 1
    assert data.waveform.dtype == np.float32
    assert data.waveform.ndim == 1
    assert data.num_samples == data.waveform.size
    assert abs(data.duration_sec - 2.0) < 0.05
    assert data.quality == "good"


def test_stereo_and_multichannel_collapse_to_mono():
    # Stereo WAV via FFmpeg ingestion
    stereo_wav = _make_wav_bytes(duration_sec=2.0, sr=48000, channels=2)
    stereo_data = ingest_audio(stereo_wav)
    assert stereo_data.sample_rate == TARGET_SR
    assert stereo_data.channels == 1
    assert stereo_data.waveform.ndim == 1

    # In-memory multichannel arrays: (samples, channels) and (channels, samples)
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    ch1 = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    ch2 = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    ch3 = np.zeros_like(t)

    samples_first = np.column_stack([ch1, ch2, ch3])  # (96000, 3)
    channels_first = np.vstack([ch1, ch2, ch3])        # (3, 96000)

    d1 = preprocess_waveform(samples_first, orig_sr=sr)
    d2 = preprocess_waveform(channels_first, orig_sr=sr)

    assert d1.sample_rate == TARGET_SR
    assert d1.channels == 1
    assert d1.num_samples == 2 * TARGET_SR
    assert abs(d1.duration_sec - 2.0) < 0.01
    assert d1.quality == "good"
    assert np.allclose(d1.waveform, d2.waveform, atol=1e-5)


def test_different_sample_formats_and_amplitude_ranges():
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    base = 0.5 * np.sin(2.0 * np.pi * 300.0 * t)

    int16_wave = np.round(base * 32767.0).astype(np.int16)
    int32_wave = np.round(base * 2147483647.0).astype(np.int32)
    uint8_wave = np.round(base * 127.0 + 128.0).astype(np.uint8)
    float64_wave = base.astype(np.float64)
    unscaled_float = (base * 1000.0).astype(np.float32)
    overshoot_float = (base * 2.1).astype(np.float32)  # peak = 1.05

    for arr in (int16_wave, int32_wave, uint8_wave, float64_wave, unscaled_float, overshoot_float):
        norm, out_sr = normalize_waveform(arr, orig_sr=sr, target_sr=TARGET_SR)
        assert out_sr == TARGET_SR
        assert norm.dtype == np.float32
        assert norm.ndim == 1
        assert norm.flags["C_CONTIGUOUS"]
        assert np.isfinite(norm).all()
        assert float(np.max(np.abs(norm))) <= 1.0


def test_avoids_unnecessary_resampling_when_already_16khz(monkeypatch):
    called = False

    def _fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("Resampling should not be invoked when orig_sr == target_sr")

    monkeypatch.setattr(audio_module, "_resample_waveform", _fail_if_called)

    # Both direct normalize_waveform(orig_sr=16000) and ingest_audio (FFmpeg outputs 16kHz directly)
    wave_16k = 0.3 * np.sin(2.0 * np.pi * 440.0 * np.arange(32000, dtype=np.float32) / 16000.0)
    data = preprocess_waveform(wave_16k, orig_sr=16000)
    assert data.sample_rate == 16000
    assert not called

    wav_bytes = _make_wav_bytes(duration_sec=2.0, sr=44100)
    ingested = ingest_audio(wav_bytes)
    assert ingested.sample_rate == 16000
    assert not called


def test_extremely_short_waveform_handled_safely():
    # Valid 50ms WAV upload -> decoded cleanly, flagged insufficient, no crash
    short_wav = _make_wav_bytes(duration_sec=0.05, sr=44100)
    data = ingest_audio(short_wav)
    assert data.sample_rate == TARGET_SR
    assert data.quality == "insufficient"
    assert data.duration_sec < 0.1
    assert data.num_samples == data.waveform.size

    res = client.post("/analyze", files={"audio": ("short.wav", short_wav, "audio/wav")})
    assert res.status_code == 200
    assert res.json()["audio_quality"] == "insufficient"


def test_invalid_waveforms_raise_invalid_waveform_error():
    sr = 16000
    valid = np.zeros(1000, dtype=np.float32)

    with pytest.raises(InvalidWaveformError):
        normalize_waveform(np.array([], dtype=np.float32), orig_sr=sr)

    with pytest.raises(InvalidWaveformError):
        normalize_waveform(np.array(0.5, dtype=np.float32), orig_sr=sr)  # 0D

    with pytest.raises(InvalidWaveformError):
        normalize_waveform(np.zeros((2, 2, 100), dtype=np.float32), orig_sr=sr)  # 3D

    nan_wave = valid.copy()
    nan_wave[10] = np.nan
    with pytest.raises(InvalidWaveformError):
        normalize_waveform(nan_wave, orig_sr=sr)

    inf_wave = valid.copy()
    inf_wave[10] = np.inf
    with pytest.raises(InvalidWaveformError):
        normalize_waveform(inf_wave, orig_sr=sr)

    with pytest.raises(InvalidWaveformError):
        normalize_waveform(valid, orig_sr=0)

    with pytest.raises(InvalidWaveformError):
        normalize_waveform(valid, orig_sr=sr, target_sr=-16000)

    with pytest.raises(InvalidWaveformError):
        normalize_waveform(np.array(["a", "b"]), orig_sr=sr)


def test_analyze_contact_id_validation_and_generation():
    wav_bytes = _make_wav_bytes(duration_sec=2.0)
    custom_id = str(uuid.uuid4())

    res_valid = client.post(
        "/analyze",
        files={"audio": ("sample.wav", wav_bytes, "audio/wav")},
        data={"contact_id": custom_id},
    )
    assert res_valid.status_code == 200
    body = res_valid.json()
    _assert_contract_shape(body)
    assert body["contact_id"] == custom_id
    assert body["language"] == {"prediction": "en", "confidence": 0.9}

    res_invalid = client.post(
        "/analyze",
        files={"audio": ("sample.wav", wav_bytes, "audio/wav")},
        data={"contact_id": "not-a-uuid"},
    )
    assert res_invalid.status_code == 422


def test_analyze_offloads_inference_off_event_loop_thread(monkeypatch):
    worker_threads: list[int] = []
    main_thread_id = threading.get_ident()

    def _spy_predict_audio(audio_data):
        worker_threads.append(threading.get_ident())
        return {
            "gender": GenderAttribute(),
            "age_bracket": AgeBracketAttribute(),
            "language": LanguageAttribute(prediction="en", confidence=0.87),
        }

    monkeypatch.setattr(main_module.predictor, "predict_audio", _spy_predict_audio)
    wav_bytes = _make_wav_bytes(duration_sec=2.0)
    res = client.post("/analyze", files={"audio": ("sample.wav", wav_bytes, "audio/wav")})
    assert res.status_code == 200
    assert len(worker_threads) == 1
    assert worker_threads[0] != main_thread_id
    assert res.json()["language"] == {"prediction": "en", "confidence": 0.87}


def test_analyze_valid_ogg_opus():
    ogg_bytes = _transcode_via_ffmpeg(_make_speech_like_wav_bytes(), "ogg", ["-c:a", "libopus"])
    res = client.post("/analyze", files={"audio": ("recording.ogg", ogg_bytes, "audio/ogg")})
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["audio_quality"] == "good"


def test_analyze_successful_language_prediction_with_mocked_model(monkeypatch):
    class _MockSpeechBrainModel:
        def __init__(self):
            self.hparams = SimpleNamespace(
                label_encoder=SimpleNamespace(ind2lab={20: "en: English", 21: "es: Spanish"})
            )

        def classify_batch(self, wavs: torch.Tensor):
            time.sleep(0.015)  # verify processing_ms captures real elapsed time
            probs = torch.full((1, 107), 0.0005, dtype=torch.float32)
            probs[0, 20] = 0.895
            out_prob = torch.log(probs)
            score = torch.tensor([out_prob[0, 20].item()], dtype=torch.float32)
            index = torch.tensor([20], dtype=torch.long)
            return out_prob, score, index, ["en: English"]

    # Restore real Predictor.predict_audio so LanguageIdentifier executes against the mocked classifier
    monkeypatch.setattr(
        main_module.predictor,
        "predict_audio",
        main_module.Predictor.predict_audio.__get__(main_module.predictor, main_module.Predictor),
    )
    monkeypatch.setattr(
        main_module.predictor.language_identifier,
        "_classifier",
        _MockSpeechBrainModel(),
    )
    monkeypatch.setattr(main_module.predictor.gender_classifier, "_load_error", "mocked_offline")

    speech_wav = _make_speech_like_wav_bytes(duration_sec=2.5)
    res = client.post("/analyze", files={"audio": ("speech.wav", speech_wav, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["audio_quality"] == "good"
    assert body["language"]["prediction"] == "en"
    assert abs(body["language"]["confidence"] - 0.895) < 1e-3
    assert body["processing_ms"] >= 10


def test_analyze_model_inference_failure_fails_gracefully(monkeypatch):
    class _BrokenClassifier:
        def classify_batch(self, wavs: torch.Tensor):
            raise RuntimeError("inference kernel error")

    monkeypatch.setattr(
        main_module.predictor,
        "predict_audio",
        main_module.Predictor.predict_audio.__get__(main_module.predictor, main_module.Predictor),
    )
    monkeypatch.setattr(
        main_module.predictor.language_identifier,
        "_classifier",
        _BrokenClassifier(),
    )
    monkeypatch.setattr(main_module.predictor.gender_classifier, "_load_error", "mocked_offline")

    res = client.post(
        "/analyze",
        files={"audio": ("speech.wav", _make_speech_like_wav_bytes(), "audio/wav")},
    )
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["audio_quality"] == "good"
    assert body["language"] == {"prediction": "unknown", "confidence": 0.0}


def test_analyze_invalid_response_data_from_model_is_sanitized(monkeypatch):
    monkeypatch.setattr(
        main_module.predictor,
        "predict_audio",
        lambda _audio: {
            "gender": {"prediction": "invalid_gender", "confidence": 0.7},
            "age_bracket": {"prediction": "unknown", "confidence": 0.0},
            "language": {"prediction": "en", "confidence": float("nan")},
            "leaked_internal": "should_not_appear",
        },
    )

    res = client.post(
        "/analyze",
        files={"audio": ("speech.wav", _make_speech_like_wav_bytes(), "audio/wav")},
    )
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["language"] == {"prediction": "unknown", "confidence": 0.0}
    assert "leaked_internal" not in body

