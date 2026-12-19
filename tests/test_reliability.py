"""Tests for /analyze error handling, timeouts, readiness probes, stage timings, and logging."""
from __future__ import annotations

import io
import logging
import time
import wave

from fastapi.testclient import TestClient
import numpy as np

from app.audio import AudioTimeoutError, ingest_audio
import app.main as main_module
from app.main import app
from app.models import AgeBracketAttribute, GenderAttribute, LanguageAttribute


def _make_wav_bytes(duration_sec: float = 2.0, sr: int = 16000) -> bytes:
    t = np.arange(int(duration_sec * sr), dtype=np.float64) / float(sr)
    pcm = np.round(0.3 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_readyz_reflects_model_readiness(monkeypatch):
    client = TestClient(app)

    monkeypatch.setattr(main_module.predictor.language_identifier, "_classifier", None)
    monkeypatch.setattr(main_module.predictor.gender_classifier, "_model", None)
    r_unavail = client.get("/readyz")
    assert r_unavail.status_code == 503
    assert r_unavail.json() == {
        "ready": False,
        "models": {"language": "unavailable", "gender": "unavailable"},
    }

    # Partial readiness (only language loaded) still reports 503 with exact model statuses
    monkeypatch.setattr(main_module.predictor.language_identifier, "_classifier", object())
    r_partial = client.get("/readyz")
    assert r_partial.status_code == 503
    assert r_partial.json() == {
        "ready": False,
        "models": {"language": "ready", "gender": "unavailable"},
    }

    monkeypatch.setattr(main_module.predictor.gender_classifier, "_model", object())
    r_ready = client.get("/readyz")
    assert r_ready.status_code == 200
    assert r_ready.json() == {
        "ready": True,
        "models": {"language": "ready", "gender": "ready"},
    }


def test_decode_timeout_returns_504_and_logs_reason(monkeypatch, caplog):
    def _timeout_ingest(*args, **kwargs):
        raise AudioTimeoutError("Audio decoding timed out")

    monkeypatch.setattr(main_module, "ingest_audio", _timeout_ingest)
    client = TestClient(app)

    with caplog.at_level(logging.INFO, logger="app.main"):
        res = client.post("/analyze", files={"audio": ("clip.wav", _make_wav_bytes(), "audio/wav")})

    assert res.status_code == 504
    assert res.json() == {"detail": "Audio processing timed out"}
    assert "reason=decode_timeout" in caplog.text


def test_ingest_async_timeout_returns_504(monkeypatch, caplog):
    def _slow_ingest(*args, **kwargs):
        time.sleep(0.2)
        return ingest_audio(*args, **kwargs)

    monkeypatch.setattr(main_module, "INGEST_TIMEOUT_SECONDS", 0.03)
    monkeypatch.setattr(main_module, "ingest_audio", _slow_ingest)
    client = TestClient(app)

    with caplog.at_level(logging.INFO, logger="app.main"):
        res = client.post("/analyze", files={"audio": ("clip.wav", _make_wav_bytes(), "audio/wav")})

    assert res.status_code == 504
    assert res.json() == {"detail": "Audio processing timed out"}
    assert "reason=ingest_timeout" in caplog.text


def test_inference_timeout_returns_504(monkeypatch, caplog):
    def _slow_predict(_audio):
        time.sleep(0.2)
        return {
            "gender": GenderAttribute(),
            "age_bracket": AgeBracketAttribute(),
            "language": LanguageAttribute(prediction="en", confidence=0.9),
        }

    monkeypatch.setattr(main_module, "INFERENCE_TIMEOUT_SECONDS", 0.03)
    monkeypatch.setattr(main_module.predictor, "predict_audio", _slow_predict)
    client = TestClient(app)

    with caplog.at_level(logging.INFO, logger="app.main"):
        res = client.post("/analyze", files={"audio": ("clip.wav", _make_wav_bytes(), "audio/wav")})

    assert res.status_code == 504
    assert res.json() == {"detail": "Language inference timed out"}
    assert "reason=inference_timeout" in caplog.text


def test_inference_exception_fails_gracefully_without_500(monkeypatch, caplog):
    def _exploding_predict(_audio):
        raise RuntimeError("secret internal failure")

    monkeypatch.setattr(main_module.predictor, "predict_audio", _exploding_predict)
    client = TestClient(app)

    with caplog.at_level(logging.INFO, logger="app.main"):
        res = client.post("/analyze", files={"audio": ("clip.wav", _make_wav_bytes(), "audio/wav")})

    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "good"
    assert body["language"] == {"prediction": "unknown", "confidence": 0.0}
    assert "reason=inference_exception" in caplog.text


def test_stage_timings_and_privacy_safe_logging(monkeypatch, caplog):
    monkeypatch.setattr(
        main_module.predictor,
        "predict_audio",
        lambda _audio: {
            "gender": GenderAttribute(),
            "age_bracket": AgeBracketAttribute(),
            "language": LanguageAttribute(prediction="en", confidence=0.92),
        },
    )
    wav_bytes = _make_wav_bytes(duration_sec=2.0)
    audio_data = ingest_audio(wav_bytes)
    assert audio_data.decode_ms >= 0
    assert audio_data.preprocess_ms >= 0

    sensitive_filename = "caller_john_doe_ssn_12345.wav"
    client = TestClient(app)
    with caplog.at_level(logging.INFO, logger="app.main"):
        res = client.post("/analyze", files={"audio": (sensitive_filename, wav_bytes, "audio/wav")})

    assert res.status_code == 200
    log_text = caplog.text
    assert "Request received" in log_text
    assert "Audio validation completed" in log_text
    assert "validation_ms=" in log_text
    assert "Audio preprocessing completed" in log_text
    assert "decode_ms=" in log_text
    assert "preprocess_ms=" in log_text
    assert "Inference completed" in log_text
    assert "inference_ms=" in log_text
    assert "Request completed" in log_text
    assert "processing_ms=" in log_text
    # Ensure caller filename / raw bytes are never logged
    assert sensitive_filename not in log_text
    assert "RIFF" not in log_text
