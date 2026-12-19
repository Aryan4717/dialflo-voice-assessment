"""Tests for combined language + gender inference sharing one audio preprocessing pass."""
from __future__ import annotations

import io
import time
import wave

from fastapi.testclient import TestClient
import numpy as np
import pytest

import app.audio as audio_module
from app.audio import TARGET_SR, load_audio
from app.gender import GenderClassifier, GenderPrediction
from app.inference import Predictor, _validate_gender_attribute
from app.language import LanguageIdentifier, LanguagePrediction
import app.main as main_module
from app.main import app


def _make_wav_bytes(duration_sec: float = 2.0, sr: int = 44100) -> bytes:
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = 0.3 * np.sin(2.0 * np.pi * 220.0 * t)
    pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_combined_inference_shares_single_decode_and_measures_latency(monkeypatch):
    decode_calls = 0
    resample_calls = 0
    orig_load = audio_module.load_audio
    orig_resample = audio_module._resample_waveform

    def _spy_load(*args, **kwargs):
        nonlocal decode_calls
        decode_calls += 1
        return orig_load(*args, **kwargs)

    def _spy_resample(*args, **kwargs):
        nonlocal resample_calls
        resample_calls += 1
        return orig_resample(*args, **kwargs)

    monkeypatch.setattr(audio_module, "load_audio", _spy_load)
    monkeypatch.setattr(audio_module, "_resample_waveform", _spy_resample)

    lang_id = LanguageIdentifier()
    gender_clf = GenderClassifier()

    seen_lang_wave_ids: list[int] = []
    seen_gender_wave_ids: list[int] = []

    def _mock_lang(audio_data):
        seen_lang_wave_ids.append(id(audio_data.waveform))
        time.sleep(0.01)
        return LanguagePrediction(language="en", label="en: English", confidence=0.92, low_confidence=False)

    def _mock_gender(audio_data):
        seen_gender_wave_ids.append(id(audio_data.waveform))
        time.sleep(0.01)
        return GenderPrediction(gender="female", confidence=0.885)

    monkeypatch.setattr(lang_id, "predict_audio", _mock_lang)
    monkeypatch.setattr(gender_clf, "predict_audio", _mock_gender)

    combined_predictor = Predictor(language_identifier=lang_id, gender_classifier=gender_clf)
    monkeypatch.setattr(main_module, "predictor", combined_predictor)

    res = TestClient(app).post("/analyze", files={"audio": ("call.wav", _make_wav_bytes(), "audio/wav")})
    assert res.status_code == 200
    body = res.json()

    assert decode_calls == 1
    assert resample_calls == 0  # FFmpeg decoded directly to 16 kHz once
    assert seen_lang_wave_ids == seen_gender_wave_ids
    assert body["audio_quality"] == "good"
    assert body["language"] == {"prediction": "en", "confidence": 0.92}
    assert body["gender"] == {"prediction": "female", "confidence": 0.885}
    assert body["age_bracket"] == {"prediction": "unknown", "confidence": 0.0}
    assert body["processing_ms"] >= 15


def test_partial_inference_when_one_model_fails(monkeypatch):
    lang_id = LanguageIdentifier()
    gender_clf = GenderClassifier()
    combined = Predictor(language_identifier=lang_id, gender_classifier=gender_clf)
    monkeypatch.setattr(main_module, "predictor", combined)

    # Case 1: Language model raises unexpectedly -> gender still returns valid result
    monkeypatch.setattr(lang_id, "predict_audio", lambda _a: (_ for _ in ()).throw(RuntimeError("lang boom")))
    monkeypatch.setattr(gender_clf, "predict_audio", lambda _a: GenderPrediction(gender="male", confidence=0.91))

    res1 = TestClient(app).post("/analyze", files={"audio": ("call.wav", _make_wav_bytes(), "audio/wav")})
    assert res1.status_code == 200
    b1 = res1.json()
    assert b1["language"] == {"prediction": "unknown", "confidence": 0.0}
    assert b1["gender"] == {"prediction": "male", "confidence": 0.91}
    assert b1["age_bracket"] == {"prediction": "unknown", "confidence": 0.0}

    # Case 2: Gender model raises unexpectedly -> language still returns valid result
    monkeypatch.setattr(
        lang_id,
        "predict_audio",
        lambda _a: LanguagePrediction(language="es", label="es: Spanish", confidence=0.87, low_confidence=False),
    )
    monkeypatch.setattr(gender_clf, "predict_audio", lambda _a: (_ for _ in ()).throw(RuntimeError("gender boom")))

    res2 = TestClient(app).post("/analyze", files={"audio": ("call.wav", _make_wav_bytes(), "audio/wav")})
    assert res2.status_code == 200
    b2 = res2.json()
    assert b2["language"] == {"prediction": "es", "confidence": 0.87}
    assert b2["gender"] == {"prediction": "unknown", "confidence": 0.0}

    # Case 3: Both fail -> no fabricated predictions, both unknown (0.0)
    monkeypatch.setattr(lang_id, "predict_audio", lambda _a: (_ for _ in ()).throw(RuntimeError("lang boom")))
    res3 = TestClient(app).post("/analyze", files={"audio": ("call.wav", _make_wav_bytes(), "audio/wav")})
    assert res3.status_code == 200
    b3 = res3.json()
    assert b3["language"] == {"prediction": "unknown", "confidence": 0.0}
    assert b3["gender"] == {"prediction": "unknown", "confidence": 0.0}


def test_predictor_load_handles_partial_init_and_sanitizes_gender_outputs(monkeypatch):
    lang_id = LanguageIdentifier()
    gender_clf = GenderClassifier()

    monkeypatch.setattr(lang_id, "load", lambda: True)
    monkeypatch.setattr(gender_clf, "load", lambda: (_ for _ in ()).throw(OSError("gender weights missing")))
    p = Predictor(language_identifier=lang_id, gender_classifier=gender_clf)
    assert p.load() is False  # overall ready is False when gender failed, without crashing language load

    assert _validate_gender_attribute("other", 0.9).prediction == "unknown"
    assert _validate_gender_attribute("male", 1.5).prediction == "unknown"
    assert _validate_gender_attribute("female", float("nan")).prediction == "unknown"
    assert _validate_gender_attribute("female", 0.87654).confidence == 0.8765


def test_websocket_stream_returns_both_language_and_gender(monkeypatch):
    lang_id = LanguageIdentifier()
    gender_clf = GenderClassifier()
    monkeypatch.setattr(
        lang_id,
        "predict_audio",
        lambda _a: LanguagePrediction(language="en", label="en: English", confidence=0.94, low_confidence=False),
    )
    monkeypatch.setattr(gender_clf, "predict_audio", lambda _a: GenderPrediction(gender="female", confidence=0.89))
    monkeypatch.setattr(main_module, "predictor", Predictor(language_identifier=lang_id, gender_classifier=gender_clf))

    with TestClient(app).websocket_connect("/ws/analyze") as ws:
        ws.receive_json()  # connected
        ws.send_bytes(_make_wav_bytes(duration_sec=2.0))
        ws.receive_json()  # analyzing
        partial = ws.receive_json()
        assert partial["event"] == "partial"
        assert partial["language"] == {"prediction": "en", "confidence": 0.94}
        assert partial["gender"] == {"prediction": "female", "confidence": 0.89}
        assert partial["age_bracket"] == {"prediction": "unknown", "confidence": 0.0}
