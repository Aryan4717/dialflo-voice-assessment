"""Tests for Pydantic response schema validation and API leak protection."""
from __future__ import annotations

import io
import uuid
import wave

from fastapi.testclient import TestClient
import numpy as np
import pytest
from pydantic import ValidationError

import app.main as main_module
from app.main import app
from app.models import (
    AgeBracketAttribute,
    AnalyzeResponse,
    GenderAttribute,
    HealthResponse,
    LanguageAttribute,
)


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


def test_valid_analyze_response_and_defaults():
    cid = str(uuid.uuid4())
    minimal = AnalyzeResponse(contact_id=cid)
    assert minimal.contact_id == cid
    assert minimal.gender == GenderAttribute(prediction="unknown", confidence=0.0)
    assert minimal.age_bracket == AgeBracketAttribute(prediction="unknown", confidence=0.0)
    assert minimal.language == LanguageAttribute(prediction="unknown", confidence=0.0)
    assert minimal.processing_ms == 0
    assert minimal.audio_quality == "insufficient"

    full = AnalyzeResponse(
        contact_id=cid.upper(),  # normalizes canonical UUID string
        gender=GenderAttribute(prediction="female", confidence=0.91),
        age_bracket=AgeBracketAttribute(prediction="31-45", confidence=0.64),
        language=LanguageAttribute(prediction="en", confidence=0.87),
        processing_ms=142,
        audio_quality="good",
    )
    assert full.contact_id == cid
    dumped = full.model_dump()
    assert dumped["language"] == {"prediction": "en", "confidence": 0.87}
    assert HealthResponse(ok=True).ok is True


def test_missing_or_invalid_contact_id_rejected():
    with pytest.raises(ValidationError):
        AnalyzeResponse()  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        AnalyzeResponse(contact_id="not-a-uuid")


@pytest.mark.parametrize(
    ("model_cls", "bad_payload"),
    [
        (GenderAttribute, {"prediction": "other", "confidence": 0.8}),
        (GenderAttribute, {"prediction": "MALE", "confidence": 0.8}),
        (AgeBracketAttribute, {"prediction": "20-30", "confidence": 0.8}),
        (AgeBracketAttribute, {"prediction": "60", "confidence": 0.8}),
        (LanguageAttribute, {"prediction": "english", "confidence": 0.8}),
        (LanguageAttribute, {"prediction": "EN", "confidence": 0.8}),
        (LanguageAttribute, {"prediction": "e1", "confidence": 0.8}),
    ],
)
def test_invalid_prediction_categories_rejected(model_cls, bad_payload):
    with pytest.raises(ValidationError):
        model_cls.model_validate(bad_payload)


@pytest.mark.parametrize(
    "bad_conf",
    [-0.01, 1.01, float("nan"), float("inf"), float("-inf"), True, False],
)
def test_invalid_confidence_values_rejected(bad_conf):
    with pytest.raises(ValidationError):
        LanguageAttribute.model_validate({"prediction": "en", "confidence": bad_conf})


def test_unknown_representation_invariants_enforced():
    # 'unknown' must have confidence == 0.0
    with pytest.raises(ValidationError):
        LanguageAttribute(prediction="unknown", confidence=0.5)

    # Non-'unknown' must have confidence > 0.0
    with pytest.raises(ValidationError):
        LanguageAttribute(prediction="en", confidence=0.0)


def test_invalid_processing_ms_audio_quality_and_insufficient_invariant():
    cid = str(uuid.uuid4())

    with pytest.raises(ValidationError):
        AnalyzeResponse(contact_id=cid, processing_ms=-1)

    with pytest.raises(ValidationError):
        AnalyzeResponse(contact_id=cid, processing_ms=True)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        AnalyzeResponse(contact_id=cid, audio_quality="excellent")  # type: ignore[arg-type]

    # audio_quality='insufficient' forbids non-unknown predictions
    with pytest.raises(ValidationError):
        AnalyzeResponse(
            contact_id=cid,
            language=LanguageAttribute(prediction="en", confidence=0.9),
            audio_quality="insufficient",
        )


def test_extra_internal_fields_forbidden():
    cid = str(uuid.uuid4())

    with pytest.raises(ValidationError):
        LanguageAttribute.model_validate(
            {"prediction": "en", "confidence": 0.9, "log_score": -0.1, "top_scores": {"en": 0.9}}
        )

    with pytest.raises(ValidationError):
        AnalyzeResponse.model_validate(
            {"contact_id": cid, "traceback": "secret", "internal_model": object()}
        )


@pytest.mark.parametrize(
    "bad_attrs",
    [
        {"gender": {"prediction": "invalid_cat", "confidence": 0.5}, "language": {"prediction": "en", "confidence": 0.9}},
        {"language": {"prediction": "en", "confidence": float("nan")}},
        {"language": {"prediction": "en", "confidence": 0.9, "secret_tensor": [1, 2, 3]}},
        "not_even_a_dict",
    ],
)
def test_api_sanitizes_invalid_inference_outputs_without_leaking(monkeypatch, bad_attrs):
    monkeypatch.setattr(main_module.predictor, "predict_audio", lambda _audio: bad_attrs)
    client = TestClient(app)
    res = client.post("/analyze", files={"audio": ("clip.wav", _make_wav_bytes(), "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    validated = AnalyzeResponse.model_validate(body)
    assert validated.gender == GenderAttribute(prediction="unknown", confidence=0.0)
    assert validated.age_bracket == AgeBracketAttribute(prediction="unknown", confidence=0.0)
    assert validated.language == LanguageAttribute(prediction="unknown", confidence=0.0)
    assert "secret_tensor" not in body
    assert "traceback" not in res.text


def test_api_unhandled_exception_does_not_leak_stack_trace(monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("sensitive internal path /secret/weights.ckpt")

    monkeypatch.setattr(main_module, "_read_upload_bounded", _boom)
    client = TestClient(app, raise_server_exceptions=False)
    res = client.post("/analyze", files={"audio": ("clip.wav", _make_wav_bytes(), "audio/wav")})
    assert res.status_code == 500
    assert res.json() == {"detail": "Internal server error"}
    assert "secret/weights.ckpt" not in res.text
    assert "Traceback" not in res.text
