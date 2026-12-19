"""Unit and integration tests for SpeechBrain VoxLingua107 language identification."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest
import torch

from app.audio import TARGET_SR, ingest_audio
from app.inference import Predictor
from app.language import LanguageIdentifier
import app.main as main_module
from app.main import app


class _FakeClassifier:
    """Minimal stand-in mimicking SpeechBrain EncoderClassifier.classify_batch."""

    def __init__(
        self,
        label: str = "en: English",
        top_idx: int = 20,
        top_prob: float = 0.91,
        raise_on_infer: Exception | None = None,
    ) -> None:
        self.label = label
        self.top_idx = top_idx
        self.top_prob = top_prob
        self.raise_on_infer = raise_on_infer
        self.calls = 0
        self.last_shape: tuple[int, ...] | None = None
        self.hparams = SimpleNamespace(
            label_encoder=SimpleNamespace(
                ind2lab={
                    20: "en: English",
                    21: "es: Spanish",
                    25: "fr: French",
                    34: "hi: Hindi",
                    94: "th: Thai",
                }
            )
        )

    def classify_batch(self, wavs: torch.Tensor):
        self.calls += 1
        self.last_shape = tuple(wavs.shape)
        if self.raise_on_infer is not None:
            raise self.raise_on_infer

        probs = torch.full((1, 107), (1.0 - self.top_prob) / 106.0, dtype=torch.float32)
        probs[0, self.top_idx] = self.top_prob
        out_prob = torch.log(probs)
        score = torch.tensor([out_prob[0, self.top_idx].item()], dtype=torch.float32)
        index = torch.tensor([self.top_idx], dtype=torch.long)
        text_lab = [self.label]
        return out_prob, score, index, text_lab


def test_language_identifier_loads_once_and_reuses_model(monkeypatch, tmp_path):
    load_calls = 0
    fake = _FakeClassifier(label="es: Spanish", top_idx=21, top_prob=0.88)

    def _fake_from_hparams(**kwargs):
        nonlocal load_calls
        load_calls += 1
        assert kwargs["source"] == "speechbrain/lang-id-voxlingua107-ecapa"
        assert kwargs["run_opts"] == {"device": "cpu"}
        return fake

    import speechbrain.inference.classifiers as sb_cls

    monkeypatch.setattr(sb_cls.EncoderClassifier, "from_hparams", staticmethod(_fake_from_hparams))

    identifier = LanguageIdentifier(savedir=str(tmp_path / "sb_cache"))
    assert identifier.is_loaded is False
    assert identifier.load() is True
    assert identifier.load() is True  # second load call should be a no-op
    assert load_calls == 1
    assert identifier.is_loaded is True

    wave = (0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(32000, dtype=np.float32) / TARGET_SR)).astype(np.float32)
    res1 = identifier.predict(wave, TARGET_SR)
    res2 = identifier.predict(wave, TARGET_SR)

    assert load_calls == 1
    assert fake.calls == 2
    assert fake.last_shape == (1, 32000)
    assert res1.language == "es"
    assert res1.label == "es: Spanish"
    assert abs(res1.confidence - 0.88) < 1e-4
    assert res1.log_score is not None
    assert "es" in res1.top_scores
    assert abs(res1.top_scores["es"] - 0.88) < 1e-4
    assert res2.language == "es"


def test_language_identifier_handles_init_failure_gracefully(monkeypatch, tmp_path):
    def _broken_from_hparams(**kwargs):
        raise OSError("network unreachable")

    import speechbrain.inference.classifiers as sb_cls

    monkeypatch.setattr(sb_cls.EncoderClassifier, "from_hparams", staticmethod(_broken_from_hparams))

    identifier = LanguageIdentifier(savedir=str(tmp_path / "broken_cache"))
    assert identifier.load() is False
    assert identifier.is_loaded is False
    assert identifier.load_error == "network unreachable"

    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    pred = identifier.predict(wave, TARGET_SR)
    assert pred.language == "unknown"
    assert pred.confidence == 0.0
    assert pred.top_scores == {}


def test_language_identifier_handles_inference_error_gracefully():
    identifier = LanguageIdentifier()
    identifier._classifier = _FakeClassifier(raise_on_infer=RuntimeError("CUDA/CPU OOM"))

    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    pred = identifier.predict(wave, TARGET_SR)
    assert pred.language == "unknown"
    assert pred.confidence == 0.0


def test_language_identifier_accepts_audio_data_from_preprocessing():
    identifier = LanguageIdentifier()
    identifier._classifier = _FakeClassifier(label="fr: French", top_idx=25, top_prob=0.83)

    # Create valid 2s WAV bytes and pass through shared ingest_audio pipeline
    import io
    import wave as pywave

    t = np.arange(2 * TARGET_SR, dtype=np.float64) / TARGET_SR
    pcm = np.round(0.3 * np.sin(2.0 * np.pi * 200.0 * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with pywave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(pcm.tobytes())

    audio_data = ingest_audio(buf.getvalue())
    pred = identifier.predict_audio(audio_data)
    assert pred.language == "fr"
    assert abs(pred.confidence - 0.83) < 1e-4

    predictor = Predictor(language_identifier=identifier)
    attrs = predictor.predict_audio(audio_data)
    assert attrs["language"].prediction == "fr"
    assert abs(attrs["language"].confidence - 0.83) < 1e-4
    assert attrs["gender"].prediction == "unknown"
    assert attrs["age_bracket"].prediction == "unknown"


def test_api_lifespan_loads_once_and_analyze_handles_model_failure(monkeypatch):
    load_calls = 0

    def _fake_load():
        nonlocal load_calls
        load_calls += 1
        main_module.predictor.language_identifier._classifier = _FakeClassifier(
            label="en: English", top_idx=20, top_prob=0.94
        )
        return True

    monkeypatch.setattr(main_module.predictor, "load", _fake_load)

    import io
    import wave as pywave

    t = np.arange(2 * TARGET_SR, dtype=np.float64) / TARGET_SR
    pcm = np.round(0.3 * np.sin(2.0 * np.pi * 200.0 * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with pywave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(pcm.tobytes())
    wav_bytes = buf.getvalue()

    with TestClient(app) as client:
        assert load_calls == 1
        r1 = client.post("/analyze", files={"audio": ("clip1.wav", wav_bytes, "audio/wav")})
        r2 = client.post("/analyze", files={"audio": ("clip2.wav", wav_bytes, "audio/wav")})

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert load_calls == 1
    assert r1.json()["language"]["prediction"] == "en"
    assert abs(r1.json()["language"]["confidence"] - 0.94) < 1e-3

    # Simulate broken classifier at runtime -> graceful fallback without HTTP 500
    main_module.predictor.language_identifier._classifier = _FakeClassifier(
        raise_on_infer=RuntimeError("model crashed")
    )
    client_no_lifespan = TestClient(app)
    r_err = client_no_lifespan.post("/analyze", files={"audio": ("clip3.wav", wav_bytes, "audio/wav")})
    assert r_err.status_code == 200
    assert r_err.json()["language"]["prediction"] == "unknown"
    assert r_err.json()["language"]["confidence"] == 0.0


def test_real_speech_recording_english_identification():
    cache_dir = Path(os.getenv("SPEECHBRAIN_CACHE_DIR", ".cache/speechbrain")) / "lang-id-voxlingua107-ecapa"
    if not (cache_dir / "hyperparams.yaml").exists():
        pytest.skip("Pretrained SpeechBrain weights not cached locally")
    if shutil.which("say") is None:
        pytest.skip("macOS 'say' TTS not available to synthesize real English speech")

    with tempfile.TemporaryDirectory() as tmpdir:
        aiff_path = os.path.join(tmpdir, "speech.aiff")
        wav_path = os.path.join(tmpdir, "speech.wav")
        subprocess.run(
            ["say", "-o", aiff_path, "Hello, thank you for calling customer support today. How can I help you?"],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", aiff_path, "-ar", "16000", "-ac", "1", wav_path],
            check=True,
        )
        with open(wav_path, "rb") as fh:
            speech_wav = fh.read()

    # Ensure real model runs end-to-end through Predictor and /analyze
    real_identifier = LanguageIdentifier(savedir=str(cache_dir))
    assert real_identifier.load() is True

    audio_data = ingest_audio(speech_wav)
    assert audio_data.quality == "good"

    pred = real_identifier.predict_audio(audio_data)
    assert pred.language == "en"
    assert pred.confidence > 0.5
    assert pred.top_scores.get("en", 0.0) > 0.5

    # Also test end-to-end HTTP POST /analyze with real Predictor
    original_identifier = main_module.predictor.language_identifier
    main_module.predictor.language_identifier = real_identifier
    try:
        res = TestClient(app).post("/analyze", files={"audio": ("english.wav", speech_wav, "audio/wav")})
    finally:
        main_module.predictor.language_identifier = original_identifier

    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "good"
    assert body["language"]["prediction"] == "en"
    assert body["language"]["confidence"] > 0.5
