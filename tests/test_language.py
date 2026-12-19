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

from app.audio import AudioData, TARGET_SR, ingest_audio
from app.inference import Predictor, _validate_language_attribute
from app.language import (
    LanguageConfig,
    LanguageIdentifier,
    LanguagePrediction,
    _compute_confidence_from_log_score,
)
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

    from app.gender import GenderClassifier

    offline_gender = GenderClassifier()
    offline_gender._load_error = "skipped_in_language_unit_test"
    predictor = Predictor(language_identifier=identifier, gender_classifier=offline_gender)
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
        main_module.predictor.gender_classifier._load_error = "skipped_in_language_unit_test"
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
    required_files = ("hyperparams.yaml", "embedding_model.ckpt", "classifier.ckpt", "label_encoder.ckpt")
    if not all((cache_dir / name).exists() for name in required_files):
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
    main_module.predictor.gender_classifier._load_error = main_module.predictor.gender_classifier._load_error or "skipped"
    try:
        res = TestClient(app).post("/analyze", files={"audio": ("english.wav", speech_wav, "audio/wav")})
    finally:
        main_module.predictor.language_identifier = original_identifier

    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "good"
    assert body["language"]["prediction"] == "en"
    assert body["language"]["confidence"] > 0.5


class _RawScoreClassifier:
    """Mock returning arbitrary raw log-softmax tensors to test score validation."""

    def __init__(self, out_prob: torch.Tensor, score: torch.Tensor, index: torch.Tensor, text_lab: list[str]) -> None:
        self._out_prob = out_prob
        self._score = score
        self._index = index
        self._text_lab = text_lab
        self.hparams = SimpleNamespace(
            label_encoder=SimpleNamespace(
                ind2lab={20: "en: English", 34: "hi: Hindi"}
            )
        )

    def classify_batch(self, wavs: torch.Tensor):
        return self._out_prob, self._score, self._index, self._text_lab


def test_confidence_conversion_valid_scores():
    conf, log_val, valid = _compute_confidence_from_log_score(float(np.log(0.75)))
    assert valid is True
    assert abs(conf - 0.75) < 1e-6
    assert log_val is not None

    # Exact log(1.0) = 0.0 and tiny float rounding +1e-7 remain valid and clamp to 1.0
    conf_zero, _, valid_zero = _compute_confidence_from_log_score(0.0)
    assert valid_zero is True
    assert conf_zero == 1.0

    conf_eps, _, valid_eps = _compute_confidence_from_log_score(1e-7)
    assert valid_eps is True
    assert conf_eps == 1.0

    identifier = LanguageIdentifier()
    identifier._classifier = _FakeClassifier(label="en: English", top_idx=20, top_prob=0.82)
    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    pred = identifier.predict(wave, TARGET_SR)
    assert pred.language == "en"
    assert abs(pred.confidence - 0.82) < 1e-4
    assert pred.low_confidence is False
    assert pred.score_meaning == "uncalibrated_softmax_posterior"
    assert pred.margin is not None and pred.margin > 0.7


@pytest.mark.parametrize(
    "bad_score",
    [float("nan"), float("inf"), float("-inf"), 1.5],
)
def test_invalid_and_non_finite_scores_return_unknown(bad_score):
    # Direct unit test on helper
    conf, log_val, valid = _compute_confidence_from_log_score(bad_score)
    assert valid is False
    assert conf == 0.0
    assert log_val is None

    # End-to-end inside LanguageIdentifier
    probs = torch.full((1, 107), float(np.log(0.005)), dtype=torch.float32)
    probs[0, 20] = float(np.log(0.5))
    identifier = LanguageIdentifier()
    identifier._classifier = _RawScoreClassifier(
        out_prob=probs,
        score=torch.tensor([bad_score], dtype=torch.float32),
        index=torch.tensor([20], dtype=torch.long),
        text_lab=["en: English"],
    )
    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    pred = identifier.predict(wave, TARGET_SR)
    assert pred.language == "unknown"
    assert pred.confidence == 0.0
    assert pred.low_confidence is True
    assert pred.top_scores == {}


def test_nan_in_out_prob_tensor_handled_gracefully():
    probs = torch.full((1, 107), float(np.log(0.005)), dtype=torch.float32)
    probs[0, 5] = float("nan")
    identifier = LanguageIdentifier()
    identifier._classifier = _RawScoreClassifier(
        out_prob=probs,
        score=torch.tensor([float(np.log(0.6))], dtype=torch.float32),
        index=torch.tensor([20], dtype=torch.long),
        text_lab=["en: English"],
    )
    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    pred = identifier.predict(wave, TARGET_SR)
    assert pred.language == "unknown"
    assert pred.confidence == 0.0
    assert pred.low_confidence is True


def test_low_confidence_prediction_returns_unknown_and_preserves_contract():
    identifier = LanguageIdentifier(min_confidence=0.45)
    identifier._classifier = _FakeClassifier(label="hi: Hindi", top_idx=35, top_prob=0.28)

    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    pred = identifier.predict(wave, TARGET_SR)
    assert pred.language == "unknown"
    assert pred.confidence == 0.0
    assert pred.low_confidence is True
    assert pred.rejection_reason == "below_confidence_threshold"
    assert pred.raw_language == "hi"
    assert abs(pred.raw_confidence - 0.28) < 1e-4

    # Configurable stricter threshold rejects 0.75 as unknown
    strict_identifier = LanguageIdentifier(min_confidence=0.85)
    strict_identifier._classifier = _FakeClassifier(label="en: English", top_idx=20, top_prob=0.75)
    strict_pred = strict_identifier.predict(wave, TARGET_SR)
    assert strict_pred.language == "unknown"
    assert strict_pred.confidence == 0.0
    assert strict_pred.rejection_reason == "below_confidence_threshold"

    # API response contract returns unknown + 0.0 confidence consistently
    from app.gender import GenderClassifier

    offline_gender = GenderClassifier()
    offline_gender._load_error = "skipped_in_language_unit_test"
    predictor = Predictor(language_identifier=identifier, gender_classifier=offline_gender)
    attrs = predictor.predict(wave, TARGET_SR)
    assert attrs["language"].prediction == "unknown"
    assert attrs["language"].confidence == 0.0
    assert attrs["gender"].prediction == "unknown"
    assert attrs["age_bracket"].prediction == "unknown"


def test_ambiguous_close_tie_returns_unknown():
    probs = torch.full((1, 107), float(np.log(0.0005)), dtype=torch.float32)
    probs[0, 20] = float(np.log(0.48))  # en
    probs[0, 34] = float(np.log(0.46))  # margin = 0.02 < 0.05

    identifier = LanguageIdentifier(min_confidence=0.45, min_margin=0.05)
    identifier._classifier = _RawScoreClassifier(
        out_prob=probs,
        score=torch.tensor([float(np.log(0.48))], dtype=torch.float32),
        index=torch.tensor([20], dtype=torch.long),
        text_lab=["en: English"],
    )
    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    pred = identifier.predict(wave, TARGET_SR)
    assert pred.language == "unknown"
    assert pred.confidence == 0.0
    assert pred.rejection_reason == "ambiguous_prediction"
    assert pred.raw_language == "en"
    assert abs(pred.raw_confidence - 0.48) < 1e-4


def test_unsupported_language_and_canonical_labels():
    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1

    # Canonical ISO alias mapping: iw -> he, jw -> jv
    id_he = LanguageIdentifier()
    id_he._classifier = _FakeClassifier(label="iw: Hebrew", top_idx=44, top_prob=0.88)
    pred_he = id_he.predict(wave, TARGET_SR)
    assert pred_he.language == "he"
    assert abs(pred_he.confidence - 0.88) < 1e-4

    # Unsupported allowlist rejection
    id_restricted = LanguageIdentifier(supported_languages={"en", "es"})
    id_restricted._classifier = _FakeClassifier(label="fr: French", top_idx=28, top_prob=0.92)
    pred_fr = id_restricted.predict(wave, TARGET_SR)
    assert pred_fr.language == "unknown"
    assert pred_fr.confidence == 0.0
    assert pred_fr.rejection_reason == "unsupported_language"
    assert pred_fr.raw_language == "fr"

    # Malformed label rejected to unknown
    id_bad_label = LanguageIdentifier()
    id_bad_label._classifier = _FakeClassifier(label="not_a_valid_code_123", top_idx=20, top_prob=0.9)
    pred_bad = id_bad_label.predict(wave, TARGET_SR)
    assert pred_bad.language == "unknown"
    assert pred_bad.confidence == 0.0
    assert pred_bad.rejection_reason == "invalid_model_output"


def test_insufficient_audio_and_env_config(monkeypatch):
    monkeypatch.setenv("LANGUAGE_MIN_CONFIDENCE", "0.60")
    monkeypatch.setenv("LANGUAGE_MIN_MARGIN", "0.10")
    monkeypatch.setenv("LANGUAGE_SUPPORTED_CODES", "en,es,iw")

    cfg = LanguageConfig.from_env()
    assert cfg.min_confidence == 0.60
    assert cfg.min_margin == 0.10
    assert cfg.supported_languages == frozenset({"en", "es", "he"})

    identifier = LanguageIdentifier(config=cfg)
    identifier._classifier = _FakeClassifier(label="en: English", top_idx=20, top_prob=0.90)

    silent_audio = AudioData(
        waveform=np.zeros(TARGET_SR, dtype=np.float32),
        sample_rate=TARGET_SR,
        duration_sec=1.0,
        quality="insufficient",
    )
    pred = identifier.predict_audio(silent_audio)
    assert pred.language == "unknown"
    assert pred.confidence == 0.0
    assert pred.rejection_reason == "insufficient_audio_quality"

    # API attribute validation rejects invalid predictions/scores
    assert _validate_language_attribute("EN!", 0.9).prediction == "unknown"
    assert _validate_language_attribute("en", float("nan")).prediction == "unknown"
    assert _validate_language_attribute("en", 0.0).prediction == "unknown"
    valid_attr = _validate_language_attribute("en", 0.87654)
    assert valid_attr.prediction == "en"
    assert valid_attr.confidence == 0.8765


def test_empty_waveform_and_insufficient_audio_skip_classifier():
    fake = _FakeClassifier(label="en: English", top_idx=20, top_prob=0.95)
    identifier = LanguageIdentifier()
    identifier._classifier = fake

    empty_pred = identifier.predict(np.array([], dtype=np.float32), TARGET_SR)
    assert empty_pred.language == "unknown"
    assert empty_pred.confidence == 0.0
    assert fake.calls == 0

    insufficient_audio = AudioData(
        waveform=np.ones(TARGET_SR, dtype=np.float32) * 0.1,
        sample_rate=TARGET_SR,
        duration_sec=1.0,
        quality="insufficient",
    )
    insuff_pred = identifier.predict_audio(insufficient_audio)
    assert insuff_pred.language == "unknown"
    assert insuff_pred.confidence == 0.0
    assert insuff_pred.rejection_reason == "insufficient_audio_quality"
    assert fake.calls == 0

    predictor = Predictor(language_identifier=identifier)
    attrs = predictor.predict_audio(insufficient_audio)
    assert attrs["language"].prediction == "unknown"
    assert attrs["language"].confidence == 0.0
    assert fake.calls == 0


def test_malformed_model_outputs_handled_gracefully():
    identifier = LanguageIdentifier()

    # Empty text_lab / explicit 'unknown' label
    probs = torch.full((1, 107), float(np.log(0.005)), dtype=torch.float32)
    probs[0, 20] = float(np.log(0.9))
    identifier._classifier = _RawScoreClassifier(
        out_prob=probs,
        score=torch.tensor([float(np.log(0.9))], dtype=torch.float32),
        index=torch.tensor([20], dtype=torch.long),
        text_lab=[],
    )
    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    assert identifier.predict(wave, TARGET_SR).language == "unknown"

    identifier._classifier = _RawScoreClassifier(
        out_prob=probs,
        score=torch.tensor([float(np.log(0.9))], dtype=torch.float32),
        index=torch.tensor([20], dtype=torch.long),
        text_lab=["unknown"],
    )
    assert identifier.predict(wave, TARGET_SR).language == "unknown"

    # Non-tuple return value from classify_batch
    class _MalformedClassifier:
        def classify_batch(self, wavs: torch.Tensor):
            return None

    identifier._classifier = _MalformedClassifier()
    malformed_pred = identifier.predict(wave, TARGET_SR)
    assert malformed_pred.language == "unknown"
    assert malformed_pred.confidence == 0.0
    assert malformed_pred.rejection_reason == "inference_error"


@pytest.mark.parametrize(
    "bad_confidence",
    [-0.5, -0.0001, 0.0, 1.0001, 1.5, 99.0, float("nan"), float("inf"), float("-inf"), True, False],
)
def test_out_of_range_confidence_values_rejected_by_predictor(bad_confidence, monkeypatch):
    attr = _validate_language_attribute("en", bad_confidence)  # type: ignore[arg-type]
    assert attr.prediction == "unknown"
    assert attr.confidence == 0.0

    identifier = LanguageIdentifier()
    monkeypatch.setattr(
        identifier,
        "predict",
        lambda _w, _sr: LanguagePrediction(
            language="en",
            label="en: English",
            confidence=bad_confidence,  # type: ignore[arg-type]
            low_confidence=False,
        ),
    )
    from app.gender import GenderClassifier

    offline_gender = GenderClassifier()
    offline_gender._load_error = "skipped_in_language_unit_test"
    predictor = Predictor(language_identifier=identifier, gender_classifier=offline_gender)
    attrs = predictor.predict(np.ones(TARGET_SR, dtype=np.float32) * 0.1, TARGET_SR)
    assert attrs["language"].prediction == "unknown"
    assert attrs["language"].confidence == 0.0


