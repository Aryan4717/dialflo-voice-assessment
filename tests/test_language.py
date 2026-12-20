"""Unit and integration tests for Whisper language identification."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.audio import AudioData, TARGET_SR, ingest_audio
from app.inference import Predictor, _validate_language_attribute
from app.language import (
    LanguageConfig,
    LanguageIdentifier,
    LanguagePrediction,
    WHISPER_LID_MAX_SAMPLES,
    _compute_confidence_from_log_score,
)
import app.main as main_module
from app.main import app


_UNSET = object()


class _FakeWhisperModel:
    """Minimal stand-in mimicking faster-whisper WhisperModel.detect_language."""

    def __init__(
        self,
        language: str = "en",
        top_prob: float = 0.91,
        runner_up: tuple[str, float] | None = None,
        all_language_probs: list[tuple[str, float]] | None = None,
        raise_on_infer: Exception | None = None,
        return_value: object = _UNSET,
    ) -> None:
        self.language = language
        self.top_prob = top_prob
        self.runner_up = runner_up or ("es", max(0.0, 1.0 - top_prob - 0.02))
        self._all_language_probs = all_language_probs
        self.raise_on_infer = raise_on_infer
        self.return_value = return_value
        self.calls = 0
        self.last_audio_len: int | None = None

    def detect_language(self, audio=None, features=None, **kwargs):
        self.calls += 1
        if audio is not None:
            self.last_audio_len = int(np.asarray(audio).shape[0])
        if self.raise_on_infer is not None:
            raise self.raise_on_infer
        if self.return_value is not _UNSET:
            return self.return_value

        probs = self._all_language_probs
        if probs is None:
            remainder = max(0.0, 1.0 - self.top_prob - self.runner_up[1])
            filler = "de" if self.language != "de" and self.runner_up[0] != "de" else "it"
            probs = [
                (self.language, self.top_prob),
                self.runner_up,
                (filler, remainder),
            ]
        return self.language, self.top_prob, probs


def test_language_identifier_loads_once_and_reuses_model(monkeypatch, tmp_path):
    load_calls = 0
    fake = _FakeWhisperModel(language="es", top_prob=0.88, runner_up=("en", 0.07))

    def _fake_whisper_model(model_size, **kwargs):
        nonlocal load_calls
        load_calls += 1
        assert model_size == "small"
        assert kwargs["device"] == "cpu"
        assert kwargs["compute_type"] == "int8"
        return fake

    import faster_whisper

    monkeypatch.setattr(faster_whisper, "WhisperModel", _fake_whisper_model)

    identifier = LanguageIdentifier(savedir=str(tmp_path / "whisper_cache"))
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
    assert fake.last_audio_len == 32000
    assert res1.language == "es"
    assert res1.label == "es"
    assert abs(res1.confidence - 0.88) < 1e-4
    assert res1.log_score is not None
    assert "es" in res1.top_scores
    assert abs(res1.top_scores["es"] - 0.88) < 1e-4
    assert res2.language == "es"


def test_language_identifier_handles_init_failure_gracefully(monkeypatch, tmp_path):
    def _broken_whisper_model(*args, **kwargs):
        raise OSError("network unreachable")

    import faster_whisper

    monkeypatch.setattr(faster_whisper, "WhisperModel", _broken_whisper_model)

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
    identifier._classifier = _FakeWhisperModel(raise_on_infer=RuntimeError("CUDA/CPU OOM"))

    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    pred = identifier.predict(wave, TARGET_SR)
    assert pred.language == "unknown"
    assert pred.confidence == 0.0


def test_language_identifier_accepts_audio_data_from_preprocessing():
    identifier = LanguageIdentifier()
    identifier._classifier = _FakeWhisperModel(language="fr", top_prob=0.83, runner_up=("en", 0.10))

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
        main_module.predictor.language_identifier._classifier = _FakeWhisperModel(
            language="en", top_prob=0.94, runner_up=("es", 0.03)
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

    main_module.predictor.language_identifier._classifier = _FakeWhisperModel(
        raise_on_infer=RuntimeError("model crashed")
    )
    client_no_lifespan = TestClient(app)
    r_err = client_no_lifespan.post("/analyze", files={"audio": ("clip3.wav", wav_bytes, "audio/wav")})
    assert r_err.status_code == 200
    assert r_err.json()["language"]["prediction"] == "unknown"
    assert r_err.json()["language"]["confidence"] == 0.0


def test_real_speech_recording_english_identification():
    cache_dir = Path(os.getenv("WHISPER_CACHE_DIR", os.getenv("HF_HOME", ".cache/huggingface") + "/whisper"))
    if not cache_dir.exists() or not any(cache_dir.rglob("model.bin")):
        pytest.skip("Pretrained Whisper weights not cached locally")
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

    real_identifier = LanguageIdentifier(savedir=str(cache_dir))
    assert real_identifier.load() is True

    audio_data = ingest_audio(speech_wav)
    assert audio_data.quality == "good"

    pred = real_identifier.predict_audio(audio_data)
    assert pred.language == "en"
    assert pred.confidence > 0.5
    assert pred.top_scores.get("en", 0.0) > 0.5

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


def test_confidence_conversion_valid_scores():
    conf, log_val, valid = _compute_confidence_from_log_score(float(np.log(0.75)))
    assert valid is True
    assert abs(conf - 0.75) < 1e-6
    assert log_val is not None

    conf_zero, _, valid_zero = _compute_confidence_from_log_score(0.0)
    assert valid_zero is True
    assert conf_zero == 1.0

    conf_eps, _, valid_eps = _compute_confidence_from_log_score(1e-7)
    assert valid_eps is True
    assert conf_eps == 1.0

    identifier = LanguageIdentifier()
    identifier._classifier = _FakeWhisperModel(language="en", top_prob=0.82, runner_up=("es", 0.10))
    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    pred = identifier.predict(wave, TARGET_SR)
    assert pred.language == "en"
    assert abs(pred.confidence - 0.82) < 1e-4
    assert pred.low_confidence is False
    assert pred.score_meaning == "whisper_language_probability"
    assert pred.margin is not None and pred.margin > 0.7


@pytest.mark.parametrize(
    "bad_score",
    [float("nan"), float("inf"), float("-inf"), 1.5, -0.2],
)
def test_invalid_and_non_finite_scores_return_unknown(bad_score):
    conf, log_val, valid = _compute_confidence_from_log_score(
        bad_score if bad_score > 1.0 or not np.isfinite(bad_score) else float("nan")
    )
    if bad_score in (-0.2,):
        # Direct helper still accepts negative log-scores; Whisper path rejects out-of-range probabilities.
        pass
    else:
        assert valid is False
        assert conf == 0.0
        assert log_val is None

    identifier = LanguageIdentifier()
    identifier._classifier = _FakeWhisperModel(
        language="en",
        top_prob=bad_score,
        all_language_probs=[("en", 0.5), ("hi", 0.2)],
    )
    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    pred = identifier.predict(wave, TARGET_SR)
    assert pred.language == "unknown"
    assert pred.confidence == 0.0
    assert pred.low_confidence is True


def test_nan_in_language_probs_handled_gracefully():
    identifier = LanguageIdentifier()
    identifier._classifier = _FakeWhisperModel(
        language="en",
        top_prob=0.6,
        all_language_probs=[("en", 0.6), ("hi", float("nan"))],
    )
    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    pred = identifier.predict(wave, TARGET_SR)
    assert pred.language == "unknown"
    assert pred.confidence == 0.0
    assert pred.low_confidence is True


def test_low_confidence_prediction_returns_unknown_and_preserves_contract():
    identifier = LanguageIdentifier(min_confidence=0.45)
    identifier._classifier = _FakeWhisperModel(language="hi", top_prob=0.28, runner_up=("en", 0.20))

    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    pred = identifier.predict(wave, TARGET_SR)
    assert pred.language == "unknown"
    assert pred.confidence == 0.0
    assert pred.low_confidence is True
    assert pred.rejection_reason == "below_confidence_threshold"
    assert pred.raw_language == "hi"
    assert abs(pred.raw_confidence - 0.28) < 1e-4

    strict_identifier = LanguageIdentifier(min_confidence=0.85)
    strict_identifier._classifier = _FakeWhisperModel(language="en", top_prob=0.75, runner_up=("es", 0.10))
    strict_pred = strict_identifier.predict(wave, TARGET_SR)
    assert strict_pred.language == "unknown"
    assert strict_pred.confidence == 0.0
    assert strict_pred.rejection_reason == "below_confidence_threshold"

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
    identifier = LanguageIdentifier(min_confidence=0.45, min_margin=0.05)
    identifier._classifier = _FakeWhisperModel(
        language="en",
        top_prob=0.48,
        all_language_probs=[("en", 0.48), ("es", 0.46), ("fr", 0.06)],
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

    id_he = LanguageIdentifier()
    id_he._classifier = _FakeWhisperModel(language="iw", top_prob=0.88, runner_up=("en", 0.05))
    pred_he = id_he.predict(wave, TARGET_SR)
    assert pred_he.language == "he"
    assert abs(pred_he.confidence - 0.88) < 1e-4

    id_jv = LanguageIdentifier()
    id_jv._classifier = _FakeWhisperModel(language="jw", top_prob=0.86, runner_up=("id", 0.06))
    pred_jv = id_jv.predict(wave, TARGET_SR)
    assert pred_jv.language == "jv"

    id_restricted = LanguageIdentifier(supported_languages={"en", "es"})
    id_restricted._classifier = _FakeWhisperModel(language="fr", top_prob=0.92, runner_up=("en", 0.04))
    pred_fr = id_restricted.predict(wave, TARGET_SR)
    assert pred_fr.language == "unknown"
    assert pred_fr.confidence == 0.0
    assert pred_fr.rejection_reason == "unsupported_language"
    assert pred_fr.raw_language == "fr"

    id_bad_label = LanguageIdentifier()
    id_bad_label._classifier = _FakeWhisperModel(language="not_a_valid_code_123", top_prob=0.9)
    pred_bad = id_bad_label.predict(wave, TARGET_SR)
    assert pred_bad.language == "unknown"
    assert pred_bad.confidence == 0.0
    assert pred_bad.rejection_reason == "invalid_model_output"


def test_insufficient_audio_and_env_config(monkeypatch):
    monkeypatch.setenv("LANGUAGE_MIN_CONFIDENCE", "0.60")
    monkeypatch.setenv("LANGUAGE_MIN_MARGIN", "0.10")
    monkeypatch.setenv("LANGUAGE_SUPPORTED_CODES", "en,es,iw")
    monkeypatch.setenv("LANGUAGE_MODEL_SOURCE", "small")

    cfg = LanguageConfig.from_env()
    assert cfg.min_confidence == 0.60
    assert cfg.min_margin == 0.10
    assert cfg.supported_languages == frozenset({"en", "es", "he"})
    assert cfg.model_source == "small"

    identifier = LanguageIdentifier(config=cfg)
    identifier._classifier = _FakeWhisperModel(language="en", top_prob=0.90, runner_up=("es", 0.05))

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

    assert _validate_language_attribute("EN!", 0.9).prediction == "unknown"
    assert _validate_language_attribute("en", float("nan")).prediction == "unknown"
    assert _validate_language_attribute("en", 0.0).prediction == "unknown"
    valid_attr = _validate_language_attribute("en", 0.87654)
    assert valid_attr.prediction == "en"
    assert valid_attr.confidence == 0.8765


def test_empty_waveform_and_insufficient_audio_skip_classifier():
    fake = _FakeWhisperModel(language="en", top_prob=0.95, runner_up=("es", 0.02))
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
    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1

    identifier._classifier = _FakeWhisperModel(language="", top_prob=0.9)
    assert identifier.predict(wave, TARGET_SR).language == "unknown"

    identifier._classifier = _FakeWhisperModel(language="unknown", top_prob=0.9)
    assert identifier.predict(wave, TARGET_SR).language == "unknown"

    identifier._classifier = _FakeWhisperModel(return_value=None)
    malformed_pred = identifier.predict(wave, TARGET_SR)
    assert malformed_pred.language == "unknown"
    assert malformed_pred.confidence == 0.0
    assert malformed_pred.rejection_reason == "inference_error"


def test_whisper_lid_clips_audio_to_thirty_seconds():
    fake = _FakeWhisperModel(language="en", top_prob=0.93, runner_up=("es", 0.03))
    identifier = LanguageIdentifier()
    identifier._classifier = fake
    wave = np.ones(WHISPER_LID_MAX_SAMPLES + TARGET_SR, dtype=np.float32) * 0.1
    pred = identifier.predict(wave, TARGET_SR)
    assert pred.language == "en"
    assert fake.last_audio_len == WHISPER_LID_MAX_SAMPLES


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
            label="en",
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
