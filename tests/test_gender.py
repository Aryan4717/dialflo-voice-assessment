"""Unit and optional local-cache integration tests for perceived vocal gender classification."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pytest
import torch

from app.audio import AudioData, TARGET_SR, ingest_audio
from app.gender import ECAPA_gender, GenderClassifier, GenderConfig


class _FakeGenderModel:
    """Deterministic PyTorch-style mock returning raw 2-class logits `[male, female]`."""

    def __init__(
        self,
        logits: tuple[float, float] = (2.0, 0.0),
        raise_on_infer: Exception | None = None,
        bad_tensor: torch.Tensor | None = None,
    ) -> None:
        self.logits = logits
        self.raise_on_infer = raise_on_infer
        self.bad_tensor = bad_tensor
        self.calls = 0
        self.last_shape: tuple[int, ...] | None = None

    def eval(self):
        return self

    def to(self, _device: str):
        return self

    def __call__(self, wavs: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        self.last_shape = tuple(wavs.shape)
        if self.raise_on_infer is not None:
            raise self.raise_on_infer
        if self.bad_tensor is not None:
            return self.bad_tensor
        return torch.tensor([[self.logits[0], self.logits[1]]], dtype=torch.float32)


def test_gender_classifier_loads_once_and_reuses_model(monkeypatch, tmp_path):
    load_calls = 0
    fake_model = _FakeGenderModel(logits=(2.0, 0.0))

    def _fake_from_pretrained(source, cache_dir=None):
        nonlocal load_calls
        load_calls += 1
        assert source == "JaesungHuh/voice-gender-classifier"
        return fake_model

    monkeypatch.setattr(ECAPA_gender, "from_pretrained", staticmethod(_fake_from_pretrained))

    clf = GenderClassifier(cache_dir=str(tmp_path / "hf_cache"))
    assert clf.is_loaded is False
    assert clf.load() is True
    assert clf.load() is True
    assert load_calls == 1
    assert clf.is_loaded is True

    wave = (0.2 * np.sin(2.0 * np.pi * 150.0 * np.arange(32000, dtype=np.float32) / TARGET_SR)).astype(np.float32)
    p1 = clf.predict(wave, TARGET_SR)
    p2 = clf.predict(wave, TARGET_SR)

    assert load_calls == 1
    assert fake_model.calls == 2
    assert fake_model.last_shape == (1, 32000)
    assert p1.gender == "male"
    expected_prob = float(torch.softmax(torch.tensor([2.0, 0.0]), dim=-1)[0].item())
    assert abs(p1.confidence - expected_prob) < 1e-4
    assert p1.score_meaning == "uncalibrated_softmax_posterior"
    assert p1.raw_logits == (2.0, 0.0)
    assert abs(p1.scores["male"] + p1.scores["female"] - 1.0) < 1e-4
    assert p2.gender == "male"


def test_gender_classifier_handles_init_and_inference_failures(monkeypatch, tmp_path):
    def _broken_from_pretrained(source, cache_dir=None):
        raise OSError("hub unavailable")

    monkeypatch.setattr(ECAPA_gender, "from_pretrained", staticmethod(_broken_from_pretrained))

    clf = GenderClassifier(cache_dir=str(tmp_path / "broken_cache"))
    assert clf.load() is False
    assert clf.is_loaded is False
    assert clf.load_error == "hub unavailable"

    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    pred_unavail = clf.predict(wave, TARGET_SR)
    assert pred_unavail.gender == "unknown"
    assert pred_unavail.confidence == 0.0
    assert pred_unavail.rejection_reason == "model_unavailable"

    # Runtime exception inside forward pass
    clf._model = _FakeGenderModel(raise_on_infer=RuntimeError("kernel crash"))
    pred_err = clf.predict(wave, TARGET_SR)
    assert pred_err.gender == "unknown"
    assert pred_err.confidence == 0.0
    assert pred_err.rejection_reason == "inference_error"


@pytest.mark.parametrize(
    "bad_tensor",
    [
        torch.tensor([[float("nan"), 0.5]], dtype=torch.float32),
        torch.tensor([[float("inf"), 0.0]], dtype=torch.float32),
        torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32),  # wrong class count
        torch.tensor([0.1, 0.9], dtype=torch.float32),         # wrong rank
    ],
)
def test_gender_classifier_rejects_invalid_model_outputs(bad_tensor):
    clf = GenderClassifier()
    clf._model = _FakeGenderModel(bad_tensor=bad_tensor)
    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    pred = clf.predict(wave, TARGET_SR)
    assert pred.gender == "unknown"
    assert pred.confidence == 0.0
    assert pred.rejection_reason == "invalid_model_output"


def test_gender_classifier_low_confidence_and_insufficient_audio_gating(monkeypatch):
    clf = GenderClassifier(min_confidence=0.60)
    # Logits [0.1, 0.0] -> softmax ~ [0.525, 0.475] < 0.60 -> unknown
    fake = _FakeGenderModel(logits=(0.1, 0.0))
    clf._model = fake

    good_audio = AudioData(
        waveform=np.ones(TARGET_SR, dtype=np.float32) * 0.1,
        sample_rate=TARGET_SR,
        duration_sec=1.0,
        quality="good",
    )
    uncertain = clf.predict_audio(good_audio)
    assert uncertain.gender == "unknown"
    assert uncertain.confidence == 0.0
    assert uncertain.rejection_reason == "below_confidence_threshold"
    assert uncertain.raw_gender == "male"
    assert 0.50 < uncertain.raw_confidence < 0.60
    assert fake.calls == 1

    insufficient_audio = AudioData(
        waveform=np.zeros(TARGET_SR, dtype=np.float32),
        sample_rate=TARGET_SR,
        duration_sec=1.0,
        quality="insufficient",
    )
    skipped = clf.predict_audio(insufficient_audio)
    assert skipped.gender == "unknown"
    assert skipped.confidence == 0.0
    assert skipped.rejection_reason == "insufficient_audio_quality"
    assert fake.calls == 1  # model not called on insufficient audio

    monkeypatch.setenv("GENDER_MIN_CONFIDENCE", "0.75")
    monkeypatch.setenv("GENDER_DEGRADED_MIN_CONFIDENCE", "0.85")
    cfg = GenderConfig.from_env()
    assert cfg.min_confidence == 0.75
    assert cfg.degraded_min_confidence == 0.85


def test_gender_classifier_degraded_audio_requires_higher_confidence():
    clf = GenderClassifier(min_confidence=0.60, degraded_min_confidence=0.75)
    # Logits [0.8, 0.0] -> softmax ~ [0.690, 0.310] -> passes 'good' (>= 0.60), abstains on 'degraded' (< 0.75)
    clf._model = _FakeGenderModel(logits=(0.8, 0.0))

    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    good_pred = clf.predict_audio(
        AudioData(waveform=wave, sample_rate=TARGET_SR, duration_sec=1.0, quality="good")
    )
    assert good_pred.gender == "male"
    assert 0.65 < good_pred.confidence < 0.72

    degraded_pred = clf.predict_audio(
        AudioData(waveform=wave, sample_rate=TARGET_SR, duration_sec=1.0, quality="degraded")
    )
    assert degraded_pred.gender == "unknown"
    assert degraded_pred.confidence == 0.0
    assert degraded_pred.rejection_reason == "low_quality_uncertain"

    # High confidence on degraded audio (>= 0.75) is still accepted
    clf._model = _FakeGenderModel(logits=(0.0, 2.0))  # ~0.8808 female
    strong_degraded = clf.predict_audio(
        AudioData(waveform=wave, sample_rate=TARGET_SR, duration_sec=1.0, quality="degraded")
    )
    assert strong_degraded.gender == "female"
    assert strong_degraded.confidence > 0.85


def test_gender_classifier_probability_mode_and_category_validation():
    wave = np.ones(TARGET_SR, dtype=np.float32) * 0.1

    # When output_kind="probabilities", no second softmax should distort [0.15, 0.85]
    prob_clf = GenderClassifier(min_confidence=0.60, output_kind="probabilities")
    prob_clf._model = _FakeGenderModel(logits=(0.15, 0.85))
    pred = prob_clf.predict(wave, TARGET_SR)
    assert pred.gender == "female"
    assert abs(pred.confidence - 0.85) < 1e-6
    assert pred.raw_logits is None

    # Invalid probability distribution (does not sum to 1 or negative) -> rejected
    prob_clf._model = _FakeGenderModel(logits=(0.9, 0.9))
    assert prob_clf.predict(wave, TARGET_SR).gender == "unknown"
    prob_clf._model = _FakeGenderModel(logits=(-0.2, 1.2))
    assert prob_clf.predict(wave, TARGET_SR).gender == "unknown"

    # Invalid output category in pred2gender -> rejected
    cat_clf = GenderClassifier()
    bad_cat_model = _FakeGenderModel(logits=(2.0, 0.0))
    bad_cat_model.pred2gender = {0: "invalid_label", 1: "female"}  # type: ignore[attr-defined]
    cat_clf._model = bad_cat_model
    bad_cat_pred = cat_clf.predict(wave, TARGET_SR)
    assert bad_cat_pred.gender == "unknown"
    assert bad_cat_pred.confidence == 0.0
    assert bad_cat_pred.rejection_reason == "invalid_output_category"


def test_real_gender_classifier_with_cached_weights():
    hf_home = Path(os.getenv("HF_HOME", ".cache/huggingface"))
    model_cache_glob = list(
        hf_home.glob("models--JaesungHuh--voice-gender-classifier/snapshots/*/model.safetensors")
    ) or list(
        hf_home.glob("hub/models--JaesungHuh--voice-gender-classifier/snapshots/*/model.safetensors")
    )
    if not model_cache_glob:
        pytest.skip("JaesungHuh/voice-gender-classifier weights not cached locally")
    if shutil.which("say") is None:
        pytest.skip("macOS 'say' TTS not available to synthesize speech")

    clf = GenderClassifier(cache_dir=str(hf_home))
    assert clf.load() is True

    with tempfile.TemporaryDirectory() as tmpdir:
        for voice, expected in (("Samantha", "female"), ("Daniel", "male")):
            aiff = os.path.join(tmpdir, f"{voice}.aiff")
            wav = os.path.join(tmpdir, f"{voice}.wav")
            res = subprocess.run(
                ["say", "-v", voice, "-o", aiff, "Hello, thank you for calling support today."],
                capture_output=True,
            )
            if res.returncode != 0:
                pytest.skip(f"Voice {voice} unavailable on this system")
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", aiff, "-ar", "16000", "-ac", "1", wav],
                check=True,
            )
            audio_data = ingest_audio(Path(wav).read_bytes())
            pred = clf.predict_audio(audio_data)
            assert pred.gender == expected
            assert pred.confidence > 0.75
