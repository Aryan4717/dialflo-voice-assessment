"""Unit and integration tests for classification and confidence calibration metrics."""
from __future__ import annotations

import io
import json
from pathlib import Path
import wave

import numpy as np
import pytest

from app.gender import GenderClassifier, GenderPrediction
from app.language import LanguageIdentifier, LanguagePrediction
from evaluation.scripts.metrics import (
    EvaluationRecord,
    compute_calibration_metrics,
    compute_classification_metrics,
)
from evaluation.scripts.run_evaluation import (
    evaluate_gender_samples,
    evaluate_language_samples,
    run_dataset_evaluation,
)
from evaluation.scripts.dataset_loader import DatasetSample

TAB = "\x09"
NL = "\x0a"


def _make_wav_bytes(duration_sec: float = 2.0, sr: int = 16000, amp: float = 0.3) -> bytes:
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = amp * np.sin(2.0 * np.pi * 220.0 * t)
    pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_classification_metrics_exact_calculations_and_unknown_handling():
    records = [
        # en: 2 TP, 1 FP (from es), 1 FN (predicted unknown) -> P=2/3, R=2/3, F1=2/3
        EvaluationRecord("1", "en", "en", 0.90),
        EvaluationRecord("2", "en", "en", 0.85),
        EvaluationRecord("3", "en", "unknown", 0.0),  # unknown must NEVER count as correct
        # es: 1 TP, 0 FP, 1 FN (predicted en) -> P=1.0, R=0.5, F1=2/3
        EvaluationRecord("4", "es", "es", 0.80),
        EvaluationRecord("5", "es", "en", 0.60),
        # hi: 0 TP, 0 FP, 1 FN (predicted unknown) -> P=0.0, R=0.0, F1=0.0
        EvaluationRecord("6", "hi", "unknown", 0.0),
        # missing ground truth -> excluded from evaluated_samples and counted separately
        EvaluationRecord("7", None, "en", 0.95),
        EvaluationRecord("8", "", "unknown", 0.0),
    ]

    metrics = compute_classification_metrics(records)
    assert metrics.total_records == 8
    assert metrics.missing_label_count == 2
    assert metrics.evaluated_samples == 6
    assert metrics.correct_count == 3
    assert metrics.unknown_count == 2
    assert abs(metrics.accuracy - (3 / 6)) < 1e-6
    assert abs(metrics.coverage - (4 / 6)) < 1e-6
    assert metrics.selective_accuracy is not None
    assert abs(metrics.selective_accuracy - (3 / 4)) < 1e-6

    assert metrics.per_class["en"].support == 3
    assert abs(metrics.per_class["en"].precision - (2 / 3)) < 1e-5
    assert abs(metrics.per_class["en"].recall - (2 / 3)) < 1e-5
    assert abs(metrics.per_class["en"].f1 - (2 / 3)) < 1e-5

    assert metrics.per_class["es"].support == 2
    assert abs(metrics.per_class["es"].precision - 1.0) < 1e-5
    assert abs(metrics.per_class["es"].recall - 0.5) < 1e-5
    assert abs(metrics.per_class["es"].f1 - (2 / 3)) < 1e-5

    assert metrics.per_class["hi"].support == 1
    assert metrics.per_class["hi"].precision == 0.0
    assert metrics.per_class["hi"].recall == 0.0
    assert metrics.per_class["hi"].f1 == 0.0

    # Macro F1 = (2/3 + 2/3 + 0) / 3 = 4/9
    assert abs(metrics.macro_f1 - (4 / 9)) < 1e-5

    cm = metrics.confusion_matrix
    assert cm.true_labels == ("en", "es", "hi")
    assert cm.predicted_labels == ("en", "es", "hi", "unknown")
    assert cm.matrix == (
        (2, 0, 0, 1),  # en -> 2 en, 1 unknown
        (1, 1, 0, 0),  # es -> 1 en, 1 es
        (0, 0, 0, 1),  # hi -> 1 unknown
    )


def test_classification_metrics_handles_zero_coverage_and_imbalance():
    all_unknown = [
        EvaluationRecord("1", "male", "unknown", 0.0),
        EvaluationRecord("2", "female", "unknown", 0.0),
    ]
    m_zero = compute_classification_metrics(all_unknown)
    assert m_zero.accuracy == 0.0
    assert m_zero.coverage == 0.0
    assert m_zero.selective_accuracy is None
    assert m_zero.unknown_count == 2

    # Heavy class imbalance: 9 'en' all right, 1 'ta' predicted as 'en'
    imbalanced = [EvaluationRecord(f"e{i}", "en", "en", 0.9) for i in range(9)] + [
        EvaluationRecord("t0", "ta", "en", 0.7)
    ]
    m_imb = compute_classification_metrics(imbalanced)
    assert abs(m_imb.accuracy - 0.9) < 1e-6
    # 'en' F1 = 2*(0.9*1)/(1.9) ~= 0.947368, 'ta' F1 = 0.0 -> macro_f1 ~= 0.473684
    assert m_imb.macro_f1 < 0.5
    assert m_imb.weighted_f1 > 0.8


def test_calibration_metrics_ece_brier_and_bands():
    # Perfect calibration (all confident 1.0 and correct, or 0.0 and wrong)
    perfect = [
        EvaluationRecord("1", "male", "male", 1.0, class_probabilities={"male": 1.0, "female": 0.0}),
        EvaluationRecord("2", "female", "female", 1.0, class_probabilities={"male": 0.0, "female": 1.0}),
    ]
    cal_perf = compute_calibration_metrics(perfect, n_bins=10)
    assert cal_perf.ece == 0.0
    assert cal_perf.top_label_brier_score == 0.0
    assert cal_perf.multiclass_brier_score == 0.0

    # Hand-verified miscalibrated case across two bins (n_bins=5 -> bin width 0.2):
    # Sample 1: conf=0.9 (bin [0.8, 1.0]), correct=1 -> top_brier=(0.9-1)^2=0.01, multi_brier=0.01+0.01=0.02
    # Sample 2: conf=0.9 (bin [0.8, 1.0]), correct=0 -> top_brier=(0.9-0)^2=0.81, multi_brier=0.81+0.81=1.62
    # Sample 3: conf=0.3 (bin [0.2, 0.4]), raw_pred='male', true='male', correct=1 (abstained to unknown) -> top_brier=(0.3-1)^2=0.49
    # Sample 4: insufficient audio (unscored -> excluded from calibration)
    records = [
        EvaluationRecord(
            "1", "female", "female", 0.9, raw_predicted_label="female", raw_confidence=0.9,
            class_probabilities={"male": 0.1, "female": 0.9},
        ),
        EvaluationRecord(
            "2", "male", "female", 0.9, raw_predicted_label="female", raw_confidence=0.9,
            class_probabilities={"male": 0.1, "female": 0.9},
        ),
        EvaluationRecord(
            "3", "male", "unknown", 0.0, raw_predicted_label="male", raw_confidence=0.3,
            class_probabilities={"male": 0.3, "female": 0.7},
        ),
        EvaluationRecord(
            "4", "female", "unknown", 0.0, raw_predicted_label=None, raw_confidence=None,
            audio_quality="insufficient",
        ),
    ]
    cal = compute_calibration_metrics(records, n_bins=5)
    assert cal.scored_samples == 3
    assert cal.unscored_samples == 1
    # Bin 1 (0.2-0.4): count=1, avg_conf=0.3, emp_acc=1.0, gap=0.7
    # Bin 4 (0.8-1.0): count=2, avg_conf=0.9, emp_acc=0.5, gap=0.4
    # ECE = (1/3)*0.7 + (2/3)*0.4 = 1.5/3 = 0.5
    assert cal.ece is not None and abs(cal.ece - 0.5) < 1e-5
    # Top Brier = (0.01 + 0.81 + 0.49) / 3 = 1.31 / 3 = 0.436667
    assert cal.top_label_brier_score is not None and abs(cal.top_label_brier_score - (1.31 / 3.0)) < 1e-5
    # Multiclass Brier = (0.02 + 1.62 + (0.7^2 + 0.7^2)) / 3 = (0.02 + 1.62 + 0.98) / 3 = 2.62 / 3
    assert cal.multiclass_brier_score is not None and abs(cal.multiclass_brier_score - (2.62 / 3.0)) < 1e-5

    assert cal.confidence_distribution.count == 3
    assert abs((cal.confidence_distribution.mean or 0.0) - 0.7) < 1e-5
    bands = {b.band_label: b for b in cal.accuracy_by_confidence_band}
    assert bands["0.00-0.40"].count == 1 and bands["0.00-0.40"].accuracy == 1.0
    assert bands["0.80-1.00"].count == 2 and bands["0.80-1.00"].accuracy == 0.5


def test_separate_language_and_gender_evaluation_runners_and_report_json(tmp_path, monkeypatch):
    good_wav = tmp_path / "good.wav"
    silent_wav = tmp_path / "silent.wav"
    corrupt_wav = tmp_path / "corrupt.wav"
    good_wav.write_bytes(_make_wav_bytes(2.0, amp=0.3))
    silent_wav.write_bytes(_make_wav_bytes(2.0, amp=0.0))
    corrupt_wav.write_bytes(b"bad-audio")

    lang_samples = [
        DatasetSample("s1", good_wav, "common_voice", "test", "spk1", language="en", raw_language="en"),
        DatasetSample("s2", silent_wav, "common_voice", "test", "spk2", language="es", raw_language="es"),
        DatasetSample("s3", corrupt_wav, "common_voice", "test", "spk3", language="fr", raw_language="fr"),
    ]
    lang_id = LanguageIdentifier()
    monkeypatch.setattr(
        lang_id,
        "predict_audio",
        lambda _a: LanguagePrediction(
            language="en", label="en: English", confidence=0.92, raw_language="en", raw_confidence=0.92, low_confidence=False
        ),
    )

    lang_report = evaluate_language_samples(
        lang_samples,
        lang_id,
        dataset_name="common_voice",
        split="test",
        dataset_skipped_counts={"missing_audio_file": 1},
    )
    assert lang_report.task == "language"
    assert lang_report.unique_speakers == 3
    assert lang_report.dataset_skipped_counts == {"missing_audio_file": 1}
    assert lang_report.inference_skipped_counts["corrupted_or_unreadable_audio"] == 1
    assert lang_report.inference_skipped_counts["insufficient_audio_quality"] == 1
    assert lang_report.classification.evaluated_samples == 2
    assert lang_report.classification.correct_count == 1
    assert lang_report.classification.unknown_count == 1
    assert lang_report.calibration.scored_samples == 1
    assert lang_report.calibration.unscored_samples == 1

    # Gender evaluation stays completely separate
    gender_samples = [
        DatasetSample("g1", good_wav, "common_voice", "test", "spk1", gender="female", raw_gender="female"),
    ]
    gender_clf = GenderClassifier()
    monkeypatch.setattr(
        gender_clf,
        "predict_audio",
        lambda _a: GenderPrediction(
            gender="female",
            confidence=0.88,
            scores={"male": 0.12, "female": 0.88},
            raw_gender="female",
            raw_confidence=0.88,
        ),
    )
    gender_report = evaluate_gender_samples(
        gender_samples, gender_clf, dataset_name="common_voice", split="test"
    )
    assert gender_report.task == "gender"
    assert gender_report.classification.accuracy == 1.0
    assert gender_report.calibration.multiclass_brier_score is not None

    out_file = tmp_path / "reports" / "gender_report.json"
    gender_report.save_json(out_file)
    loaded_json = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded_json["task"] == "gender"
    assert loaded_json["classification"]["accuracy"] == 1.0

    # Reject invalid dataset/task combination
    with pytest.raises(ValueError):
        run_dataset_evaluation(dataset="voxceleb", task="language")
