"""Tests for structured evaluation reports, terminal formatting, suite execution, and CLI."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import wave

import numpy as np

from app.gender import GenderClassifier, GenderPrediction
from app.language import LanguageIdentifier, LanguagePrediction
from evaluation.scripts.report import format_report_terminal, format_suite_terminal
from evaluation.scripts.run_evaluation import run_evaluation_suite

TAB = "\x09"
NL = "\x0a"


def _make_wav_bytes(duration_sec: float = 1.6, sr: int = 16000, amp: float = 0.3) -> bytes:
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


def test_suite_reports_missing_datasets_cleanly_without_fabricating_numbers(tmp_path):
    reports_dir = tmp_path / "reports"
    suite = run_evaluation_suite(
        reports_dir=reports_dir,
        common_voice_dir=tmp_path / "missing_cv",
        voxceleb_dir=tmp_path / "missing_vox",
        split="test",
    )
    assert len(suite.entries) == 3
    assert all(e.status == "missing_dataset" and e.report is None for e in suite.entries)

    summary_text = format_suite_terminal(suite)
    assert "missing_dataset" in summary_text
    assert "never combined into a single accuracy score" in summary_text

    summary_json = json.loads((reports_dir / "evaluation_summary_test.json").read_text(encoding="utf-8"))
    assert len(summary_json["entries"]) == 3
    assert all(e["report"] is None for e in summary_json["entries"])


def test_suite_generates_separate_reports_and_readable_terminal_output(tmp_path, monkeypatch):
    wav_bytes = _make_wav_bytes(1.6)

    # Create synthetic Common Voice v20 corpus with language + gender labels
    cv_dir = tmp_path / "cv"
    en_dir = cv_dir / "cv-corpus-20.0" / "en"
    (en_dir / "clips").mkdir(parents=True)
    (en_dir / "clips" / "en1.wav").write_bytes(wav_bytes)
    (en_dir / "clips" / "en2.wav").write_bytes(wav_bytes)
    cv_rows = [
        TAB.join(["client_id", "path", "locale", "gender"]),
        TAB.join(["spk1", "en1.wav", "en", "female"]),
        TAB.join(["spk2", "en2.wav", "en", "male"]),
        TAB.join(["spk3", "missing.wav", "en", "male"]),
    ]
    (en_dir / "test.tsv").write_text(NL.join(cv_rows) + NL, encoding="utf-8")

    # Create synthetic VoxCeleb1 test corpus
    vox_dir = tmp_path / "vox"
    (vox_dir / "wav" / "id10001" / "vid1").mkdir(parents=True)
    (vox_dir / "wav" / "id10001" / "vid1" / "00001.wav").write_bytes(wav_bytes)
    vox_rows = [
        TAB.join(["VoxCeleb1 ID", "VGGFace1 ID", "Gender", "Nationality", "Set"]),
        TAB.join(["id10001", "Speaker_A", "f", "USA", "test"]),
    ]
    (vox_dir / "vox1_meta.csv").write_text(NL.join(vox_rows) + NL, encoding="utf-8")

    lang_id = LanguageIdentifier()
    lang_id._classifier = object()
    monkeypatch.setattr(
        lang_id,
        "predict_audio",
        lambda _a: LanguagePrediction(
            language="en",
            label="en: English",
            confidence=0.91,
            raw_language="en",
            raw_confidence=0.91,
            low_confidence=False,
        ),
    )

    gender_clf = GenderClassifier()
    gender_clf._model = object()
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

    reports_dir = tmp_path / "reports"
    suite = run_evaluation_suite(
        reports_dir=reports_dir,
        common_voice_dir=cv_dir,
        voxceleb_dir=vox_dir,
        split="test",
        identifier=lang_id,
        classifier=gender_clf,
    )

    by_key = {(e.dataset_name, e.task): e for e in suite.entries}
    assert by_key[("common_voice", "language")].status == "evaluated"
    assert by_key[("common_voice", "gender")].status == "evaluated"
    assert by_key[("voxceleb", "gender")].status == "evaluated"

    # Verify separate JSON reports exist and contain all 16 required fields
    cv_lang_json = json.loads((reports_dir / "common_voice_language_test.json").read_text(encoding="utf-8"))
    for key in (
        "dataset_name",
        "dataset_version",
        "evaluated_at",
        "model_name",
        "model_version",
        "total_samples",
        "unique_speakers",
        "total_skipped_samples",
        "classification",
        "calibration",
        "latency",
    ):
        assert key in cv_lang_json
    assert cv_lang_json["dataset_version"] == "cv-corpus-20.0"
    assert cv_lang_json["classification"]["class_distribution"] == {"en": 2}
    assert cv_lang_json["classification"]["unknown_rate"] == 0.0
    assert (reports_dir / "common_voice_gender_test.json").is_file()
    assert (reports_dir / "voxceleb_gender_test.json").is_file()

    # Verify terminal formatting renders readable metrics & tables
    lang_report = by_key[("common_voice", "language")].report
    assert lang_report is not None
    terminal_out = format_report_terminal(lang_report)
    assert "EVALUATION REPORT — COMMON_VOICE (LANGUAGE / test)" in terminal_out
    assert "cv-corpus-20.0" in terminal_out
    assert "Macro F1" in terminal_out
    assert "Confusion Matrix" in terminal_out
    assert "ECE (" in terminal_out
    assert "Processing Latency:" in terminal_out

    suite_out = format_suite_terminal(suite)
    assert "common_voice" in suite_out and "voxceleb" in suite_out


def test_single_command_cli_runs_cleanly_from_repo_root(tmp_path):
    reports_dir = tmp_path / "cli_reports"
    env = os.environ.copy()
    env["EVAL_COMMON_VOICE_DIR"] = str(tmp_path / "missing_cv")
    env["EVAL_VOXCELEB_DIR"] = str(tmp_path / "missing_vox")
    proc = subprocess.run(
        [
            ".venv/bin/python",
            "evaluation/scripts/run_evaluation.py",
            "--reports-dir",
            str(reports_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert proc.returncode == 0
    assert "EVALUATION SUITE SUMMARY" in proc.stdout
    assert "missing_dataset" in proc.stdout
    assert (reports_dir / "evaluation_summary_test.json").is_file()
