"""Single-command evaluation harness for public speech datasets.

Run directly from the repository root:
    python evaluation/scripts/run_evaluation.py

Evaluates language identification and perceived vocal gender classification
separately against locally extracted datasets without automatically downloading
external corpora, prints readable terminal reports + comparison summary, and
writes structured JSON reports under `evaluation/reports/` (gitignored).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Iterable, Literal

# Ensure `python evaluation/scripts/run_evaluation.py` resolves `app.*` and `evaluation.*`
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import faster_whisper  # noqa: E402
import torch  # noqa: E402

from app.audio import AudioValidationError, ingest_audio  # noqa: E402
from app.gender import GenderClassifier  # noqa: E402
from app.language import LanguageIdentifier  # noqa: E402
from evaluation.scripts.dataset_loader import (  # noqa: E402
    DatasetLoadResult,
    DatasetSample,
    load_common_voice,
    load_voxceleb,
)
from evaluation.scripts.metrics import (  # noqa: E402
    EvaluationRecord,
    EvaluationReport,
    compute_calibration_metrics,
    compute_classification_metrics,
    compute_latency_summary,
    utc_now_iso,
)
from evaluation.scripts.report import (  # noqa: E402
    EvaluationSuiteReport,
    SuiteDatasetEntry,
    build_suite_report,
    format_report_terminal,
    format_suite_terminal,
)

DEFAULT_REPORTS_DIR = Path("evaluation/reports")


def evaluate_language_samples(
    samples: Iterable[DatasetSample],
    identifier: LanguageIdentifier,
    *,
    dataset_name: str,
    dataset_version: str = "unknown",
    split: str,
    dataset_skipped_counts: dict[str, int] | None = None,
    speaker_independent: bool = True,
    n_bins: int = 10,
) -> EvaluationReport:
    """Evaluate `LanguageIdentifier` independently on labeled samples."""
    sample_list = list(samples)
    records: list[EvaluationRecord] = []
    inf_skipped: dict[str, int] = {}
    latencies: list[int] = []
    speakers: set[str] = set()

    for sample in sample_list:
        if sample.speaker_id:
            speakers.add(sample.speaker_id)

        t0 = time.perf_counter()
        try:
            raw_bytes = sample.audio_path.read_bytes()
            audio_data = ingest_audio(raw_bytes)
        except (AudioValidationError, OSError):
            inf_skipped["corrupted_or_unreadable_audio"] = (
                inf_skipped.get("corrupted_or_unreadable_audio", 0) + 1
            )
            continue

        if audio_data.quality == "insufficient":
            inf_skipped["insufficient_audio_quality"] = (
                inf_skipped.get("insufficient_audio_quality", 0) + 1
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            latencies.append(latency_ms)
            records.append(
                EvaluationRecord(
                    sample_id=sample.sample_id,
                    true_label=sample.language,
                    predicted_label="unknown",
                    confidence=0.0,
                    raw_predicted_label=None,
                    raw_confidence=None,
                    audio_quality=audio_data.quality,
                    latency_ms=latency_ms,
                    speaker_id=sample.speaker_id,
                )
            )
            continue

        pred = identifier.predict_audio(audio_data)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        latencies.append(latency_ms)

        records.append(
            EvaluationRecord(
                sample_id=sample.sample_id,
                true_label=sample.language,
                predicted_label=pred.language,
                confidence=pred.confidence,
                raw_predicted_label=pred.raw_language,
                raw_confidence=pred.raw_confidence if pred.raw_confidence > 0.0 else None,
                audio_quality=audio_data.quality,
                latency_ms=latency_ms,
                speaker_id=sample.speaker_id,
            )
        )

    ds_skips = dict(dataset_skipped_counts or {})
    total_skipped = sum(ds_skips.values()) + sum(inf_skipped.values())
    total_samples = len(sample_list) + sum(ds_skips.values())

    return EvaluationReport(
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        task="language",
        split=split,
        evaluated_at=utc_now_iso(),
        model_name=f"faster-whisper/{identifier.source}",
        model_version=f"faster-whisper=={faster_whisper.__version__} (compute_type={identifier.compute_type})",
        speaker_independent=speaker_independent,
        unique_speakers=len(speakers) if speakers else None,
        total_samples=total_samples,
        total_skipped_samples=total_skipped,
        dataset_skipped_counts=ds_skips,
        inference_skipped_counts=inf_skipped,
        classification=compute_classification_metrics(records),
        calibration=compute_calibration_metrics(records, n_bins=n_bins),
        latency=compute_latency_summary(latencies),
        notes=(
            "Evaluates Whisper language detection independently on language labels.",
            "Unknown predictions are never counted as correct; confidence scores are Whisper language probabilities.",
        ),
    )


def evaluate_gender_samples(
    samples: Iterable[DatasetSample],
    classifier: GenderClassifier,
    *,
    dataset_name: str,
    dataset_version: str = "unknown",
    split: str,
    dataset_skipped_counts: dict[str, int] | None = None,
    speaker_independent: bool = True,
    n_bins: int = 10,
) -> EvaluationReport:
    """Evaluate `GenderClassifier` independently on labeled samples."""
    sample_list = list(samples)
    records: list[EvaluationRecord] = []
    inf_skipped: dict[str, int] = {}
    latencies: list[int] = []
    speakers: set[str] = set()

    for sample in sample_list:
        if sample.speaker_id:
            speakers.add(sample.speaker_id)

        t0 = time.perf_counter()
        try:
            raw_bytes = sample.audio_path.read_bytes()
            audio_data = ingest_audio(raw_bytes)
        except (AudioValidationError, OSError):
            inf_skipped["corrupted_or_unreadable_audio"] = (
                inf_skipped.get("corrupted_or_unreadable_audio", 0) + 1
            )
            continue

        if audio_data.quality == "insufficient":
            inf_skipped["insufficient_audio_quality"] = (
                inf_skipped.get("insufficient_audio_quality", 0) + 1
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            latencies.append(latency_ms)
            records.append(
                EvaluationRecord(
                    sample_id=sample.sample_id,
                    true_label=sample.gender,
                    predicted_label="unknown",
                    confidence=0.0,
                    raw_predicted_label=None,
                    raw_confidence=None,
                    class_probabilities=None,
                    audio_quality=audio_data.quality,
                    latency_ms=latency_ms,
                    speaker_id=sample.speaker_id,
                )
            )
            continue

        pred = classifier.predict_audio(audio_data)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        latencies.append(latency_ms)

        records.append(
            EvaluationRecord(
                sample_id=sample.sample_id,
                true_label=sample.gender,
                predicted_label=pred.gender,
                confidence=pred.confidence,
                raw_predicted_label=pred.raw_gender if pred.raw_gender != "unknown" else None,
                raw_confidence=pred.raw_confidence if pred.raw_confidence > 0.0 else None,
                class_probabilities=pred.scores or None,
                audio_quality=audio_data.quality,
                latency_ms=latency_ms,
                speaker_id=sample.speaker_id,
            )
        )

    ds_skips = dict(dataset_skipped_counts or {})
    total_skipped = sum(ds_skips.values()) + sum(inf_skipped.values())
    total_samples = len(sample_list) + sum(ds_skips.values())

    return EvaluationReport(
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        task="gender",
        split=split,
        evaluated_at=utc_now_iso(),
        model_name=classifier.source,
        model_version=f"ECAPA_gender (torch=={torch.__version__})",
        speaker_independent=speaker_independent,
        unique_speakers=len(speakers) if speakers else None,
        total_samples=total_samples,
        total_skipped_samples=total_skipped,
        dataset_skipped_counts=ds_skips,
        inference_skipped_counts=inf_skipped,
        classification=compute_classification_metrics(records),
        calibration=compute_calibration_metrics(records, n_bins=n_bins),
        latency=compute_latency_summary(latencies),
        notes=(
            "Evaluates perceived vocal gender categories independently on binary-labeled samples.",
            "Note: VoxCeleb2 dev was used to train JaesungHuh/voice-gender-classifier; evaluate only on disjoint test splits.",
        ),
    )


def run_dataset_evaluation(
    *,
    dataset: Literal["common_voice", "voxceleb"],
    task: Literal["language", "gender"],
    dataset_dir: str | Path | None = None,
    split: str = "test",
    max_samples: int | None = None,
    output_path: str | Path | None = None,
    identifier: LanguageIdentifier | None = None,
    classifier: GenderClassifier | None = None,
) -> EvaluationReport:
    """Load a single public dataset and evaluate one attribute task independently."""
    if dataset == "voxceleb" and task == "language":
        raise ValueError("VoxCeleb does not provide spoken-language labels; use Common Voice for language evaluation.")

    loaded: DatasetLoadResult
    if dataset == "common_voice":
        loaded = load_common_voice(
            dataset_dir,
            split=split,
            require_language_match=(task == "language"),
            validate_audio=False,
            max_samples=max_samples,
        )
    else:
        loaded = load_voxceleb(
            dataset_dir,
            allowed_sets=(split,),
            validate_audio=False,
            max_samples=max_samples,
        )

    if task == "language":
        lang_model = identifier or LanguageIdentifier()
        if not lang_model.is_loaded and not lang_model.load():
            raise RuntimeError(f"Failed to initialize language model: {lang_model.load_error}")
        report = evaluate_language_samples(
            loaded.samples,
            lang_model,
            dataset_name=dataset,
            dataset_version=loaded.dataset_version,
            split=split,
            dataset_skipped_counts=loaded.skip_counts,
        )
    else:
        gender_model = classifier or GenderClassifier()
        if not gender_model.is_loaded and not gender_model.load():
            raise RuntimeError(f"Failed to initialize gender model: {gender_model.load_error}")
        report = evaluate_gender_samples(
            loaded.samples,
            gender_model,
            dataset_name=dataset,
            dataset_version=loaded.dataset_version,
            split=split,
            dataset_skipped_counts=loaded.skip_counts,
        )

    if output_path is not None:
        report.save_json(output_path)
    return report


def run_evaluation_suite(
    *,
    reports_dir: str | Path = DEFAULT_REPORTS_DIR,
    common_voice_dir: str | Path | None = None,
    voxceleb_dir: str | Path | None = None,
    split: str = "test",
    max_samples: int | None = None,
    identifier: LanguageIdentifier | None = None,
    classifier: GenderClassifier | None = None,
) -> EvaluationSuiteReport:
    """Run all applicable dataset evaluations separately and write JSON + summary reports."""
    out_root = Path(reports_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    entries: list[SuiteDatasetEntry] = []

    # 1 & 2. Mozilla Common Voice (language primary + optional CC0 gender subset)
    try:
        cv_loaded = load_common_voice(
            common_voice_dir,
            split=split,
            require_language_match=False,
            validate_audio=False,
            max_samples=max_samples,
        )
    except FileNotFoundError as exc:
        msg = str(exc)
        entries.append(SuiteDatasetEntry("common_voice", "language", split, "missing_dataset", reason=msg))
        entries.append(SuiteDatasetEntry("common_voice", "gender", split, "missing_dataset", reason=msg))
    else:
        # Language evaluation (samples with valid mapped language label)
        lang_samples = [s for s in cv_loaded.samples if s.language]
        if not lang_samples:
            entries.append(
                SuiteDatasetEntry(
                    "common_voice",
                    "language",
                    split,
                    "unavailable_labels",
                    reason="No samples with supported language labels found in Common Voice metadata.",
                )
            )
        else:
            lang_model = identifier or LanguageIdentifier()
            if not lang_model.is_loaded and not lang_model.load():
                entries.append(
                    SuiteDatasetEntry(
                        "common_voice",
                        "language",
                        split,
                        "skipped",
                        reason=f"Language model failed to initialize: {lang_model.load_error}",
                    )
                )
            else:
                lang_report = evaluate_language_samples(
                    lang_samples,
                    lang_model,
                    dataset_name="common_voice",
                    dataset_version=cv_loaded.dataset_version,
                    split=split,
                    dataset_skipped_counts=cv_loaded.skip_counts,
                )
                lang_path = out_root / f"common_voice_language_{split}.json"
                lang_report.save_json(lang_path)
                entries.append(
                    SuiteDatasetEntry(
                        "common_voice",
                        "language",
                        split,
                        "evaluated",
                        report_path=str(lang_path),
                        report=lang_report,
                    )
                )

        # Gender evaluation (optional CC0 subset with male/female labels)
        gender_samples = [s for s in cv_loaded.samples if s.gender]
        if not gender_samples:
            entries.append(
                SuiteDatasetEntry(
                    "common_voice",
                    "gender",
                    split,
                    "unavailable_labels",
                    reason="Common Voice split contains no male/female gender labels.",
                )
            )
        else:
            gender_model = classifier or GenderClassifier()
            if not gender_model.is_loaded and not gender_model.load():
                entries.append(
                    SuiteDatasetEntry(
                        "common_voice",
                        "gender",
                        split,
                        "skipped",
                        reason=f"Gender model failed to initialize: {gender_model.load_error}",
                    )
                )
            else:
                cv_gender_report = evaluate_gender_samples(
                    gender_samples,
                    gender_model,
                    dataset_name="common_voice",
                    dataset_version=cv_loaded.dataset_version,
                    split=split,
                    dataset_skipped_counts=cv_loaded.skip_counts,
                )
                cv_gender_path = out_root / f"common_voice_gender_{split}.json"
                cv_gender_report.save_json(cv_gender_path)
                entries.append(
                    SuiteDatasetEntry(
                        "common_voice",
                        "gender",
                        split,
                        "evaluated",
                        report_path=str(cv_gender_path),
                        report=cv_gender_report,
                    )
                )

    # 3. VoxCeleb (gender only, speaker-disjoint test split)
    try:
        vox_loaded = load_voxceleb(
            voxceleb_dir,
            allowed_sets=(split,),
            validate_audio=False,
            max_samples=max_samples,
        )
    except FileNotFoundError as exc:
        entries.append(SuiteDatasetEntry("voxceleb", "gender", split, "missing_dataset", reason=str(exc)))
    else:
        if not vox_loaded.samples:
            entries.append(
                SuiteDatasetEntry(
                    "voxceleb",
                    "gender",
                    split,
                    "unavailable_labels",
                    reason=f"No valid VoxCeleb '{split}' samples found.",
                )
            )
        else:
            gender_model = classifier or GenderClassifier()
            if not gender_model.is_loaded and not gender_model.load():
                entries.append(
                    SuiteDatasetEntry(
                        "voxceleb",
                        "gender",
                        split,
                        "skipped",
                        reason=f"Gender model failed to initialize: {gender_model.load_error}",
                    )
                )
            else:
                vox_report = evaluate_gender_samples(
                    vox_loaded.samples,
                    gender_model,
                    dataset_name="voxceleb",
                    dataset_version=vox_loaded.dataset_version,
                    split=split,
                    dataset_skipped_counts=vox_loaded.skip_counts,
                )
                vox_path = out_root / f"voxceleb_gender_{split}.json"
                vox_report.save_json(vox_path)
                entries.append(
                    SuiteDatasetEntry(
                        "voxceleb",
                        "gender",
                        split,
                        "evaluated",
                        report_path=str(vox_path),
                        report=vox_report,
                    )
                )

    suite = build_suite_report(entries)
    suite.save_json(out_root / f"evaluation_summary_{split}.json")
    return suite


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run public dataset evaluations for language identification and gender classification."
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "common_voice", "voxceleb"],
        default="all",
        help="Dataset to evaluate (default: all locally available datasets).",
    )
    parser.add_argument(
        "--task",
        choices=["all", "language", "gender"],
        default="all",
        help="Attribute task to evaluate (default: all applicable tasks).",
    )
    parser.add_argument("--dataset-dir", default=None, help="Explicit dataset directory override.")
    parser.add_argument("--split", default="test", help="Speaker-disjoint evaluation split (default: test).")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on loaded samples.")
    parser.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR), help="Directory for JSON reports.")
    parser.add_argument("--output", default=None, help="Explicit JSON output file for single-dataset mode.")
    args = parser.parse_args()

    if args.dataset == "all" and args.task == "all":
        suite = run_evaluation_suite(
            reports_dir=args.reports_dir,
            split=args.split,
            max_samples=args.max_samples,
        )
        for entry in suite.entries:
            if entry.status == "evaluated" and entry.report is not None:
                print(format_report_terminal(entry.report))
                print(f"JSON report written to: {entry.report_path}")
                print()
        print(format_suite_terminal(suite))
        print(f"Summary JSON written to: {Path(args.reports_dir) / f'evaluation_summary_{args.split}.json'}")
        return

    if args.dataset == "all" or args.task == "all":
        parser.error("Specify both --dataset and --task when running a single evaluation, or omit both for full suite.")

    out_path = args.output or str(Path(args.reports_dir) / f"{args.dataset}_{args.task}_{args.split}.json")
    try:
        report = run_dataset_evaluation(
            dataset=args.dataset,
            task=args.task,
            dataset_dir=args.dataset_dir,
            split=args.split,
            max_samples=args.max_samples,
            output_path=out_path,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Evaluation could not run: {exc}", file=sys.stderr)
        sys.exit(1)

    print(format_report_terminal(report))
    print(f"JSON report written to: {out_path}")


if __name__ == "__main__":
    main()
