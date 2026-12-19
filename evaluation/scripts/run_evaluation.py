"""Standalone evaluation runner for public speech datasets.

Evaluates language identification and perceived vocal gender classification
separately using `app/audio.py`, `app/language.py`, and `app/gender.py`, and
writes structured JSON evaluation reports into `evaluation/reports/` (gitignored).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Iterable, Literal

from app.audio import AudioValidationError, ingest_audio
from app.gender import GenderClassifier
from app.language import LanguageIdentifier
from evaluation.scripts.dataset_loader import (
    DatasetLoadResult,
    DatasetSample,
    load_common_voice,
    load_voxceleb,
)
from evaluation.scripts.metrics import (
    EvaluationRecord,
    EvaluationReport,
    compute_calibration_metrics,
    compute_classification_metrics,
    compute_latency_summary,
)


def evaluate_language_samples(
    samples: Iterable[DatasetSample],
    identifier: LanguageIdentifier,
    *,
    dataset_name: str,
    split: str,
    dataset_skipped_counts: dict[str, int] | None = None,
    speaker_independent: bool = True,
    n_bins: int = 10,
) -> EvaluationReport:
    """Evaluate `LanguageIdentifier` independently on labeled samples."""
    records: list[EvaluationRecord] = []
    inf_skipped: dict[str, int] = {}
    latencies: list[int] = []
    speakers: set[str] = set()

    for sample in samples:
        if sample.speaker_id:
            speakers.add(sample.speaker_id)

        t0 = time.perf_counter()
        try:
            raw_bytes = sample.audio_path.read_bytes()
            audio_data = ingest_audio(raw_bytes)
        except (AudioValidationError, OSError):
            inf_skipped["corrupted_or_unreadable_audio"] = inf_skipped.get("corrupted_or_unreadable_audio", 0) + 1
            continue

        if audio_data.quality == "insufficient":
            inf_skipped["insufficient_audio_quality"] = inf_skipped.get("insufficient_audio_quality", 0) + 1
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

    return EvaluationReport(
        dataset_name=dataset_name,
        task="language",
        split=split,
        speaker_independent=speaker_independent,
        unique_speakers=len(speakers),
        dataset_skipped_counts=dict(dataset_skipped_counts or {}),
        inference_skipped_counts=inf_skipped,
        classification=compute_classification_metrics(records),
        calibration=compute_calibration_metrics(records, n_bins=n_bins),
        latency=compute_latency_summary(latencies),
        notes=(
            "Evaluates SpeechBrain VoxLingua107 ECAPA-TDNN independently on language labels.",
            "Unknown predictions are never counted as correct; confidence scores are uncalibrated softmax posteriors.",
        ),
    )


def evaluate_gender_samples(
    samples: Iterable[DatasetSample],
    classifier: GenderClassifier,
    *,
    dataset_name: str,
    split: str,
    dataset_skipped_counts: dict[str, int] | None = None,
    speaker_independent: bool = True,
    n_bins: int = 10,
) -> EvaluationReport:
    """Evaluate `GenderClassifier` independently on labeled samples."""
    records: list[EvaluationRecord] = []
    inf_skipped: dict[str, int] = {}
    latencies: list[int] = []
    speakers: set[str] = set()

    for sample in samples:
        if sample.speaker_id:
            speakers.add(sample.speaker_id)

        t0 = time.perf_counter()
        try:
            raw_bytes = sample.audio_path.read_bytes()
            audio_data = ingest_audio(raw_bytes)
        except (AudioValidationError, OSError):
            inf_skipped["corrupted_or_unreadable_audio"] = inf_skipped.get("corrupted_or_unreadable_audio", 0) + 1
            continue

        if audio_data.quality == "insufficient":
            inf_skipped["insufficient_audio_quality"] = inf_skipped.get("insufficient_audio_quality", 0) + 1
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

    return EvaluationReport(
        dataset_name=dataset_name,
        task="gender",
        split=split,
        speaker_independent=speaker_independent,
        unique_speakers=len(speakers),
        dataset_skipped_counts=dict(dataset_skipped_counts or {}),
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
        identifier = LanguageIdentifier()
        identifier.load()
        report = evaluate_language_samples(
            loaded.samples,
            identifier,
            dataset_name=dataset,
            split=split,
            dataset_skipped_counts=loaded.skip_counts,
        )
    else:
        classifier = GenderClassifier()
        classifier.load()
        report = evaluate_gender_samples(
            loaded.samples,
            classifier,
            dataset_name=dataset,
            split=split,
            dataset_skipped_counts=loaded.skip_counts,
        )

    if output_path is not None:
        report.save_json(output_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate language or gender models on a local public dataset.")
    parser.add_argument("--dataset", choices=["common_voice", "voxceleb"], required=True)
    parser.add_argument("--task", choices=["language", "gender"], required=True)
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    out_path = args.output or f"evaluation/reports/{args.dataset}_{args.task}_{args.split}.json"
    report = run_dataset_evaluation(
        dataset=args.dataset,
        task=args.task,
        dataset_dir=args.dataset_dir,
        split=args.split,
        max_samples=args.max_samples,
        output_path=out_path,
    )
    print(f"Saved {args.task} evaluation report for {args.dataset} ({args.split}) -> {out_path}")
    print(
        f"evaluated={report.classification.evaluated_samples} "
        f"accuracy={report.classification.accuracy:.4f} "
        f"macro_f1={report.classification.macro_f1:.4f} "
        f"coverage={report.classification.coverage:.4f} "
        f"ece={report.calibration.ece}"
    )


if __name__ == "__main__":
    main()
