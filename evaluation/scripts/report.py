"""Structured JSON and human-readable terminal report formatters for evaluation."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Literal

from evaluation.scripts.metrics import EvaluationReport, utc_now_iso

SuiteEntryStatus = Literal["evaluated", "missing_dataset", "unavailable_labels", "skipped"]


@dataclass(frozen=True, slots=True)
class SuiteDatasetEntry:
    """Result or availability status for a single `(dataset, task)` evaluation."""

    dataset_name: str
    task: Literal["language", "gender"]
    split: str
    status: SuiteEntryStatus
    reason: str | None = None
    report_path: str | None = None
    report: EvaluationReport | None = None


@dataclass(frozen=True, slots=True)
class EvaluationSuiteReport:
    """Cross-dataset comparison keeping every dataset and task strictly separate."""

    evaluated_at: str
    entries: tuple[SuiteDatasetEntry, ...]
    note: str = (
        "Datasets and tasks are reported side-by-side and are never combined into a single accuracy score."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, output_path: str | Path) -> Path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.2f}%" if val is not None else "n/a"


def _fmt_float(val: float | None, digits: int = 4) -> str:
    return f"{val:.{digits}f}" if val is not None else "n/a"


def format_report_terminal(report: EvaluationReport) -> str:
    """Render a complete, readable terminal summary of an `EvaluationReport`."""
    c = report.classification
    cal = report.calibration
    lat = report.latency
    speakers_str = str(report.unique_speakers) if report.unique_speakers is not None else "unavailable"

    lines: list[str] = [
        "=" * 78,
        f"EVALUATION REPORT — {report.dataset_name.upper()} ({report.task.upper()} / {report.split})",
        "=" * 78,
        f"Dataset          : {report.dataset_name} (version: {report.dataset_version})",
        f"Evaluation Date  : {report.evaluated_at}",
        f"Model            : {report.model_name} ({report.model_version})",
        f"Speaker-Disjoint : {report.speaker_independent} | Speakers: {speakers_str}",
        f"Samples          : total={report.total_samples}, evaluated={c.evaluated_samples}, skipped={report.total_skipped_samples}, missing_labels={c.missing_label_count}",
        "",
        "Class Distribution:",
    ]

    if c.class_distribution:
        for cls_name, cnt in c.class_distribution.items():
            lines.append(f"  - {cls_name}: {cnt}")
    else:
        lines.append("  (none)")

    lines.extend(
        [
            "",
            "Classification Metrics:",
            f"  Accuracy           : {_fmt_pct(c.accuracy)} ({c.correct_count}/{c.evaluated_samples})",
            f"  Selective Accuracy : {_fmt_pct(c.selective_accuracy)}",
            f"  Macro Precision    : {_fmt_float(c.macro_precision)}",
            f"  Macro Recall       : {_fmt_float(c.macro_recall)}",
            f"  Macro F1           : {_fmt_float(c.macro_f1)}",
            f"  Weighted F1        : {_fmt_float(c.weighted_f1)}",
            f"  Coverage           : {_fmt_pct(c.coverage)}",
            f"  Unknown Rate       : {_fmt_pct(c.unknown_rate)} ({c.unknown_count} unknown)",
        ]
    )

    if c.per_class:
        lines.extend(
            [
                "",
                "Per-Class Performance:",
                "  Class        Support  Precision   Recall       F1",
            ]
        )
        for cls_name, m in c.per_class.items():
            lines.append(
                f"  {cls_name:<12} {m.support:>7d}  {m.precision:>9.4f}  {m.recall:>8.4f}  {m.f1:>7.4f}"
            )

    if c.confusion_matrix.matrix:
        lines.extend(["", "Confusion Matrix (rows=true, cols=predicted):"])
        header = "  " + f"{'true/pred':<10} " + " ".join(f"{col:>8}" for col in c.confusion_matrix.predicted_labels)
        lines.append(header)
        for true_lab, row in zip(c.confusion_matrix.true_labels, c.confusion_matrix.matrix):
            lines.append("  " + f"{true_lab:<10} " + " ".join(f"{cell:>8d}" for cell in row))

    lines.extend(
        [
            "",
            "Confidence Calibration (uncalibrated softmax scores):",
            f"  Scored Samples     : {cal.scored_samples} (unscored/insufficient: {cal.unscored_samples})",
            f"  ECE ({cal.n_bins} bins)      : {_fmt_float(cal.ece)}",
            f"  Top-Label Brier    : {_fmt_float(cal.top_label_brier_score)}",
            f"  Multiclass Brier   : {_fmt_float(cal.multiclass_brier_score)}",
            f"  Confidence Dist    : mean={_fmt_float(cal.confidence_distribution.mean)}, "
            f"median={_fmt_float(cal.confidence_distribution.median)}, "
            f"min={_fmt_float(cal.confidence_distribution.min)}, "
            f"max={_fmt_float(cal.confidence_distribution.max)}",
        ]
    )

    if cal.accuracy_by_confidence_band:
        lines.append("  Accuracy by Confidence Band:")
        for band in cal.accuracy_by_confidence_band:
            lines.append(
                f"    [{band.band_label}] count={band.count:<4d} avg_conf={_fmt_float(band.avg_confidence)} acc={_fmt_pct(band.accuracy)}"
            )

    lines.extend(
        [
            "",
            "Processing Latency:",
            f"  count={lat.count}, mean={_fmt_float(lat.mean_ms, 1)} ms, "
            f"p50={_fmt_float(lat.p50_ms, 1)} ms, p95={_fmt_float(lat.p95_ms, 1)} ms, "
            f"max={lat.max_ms if lat.max_ms is not None else 'n/a'} ms",
            "",
            "Invalid & Skipped Samples:",
            f"  Dataset Loader     : {report.dataset_skipped_counts or {'none': 0}}",
            f"  Inference Pipeline : {report.inference_skipped_counts or {'none': 0}}",
            "=" * 78,
        ]
    )
    return chr(10).join(lines)


def format_suite_terminal(suite: EvaluationSuiteReport) -> str:
    """Render a side-by-side summary comparing datasets without combining metrics."""
    lines: list[str] = [
        "=" * 96,
        f"EVALUATION SUITE SUMMARY — {suite.evaluated_at}",
        "=" * 96,
        f"{'Dataset':<14} {'Task':<9} {'Status':<18} {'Eval':>6} {'Acc':>8} {'MacroF1':>8} {'Cov':>8} {'UnkRate':>8} {'ECE':>7}",
        "-" * 96,
    ]
    for entry in suite.entries:
        if entry.status == "evaluated" and entry.report is not None:
            r = entry.report
            c = r.classification
            lines.append(
                f"{entry.dataset_name:<14} {entry.task:<9} {entry.status:<18} "
                f"{c.evaluated_samples:>6d} {_fmt_pct(c.accuracy):>8} {c.macro_f1:>8.4f} "
                f"{_fmt_pct(c.coverage):>8} {_fmt_pct(c.unknown_rate):>8} {_fmt_float(r.calibration.ece, 3):>7}"
            )
        else:
            lines.append(
                f"{entry.dataset_name:<14} {entry.task:<9} {entry.status:<18} "
                f"{'0':>6} {'n/a':>8} {'n/a':>8} {'n/a':>8} {'n/a':>8} {'n/a':>7}"
            )
            if entry.reason:
                lines.append(f"  -> {entry.reason}")

    lines.extend(["-" * 96, f"Note: {suite.note}", "=" * 96])
    return chr(10).join(lines)


def build_suite_report(entries: list[SuiteDatasetEntry]) -> EvaluationSuiteReport:
    return EvaluationSuiteReport(
        evaluated_at=utc_now_iso(),
        entries=tuple(entries),
    )
