"""Reusable classification and confidence-calibration metrics for evaluation.

Implements standard classification metrics (accuracy, precision, recall,
macro/weighted F1, per-class breakdown, confusion matrix, unknown count,
coverage, and selective accuracy) alongside calibration diagnostics (ECE,
Brier score, reliability bins, confidence distribution, and accuracy across
confidence levels) using NumPy and the Python standard library.

Calibration caveat:
    Both `LanguageIdentifier` and `GenderClassifier` emit uncalibrated neural
    softmax scores rather than guaranteed probabilities. Calibration metrics
    evaluate how well those raw scores align with observed empirical accuracy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    """Single sample ground-truth and model output record for metric computation."""

    sample_id: str
    true_label: str | None
    predicted_label: str
    confidence: float
    raw_predicted_label: str | None = None
    raw_confidence: float | None = None
    class_probabilities: dict[str, float] | None = None
    audio_quality: str = "good"
    latency_ms: int = 0
    speaker_id: str | None = None


@dataclass(frozen=True, slots=True)
class PerClassMetrics:
    label: str
    support: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True, slots=True)
class ConfusionMatrixResult:
    true_labels: tuple[str, ...]
    predicted_labels: tuple[str, ...]
    matrix: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    total_records: int
    evaluated_samples: int
    missing_label_count: int
    correct_count: int
    unknown_count: int
    unknown_rate: float
    accuracy: float
    coverage: float
    selective_accuracy: float | None
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    class_distribution: dict[str, int]
    per_class: dict[str, PerClassMetrics]
    confusion_matrix: ConfusionMatrixResult


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    bin_index: int
    bin_lower: float
    bin_upper: float
    count: int
    avg_confidence: float | None
    empirical_accuracy: float | None
    abs_calibration_gap: float | None


@dataclass(frozen=True, slots=True)
class ConfidenceBandAccuracy:
    band_label: str
    count: int
    avg_confidence: float | None
    accuracy: float | None


@dataclass(frozen=True, slots=True)
class ConfidenceDistribution:
    count: int
    mean: float | None
    std: float | None
    min: float | None
    p10: float | None
    median: float | None
    p90: float | None
    max: float | None


@dataclass(frozen=True, slots=True)
class CalibrationMetrics:
    scored_samples: int
    unscored_samples: int
    n_bins: int
    ece: float | None
    top_label_brier_score: float | None
    multiclass_brier_score: float | None
    reliability_bins: tuple[CalibrationBin, ...]
    confidence_distribution: ConfidenceDistribution
    accuracy_by_confidence_band: tuple[ConfidenceBandAccuracy, ...]
    score_note: str = (
        "Evaluates uncalibrated neural softmax scores against empirical accuracy; "
        "scores are not guaranteed calibrated probabilities."
    )


@dataclass(frozen=True, slots=True)
class LatencySummary:
    count: int
    mean_ms: float | None
    p50_ms: float | None
    p95_ms: float | None
    max_ms: int | None


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    dataset_name: str
    dataset_version: str
    task: Literal["language", "gender"]
    split: str
    evaluated_at: str
    model_name: str
    model_version: str
    speaker_independent: bool
    unique_speakers: int | None
    total_samples: int
    total_skipped_samples: int
    dataset_skipped_counts: dict[str, int]
    inference_skipped_counts: dict[str, int]
    classification: ClassificationMetrics
    calibration: CalibrationMetrics
    latency: LatencySummary
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, output_path: str | Path) -> Path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0.0 else 0.0


def compute_classification_metrics(records: Iterable[EvaluationRecord]) -> ClassificationMetrics:
    """Compute multi-class / binary metrics without ever counting `'unknown'` as correct."""
    all_records = list(records)
    valid_records: list[EvaluationRecord] = []
    missing_label_count = 0

    for rec in all_records:
        true_lab = rec.true_label.strip().lower() if isinstance(rec.true_label, str) else ""
        if not true_lab or true_lab == "unknown":
            missing_label_count += 1
            continue
        valid_records.append(rec)

    evaluated = len(valid_records)
    if evaluated == 0:
        return ClassificationMetrics(
            total_records=len(all_records),
            evaluated_samples=0,
            missing_label_count=missing_label_count,
            correct_count=0,
            unknown_count=0,
            unknown_rate=0.0,
            accuracy=0.0,
            coverage=0.0,
            selective_accuracy=None,
            macro_precision=0.0,
            macro_recall=0.0,
            macro_f1=0.0,
            weighted_f1=0.0,
            class_distribution={},
            per_class={},
            confusion_matrix=ConfusionMatrixResult(true_labels=(), predicted_labels=(), matrix=()),
        )

    y_true = [rec.true_label.strip().lower() for rec in valid_records if rec.true_label is not None]
    y_pred = [(rec.predicted_label or "unknown").strip().lower() for rec in valid_records]

    correct_count = sum(1 for t, p in zip(y_true, y_pred) if p != "unknown" and p == t)
    unknown_count = sum(1 for p in y_pred if p == "unknown")
    predicted_non_unknown = evaluated - unknown_count

    unknown_rate = unknown_count / float(evaluated)
    accuracy = correct_count / float(evaluated)
    coverage = predicted_non_unknown / float(evaluated)
    selective_accuracy = (
        (correct_count / float(predicted_non_unknown)) if predicted_non_unknown > 0 else None
    )

    true_classes = sorted(set(y_true))
    pred_classes_extra = sorted({p for p in y_pred if p not in set(true_classes) and p != "unknown"})
    pred_columns = list(true_classes) + pred_classes_extra
    if unknown_count > 0 or "unknown" in y_pred:
        pred_columns.append("unknown")

    true_idx = {lab: idx for idx, lab in enumerate(true_classes)}
    pred_idx = {lab: idx for idx, lab in enumerate(pred_columns)}
    cm_counts = [[0 for _ in pred_columns] for _ in true_classes]
    for t, p in zip(y_true, y_pred):
        cm_counts[true_idx[t]][pred_idx.get(p, pred_idx.get("unknown", 0))] += 1

    per_class: dict[str, PerClassMetrics] = {}
    for lab in true_classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        support = tp + fn
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2.0 * precision * recall, precision + recall)
        per_class[lab] = PerClassMetrics(
            label=lab,
            support=support,
            tp=tp,
            fp=fp,
            fn=fn,
            precision=round(precision, 6),
            recall=round(recall, 6),
            f1=round(f1, 6),
        )

    n_cls = float(len(true_classes))
    macro_precision = sum(m.precision for m in per_class.values()) / n_cls
    macro_recall = sum(m.recall for m in per_class.values()) / n_cls
    macro_f1 = sum(m.f1 for m in per_class.values()) / n_cls
    weighted_f1 = sum(m.f1 * m.support for m in per_class.values()) / float(evaluated)

    class_distribution = {lab: per_class[lab].support for lab in true_classes}

    return ClassificationMetrics(
        total_records=len(all_records),
        evaluated_samples=evaluated,
        missing_label_count=missing_label_count,
        correct_count=correct_count,
        unknown_count=unknown_count,
        unknown_rate=round(unknown_rate, 6),
        accuracy=round(accuracy, 6),
        coverage=round(coverage, 6),
        selective_accuracy=round(selective_accuracy, 6) if selective_accuracy is not None else None,
        macro_precision=round(macro_precision, 6),
        macro_recall=round(macro_recall, 6),
        macro_f1=round(macro_f1, 6),
        weighted_f1=round(weighted_f1, 6),
        class_distribution=class_distribution,
        per_class=per_class,
        confusion_matrix=ConfusionMatrixResult(
            true_labels=tuple(true_classes),
            predicted_labels=tuple(pred_columns),
            matrix=tuple(tuple(row) for row in cm_counts),
        ),
    )


def _resolve_score_and_correctness(rec: EvaluationRecord) -> tuple[float, float] | None:
    """Return `(confidence_score, is_correct)` from raw model output if available and finite."""
    true_lab = rec.true_label.strip().lower() if isinstance(rec.true_label, str) else ""
    if not true_lab or true_lab == "unknown":
        return None

    # Prefer raw model prediction + raw score so threshold-gated low-confidence scores
    # are still included in calibration evaluation across the full [0, 1] spectrum.
    if rec.raw_predicted_label is not None and rec.raw_confidence is not None:
        pred_lab = rec.raw_predicted_label.strip().lower()
        conf = float(rec.raw_confidence)
    else:
        pred_lab = (rec.predicted_label or "unknown").strip().lower()
        conf = float(rec.confidence)

    if not pred_lab or pred_lab == "unknown":
        return None
    if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
        return None

    return conf, (1.0 if pred_lab == true_lab else 0.0)


def _compute_multiclass_brier(records: list[EvaluationRecord]) -> float | None:
    """Compute full multiclass/binary Brier score when full class probability maps exist."""
    brier_values: list[float] = []
    for rec in records:
        if not rec.class_probabilities or not rec.true_label:
            return None
        true_lab = rec.true_label.strip().lower()
        if not true_lab or true_lab == "unknown":
            return None
        probs = rec.class_probabilities
        if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in probs.values()):
            return None
        if abs(sum(probs.values()) - 1.0) > 1e-2:
            return None

        sq_err = 0.0
        for cls_name, p_val in probs.items():
            target = 1.0 if cls_name.strip().lower() == true_lab else 0.0
            sq_err += (p_val - target) ** 2
        if true_lab not in {k.strip().lower() for k in probs}:
            sq_err += 1.0
        brier_values.append(sq_err)

    if not brier_values:
        return None
    return round(float(np.mean(brier_values)), 6)


def compute_calibration_metrics(
    records: Iterable[EvaluationRecord],
    *,
    n_bins: int = 10,
) -> CalibrationMetrics:
    """Compute ECE, Brier score, reliability bins, and confidence distribution."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    valid_labeled = [
        r for r in records if isinstance(r.true_label, str) and r.true_label.strip() and r.true_label.strip().lower() != "unknown"
    ]

    scored_pairs: list[tuple[float, float]] = []
    scored_records: list[EvaluationRecord] = []
    for rec in valid_labeled:
        resolved = _resolve_score_and_correctness(rec)
        if resolved is not None:
            scored_pairs.append(resolved)
            scored_records.append(rec)

    n_scored = len(scored_pairs)
    unscored = len(valid_labeled) - n_scored

    if n_scored == 0:
        empty_bins = tuple(
            CalibrationBin(
                bin_index=i,
                bin_lower=round(i / n_bins, 4),
                bin_upper=round((i + 1) / n_bins, 4),
                count=0,
                avg_confidence=None,
                empirical_accuracy=None,
                abs_calibration_gap=None,
            )
            for i in range(n_bins)
        )
        return CalibrationMetrics(
            scored_samples=0,
            unscored_samples=unscored,
            n_bins=n_bins,
            ece=None,
            top_label_brier_score=None,
            multiclass_brier_score=None,
            reliability_bins=empty_bins,
            confidence_distribution=ConfidenceDistribution(0, None, None, None, None, None, None, None),
            accuracy_by_confidence_band=(),
        )

    confs = np.array([c for c, _ in scored_pairs], dtype=np.float64)
    accs = np.array([a for _, a in scored_pairs], dtype=np.float64)

    top_brier = float(np.mean((confs - accs) ** 2))
    multiclass_brier = _compute_multiclass_brier(scored_records)

    bins: list[CalibrationBin] = []
    ece_total = 0.0
    for idx in range(n_bins):
        low = idx / float(n_bins)
        high = (idx + 1) / float(n_bins)
        if idx == 0:
            mask = (confs >= low) & (confs <= high)
        else:
            mask = (confs > low) & (confs <= high)

        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confs[mask]))
            emp_acc = float(np.mean(accs[mask]))
            gap = abs(emp_acc - avg_conf)
            ece_total += (count / float(n_scored)) * gap
            bins.append(
                CalibrationBin(
                    bin_index=idx,
                    bin_lower=round(low, 4),
                    bin_upper=round(high, 4),
                    count=count,
                    avg_confidence=round(avg_conf, 6),
                    empirical_accuracy=round(emp_acc, 6),
                    abs_calibration_gap=round(gap, 6),
                )
            )
        else:
            bins.append(
                CalibrationBin(
                    bin_index=idx,
                    bin_lower=round(low, 4),
                    bin_upper=round(high, 4),
                    count=0,
                    avg_confidence=None,
                    empirical_accuracy=None,
                    abs_calibration_gap=None,
                )
            )

    dist = ConfidenceDistribution(
        count=n_scored,
        mean=round(float(np.mean(confs)), 6),
        std=round(float(np.std(confs)), 6),
        min=round(float(np.min(confs)), 6),
        p10=round(float(np.percentile(confs, 10)), 6),
        median=round(float(np.median(confs)), 6),
        p90=round(float(np.percentile(confs, 90)), 6),
        max=round(float(np.max(confs)), 6),
    )

    band_defs = (
        ("0.00-0.40", 0.0, 0.40, True),
        ("0.40-0.60", 0.40, 0.60, False),
        ("0.60-0.80", 0.60, 0.80, False),
        ("0.80-1.00", 0.80, 1.00, False),
    )
    bands: list[ConfidenceBandAccuracy] = []
    for label, lo, hi, include_lo in band_defs:
        mask = ((confs >= lo) & (confs <= hi)) if include_lo else ((confs > lo) & (confs <= hi))
        cnt = int(np.sum(mask))
        bands.append(
            ConfidenceBandAccuracy(
                band_label=label,
                count=cnt,
                avg_confidence=round(float(np.mean(confs[mask])), 6) if cnt > 0 else None,
                accuracy=round(float(np.mean(accs[mask])), 6) if cnt > 0 else None,
            )
        )

    return CalibrationMetrics(
        scored_samples=n_scored,
        unscored_samples=unscored,
        n_bins=n_bins,
        ece=round(ece_total, 6),
        top_label_brier_score=round(top_brier, 6),
        multiclass_brier_score=multiclass_brier,
        reliability_bins=tuple(bins),
        confidence_distribution=dist,
        accuracy_by_confidence_band=tuple(bands),
    )


def compute_latency_summary(latencies_ms: Iterable[int]) -> LatencySummary:
    vals = [int(v) for v in latencies_ms if v >= 0]
    if not vals:
        return LatencySummary(0, None, None, None, None)
    arr = np.array(vals, dtype=np.float64)
    return LatencySummary(
        count=len(vals),
        mean_ms=round(float(np.mean(arr)), 2),
        p50_ms=round(float(np.percentile(arr, 50)), 2),
        p95_ms=round(float(np.percentile(arr, 95)), 2),
        max_ms=int(np.max(arr)),
    )
