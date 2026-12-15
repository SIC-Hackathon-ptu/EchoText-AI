"""Evaluation metrics computation, CSV export, and slide-ready summary helpers."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ClipOutcome:
    """Evaluation outcome for one WAV clip under one detection mode."""

    clip_path: str
    is_positive: bool
    duration_seconds: float
    detected: bool
    false_alert_count: int
    best_score: float
    latency_ms: float


@dataclass(frozen=True)
class ModeMetrics:
    """Aggregated recall, false-alerts-per-hour, and latency metrics for one mode."""

    mode: str
    positive_clips: int
    true_positives: int
    false_negatives: int
    recall: float | None
    negative_clips: int
    negative_hours: float
    false_alerts: int
    false_alerts_per_hour: float | None
    avg_latency_ms: float
    median_latency_ms: float

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "positive_clips": self.positive_clips,
            "true_positives": self.true_positives,
            "false_negatives": self.false_negatives,
            "recall": round(self.recall, 4) if self.recall is not None else None,
            "negative_clips": self.negative_clips,
            "negative_hours": round(self.negative_hours, 4),
            "false_alerts": self.false_alerts,
            "false_alerts_per_hour": (
                round(self.false_alerts_per_hour, 2)
                if self.false_alerts_per_hour is not None
                else None
            ),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "median_latency_ms": round(self.median_latency_ms, 2),
        }


@dataclass(frozen=True)
class SweepPoint:
    """One point on the triage recall vs false-alerts-per-hour curve."""

    sensitivity: float
    high_threshold: float
    medium_threshold: float
    positive_clips: int
    negative_hours: float
    recall: float | None
    false_alerts_per_hour: float | None
    high_only_recall: float | None
    high_only_false_alerts_per_hour: float | None
    true_positives: int
    false_alerts: int

    def to_dict(self) -> dict[str, object]:
        return {
            "sensitivity": round(self.sensitivity, 2),
            "high_threshold": round(self.high_threshold, 4),
            "medium_threshold": round(self.medium_threshold, 4),
            "positive_clips": self.positive_clips,
            "negative_hours": round(self.negative_hours, 4),
            "recall": round(self.recall, 4) if self.recall is not None else None,
            "false_alerts_per_hour": (
                round(self.false_alerts_per_hour, 2)
                if self.false_alerts_per_hour is not None
                else None
            ),
            "high_only_recall": (
                round(self.high_only_recall, 4)
                if self.high_only_recall is not None
                else None
            ),
            "high_only_false_alerts_per_hour": (
                round(self.high_only_false_alerts_per_hour, 2)
                if self.high_only_false_alerts_per_hour is not None
                else None
            ),
            "true_positives": self.true_positives,
            "false_alerts": self.false_alerts,
        }


def compute_mode_metrics(mode: str, outcomes: list[ClipOutcome]) -> ModeMetrics:
    """Aggregate clip outcomes into recall, false alerts/hour, and mean/median latency."""
    pos = [o for o in outcomes if o.is_positive]
    neg = [o for o in outcomes if not o.is_positive]

    tp = sum(1 for o in pos if o.detected)
    fn = len(pos) - tp
    recall = (tp / len(pos)) if pos else None

    neg_seconds = sum(o.duration_seconds for o in neg)
    neg_hours = neg_seconds / 3600.0
    false_alerts = sum(o.false_alert_count for o in neg)
    false_per_hr = (false_alerts / neg_hours) if neg_hours > 0 else None

    latencies = [o.latency_ms for o in outcomes if o.latency_ms > 0]
    avg_lat = float(np.mean(latencies)) if latencies else 0.0
    med_lat = float(np.median(latencies)) if latencies else 0.0

    return ModeMetrics(
        mode=mode,
        positive_clips=len(pos),
        true_positives=tp,
        false_negatives=fn,
        recall=recall,
        negative_clips=len(neg),
        negative_hours=neg_hours,
        false_alerts=false_alerts,
        false_alerts_per_hour=false_per_hr,
        avg_latency_ms=avg_lat,
        median_latency_ms=med_lat,
    )


def save_results_csv(metrics_list: list[ModeMetrics], output_path: str | Path) -> Path:
    """Write aggregated mode metrics to CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "mode",
        "positive_clips",
        "true_positives",
        "false_negatives",
        "recall",
        "negative_clips",
        "negative_hours",
        "false_alerts",
        "false_alerts_per_hour",
        "avg_latency_ms",
        "median_latency_ms",
    ]
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for m in metrics_list:
            writer.writerow(m.to_dict())
    return out


def save_sweep_csv(points: list[SweepPoint], output_path: str | Path) -> Path:
    """Write sensitivity sweep (recall vs false alerts/hr) curve to CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sensitivity",
        "high_threshold",
        "medium_threshold",
        "positive_clips",
        "negative_hours",
        "recall",
        "false_alerts_per_hour",
        "high_only_recall",
        "high_only_false_alerts_per_hour",
        "true_positives",
        "false_alerts",
    ]
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for p in points:
            writer.writerow(p.to_dict())
    return out
