"""Local event log store with alert-load stats and CSV export (metadata only, no audio)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.triage.engine import AlertLevel

FeedbackValue = Literal["yes_me", "not_me"] | None


class EventRecord(BaseModel):
    """Single logged attention/speech event (no audio persisted)."""

    id: str
    timestamp: str
    level: AlertLevel
    confidence: float
    matched_name: str | None = None
    heard_text: str = ""
    language: str | None = None
    text_score: float = 0.0
    text_match_type: str = "none"
    audio_score: float | None = None
    critical_sound_label: str | None = None
    critical_sound_score: float = 0.0
    repetition_detected: bool = False
    raised_voice: bool = False
    capped_by_rule: bool = False
    contributing_keys: list[str] = Field(default_factory=list)
    breakdown: list[dict[str, Any]] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    feedback: FeedbackValue = None
    feedback_note: str | None = None


class EventLogStore:
    """Persists event metadata as JSONL locally, tracks listening seconds, and exports CSV."""

    def __init__(self, log_path: Path | str = "data/events.jsonl", max_events: int = 500) -> None:
        self.log_path = Path(log_path)
        self.stats_path = self.log_path.with_suffix(".stats.json")
        self.max_events = max_events
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._events: list[EventRecord] = self._load_from_disk()
        self._listening_seconds: float = self._load_listening_seconds()
        self._unsaved_chunks: int = 0

    def _load_from_disk(self) -> list[EventRecord]:
        if not self.log_path.exists():
            return []
        loaded: list[EventRecord] = []
        with self.log_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    loaded.append(EventRecord(**json.loads(raw)))
                except Exception:  # noqa: BLE001
                    continue
        return loaded[-self.max_events :]

    def _load_listening_seconds(self) -> float:
        if not self.stats_path.exists():
            return 0.0
        try:
            data = json.loads(self.stats_path.read_text(encoding="utf-8"))
            return max(0.0, float(data.get("listening_seconds", 0.0)))
        except Exception:  # noqa: BLE001
            return 0.0

    def _save_listening_seconds(self) -> None:
        tmp = self.stats_path.with_suffix(".stats.tmp")
        tmp.write_text(
            json.dumps({"listening_seconds": round(self._listening_seconds, 2)}),
            encoding="utf-8",
        )
        tmp.replace(self.stats_path)

    def add_listening_seconds(self, seconds: float, flush: bool = False) -> None:
        """Accumulate active listening duration for alerts-per-hour computation."""
        if seconds <= 0:
            return
        self._listening_seconds += float(seconds)
        self._unsaved_chunks += 1
        if flush or self._unsaved_chunks >= 10:
            self._unsaved_chunks = 0
            self._save_listening_seconds()

    def flush_stats(self) -> None:
        if self._unsaved_chunks > 0:
            self._unsaved_chunks = 0
            self._save_listening_seconds()

    def _rewrite_disk(self) -> None:
        tmp = self.log_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            for item in self._events[-self.max_events :]:
                handle.write(json.dumps(item.model_dump(), ensure_ascii=False) + "\n")
        tmp.replace(self.log_path)

    def append(self, event: EventRecord) -> EventRecord:
        self._events.append(event)
        if len(self._events) > self.max_events:
            self._events = self._events[-self.max_events :]
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event.model_dump(), ensure_ascii=False) + "\n")
        return event

    def list_events(self, level: AlertLevel | None = None) -> list[EventRecord]:
        items = self._events if level is None else [e for e in self._events if e.level == level]
        return list(reversed(items))

    def get_event(self, event_id: str) -> EventRecord | None:
        for item in reversed(self._events):
            if item.id == event_id:
                return item
        return None

    def set_feedback(
        self,
        event_id: str,
        feedback: Literal["yes_me", "not_me"],
        note: str | None = None,
    ) -> EventRecord:
        for idx in range(len(self._events) - 1, -1, -1):
            if self._events[idx].id == event_id:
                updated = self._events[idx].model_copy(
                    update={"feedback": feedback, "feedback_note": note}
                )
                self._events[idx] = updated
                self._rewrite_disk()
                return updated
        raise ValueError(f"Event '{event_id}' not found")

    def clear(self) -> None:
        self._events.clear()
        self._listening_seconds = 0.0
        self._unsaved_chunks = 0
        if self.log_path.exists():
            self.log_path.unlink(missing_ok=True)
        if self.stats_path.exists():
            self.stats_path.unlink(missing_ok=True)

    def get_alert_load_stats(self) -> dict[str, object]:
        """Compute alert counts, marked false alarms, and alerts-per-hour."""
        high_count = sum(1 for e in self._events if e.level == "HIGH")
        medium_count = sum(1 for e in self._events if e.level == "MEDIUM")
        low_count = sum(1 for e in self._events if e.level == "LOW")
        alerts_count = high_count + medium_count
        false_alarm_count = sum(1 for e in self._events if e.feedback == "not_me")
        true_positive_count = sum(1 for e in self._events if e.feedback == "yes_me")

        hours = self._listening_seconds / 3600.0
        alerts_per_hour = round(alerts_count / hours, 2) if hours > 0 else None
        false_alarms_per_hour = round(false_alarm_count / hours, 2) if hours > 0 else None

        return {
            "total_events": len(self._events),
            "alerts_count": alerts_count,
            "high_count": high_count,
            "medium_count": medium_count,
            "low_count": low_count,
            "false_alarm_count": false_alarm_count,
            "true_positive_count": true_positive_count,
            "listening_seconds": round(self._listening_seconds, 1),
            "alerts_per_hour": alerts_per_hour,
            "false_alarms_per_hour": false_alarms_per_hour,
        }

    def export_csv(self) -> str:
        """Render all logged events as a CSV string."""
        buf = io.StringIO()
        writer = csv.DictWriter(
            buf,
            fieldnames=[
                "timestamp",
                "event_id",
                "level",
                "confidence",
                "matched_name",
                "heard_text",
                "language",
                "text_score",
                "text_match_type",
                "audio_score",
                "repetition_detected",
                "raised_voice",
                "critical_sound_label",
                "critical_sound_score",
                "capped_by_rule",
                "feedback",
                "feedback_note",
                "reasons",
            ],
        )
        writer.writeheader()
        for ev in reversed(self._events):
            writer.writerow(
                {
                    "timestamp": ev.timestamp,
                    "event_id": ev.id,
                    "level": ev.level,
                    "confidence": round(ev.confidence, 4),
                    "matched_name": ev.matched_name or "",
                    "heard_text": ev.heard_text,
                    "language": ev.language or "",
                    "text_score": round(ev.text_score, 4),
                    "text_match_type": ev.text_match_type,
                    "audio_score": round(ev.audio_score, 4) if ev.audio_score is not None else "",
                    "repetition_detected": ev.repetition_detected,
                    "raised_voice": ev.raised_voice,
                    "critical_sound_label": ev.critical_sound_label or "",
                    "critical_sound_score": round(ev.critical_sound_score, 4),
                    "capped_by_rule": ev.capped_by_rule,
                    "feedback": ev.feedback or "",
                    "feedback_note": ev.feedback_note or "",
                    "reasons": " | ".join(ev.reasons),
                }
            )
        return buf.getvalue()
