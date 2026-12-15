"""Event history, feedback nudging, and CSV export REST endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel

from backend.pipeline.orchestrator import build_profile_response
from backend.triage.engine import AlertLevel

router = APIRouter(tags=["events"])


class FeedbackRequest(BaseModel):
    """User feedback ('yes_me' or 'not_me') on a logged event."""

    feedback: Literal["yes_me", "not_me"]
    profile_id: str | None = None


@router.get("/api/events")
async def list_events(
    request: Request,
    level: AlertLevel | None = Query(default=None),
) -> dict[str, object]:
    """List logged events (optionally filtered by triage level) and alert-load stats."""
    events_store = request.app.state.event_log
    items = events_store.list_events(level=level)
    return {
        "events": [e.model_dump() for e in items],
        "total": len(items),
        "stats": events_store.get_alert_load_stats(),
    }


@router.get("/api/events/export.csv")
async def export_events_csv(request: Request) -> Response:
    """Export all logged events as a downloadable CSV file."""
    csv_text = request.app.state.event_log.export_csv()
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="attention_router_events.csv"'
        },
    )


@router.delete("/api/events")
async def clear_events(request: Request) -> dict[str, str]:
    """Clear all logged events and listening duration statistics."""
    request.app.state.event_log.clear()
    return {"status": "cleared"}


@router.post("/api/events/{event_id}/feedback")
async def submit_event_feedback(
    event_id: str,
    req: FeedbackRequest,
    request: Request,
) -> dict[str, object]:
    """Record user feedback on an event and adjust sensitivity/triage weights."""
    state = request.app.state
    events_store = state.event_log
    ev = events_store.get_event(event_id)
    if ev is None:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found")

    profile = state.profile_store.load(req.profile_id)
    keys = ev.contributing_keys or ["text_fuzzy"]
    new_sens, new_weights, explanation, floor_reached, floor_warning = (
        state.triage.apply_feedback(
            feedback_type=req.feedback,
            sensitivity=profile.sensitivity,
            multipliers=profile.triage_weights,
            contributing_keys=keys,
        )
    )
    profile.sensitivity = new_sens
    profile.triage_weights = new_weights
    saved_profile = state.profile_store.save(profile)
    state.active_profile = saved_profile

    updated_event = events_store.set_feedback(
        event_id=event_id,
        feedback=req.feedback,
        note=explanation,
    )
    return {
        "event": updated_event.model_dump(),
        "profile": build_profile_response(saved_profile, state.config, state.triage),
        "explanation": explanation,
        "floor_reached": floor_reached,
        "floor_warning": floor_warning,
        "stats": events_store.get_alert_load_stats(),
    }
