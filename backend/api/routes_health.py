"""Health and STT configuration REST endpoints."""

from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from backend.pipeline.orchestrator import build_status_payload

router = APIRouter(tags=["health"])


class SttSwitchRequest(BaseModel):
    """Runtime request to switch Whisper model size or beam size."""

    model_size: Literal["tiny", "base", "small"]
    beam_size: int = Field(default=1, ge=1, le=5)


@router.get("/api/health")
async def health(request: Request) -> dict[str, object]:
    """Return readiness and configuration summary for STT, VAD, YAMNet, and profile."""
    return build_status_payload(request.app.state)


@router.post("/api/stt/config")
async def switch_stt_model(req: SttSwitchRequest, request: Request) -> dict[str, object]:
    """Hot-reload the STT engine with a different Whisper model size or beam size."""
    stt = request.app.state.stt
    if not hasattr(stt, "load"):
        raise HTTPException(status_code=400, detail="Injected STT engine cannot be reloaded")
    async with request.app.state.stt_lock:
        await asyncio.to_thread(stt.load, req.model_size, req.beam_size)
    if not stt.is_ready:
        raise HTTPException(status_code=500, detail=stt.load_error or "Model reload failed")
    return build_status_payload(request.app.state)
