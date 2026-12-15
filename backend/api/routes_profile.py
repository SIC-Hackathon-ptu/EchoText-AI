"""User profile, alias management, and Method B voice sample REST endpoints."""

from __future__ import annotations

import asyncio
import base64
import uuid

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.detection.name_audio import save_pcm16_wav
from backend.pipeline.orchestrator import build_profile_response
from backend.profile.store import EnrolledSample, UserProfile
from backend.triage.engine import WeightMultipliers

router = APIRouter(tags=["profile"])


class AliasMutationRequest(BaseModel):
    """Request to add or remove a learned alias on a registered name."""

    name_id: str = Field(..., min_length=1, max_length=64)
    alias: str = Field(..., min_length=1, max_length=120)
    profile_id: str | None = None


class SampleUploadRequest(BaseModel):
    """Base64 PCM16 voice sample upload for Method B enrollment."""

    name_id: str = Field(..., min_length=1, max_length=64)
    pcm_base64: str = Field(..., min_length=4)
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    profile_id: str | None = None


@router.get("/api/profile")
async def get_profile(
    request: Request,
    profile_id: str | None = Query(default=None),
) -> dict[str, object]:
    """Load a local user profile JSON and return active matching/triage thresholds."""
    state = request.app.state
    try:
        profile = state.profile_store.load(profile_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    state.active_profile = profile
    return build_profile_response(profile, state.config, state.triage)


@router.put("/api/profile")
async def save_profile(profile: UserProfile, request: Request) -> dict[str, object]:
    """Persist user profile changes to local JSON storage."""
    state = request.app.state
    try:
        saved = state.profile_store.save(profile)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    state.active_profile = saved
    return build_profile_response(saved, state.config, state.triage)


@router.post("/api/profile/reset-weights")
async def reset_profile_weights(
    request: Request,
    profile_id: str | None = Query(default=None),
) -> dict[str, object]:
    """Reset adaptive feedback weight multipliers back to 1.0x."""
    state = request.app.state
    try:
        profile = state.profile_store.load(profile_id)
        profile.triage_weights = WeightMultipliers()
        saved = state.profile_store.save(profile)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    state.active_profile = saved
    return build_profile_response(saved, state.config, state.triage)


@router.post("/api/profile/aliases")
async def add_profile_alias(req: AliasMutationRequest, request: Request) -> dict[str, object]:
    """Append a learned alias to a registered name."""
    state = request.app.state
    try:
        saved = state.profile_store.add_alias(
            name_id=req.name_id,
            alias=req.alias,
            profile_id=req.profile_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    state.active_profile = saved
    return build_profile_response(saved, state.config, state.triage)


@router.delete("/api/profile/aliases")
async def delete_profile_alias(req: AliasMutationRequest, request: Request) -> dict[str, object]:
    """Delete a learned alias from a registered name."""
    state = request.app.state
    try:
        saved = state.profile_store.remove_alias(
            name_id=req.name_id,
            alias=req.alias,
            profile_id=req.profile_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    state.active_profile = saved
    return build_profile_response(saved, state.config, state.triage)


@router.post("/api/profile/aliases/remove")
async def remove_profile_alias_post(
    req: AliasMutationRequest, request: Request
) -> dict[str, object]:
    """POST variant for deleting an alias from a registered name."""
    state = request.app.state
    try:
        saved = state.profile_store.remove_alias(
            name_id=req.name_id,
            alias=req.alias,
            profile_id=req.profile_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    state.active_profile = saved
    return build_profile_response(saved, state.config, state.triage)


@router.post("/api/profile/samples")
async def upload_enrollment_sample(
    req: SampleUploadRequest, request: Request
) -> dict[str, object]:
    """Store a 16 kHz PCM16 voice enrollment sample and precompute Method B embeddings."""
    state = request.app.state
    if req.sample_rate != 16000:
        raise HTTPException(status_code=400, detail="Enrollment sample must be 16000 Hz PCM16")

    try:
        raw_bytes = base64.b64decode(req.pcm_base64, validate=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid base64 PCM payload: {exc}") from exc

    if len(raw_bytes) % 2 != 0 or len(raw_bytes) < 6400:
        raise HTTPException(
            status_code=400,
            detail="Voice sample is too short (record at least 0.2 seconds).",
        )

    pcm_int16 = np.frombuffer(raw_bytes, dtype="<i2")
    samples = pcm_int16.astype(np.float32) / 32768.0

    try:
        profile = state.profile_store.load(req.profile_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    target_entry = next((n for n in profile.names if n.id == req.name_id), None)
    if target_entry is None:
        raise HTTPException(status_code=404, detail=f"Registered name '{req.name_id}' not found")

    max_samples = state.config.audio_matching.max_samples_per_name
    if len(target_entry.audio_samples) >= max_samples:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {max_samples} voice samples reached for {target_entry.canonical}. Delete one first.",
        )

    sample_id = uuid.uuid4().hex[:10]
    filename = f"sample_{sample_id}.wav"
    samples_dir = state.profile_store.samples_dir_for(profile.profile_id, target_entry.id)
    wav_path = samples_dir / filename
    duration_ms = save_pcm16_wav(wav_path, samples, sample_rate=16000)

    try:
        async with state.audio_lock:
            await asyncio.to_thread(state.audio_matcher.precompute_sample, wav_path)
    except Exception as exc:  # noqa: BLE001
        wav_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    target_entry.audio_samples.append(
        EnrolledSample(id=sample_id, filename=filename, duration_ms=duration_ms)
    )
    saved = state.profile_store.save(profile)
    state.active_profile = saved
    return build_profile_response(saved, state.config, state.triage)


@router.get("/api/profile/samples/{name_id}/{filename}")
async def get_enrollment_sample_wav(
    name_id: str,
    filename: str,
    request: Request,
    profile_id: str | None = Query(default=None),
) -> FileResponse:
    """Serve an enrolled WAV sample file for browser playback."""
    if "/" in filename or "\\" in filename or not filename.endswith(".wav"):
        raise HTTPException(status_code=400, detail="Invalid filename")
    state = request.app.state
    try:
        profile = state.profile_store.load(profile_id)
        samples_dir = state.profile_store.samples_dir_for(profile.profile_id, name_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    wav_path = samples_dir / filename
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="Sample not found")
    return FileResponse(path=wav_path, media_type="audio/wav", filename=filename)


@router.delete("/api/profile/samples/{name_id}/{sample_id}")
async def delete_enrollment_sample(
    name_id: str,
    sample_id: str,
    request: Request,
    profile_id: str | None = Query(default=None),
) -> dict[str, object]:
    """Delete an enrolled voice sample WAV and invalidate its cached embedding."""
    state = request.app.state
    try:
        profile = state.profile_store.load(profile_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    target_entry = next((n for n in profile.names if n.id == name_id), None)
    if target_entry is None:
        raise HTTPException(status_code=404, detail=f"Registered name '{name_id}' not found")

    removed = next((s for s in target_entry.audio_samples if s.id == sample_id), None)
    if removed is None:
        raise HTTPException(status_code=404, detail="Sample not found")

    samples_dir = state.profile_store.samples_dir_for(profile.profile_id, name_id)
    wav_path = samples_dir / removed.filename
    state.audio_matcher.invalidate_sample(wav_path)
    wav_path.unlink(missing_ok=True)

    target_entry.audio_samples = [
        s for s in target_entry.audio_samples if s.id != sample_id
    ]
    saved = state.profile_store.save(profile)
    state.active_profile = saved
    return build_profile_response(saved, state.config, state.triage)
