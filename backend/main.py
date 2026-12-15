"""FastAPI application factory for EchoText AI / Attention Router."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api import (
    PACKET_HEADER,
    decode_audio_packet,
    events_router,
    health_router,
    profile_router,
    ws_router,
)
from backend.audio.sound_events import SoundEventDetector, YamnetCriticalSoundDetector
from backend.audio.stt import FasterWhisperStt, SttEngine
from backend.audio.vad import StreamingVad, check_vad_available
from backend.config import AppConfig, load_config
from backend.detection.name_audio import AudioEnrollmentMatcher
from backend.pipeline.orchestrator import InferenceOrchestrator
from backend.profile.store import ProfileStore
from backend.triage.engine import TriageEngine
from backend.triage.event_log import EventLogStore

logger = logging.getLogger("attention_router")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

__all__ = ["PACKET_HEADER", "app", "create_app", "decode_audio_packet"]


def create_app(
    config: AppConfig | None = None,
    stt_engine: SttEngine | None = None,
    vad_factory: Callable[[AppConfig], StreamingVad] | None = None,
    profile_store: ProfileStore | None = None,
    audio_matcher: AudioEnrollmentMatcher | None = None,
    triage_engine: TriageEngine | None = None,
    event_log: EventLogStore | None = None,
    sound_detector: SoundEventDetector | None = None,
) -> FastAPI:
    """Build the FastAPI application with optional injected modules for testing."""
    app_cfg = config or load_config()
    stt = stt_engine or FasterWhisperStt(app_cfg.stt)
    store = profile_store or ProfileStore(
        data_dir=app_cfg.profile.data_dir,
        default_profile_id=app_cfg.profile.default_profile_id,
    )
    matcher_b = audio_matcher or AudioEnrollmentMatcher(app_cfg.audio_matching)
    triage = triage_engine or TriageEngine()
    events_store = event_log or EventLogStore(
        log_path=(
            store.data_dir / "events.jsonl"
            if profile_store is not None
            else app_cfg.profile.event_log_path
        )
    )
    yamnet = sound_detector or YamnetCriticalSoundDetector(app_cfg.sound_events)

    stt_lock = asyncio.Lock()
    audio_lock = asyncio.Lock()
    sound_lock = asyncio.Lock()

    orchestrator = InferenceOrchestrator(
        config=app_cfg,
        stt=stt,
        profile_store=store,
        audio_matcher=matcher_b,
        triage_engine=triage,
        event_log=events_store,
        sound_detector=yamnet,
        stt_lock=stt_lock,
        audio_lock=audio_lock,
        sound_lock=sound_lock,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        vad_ready, vad_error = check_vad_available(use_onnx=app_cfg.vad.use_onnx)
        app.state.vad_ready = vad_ready
        app.state.vad_error = vad_error

        if hasattr(stt, "load") and not stt.is_ready:
            await asyncio.to_thread(stt.load)

        if app_cfg.sound_events.enabled and hasattr(yamnet, "load") and not yamnet.is_ready:
            await asyncio.to_thread(yamnet.load)

        profile = store.load(app_cfg.profile.default_profile_id)
        app.state.active_profile = profile

        if app_cfg.audio_matching.enabled and matcher_b.has_any_samples(profile):
            await asyncio.to_thread(matcher_b.warm_up)

        if app_cfg.debug.save_audio:
            logger.warning(
                "DEBUG-ONLY AUDIO SAVING ENABLED -> %s (delete files after debugging!)",
                app_cfg.debug.audio_dir,
            )
        yield
        events_store.flush_stats()

    app = FastAPI(title="Attention Router", version="0.4.0", lifespan=lifespan)
    app.state.config = app_cfg
    app.state.stt = stt
    app.state.profile_store = store
    app.state.audio_matcher = matcher_b
    app.state.triage = triage
    app.state.event_log = events_store
    app.state.sound_detector = yamnet
    app.state.active_profile = store.load(app_cfg.profile.default_profile_id)
    app.state.vad_ready = True
    app.state.vad_error = None
    app.state.vad_factory = vad_factory
    app.state.stt_lock = stt_lock
    app.state.audio_lock = audio_lock
    app.state.sound_lock = sound_lock
    app.state.orchestrator = orchestrator
    app.state.active_sessions = {}

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_cfg.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router)
    app.include_router(profile_router)
    app.include_router(events_router)
    app.include_router(ws_router)

    return app


app = create_app()
