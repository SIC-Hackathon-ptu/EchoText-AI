"""FastAPI application and WebSocket pipeline for Attention Router (Phase 1)."""

from __future__ import annotations

import asyncio
import json
import logging
import struct
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Callable

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.audio.stt import FasterWhisperStt, SttEngine
from backend.audio.vad import SpeechSegment, StreamingVad, check_vad_available
from backend.config import AppConfig, load_config

logger = logging.getLogger(__name__)

# Packet header: little-endian uint32 chunk_seq + float64 client_sent_ms
PACKET_HEADER = struct.Struct("<Id")


def decode_audio_packet(payload: bytes) -> tuple[int, float, np.ndarray]:
    """Decode a binary audio packet into (chunk_seq, client_sent_ms, float32_samples)."""
    if len(payload) < PACKET_HEADER.size:
        raise ValueError(f"Audio packet too short ({len(payload)} bytes)")
    chunk_seq, client_sent_ms = PACKET_HEADER.unpack_from(payload, 0)
    pcm_bytes = payload[PACKET_HEADER.size :]
    if len(pcm_bytes) % 2 != 0:
        raise ValueError("PCM16 payload byte length must be even")
    pcm_int16 = np.frombuffer(pcm_bytes, dtype="<i2")
    samples = pcm_int16.astype(np.float32) / 32768.0
    return chunk_seq, client_sent_ms, samples


def create_app(
    config: AppConfig | None = None,
    stt_engine: SttEngine | None = None,
    vad_factory: Callable[[AppConfig], StreamingVad] | None = None,
) -> FastAPI:
    """Build the FastAPI application with optional injected STT/VAD for testing."""
    app_cfg = config or load_config()
    stt = stt_engine or FasterWhisperStt(app_cfg.stt)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        vad_ready, vad_error = check_vad_available(use_onnx=app_cfg.vad.use_onnx)
        app.state.vad_ready = vad_ready
        app.state.vad_error = vad_error

        if hasattr(stt, "load") and not stt.is_ready:
            await asyncio.to_thread(stt.load)

        app.state.stt_lock = asyncio.Lock()
        yield

    app = FastAPI(title="Attention Router", version="0.1.0", lifespan=lifespan)
    app.state.config = app_cfg
    app.state.stt = stt
    app.state.vad_ready = True
    app.state.vad_error = None
    app.state.stt_lock = asyncio.Lock()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_cfg.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        vad_ready = bool(getattr(app.state, "vad_ready", False))
        stt_ready = bool(stt.is_ready)
        error = getattr(app.state, "vad_error", None) or stt.load_error
        return {
            "status": "ok" if (vad_ready and stt_ready) else "degraded",
            "vad_ready": vad_ready,
            "stt_ready": stt_ready,
            "model_label": stt.model_label,
            "sample_rate": app_cfg.audio.sample_rate,
            "chunk_duration_ms": app_cfg.audio.chunk_duration_ms,
            "error": error,
        }

    async def emit_transcript(websocket: WebSocket, segment: SpeechSegment) -> None:
        if not stt.is_ready:
            await websocket.send_json(
                {
                    "type": "error",
                    "message": stt.load_error or "Speech-to-text model is not ready.",
                }
            )
            return

        async with app.state.stt_lock:
            result = await asyncio.to_thread(stt.transcribe, segment.audio, segment.sample_rate)

        server_emit_ms = time.perf_counter() * 1000.0
        server_total_ms = round(max(0.0, server_emit_ms - segment.trigger_server_recv_ms), 2)

        await websocket.send_json(
            {
                "type": "transcript",
                "id": uuid.uuid4().hex[:12],
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "text": result.text,
                "language": result.language,
                "language_probability": round(result.language_probability, 3),
                "speech_duration_ms": segment.speech_duration_ms,
                "trigger_chunk_seq": segment.trigger_chunk_seq,
                "ended_reason": segment.ended_reason,
                "latency": {
                    "stt_ms": result.stt_ms,
                    "vad_hangover_ms": segment.vad_hangover_ms,
                    "server_total_ms": server_total_ms,
                },
            }
        )

    @app.websocket("/ws/listen")
    async def ws_listen(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            vad = (
                vad_factory(app_cfg)
                if vad_factory is not None
                else StreamingVad(app_cfg.audio, app_cfg.vad)
            )
        except Exception as exc:  # noqa: BLE001
            await websocket.send_json(
                {"type": "error", "message": f"Could not initialize VAD: {exc}"}
            )
            await websocket.close(code=1011, reason="VAD initialization failed")
            return

        await websocket.send_json(
            {
                "type": "status",
                "vad_ready": True,
                "stt_ready": stt.is_ready,
                "model_label": stt.model_label,
                "error": stt.load_error,
            }
        )

        reported_stt_error = False

        try:
            while True:
                message = await websocket.receive()
                msg_type = message.get("type")
                if msg_type == "websocket.disconnect":
                    break

                if message.get("bytes") is not None:
                    server_recv_ms = time.perf_counter() * 1000.0
                    try:
                        chunk_seq, client_sent_ms, samples = decode_audio_packet(message["bytes"])
                    except ValueError as exc:
                        await websocket.send_json({"type": "error", "message": str(exc)})
                        continue

                    state_events, segments = vad.process_chunk(
                        samples=samples,
                        chunk_seq=chunk_seq,
                        client_sent_ms=client_sent_ms,
                        server_recv_ms=server_recv_ms,
                    )

                    for state in state_events:
                        await websocket.send_json(
                            {
                                "type": "vad_state",
                                "speech_active": state.speech_active,
                                "speech_prob": state.speech_prob,
                            }
                        )

                    for segment in segments:
                        if not stt.is_ready and reported_stt_error:
                            continue
                        if not stt.is_ready:
                            reported_stt_error = True
                        await emit_transcript(websocket, segment)

                elif message.get("text") is not None:
                    try:
                        ctrl = json.loads(message["text"])
                    except json.JSONDecodeError:
                        await websocket.send_json({"type": "error", "message": "Invalid JSON message"})
                        continue

                    action = ctrl.get("type")
                    if action == "flush":
                        seg = vad.flush()
                        if seg is not None:
                            await emit_transcript(websocket, seg)
                    elif action == "ping":
                        await websocket.send_json(
                            {"type": "pong", "client_sent_ms": ctrl.get("client_sent_ms")}
                        )
        except WebSocketDisconnect:
            logger.info("WebSocket client disconnected")
        finally:
            vad.reset()

    return app


app = create_app()
