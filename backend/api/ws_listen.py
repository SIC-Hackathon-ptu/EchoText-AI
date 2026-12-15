"""WebSocket `/ws/listen` streaming audio endpoint (v1 binary packet protocol)."""

from __future__ import annotations

import asyncio
import json
import logging
import struct
import time
from typing import Any

import anyio
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from backend.audio.vad import SpeechSegment
from backend.pipeline.orchestrator import InferenceOrchestrator, build_status_payload
from backend.pipeline.session import (
    QueuedAudioPacket,
    QueuedControl,
    SessionContext,
)
from backend.triage.event_log import EventLogStore

logger = logging.getLogger("attention_router")

# Packet header: little-endian uint32 chunk_seq + float64 client_sent_ms
PACKET_HEADER = struct.Struct("<Id")

router = APIRouter(tags=["ws"])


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


async def _safe_send_json(
    websocket: WebSocket,
    session: SessionContext,
    payload: dict[str, object],
) -> bool:
    """Serialize and guard JSON sends across producer and consumer tasks."""
    if session.closing:
        return False
    async with session.send_lock:
        if session.closing or websocket.client_state != WebSocketState.CONNECTED:
            return False
        try:
            await websocket.send_json(payload)
            return True
        except (WebSocketDisconnect, RuntimeError):
            return False


async def _dispatch_speech_segment(
    websocket: WebSocket,
    session: SessionContext,
    orchestrator: InferenceOrchestrator,
    state: Any,
    segment: SpeechSegment,
) -> None:
    stt = state.stt
    if not stt.is_ready and session.reported_stt_error:
        return
    if not stt.is_ready:
        session.reported_stt_error = True
    payload = await orchestrator.process_speech_segment(
        session, segment, state.active_profile
    )
    if payload is not None:
        await _safe_send_json(websocket, session, payload)


async def _receive_audio_loop(
    websocket: WebSocket,
    session: SessionContext,
    events_store: EventLogStore,
) -> None:
    """Producer task: receive WS frames and enqueue audio/flush without blocking on inference."""
    app_cfg = session.config
    try:
        while not session.closing:
            message = await websocket.receive()
            msg_type = message.get("type")
            if msg_type == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                server_recv_ms = time.perf_counter() * 1000.0
                try:
                    chunk_seq, client_sent_ms, samples = decode_audio_packet(
                        message["bytes"]
                    )
                except ValueError as exc:
                    await _safe_send_json(
                        websocket, session, {"type": "error", "message": str(exc)}
                    )
                    continue

                if not session.logged_chunk_stats:
                    session.logged_chunk_stats = True
                    logger.info(
                        "WS audio stream active: first chunk #%d received %d samples @ %d Hz",
                        chunk_seq,
                        samples.size,
                        app_cfg.audio.sample_rate,
                    )

                events_store.add_listening_seconds(
                    app_cfg.audio.chunk_duration_ms / 1000.0
                )

                accepted = session.enqueue_audio(
                    chunk_seq=chunk_seq,
                    client_sent_ms=client_sent_ms,
                    server_recv_ms=server_recv_ms,
                    samples=samples,
                )
                if not accepted:
                    logger.warning(
                        "Session %s audio queue overflow (maxsize=%d, dropped=%d): dropped chunk_seq=%d",
                        session.session_id,
                        session.audio_queue.maxsize,
                        session.dropped_packets,
                        chunk_seq,
                    )

            elif message.get("text") is not None:
                try:
                    ctrl = json.loads(message["text"])
                except json.JSONDecodeError:
                    await _safe_send_json(
                        websocket,
                        session,
                        {"type": "error", "message": "Invalid JSON message"},
                    )
                    continue

                action = ctrl.get("type")
                if action == "flush":
                    if not session.enqueue_flush():
                        logger.warning(
                            "Session %s failed to enqueue flush due to queue saturation",
                            session.session_id,
                        )
                elif action == "client_audio_info":
                    logger.info(
                        "Browser AudioWorklet info: inputSampleRate=%s targetSampleRate=%s ratio=%s antiAlias=%s chunkSamples=%s autoGainControl=%s",
                        ctrl.get("inputSampleRate"),
                        ctrl.get("targetSampleRate"),
                        ctrl.get("ratio"),
                        ctrl.get("antiAliasFilter"),
                        ctrl.get("chunkSamples"),
                        ctrl.get("autoGainControl"),
                    )
                elif action == "ping":
                    await _safe_send_json(
                        websocket,
                        session,
                        {"type": "pong", "client_sent_ms": ctrl.get("client_sent_ms")},
                    )
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected (session=%s)", session.session_id)


async def _process_audio_queue(
    websocket: WebSocket,
    session: SessionContext,
    orchestrator: InferenceOrchestrator,
    state: Any,
) -> None:
    """Consumer task: process queued packets strictly in FIFO order through VAD & orchestrator."""
    app_cfg = session.config
    while not session.closing:
        item = await session.audio_queue.get()
        try:
            if session.closing:
                break

            if isinstance(item, QueuedControl):
                if item.kind == "flush":
                    seg = session.vad.flush()
                    if seg is not None:
                        await _dispatch_speech_segment(
                            websocket, session, orchestrator, state, seg
                        )
                continue

            if isinstance(item, QueuedAudioPacket):
                consume_start_ms = time.perf_counter() * 1000.0
                queue_wait_ms = round(
                    max(0.0, consume_start_ms - item.server_recv_ms), 2
                )

                state_events, segments = session.vad.process_chunk(
                    samples=item.samples,
                    chunk_seq=item.chunk_seq,
                    client_sent_ms=item.client_sent_ms,
                    server_recv_ms=item.server_recv_ms,
                )

                # Exclude active speech segments from the rolling ambient baseline.
                session.loudness_monitor.observe_chunk(
                    item.samples,
                    is_speech=bool(session.vad.speech_active or segments),
                )

                for vad_state in state_events:
                    await _safe_send_json(
                        websocket,
                        session,
                        {
                            "type": "vad_state",
                            "speech_active": vad_state.speech_active,
                            "speech_prob": vad_state.speech_prob,
                        },
                    )

                for segment in segments:
                    await _dispatch_speech_segment(
                        websocket, session, orchestrator, state, segment
                    )

                # Detect loud non-speech critical sounds (e.g. door knock, smoke alarm, siren)
                now_mono = time.monotonic()
                if session.should_check_nonspeech_sound(
                    item.samples,
                    has_segments=bool(segments),
                    now_mono=now_mono,
                ):
                    session.mark_nonspeech_sound_checked(now_mono)
                    recent_audio = session.vad.ring_buffer.get_recent(1.0)
                    if recent_audio.size >= 8000:
                        payload = await orchestrator.process_nonspeech_sound(
                            session,
                            recent_audio,
                            sample_rate=app_cfg.audio.sample_rate,
                            chunk_seq=item.chunk_seq,
                            server_recv_ms=item.server_recv_ms,
                            profile=state.active_profile,
                        )
                        if payload is not None:
                            await _safe_send_json(websocket, session, payload)

                session.processed_packets += 1
                total_ms = round(
                    max(0.0, (time.perf_counter() * 1000.0) - item.server_recv_ms), 2
                )
                if segments or queue_wait_ms > 50.0:
                    logger.info(
                        "Session %s processed chunk #%d: queue_wait_ms=%.2f total_ms=%.2f segments=%d",
                        session.session_id,
                        item.chunk_seq,
                        queue_wait_ms,
                        total_ms,
                        len(segments),
                    )
                else:
                    logger.debug(
                        "Session %s processed chunk #%d: queue_wait_ms=%.2f total_ms=%.2f",
                        session.session_id,
                        item.chunk_seq,
                        queue_wait_ms,
                        total_ms,
                    )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            session.processing_errors += 1
            logger.exception(
                "Session %s consumer task failed while processing audio item (errors=%d)",
                session.session_id,
                session.processing_errors,
            )
            await _safe_send_json(
                websocket,
                session,
                {"type": "error", "message": "Audio processing failed."},
            )
        finally:
            session.audio_queue.task_done()


@router.websocket("/ws/listen")
async def ws_listen(websocket: WebSocket) -> None:
    """Receive 16 kHz PCM16 audio chunks and stream VAD/transcript/triage JSON events."""
    await websocket.accept()
    state = websocket.app.state
    app_cfg = state.config
    events_store = state.event_log
    orchestrator = state.orchestrator

    try:
        session = SessionContext.create(
            config=app_cfg,
            vad_factory=getattr(state, "vad_factory", None),
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("VAD initialization failed during WebSocket handshake")
        await websocket.send_json(
            {"type": "error", "message": f"Could not initialize VAD: {exc}"}
        )
        await websocket.close(code=1011, reason="VAD initialization failed")
        return

    active_sessions: dict[str, SessionContext] | None = getattr(
        state, "active_sessions", None
    )
    if active_sessions is not None:
        active_sessions[session.session_id] = session

    await _safe_send_json(
        websocket, session, {"type": "status", **build_status_payload(state)}
    )

    producer_task = asyncio.create_task(
        _receive_audio_loop(websocket, session, events_store),
        name=f"ws-producer-{session.session_id}",
    )
    consumer_task = asyncio.create_task(
        _process_audio_queue(websocket, session, orchestrator, state),
        name=f"ws-consumer-{session.session_id}",
    )

    try:
        done, _ = await asyncio.wait(
            {producer_task, consumer_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in done:
            if not task.cancelled():
                exc = task.exception()
                if exc is not None and not isinstance(exc, WebSocketDisconnect):
                    logger.error(
                        "Session %s task %s terminated unexpectedly: %s",
                        session.session_id,
                        task.get_name(),
                        exc,
                    )
    finally:
        session.closing = True
        with anyio.CancelScope(shield=True):
            for task in (producer_task, consumer_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(producer_task, consumer_task, return_exceptions=True)
            if active_sessions is not None:
                active_sessions.pop(session.session_id, None)
            events_store.flush_stats()
            logger.info(
                "Session %s cleanup complete (enqueued=%d processed=%d dropped=%d errors=%d)",
                session.session_id,
                session.enqueued_packets,
                session.processed_packets,
                session.dropped_packets,
                session.processing_errors,
            )
            session.reset()
