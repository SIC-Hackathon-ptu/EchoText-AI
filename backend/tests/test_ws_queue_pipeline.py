"""Tests for Phase 2A non-blocking WebSocket producer-consumer queues and lifecycle."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.audio.stt import TranscriptResult
from backend.audio.vad import StreamingVad
from backend.config import AppConfig, AudioConfig, SoundEventsConfig, VadConfig
from backend.main import PACKET_HEADER, create_app
from backend.pipeline.session import SessionContext
from backend.profile.store import ProfileStore, RegisteredName, UserProfile
from backend.triage.event_log import EventLogStore


class _EnergyScorer:
    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame))))
        return 0.9 if rms >= 0.05 else 0.05

    def reset(self) -> None:
        pass


class _BlockingStt:
    """Thread-blocking STT stub to simulate heavy inference without blocking WS I/O."""

    is_ready = True
    load_error = None
    model_label = "blocking:test"
    model_size = "base"

    def __init__(self) -> None:
        self.call_count = 0
        self.started = threading.Event()
        self.release = threading.Event()

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language_mode: str = "auto_restricted",
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> TranscriptResult:
        self.call_count += 1
        call_idx = self.call_count
        if call_idx == 1:
            self.started.set()
            self.release.wait(timeout=5.0)
        return TranscriptResult(
            text=f"Vinit turn {call_idx}",
            language="en",
            language_probability=0.98,
            stt_ms=10.0,
        )


def _encode_packet(chunk_seq: int, client_sent_ms: float, samples: np.ndarray) -> bytes:
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    return PACKET_HEADER.pack(chunk_seq, client_sent_ms) + pcm16.tobytes()


def _make_app(tmp_path: Path, *, max_queue_size: int = 32, stt_engine=None):
    cfg = AppConfig(
        audio=AudioConfig(
            sample_rate=16000,
            chunk_duration_ms=500,
            ring_buffer_seconds=5.0,
            max_queue_size=max_queue_size,
        ),
        vad=VadConfig(min_speech_ms=96, min_silence_ms=100, speech_pad_ms=0),
        sound_events=SoundEventsConfig(enabled=False),
    )
    store = ProfileStore(data_dir=tmp_path / "profiles")
    store.save(
        UserProfile(
            profile_id="default",
            names=[RegisteredName(id="v1", canonical="Vinit")],
            sensitivity=0.65,
        )
    )
    event_log = EventLogStore(log_path=tmp_path / "events.jsonl")
    return create_app(
        config=cfg,
        stt_engine=stt_engine or _BlockingStt(),
        vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=_EnergyScorer()),
        profile_store=store,
        event_log=event_log,
    )


def test_audio_received_and_ordered_while_inference_blocked(tmp_path: Path) -> None:
    stt = _BlockingStt()
    app = _make_app(tmp_path, max_queue_size=16, stt_engine=stt)
    voice = np.full(8000, 0.2, dtype=np.float32)
    silence = np.zeros(8000, dtype=np.float32)

    try:
        with TestClient(app) as client:
            with client.websocket_connect("/ws/listen") as ws:
                assert ws.receive_json()["type"] == "status"

                # Trigger first speech segment -> blocks consumer inside stt.transcribe()
                ws.send_bytes(_encode_packet(1, 100.0, voice))
                ws.send_bytes(_encode_packet(2, 600.0, silence))
                assert stt.started.wait(timeout=3.0)

                # While inference is blocked, WS ping still responds immediately
                ws.send_text('{"type": "ping", "client_sent_ms": 777.0}')
                # Drain preceding vad_state messages emitted before stt.transcribe()
                pong_msg = None
                for _ in range(5):
                    msg = ws.receive_json()
                    if msg["type"] == "pong":
                        pong_msg = msg
                        break
                assert pong_msg == {"type": "pong", "client_sent_ms": 777.0}

                # Enqueue additional packets while inference is still running
                ws.send_bytes(_encode_packet(3, 1100.0, voice))
                ws.send_bytes(_encode_packet(4, 1600.0, silence))
                ws.send_bytes(_encode_packet(5, 2100.0, voice))
                ws.send_bytes(_encode_packet(6, 2600.0, silence))

                # Wait briefly for producer loop to enqueue all 4 chunks
                session = next(iter(app.state.active_sessions.values()))
                deadline = time.monotonic() + 2.0
                while session.audio_queue.qsize() < 4 and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert session.audio_queue.qsize() == 4
                assert session.enqueued_packets == 6

                # Release inference and collect all transcripts in FIFO chunk_seq order
                stt.release.set()

                transcripts = []
                while len(transcripts) < 3:
                    msg = ws.receive_json()
                    if msg["type"] == "transcript":
                        transcripts.append(msg)

                assert [t["trigger_chunk_seq"] for t in transcripts] == [2, 4, 6]
                assert [t["text"] for t in transcripts] == [
                    "Vinit turn 1",
                    "Vinit turn 2",
                    "Vinit turn 3",
                ]
    finally:
        stt.release.set()


def test_queue_saturation_drops_overflow_safely(tmp_path: Path, caplog) -> None:
    stt = _BlockingStt()
    app = _make_app(tmp_path, max_queue_size=2, stt_engine=stt)
    voice = np.full(8000, 0.2, dtype=np.float32)
    silence = np.zeros(8000, dtype=np.float32)

    try:
        with caplog.at_level(logging.WARNING, logger="attention_router"):
            with TestClient(app) as client:
                with client.websocket_connect("/ws/listen") as ws:
                    assert ws.receive_json()["type"] == "status"
                    ws.send_bytes(_encode_packet(1, 100.0, voice))
                    ws.send_bytes(_encode_packet(2, 600.0, silence))
                    assert stt.started.wait(timeout=3.0)

                    session = next(iter(app.state.active_sessions.values()))

                    # Send 5 chunks into a maxsize=2 queue while consumer is blocked
                    for seq in range(3, 8):
                        ws.send_bytes(_encode_packet(seq, seq * 500.0, silence))

                    deadline = time.monotonic() + 2.0
                    while session.dropped_packets < 3 and time.monotonic() < deadline:
                        time.sleep(0.01)

                    assert session.audio_queue.qsize() <= 2
                    assert session.dropped_packets >= 3
                    assert session.enqueued_packets == 4  # seq 1,2 + 2 queued (3,4)

                    # Producer remains responsive even while queue is saturated
                    ws.send_text('{"type": "ping", "client_sent_ms": 888.0}')
                    pong_msg = None
                    for _ in range(5):
                        msg = ws.receive_json()
                        if msg["type"] == "pong":
                            pong_msg = msg
                            break
                    assert pong_msg == {"type": "pong", "client_sent_ms": 888.0}

                    stt.release.set()
    finally:
        stt.release.set()

    assert any("audio queue overflow" in rec.message for rec in caplog.records)


def test_session_cleanup_on_disconnect_and_consumer_error_isolation(tmp_path: Path) -> None:
    stt = _BlockingStt()
    app = _make_app(tmp_path, max_queue_size=4, stt_engine=stt)
    voice = np.full(8000, 0.2, dtype=np.float32)
    silence = np.zeros(8000, dtype=np.float32)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/listen") as ws:
            assert ws.receive_json()["type"] == "status"
            ws.send_bytes(_encode_packet(1, 100.0, voice))
            ws.send_bytes(_encode_packet(2, 600.0, silence))
            assert stt.started.wait(timeout=3.0)
            ws.send_bytes(_encode_packet(3, 1100.0, voice))
            assert len(app.state.active_sessions) == 1
            session = next(iter(app.state.active_sessions.values()))
        # WebSocket closed while STT was blocked & packet 3 was queued
        stt.release.set()
        deadline = time.monotonic() + 2.0
        while app.state.active_sessions and time.monotonic() < deadline:
            time.sleep(0.01)

        assert app.state.active_sessions == {}
        assert session.closing is True
        assert session.audio_queue.empty()


def test_consumer_exception_does_not_leak_details_or_kill_session(tmp_path: Path) -> None:
    class _FlakyStt(_BlockingStt):
        def transcribe(self, *args, **kwargs) -> TranscriptResult:
            self.call_count += 1
            if self.call_count == 1:
                raise RuntimeError("SECRET_INTERNAL_TRACEBACK_DETAIL")
            return TranscriptResult(
                text="Vinit recovered",
                language="en",
                language_probability=0.95,
                stt_ms=5.0,
            )

    app = _make_app(tmp_path, max_queue_size=8, stt_engine=_FlakyStt())
    voice = np.full(8000, 0.2, dtype=np.float32)
    silence = np.zeros(8000, dtype=np.float32)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/listen") as ws:
            assert ws.receive_json()["type"] == "status"

            ws.send_bytes(_encode_packet(1, 100.0, voice))
            ws.send_bytes(_encode_packet(2, 600.0, silence))

            msgs_first = [ws.receive_json(), ws.receive_json(), ws.receive_json()]
            err = next(m for m in msgs_first if m["type"] == "error")
            assert err["message"] == "Audio processing failed."
            assert "SECRET_INTERNAL_TRACEBACK_DETAIL" not in err["message"]

            # Session stays alive and processes next utterance
            ws.send_bytes(_encode_packet(3, 1100.0, voice))
            ws.send_bytes(_encode_packet(4, 1600.0, silence))
            msgs_second = [ws.receive_json(), ws.receive_json(), ws.receive_json()]
            t_msg = next(m for m in msgs_second if m["type"] == "transcript")
            assert t_msg["text"] == "Vinit recovered"


def test_two_websocket_sessions_are_isolated_and_flush_preserves_order(tmp_path: Path) -> None:
    class _FastStt:
        is_ready = True
        load_error = None
        model_label = "fast:test"
        model_size = "base"

        def transcribe(self, *args, **kwargs) -> TranscriptResult:
            return TranscriptResult(
                text="Vinit flushed",
                language="en",
                language_probability=0.99,
                stt_ms=4.0,
            )

    app = _make_app(tmp_path, max_queue_size=4, stt_engine=_FastStt())
    voice = np.full(8000, 0.2, dtype=np.float32)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/listen") as ws1:
            assert ws1.receive_json()["type"] == "status"
            with client.websocket_connect("/ws/listen") as ws2:
                assert ws2.receive_json()["type"] == "status"
                assert len(app.state.active_sessions) == 2

                # Send voice only + flush on ws2; must process packet 1 before flush
                ws2.send_bytes(_encode_packet(1, 100.0, voice))
                ws2.send_text('{"type": "flush"}')
                msgs2 = [ws2.receive_json(), ws2.receive_json()]
                t2 = next(m for m in msgs2 if m["type"] == "transcript")
                assert t2["ended_reason"] == "flush"
                assert t2["trigger_chunk_seq"] == 1

            # ws2 disconnected; ws1 remains active and functional
            deadline = time.monotonic() + 2.0
            while len(app.state.active_sessions) > 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(app.state.active_sessions) == 1

            ws1.send_text('{"type": "ping", "client_sent_ms": 55.0}')
            assert ws1.receive_json() == {"type": "pong", "client_sent_ms": 55.0}

        deadline = time.monotonic() + 2.0
        while app.state.active_sessions and time.monotonic() < deadline:
            time.sleep(0.01)
        assert app.state.active_sessions == {}


def test_session_context_flush_preserved_when_queue_full() -> None:
    cfg = AppConfig(audio=AudioConfig(max_queue_size=2))
    session = SessionContext.create(
        cfg, vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=_EnergyScorer())
    )
    silence = np.zeros(8000, dtype=np.float32)

    assert session.enqueue_audio(chunk_seq=1, client_sent_ms=10.0, server_recv_ms=10.0, samples=silence) is True
    assert session.enqueue_audio(chunk_seq=2, client_sent_ms=20.0, server_recv_ms=20.0, samples=silence) is True
    assert session.enqueue_audio(chunk_seq=3, client_sent_ms=30.0, server_recv_ms=30.0, samples=silence) is False
    assert session.dropped_packets == 1

    # Flush drops oldest item rather than being lost, keeping queue size <= max_queue_size
    assert session.enqueue_flush() is True
    assert session.audio_queue.qsize() == 2
    assert session.dropped_packets == 2
