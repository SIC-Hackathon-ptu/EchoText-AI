"""Tests for Phase 1 modular backend architecture (SessionContext, Orchestrator, API routers)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.audio.sound_events import CriticalSoundResult
from backend.audio.stt import TranscriptResult
from backend.audio.vad import SpeechSegment, StreamingVad
from backend.config import AppConfig, AudioConfig, SoundEventsConfig, VadConfig
from backend.detection.name_audio import AudioEnrollmentMatcher
from backend.main import PACKET_HEADER, create_app
from backend.pipeline.orchestrator import InferenceOrchestrator
from backend.pipeline.session import SessionContext
from backend.profile.store import ProfileStore, RegisteredName, UserProfile
from backend.triage.engine import TriageEngine
from backend.triage.event_log import EventLogStore


class _EnergyScorer:
    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame))))
        return 0.9 if rms >= 0.05 else 0.05

    def reset(self) -> None:
        pass


class _StubStt:
    def __init__(self, text: str = "hey Vinit", ready: bool = True, load_error: str | None = None) -> None:
        self._text = text
        self._ready = ready
        self._load_error = load_error

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def model_label(self) -> str:
        return "stub:base"

    @property
    def model_size(self) -> str:
        return "base"

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language_mode: str = "auto_restricted",
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> TranscriptResult:
        return TranscriptResult(
            text=self._text,
            language="en",
            language_probability=0.99,
            stt_ms=5.0,
        )


class _StubSoundDetector:
    is_ready = True
    load_error = None

    def __init__(self, result: CriticalSoundResult) -> None:
        self._result = result

    def detect(self, audio: np.ndarray, sample_rate: int = 16000) -> CriticalSoundResult:
        return self._result


def _encode_packet(chunk_seq: int, client_sent_ms: float, samples: np.ndarray) -> bytes:
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    return PACKET_HEADER.pack(chunk_seq, client_sent_ms) + pcm16.tobytes()


def test_session_context_isolation_and_nonspeech_gate() -> None:
    cfg = AppConfig(
        audio=AudioConfig(sample_rate=16000, chunk_duration_ms=500, ring_buffer_seconds=5.0),
        sound_events=SoundEventsConfig(
            enabled=True,
            non_speech_rms_trigger=0.03,
            non_speech_cooldown_seconds=2.0,
        ),
    )
    s1 = SessionContext.create(cfg, vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=_EnergyScorer()))
    s2 = SessionContext.create(cfg, vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=_EnergyScorer()))

    assert s1.session_id != s2.session_id
    loud = np.full(8000, 0.1, dtype=np.float32)
    quiet = np.full(8000, 0.005, dtype=np.float32)

    assert s1.should_check_nonspeech_sound(quiet, has_segments=False, now_mono=10.0) is False
    assert s1.should_check_nonspeech_sound(loud, has_segments=False, now_mono=10.0) is True
    s1.mark_nonspeech_sound_checked(10.0)

    # Cooldown applies to s1 only; s2 remains unaffected.
    assert s1.should_check_nonspeech_sound(loud, has_segments=False, now_mono=11.0) is False
    assert s2.should_check_nonspeech_sound(loud, has_segments=False, now_mono=11.0) is True
    assert s1.should_check_nonspeech_sound(loud, has_segments=False, now_mono=12.5) is True

    s1.reset()
    assert s1.last_nonspeech_sound_ts == 0.0


def test_inference_orchestrator_processes_speech_and_nonspeech(tmp_path: Path) -> None:
    cfg = AppConfig(
        audio=AudioConfig(sample_rate=16000, chunk_duration_ms=500, ring_buffer_seconds=5.0),
        vad=VadConfig(min_speech_ms=96, min_silence_ms=100, speech_pad_ms=0),
        sound_events=SoundEventsConfig(enabled=True),
    )
    store = ProfileStore(data_dir=tmp_path / "profiles")
    profile = store.save(
        UserProfile(
            profile_id="default",
            names=[RegisteredName(id="v1", canonical="Vinit")],
            sensitivity=0.65,
        )
    )
    event_log = EventLogStore(log_path=tmp_path / "events.jsonl")
    sound_res = CriticalSoundResult(
        detected=True,
        label="alarm",
        yamnet_class="Fire alarm",
        raw_score=0.72,
        calibrated_score=0.95,
        category_scores={"alarm": 0.72},
    )
    orchestrator = InferenceOrchestrator(
        config=cfg,
        stt=_StubStt("hey Vinit"),
        profile_store=store,
        audio_matcher=AudioEnrollmentMatcher(cfg.audio_matching),
        triage_engine=TriageEngine(),
        event_log=event_log,
        sound_detector=_StubSoundDetector(sound_res),
        stt_lock=asyncio.Lock(),
        audio_lock=asyncio.Lock(),
        sound_lock=asyncio.Lock(),
    )
    session = SessionContext.create(
        cfg,
        vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=_EnergyScorer()),
    )

    seg = SpeechSegment(
        audio=np.full(8000, 0.2, dtype=np.float32),
        sample_rate=16000,
        speech_duration_ms=500.0,
        trigger_chunk_seq=1,
        trigger_client_sent_ms=100.0,
        trigger_server_recv_ms=105.0,
        vad_hangover_ms=0.0,
        ended_reason="silence",
    )
    speech_payload = asyncio.run(orchestrator.process_speech_segment(session, seg, profile))
    assert speech_payload is not None
    assert speech_payload["type"] == "transcript"
    assert speech_payload["why"]["best_name"] == "Vinit"
    assert speech_payload["triage"]["level"] == "HIGH"

    nonspeech_payload = asyncio.run(
        orchestrator.process_nonspeech_sound(
            session,
            np.full(16000, 0.2, dtype=np.float32),
            sample_rate=16000,
            chunk_seq=2,
            server_recv_ms=200.0,
            profile=profile,
        )
    )
    assert nonspeech_payload is not None
    assert nonspeech_payload["ended_reason"] == "sound_event"
    assert nonspeech_payload["why"]["critical_sound_label"] == "alarm"
    assert len(event_log.list_events()) == 2


def test_modular_routes_and_websocket_protocol(tmp_path: Path) -> None:
    cfg = AppConfig(
        audio=AudioConfig(sample_rate=16000, chunk_duration_ms=500, ring_buffer_seconds=5.0),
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
    app = create_app(
        config=cfg,
        stt_engine=_StubStt("Vinit please check"),
        vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=_EnergyScorer()),
        profile_store=store,
        event_log=event_log,
    )

    with TestClient(app) as client:
        # Health & STT config routes
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        stt_cfg = client.post("/api/stt/config", json={"model_size": "tiny", "beam_size": 1})
        assert stt_cfg.status_code == 400

        # Profile & alias routes
        prof = client.get("/api/profile")
        assert prof.status_code == 200
        assert prof.json()["names"][0]["canonical"] == "Vinit"

        alias_add = client.post("/api/profile/aliases", json={"name_id": "v1", "alias": "Veenu"})
        assert alias_add.status_code == 200
        assert "Veenu" in alias_add.json()["names"][0]["aliases"]

        alias_rem = client.post(
            "/api/profile/aliases/remove", json={"name_id": "v1", "alias": "Veenu"}
        )
        assert alias_rem.status_code == 200
        assert "Veenu" not in alias_rem.json()["names"][0]["aliases"]

        reset_w = client.post("/api/profile/reset-weights")
        assert reset_w.status_code == 200

        # WebSocket ping, error handling, and transcript flow
        with client.websocket_connect("/ws/listen") as ws:
            status = ws.receive_json()
            assert status["type"] == "status"

            ws.send_text('{"type": "ping", "client_sent_ms": 42.5}')
            pong = ws.receive_json()
            assert pong == {"type": "pong", "client_sent_ms": 42.5}

            ws.send_text("{bad json")
            err = ws.receive_json()
            assert err["type"] == "error"

            ws.send_bytes(b"\x01\x02")
            short_err = ws.receive_json()
            assert short_err["type"] == "error"

            ws.send_bytes(_encode_packet(1, 100.0, np.full(8000, 0.2, dtype=np.float32)))
            ws.send_bytes(_encode_packet(2, 600.0, np.zeros(8000, dtype=np.float32)))
            msgs = [ws.receive_json(), ws.receive_json(), ws.receive_json()]
            t_msg = next(m for m in msgs if m["type"] == "transcript")
            assert t_msg["triage"]["level"] == "HIGH"

        # Event routes
        ev_list = client.get("/api/events")
        assert ev_list.status_code == 200
        assert ev_list.json()["total"] == 1

        csv_res = client.get("/api/events/export.csv")
        assert csv_res.status_code == 200
        assert "Vinit please check" in csv_res.text

        cleared = client.delete("/api/events")
        assert cleared.status_code == 200
        assert client.get("/api/events").json()["total"] == 0
