"""Phase 1 unit and integration tests for ring buffer, VAD segmentation, and WebSocket pipeline."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.audio.ring_buffer import AudioRingBuffer
from backend.audio.stt import TranscriptResult
from backend.audio.vad import SILERO_FRAME_SAMPLES, SileroFrameScorer, StreamingVad
from backend.config import AppConfig, AudioConfig, VadConfig
from backend.main import PACKET_HEADER, create_app, decode_audio_packet


class FakeEnergyScorer:
    """Deterministic frame scorer for fast, offline VAD state-machine tests."""

    def __init__(self, threshold_rms: float = 0.05) -> None:
        self.threshold_rms = threshold_rms
        self.reset_calls = 0

    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame))))
        return 0.9 if rms >= self.threshold_rms else 0.05

    def reset(self) -> None:
        self.reset_calls += 1


class FakeSttEngine:
    """In-memory STT engine returning deterministic transcripts."""

    def __init__(self, ready: bool = True, load_error: str | None = None) -> None:
        self._ready = ready
        self._load_error = load_error
        self.calls: list[int] = []

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def model_label(self) -> str:
        return "fake-whisper:test"

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptResult:
        self.calls.append(audio.size)
        return TranscriptResult(
            text="hello test",
            language="en",
            language_probability=0.98,
            stt_ms=12.5,
        )


def _encode_packet(chunk_seq: int, client_sent_ms: float, samples: np.ndarray) -> bytes:
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    return PACKET_HEADER.pack(chunk_seq, client_sent_ms) + pcm16.tobytes()


def test_ring_buffer_caps_duration_and_never_writes_files(tmp_path: Path) -> None:
    buf = AudioRingBuffer(max_seconds=1.0, sample_rate=16000)
    chunk = np.ones(8000, dtype=np.float32) * 0.25
    buf.append(chunk)
    buf.append(chunk * 2.0)
    buf.append(chunk * 3.0)

    assert buf.total_samples == 16000
    assert abs(buf.duration_seconds - 1.0) < 1e-6

    recent = buf.get_recent(0.5)
    assert recent.size == 8000
    assert np.allclose(recent, 0.75)
    assert list(tmp_path.iterdir()) == []


def test_streaming_vad_skips_silence_and_segments_speech() -> None:
    audio_cfg = AudioConfig(sample_rate=16000, chunk_duration_ms=500, ring_buffer_seconds=5.0)
    vad_cfg = VadConfig(
        threshold=0.5,
        neg_threshold=0.35,
        min_speech_ms=128,
        min_silence_ms=128,
        speech_pad_ms=64,
        max_speech_seconds=5.0,
    )
    vad = StreamingVad(audio_cfg, vad_cfg, scorer=FakeEnergyScorer())

    # 1. Pure silence chunk -> no speech events, no segments
    silence = np.zeros(8000, dtype=np.float32)
    states, segs = vad.process_chunk(silence, chunk_seq=1, client_sent_ms=100.0, server_recv_ms=105.0)
    assert states == []
    assert segs == []

    # 2. Speech burst (~0.32 s) followed by silence (~0.25 s)
    voice = np.full(SILERO_FRAME_SAMPLES * 10, 0.2, dtype=np.float32)
    tail_silence = np.zeros(SILERO_FRAME_SAMPLES * 8, dtype=np.float32)
    combined = np.concatenate([voice, tail_silence])

    states, segs = vad.process_chunk(combined, chunk_seq=2, client_sent_ms=600.0, server_recv_ms=605.0)
    assert any(s.speech_active for s in states)
    assert any(not s.speech_active for s in states)
    assert len(segs) == 1
    assert segs[0].trigger_chunk_seq == 2
    assert segs[0].speech_duration_ms > 300.0


def test_real_silero_vad_handles_silence() -> None:
    scorer = SileroFrameScorer(use_onnx=True, sample_rate=16000)
    prob = scorer(np.zeros(SILERO_FRAME_SAMPLES, dtype=np.float32))
    assert 0.0 <= prob < 0.3


def test_decode_audio_packet_roundtrip() -> None:
    samples = np.array([0.0, 0.5, -0.5], dtype=np.float32)
    packet = _encode_packet(7, 1234.5, samples)
    seq, sent_ms, decoded = decode_audio_packet(packet)
    assert seq == 7
    assert sent_ms == 1234.5
    assert np.allclose(decoded, samples, atol=1e-3)


def test_websocket_pipeline_streams_transcript_and_latency() -> None:
    cfg = AppConfig(
        audio=AudioConfig(sample_rate=16000, chunk_duration_ms=500, ring_buffer_seconds=5.0),
        vad=VadConfig(
            threshold=0.5,
            neg_threshold=0.35,
            min_speech_ms=96,
            min_silence_ms=100,
            speech_pad_ms=32,
            max_speech_seconds=5.0,
        ),
    )
    fake_stt = FakeSttEngine(ready=True)
    app = create_app(
        config=cfg,
        stt_engine=fake_stt,
        vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=FakeEnergyScorer()),
    )

    with TestClient(app) as client:
        # Override lifespan VAD status since fake factory is injected
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["stt_ready"] is True

        with client.websocket_connect("/ws/listen") as ws:
            status_msg = ws.receive_json()
            assert status_msg["type"] == "status"
            assert status_msg["stt_ready"] is True

            # Send 0.5 s speech followed by 0.5 s silence
            ws.send_bytes(_encode_packet(1, 1000.0, np.full(8000, 0.2, dtype=np.float32)))
            ws.send_bytes(_encode_packet(2, 1500.0, np.zeros(8000, dtype=np.float32)))

            received = [ws.receive_json(), ws.receive_json(), ws.receive_json()]
            types = [m["type"] for m in received]
            assert "vad_state" in types
            assert "transcript" in types

            transcript_msg = next(m for m in received if m["type"] == "transcript")
            assert transcript_msg["text"] == "hello test"
            assert transcript_msg["trigger_chunk_seq"] == 2
            assert transcript_msg["latency"]["stt_ms"] == 12.5
            assert transcript_msg["latency"]["server_total_ms"] >= 0.0
            assert len(fake_stt.calls) == 1


def test_websocket_reports_stt_error_gracefully() -> None:
    cfg = AppConfig(
        vad=VadConfig(min_speech_ms=96, min_silence_ms=100, speech_pad_ms=0),
    )
    broken_stt = FakeSttEngine(ready=False, load_error="Model download blocked")
    app = create_app(
        config=cfg,
        stt_engine=broken_stt,
        vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=FakeEnergyScorer()),
    )

    with TestClient(app) as client:
        with client.websocket_connect("/ws/listen") as ws:
            status_msg = ws.receive_json()
            assert status_msg["stt_ready"] is False
            assert "Model download blocked" in status_msg["error"]

            ws.send_bytes(_encode_packet(1, 100.0, np.full(8000, 0.2, dtype=np.float32)))
            ws.send_bytes(_encode_packet(2, 600.0, np.zeros(8000, dtype=np.float32)))

            msgs = [ws.receive_json(), ws.receive_json(), ws.receive_json()]
            err_msg = next(m for m in msgs if m["type"] == "error")
            assert "Model download blocked" in err_msg["message"]
