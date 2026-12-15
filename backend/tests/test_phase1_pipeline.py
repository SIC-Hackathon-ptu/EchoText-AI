"""Unit and integration tests for ring buffer, VAD segmentation, and WebSocket pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.audio.ring_buffer import AudioRingBuffer
from backend.audio.stt import TranscriptResult
from backend.audio.vad import SILERO_FRAME_SAMPLES, SileroFrameScorer, StreamingVad
from backend.config import AppConfig, AudioConfig, VadConfig
from backend.main import PACKET_HEADER, create_app, decode_audio_packet
from backend.profile.store import ProfileStore, RegisteredName, UserProfile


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

    def __init__(
        self,
        ready: bool = True,
        load_error: str | None = None,
        text: str = "hey gurprit come here",
    ) -> None:
        self._ready = ready
        self._load_error = load_error
        self._text = text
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
        self.calls.append(audio.size)
        return TranscriptResult(
            text=self._text,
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
        min_rms=0.004,
    )
    vad = StreamingVad(audio_cfg, vad_cfg, scorer=FakeEnergyScorer())

    silence = np.zeros(8000, dtype=np.float32)
    states, segs = vad.process_chunk(silence, chunk_seq=1, client_sent_ms=100.0, server_recv_ms=105.0)
    assert states == []
    assert segs == []

    voice = np.full(SILERO_FRAME_SAMPLES * 10, 0.2, dtype=np.float32)
    tail_silence = np.zeros(SILERO_FRAME_SAMPLES * 8, dtype=np.float32)
    combined = np.concatenate([voice, tail_silence])

    states, segs = vad.process_chunk(combined, chunk_seq=2, client_sent_ms=600.0, server_recv_ms=605.0)
    assert any(s.speech_active for s in states)
    assert any(not s.speech_active for s in states)
    assert len(segs) == 1
    assert segs[0].trigger_chunk_seq == 2
    assert segs[0].speech_duration_ms > 300.0


def test_streaming_vad_rejects_near_zero_rms_even_if_scorer_triggers() -> None:
    audio_cfg = AudioConfig(sample_rate=16000, chunk_duration_ms=500, ring_buffer_seconds=5.0)
    vad_cfg = VadConfig(
        threshold=0.5,
        neg_threshold=0.35,
        min_speech_ms=128,
        min_silence_ms=128,
        speech_pad_ms=0,
        min_rms=0.01,
    )
    vad = StreamingVad(audio_cfg, vad_cfg, scorer=FakeEnergyScorer(threshold_rms=0.0001))
    faint_hum = np.full(SILERO_FRAME_SAMPLES * 10, 0.001, dtype=np.float32)
    tail = np.zeros(SILERO_FRAME_SAMPLES * 6, dtype=np.float32)
    _, segs = vad.process_chunk(
        np.concatenate([faint_hum, tail]), chunk_seq=1, client_sent_ms=10.0, server_recv_ms=15.0
    )
    assert segs == []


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


def test_websocket_pipeline_streams_transcript_why_card_and_latency(tmp_path: Path) -> None:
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
    store = ProfileStore(data_dir=tmp_path)
    store.save(
        UserProfile(
            profile_id="default",
            names=[RegisteredName(canonical="Gurpreet", aliases=["ਗੁਰਪ੍ਰੀਤ"])],
            sensitivity=0.65,
        )
    )
    fake_stt = FakeSttEngine(ready=True, text="hey gurprit come here")
    app = create_app(
        config=cfg,
        stt_engine=fake_stt,
        vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=FakeEnergyScorer()),
        profile_store=store,
    )

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["stt_ready"] is True
        assert health.json()["registered_names_count"] == 1

        with client.websocket_connect("/ws/listen") as ws:
            status_msg = ws.receive_json()
            assert status_msg["type"] == "status"
            assert status_msg["stt_ready"] is True

            ws.send_bytes(_encode_packet(1, 1000.0, np.full(8000, 0.2, dtype=np.float32)))
            ws.send_bytes(_encode_packet(2, 1500.0, np.zeros(8000, dtype=np.float32)))

            received = [ws.receive_json(), ws.receive_json(), ws.receive_json()]
            transcript_msg = next(m for m in received if m["type"] == "transcript")
            assert transcript_msg["text"] == "hey gurprit come here"
            assert transcript_msg["trigger_chunk_seq"] == 2
            assert transcript_msg["latency"]["stt_ms"] == 12.5
            assert transcript_msg["why"]["is_match"] is True
            assert transcript_msg["why"]["matched_names"] == ["Gurpreet"]
            assert transcript_msg["matches"][0]["score"] >= 0.9


def test_websocket_reports_stt_error_gracefully(tmp_path: Path) -> None:
    cfg = AppConfig(
        vad=VadConfig(min_speech_ms=96, min_silence_ms=100, speech_pad_ms=0),
    )
    broken_stt = FakeSttEngine(ready=False, load_error="Model download blocked")
    app = create_app(
        config=cfg,
        stt_engine=broken_stt,
        vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=FakeEnergyScorer()),
        profile_store=ProfileStore(data_dir=tmp_path),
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
