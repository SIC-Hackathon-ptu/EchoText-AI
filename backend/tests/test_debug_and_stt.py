"""Unit tests for debug WAV capture, restricted language selection, and STT hints."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.audio.debug_wav import save_debug_wav
from backend.audio.stt import TranscriptResult
from backend.audio.vad import StreamingVad
from backend.config import AppConfig, AudioConfig, DebugConfig, VadConfig, load_config
from backend.main import PACKET_HEADER, create_app
from backend.profile.store import ProfileStore, RegisteredName, UserProfile


class _RecordingEnergyScorer:
    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame))))
        return 0.9 if rms >= 0.05 else 0.05

    def reset(self) -> None:
        pass


class _CapturingStt:
    is_ready = True
    load_error = None
    model_label = "fake:base"
    model_size = "base"

    def __init__(self, text: str = "good breath") -> None:
        self.text = text
        self.calls: list[dict[str, object]] = []

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language_mode: str = "auto_restricted",
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> TranscriptResult:
        self.calls.append(
            {
                "samples": audio.size,
                "sample_rate": sample_rate,
                "language_mode": language_mode,
                "initial_prompt": initial_prompt,
                "hotwords": hotwords,
            }
        )
        return TranscriptResult(
            text=self.text,
            language="en",
            language_probability=0.84,
            raw_language="cy",
            raw_language_probability=0.41,
            restricted_language_probs={"en": 0.38, "hi": 0.12, "pa": 0.09},
            language_mode=language_mode,
            used_hotwords=bool(hotwords),
            used_initial_prompt=bool(initial_prompt),
            stt_ms=15.0,
        )


def _encode_packet(chunk_seq: int, client_sent_ms: float, samples: np.ndarray) -> bytes:
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    return PACKET_HEADER.pack(chunk_seq, client_sent_ms) + pcm16.tobytes()


def test_debug_wav_writes_valid_16khz_mono_pcm16(tmp_path: Path) -> None:
    samples = np.sin(2.0 * np.pi * 440.0 * np.arange(8000) / 16000.0).astype(np.float32) * 0.5
    out_path = save_debug_wav(samples, sample_rate=16000, output_dir=tmp_path, chunk_seq=4)
    assert out_path.exists()
    with wave.open(str(out_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 8000


def test_debug_flag_defaults_off_and_respects_env(monkeypatch) -> None:
    cfg_default = load_config()
    assert cfg_default.debug.save_audio is False
    assert cfg_default.stt.model_size == "base"

    monkeypatch.setenv("AR_DEBUG_SAVE_AUDIO", "true")
    cfg_env = load_config()
    assert cfg_env.debug.save_audio is True


def test_pipeline_passes_language_mode_hints_and_optional_debug_wav(tmp_path: Path) -> None:
    debug_dir = tmp_path / "debug_wavs"
    profile_dir = tmp_path / "profiles"
    cfg = AppConfig(
        audio=AudioConfig(sample_rate=16000, chunk_duration_ms=500, ring_buffer_seconds=5.0),
        vad=VadConfig(
            threshold=0.5,
            neg_threshold=0.35,
            min_speech_ms=96,
            min_silence_ms=100,
            speech_pad_ms=0,
        ),
        debug=DebugConfig(save_audio=True, audio_dir=str(debug_dir)),
    )
    store = ProfileStore(data_dir=profile_dir)
    store.save(
        UserProfile(
            profile_id="default",
            names=[RegisteredName(canonical="Gurpreet", aliases=["ਗੁਰਪ੍ਰੀਤ"])],
            sensitivity=0.65,
            language_mode="pa",
        )
    )
    capturing_stt = _CapturingStt(text="good preet")
    app = create_app(
        config=cfg,
        stt_engine=capturing_stt,
        vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=_RecordingEnergyScorer()),
        profile_store=store,
    )

    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["debug_save_audio"] is True
        assert health["language_mode"] == "pa"

        with client.websocket_connect("/ws/listen") as ws:
            ws.receive_json()  # status
            ws.send_bytes(_encode_packet(1, 100.0, np.full(8000, 0.25, dtype=np.float32)))
            ws.send_bytes(_encode_packet(2, 600.0, np.zeros(8000, dtype=np.float32)))

            msgs = [ws.receive_json(), ws.receive_json(), ws.receive_json()]
            transcript = next(m for m in msgs if m["type"] == "transcript")

            assert len(capturing_stt.calls) == 1
            call = capturing_stt.calls[0]
            assert call["language_mode"] == "pa"
            assert "Gurpreet" in str(call["hotwords"])
            assert "Gurpreet" in str(call["initial_prompt"])

            assert transcript["audio_stats"]["sample_rate"] == 16000
            assert transcript["audio_stats"]["sample_count"] > 0
            assert transcript["audio_stats"]["debug_wav_path"] is not None
            assert len(list(debug_dir.glob("*.wav"))) == 1
            assert transcript["why"]["heard_text"] == "good preet"
            assert transcript["why"]["is_match"] is True


def test_real_faster_whisper_restricted_language_single_pass() -> None:
    from backend.audio.stt import FasterWhisperStt
    from backend.config import SttConfig

    stt = FasterWhisperStt(
        SttConfig(model_size="tiny", device="cpu", compute_type="int8", beam_size=1)
    )
    stt.load()
    assert stt.is_ready
    t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
    tone = (0.1 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    res = stt.transcribe(
        tone,
        sample_rate=16000,
        language_mode="auto_restricted",
        initial_prompt="Gurpreet, Preet.",
        hotwords="Gurpreet Preet",
    )
    assert res.language in {"en", "hi", "pa"}
    assert set(res.restricted_language_probs.keys()).issubset({"en", "hi", "pa"})
    assert res.used_hotwords is True
    assert res.used_initial_prompt is True
