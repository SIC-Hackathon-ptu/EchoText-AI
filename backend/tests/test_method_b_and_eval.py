"""Unit tests for alias learning, Method B audio enrollment, dual Why card scores, and eval harness."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.audio.stt import TranscriptResult
from backend.audio.vad import StreamingVad
from backend.config import AppConfig, AudioConfig, AudioMatchingConfig, VadConfig
from backend.detection.name_audio import (
    AudioEnrollmentMatcher,
    save_pcm16_wav,
    subsequence_dtw_cosine,
    trim_silence,
)
from backend.eval.metrics import compute_mode_metrics, save_results_csv, save_sweep_csv
from backend.eval.modes import (
    analyze_clips,
    discover_eval_clips,
    evaluate_clips,
    sweep_triage_sensitivity,
)
from backend.triage.engine import TriageEngine
from backend.main import PACKET_HEADER, create_app
from backend.profile.store import ProfileStore, RegisteredName, UserProfile


class _FakeEmbedder:
    """Deterministic spectral frame embedder for fast offline Method B tests."""

    is_ready = True
    load_error = None
    model_label = "fake:wav2vec2-test"

    def extract(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        frame_len = 320  # 20 ms at 16 kHz (50 Hz like Wav2Vec2)
        n_frames = max(1, audio.size // frame_len)
        out = np.zeros((n_frames, 32), dtype=np.float32)
        for i in range(n_frames):
            chunk = audio[i * frame_len : (i + 1) * frame_len]
            if chunk.size == 0:
                continue
            fft = np.abs(np.fft.rfft(chunk, n=64))[:32]
            norm = np.linalg.norm(fft) + 1e-8
            out[i] = fft / norm
        return out


class _FakeEnergyVadScorer:
    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame))))
        return 0.9 if rms >= 0.05 else 0.05

    def reset(self) -> None:
        pass


class _KeywordFakeStt:
    is_ready = True
    load_error = None
    model_label = "fake:base"
    model_size = "base"

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language_mode: str = "auto_restricted",
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> TranscriptResult:
        # Distinct tone frequency determines simulated transcript:
        # ~440 Hz -> missed text ("I see"), ~880 Hz -> unrelated ("hello world")
        fft = np.abs(np.fft.rfft(audio[:1024]))
        freqs = np.fft.rfftfreq(1024, 1.0 / sample_rate)
        peak_freq = float(freqs[int(np.argmax(fft))])
        text = "something else" if peak_freq < 650 else "hello world"
        return TranscriptResult(
            text=text,
            language="en",
            language_probability=0.92,
            stt_ms=8.0,
        )


def _tone(freq_hz: float, duration_s: float = 0.8, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(round(duration_s * sr)), endpoint=False)
    return (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _pcm16_b64(samples: np.ndarray) -> str:
    pcm16 = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    return base64.b64encode(pcm16.tobytes()).decode("ascii")


def _encode_packet(chunk_seq: int, client_sent_ms: float, samples: np.ndarray) -> bytes:
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    return PACKET_HEADER.pack(chunk_seq, client_sent_ms) + pcm16.tobytes()


def test_subsequence_dtw_finds_embedded_template() -> None:
    rng = np.random.default_rng(7)
    tmpl = rng.normal(size=(15, 16)).astype(np.float32)
    before = rng.normal(size=(20, 16)).astype(np.float32)
    after = rng.normal(size=(20, 16)).astype(np.float32)
    segment_hit = np.vstack([before, tmpl, after])
    segment_miss = rng.normal(size=(55, 16)).astype(np.float32)

    hit_cos = subsequence_dtw_cosine(tmpl, segment_hit)
    miss_cos = subsequence_dtw_cosine(tmpl, segment_miss)
    assert hit_cos > 0.95
    assert miss_cos < 0.65


def test_trim_silence_strips_leading_and_trailing_zeros() -> None:
    padded = np.concatenate(
        [np.zeros(3200, dtype=np.float32), _tone(440.0, 0.4), np.zeros(3200, dtype=np.float32)]
    )
    trimmed = trim_silence(padded, sample_rate=16000, rms_ratio=0.15)
    assert trimmed.size < padded.size
    assert trimmed.size >= 5000


def test_alias_learning_and_sample_enrollment_api(tmp_path: Path) -> None:
    store = ProfileStore(data_dir=tmp_path / "profiles")
    store.save(
        UserProfile(
            profile_id="default",
            names=[RegisteredName(id="ayush1", canonical="Ayush", aliases=[])],
            sensitivity=0.65,
        )
    )
    matcher_b = AudioEnrollmentMatcher(AudioMatchingConfig(), embedder=_FakeEmbedder())
    app = create_app(
        config=AppConfig(
            audio=AudioConfig(sample_rate=16000, chunk_duration_ms=500, ring_buffer_seconds=5.0),
            vad=VadConfig(min_speech_ms=96, min_silence_ms=100, speech_pad_ms=0),
        ),
        stt_engine=_KeywordFakeStt(),
        vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=_FakeEnergyVadScorer()),
        profile_store=store,
        audio_matcher=matcher_b,
    )

    with TestClient(app) as client:
        # Step 2: Learn an alias via POST, verify persistence, then delete via DELETE.
        res = client.post(
            "/api/profile/aliases",
            json={"name_id": "ayush1", "alias": "I use"},
        )
        assert res.status_code == 200
        assert "I use" in res.json()["names"][0]["aliases"]

        # Step 3: Upload a voice sample for Ayush.
        sample_audio = _tone(440.0, duration_s=0.8)
        up = client.post(
            "/api/profile/samples",
            json={
                "name_id": "ayush1",
                "pcm_base64": _pcm16_b64(sample_audio),
                "sample_rate": 16000,
            },
        )
        assert up.status_code == 200
        samples_meta = up.json()["names"][0]["audio_samples"]
        assert len(samples_meta) == 1
        fname = samples_meta[0]["filename"]
        sid = samples_meta[0]["id"]

        # Playback endpoint serves WAV
        wav_res = client.get(f"/api/profile/samples/ayush1/{fname}")
        assert wav_res.status_code == 200
        assert wav_res.headers["content-type"] == "audio/wav"

        # Step 4: Live WS segment with 440 Hz tone matches Method B and shows BOTH scores.
        with client.websocket_connect("/ws/listen") as ws:
            ws.receive_json()
            ws.send_bytes(_encode_packet(1, 100.0, _tone(440.0, 0.5)))
            ws.send_bytes(_encode_packet(2, 600.0, np.zeros(8000, dtype=np.float32)))
            msgs = [ws.receive_json(), ws.receive_json(), ws.receive_json()]
            t_msg = next(m for m in msgs if m["type"] == "transcript")
            assert t_msg["why"]["audio_available"] is True
            assert t_msg["why"]["audio_score"] >= 0.8
            assert t_msg["why"]["audio_matched"] is True
            assert "text_score" in t_msg["why"]
            assert t_msg["why"]["audio_experimental"] is True

        # Delete sample and alias cleanly
        del_s = client.delete(f"/api/profile/samples/ayush1/{sid}")
        assert del_s.status_code == 200
        assert del_s.json()["names"][0]["audio_samples"] == []

        del_a = client.request(
            "DELETE",
            "/api/profile/aliases",
            json={"name_id": "ayush1", "alias": "I use"},
        )
        assert del_a.status_code == 200
        assert "I use" not in del_a.json()["names"][0]["aliases"]


def test_eval_harness_reports_text_audio_and_combined(tmp_path: Path) -> None:
    cfg = AppConfig(
        audio=AudioConfig(sample_rate=16000, chunk_duration_ms=500, ring_buffer_seconds=5.0),
        vad=VadConfig(min_speech_ms=96, min_silence_ms=100, speech_pad_ms=0),
    )
    store = ProfileStore(data_dir=tmp_path / "profiles")
    profile = store.save(
        UserProfile(
            profile_id="default",
            names=[RegisteredName(id="ayush1", canonical="Ayush", aliases=[])],
            sensitivity=0.65,
        )
    )
    matcher_b = AudioEnrollmentMatcher(cfg.audio_matching, embedder=_FakeEmbedder())
    enroll_wav = store.samples_dir_for("default", "ayush1") / "sample_1.wav"
    save_pcm16_wav(enroll_wav, _tone(440.0, 0.6), 16000)
    matcher_b.precompute_sample(enroll_wav)
    profile.names[0].audio_samples.append(
        RegisteredName.model_fields["audio_samples"].annotation.__args__[0](
            id="s1", filename="sample_1.wav", duration_ms=600.0
        )
    )
    profile = store.save(profile)

    eval_dir = tmp_path / "eval_clips"
    save_pcm16_wav(eval_dir / "positive" / "call_1.wav", _tone(440.0, 0.6), 16000)
    save_pcm16_wav(eval_dir / "negative" / "bg_1.wav", _tone(2400.0, 1.0), 16000)

    clips = discover_eval_clips(eval_dir)
    assert len(clips) == 2

    triage = TriageEngine()
    analyzed = analyze_clips(
        clips=clips,
        profile=profile,
        store=store,
        config=cfg,
        stt=_KeywordFakeStt(),
        audio_matcher=matcher_b,
        vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=_FakeEnergyVadScorer()),
    )
    outcomes = evaluate_clips(
        clips=clips,
        profile=profile,
        store=store,
        config=cfg,
        stt=_KeywordFakeStt(),
        audio_matcher=matcher_b,
        triage_engine=triage,
        vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=_FakeEnergyVadScorer()),
    )
    metrics = [
        compute_mode_metrics(m, outcomes[m])
        for m in ("text_only", "audio_only", "combined", "triage")
    ]
    by_mode = {m.mode: m for m in metrics}
    assert by_mode["audio_only"].recall == 1.0
    assert by_mode["audio_only"].false_alerts == 0
    assert by_mode["text_only"].recall == 0.0
    assert "triage" in by_mode

    sweep = sweep_triage_sensitivity(
        analyzed=analyzed,
        profile=profile,
        config=cfg,
        triage_engine=triage,
        has_audio_samples=True,
    )
    assert len(sweep) >= 5
    curve_path = save_sweep_csv(sweep, tmp_path / "curve.csv")
    assert curve_path.exists()
    assert "false_alerts_per_hour" in curve_path.read_text(encoding="utf-8")

    csv_path = save_results_csv(metrics, tmp_path / "results.csv")
    assert csv_path.exists()
    content = csv_path.read_text(encoding="utf-8")
    assert "text_only" in content
    assert "audio_only" in content
    assert "combined" in content
    assert "triage" in content
