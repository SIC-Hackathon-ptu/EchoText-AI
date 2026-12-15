"""Unit tests for common-word alias cap, feedback floor, alert load stats, and Phase 4 signals."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.audio.loudness import RoomLoudnessMonitor
from backend.audio.sound_events import CriticalSoundResult, YamnetCriticalSoundDetector
from backend.audio.stt import TranscriptResult
from backend.audio.vad import StreamingVad
from backend.config import (
    AppConfig,
    AudioConfig,
    LoudnessConfig,
    RepetitionConfig,
    SoundEventsConfig,
    VadConfig,
)
from backend.detection.name_text import is_common_phrase_alias, match_transcript
from backend.detection.repetition import RepetitionTracker
from backend.main import PACKET_HEADER, create_app
from backend.profile.store import ProfileStore, RegisteredName, UserProfile
from backend.triage.engine import TriageEngine, TriageSignals, WeightMultipliers
from backend.triage.event_log import EventLogStore


class _FakeEnergyVadScorer:
    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame))))
        return 0.9 if rms >= 0.05 else 0.05

    def reset(self) -> None:
        pass


class _SequenceStt:
    is_ready = True
    load_error = None
    model_label = "fake:base"
    model_size = "base"

    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language_mode: str = "auto_restricted",
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> TranscriptResult:
        txt = self._texts.pop(0) if self._texts else ""
        return TranscriptResult(
            text=txt,
            language="en",
            language_probability=0.95,
            stt_ms=8.0,
        )


class _FakeSoundDetector:
    is_ready = True
    load_error = None

    def __init__(self, result: CriticalSoundResult) -> None:
        self._result = result

    def detect(self, audio: np.ndarray, sample_rate: int = 16000) -> CriticalSoundResult:
        return self._result


def _encode_packet(chunk_seq: int, client_sent_ms: float, samples: np.ndarray) -> bytes:
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    return PACKET_HEADER.pack(chunk_seq, client_sent_ms) + pcm16.tobytes()


def test_common_word_alias_cannot_reach_high_without_supporting_signal() -> None:
    assert is_common_phrase_alias("I use") is True
    assert is_common_phrase_alias("Preet") is False

    names = [RegisteredName(canonical="Ayush", aliases=["I use", "Ayu"])]
    matches = match_transcript("I use my laptop", names, sensitivity=0.65)
    assert matches
    assert matches[0].match_type == "alias_fuzzy"

    engine = TriageEngine()
    solo_decision = engine.evaluate(
        TriageSignals(
            text_score=matches[0].score,
            text_match_type=matches[0].match_type,
            text_passed=matches[0].passed_threshold,
            matched_name="Ayush",
        ),
        sensitivity=0.80,
    )
    assert solo_decision.level != "HIGH"
    assert solo_decision.level == "MEDIUM"

    # Real proper-noun nickname ("Ayu") still reaches HIGH on its own.
    proper_matches = match_transcript("Hey Ayu", names, sensitivity=0.65)
    assert proper_matches[0].match_type == "alias"
    proper_decision = engine.evaluate(
        TriageSignals(
            text_score=proper_matches[0].score,
            text_match_type=proper_matches[0].match_type,
            text_passed=proper_matches[0].passed_threshold,
            matched_name="Ayush",
        ),
        sensitivity=0.65,
    )
    assert proper_decision.level == "HIGH"

    # Common-word alias + repetition within ~5s reaches HIGH.
    with_rep = engine.evaluate(
        TriageSignals(
            text_score=matches[0].score,
            text_match_type=matches[0].match_type,
            text_passed=matches[0].passed_threshold,
            matched_name="Ayush",
            repetition_detected=True,
        ),
        sensitivity=0.65,
    )
    assert with_rep.level == "HIGH"


def test_not_me_feedback_respects_floor_and_emits_warning() -> None:
    engine = TriageEngine()
    sens = 0.20
    mult = WeightMultipliers(text_fuzzy=0.40)

    floor_seen = False
    warning_seen = None
    for _ in range(10):
        sens, mult, _, floor_reached, floor_warning = engine.apply_feedback(
            "not_me", sens, mult, ["text_fuzzy"]
        )
        if floor_reached:
            floor_seen = True
            warning_seen = floor_warning

    assert sens == engine.config.feedback.min_sensitivity
    assert mult.text_fuzzy == engine.config.feedback.min_weight_multiplier
    assert floor_seen is True
    assert warning_seen is not None and "floor reached" in warning_seen.lower()


def test_repetition_tracker_5s_window() -> None:
    now = [100.0]
    tracker = RepetitionTracker(
        config=RepetitionConfig(window_seconds=5.0, min_text_score=0.5),
        clock=lambda: now[0],
    )

    r1 = tracker.check_and_record("n1", "Gurpreet", text_score=0.75)
    assert r1.detected is False
    assert r1.count_in_window == 1

    now[0] = 103.2
    r2 = tracker.check_and_record("n1", "Gurpreet", text_score=0.75)
    assert r2.detected is True
    assert r2.count_in_window == 2
    assert r2.seconds_since_last == 3.2

    now[0] = 110.0  # > 5 s later -> window expired
    r3 = tracker.check_and_record("n1", "Gurpreet", text_score=0.75)
    assert r3.detected is False
    assert r3.count_in_window == 1


def test_room_loudness_monitor_rolling_baseline_and_raised_voice() -> None:
    monitor = RoomLoudnessMonitor(
        LoudnessConfig(
            window_chunks=20,
            baseline_percentile=40.0,
            raised_voice_db=8.0,
            min_baseline_rms=0.006,
            min_segment_rms=0.025,
        )
    )
    # 10 ambient room chunks around RMS 0.015
    for _ in range(10):
        monitor.observe_chunk(np.full(8000, 0.015, dtype=np.float32))

    normal = monitor.evaluate_segment(np.full(8000, 0.02, dtype=np.float32))
    assert normal.raised_voice is False

    shout = monitor.evaluate_segment(np.full(8000, 0.08, dtype=np.float32))
    assert shout.raised_voice is True
    assert shout.ratio >= 2.2
    assert shout.db_above_baseline > 6.0


def test_real_yamnet_tflite_loads_and_scores_offline() -> None:
    detector = YamnetCriticalSoundDetector(SoundEventsConfig(model_dir="data/models/yamnet"))
    detector.load()
    assert detector.is_ready, detector.load_error
    res = detector.detect(np.zeros(16000, dtype=np.float32), sample_rate=16000)
    assert res.detected is False
    assert set(res.category_scores.keys()) == {"alarm", "siren", "shout_yell", "door_knock"}


def test_websocket_phase4_signals_and_alert_load_stats(tmp_path: Path) -> None:
    cfg = AppConfig(
        audio=AudioConfig(sample_rate=16000, chunk_duration_ms=500, ring_buffer_seconds=5.0),
        vad=VadConfig(min_speech_ms=96, min_silence_ms=100, speech_pad_ms=0),
        sound_events=SoundEventsConfig(enabled=True, non_speech_rms_trigger=0.03),
    )
    store = ProfileStore(data_dir=tmp_path / "profiles")
    store.save(
        UserProfile(
            profile_id="default",
            names=[RegisteredName(id="ayush1", canonical="Ayush", aliases=["I use"])],
            sensitivity=0.65,
        )
    )
    event_log = EventLogStore(log_path=tmp_path / "events.jsonl")
    fake_yamnet = _FakeSoundDetector(
        CriticalSoundResult(
            detected=True,
            label="door_knock",
            yamnet_class="Knock",
            raw_score=0.45,
            calibrated_score=0.85,
            category_scores={"alarm": 0.01, "siren": 0.0, "shout_yell": 0.02, "door_knock": 0.45},
        )
    )
    app = create_app(
        config=cfg,
        stt_engine=_SequenceStt(["I use my laptop", "I use my laptop"]),
        vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=_FakeEnergyVadScorer()),
        profile_store=store,
        event_log=event_log,
        sound_detector=fake_yamnet,
    )

    with TestClient(app) as client:
        with client.websocket_connect("/ws/listen") as ws:
            ws.receive_json()
            # Establish ambient room baseline (~0.015 RMS) over 4 chunks before raised-voice call
            for seq_bg in range(1, 5):
                ws.send_bytes(_encode_packet(seq_bg, seq_bg * 500.0, np.full(8000, 0.015, dtype=np.float32)))

            # Two repeated loud utterances within 5 s + critical sound -> breakdown includes Phase 4 signals
            for seq_base in (5, 7):
                ws.send_bytes(_encode_packet(seq_base, seq_base * 500.0, np.full(8000, 0.25, dtype=np.float32)))
                ws.send_bytes(_encode_packet(seq_base + 1, (seq_base + 1) * 500.0, np.zeros(8000, dtype=np.float32)))
                msgs = [ws.receive_json(), ws.receive_json(), ws.receive_json()]
                t_msg = next(m for m in msgs if m["type"] == "transcript")

            # Second utterance should have repetition + critical_sound + raised_voice in breakdown
            keys = {c["key"] for c in t_msg["triage"]["breakdown"]}
            assert "repetition" in keys
            assert "critical_sound" in keys
            assert "raised_voice" in keys
            assert t_msg["triage"]["level"] == "HIGH"

            # Mark first event as false alarm -> alert load stats track it + alerts/hr
            ev_list = client.get("/api/events").json()
            assert ev_list["stats"]["alerts_count"] == 2
            assert ev_list["stats"]["listening_seconds"] == 4.0
            assert ev_list["stats"]["alerts_per_hour"] > 0

            first_id = ev_list["events"][0]["id"]
            fb = client.post(f"/api/events/{first_id}/feedback", json={"feedback": "not_me"}).json()
            assert fb["stats"]["false_alarm_count"] == 1
