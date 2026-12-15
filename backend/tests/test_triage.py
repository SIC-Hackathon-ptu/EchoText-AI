"""Unit tests for Phase 3 triage engine, feedback nudging, event log, and CSV export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.audio.stt import TranscriptResult
from backend.audio.vad import StreamingVad
from backend.config import AppConfig, AudioConfig, VadConfig
from backend.detection.name_text import match_transcript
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


class _FixedTextStt:
    is_ready = True
    load_error = None
    model_label = "fake:base"
    model_size = "base"

    def __init__(self, text: str) -> None:
        self.text = text

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language_mode: str = "auto_restricted",
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> TranscriptResult:
        return TranscriptResult(
            text=self.text,
            language="en",
            language_probability=0.95,
            stt_ms=10.0,
        )


def _encode_packet(chunk_seq: int, client_sent_ms: float, samples: np.ndarray) -> bytes:
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    return PACKET_HEADER.pack(chunk_seq, client_sent_ms) + pcm16.tobytes()


def test_exact_and_alias_matches_reach_high() -> None:
    engine = TriageEngine()
    for mtype in ("exact", "alias", "transliterated"):
        decision = engine.evaluate(
            TriageSignals(
                text_score=1.0,
                text_match_type=mtype,
                text_passed=True,
                matched_name="Ayush",
            ),
            sensitivity=0.65,
        )
        assert decision.level == "HIGH"
        assert decision.capped_by_rule is False
        assert decision.confidence >= decision.high_threshold


def test_solo_fuzzy_or_phonetic_cannot_reach_high_including_i_use_my_laptop() -> None:
    engine = TriageEngine()
    names = [RegisteredName(canonical="Ayush", aliases=[])]

    # Real user regression: "I use my laptop" matches "I use" phonetically (0.90)
    matches = match_transcript("I use my laptop", names, sensitivity=0.65)
    assert matches
    top = matches[0]
    assert top.match_type == "phonetic"

    decision = engine.evaluate(
        TriageSignals(
            text_score=top.score,
            text_match_type=top.match_type,
            text_passed=top.passed_threshold,
            matched_name="Ayush",
        ),
        sensitivity=0.65,
    )
    assert decision.level != "HIGH"
    assert decision.level == "MEDIUM"

    # Even if fuzzy/phonetic weight were boosted above high_threshold, rule still caps at MEDIUM.
    boosted = engine.evaluate(
        TriageSignals(
            text_score=1.0,
            text_match_type="phonetic",
            text_passed=True,
            matched_name="Ayush",
        ),
        sensitivity=0.95,
        multipliers=WeightMultipliers(text_fuzzy=1.35),
    )
    assert boosted.level == "MEDIUM"
    assert boosted.capped_by_rule is True


def test_i_used_to_play_cricket_stays_low() -> None:
    engine = TriageEngine()
    names = [RegisteredName(canonical="Ayush", aliases=[])]
    matches = match_transcript("I used to play cricket", names, sensitivity=0.65)
    top = matches[0]
    decision = engine.evaluate(
        TriageSignals(
            text_score=top.score,
            text_match_type=top.match_type,
            text_passed=top.passed_threshold,
            matched_name="Ayush",
        ),
        sensitivity=0.65,
    )
    assert decision.level == "LOW"


def test_combined_evidence_unlocks_high_for_phonetic_match() -> None:
    engine = TriageEngine()
    base_sig = dict(
        text_score=0.90,
        text_match_type="phonetic",
        text_passed=True,
        matched_name="Ayush",
    )

    # 1. Text phonetic + Method B audio match
    d_audio = engine.evaluate(
        TriageSignals(**base_sig, audio_score=0.78, audio_passed=True),
        sensitivity=0.65,
    )
    assert d_audio.level == "HIGH"
    assert d_audio.has_combined_evidence is True

    # 2. Text phonetic + repetition within ~5 s
    d_rep = engine.evaluate(
        TriageSignals(**base_sig, repetition_detected=True),
        sensitivity=0.65,
    )
    assert d_rep.level == "HIGH"

    # 3. Text phonetic + raised voice
    d_loud = engine.evaluate(
        TriageSignals(**base_sig, raised_voice=True),
        sensitivity=0.65,
    )
    assert d_loud.level == "HIGH"


def test_not_me_feedback_nudges_i_use_my_laptop_to_low() -> None:
    engine = TriageEngine()
    names = [RegisteredName(canonical="Ayush", aliases=[])]
    top = match_transcript("I use my laptop", names, sensitivity=0.65)[0]
    sig = TriageSignals(
        text_score=top.score,
        text_match_type=top.match_type,
        text_passed=top.passed_threshold,
        matched_name="Ayush",
    )

    sens = 0.65
    mult = WeightMultipliers()
    d0 = engine.evaluate(sig, sensitivity=sens, multipliers=mult)
    assert d0.level == "MEDIUM"

    # Two "Not me" taps nudge sensitivity and text_fuzzy weight down into LOW.
    for _ in range(2):
        sens, mult, _, _, _ = engine.apply_feedback("not_me", sens, mult, ["text_fuzzy"])

    d_after = engine.evaluate(sig, sensitivity=sens, multipliers=mult)
    assert d_after.level == "LOW"
    assert mult.text_fuzzy < 1.0
    assert sens < 0.65


def test_websocket_triage_event_log_feedback_and_csv_export(tmp_path: Path) -> None:
    store = ProfileStore(data_dir=tmp_path / "profiles")
    store.save(
        UserProfile(
            profile_id="default",
            names=[RegisteredName(id="ayush1", canonical="Ayush", aliases=[])],
            sensitivity=0.65,
        )
    )
    event_log = EventLogStore(log_path=tmp_path / "events.jsonl")
    app = create_app(
        config=AppConfig(
            audio=AudioConfig(sample_rate=16000, chunk_duration_ms=500, ring_buffer_seconds=5.0),
            vad=VadConfig(min_speech_ms=96, min_silence_ms=100, speech_pad_ms=0),
        ),
        stt_engine=_FixedTextStt("I use my laptop"),
        vad_factory=lambda c: StreamingVad(c.audio, c.vad, scorer=_FakeEnergyVadScorer()),
        profile_store=store,
        event_log=event_log,
    )

    with TestClient(app) as client:
        with client.websocket_connect("/ws/listen") as ws:
            ws.receive_json()
            ws.send_bytes(_encode_packet(1, 100.0, np.full(8000, 0.2, dtype=np.float32)))
            ws.send_bytes(_encode_packet(2, 600.0, np.zeros(8000, dtype=np.float32)))
            msgs = [ws.receive_json(), ws.receive_json(), ws.receive_json()]
            t_msg = next(m for m in msgs if m["type"] == "transcript")

            assert t_msg["triage"]["level"] == "MEDIUM"
            assert t_msg["triage"]["level"] != "HIGH"
            assert len(t_msg["triage"]["breakdown"]) >= 1
            event_id = t_msg["id"]

        # Event appears in /api/events
        ev_res = client.get("/api/events")
        assert ev_res.status_code == 200
        assert ev_res.json()["total"] == 1

        # Submit "Not me" feedback
        fb_res = client.post(
            f"/api/events/{event_id}/feedback",
            json={"feedback": "not_me"},
        )
        assert fb_res.status_code == 200
        fb_data = fb_res.json()
        assert fb_data["event"]["feedback"] == "not_me"
        assert fb_data["profile"]["triage_weights"]["text_fuzzy"] < 1.0
        assert fb_data["profile"]["sensitivity"] < 0.65

        # Export CSV includes event and feedback
        csv_res = client.get("/api/events/export.csv")
        assert csv_res.status_code == 200
        assert "text/csv" in csv_res.headers["content-type"]
        assert "not_me" in csv_res.text
        assert "I use my laptop" in csv_res.text
