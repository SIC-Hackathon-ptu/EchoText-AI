"""Inference orchestrator and shared response builders for EchoText AI."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np

from backend.audio.debug_wav import save_debug_wav
from backend.audio.sound_events import CriticalSoundResult, SoundEventDetector
from backend.audio.stt import SttEngine
from backend.audio.vad import SpeechSegment
from backend.config import AppConfig
from backend.detection.name_audio import (
    AudioEnrollmentMatcher,
    AudioMatchResult,
    audio_sensitivity_to_threshold,
)
from backend.detection.name_text import (
    build_stt_hints,
    match_transcript,
    sensitivity_to_threshold,
    transliterate_to_latin,
)
from backend.detection.repetition import RepetitionResult
from backend.pipeline.session import SessionContext
from backend.profile.store import ProfileStore, UserProfile
from backend.triage.engine import TriageEngine, TriageSignals
from backend.triage.event_log import EventLogStore, EventRecord

logger = logging.getLogger("attention_router")


def build_profile_response(
    profile: UserProfile,
    app_cfg: AppConfig,
    triage_engine: TriageEngine,
) -> dict[str, object]:
    """Serialize profile with Latin transliteration previews and active thresholds."""
    data = profile.model_dump()
    for entry in data["names"]:
        variants = [entry["canonical"], *entry.get("aliases", [])]
        entry["transliterations"] = {
            v: transliterate_to_latin(v) for v in variants if v
        }
    data["match_threshold"] = sensitivity_to_threshold(
        profile.sensitivity, app_cfg.name_matching
    )
    data["audio_match_threshold"] = audio_sensitivity_to_threshold(
        profile.sensitivity, app_cfg.audio_matching
    )
    high_t, med_t = triage_engine.thresholds_for_sensitivity(profile.sensitivity)
    data["triage_thresholds"] = {"high": high_t, "medium": med_t}
    floor_reached, floor_warning = triage_engine.is_at_feedback_floor(
        profile.sensitivity, profile.triage_weights
    )
    data["feedback_floor_reached"] = floor_reached
    data["feedback_floor_warning"] = floor_warning
    return data


def build_status_payload(app_state: Any) -> dict[str, object]:
    """Build `/api/health` and WebSocket `status` payload from application state."""
    app_cfg: AppConfig = app_state.config
    stt: SttEngine = app_state.stt
    yamnet: SoundEventDetector = app_state.sound_detector
    matcher_b: AudioEnrollmentMatcher = app_state.audio_matcher
    triage: TriageEngine = app_state.triage

    vad_ready = bool(getattr(app_state, "vad_ready", False))
    stt_ready = bool(stt.is_ready)
    error = getattr(app_state, "vad_error", None) or stt.load_error
    profile: UserProfile = app_state.active_profile
    enrolled_count = sum(len(n.audio_samples) for n in profile.names)
    high_t, med_t = triage.thresholds_for_sensitivity(profile.sensitivity)
    return {
        "status": "ok" if (vad_ready and stt_ready) else "degraded",
        "vad_ready": vad_ready,
        "stt_ready": stt_ready,
        "sound_events_enabled": app_cfg.sound_events.enabled,
        "sound_events_ready": bool(yamnet.is_ready),
        "sound_events_error": yamnet.load_error,
        "model_label": stt.model_label,
        "model_size": getattr(stt, "model_size", app_cfg.stt.model_size),
        "beam_size": app_cfg.stt.beam_size,
        "allowed_languages": app_cfg.stt.allowed_languages,
        "sample_rate": app_cfg.audio.sample_rate,
        "chunk_duration_ms": app_cfg.audio.chunk_duration_ms,
        "active_profile_id": profile.profile_id,
        "registered_names_count": len(profile.names),
        "enrolled_samples_count": enrolled_count,
        "method_b_model": matcher_b.model_label,
        "method_b_ready": matcher_b.is_ready,
        "sensitivity": profile.sensitivity,
        "triage_thresholds": {"high": high_t, "medium": med_t},
        "language_mode": profile.language_mode,
        "debug_save_audio": app_cfg.debug.save_audio,
        "debug_audio_dir": app_cfg.debug.audio_dir,
        "error": error,
    }


class InferenceOrchestrator:
    """Coordinates STT, Method A/B matching, YAMNet, loudness, repetition, and triage."""

    def __init__(
        self,
        *,
        config: AppConfig,
        stt: SttEngine,
        profile_store: ProfileStore,
        audio_matcher: AudioEnrollmentMatcher,
        triage_engine: TriageEngine,
        event_log: EventLogStore,
        sound_detector: SoundEventDetector,
        stt_lock: asyncio.Lock,
        audio_lock: asyncio.Lock,
        sound_lock: asyncio.Lock,
    ) -> None:
        self._config = config
        self._stt = stt
        self._store = profile_store
        self._matcher_b = audio_matcher
        self._triage = triage_engine
        self._events_store = event_log
        self._yamnet = sound_detector
        self._stt_lock = stt_lock
        self._audio_lock = audio_lock
        self._sound_lock = sound_lock

    async def detect_critical_sound(
        self, audio: np.ndarray, sample_rate: int
    ) -> tuple[CriticalSoundResult, float]:
        """Run YAMNet critical sound detection under the sound lock."""
        if not self._config.sound_events.enabled:
            return CriticalSoundResult(False, None, None, 0.0, 0.0, {}), 0.0
        t0 = time.perf_counter()
        try:
            async with self._sound_lock:
                res = await asyncio.to_thread(self._yamnet.detect, audio, sample_rate)
            return res, round((time.perf_counter() - t0) * 1000.0, 2)
        except Exception as exc:  # noqa: BLE001
            logger.warning("YAMNet sound event detection failed: %s", exc)
            return CriticalSoundResult(False, None, None, 0.0, 0.0, {}), 0.0

    async def process_speech_segment(
        self,
        session: SessionContext,
        segment: SpeechSegment,
        profile: UserProfile,
    ) -> dict[str, object] | None:
        """Process a finalized VAD speech segment and return an outgoing WS payload."""
        sample_count = int(segment.audio.size)
        rms = float(np.sqrt(np.mean(np.square(segment.audio)))) if sample_count > 0 else 0.0
        peak = float(np.max(np.abs(segment.audio))) if sample_count > 0 else 0.0
        logger.info(
            "Segment -> Pipeline: sample_rate=%d Hz samples=%d duration=%.1f ms rms=%.4f peak=%.4f chunk_seq=%d",
            segment.sample_rate,
            sample_count,
            segment.speech_duration_ms,
            rms,
            peak,
            segment.trigger_chunk_seq,
        )

        debug_wav_path: str | None = None
        if self._config.debug.save_audio:
            saved_path = save_debug_wav(
                audio=segment.audio,
                sample_rate=segment.sample_rate,
                output_dir=self._config.debug.audio_dir,
                chunk_seq=segment.trigger_chunk_seq,
            )
            debug_wav_path = str(saved_path)

        return await self.process_audio_event(
            session=session,
            profile=profile,
            audio=segment.audio,
            sample_rate=segment.sample_rate,
            speech_duration_ms=segment.speech_duration_ms,
            trigger_chunk_seq=segment.trigger_chunk_seq,
            trigger_server_recv_ms=segment.trigger_server_recv_ms,
            vad_hangover_ms=segment.vad_hangover_ms,
            ended_reason=segment.ended_reason,
            run_stt=True,
            debug_wav_path=debug_wav_path,
        )

    async def process_nonspeech_sound(
        self,
        session: SessionContext,
        audio: np.ndarray,
        *,
        sample_rate: int,
        chunk_seq: int,
        server_recv_ms: float,
        profile: UserProfile,
    ) -> dict[str, object] | None:
        """Process a loud non-speech window via YAMNet and triage."""
        duration_ms = round((audio.size / float(sample_rate)) * 1000.0, 2)
        return await self.process_audio_event(
            session=session,
            profile=profile,
            audio=audio,
            sample_rate=sample_rate,
            speech_duration_ms=duration_ms,
            trigger_chunk_seq=chunk_seq,
            trigger_server_recv_ms=server_recv_ms,
            vad_hangover_ms=0.0,
            ended_reason="sound_event",
            run_stt=False,
        )

    async def process_audio_event(
        self,
        *,
        session: SessionContext,
        profile: UserProfile,
        audio: np.ndarray,
        sample_rate: int,
        speech_duration_ms: float,
        trigger_chunk_seq: int,
        trigger_server_recv_ms: float,
        vad_hangover_ms: float,
        ended_reason: str,
        run_stt: bool,
        debug_wav_path: str | None = None,
    ) -> dict[str, object] | None:
        """Run inference pipeline over an audio window and return WS payload or None."""
        sample_count = int(audio.size)
        loudness_res = session.loudness_monitor.evaluate_segment(audio)
        peak = float(np.max(np.abs(audio))) if sample_count > 0 else 0.0

        heard_text = ""
        language: str | None = None
        lang_prob = 0.0
        raw_lang: str | None = None
        raw_lang_prob = 0.0
        restricted_probs: dict[str, float] = {}
        language_mode = profile.language_mode
        used_hotwords = False
        used_prompt = False
        stt_ms = 0.0

        if run_stt:
            if not self._stt.is_ready:
                return {
                    "type": "error",
                    "message": self._stt.load_error or "Speech-to-text model is not ready.",
                }
            initial_prompt, hotwords = build_stt_hints(profile.names)
            async with self._stt_lock:
                stt_res = await asyncio.to_thread(
                    self._stt.transcribe,
                    audio,
                    sample_rate,
                    profile.language_mode,
                    initial_prompt,
                    hotwords,
                )
            heard_text = stt_res.text
            language = stt_res.language
            lang_prob = stt_res.language_probability
            raw_lang = stt_res.raw_language
            raw_lang_prob = stt_res.raw_language_probability
            restricted_probs = stt_res.restricted_language_probs
            used_hotwords = stt_res.used_hotwords
            used_prompt = stt_res.used_initial_prompt
            stt_ms = stt_res.stt_ms

        audio_matches: list[AudioMatchResult] = []
        audio_match_ms = 0.0
        if (
            run_stt
            and self._config.audio_matching.enabled
            and self._matcher_b.has_any_samples(profile)
        ):
            try:
                async with self._audio_lock:
                    audio_matches, audio_match_ms = await asyncio.to_thread(
                        self._matcher_b.match_segment,
                        audio,
                        sample_rate,
                        profile,
                        self._store,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Method B audio matching skipped due to error: %s", exc)

        sound_res, yamnet_ms = await self.detect_critical_sound(audio, sample_rate)

        passed_audio = [m for m in audio_matches if m.passed_threshold]
        if run_stt and not heard_text.strip() and not passed_audio and not sound_res.detected:
            return None
        if not run_stt and not sound_res.detected:
            return None

        matches = match_transcript(
            transcript=heard_text,
            registered_names=profile.names,
            sensitivity=profile.sensitivity,
            config=self._config.name_matching,
        )
        passed_text = [m for m in matches if m.passed_threshold]
        best_text = matches[0] if matches else None
        best_audio = audio_matches[0] if audio_matches else None
        text_threshold = sensitivity_to_threshold(
            profile.sensitivity, self._config.name_matching
        )
        audio_threshold = audio_sensitivity_to_threshold(
            profile.sensitivity, self._config.audio_matching
        )

        matched_name = (
            passed_text[0].canonical_name
            if passed_text
            else (
                best_text.canonical_name
                if best_text
                else (best_audio.canonical_name if best_audio else None)
            )
        )
        matched_name_id = (
            passed_text[0].name_id
            if passed_text
            else (
                best_text.name_id
                if best_text
                else (best_audio.name_id if best_audio else None)
            )
        )

        rep_res: RepetitionResult = session.rep_tracker.check_and_record(
            name_key=matched_name_id,
            canonical_name=matched_name,
            text_score=best_text.score if best_text else 0.0,
            text_match_type=best_text.match_type if best_text else "none",
            text_threshold=text_threshold,
            heard_fragment=best_text.heard_fragment if best_text else "",
            audio_score=best_audio.score if best_audio else None,
            audio_passed=len(passed_audio) > 0,
        )

        signals = TriageSignals(
            text_score=best_text.score if best_text else 0.0,
            text_match_type=best_text.match_type if best_text else "none",
            text_passed=len(passed_text) > 0,
            matched_name=matched_name,
            audio_score=best_audio.score if best_audio else None,
            audio_passed=len(passed_audio) > 0,
            repetition_detected=rep_res.detected,
            repetition_strong_prior=rep_res.strong_prior,
            raised_voice=loudness_res.raised_voice,
            critical_sound_score=sound_res.calibrated_score if sound_res.detected else 0.0,
            critical_sound_label=sound_res.label,
        )
        decision = self._triage.evaluate(
            signals=signals,
            sensitivity=profile.sensitivity,
            multipliers=profile.triage_weights,
        )

        is_match = decision.level in {"HIGH", "MEDIUM"}
        matched_names = list(
            dict.fromkeys(
                [m.canonical_name for m in passed_text]
                + [m.canonical_name for m in passed_audio]
            )
        )

        reasons: list[str] = []
        if best_text is not None:
            reasons.append(best_text.reason)
        if best_audio is not None:
            reasons.append(
                f'Method B (Experimental): "{best_audio.canonical_name}" '
                f'({round(best_audio.score * 100)}% vs {round(audio_threshold * 100)}% threshold)'
            )
        if rep_res.detected:
            reasons.append(
                f'Repetition: "{matched_name}" heard x{rep_res.count_in_window} '
                f'({rep_res.seconds_since_last:.1f}s apart)'
            )
        if loudness_res.raised_voice:
            reasons.append(
                f"Raised voice: +{loudness_res.db_above_baseline:.1f} dB above ambient baseline ({loudness_res.ratio:.1f}x)"
            )
        elif loudness_res.baseline_warning:
            reasons.append(loudness_res.baseline_warning)
        if sound_res.detected:
            reasons.append(
                f"YAMNet critical sound: {sound_res.label} ({sound_res.yamnet_class}, "
                f"raw {round(sound_res.raw_score * 100)}%)"
            )
        if decision.cap_reason:
            reasons.append(decision.cap_reason)
        if not profile.names and not sound_res.detected:
            reasons.append("No names registered in Profile yet.")
        elif not reasons:
            reasons.append("No registered names or critical sounds matched.")

        conf_pct = round(decision.confidence * 100)
        subject = (
            f"{matched_name} x{rep_res.count_in_window}"
            if (matched_name and rep_res.detected)
            else (
                matched_name
                or (
                    f"{sound_res.label} ({sound_res.yamnet_class})"
                    if sound_res.detected
                    else "Speech"
                )
            )
        )
        if decision.level == "HIGH":
            headline = f'HIGH alert: {subject} ({conf_pct}%)'
        elif decision.level == "MEDIUM":
            headline = f'MEDIUM alert: {subject} ({conf_pct}%)'
        else:
            headline = f"LOW (logged only, {conf_pct}%)"

        event_id = uuid.uuid4().hex[:12]
        timestamp = datetime.now(timezone.utc).isoformat()

        why_card = {
            "is_match": is_match,
            "level": decision.level,
            "confidence": decision.confidence,
            "text_matched": len(passed_text) > 0,
            "audio_matched": len(passed_audio) > 0,
            "repetition_detected": rep_res.detected,
            "repetition_count": rep_res.count_in_window,
            "raised_voice": loudness_res.raised_voice,
            "loudness_ratio": loudness_res.ratio,
            "loudness_db": loudness_res.db_above_baseline,
            "baseline_reliable": loudness_res.baseline_reliable,
            "baseline_warning": loudness_res.baseline_warning,
            "ambient_seconds": loudness_res.ambient_seconds,
            "critical_sound_detected": sound_res.detected,
            "critical_sound_label": sound_res.label,
            "critical_sound_class": sound_res.yamnet_class,
            "critical_sound_score": sound_res.calibrated_score,
            "headline": headline,
            "heard_text": heard_text or (f"[{sound_res.yamnet_class}]" if sound_res.detected else ""),
            "matched_names": matched_names,
            "best_name": matched_name,
            "best_name_id": matched_name_id,
            "best_fragment": best_text.heard_fragment if best_text else heard_text,
            "best_score": best_text.score if best_text else 0.0,
            "text_score": best_text.score if best_text else 0.0,
            "text_match_type": best_text.match_type if best_text else "none",
            "threshold_used": text_threshold,
            "audio_available": self._matcher_b.has_any_samples(profile),
            "audio_score": best_audio.score if best_audio else None,
            "audio_raw_cosine": best_audio.raw_cosine if best_audio else None,
            "audio_name": best_audio.canonical_name if best_audio else None,
            "audio_threshold": audio_threshold,
            "audio_experimental": True,
            "reasons": reasons,
            "alert_styles": profile.alert_styles.model_dump()
            if decision.level in {"HIGH", "MEDIUM"}
            else None,
        }

        event_record = EventRecord(
            id=event_id,
            timestamp=timestamp,
            level=decision.level,
            confidence=decision.confidence,
            matched_name=matched_name or (sound_res.label if sound_res.detected else None),
            heard_text=why_card["heard_text"],
            language=language,
            text_score=best_text.score if best_text else 0.0,
            text_match_type=best_text.match_type if best_text else "none",
            audio_score=best_audio.score if best_audio else None,
            critical_sound_label=sound_res.label,
            critical_sound_score=sound_res.calibrated_score,
            repetition_detected=rep_res.detected,
            raised_voice=loudness_res.raised_voice,
            capped_by_rule=decision.capped_by_rule,
            contributing_keys=[c.key for c in decision.breakdown],
            breakdown=[c.to_dict() for c in decision.breakdown],
            reasons=reasons,
        )
        self._events_store.append(event_record)

        server_emit_ms = time.perf_counter() * 1000.0
        server_total_ms = round(max(0.0, server_emit_ms - trigger_server_recv_ms), 2)

        return {
            "type": "transcript",
            "id": event_id,
            "timestamp": timestamp,
            "text": why_card["heard_text"],
            "language": language,
            "language_probability": round(lang_prob, 3),
            "raw_language": raw_lang,
            "raw_language_probability": round(raw_lang_prob, 3),
            "restricted_language_probs": restricted_probs,
            "language_mode": language_mode,
            "model_label": self._stt.model_label,
            "used_hotwords": used_hotwords,
            "used_initial_prompt": used_prompt,
            "speech_duration_ms": speech_duration_ms,
            "audio_stats": {
                "sample_rate": sample_rate,
                "sample_count": sample_count,
                "rms": loudness_res.segment_rms,
                "baseline_rms": loudness_res.baseline_rms,
                "ambient_seconds": loudness_res.ambient_seconds,
                "baseline_reliable": loudness_res.baseline_reliable,
                "loudness_ratio": loudness_res.ratio,
                "db_above_baseline": loudness_res.db_above_baseline,
                "peak": round(peak, 4),
                "debug_wav_path": debug_wav_path,
            },
            "trigger_chunk_seq": trigger_chunk_seq,
            "ended_reason": ended_reason,
            "matches": [m.to_dict() for m in matches],
            "audio_matches": [m.to_dict() for m in audio_matches],
            "triage": decision.to_dict(),
            "why": why_card,
            "feedback": None,
            "latency": {
                "stt_ms": stt_ms,
                "audio_match_ms": audio_match_ms,
                "yamnet_ms": yamnet_ms,
                "vad_hangover_ms": vad_hangover_ms,
                "server_total_ms": server_total_ms,
            },
        }
