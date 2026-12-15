"""Evaluation modes: baseline_speech, text_only, audio_only, combined, triage, ablation & tune/test split."""

from __future__ import annotations

import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from backend.audio.loudness import RoomLoudnessMonitor
from backend.audio.sound_events import CriticalSoundResult, SoundEventDetector
from backend.audio.stt import SttEngine
from backend.audio.vad import StreamingVad
from backend.config import AppConfig
from backend.detection.name_audio import (
    AudioEnrollmentMatcher,
    audio_sensitivity_to_threshold,
)
from backend.detection.name_text import (
    build_stt_hints,
    match_transcript,
    sensitivity_to_threshold,
)
from backend.detection.repetition import RepetitionTracker
from backend.eval.metrics import ClipOutcome, ModeMetrics, SweepPoint, compute_mode_metrics
from backend.profile.store import ProfileStore, UserProfile
from backend.triage.engine import TriageEngine, TriageSignals

EvalMode = Literal["baseline_speech", "text_only", "audio_only", "combined", "triage"]


@dataclass(frozen=True)
class EvalClip:
    """A labeled WAV clip for offline evaluation."""

    path: Path
    is_positive: bool


@dataclass(frozen=True)
class SplitDataset:
    """Tune and held-out test WAV clip sets."""

    tune_clips: list[EvalClip]
    test_clips: list[EvalClip]
    used_flat_fallback: bool


@dataclass(frozen=True)
class SegmentFeatures:
    """Cached per-segment outputs for fast threshold sweeps & signal ablations."""

    transcript: str
    text_score: float
    text_match_type: str
    matched_name: str | None
    audio_score: float | None
    repetition_detected: bool
    repetition_strong_prior: bool
    raised_voice: bool
    critical_sound_score: float
    critical_sound_label: str | None
    text_latency_ms: float
    audio_latency_ms: float
    sound_latency_ms: float


@dataclass(frozen=True)
class AnalyzedClip:
    """Cached analysis of one WAV clip across all its VAD speech segments."""

    clip: EvalClip
    duration_seconds: float
    segments: list[SegmentFeatures]


def load_wav_16k_mono(path: Path) -> tuple[np.ndarray, float]:
    """Load a PCM16 WAV file, resample to 16 kHz mono float32, and return (audio, duration_s)."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        if sw != 2:
            raise ValueError(f"Only 16-bit PCM WAV supported ({path} has sampwidth={sw})")
        frames = wf.readframes(wf.getnframes())

    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)

    duration_s = audio.size / float(sr) if sr > 0 else 0.0
    if sr != 16000 and audio.size > 1:
        target_len = int(round(audio.size * 16000.0 / float(sr)))
        x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)

    return audio, duration_s


def discover_eval_clips(eval_dir: Path) -> list[EvalClip]:
    """Discover positive/ and negative/ WAV clips under `eval_dir`."""
    clips: list[EvalClip] = []
    pos_dir = eval_dir / "positive"
    neg_dir = eval_dir / "negative"
    if pos_dir.exists():
        for p in sorted(pos_dir.rglob("*.wav")):
            clips.append(EvalClip(path=p, is_positive=True))
    if neg_dir.exists():
        for p in sorted(neg_dir.rglob("*.wav")):
            clips.append(EvalClip(path=p, is_positive=False))
    return clips


def discover_split_clips(eval_dir: Path) -> SplitDataset:
    """Discover tune/ and test/ splits, falling back to flat positive/negative as test."""
    tune_dir = eval_dir / "tune"
    test_dir = eval_dir / "test"
    if tune_dir.exists() or test_dir.exists():
        return SplitDataset(
            tune_clips=discover_eval_clips(tune_dir) if tune_dir.exists() else [],
            test_clips=discover_eval_clips(test_dir) if test_dir.exists() else [],
            used_flat_fallback=False,
        )
    return SplitDataset(
        tune_clips=[],
        test_clips=discover_eval_clips(eval_dir),
        used_flat_fallback=True,
    )


def segment_clip_with_loudness(
    audio: np.ndarray,
    config: AppConfig,
    vad_factory=None,
) -> tuple[list[np.ndarray], RoomLoudnessMonitor]:
    """Run StreamingVad over 0.5 s chunks and maintain ambient-only room loudness."""
    vad = vad_factory(config) if vad_factory is not None else StreamingVad(config.audio, config.vad)
    loudness = RoomLoudnessMonitor(config.loudness)
    chunk_samples = int(round(config.audio.sample_rate * config.audio.chunk_duration_ms / 1000.0))
    segments: list[np.ndarray] = []

    seq = 0
    for start in range(0, audio.size, chunk_samples):
        seq += 1
        chunk = audio[start : start + chunk_samples]
        _, segs = vad.process_chunk(
            samples=chunk,
            chunk_seq=seq,
            client_sent_ms=seq * float(config.audio.chunk_duration_ms),
            server_recv_ms=seq * float(config.audio.chunk_duration_ms),
        )
        loudness.observe_chunk(chunk, is_speech=bool(vad.speech_active or segs))
        segments.extend(s.audio for s in segs)

    tail = vad.flush()
    if tail is not None:
        segments.append(tail.audio)

    if not segments and audio.size > 0:
        rms = float(np.sqrt(np.mean(np.square(audio))))
        if rms >= config.vad.min_rms:
            segments.append(audio)
    return segments, loudness


def analyze_clips(
    clips: list[EvalClip],
    profile: UserProfile,
    store: ProfileStore,
    config: AppConfig,
    stt: SttEngine,
    audio_matcher: AudioEnrollmentMatcher,
    sound_detector: SoundEventDetector | None = None,
    vad_factory=None,
) -> list[AnalyzedClip]:
    """Run VAD, loudness, STT, Method A/B, repetition, and YAMNet once per clip."""
    initial_prompt, hotwords = build_stt_hints(profile.names)
    has_audio_samples = audio_matcher.has_any_samples(profile)
    text_thresh = sensitivity_to_threshold(profile.sensitivity, config.name_matching)
    audio_thresh = audio_sensitivity_to_threshold(profile.sensitivity, config.audio_matching)
    analyzed: list[AnalyzedClip] = []

    for clip in clips:
        audio, duration_s = load_wav_16k_mono(clip.path)
        vad_segs, loudness = segment_clip_with_loudness(audio, config, vad_factory=vad_factory)
        clip_clock = [0.0]
        rep_tracker = RepetitionTracker(config.repetition, clock=lambda: clip_clock[0])
        seg_features: list[SegmentFeatures] = []

        for seg in vad_segs:
            clip_clock[0] += max(0.5, seg.size / 16000.0)
            loud_res = loudness.evaluate_segment(seg)

            t0 = time.perf_counter()
            stt_res = stt.transcribe(
                seg,
                sample_rate=16000,
                language_mode=profile.language_mode,
                initial_prompt=initial_prompt,
                hotwords=hotwords,
            )
            t_matches = match_transcript(
                stt_res.text,
                profile.names,
                profile.sensitivity,
                config=config.name_matching,
            )
            best_t = t_matches[0] if t_matches else None
            text_lat_ms = (time.perf_counter() - t0) * 1000.0

            a_score: float | None = None
            audio_lat_ms = 0.0
            if has_audio_samples:
                t1 = time.perf_counter()
                a_matches, _ = audio_matcher.match_segment(seg, 16000, profile, store)
                a_score = a_matches[0].score if a_matches else 0.0
                audio_lat_ms = (time.perf_counter() - t1) * 1000.0

            sound_res = CriticalSoundResult(False, None, None, 0.0, 0.0, {})
            sound_lat_ms = 0.0
            if sound_detector is not None and config.sound_events.enabled:
                t2 = time.perf_counter()
                sound_res = sound_detector.detect(seg, 16000)
                sound_lat_ms = (time.perf_counter() - t2) * 1000.0

            matched_name_id = best_t.name_id if best_t else None
            matched_name = best_t.canonical_name if best_t else None
            rep_res = rep_tracker.check_and_record(
                name_key=matched_name_id,
                canonical_name=matched_name,
                text_score=best_t.score if best_t else 0.0,
                text_match_type=best_t.match_type if best_t else "none",
                text_threshold=text_thresh,
                heard_fragment=best_t.heard_fragment if best_t else "",
                audio_score=a_score,
                audio_passed=bool(has_audio_samples and (a_score or 0.0) >= audio_thresh),
            )

            seg_features.append(
                SegmentFeatures(
                    transcript=stt_res.text,
                    text_score=best_t.score if best_t else 0.0,
                    text_match_type=best_t.match_type if best_t else "none",
                    matched_name=matched_name,
                    audio_score=a_score,
                    repetition_detected=rep_res.detected,
                    repetition_strong_prior=rep_res.strong_prior,
                    raised_voice=loud_res.raised_voice,
                    critical_sound_score=sound_res.calibrated_score if sound_res.detected else 0.0,
                    critical_sound_label=sound_res.label,
                    text_latency_ms=text_lat_ms,
                    audio_latency_ms=audio_lat_ms,
                    sound_latency_ms=sound_lat_ms,
                )
            )

        analyzed.append(
            AnalyzedClip(clip=clip, duration_seconds=duration_s, segments=seg_features)
        )

    return analyzed


def score_analyzed_clips(
    analyzed: list[AnalyzedClip],
    profile: UserProfile,
    config: AppConfig,
    triage_engine: TriageEngine,
    has_audio_samples: bool,
    sensitivity_override: float | None = None,
) -> dict[EvalMode, list[ClipOutcome]]:
    """Score cached clip features across baseline_speech, text_only, audio_only, combined, and triage."""
    sens = sensitivity_override if sensitivity_override is not None else profile.sensitivity
    results: dict[EvalMode, list[ClipOutcome]] = {
        "baseline_speech": [],
        "text_only": [],
        "audio_only": [],
        "combined": [],
        "triage": [],
    }
    text_thresh = sensitivity_to_threshold(sens, config.name_matching)
    audio_thresh = audio_sensitivity_to_threshold(sens, config.audio_matching)

    for item in analyzed:
        b_hits = 0
        t_scores: list[float] = []
        a_scores: list[float] = []
        c_scores: list[float] = []
        tr_scores: list[float] = []
        tr_alerts = 0

        text_lat_ms = sum(s.text_latency_ms for s in item.segments)
        audio_lat_ms = sum(s.audio_latency_ms for s in item.segments)
        sound_lat_ms = sum(s.sound_latency_ms for s in item.segments)

        for seg in item.segments:
            if seg.transcript.strip():
                b_hits += 1
            t_scores.append(seg.text_score)
            a_val = seg.audio_score or 0.0
            a_scores.append(a_val)

            if has_audio_samples:
                w_t = config.audio_matching.combined_text_weight
                w_a = config.audio_matching.combined_audio_weight
                total_w = max(1e-6, w_t + w_a)
                c_val = (w_t * seg.text_score + w_a * a_val) / total_w
            else:
                c_val = seg.text_score
            c_scores.append(c_val)

            decision = triage_engine.evaluate(
                signals=TriageSignals(
                    text_score=seg.text_score,
                    text_match_type=seg.text_match_type,
                    text_passed=seg.text_score >= text_thresh,
                    matched_name=seg.matched_name,
                    audio_score=seg.audio_score,
                    audio_passed=bool(has_audio_samples and a_val >= audio_thresh),
                    repetition_detected=seg.repetition_detected,
                    repetition_strong_prior=seg.repetition_strong_prior,
                    raised_voice=seg.raised_voice,
                    critical_sound_score=seg.critical_sound_score,
                    critical_sound_label=seg.critical_sound_label,
                ),
                sensitivity=sens,
                multipliers=profile.triage_weights,
            )
            tr_scores.append(decision.confidence)
            if decision.level in {"HIGH", "MEDIUM"}:
                tr_alerts += 1

        t_hits = sum(1 for s in t_scores if s >= text_thresh)
        a_hits = sum(1 for s in a_scores if has_audio_samples and s >= audio_thresh)
        c_thresh = config.audio_matching.combined_threshold if has_audio_samples else text_thresh
        c_hits = sum(1 for s in c_scores if s >= c_thresh)

        is_pos = item.clip.is_positive
        dur = item.duration_seconds
        path_str = str(item.clip.path)

        results["baseline_speech"].append(
            ClipOutcome(path_str, is_pos, dur, b_hits > 0, 0 if is_pos else b_hits, 1.0 if b_hits > 0 else 0.0, text_lat_ms)
        )
        results["text_only"].append(
            ClipOutcome(path_str, is_pos, dur, t_hits > 0, 0 if is_pos else t_hits, max(t_scores, default=0.0), text_lat_ms)
        )
        results["audio_only"].append(
            ClipOutcome(path_str, is_pos, dur, a_hits > 0, 0 if is_pos else a_hits, max(a_scores, default=0.0), audio_lat_ms)
        )
        results["combined"].append(
            ClipOutcome(path_str, is_pos, dur, c_hits > 0, 0 if is_pos else c_hits, max(c_scores, default=0.0), text_lat_ms + audio_lat_ms)
        )
        results["triage"].append(
            ClipOutcome(path_str, is_pos, dur, tr_alerts > 0, 0 if is_pos else tr_alerts, max(tr_scores, default=0.0), text_lat_ms + audio_lat_ms + sound_lat_ms)
        )

    return results


def evaluate_clips(
    clips: list[EvalClip],
    profile: UserProfile,
    store: ProfileStore,
    config: AppConfig,
    stt: SttEngine,
    audio_matcher: AudioEnrollmentMatcher,
    triage_engine: TriageEngine | None = None,
    sound_detector: SoundEventDetector | None = None,
    vad_factory=None,
) -> dict[EvalMode, list[ClipOutcome]]:
    """Run baseline_speech, text_only, audio_only, combined, and triage over `clips`."""
    triage = triage_engine or TriageEngine()
    analyzed = analyze_clips(
        clips=clips,
        profile=profile,
        store=store,
        config=config,
        stt=stt,
        audio_matcher=audio_matcher,
        sound_detector=sound_detector,
        vad_factory=vad_factory,
    )
    return score_analyzed_clips(
        analyzed=analyzed,
        profile=profile,
        config=config,
        triage_engine=triage,
        has_audio_samples=audio_matcher.has_any_samples(profile),
    )


def tune_sensitivity_on_tune_set(
    tune_analyzed: list[AnalyzedClip],
    profile: UserProfile,
    config: AppConfig,
    triage_engine: TriageEngine,
    has_audio_samples: bool,
    candidates: Sequence[float] = (0.20, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95),
) -> tuple[float, list[SweepPoint]]:
    """Select best sensitivity strictly on the tuning set (never touches held-out test)."""
    sweep = sweep_triage_sensitivity(
        analyzed=tune_analyzed,
        profile=profile,
        config=config,
        triage_engine=triage_engine,
        has_audio_samples=has_audio_samples,
        sensitivities=candidates,
    )
    if not tune_analyzed:
        return profile.sensitivity, sweep

    def objective(pt: SweepPoint) -> tuple[float, float]:
        rec = pt.recall if pt.recall is not None else 0.0
        fa = pt.false_alerts_per_hour if pt.false_alerts_per_hour is not None else 0.0
        # Prioritize high recall with mild penalty for excessive false alarms/hr.
        return (rec - 0.01 * fa, -abs(pt.sensitivity - profile.sensitivity))

    best = max(sweep, key=objective)
    return best.sensitivity, sweep


def run_ablation(
    test_analyzed: list[AnalyzedClip],
    profile: UserProfile,
    config: AppConfig,
    triage_engine: TriageEngine,
    has_audio_samples: bool,
    sensitivity: float,
) -> list[ModeMetrics]:
    """Run signal ablation on the held-out test set (with/without each supporting signal)."""
    variants = (
        ("full_triage", True, True, True, True),
        ("no_repetition", False, True, True, True),
        ("no_loudness", True, False, True, True),
        ("no_audio_match", True, True, False, True),
        ("no_sound_events", True, True, True, False),
    )
    text_thresh = sensitivity_to_threshold(sensitivity, config.name_matching)
    audio_thresh = audio_sensitivity_to_threshold(sensitivity, config.audio_matching)
    metrics_out: list[ModeMetrics] = []

    for label, use_rep, use_loud, use_audio, use_sound in variants:
        outcomes: list[ClipOutcome] = []
        for item in test_analyzed:
            alerts = 0
            best_conf = 0.0
            total_lat = 0.0
            for seg in item.segments:
                a_score = seg.audio_score if (use_audio and has_audio_samples) else None
                a_passed = bool(a_score is not None and a_score >= audio_thresh)
                decision = triage_engine.evaluate(
                    signals=TriageSignals(
                        text_score=seg.text_score,
                        text_match_type=seg.text_match_type,
                        text_passed=seg.text_score >= text_thresh,
                        matched_name=seg.matched_name,
                        audio_score=a_score,
                        audio_passed=a_passed,
                        repetition_detected=seg.repetition_detected if use_rep else False,
                        repetition_strong_prior=seg.repetition_strong_prior,
                        raised_voice=seg.raised_voice if use_loud else False,
                        critical_sound_score=seg.critical_sound_score if use_sound else 0.0,
                        critical_sound_label=seg.critical_sound_label if use_sound else None,
                    ),
                    sensitivity=sensitivity,
                    multipliers=profile.triage_weights,
                )
                best_conf = max(best_conf, decision.confidence)
                if decision.level in {"HIGH", "MEDIUM"}:
                    alerts += 1
                total_lat += seg.text_latency_ms + (seg.audio_latency_ms if use_audio else 0.0) + (seg.sound_latency_ms if use_sound else 0.0)

            is_pos = item.clip.is_positive
            outcomes.append(
                ClipOutcome(
                    clip_path=str(item.clip.path),
                    is_positive=is_pos,
                    duration_seconds=item.duration_seconds,
                    detected=alerts > 0,
                    false_alert_count=0 if is_pos else alerts,
                    best_score=best_conf,
                    latency_ms=total_lat,
                )
            )
        metrics_out.append(compute_mode_metrics(label, outcomes))

    return metrics_out


def sweep_triage_sensitivity(
    analyzed: list[AnalyzedClip],
    profile: UserProfile,
    config: AppConfig,
    triage_engine: TriageEngine,
    has_audio_samples: bool,
    sensitivities: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.75, 0.85, 0.95),
) -> list[SweepPoint]:
    """Sweep triage sensitivity to produce recall vs false-alerts-per-hour curve."""
    points: list[SweepPoint] = []
    pos_items = [a for a in analyzed if a.clip.is_positive]
    neg_items = [a for a in analyzed if not a.clip.is_positive]
    neg_hours = sum(a.duration_seconds for a in neg_items) / 3600.0

    for sens in sensitivities:
        high_t, med_t = triage_engine.thresholds_for_sensitivity(sens)
        text_thresh = sensitivity_to_threshold(sens, config.name_matching)
        audio_thresh = audio_sensitivity_to_threshold(sens, config.audio_matching)

        tp_any = 0
        tp_high = 0
        fa_any = 0
        fa_high = 0

        for item in analyzed:
            any_hits = 0
            high_hits = 0
            for seg in item.segments:
                decision = triage_engine.evaluate(
                    signals=TriageSignals(
                        text_score=seg.text_score,
                        text_match_type=seg.text_match_type,
                        text_passed=seg.text_score >= text_thresh,
                        matched_name=seg.matched_name,
                        audio_score=seg.audio_score,
                        audio_passed=bool(
                            has_audio_samples and (seg.audio_score or 0.0) >= audio_thresh
                        ),
                        repetition_detected=seg.repetition_detected,
                        repetition_strong_prior=seg.repetition_strong_prior,
                        raised_voice=seg.raised_voice,
                        critical_sound_score=seg.critical_sound_score,
                        critical_sound_label=seg.critical_sound_label,
                    ),
                    sensitivity=sens,
                    multipliers=profile.triage_weights,
                )
                if decision.level in {"HIGH", "MEDIUM"}:
                    any_hits += 1
                if decision.level == "HIGH":
                    high_hits += 1

            if item.clip.is_positive:
                if any_hits > 0:
                    tp_any += 1
                if high_hits > 0:
                    tp_high += 1
            else:
                fa_any += any_hits
                fa_high += high_hits

        points.append(
            SweepPoint(
                sensitivity=float(sens),
                high_threshold=high_t,
                medium_threshold=med_t,
                positive_clips=len(pos_items),
                negative_hours=neg_hours,
                recall=(tp_any / len(pos_items)) if pos_items else None,
                false_alerts_per_hour=(fa_any / neg_hours) if neg_hours > 0 else None,
                high_only_recall=(tp_high / len(pos_items)) if pos_items else None,
                high_only_false_alerts_per_hour=(
                    (fa_high / neg_hours) if neg_hours > 0 else None
                ),
                true_positives=tp_any,
                false_alerts=fa_any,
            )
        )

    return points
