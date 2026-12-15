"""CLI entry point for Phase 5 offline evaluation, tune/test split, ablation, and PNG charts."""

from __future__ import annotations

import argparse
from pathlib import Path

from backend.audio.sound_events import YamnetCriticalSoundDetector
from backend.audio.stt import FasterWhisperStt
from backend.config import load_config
from backend.detection.name_audio import AudioEnrollmentMatcher
from backend.eval.charts import (
    build_slide_markdown_report,
    generate_comparison_chart,
    generate_curve_chart,
)
from backend.eval.metrics import compute_mode_metrics, save_results_csv, save_sweep_csv
from backend.eval.modes import (
    analyze_clips,
    discover_split_clips,
    run_ablation,
    score_analyzed_clips,
    sweep_triage_sensitivity,
    tune_sensitivity_on_tune_set,
)
from backend.profile.store import ProfileStore
from backend.triage.engine import TriageEngine


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Attention Router on tune/ and held-out test/ WAV splits."
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("data/eval_clips"),
        help="Directory containing tune/ and test/ (each with positive/ and negative/ WAV folders).",
    )
    parser.add_argument(
        "--profile-id",
        type=str,
        default=None,
        help="Profile ID in data/profiles/ (defaults to config default).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Directory to write eval_results.csv, eval_ablation.csv, eval_curve.csv, PNGs, and eval_report.md.",
    )
    args = parser.parse_args()

    split = discover_split_clips(args.eval_dir)
    if not split.tune_clips and not split.test_clips:
        print(
            f"No evaluation WAV clips found under {args.eval_dir} "
            "(expected tune/positive, tune/negative, test/positive, test/negative). "
            "No metrics were invented; add WAV recordings and re-run."
        )
        return 0
    if not split.test_clips:
        print(
            f"Found {len(split.tune_clips)} tune clips, but 0 held-out test clips under {args.eval_dir / 'test'}. "
            "Add held-out test clips before reporting final numbers."
        )
        return 0

    if split.used_flat_fallback:
        print(
            f"Warning: no tune/ and test/ subdirectories found under {args.eval_dir}; "
            "evaluating flat positive/negative clips as test set without tuning."
        )

    cfg = load_config()
    store = ProfileStore(cfg.profile.data_dir, cfg.profile.default_profile_id)
    profile = store.load(args.profile_id)

    stt = FasterWhisperStt(cfg.stt)
    stt.load()
    audio_matcher = AudioEnrollmentMatcher(cfg.audio_matching)
    has_samples = audio_matcher.has_any_samples(profile)
    if has_samples:
        audio_matcher.warm_up()

    sound_detector = YamnetCriticalSoundDetector(cfg.sound_events)
    if cfg.sound_events.enabled:
        sound_detector.load()

    triage = TriageEngine()

    tune_analyzed = (
        analyze_clips(
            clips=split.tune_clips,
            profile=profile,
            store=store,
            config=cfg,
            stt=stt,
            audio_matcher=audio_matcher,
            sound_detector=sound_detector,
        )
        if split.tune_clips
        else []
    )
    tuned_sens, _ = tune_sensitivity_on_tune_set(
        tune_analyzed=tune_analyzed,
        profile=profile,
        config=cfg,
        triage_engine=triage,
        has_audio_samples=has_samples,
    )

    test_analyzed = analyze_clips(
        clips=split.test_clips,
        profile=profile,
        store=store,
        config=cfg,
        stt=stt,
        audio_matcher=audio_matcher,
        sound_detector=sound_detector,
    )
    outcomes_by_mode = score_analyzed_clips(
        analyzed=test_analyzed,
        profile=profile,
        config=cfg,
        triage_engine=triage,
        has_audio_samples=has_samples,
        sensitivity_override=tuned_sens,
    )

    metrics_list = [
        compute_mode_metrics(mode, outcomes_by_mode[mode])
        for mode in ("baseline_speech", "text_only", "audio_only", "combined", "triage")
    ]
    ablation_list = run_ablation(
        test_analyzed=test_analyzed,
        profile=profile,
        config=cfg,
        triage_engine=triage,
        has_audio_samples=has_samples,
        sensitivity=tuned_sens,
    )
    sweep_points = sweep_triage_sensitivity(
        analyzed=test_analyzed,
        profile=profile,
        config=cfg,
        triage_engine=triage,
        has_audio_samples=has_samples,
    )

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results_csv = save_results_csv(metrics_list, out_dir / "eval_results.csv")
    ablation_csv = save_results_csv(ablation_list, out_dir / "eval_ablation.csv")
    curve_csv = save_sweep_csv(sweep_points, out_dir / "eval_curve.csv")
    comp_png = generate_comparison_chart(metrics_list, out_dir / "eval_comparison.png")
    curve_png = generate_curve_chart(sweep_points, out_dir / "eval_curve.png")

    tune_pos = sum(1 for c in split.tune_clips if c.is_positive)
    tune_neg_h = sum(a.duration_seconds for a in tune_analyzed if not a.clip.is_positive) / 3600.0
    test_pos = metrics_list[0].positive_clips
    test_neg = metrics_list[0].negative_clips
    test_neg_h = metrics_list[0].negative_hours

    report_md = build_slide_markdown_report(
        metrics_list=metrics_list,
        ablation_list=ablation_list,
        tuned_sensitivity=tuned_sens,
        used_tune_split=bool(split.tune_clips),
        tune_pos=tune_pos,
        tune_neg_hours=tune_neg_h,
        test_pos=test_pos,
        test_neg=test_neg,
        test_neg_hours=test_neg_h,
    )
    report_path = out_dir / "eval_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    print(report_md)
    print(f"Saved files: {results_csv}, {ablation_csv}, {curve_csv}, {comp_png}, {curve_png}, {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
