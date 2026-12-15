"""PNG comparison chart, recall-vs-false-alerts curve, and slide-ready Markdown report."""

from __future__ import annotations

from pathlib import Path

from backend.eval.metrics import ModeMetrics, SweepPoint


def generate_comparison_chart(
    metrics_list: list[ModeMetrics],
    output_path: str | Path,
) -> Path:
    """Save a PNG bar chart comparing modes on Recall (%) and False Alerts / Hour."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    modes = [m.mode for m in metrics_list]
    recalls = [(m.recall * 100.0) if m.recall is not None else 0.0 for m in metrics_list]
    fa_rates = [
        m.false_alerts_per_hour if m.false_alerts_per_hour is not None else 0.0
        for m in metrics_list
    ]

    sample_note = ""
    if metrics_list:
        m0 = metrics_list[0]
        sample_note = f"Held-out test set: n_pos={m0.positive_clips}, neg_hours={m0.negative_hours:.2f}h"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(f"Attention Router — Mode Comparison ({sample_note})", fontsize=12, fontweight="bold")

    bars1 = ax1.bar(modes, recalls, color="#38bdf8")
    ax1.set_title("Recall of Name Calls (%)")
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Recall (%)")
    ax1.tick_params(axis="x", rotation=20)
    for bar, val in zip(bars1, recalls):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 2.0, f"{val:.1f}%", ha="center", fontsize=9)

    bars2 = ax2.bar(modes, fa_rates, color="#f59e0b")
    ax2.set_title("False Alerts per Hour (lower is better)")
    ax2.set_ylabel("False alerts / hour")
    ax2.tick_params(axis="x", rotation=20)
    top_fa = max(fa_rates, default=1.0)
    ax2.set_ylim(0, max(1.0, top_fa * 1.25))
    for bar, val in zip(bars2, fa_rates):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + max(0.05, top_fa * 0.03), f"{val:.1f}", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def generate_curve_chart(
    points: list[SweepPoint],
    output_path: str | Path,
) -> Path:
    """Save a PNG plot of Recall (%) vs False Alerts / Hour across sensitivity thresholds."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    xs_all = [p.false_alerts_per_hour or 0.0 for p in points]
    ys_all = [(p.recall * 100.0) if p.recall is not None else 0.0 for p in points]
    xs_high = [p.high_only_false_alerts_per_hour or 0.0 for p in points]
    ys_high = [(p.high_only_recall * 100.0) if p.high_only_recall is not None else 0.0 for p in points]

    sample_note = ""
    if points:
        p0 = points[0]
        sample_note = f"n_pos={p0.positive_clips}, neg_hours={p0.negative_hours:.2f}h"

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.plot(xs_all, ys_all, marker="o", linewidth=2, color="#38bdf8", label="Triage (HIGH + MEDIUM)")
    ax.plot(xs_high, ys_high, marker="s", linestyle="--", linewidth=1.8, color="#ef4444", label="Triage (HIGH only)")

    for p, x, y in zip(points, xs_all, ys_all):
        ax.annotate(f"s={p.sensitivity:.2f}", (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)

    ax.set_title(f"Recall vs. False Alerts per Hour ({sample_note})")
    ax.set_xlabel("False alerts per hour")
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(-5, 108)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def build_slide_markdown_report(
    metrics_list: list[ModeMetrics],
    ablation_list: list[ModeMetrics],
    tuned_sensitivity: float,
    used_tune_split: bool,
    tune_pos: int,
    tune_neg_hours: float,
    test_pos: int,
    test_neg: int,
    test_neg_hours: float,
) -> str:
    """Build a slide-ready Markdown evaluation report with sample-size disclosures."""
    lines: list[str] = ["# Attention Router — Held-Out Test Evaluation", ""]

    if used_tune_split:
        lines.append(
            f"- **Tuning set (`data/eval_clips/tune/`):** {tune_pos} positive clips, "
            f"{tune_neg_hours:.3f} hr negative audio → selected sensitivity `{tuned_sensitivity:.2f}`."
        )
    else:
        lines.append(
            f"- **Tuning set:** none found (used profile sensitivity `{tuned_sensitivity:.2f}` without tuning on test data)."
        )

    lines.append(
        f"- **Held-out test set:** {test_pos} positive clips, {test_neg} negative clips "
        f"({test_neg_hours:.3f} hr)."
    )

    if test_pos < 20 or test_neg_hours < 1.0:
        lines.append(
            f"- **Small-sample caveat:** Only {test_pos} positive clips and {test_neg_hours:.3f} hr of "
            "negative audio are behind these figures. Treat as preliminary prototype data, not a clinical or statistical study."
        )

    lines.extend(
        [
            "",
            "## Mode Comparison (Held-Out Test Set)",
            "",
            "| Mode | Recall (TP / N_pos) | False Alerts / hr (FP / neg_hr) | Avg Latency | Median Latency |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for m in metrics_list:
        rec = f"{m.recall * 100:.1f}% ({m.true_positives}/{m.positive_clips})" if m.recall is not None else f"n/a (0/{m.positive_clips})"
        fa = (
            f"{m.false_alerts_per_hour:.2f}/hr ({m.false_alerts} in {m.negative_hours:.3f}h)"
            if m.false_alerts_per_hour is not None
            else f"n/a ({m.false_alerts} in 0.000h)"
        )
        lines.append(
            f"| `{m.mode}` | {rec} | {fa} | {m.avg_latency_ms:.1f} ms | {m.median_latency_ms:.1f} ms |"
        )

    if ablation_list:
        lines.extend(
            [
                "",
                "## Signal Ablation (Held-Out Test Set)",
                "",
                "| Variant | Recall (TP / N_pos) | False Alerts / hr (FP / neg_hr) | Median Latency |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for m in ablation_list:
            rec = f"{m.recall * 100:.1f}% ({m.true_positives}/{m.positive_clips})" if m.recall is not None else f"n/a (0/{m.positive_clips})"
            fa = (
                f"{m.false_alerts_per_hour:.2f}/hr ({m.false_alerts} in {m.negative_hours:.3f}h)"
                if m.false_alerts_per_hour is not None
                else f"n/a ({m.false_alerts} in 0.000h)"
            )
            lines.append(f"| `{m.mode}` | {rec} | {fa} | {m.median_latency_ms:.1f} ms |")

    lines.append("")
    return "\n".join(lines)
