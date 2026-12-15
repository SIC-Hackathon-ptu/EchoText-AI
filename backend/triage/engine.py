"""Transparent weighted triage engine for Attention Router.

Combines Method A (text), Method B (audio, experimental), and supporting signals
(repetition, raised voice, critical sounds) with user sensitivity and per-user
feedback weight multipliers into a [0.0, 1.0] confidence and level:
  - HIGH: strong interruption (full-screen flash + vibration + notification)
  - MEDIUM: notification-style alert (no full-screen flash)
  - LOW: log only, no interruption

Trade-off note (documented in README):
Default sensitivity (0.65) leans toward alerting because a missed attention call
is worse for a DHH user than a gentle false alert. However, to prevent noisy
full-screen flashes from Whisper homophones like "I use my laptop", a text-only
fuzzy or phonetic match is strictly capped at MEDIUM unless backed by an exact/alias
match or combined evidence (audio match, repetition within ~5s, or raised voice).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

DEFAULT_TRIAGE_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
AlertLevel = Literal["HIGH", "MEDIUM", "LOW"]


class TriageWeightsConfig(BaseModel):
    text_exact: float = Field(default=0.85, ge=0.0, le=2.0)
    text_fuzzy: float = Field(default=0.55, ge=0.0, le=2.0)
    audio_match: float = Field(default=0.35, ge=0.0, le=2.0)
    repetition: float = Field(default=0.28, ge=0.0, le=2.0)
    raised_voice: float = Field(default=0.26, ge=0.0, le=2.0)
    critical_sound: float = Field(default=0.80, ge=0.0, le=2.0)


class TriageThresholdsConfig(BaseModel):
    high_at_min_sensitivity: float = Field(default=0.88, ge=0.3, le=1.0)
    high_at_max_sensitivity: float = Field(default=0.68, ge=0.2, le=0.98)
    medium_at_min_sensitivity: float = Field(default=0.55, ge=0.1, le=0.95)
    medium_at_max_sensitivity: float = Field(default=0.34, ge=0.05, le=0.90)


class TriageRulesConfig(BaseModel):
    cap_solo_fuzzy_at_medium: bool = Field(default=True)
    exact_match_types: list[str] = Field(
        default_factory=lambda: ["exact", "transliterated", "alias"]
    )


class TriageFeedbackConfig(BaseModel):
    not_me_sensitivity_delta: float = -0.04
    not_me_weight_delta: float = -0.08
    yes_me_sensitivity_delta: float = 0.02
    yes_me_weight_delta: float = 0.04
    min_sensitivity: float = 0.15
    max_sensitivity: float = 0.95
    min_weight_multiplier: float = 0.35
    max_weight_multiplier: float = 1.35


class TriageConfig(BaseModel):
    weights: TriageWeightsConfig = Field(default_factory=TriageWeightsConfig)
    thresholds: TriageThresholdsConfig = Field(default_factory=TriageThresholdsConfig)
    rules: TriageRulesConfig = Field(default_factory=TriageRulesConfig)
    feedback: TriageFeedbackConfig = Field(default_factory=TriageFeedbackConfig)


class WeightMultipliers(BaseModel):
    """Per-user adaptive multipliers adjusted by 'Not me' / 'Yes it was me' feedback."""

    text_exact: float = Field(default=1.0, ge=0.2, le=2.0)
    text_fuzzy: float = Field(default=1.0, ge=0.2, le=2.0)
    audio_match: float = Field(default=1.0, ge=0.2, le=2.0)
    repetition: float = Field(default=1.0, ge=0.2, le=2.0)
    raised_voice: float = Field(default=1.0, ge=0.2, le=2.0)
    critical_sound: float = Field(default=1.0, ge=0.2, le=2.0)


def load_triage_config(config_path: Path | None = None) -> TriageConfig:
    """Load triage weights and thresholds from YAML."""
    path = config_path or DEFAULT_TRIAGE_CONFIG_PATH
    raw: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
            if isinstance(loaded, dict):
                raw = loaded
    return TriageConfig(**raw)


@dataclass(frozen=True)
class TriageSignals:
    """All evidence signals fed into the triage engine for one utterance."""

    text_score: float = 0.0
    text_match_type: str = "none"  # exact | transliterated | alias | phonetic | fuzzy | none
    text_passed: bool = False
    matched_name: str | None = None

    audio_score: float | None = None
    audio_passed: bool = False

    repetition_detected: bool = False
    repetition_strong_prior: bool = True
    raised_voice: bool = False
    critical_sound_score: float = 0.0
    critical_sound_label: str | None = None


@dataclass(frozen=True)
class ScoreComponent:
    """Single transparent term in the triage score calculation."""

    key: str
    label: str
    raw_value: float
    base_weight: float
    multiplier: float
    effective_weight: float
    contribution: float

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "label": self.label,
            "raw_value": round(self.raw_value, 4),
            "base_weight": round(self.base_weight, 4),
            "multiplier": round(self.multiplier, 4),
            "effective_weight": round(self.effective_weight, 4),
            "contribution": round(self.contribution, 4),
        }


@dataclass(frozen=True)
class TriageDecision:
    """Output of the triage engine with full score breakdown."""

    level: AlertLevel
    confidence: float
    raw_score: float
    high_threshold: float
    medium_threshold: float
    capped_by_rule: bool
    cap_reason: str | None
    has_exact_or_alias_match: bool
    has_combined_evidence: bool
    breakdown: list[ScoreComponent] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "level": self.level,
            "confidence": round(self.confidence, 4),
            "raw_score": round(self.raw_score, 4),
            "high_threshold": round(self.high_threshold, 4),
            "medium_threshold": round(self.medium_threshold, 4),
            "capped_by_rule": self.capped_by_rule,
            "cap_reason": self.cap_reason,
            "has_exact_or_alias_match": self.has_exact_or_alias_match,
            "has_combined_evidence": self.has_combined_evidence,
            "breakdown": [c.to_dict() for c in self.breakdown],
            "summary": self.summary,
        }


class TriageEngine:
    """Transparent, config-driven attention triage engine."""

    def __init__(self, config: TriageConfig | None = None) -> None:
        self.config = config or load_triage_config()

    def thresholds_for_sensitivity(self, sensitivity: float) -> tuple[float, float]:
        """Return (high_threshold, medium_threshold) interpolated for sensitivity [0, 1]."""
        s = max(0.0, min(1.0, float(sensitivity)))
        t_cfg = self.config.thresholds
        high_t = t_cfg.high_at_min_sensitivity - s * (
            t_cfg.high_at_min_sensitivity - t_cfg.high_at_max_sensitivity
        )
        med_t = t_cfg.medium_at_min_sensitivity - s * (
            t_cfg.medium_at_min_sensitivity - t_cfg.medium_at_max_sensitivity
        )
        return round(high_t, 4), round(med_t, 4)

    def evaluate(
        self,
        signals: TriageSignals,
        sensitivity: float,
        multipliers: WeightMultipliers | None = None,
    ) -> TriageDecision:
        """Compute confidence [0, 1], alert level (HIGH/MEDIUM/LOW), and breakdown."""
        mult = multipliers or WeightMultipliers()
        w_cfg = self.config.weights
        rules = self.config.rules
        high_t, med_t = self.thresholds_for_sensitivity(sensitivity)

        breakdown: list[ScoreComponent] = []
        exact_types = set(rules.exact_match_types)
        is_exact_or_alias = (
            signals.text_score > 0 and signals.text_match_type in exact_types
        )

        # Text contribution (exact/alias uses text_exact weight; fuzzy/phonetic uses text_fuzzy weight)
        if signals.text_score > 0 and signals.text_match_type != "none":
            if is_exact_or_alias:
                key = "text_exact"
                label = f"Text ({signals.text_match_type})"
                base_w = w_cfg.text_exact
                m_val = mult.text_exact
            else:
                key = "text_fuzzy"
                label = f"Text ({signals.text_match_type})"
                base_w = w_cfg.text_fuzzy
                m_val = mult.text_fuzzy
            eff_w = base_w * m_val
            contrib = signals.text_score * eff_w
            breakdown.append(
                ScoreComponent(
                    key=key,
                    label=label,
                    raw_value=signals.text_score,
                    base_weight=base_w,
                    multiplier=m_val,
                    effective_weight=eff_w,
                    contribution=contrib,
                )
            )

        # Method B audio contribution
        if signals.audio_score is not None and signals.audio_score > 0:
            eff_w = w_cfg.audio_match * mult.audio_match
            contrib = signals.audio_score * eff_w
            breakdown.append(
                ScoreComponent(
                    key="audio_match",
                    label="Audio (Exp)",
                    raw_value=signals.audio_score,
                    base_weight=w_cfg.audio_match,
                    multiplier=mult.audio_match,
                    effective_weight=eff_w,
                    contribution=contrib,
                )
            )

        # Repetition contribution
        if signals.repetition_detected:
            eff_w = w_cfg.repetition * mult.repetition
            breakdown.append(
                ScoreComponent(
                    key="repetition",
                    label="Repetition (~5s)",
                    raw_value=1.0,
                    base_weight=w_cfg.repetition,
                    multiplier=mult.repetition,
                    effective_weight=eff_w,
                    contribution=eff_w,
                )
            )

        # Raised voice contribution
        if signals.raised_voice:
            eff_w = w_cfg.raised_voice * mult.raised_voice
            breakdown.append(
                ScoreComponent(
                    key="raised_voice",
                    label="Raised voice",
                    raw_value=1.0,
                    base_weight=w_cfg.raised_voice,
                    multiplier=mult.raised_voice,
                    effective_weight=eff_w,
                    contribution=eff_w,
                )
            )

        # Critical sound contribution (wired in Phase 4)
        if signals.critical_sound_score > 0:
            eff_w = w_cfg.critical_sound * mult.critical_sound
            contrib = signals.critical_sound_score * eff_w
            breakdown.append(
                ScoreComponent(
                    key="critical_sound",
                    label=f"Sound ({signals.critical_sound_label or 'alert'})",
                    raw_value=signals.critical_sound_score,
                    base_weight=w_cfg.critical_sound,
                    multiplier=mult.critical_sound,
                    effective_weight=eff_w,
                    contribution=contrib,
                )
            )

        raw_score = sum(c.contribution for c in breakdown)
        confidence = round(float(max(0.0, min(1.0, raw_score))), 4)

        has_corroboration = bool(
            signals.audio_passed
            or (signals.repetition_detected and signals.repetition_strong_prior)
            or signals.raised_voice
        )
        has_combined_evidence = bool(
            (signals.text_score > 0 and has_corroboration)
            or (signals.audio_passed and (signals.repetition_detected or signals.raised_voice))
        )

        # Determine initial level from thresholds
        if confidence >= high_t:
            level: AlertLevel = "HIGH"
        elif confidence >= med_t:
            level = "MEDIUM"
        else:
            level = "LOW"

        # Enforce safety/anti-spam rule:
        # A text-only fuzzy or phonetic match CANNOT reach HIGH on its own.
        capped_by_rule = False
        cap_reason: str | None = None
        if rules.cap_solo_fuzzy_at_medium and level == "HIGH":
            allowed_high = (
                is_exact_or_alias
                or has_combined_evidence
                or signals.critical_sound_score >= high_t
            )
            if not allowed_high:
                level = "MEDIUM"
                capped_by_rule = True
                cap_reason = (
                    "Capped at MEDIUM: text-only fuzzy/phonetic match cannot trigger HIGH "
                    "without an exact/alias match, Method B audio match, repetition, or raised voice."
                )

        summary_parts = [f"{c.label}: +{round(c.contribution * 100)}%" for c in breakdown]
        summary = (
            f"Level {level} ({round(confidence * 100)}% vs HIGH≥{round(high_t * 100)}%, "
            f"MED≥{round(med_t * 100)}%)"
        )
        if summary_parts:
            summary += " [" + ", ".join(summary_parts) + "]"

        return TriageDecision(
            level=level,
            confidence=confidence,
            raw_score=round(raw_score, 4),
            high_threshold=high_t,
            medium_threshold=med_t,
            capped_by_rule=capped_by_rule,
            cap_reason=cap_reason,
            has_exact_or_alias_match=is_exact_or_alias,
            has_combined_evidence=has_combined_evidence,
            breakdown=breakdown,
            summary=summary,
        )

    def is_at_feedback_floor(
        self,
        sensitivity: float,
        multipliers: WeightMultipliers,
        keys: list[str] | None = None,
    ) -> tuple[bool, str | None]:
        """Return (floor_reached, warning_message) if sensitivity or weights hit minimum."""
        fb = self.config.feedback
        sens_at_floor = sensitivity <= fb.min_sensitivity + 1e-6
        check_keys = keys or [
            "text_exact",
            "text_fuzzy",
            "audio_match",
            "repetition",
            "raised_voice",
            "critical_sound",
        ]
        weights_at_floor = [
            k
            for k in check_keys
            if hasattr(multipliers, k)
            and float(getattr(multipliers, k)) <= fb.min_weight_multiplier + 1e-6
        ]
        if not sens_at_floor and not weights_at_floor:
            return False, None

        parts: list[str] = []
        if sens_at_floor:
            parts.append(f"sensitivity at {round(fb.min_sensitivity * 100)}% minimum")
        if weights_at_floor:
            parts.append(
                f"{', '.join(weights_at_floor)} weight at {fb.min_weight_multiplier:.2f}x minimum"
            )
        warning = (
            "Minimum feedback floor reached ("
            + "; ".join(parts)
            + "). 'Not me' will not lower thresholds further — adjust names/aliases or reset weights in Profile."
        )
        return True, warning

    def apply_feedback(
        self,
        feedback_type: Literal["yes_me", "not_me"],
        sensitivity: float,
        multipliers: WeightMultipliers,
        contributing_keys: list[str],
    ) -> tuple[float, WeightMultipliers, str, bool, str | None]:
        """Adjust sensitivity and contributing signal weight multipliers from user feedback."""
        fb = self.config.feedback
        new_mult = multipliers.model_copy()
        notes: list[str] = []

        if feedback_type == "not_me":
            new_sens = max(
                fb.min_sensitivity,
                round(sensitivity + fb.not_me_sensitivity_delta, 4),
            )
            delta = fb.not_me_weight_delta
            notes.append(f"sensitivity {round(sensitivity * 100)}% → {round(new_sens * 100)}%")
        else:
            new_sens = min(
                fb.max_sensitivity,
                round(sensitivity + fb.yes_me_sensitivity_delta, 4),
            )
            delta = fb.yes_me_weight_delta
            notes.append(f"sensitivity {round(sensitivity * 100)}% → {round(new_sens * 100)}%")

        checked_keys = list(dict.fromkeys(contributing_keys))
        for key in checked_keys:
            if hasattr(new_mult, key):
                cur = float(getattr(new_mult, key))
                updated = max(
                    fb.min_weight_multiplier,
                    min(fb.max_weight_multiplier, round(cur + delta, 4)),
                )
                setattr(new_mult, key, updated)
                if updated != cur:
                    notes.append(f"{key} weight {cur:.2f}x → {updated:.2f}x")

        floor_reached = False
        floor_warning: str | None = None
        if feedback_type == "not_me":
            floor_reached, floor_warning = self.is_at_feedback_floor(
                new_sens, new_mult, keys=checked_keys
            )

        action_label = "Not me" if feedback_type == "not_me" else "Yes it was me"
        explanation = f"{action_label} recorded: adjusted " + ", ".join(notes)
        return new_sens, new_mult, explanation, floor_reached, floor_warning
