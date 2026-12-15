"""Repetition detector: strengthens alerts only when prior detection was strong.

Rule:
- Counts repetition ONLY when the earlier detection within ~5 s was strong:
  exact canonical match, transliterated match, proper-noun alias, Method B audio
  match, or a non-common-word fuzzy match well above threshold.
- Two fuzzy/common-phrase matches alone (e.g. "I use my laptop" said twice)
  must NOT escalate to HIGH.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Callable

from backend.config import RepetitionConfig
from backend.detection.name_text import is_common_phrase_alias

STRONG_TEXT_TYPES = frozenset({"exact", "transliterated", "alias"})


@dataclass(frozen=True)
class _DetectionRecord:
    timestamp: float
    is_strong: bool


@dataclass(frozen=True)
class RepetitionResult:
    """Result of checking recent detections for the same name."""

    detected: bool
    strong_prior: bool
    count_in_window: int
    seconds_since_last: float | None
    matched_name: str | None


class RepetitionTracker:
    """Tracks recent name detections over a configurable sliding time window."""

    def __init__(
        self,
        config: RepetitionConfig | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._config = config or RepetitionConfig()
        self._clock = clock or time.monotonic
        self._history: dict[str, deque[_DetectionRecord]] = defaultdict(deque)

    def reset(self) -> None:
        """Clear all recorded detection timestamps."""
        self._history.clear()

    def _is_strong_detection(
        self,
        text_score: float,
        text_match_type: str,
        text_threshold: float,
        heard_fragment: str,
        audio_passed: bool,
    ) -> bool:
        if audio_passed:
            return True
        if text_match_type in STRONG_TEXT_TYPES and text_score >= self._config.min_text_score:
            return True
        # Non-common-word fuzzy match well above threshold counts as strong.
        if (
            text_match_type in {"fuzzy", "phonetic"}
            and not is_common_phrase_alias(heard_fragment)
            and text_score >= min(0.99, text_threshold + self._config.strong_fuzzy_margin)
        ):
            return True
        return False

    def check_and_record(
        self,
        name_key: str | None,
        canonical_name: str | None,
        text_score: float,
        text_match_type: str = "none",
        text_threshold: float = 0.6,
        heard_fragment: str = "",
        audio_score: float | None = None,
        audio_passed: bool = False,
    ) -> RepetitionResult:
        """Check if a strong prior detection exists in window, then record current if qualifying."""
        if not name_key:
            return RepetitionResult(
                detected=False,
                strong_prior=False,
                count_in_window=0,
                seconds_since_last=None,
                matched_name=None,
            )

        qualifies = (
            text_score >= self._config.min_text_score
            or (audio_score is not None and audio_score >= self._config.min_audio_score)
        )
        if not qualifies:
            return RepetitionResult(
                detected=False,
                strong_prior=False,
                count_in_window=0,
                seconds_since_last=None,
                matched_name=canonical_name,
            )

        now = float(self._clock())
        cutoff = now - self._config.window_seconds
        dq = self._history[name_key]
        while dq and dq[0].timestamp < cutoff:
            dq.popleft()

        strong_priors = [r for r in dq if r.is_strong]
        has_strong_prior = len(strong_priors) >= 1
        seconds_since_last = (
            round(now - strong_priors[-1].timestamp, 2) if strong_priors else None
        )

        current_strong = self._is_strong_detection(
            text_score=text_score,
            text_match_type=text_match_type,
            text_threshold=text_threshold,
            heard_fragment=heard_fragment,
            audio_passed=audio_passed,
        )
        dq.append(_DetectionRecord(timestamp=now, is_strong=current_strong))

        # Repetition only fires when an earlier detection in the window was strong.
        return RepetitionResult(
            detected=has_strong_prior,
            strong_prior=has_strong_prior,
            count_in_window=len(strong_priors) + 1 if has_strong_prior else 1,
            seconds_since_last=seconds_since_last,
            matched_name=canonical_name,
        )
