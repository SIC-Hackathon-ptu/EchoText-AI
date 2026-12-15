"""Rolling ambient-only room loudness baseline and dB-based raised-voice detector.

Key design invariants:
- Excludes speech segments from the rolling baseline (`observe_chunk` records only
  non-speech / ambient chunks) so loud speech never inflates its own baseline.
- Triggers `raised_voice` based on dB above the rolling ambient baseline (`>= raised_voice_db`),
  not an arbitrary normal-speech RMS cutoff.
- Reports `baseline_reliable = False` with a clear warning until at least
  `min_reliable_seconds` of ambient audio have been collected.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from backend.config import LoudnessConfig


@dataclass(frozen=True)
class LoudnessResult:
    """Segment loudness compared against rolling ambient room baseline."""

    segment_rms: float
    baseline_rms: float
    ambient_seconds: float
    baseline_reliable: bool
    baseline_warning: str | None
    ratio: float
    db_above_baseline: float
    raised_voice: bool


def compute_rms(samples: np.ndarray) -> float:
    """Compute root-mean-square amplitude for float32 audio in [-1, 1]."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr))))


class RoomLoudnessMonitor:
    """Tracks a rolling ambient-only room RMS baseline across non-speech chunks."""

    def __init__(self, config: LoudnessConfig | None = None) -> None:
        self._config = config or LoudnessConfig()
        self._ambient_rms_history: deque[float] = deque(
            maxlen=self._config.window_chunks
        )

    def reset(self) -> None:
        """Clear rolling ambient loudness history."""
        self._ambient_rms_history.clear()

    @property
    def ambient_seconds(self) -> float:
        return round(
            len(self._ambient_rms_history) * self._config.chunk_duration_seconds, 2
        )

    @property
    def baseline_reliable(self) -> bool:
        return self.ambient_seconds >= self._config.min_reliable_seconds

    @property
    def baseline_rms(self) -> float:
        """Current ambient room baseline RMS (percentile over non-speech chunks)."""
        if not self._ambient_rms_history:
            return self._config.min_baseline_rms
        pct = float(
            np.percentile(
                np.asarray(self._ambient_rms_history, dtype=np.float32),
                self._config.baseline_percentile,
            )
        )
        return max(self._config.min_baseline_rms, pct)

    def observe_chunk(self, samples: np.ndarray, is_speech: bool = False) -> float:
        """Record RMS of an ambient (non-speech) chunk; excludes active speech segments."""
        if is_speech:
            return self.baseline_rms
        rms = compute_rms(samples)
        if rms > 0.0:
            self._ambient_rms_history.append(rms)
        return self.baseline_rms

    def evaluate_segment(self, segment_audio: np.ndarray) -> LoudnessResult:
        """Compare speech segment dB against the ambient-only rolling room baseline."""
        seg_rms = compute_rms(segment_audio)
        base_rms = self.baseline_rms
        amb_s = self.ambient_seconds
        reliable = self.baseline_reliable
        warning = (
            None
            if reliable
            else (
                f"Room loudness baseline unreliable ({amb_s:.1f}s < "
                f"{self._config.min_reliable_seconds:.1f}s ambient data); raised-voice detection paused."
            )
        )

        ratio = seg_rms / max(base_rms, 1e-6)
        db_above = 20.0 * math.log10(max(ratio, 1e-4))
        raised = bool(
            reliable
            and seg_rms >= self._config.min_segment_rms
            and db_above >= self._config.raised_voice_db
        )
        return LoudnessResult(
            segment_rms=round(seg_rms, 5),
            baseline_rms=round(base_rms, 5),
            ambient_seconds=amb_s,
            baseline_reliable=reliable,
            baseline_warning=warning,
            ratio=round(ratio, 2),
            db_above_baseline=round(db_above, 2),
            raised_voice=raised,
        )
