"""In-memory audio ring buffer.

Privacy invariant: live microphone audio is held strictly in volatile memory
in a fixed-capacity buffer and is never persisted to disk.
"""

from __future__ import annotations

from collections import deque

import numpy as np


class AudioRingBuffer:
    """Fixed-duration circular buffer for 16 kHz mono float32 audio."""

    def __init__(self, max_seconds: float, sample_rate: int = 16000) -> None:
        if max_seconds <= 0:
            raise ValueError("max_seconds must be positive")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.sample_rate = sample_rate
        self.max_samples = int(round(max_seconds * sample_rate))
        self._chunks: deque[np.ndarray] = deque()
        self._total_samples = 0

    def append(self, samples: np.ndarray) -> None:
        """Append mono float32 samples and evict oldest audio beyond capacity."""
        if samples.size == 0:
            return
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size >= self.max_samples:
            # Keep only the trailing max_samples so capacity is never exceeded.
            self._chunks.clear()
            self._chunks.append(arr[-self.max_samples :].copy())
            self._total_samples = self.max_samples
            return

        self._chunks.append(arr.copy())
        self._total_samples += arr.size

        while self._total_samples > self.max_samples and self._chunks:
            oldest = self._chunks[0]
            overflow = self._total_samples - self.max_samples
            if oldest.size <= overflow:
                self._chunks.popleft()
                self._total_samples -= oldest.size
            else:
                self._chunks[0] = oldest[overflow:]
                self._total_samples -= overflow

    def get_recent(self, seconds: float) -> np.ndarray:
        """Return up to the last `seconds` of buffered audio as a contiguous array."""
        if seconds <= 0 or self._total_samples == 0:
            return np.zeros(0, dtype=np.float32)
        needed = min(int(round(seconds * self.sample_rate)), self._total_samples)
        collected: list[np.ndarray] = []
        remaining = needed
        for chunk in reversed(self._chunks):
            if chunk.size >= remaining:
                collected.append(chunk[-remaining:])
                remaining = 0
                break
            collected.append(chunk)
            remaining -= chunk.size
        collected.reverse()
        return np.concatenate(collected) if collected else np.zeros(0, dtype=np.float32)

    def clear(self) -> None:
        """Drop all buffered audio from memory."""
        self._chunks.clear()
        self._total_samples = 0

    @property
    def total_samples(self) -> int:
        return self._total_samples

    @property
    def duration_seconds(self) -> float:
        return self._total_samples / float(self.sample_rate)
