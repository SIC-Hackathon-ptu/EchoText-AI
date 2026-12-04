"""Speech-to-text wrapper using faster-whisper.

Note on limitations:
Whisper (even `small` or `medium`) is known to be weak on short, isolated
proper nouns and names — especially Hindi, Punjabi, and Hinglish names spoken
quickly or in background noise. That is why Phase 2 adds fuzzy/phonetic text
matching (Method A) and Phase 6 adds audio-embedding comparison against enrolled
recordings (Method B).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from backend.config import SttConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TranscriptResult:
    """Result of transcribing a single VAD speech segment."""

    text: str
    language: str | None
    language_probability: float
    stt_ms: float


class SttEngine(Protocol):
    """Protocol for speech-to-text engines (enables fast unit-test fakes)."""

    @property
    def is_ready(self) -> bool: ...

    @property
    def load_error(self) -> str | None: ...

    @property
    def model_label(self) -> str: ...

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptResult: ...


class FasterWhisperStt:
    """Local offline speech-to-text powered by faster-whisper (CTranslate2)."""

    def __init__(self, config: SttConfig) -> None:
        self._config = config
        self._model = None
        self._load_error: str | None = None

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def model_label(self) -> str:
        return f"faster-whisper:{self._config.model_size} ({self._config.device}/{self._config.compute_type})"

    def load(self) -> None:
        """Load the Whisper model into memory. Captures download/init errors gracefully."""
        try:
            from faster_whisper import WhisperModel

            kwargs: dict[str, object] = {
                "device": self._config.device,
                "compute_type": self._config.compute_type,
                "cpu_threads": self._config.cpu_threads,
            }
            if self._config.download_root:
                kwargs["download_root"] = self._config.download_root

            # Prefer cached weights first so offline runs never stall on HuggingFace API checks.
            try:
                self._model = WhisperModel(
                    self._config.model_size,
                    local_files_only=True,
                    **kwargs,
                )
            except Exception:  # noqa: BLE001
                self._model = WhisperModel(
                    self._config.model_size,
                    local_files_only=False,
                    **kwargs,
                )
            self._load_error = None
            logger.info("Loaded %s", self.model_label)
        except Exception as exc:  # noqa: BLE001
            self._model = None
            self._load_error = (
                f"Failed to load faster-whisper model '{self._config.model_size}': {exc}. "
                "Ensure internet access is available on first run to download the model, "
                "or point stt.download_root to a cached local model directory."
            )
            logger.exception("Whisper model load failed")

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptResult:
        """Transcribe a 16 kHz mono float32 speech segment with language auto-detect."""
        if self._model is None:
            raise RuntimeError(self._load_error or "Whisper model is not loaded")

        if sample_rate != 16000:
            raise ValueError(f"Expected 16000 Hz audio, got {sample_rate} Hz")

        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return TranscriptResult(text="", language=None, language_probability=0.0, stt_ms=0.0)

        t0 = time.perf_counter()
        # Silero VAD already segmented the utterance; disabling Whisper's internal
        # VAD avoids double-gating short name calls and keeps latency predictable.
        segments, info = self._model.transcribe(
            samples,
            language=None,  # Auto-detect (English, Hindi, Hinglish, Punjabi, etc.)
            beam_size=self._config.beam_size,
            best_of=self._config.best_of,
            condition_on_previous_text=self._config.condition_on_previous_text,
            vad_filter=False,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        stt_ms = (time.perf_counter() - t0) * 1000.0

        return TranscriptResult(
            text=text,
            language=getattr(info, "language", None),
            language_probability=float(getattr(info, "language_probability", 0.0) or 0.0),
            stt_ms=round(stt_ms, 2),
        )
