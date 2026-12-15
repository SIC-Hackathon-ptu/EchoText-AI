"""Streaming Voice Activity Detection (VAD) powered by Silero VAD.

Processes 16 kHz mono float32 audio in 512-sample (32 ms) windows, using an
in-memory ring buffer for pre-speech padding and emitting completed speech
segments without writing any live audio to disk.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Callable, Literal, Protocol

import numpy as np

from backend.audio.ring_buffer import AudioRingBuffer
from backend.config import AudioConfig, VadConfig

logger = logging.getLogger(__name__)

SILERO_FRAME_SAMPLES = 512  # 32 ms at 16 kHz
FRAME_DURATION_MS = (SILERO_FRAME_SAMPLES / 16000.0) * 1000.0  # 32.0 ms


class FrameScorer(Protocol):
    """Callable returning speech probability [0, 1] for a 512-sample 16 kHz frame."""

    def __call__(self, frame: np.ndarray) -> float: ...

    def reset(self) -> None: ...


class SileroFrameScorer:
    """Silero VAD frame-level speech probability scorer."""

    def __init__(self, use_onnx: bool = True, sample_rate: int = 16000) -> None:
        if sample_rate != 16000:
            raise ValueError("SileroFrameScorer requires 16000 Hz audio")
        import torch
        from silero_vad import load_silero_vad

        self._torch = torch
        self._sample_rate = sample_rate
        self._model = load_silero_vad(onnx=use_onnx)
        self._model.reset_states()

    def __call__(self, frame: np.ndarray) -> float:
        tensor = self._torch.from_numpy(np.asarray(frame, dtype=np.float32))
        with self._torch.no_grad():
            prob = self._model(tensor, self._sample_rate)
        return float(prob.item())

    def reset(self) -> None:
        self._model.reset_states()


@dataclass(frozen=True)
class VadStateEvent:
    """State change notification emitted when voice starts or stops."""

    speech_active: bool
    speech_prob: float


@dataclass(frozen=True)
class SpeechSegment:
    """A completed speech segment ready for transcription."""

    audio: np.ndarray
    sample_rate: int
    speech_duration_ms: float
    trigger_chunk_seq: int
    trigger_client_sent_ms: float
    trigger_server_recv_ms: float
    vad_hangover_ms: float
    ended_reason: Literal["silence", "max_duration", "flush"]


class StreamingVad:
    """Stateful streaming VAD that segments incoming ~0.5 s audio chunks."""

    def __init__(
        self,
        audio_config: AudioConfig,
        vad_config: VadConfig,
        scorer: FrameScorer | None = None,
    ) -> None:
        if audio_config.sample_rate != 16000:
            raise ValueError("StreamingVad currently supports 16000 Hz audio only")

        self._audio_cfg = audio_config
        self._vad_cfg = vad_config
        self._scorer = scorer or SileroFrameScorer(
            use_onnx=vad_config.use_onnx,
            sample_rate=audio_config.sample_rate,
        )

        self.ring_buffer = AudioRingBuffer(
            max_seconds=audio_config.ring_buffer_seconds,
            sample_rate=audio_config.sample_rate,
        )

        self._pending = np.zeros(0, dtype=np.float32)
        self._pad_frames = max(0, int(round(vad_config.speech_pad_ms / FRAME_DURATION_MS)))
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(1, self._pad_frames))

        self._min_speech_frames = max(1, int(round(vad_config.min_speech_ms / FRAME_DURATION_MS)))
        self._min_silence_frames = max(1, int(round(vad_config.min_silence_ms / FRAME_DURATION_MS)))
        self._max_speech_frames = max(
            self._min_speech_frames,
            int(round((vad_config.max_speech_seconds * 1000.0) / FRAME_DURATION_MS)),
        )

        self._in_speech = False
        self._speech_frames: list[np.ndarray] = []
        self._active_voice_frames = 0
        self._silence_frames = 0

        self._last_chunk_seq = 0
        self._last_client_sent_ms = 0.0
        self._last_server_recv_ms = 0.0

    @property
    def speech_active(self) -> bool:
        return self._in_speech

    def reset(self) -> None:
        """Reset streaming VAD state and clear volatile buffers."""
        self._scorer.reset()
        self.ring_buffer.clear()
        self._pending = np.zeros(0, dtype=np.float32)
        self._pre_roll.clear()
        self._in_speech = False
        self._speech_frames.clear()
        self._active_voice_frames = 0
        self._silence_frames = 0

    def process_chunk(
        self,
        samples: np.ndarray,
        chunk_seq: int,
        client_sent_ms: float,
        server_recv_ms: float,
    ) -> tuple[list[VadStateEvent], list[SpeechSegment]]:
        """Ingest a 16 kHz float32 chunk and return VAD state events + completed segments."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return [], []

        self.ring_buffer.append(arr)
        self._last_chunk_seq = chunk_seq
        self._last_client_sent_ms = client_sent_ms
        self._last_server_recv_ms = server_recv_ms

        combined = np.concatenate([self._pending, arr]) if self._pending.size else arr
        offset = 0
        state_events: list[VadStateEvent] = []
        segments: list[SpeechSegment] = []

        while offset + SILERO_FRAME_SAMPLES <= combined.size:
            frame = combined[offset : offset + SILERO_FRAME_SAMPLES]
            offset += SILERO_FRAME_SAMPLES

            prob = self._scorer(frame)

            if not self._in_speech:
                if prob >= self._vad_cfg.threshold:
                    self._in_speech = True
                    self._speech_frames = list(self._pre_roll) if self._pad_frames > 0 else []
                    self._speech_frames.append(frame.copy())
                    self._active_voice_frames = 1
                    self._silence_frames = 0
                    self._pre_roll.clear()
                    state_events.append(VadStateEvent(speech_active=True, speech_prob=round(prob, 3)))
                else:
                    if self._pad_frames > 0:
                        self._pre_roll.append(frame.copy())
            else:
                self._speech_frames.append(frame.copy())
                if prob >= self._vad_cfg.neg_threshold:
                    self._active_voice_frames += 1
                    self._silence_frames = 0
                else:
                    self._silence_frames += 1

                total_frames = len(self._speech_frames)
                if self._silence_frames >= self._min_silence_frames:
                    seg = self._finalize_segment(
                        ended_reason="silence",
                        hangover_frames=self._silence_frames,
                    )
                    if seg is not None:
                        segments.append(seg)
                    state_events.append(VadStateEvent(speech_active=False, speech_prob=round(prob, 3)))
                elif total_frames >= self._max_speech_frames:
                    seg = self._finalize_segment(
                        ended_reason="max_duration",
                        hangover_frames=0,
                    )
                    if seg is not None:
                        segments.append(seg)
                    state_events.append(VadStateEvent(speech_active=False, speech_prob=round(prob, 3)))

        self._pending = combined[offset:].copy()
        return state_events, segments

    def flush(self) -> SpeechSegment | None:
        """Finalize any in-progress speech segment (e.g., when stopping stream)."""
        if not self._in_speech:
            return None
        return self._finalize_segment(ended_reason="flush", hangover_frames=self._silence_frames)

    def _finalize_segment(
        self,
        ended_reason: Literal["silence", "max_duration", "flush"],
        hangover_frames: int,
    ) -> SpeechSegment | None:
        frames = self._speech_frames
        voice_frames = self._active_voice_frames

        self._in_speech = False
        self._speech_frames = []
        self._active_voice_frames = 0
        self._silence_frames = 0

        if voice_frames < self._min_speech_frames or not frames:
            return None

        audio = np.concatenate(frames).astype(np.float32, copy=False)
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size > 0 else 0.0
        if rms < self._vad_cfg.min_rms:
            return None

        duration_ms = (audio.size / float(self._audio_cfg.sample_rate)) * 1000.0
        return SpeechSegment(
            audio=audio,
            sample_rate=self._audio_cfg.sample_rate,
            speech_duration_ms=round(duration_ms, 2),
            trigger_chunk_seq=self._last_chunk_seq,
            trigger_client_sent_ms=self._last_client_sent_ms,
            trigger_server_recv_ms=self._last_server_recv_ms,
            vad_hangover_ms=round(hangover_frames * FRAME_DURATION_MS, 2),
            ended_reason=ended_reason,
        )


def check_vad_available(use_onnx: bool = True) -> tuple[bool, str | None]:
    """Verify Silero VAD loads cleanly; returns (ready, error_message)."""
    try:
        SileroFrameScorer(use_onnx=use_onnx, sample_rate=16000)
        return True, None
    except Exception as exc:  # noqa: BLE001
        logger.exception("Silero VAD load failed")
        return False, f"Failed to initialize Silero VAD: {exc}"
