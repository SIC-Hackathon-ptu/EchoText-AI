"""Per-connection session context and bounded queue items for streaming audio."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np

from backend.audio.loudness import RoomLoudnessMonitor, compute_rms
from backend.audio.vad import StreamingVad
from backend.config import AppConfig
from backend.detection.repetition import RepetitionTracker


@dataclass(frozen=True)
class QueuedAudioPacket:
    """Decoded incoming PCM16 audio chunk awaiting consumer-task processing."""

    chunk_seq: int
    client_sent_ms: float
    server_recv_ms: float
    samples: np.ndarray


@dataclass(frozen=True)
class QueuedControl:
    """In-band control command queued in FIFO order alongside audio chunks."""

    kind: Literal["flush"]


QueuedItem = QueuedAudioPacket | QueuedControl


def _create_audio_queue(config: AppConfig) -> asyncio.Queue[QueuedItem]:
    return asyncio.Queue(maxsize=config.audio.max_queue_size)


@dataclass
class SessionContext:
    """Isolated per-WebSocket-connection state, queues, and metrics."""

    config: AppConfig
    vad: StreamingVad
    rep_tracker: RepetitionTracker
    loudness_monitor: RoomLoudnessMonitor
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    audio_queue: asyncio.Queue[QueuedItem] = field(default_factory=asyncio.Queue)
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    closing: bool = False
    last_nonspeech_sound_ts: float = 0.0
    reported_stt_error: bool = False
    logged_chunk_stats: bool = False
    enqueued_packets: int = 0
    processed_packets: int = 0
    dropped_packets: int = 0
    processing_errors: int = 0

    @classmethod
    def create(
        cls,
        config: AppConfig,
        vad_factory: Callable[[AppConfig], StreamingVad] | None = None,
    ) -> SessionContext:
        """Construct a fresh per-connection SessionContext with a bounded queue."""
        vad = (
            vad_factory(config)
            if vad_factory is not None
            else StreamingVad(config.audio, config.vad)
        )
        return cls(
            config=config,
            vad=vad,
            rep_tracker=RepetitionTracker(config.repetition),
            loudness_monitor=RoomLoudnessMonitor(config.loudness),
            audio_queue=_create_audio_queue(config),
        )

    def enqueue_audio(
        self,
        *,
        chunk_seq: int,
        client_sent_ms: float,
        server_recv_ms: float,
        samples: np.ndarray,
    ) -> bool:
        """Enqueue a decoded audio packet without blocking; return False on overflow."""
        if self.closing:
            return False
        packet = QueuedAudioPacket(
            chunk_seq=chunk_seq,
            client_sent_ms=client_sent_ms,
            server_recv_ms=server_recv_ms,
            samples=samples,
        )
        try:
            self.audio_queue.put_nowait(packet)
            self.enqueued_packets += 1
            return True
        except asyncio.QueueFull:
            self.dropped_packets += 1
            return False

    def enqueue_flush(self) -> bool:
        """Enqueue a flush command in FIFO order; drop oldest audio if saturated."""
        if self.closing:
            return False
        ctrl = QueuedControl(kind="flush")
        try:
            self.audio_queue.put_nowait(ctrl)
            return True
        except asyncio.QueueFull:
            try:
                dropped = self.audio_queue.get_nowait()
                self.audio_queue.task_done()
                if isinstance(dropped, QueuedAudioPacket):
                    self.dropped_packets += 1
                self.audio_queue.put_nowait(ctrl)
                return True
            except (asyncio.QueueEmpty, asyncio.QueueFull):
                return False

    def should_check_nonspeech_sound(
        self,
        samples: np.ndarray,
        *,
        has_segments: bool,
        now_mono: float,
    ) -> bool:
        """Return True if a loud non-speech chunk qualifies for YAMNet sound detection."""
        sound_cfg = self.config.sound_events
        if not sound_cfg.enabled:
            return False
        if self.vad.speech_active or has_segments:
            return False
        if compute_rms(samples) < sound_cfg.non_speech_rms_trigger:
            return False
        if (now_mono - self.last_nonspeech_sound_ts) < sound_cfg.non_speech_cooldown_seconds:
            return False
        return True

    def mark_nonspeech_sound_checked(self, now_mono: float) -> None:
        """Record timestamp of last non-speech critical sound check."""
        self.last_nonspeech_sound_ts = now_mono

    def reset(self) -> None:
        """Reset all volatile per-session buffers, queued items, and trackers."""
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.task_done()
            except asyncio.QueueEmpty:
                break
        self.vad.reset()
        self.rep_tracker.reset()
        self.loudness_monitor.reset()
        self.last_nonspeech_sound_ts = 0.0
        self.reported_stt_error = False
        self.logged_chunk_stats = False
