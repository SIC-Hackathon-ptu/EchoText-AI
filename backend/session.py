import asyncio
import uuid
from dataclasses import dataclass, field
from .vad import UtteranceSegmenter

@dataclass
class Session:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=32))      # raw audio
    utt_queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=8))   # finished utterances
    segmenter: UtteranceSegmenter = field(default_factory=UtteranceSegmenter)
    language: str | None = None   # None = auto-detect
    speaking: bool = False
    dropped: int = 0
    dropped_utterances: int = 0
    received: int = 0
    sound_cooldowns: dict = field(default_factory=dict)