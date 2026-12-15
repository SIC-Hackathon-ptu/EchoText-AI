"""DEBUG-ONLY WAV writer for inspecting exact speech segments sent to Whisper.

Off by default (`debug.save_audio: false`). When enabled via `AR_DEBUG__SAVE_AUDIO=true`
or `AR_DEBUG_SAVE_AUDIO=true`, writes each speech segment to `data/debug/` so you can
listen to the exact 16 kHz mono PCM16 audio reaching Whisper.

Delete files in `data/debug/` once debugging is finished.
"""

from __future__ import annotations

import logging
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def save_debug_wav(
    audio: np.ndarray,
    sample_rate: int,
    output_dir: str | Path,
    chunk_seq: int,
) -> Path:
    """Write a 16-bit mono PCM WAV file and return its path."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
    filename = f"seg_{stamp}_seq{chunk_seq}.wav"
    out_path = target_dir / filename

    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    pcm16 = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())

    logger.warning(
        "DEBUG-ONLY WAV saved (%d samples @ %d Hz): %s — remember to delete data/debug/*.wav after debugging",
        samples.size,
        sample_rate,
        out_path,
    )
    return out_path
