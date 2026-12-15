"""Noise-mixing helper script for creating noisy evaluation WAVs at a chosen SNR (dB).

Example (DEMAND or MUSAN noise):
  python -m backend.eval.mix_noise \
    --clean-dir data/eval_clips/test \
    --noise-dir data/noise/DEMAND \
    --output-dir data/eval_clips_snr10/test \
    --snr-db 10 \
    --seed 42
"""

from __future__ import annotations

import argparse
import logging
import random
import wave
from pathlib import Path

import numpy as np

from backend.eval.modes import load_wav_16k_mono

logger = logging.getLogger(__name__)


def _save_wav_16k_mono(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16.tobytes())


def mix_clean_and_noise(
    clean: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    rng: random.Random | None = None,
) -> tuple[np.ndarray, bool]:
    """Mix `clean` and `noise` at `snr_db`; returns `(mixed_audio, was_headroom_scaled)`."""
    clean_arr = np.asarray(clean, dtype=np.float32).reshape(-1)
    noise_arr = np.asarray(noise, dtype=np.float32).reshape(-1)
    if clean_arr.size == 0:
        return clean_arr, False
    if noise_arr.size == 0:
        return clean_arr.copy(), False

    # Tile noise if shorter than clean audio, then pick deterministic random slice.
    if noise_arr.size < clean_arr.size:
        repeats = int(np.ceil(clean_arr.size / float(noise_arr.size)))
        noise_arr = np.tile(noise_arr, repeats)

    max_start = noise_arr.size - clean_arr.size
    start = rng.randint(0, max_start) if (rng and max_start > 0) else 0
    noise_slice = noise_arr[start : start + clean_arr.size]

    rms_clean = float(np.sqrt(np.mean(np.square(clean_arr))))
    rms_noise = float(np.sqrt(np.mean(np.square(noise_slice))))
    if rms_clean <= 1e-8 or rms_noise <= 1e-8:
        return clean_arr.copy(), False

    target_noise_rms = rms_clean / (10.0 ** (snr_db / 20.0))
    scale = target_noise_rms / rms_noise
    mixed = clean_arr + scale * noise_slice

    peak = float(np.max(np.abs(mixed)))
    headroom_scaled = False
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
        headroom_scaled = True

    return mixed.astype(np.float32), headroom_scaled


def mix_folder(
    clean_dir: Path,
    noise_dir: Path,
    output_dir: Path,
    snr_db: float,
    seed: int = 42,
) -> int:
    """Mix all WAV files in `clean_dir` with WAV files in `noise_dir` at `snr_db`."""
    clean_files = sorted(clean_dir.rglob("*.wav"))
    noise_files = sorted(noise_dir.rglob("*.wav"))
    if not clean_files:
        raise FileNotFoundError(f"No clean WAV files found under {clean_dir}")
    if not noise_files:
        raise FileNotFoundError(f"No noise WAV files found under {noise_dir}")

    rng = random.Random(seed)
    count = 0
    for clean_path in clean_files:
        rel = clean_path.relative_to(clean_dir)
        out_path = output_dir / rel
        noise_path = rng.choice(noise_files)

        clean_audio, _ = load_wav_16k_mono(clean_path)
        noise_audio, _ = load_wav_16k_mono(noise_path)
        mixed, scaled = mix_clean_and_noise(clean_audio, noise_audio, snr_db=snr_db, rng=rng)
        _save_wav_16k_mono(out_path, mixed)
        count += 1
        if scaled:
            logger.info("Peak normalized %s to avoid clipping", out_path)

    return count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mix clean WAV clips with background noise (DEMAND/MUSAN) at a chosen SNR (dB)."
    )
    parser.add_argument("--clean-dir", type=Path, required=True, help="Clean WAV directory.")
    parser.add_argument("--noise-dir", type=Path, required=True, help="Noise WAV directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output mixed WAV directory.")
    parser.add_argument("--snr-db", type=float, required=True, help="Target SNR in dB (e.g. 10, 5, 0).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible noise selection.")
    args = parser.parse_args()

    try:
        written = mix_folder(
            clean_dir=args.clean_dir,
            noise_dir=args.noise_dir,
            output_dir=args.output_dir,
            snr_db=args.snr_db,
            seed=args.seed,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1

    print(f"Mixed {written} WAV clips at {args.snr_db:.1f} dB SNR -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
