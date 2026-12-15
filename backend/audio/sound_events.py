"""YAMNet TFLite critical sound detector (alarm, siren, shout/yell, door knock).

Uses Google's pretrained YAMNet TFLite model (~3.7 MB) via `ai-edge-litert`
(`Interpreter`) on 16 kHz mono float32 audio in 0.975 s (15600-sample) frames.
Applies per-category confidence thresholds and per-category cooldowns to limit
false triggers from typing, clapping, or coughing.
"""

from __future__ import annotations

import csv
import logging
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from backend.config import SoundEventsConfig

logger = logging.getLogger(__name__)

YAMNET_FRAME_SAMPLES = 15600  # 0.975 s @ 16 kHz
YAMNET_HOP_SAMPLES = 7680     # 0.48 s hop
YAMNET_TFLITE_URL = (
    "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite"
)
YAMNET_CLASS_MAP_URL = (
    "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
)


@dataclass(frozen=True)
class CriticalSoundResult:
    """Detected critical non-speech / urgent sound event."""

    detected: bool
    label: str | None          # alarm | siren | shout_yell | door_knock
    yamnet_class: str | None   # specific AudioSet display_name
    raw_score: float
    calibrated_score: float
    category_scores: dict[str, float]
    suppressed_by_cooldown: bool = False
    threshold_used: float = 0.0


class SoundEventDetector(Protocol):
    """Protocol for critical sound detection (enables fast unit-test fakes)."""

    @property
    def is_ready(self) -> bool: ...

    @property
    def load_error(self) -> str | None: ...

    def detect(self, audio: np.ndarray, sample_rate: int = 16000) -> CriticalSoundResult: ...


class YamnetCriticalSoundDetector:
    """Offline YAMNet TFLite detector with per-class thresholds & cooldowns."""

    def __init__(
        self,
        config: SoundEventsConfig | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._config = config or SoundEventsConfig()
        self._clock = clock or time.monotonic
        self._interpreter = None
        self._input_index: int = 0
        self._output_index: int = 0
        self._category_indices: dict[str, list[tuple[int, str]]] = {}
        self._last_triggered_at: dict[str, float] = {}
        self._load_error: str | None = None

    @property
    def is_ready(self) -> bool:
        return self._interpreter is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def reset_cooldowns(self) -> None:
        self._last_triggered_at.clear()

    def _ensure_model_files(self) -> tuple[Path, Path]:
        model_dir = Path(self._config.model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        tflite_path = model_dir / "yamnet.tflite"
        csv_path = model_dir / "yamnet_class_map.csv"

        if not tflite_path.exists():
            logger.info("Downloading YAMNet TFLite model to %s...", tflite_path)
            urllib.request.urlretrieve(YAMNET_TFLITE_URL, tflite_path)
        if not csv_path.exists():
            logger.info("Downloading YAMNet class map to %s...", csv_path)
            urllib.request.urlretrieve(YAMNET_CLASS_MAP_URL, csv_path)
        return tflite_path, csv_path

    def load(self) -> None:
        """Load YAMNet TFLite interpreter and map target critical sound class indices."""
        if not self._config.enabled:
            self._load_error = "Critical sound detection disabled in config."
            return
        try:
            from ai_edge_litert.interpreter import Interpreter

            tflite_path, csv_path = self._ensure_model_files()

            name_to_idx: dict[str, int] = {}
            with csv_path.open("r", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    name_to_idx[row["display_name"].strip()] = int(row["index"])

            cat_indices: dict[str, list[tuple[int, str]]] = {}
            for cat, class_names in self._config.classes.items():
                mapped: list[tuple[int, str]] = []
                for cname in class_names:
                    idx = name_to_idx.get(cname)
                    if idx is not None:
                        mapped.append((idx, cname))
                cat_indices[cat] = mapped

            interp = Interpreter(model_path=str(tflite_path))
            interp.allocate_tensors()
            inp = interp.get_input_details()[0]
            out = interp.get_output_details()[0]

            self._interpreter = interp
            self._input_index = int(inp["index"])
            self._output_index = int(out["index"])
            self._category_indices = cat_indices
            self._load_error = None
            logger.info("Loaded YAMNet TFLite (%d categories)", len(cat_indices))
        except Exception as exc:  # noqa: BLE001
            self._interpreter = None
            self._load_error = f"Failed to load YAMNet TFLite: {exc}"
            logger.exception("YAMNet TFLite load failed")

    def _threshold_for(self, category: str) -> float:
        return float(self._config.per_class_thresholds.get(category, 0.35))

    def _cooldown_for(self, category: str) -> float:
        return float(self._config.per_class_cooldown_seconds.get(category, 6.0))

    def _calibrate(self, raw_prob: float, threshold: float) -> float:
        if raw_prob < threshold:
            return 0.0
        span = max(1e-4, self._config.score_ceil - threshold)
        norm = min(1.0, (raw_prob - threshold) / span)
        return round(0.55 + 0.45 * norm, 4)

    def detect(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        apply_cooldown: bool = True,
    ) -> CriticalSoundResult:
        """Run YAMNet over 0.975 s windows with per-class thresholds & cooldown."""
        if not self._config.enabled:
            return CriticalSoundResult(False, None, None, 0.0, 0.0, {})
        if self._interpreter is None:
            self.load()
        if self._interpreter is None:
            return CriticalSoundResult(False, None, None, 0.0, 0.0, {})
        if sample_rate != 16000:
            raise ValueError(f"YAMNet requires 16000 Hz audio, got {sample_rate} Hz")

        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return CriticalSoundResult(False, None, None, 0.0, 0.0, {})

        windows: list[np.ndarray] = []
        if samples.size <= YAMNET_FRAME_SAMPLES:
            padded = np.zeros(YAMNET_FRAME_SAMPLES, dtype=np.float32)
            padded[: samples.size] = samples
            windows.append(padded)
        else:
            for start in range(0, samples.size - YAMNET_FRAME_SAMPLES + 1, YAMNET_HOP_SAMPLES):
                windows.append(samples[start : start + YAMNET_FRAME_SAMPLES])
            last_start = samples.size - YAMNET_FRAME_SAMPLES
            if last_start % YAMNET_HOP_SAMPLES != 0:
                windows.append(samples[last_start:])

        best_cat_scores: dict[str, float] = {cat: 0.0 for cat in self._category_indices}
        best_class_for_cat: dict[str, str] = {}

        for win in windows:
            self._interpreter.set_tensor(self._input_index, win.astype(np.float32))
            self._interpreter.invoke()
            scores = self._interpreter.get_tensor(self._output_index).reshape(-1)
            for cat, pairs in self._category_indices.items():
                for idx, cname in pairs:
                    val = float(scores[idx])
                    if val > best_cat_scores[cat]:
                        best_cat_scores[cat] = val
                        best_class_for_cat[cat] = cname

        # Pick strongest category relative to its own threshold
        candidates: list[tuple[float, str, float, float]] = []
        for cat, raw_prob in best_cat_scores.items():
            thresh = self._threshold_for(cat)
            cal = self._calibrate(raw_prob, thresh)
            if cal > 0.0:
                candidates.append((cal, cat, raw_prob, thresh))

        if not candidates:
            return CriticalSoundResult(
                detected=False,
                label=None,
                yamnet_class=None,
                raw_score=round(max(best_cat_scores.values(), default=0.0), 4),
                calibrated_score=0.0,
                category_scores={k: round(v, 4) for k, v in best_cat_scores.items()},
            )

        candidates.sort(key=lambda item: item[0], reverse=True)
        calibrated, top_cat, top_raw, thresh_used = candidates[0]

        now = float(self._clock())
        cooldown_s = self._cooldown_for(top_cat)
        last_ts = self._last_triggered_at.get(top_cat)
        if apply_cooldown and last_ts is not None and (now - last_ts) < cooldown_s:
            return CriticalSoundResult(
                detected=False,
                label=top_cat,
                yamnet_class=best_class_for_cat.get(top_cat),
                raw_score=round(top_raw, 4),
                calibrated_score=0.0,
                category_scores={k: round(v, 4) for k, v in best_cat_scores.items()},
                suppressed_by_cooldown=True,
                threshold_used=thresh_used,
            )

        if apply_cooldown:
            self._last_triggered_at[top_cat] = now

        return CriticalSoundResult(
            detected=True,
            label=top_cat,
            yamnet_class=best_class_for_cat.get(top_cat),
            raw_score=round(top_raw, 4),
            calibrated_score=calibrated,
            category_scores={k: round(v, 4) for k, v in best_cat_scores.items()},
            suppressed_by_cooldown=False,
            threshold_used=thresh_used,
        )
