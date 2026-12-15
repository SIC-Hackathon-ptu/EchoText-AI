"""Method B (Experimental): Audio enrollment matching using Wav2Vec2 + Subsequence DTW.

Model choice:
Uses Meta AI's pretrained `Wav2Vec 2.0 Base` (`torchaudio.pipelines.WAV2VEC2_BASE`,
95M parameters pretrained on 960h LibriSpeech). Unlike pure speaker-verification
models (ECAPA-TDNN / GE2E) that ignore *what* word was spoken, Wav2Vec2 intermediate
transformer layers (layer 8, 50 Hz frames, 768-dim) capture phonetic-acoustic
structure while still remaining lightweight (~85-120 ms on laptop CPU).

Important limitations (be honest in UI and README):
- EXPERIMENTAL: audio enrollment matching is speaker-dependent (works best for the
  same speaker who recorded the 3-5 samples) and degrades noticeably in background noise.
- Only runs when the user has explicitly recorded enrollment samples.
"""

from __future__ import annotations

import logging
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from backend.config import AudioMatchingConfig
from backend.profile.store import ProfileStore, UserProfile

logger = logging.getLogger(__name__)


def audio_sensitivity_to_threshold(
    sensitivity: float, config: AudioMatchingConfig
) -> float:
    """Map user sensitivity [0, 1] to Method B calibrated score threshold."""
    s = max(0.0, min(1.0, float(sensitivity)))
    hi = config.threshold_at_min_sensitivity
    lo = config.threshold_at_max_sensitivity
    return round(hi - s * (hi - lo), 4)


def trim_silence(
    audio: np.ndarray,
    sample_rate: int = 16000,
    rms_ratio: float = 0.15,
    frame_ms: int = 20,
    pad_frames: int = 2,
) -> np.ndarray:
    """Trim leading and trailing low-energy silence from an enrolled name sample."""
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        return samples

    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    n_frames = samples.size // frame_len
    if n_frames <= 2:
        return samples

    framed = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(np.square(framed), axis=1))
    peak_rms = float(np.max(frame_rms))
    if peak_rms <= 1e-6:
        return samples

    active = np.where(frame_rms >= peak_rms * rms_ratio)[0]
    if active.size == 0:
        return samples

    start_idx = max(0, int(active[0]) - pad_frames) * frame_len
    end_idx = min(n_frames, int(active[-1]) + 1 + pad_frames) * frame_len
    trimmed = samples[start_idx:end_idx]
    return trimmed if trimmed.size >= frame_len else samples


def save_pcm16_wav(path: Path, audio: np.ndarray, sample_rate: int = 16000) -> float:
    """Save float32 audio as 16 kHz mono PCM16 WAV and return duration in ms."""
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    pcm16 = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return round((samples.size / float(sample_rate)) * 1000.0, 2)


def load_pcm16_wav(path: Path) -> tuple[np.ndarray, int]:
    """Load a mono/stereo PCM16 WAV file as float32 [-1, 1] and sample rate."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    raw = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        raw = raw.reshape(-1, ch).mean(axis=1)
    return raw, sr


def l2_normalize_frames(frames: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D array [T, D] along axis -1."""
    arr = np.asarray(frames, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return arr / norms


def subsequence_dtw_cosine(
    template_emb: np.ndarray,
    segment_emb: np.ndarray,
) -> float:
    """Compute best path-normalized subsequence cosine similarity in [-1, 1].

    Finds the best alignment of the enrolled `template_emb` [T_a, D] anywhere
    inside the incoming `segment_emb` [T_b, D] so short names inside longer
    sentences still align cleanly.
    """
    a = l2_normalize_frames(template_emb)
    b = l2_normalize_frames(segment_emb)
    ta, tb = a.shape[0], b.shape[0]
    if ta == 0 or tb == 0:
        return 0.0
    if ta == 1:
        return float(np.max(a @ b.T))

    sim = a @ b.T  # [ta, tb]
    neg_inf = -1e9
    dp_sum = np.full((ta, tb), neg_inf, dtype=np.float32)
    dp_len = np.ones((ta, tb), dtype=np.int32)

    dp_sum[0, :] = sim[0, :]
    dp_len[0, :] = 1

    for i in range(1, ta):
        for j in range(tb):
            best_val = neg_inf
            best_len = 1
            # Diagonal (1, 1)
            if j > 0 and dp_sum[i - 1, j - 1] > neg_inf / 2:
                cand = dp_sum[i - 1, j - 1] / dp_len[i - 1, j - 1]
                if cand > best_val:
                    best_val = cand
                    best_len = dp_len[i - 1, j - 1] + 1
                    best_sum = dp_sum[i - 1, j - 1]
            # Vertical (1, 0): template stretches over 1 segment frame
            if dp_sum[i - 1, j] > neg_inf / 2:
                cand = dp_sum[i - 1, j] / dp_len[i - 1, j]
                if cand > best_val:
                    best_val = cand
                    best_len = dp_len[i - 1, j] + 1
                    best_sum = dp_sum[i - 1, j]
            # Horizontal (0, 1): segment frame stretches (capped implicitly by better avg)
            if j > 0 and dp_sum[i, j - 1] > neg_inf / 2:
                cand = dp_sum[i, j - 1] / dp_len[i, j - 1]
                if cand > best_val:
                    best_val = cand
                    best_len = dp_len[i, j - 1] + 1
                    best_sum = dp_sum[i, j - 1]

            if best_val > neg_inf / 2:
                dp_sum[i, j] = best_sum + sim[i, j]
                dp_len[i, j] = best_len

    avgs = dp_sum[ta - 1, :] / np.maximum(dp_len[ta - 1, :], 1)
    return float(np.max(avgs))


def calibrate_similarity(raw_cos: float, config: AudioMatchingConfig) -> float:
    """Map raw cosine similarity to calibrated [0.0, 1.0] confidence score."""
    span = max(1e-4, config.sim_ceil - config.sim_floor)
    return round(float(np.clip((raw_cos - config.sim_floor) / span, 0.0, 1.0)), 4)


class AudioEmbedder(Protocol):
    """Protocol for extracting frame-level speech embeddings [T, D]."""

    @property
    def is_ready(self) -> bool: ...

    @property
    def load_error(self) -> str | None: ...

    @property
    def model_label(self) -> str: ...

    def extract(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray: ...


class Wav2Vec2Embedder:
    """Pretrained torchaudio WAV2VEC2_BASE feature extractor (layer 8, 50 Hz)."""

    def __init__(self, layer_index: int = 8) -> None:
        self._layer_index = layer_index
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
        return f"torchaudio:WAV2VEC2_BASE (layer {self._layer_index})"

    def load(self) -> None:
        """Load pretrained Wav2Vec2 Base weights (cached after first download)."""
        try:
            import torchaudio

            bundle = torchaudio.pipelines.WAV2VEC2_BASE
            self._model = bundle.get_model().eval()
            self._load_error = None
            logger.info("Loaded Method B embedder: %s", self.model_label)
        except Exception as exc:  # noqa: BLE001
            self._model = None
            self._load_error = (
                f"Failed to load Wav2Vec2 Base model: {exc}. "
                "Method B (experimental) requires downloading WAV2VEC2_BASE weights once."
            )
            logger.exception("Wav2Vec2 load failed")

    def extract(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Return L2-normalized [T, 768] embeddings for 16 kHz mono float32 audio."""
        if self._model is None:
            self.load()
        if self._model is None:
            raise RuntimeError(self._load_error or "Wav2Vec2 model is not ready")
        if sample_rate != 16000:
            raise ValueError(f"Expected 16000 Hz audio, got {sample_rate} Hz")

        import torch

        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size < 400:
            return np.zeros((0, 768), dtype=np.float32)

        tensor = torch.from_numpy(samples).unsqueeze(0)
        with torch.inference_mode():
            layers, _ = self._model.extract_features(
                tensor, num_layers=self._layer_index + 1
            )
        emb = layers[-1].squeeze(0).cpu().numpy().astype(np.float32)
        return l2_normalize_frames(emb)


@dataclass(frozen=True)
class AudioMatchResult:
    """Method B (Experimental) match result for one registered name."""

    name_id: str
    canonical_name: str
    score: float
    raw_cosine: float
    passed_threshold: bool
    threshold_used: float
    sample_count: int
    best_sample_filename: str
    method: str = "audio_wav2vec2_dtw"
    experimental: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "name_id": self.name_id,
            "canonical_name": self.canonical_name,
            "score": round(self.score, 4),
            "raw_cosine": round(self.raw_cosine, 4),
            "passed_threshold": self.passed_threshold,
            "threshold_used": round(self.threshold_used, 4),
            "sample_count": self.sample_count,
            "best_sample_filename": self.best_sample_filename,
            "method": self.method,
            "experimental": self.experimental,
        }


class AudioEnrollmentMatcher:
    """Manages enrolled name embeddings and compares live segments against them."""

    def __init__(
        self,
        config: AudioMatchingConfig,
        embedder: AudioEmbedder | None = None,
    ) -> None:
        self._config = config
        self._embedder = embedder or Wav2Vec2Embedder(layer_index=config.layer_index)
        # Cache sample embeddings keyed by absolute WAV path string.
        self._embedding_cache: dict[str, np.ndarray] = {}

    @property
    def model_label(self) -> str:
        return self._embedder.model_label

    @property
    def is_ready(self) -> bool:
        return self._embedder.is_ready

    @property
    def load_error(self) -> str | None:
        return self._embedder.load_error

    def warm_up(self) -> None:
        if hasattr(self._embedder, "load") and not self._embedder.is_ready:
            self._embedder.load()

    def _get_sample_embedding(self, wav_path: Path) -> np.ndarray | None:
        key = str(wav_path.resolve())
        npy_path = wav_path.with_suffix(".npy")

        if key in self._embedding_cache:
            return self._embedding_cache[key]

        if npy_path.exists():
            try:
                emb = np.load(str(npy_path)).astype(np.float32)
                if emb.ndim == 2 and emb.shape[0] > 0:
                    self._embedding_cache[key] = emb
                    return emb
            except Exception:  # noqa: BLE001
                pass

        if not wav_path.exists():
            return None

        audio, sr = load_pcm16_wav(wav_path)
        trimmed = trim_silence(audio, sample_rate=sr, rms_ratio=self._config.trim_rms_ratio)
        emb = self._embedder.extract(trimmed, sample_rate=sr)
        if emb.shape[0] == 0:
            return None

        np.save(str(npy_path), emb)
        self._embedding_cache[key] = emb
        return emb

    def precompute_sample(self, wav_path: Path) -> np.ndarray:
        """Compute and cache embedding immediately when a user records a sample."""
        key = str(wav_path.resolve())
        self._embedding_cache.pop(key, None)
        emb = self._get_sample_embedding(wav_path)
        if emb is None:
            raise ValueError("Recorded sample was too short or silent to extract features")
        return emb

    def invalidate_sample(self, wav_path: Path) -> None:
        key = str(wav_path.resolve())
        self._embedding_cache.pop(key, None)
        npy_path = wav_path.with_suffix(".npy")
        if npy_path.exists():
            npy_path.unlink(missing_ok=True)

    def has_any_samples(self, profile: UserProfile) -> bool:
        return any(len(n.audio_samples) > 0 for n in profile.names)

    def match_segment(
        self,
        audio: np.ndarray,
        sample_rate: int,
        profile: UserProfile,
        store: ProfileStore,
    ) -> tuple[list[AudioMatchResult], float]:
        """Compare a live speech segment against all enrolled samples.

        Returns `(results_sorted_desc, audio_match_ms)`.
        """
        if not self._config.enabled or not self.has_any_samples(profile):
            return [], 0.0

        t0 = time.perf_counter()
        seg_emb = self._embedder.extract(audio, sample_rate=sample_rate)
        if seg_emb.shape[0] == 0:
            return [], round((time.perf_counter() - t0) * 1000.0, 2)

        threshold = audio_sensitivity_to_threshold(profile.sensitivity, self._config)
        results: list[AudioMatchResult] = []

        for entry in profile.names:
            if not entry.audio_samples:
                continue
            samples_dir = store.samples_dir_for(profile.profile_id, entry.id)
            best_score = -1.0
            best_cos = -1.0
            best_file = ""
            valid_count = 0

            for sample_meta in entry.audio_samples:
                wav_path = samples_dir / sample_meta.filename
                tmpl_emb = self._get_sample_embedding(wav_path)
                if tmpl_emb is None:
                    continue
                valid_count += 1
                cos_val = subsequence_dtw_cosine(tmpl_emb, seg_emb)
                score = calibrate_similarity(cos_val, self._config)
                if score > best_score:
                    best_score = score
                    best_cos = cos_val
                    best_file = sample_meta.filename

            if valid_count > 0:
                results.append(
                    AudioMatchResult(
                        name_id=entry.id,
                        canonical_name=entry.canonical,
                        score=round(best_score, 4),
                        raw_cosine=round(best_cos, 4),
                        passed_threshold=best_score >= threshold,
                        threshold_used=threshold,
                        sample_count=valid_count,
                        best_sample_filename=best_file,
                    )
                )

        results.sort(key=lambda r: r.score, reverse=True)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return results, elapsed_ms
