"""Speech-to-text wrapper using faster-whisper.

Supports:
- Configurable model size ("tiny", "base", "small") defaulting to "base".
- Restricted language detection over allowed_languages (default: ["en", "hi", "pa"])
  using a single encoder pass, OR a fixed per-profile language ("en", "hi", "pa").
- Optional initial_prompt and hotwords biasing from registered names.

Note on limitations:
Whisper is still weak on short, isolated proper nouns and names — especially Hindi,
Punjabi, and Hinglish names spoken quickly or in background noise. That is why
Method A adds fuzzy/phonetic matching and Phase 6 adds audio-embedding comparison
against enrolled recordings (Method B).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Protocol, Sequence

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
    raw_language: str | None = None
    raw_language_probability: float = 0.0
    restricted_language_probs: dict[str, float] = field(default_factory=dict)
    language_mode: str = "auto_restricted"
    used_hotwords: bool = False
    used_initial_prompt: bool = False


class SttEngine(Protocol):
    """Protocol for speech-to-text engines (enables fast unit-test fakes)."""

    @property
    def is_ready(self) -> bool: ...

    @property
    def load_error(self) -> str | None: ...

    @property
    def model_label(self) -> str: ...

    @property
    def model_size(self) -> str: ...

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language_mode: str = "auto_restricted",
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> TranscriptResult: ...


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
    def model_size(self) -> str:
        return self._config.model_size

    @property
    def model_label(self) -> str:
        return (
            f"faster-whisper:{self._config.model_size} "
            f"({self._config.device}/{self._config.compute_type})"
        )

    def load(self, model_size: str | None = None, beam_size: int | None = None) -> None:
        """Load (or reload) the Whisper model into memory cleanly."""
        if model_size is not None:
            self._config.model_size = model_size
        if beam_size is not None:
            self._config.beam_size = beam_size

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

    def _transcribe_restricted_single_pass(
        self,
        samples: np.ndarray,
        allowed_languages: Sequence[str],
        initial_prompt: str | None,
        hotwords: str | None,
    ) -> tuple[list[object], str, float, str, float, dict[str, float]]:
        """Encode audio once, pick best language in `allowed_languages`, then decode."""
        from faster_whisper.tokenizer import Tokenizer
        from faster_whisper.transcribe import (
            TranscriptionOptions,
            get_suppressed_tokens,
            pad_or_trim,
        )

        model = self._model
        features = model.feature_extractor(samples)

        # If clip exceeds a single 30s encoder window or model is English-only, use standard path.
        if (
            not model.model.is_multilingual
            or features.shape[-1] > model.feature_extractor.nb_max_frames
        ):
            segs, info = model.transcribe(
                samples,
                language="en" if not model.model.is_multilingual else None,
                beam_size=self._config.beam_size,
                best_of=self._config.best_of,
                condition_on_previous_text=self._config.condition_on_previous_text,
                no_speech_threshold=self._config.no_speech_threshold,
                initial_prompt=initial_prompt,
                hotwords=hotwords,
                vad_filter=False,
            )
            seg_list = list(segs)
            lang = getattr(info, "language", "en") or "en"
            prob = float(getattr(info, "language_probability", 1.0) or 1.0)
            return seg_list, lang, prob, lang, prob, {lang: round(prob, 4)}

        encoder_output = model.encode(
            pad_or_trim(features[..., : model.feature_extractor.nb_max_frames])
        )
        raw_results = model.model.detect_language(encoder_output)[0]
        all_probs = [(token[2:-2], float(prob)) for token, prob in raw_results]
        raw_lang, raw_prob = all_probs[0]

        allowed_set = set(allowed_languages)
        restricted = [(lang, prob) for lang, prob in all_probs if lang in allowed_set]
        if restricted:
            restricted.sort(key=lambda item: item[1], reverse=True)
            chosen_lang, chosen_prob = restricted[0]
            restricted_map = {lang: round(prob, 4) for lang, prob in restricted}
        else:
            chosen_lang, chosen_prob = raw_lang, raw_prob
            restricted_map = {raw_lang: round(raw_prob, 4)}

        tokenizer = Tokenizer(
            model.hf_tokenizer,
            model.model.is_multilingual,
            task="transcribe",
            language=chosen_lang,
        )
        options = TranscriptionOptions(
            beam_size=self._config.beam_size,
            best_of=self._config.best_of,
            patience=1,
            length_penalty=1,
            repetition_penalty=1,
            no_repeat_ngram_size=0,
            log_prob_threshold=-1.0,
            no_speech_threshold=self._config.no_speech_threshold,
            compression_ratio_threshold=2.4,
            condition_on_previous_text=self._config.condition_on_previous_text,
            prompt_reset_on_temperature=0.5,
            temperatures=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            initial_prompt=initial_prompt,
            prefix=None,
            suppress_blank=True,
            suppress_tokens=get_suppressed_tokens(tokenizer, [-1]),
            without_timestamps=False,
            max_initial_timestamp=1.0,
            word_timestamps=False,
            prepend_punctuations="\"'“¿([{-",
            append_punctuations="\"'.。,，!！?？:：”)]}、",
            multilingual=False,
            max_new_tokens=None,
            clip_timestamps="0",
            hallucination_silence_threshold=None,
            hotwords=hotwords,
        )
        seg_list = list(
            model.generate_segments(
                features,
                tokenizer,
                options,
                log_progress=False,
                encoder_output=encoder_output,
            )
        )
        return seg_list, chosen_lang, chosen_prob, raw_lang, raw_prob, restricted_map

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language_mode: str = "auto_restricted",
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> TranscriptResult:
        """Transcribe a 16 kHz mono float32 speech segment."""
        if self._model is None:
            raise RuntimeError(self._load_error or "Whisper model is not loaded")

        if sample_rate != 16000:
            raise ValueError(f"Expected 16000 Hz audio, got {sample_rate} Hz")

        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return TranscriptResult(
                text="",
                language=None,
                language_probability=0.0,
                stt_ms=0.0,
                language_mode=language_mode,
            )

        effective_prompt = initial_prompt if self._config.use_initial_prompt else None
        effective_hotwords = hotwords if self._config.use_hotwords else None

        t0 = time.perf_counter()
        if language_mode in set(self._config.allowed_languages):
            segments, info = self._model.transcribe(
                samples,
                language=language_mode,
                beam_size=self._config.beam_size,
                best_of=self._config.best_of,
                condition_on_previous_text=self._config.condition_on_previous_text,
                no_speech_threshold=self._config.no_speech_threshold,
                initial_prompt=effective_prompt,
                hotwords=effective_hotwords,
                vad_filter=False,
            )
            seg_list = list(segments)
            chosen_lang = getattr(info, "language", language_mode) or language_mode
            chosen_prob = float(getattr(info, "language_probability", 1.0) or 1.0)
            raw_lang = chosen_lang
            raw_prob = chosen_prob
            restricted_map = {chosen_lang: round(chosen_prob, 4)}
        else:
            (
                seg_list,
                chosen_lang,
                chosen_prob,
                raw_lang,
                raw_prob,
                restricted_map,
            ) = self._transcribe_restricted_single_pass(
                samples=samples,
                allowed_languages=self._config.allowed_languages,
                initial_prompt=effective_prompt,
                hotwords=effective_hotwords,
            )

        text = " ".join(
            seg.text.strip()
            for seg in seg_list
            if seg.text.strip()
            and float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            <= self._config.no_speech_threshold
        ).strip()
        stt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        logger.info(
            "STT segment: model=%s mode=%s lang=%s (prob=%.3f) raw_lang=%s (raw_prob=%.3f) restricted=%s stt_ms=%.1f text=%r",
            self._config.model_size,
            language_mode,
            chosen_lang,
            chosen_prob,
            raw_lang,
            raw_prob,
            restricted_map,
            stt_ms,
            text,
        )

        return TranscriptResult(
            text=text,
            language=chosen_lang,
            language_probability=round(chosen_prob, 4),
            stt_ms=stt_ms,
            raw_language=raw_lang,
            raw_language_probability=round(raw_prob, 4),
            restricted_language_probs=restricted_map,
            language_mode=language_mode,
            used_hotwords=bool(effective_hotwords),
            used_initial_prompt=bool(effective_prompt),
        )
