"""Typed configuration loader for Attention Router."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


class AudioConfig(BaseModel):
    """Audio capture and in-memory ring buffer settings."""

    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    chunk_duration_ms: int = Field(default=500, ge=100, le=2000)
    ring_buffer_seconds: float = Field(default=15.0, ge=2.0, le=60.0)
    max_queue_size: int = Field(default=32, ge=1, le=500)


class VadConfig(BaseModel):
    """Silero VAD segmentation thresholds."""

    threshold: float = Field(default=0.58, ge=0.05, le=0.95)
    neg_threshold: float = Field(default=0.40, ge=0.01, le=0.90)
    min_speech_ms: int = Field(default=240, ge=64, le=2000)
    min_silence_ms: int = Field(default=350, ge=100, le=3000)
    speech_pad_ms: int = Field(default=120, ge=0, le=500)
    max_speech_seconds: float = Field(default=8.0, ge=1.0, le=30.0)
    min_rms: float = Field(default=0.004, ge=0.0, le=0.2)
    use_onnx: bool = Field(default=True)


class SttConfig(BaseModel):
    """faster-whisper transcription settings."""

    model_size: str = Field(default="base")
    device: str = Field(default="cpu")
    compute_type: str = Field(default="int8")
    beam_size: int = Field(default=1, ge=1, le=10)
    best_of: int = Field(default=1, ge=1, le=10)
    condition_on_previous_text: bool = Field(default=False)
    no_speech_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    allowed_languages: list[str] = Field(default_factory=lambda: ["en", "hi", "pa"])
    use_hotwords: bool = Field(default=True)
    use_initial_prompt: bool = Field(default=True)
    cpu_threads: int = Field(default=0, ge=0, le=64)
    download_root: str | None = Field(default=None)


class ProfileConfig(BaseModel):
    """Local JSON user profile and event log persistence settings."""

    data_dir: str = Field(default="data/profiles")
    default_profile_id: str = Field(default="default")
    event_log_path: str = Field(default="data/events.jsonl")


class NameMatchingConfig(BaseModel):
    """Method A fuzzy + phonetic + Double Metaphone thresholds and weights."""

    raw_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    phonetic_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    skeleton_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    metaphone_weight: float = Field(default=0.20, ge=0.0, le=1.0)
    phonetic_exact_floor: float = Field(default=0.90, ge=0.5, le=1.0)
    threshold_at_min_sensitivity: float = Field(default=0.78, ge=0.3, le=0.99)
    threshold_at_max_sensitivity: float = Field(default=0.48, ge=0.2, le=0.95)
    max_ngram_words: int = Field(default=3, ge=1, le=5)
    min_candidate_chars: int = Field(default=2, ge=1, le=6)


class AudioMatchingConfig(BaseModel):
    """Experimental Method B (Wav2Vec2 + subsequence DTW) thresholds and weights."""

    enabled: bool = Field(default=True)
    layer_index: int = Field(default=8, ge=0, le=11)
    sim_floor: float = Field(default=0.55, ge=0.0, le=0.95)
    sim_ceil: float = Field(default=0.88, ge=0.2, le=1.0)
    threshold_at_min_sensitivity: float = Field(default=0.78, ge=0.3, le=0.99)
    threshold_at_max_sensitivity: float = Field(default=0.48, ge=0.2, le=0.95)
    combined_text_weight: float = Field(default=0.60, ge=0.0, le=1.0)
    combined_audio_weight: float = Field(default=0.40, ge=0.0, le=1.0)
    combined_threshold: float = Field(default=0.58, ge=0.2, le=0.95)
    trim_rms_ratio: float = Field(default=0.15, ge=0.01, le=0.5)
    max_samples_per_name: int = Field(default=5, ge=1, le=10)


class RepetitionConfig(BaseModel):
    """Repetition detector thresholds (~5 s window)."""

    window_seconds: float = Field(default=5.0, ge=1.0, le=20.0)
    min_text_score: float = Field(default=0.50, ge=0.1, le=0.95)
    min_audio_score: float = Field(default=0.55, ge=0.1, le=0.95)
    strong_fuzzy_margin: float = Field(default=0.18, ge=0.0, le=0.5)


class LoudnessConfig(BaseModel):
    """Rolling ambient room baseline thresholds for dB-based raised-voice detection."""

    window_chunks: int = Field(default=60, ge=5, le=300)
    baseline_percentile: float = Field(default=40.0, ge=10.0, le=80.0)
    raised_voice_db: float = Field(default=8.0, ge=2.0, le=25.0)
    min_reliable_seconds: float = Field(default=5.0, ge=0.5, le=30.0)
    min_baseline_rms: float = Field(default=0.004, ge=0.0005, le=0.1)
    min_segment_rms: float = Field(default=0.005, ge=0.0005, le=0.2)
    chunk_duration_seconds: float = Field(default=0.5, ge=0.1, le=2.0)


class SoundEventsConfig(BaseModel):
    """YAMNet critical sound detector settings with per-class thresholds & cooldowns."""

    enabled: bool = Field(default=True)
    model_dir: str = Field(default="data/models/yamnet")
    score_ceil: float = Field(default=0.65, ge=0.2, le=1.0)
    non_speech_rms_trigger: float = Field(default=0.03, ge=0.005, le=0.5)
    non_speech_cooldown_seconds: float = Field(default=1.5, ge=0.2, le=10.0)
    per_class_thresholds: dict[str, float] = Field(
        default_factory=lambda: {
            "alarm": 0.30,
            "siren": 0.30,
            "shout_yell": 0.35,
            "door_knock": 0.45,
        }
    )
    per_class_cooldown_seconds: dict[str, float] = Field(
        default_factory=lambda: {
            "alarm": 8.0,
            "siren": 8.0,
            "shout_yell": 5.0,
            "door_knock": 6.0,
        }
    )
    classes: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "alarm": ["Alarm", "Alarm clock", "Smoke detector, smoke alarm", "Fire alarm", "Buzzer"],
            "siren": [
                "Siren",
                "Civil defense siren",
                "Police car (siren)",
                "Ambulance (siren)",
                "Fire engine, fire truck (siren)",
            ],
            "shout_yell": ["Shout", "Yell", "Screaming"],
            "door_knock": ["Knock", "Doorbell"],
        }
    )


class DebugConfig(BaseModel):
    """DEBUG-ONLY audio capture settings (disabled by default)."""

    save_audio: bool = Field(default=False)
    audio_dir: str = Field(default="data/debug")


class ServerConfig(BaseModel):
    """FastAPI server settings."""

    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )


class AppConfig(BaseSettings):
    """Top-level Attention Router configuration."""

    model_config = SettingsConfigDict(
        env_prefix="AR_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VadConfig = Field(default_factory=VadConfig)
    stt: SttConfig = Field(default_factory=SttConfig)
    profile: ProfileConfig = Field(default_factory=ProfileConfig)
    name_matching: NameMatchingConfig = Field(default_factory=NameMatchingConfig)
    audio_matching: AudioMatchingConfig = Field(default_factory=AudioMatchingConfig)
    repetition: RepetitionConfig = Field(default_factory=RepetitionConfig)
    loudness: LoudnessConfig = Field(default_factory=LoudnessConfig)
    sound_events: SoundEventsConfig = Field(default_factory=SoundEventsConfig)
    debug: DebugConfig = Field(default_factory=DebugConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load configuration from YAML file merged with environment overrides."""
    path = config_path or DEFAULT_CONFIG_PATH
    raw_data: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
            if isinstance(loaded, dict):
                raw_data = loaded

    cfg = AppConfig(**raw_data)

    flat_debug = os.environ.get("AR_DEBUG_SAVE_AUDIO")
    if flat_debug is not None:
        cfg.debug.save_audio = flat_debug.strip().lower() in {"1", "true", "yes", "on"}

    return cfg
