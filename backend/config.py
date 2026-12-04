"""Typed configuration loader for Attention Router."""

from __future__ import annotations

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


class VadConfig(BaseModel):
    """Silero VAD segmentation thresholds."""

    threshold: float = Field(default=0.50, ge=0.05, le=0.95)
    neg_threshold: float = Field(default=0.35, ge=0.01, le=0.90)
    min_speech_ms: int = Field(default=200, ge=64, le=2000)
    min_silence_ms: int = Field(default=350, ge=100, le=3000)
    speech_pad_ms: int = Field(default=120, ge=0, le=500)
    max_speech_seconds: float = Field(default=8.0, ge=1.0, le=30.0)
    use_onnx: bool = Field(default=True)


class SttConfig(BaseModel):
    """faster-whisper transcription settings."""

    model_size: str = Field(default="base")
    device: str = Field(default="cpu")
    compute_type: str = Field(default="int8")
    beam_size: int = Field(default=1, ge=1, le=10)
    best_of: int = Field(default=1, ge=1, le=10)
    condition_on_previous_text: bool = Field(default=False)
    cpu_threads: int = Field(default=4, ge=0, le=64)
    download_root: str | None = Field(default=None)


class ServerConfig(BaseModel):
    """FastAPI server settings."""

    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )


class AppConfig(BaseSettings):
    """Top-level Attention Router configuration.

    Reads defaults from `backend/config.yaml` and allows overrides via
    environment variables prefixed with `AR_` (e.g., `AR_STT__MODEL_SIZE=small`).
    """

    model_config = SettingsConfigDict(
        env_prefix="AR_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VadConfig = Field(default_factory=VadConfig)
    stt: SttConfig = Field(default_factory=SttConfig)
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
    return AppConfig(**raw_data)
