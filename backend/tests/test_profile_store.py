"""Unit tests for local JSON user profile storage and API endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.audio.stt import TranscriptResult
from backend.config import AppConfig
from backend.main import create_app
from backend.profile.store import AlertStyles, ProfileStore, RegisteredName, UserProfile


class _ReadyFakeStt:
    is_ready = True
    load_error = None
    model_label = "fake:tiny"
    model_size = "tiny"

    def transcribe(
        self,
        audio,
        sample_rate: int = 16000,
        language_mode: str = "auto_restricted",
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> TranscriptResult:
        return TranscriptResult(text="hello", language="en", language_probability=0.95, stt_ms=5.0)


def test_profile_store_persists_multilingual_names_locally(tmp_path: Path) -> None:
    store = ProfileStore(data_dir=tmp_path, default_profile_id="default")
    profile = UserProfile(
        profile_id="default",
        display_name="Gurpreet",
        names=[
            RegisteredName(
                canonical="Gurpreet",
                aliases=["Preet", "गुरप्रीत", "ਗੁਰਪ੍ਰੀਤ"],
            )
        ],
        alert_styles=AlertStyles(flash=True, vibration=False, notification=True),
        sensitivity=0.75,
    )
    saved = store.save(profile)
    assert saved.names[0].scripts == ["Latin", "Devanagari", "Gurmukhi"]

    json_file = tmp_path / "default.json"
    assert json_file.exists()
    raw = json.loads(json_file.read_text(encoding="utf-8"))
    assert raw["display_name"] == "Gurpreet"
    assert raw["names"][0]["aliases"] == ["Preet", "गुरप्रीत", "ਗੁਰਪ੍ਰੀਤ"]

    reloaded = store.load("default")
    assert reloaded.sensitivity == 0.75
    assert reloaded.alert_styles.vibration is False


def test_profile_store_rejects_invalid_profile_id(tmp_path: Path) -> None:
    store = ProfileStore(data_dir=tmp_path)
    with pytest.raises(ValueError):
        store.load("../escape")


def test_profile_api_roundtrip(tmp_path: Path) -> None:
    store = ProfileStore(data_dir=tmp_path)
    app = create_app(config=AppConfig(), stt_engine=_ReadyFakeStt(), profile_store=store)

    with TestClient(app) as client:
        res = client.get("/api/profile")
        assert res.status_code == 200
        assert res.json()["profile_id"] == "default"

        payload = {
            "profile_id": "default",
            "display_name": "Vinit",
            "names": [
                {
                    "id": "n1",
                    "canonical": "Vinit",
                    "aliases": ["विनीत", "ਵਿਨੀਤ"],
                    "scripts": [],
                }
            ],
            "alert_styles": {"flash": True, "vibration": True, "notification": False},
            "sensitivity": 0.7,
        }
        put_res = client.put("/api/profile", json=payload)
        assert put_res.status_code == 200
        body = put_res.json()
        assert body["names"][0]["scripts"] == ["Latin", "Devanagari", "Gurmukhi"]
        assert body["names"][0]["transliterations"]["विनीत"] == "vineet"
        assert "match_threshold" in body
