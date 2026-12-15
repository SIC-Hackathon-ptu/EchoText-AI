"""Local JSON user profile store (no cloud, stored in data/profiles/)."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from backend.triage.engine import WeightMultipliers

_PROFILE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
LanguageMode = Literal["auto_restricted", "en", "hi", "pa"]


def detect_scripts(text: str) -> list[str]:
    """Detect which scripts (Latin, Devanagari, Gurmukhi) appear in `text`."""
    scripts: list[str] = []
    has_latin = any(("A" <= ch <= "Z") or ("a" <= ch <= "z") for ch in text)
    has_deva = any("\u0900" <= ch <= "\u097F" for ch in text)
    has_guru = any("\u0A00" <= ch <= "\u0A7F" for ch in text)
    if has_latin:
        scripts.append("Latin")
    if has_deva:
        scripts.append("Devanagari")
    if has_guru:
        scripts.append("Gurmukhi")
    return scripts


class EnrolledSample(BaseModel):
    """Metadata for a user-recorded voice sample (Method B, experimental)."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    filename: str
    duration_ms: float = 0.0
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class RegisteredName(BaseModel):
    """A registered name or nickname with optional Devanagari/Gurmukhi forms & voice samples."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    canonical: str = Field(..., min_length=1, max_length=120)
    aliases: list[str] = Field(default_factory=list)
    scripts: list[str] = Field(default_factory=list)
    audio_samples: list[EnrolledSample] = Field(default_factory=list)

    def all_variants(self) -> list[str]:
        """Return deduplicated non-empty name variants (canonical + aliases)."""
        seen: set[str] = set()
        variants: list[str] = []
        for raw in [self.canonical, *self.aliases]:
            cleaned = " ".join(raw.split()).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                variants.append(cleaned)
        return variants


class AlertStyles(BaseModel):
    """User-selected alert modalities."""

    flash: bool = True
    vibration: bool = True
    notification: bool = True


class UserProfile(BaseModel):
    """Local accessibility profile persisted as JSON."""

    profile_id: str = Field(default="default")
    display_name: str = Field(default="My Profile", min_length=1, max_length=80)
    names: list[RegisteredName] = Field(default_factory=list)
    alert_styles: AlertStyles = Field(default_factory=AlertStyles)
    sensitivity: float = Field(default=0.65, ge=0.0, le=1.0)
    language_mode: LanguageMode = Field(default="auto_restricted")
    triage_weights: WeightMultipliers = Field(default_factory=WeightMultipliers)
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ProfileStore:
    """Manages local JSON profile files and user-recorded enrollment WAVs on disk."""

    def __init__(self, data_dir: Path | str, default_profile_id: str = "default") -> None:
        self.data_dir = Path(data_dir)
        self.default_profile_id = self._validate_id(default_profile_id)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_id(identifier: str) -> str:
        cleaned = identifier.strip()
        if not _PROFILE_ID_RE.match(cleaned):
            raise ValueError(
                "Identifier must be 1-64 characters of letters, digits, '-' or '_'"
            )
        return cleaned

    def _path_for(self, profile_id: str) -> Path:
        safe_id = self._validate_id(profile_id)
        return self.data_dir / f"{safe_id}.json"

    def samples_dir_for(self, profile_id: str, name_id: str) -> Path:
        """Directory storing explicit enrollment WAV samples for one name."""
        safe_pid = self._validate_id(profile_id)
        safe_nid = self._validate_id(name_id)
        return self.data_dir / f"{safe_pid}_samples" / safe_nid

    def load(self, profile_id: str | None = None) -> UserProfile:
        """Load profile JSON from disk, creating default JSON if missing."""
        pid = self._validate_id(profile_id or self.default_profile_id)
        path = self._path_for(pid)
        if not path.exists():
            profile = UserProfile(profile_id=pid)
            return self.save(profile)

        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return UserProfile(**raw)

    def save(self, profile: UserProfile) -> UserProfile:
        """Normalize scripts, update timestamp, and atomically write profile JSON."""
        pid = self._validate_id(profile.profile_id)

        normalized_names: list[RegisteredName] = []
        for entry in profile.names:
            canonical = " ".join(entry.canonical.split()).strip()
            if not canonical:
                continue
            nid = self._validate_id(entry.id) if entry.id else uuid.uuid4().hex[:10]
            aliases = []
            seen_alias: set[str] = {canonical}
            for alias in entry.aliases:
                cleaned_alias = " ".join(alias.split()).strip()
                if cleaned_alias and cleaned_alias not in seen_alias:
                    seen_alias.add(cleaned_alias)
                    aliases.append(cleaned_alias)
            combined_text = " ".join([canonical, *aliases])
            normalized_names.append(
                RegisteredName(
                    id=nid,
                    canonical=canonical,
                    aliases=aliases,
                    scripts=detect_scripts(combined_text),
                    audio_samples=list(entry.audio_samples),
                )
            )

        updated = UserProfile(
            profile_id=pid,
            display_name=" ".join(profile.display_name.split()).strip() or "My Profile",
            names=normalized_names,
            alert_styles=profile.alert_styles,
            sensitivity=round(float(profile.sensitivity), 3),
            language_mode=profile.language_mode,
            triage_weights=profile.triage_weights,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )

        target = self._path_for(pid)
        tmp_path = target.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(updated.model_dump(), handle, ensure_ascii=False, indent=2)
        tmp_path.replace(target)
        return updated

    def add_alias(
        self,
        name_id: str,
        alias: str,
        profile_id: str | None = None,
    ) -> UserProfile:
        """Append a learned alias to a registered name and persist."""
        cleaned_alias = " ".join(alias.split()).strip()
        if not cleaned_alias:
            raise ValueError("Alias cannot be empty")
        profile = self.load(profile_id)
        for entry in profile.names:
            if entry.id == name_id:
                if cleaned_alias not in entry.aliases and cleaned_alias != entry.canonical:
                    entry.aliases.append(cleaned_alias)
                return self.save(profile)
        raise ValueError(f"Registered name '{name_id}' not found")

    def remove_alias(
        self,
        name_id: str,
        alias: str,
        profile_id: str | None = None,
    ) -> UserProfile:
        """Remove an alias from a registered name and persist."""
        cleaned_alias = " ".join(alias.split()).strip()
        profile = self.load(profile_id)
        for entry in profile.names:
            if entry.id == name_id:
                entry.aliases = [a for a in entry.aliases if a != cleaned_alias]
                return self.save(profile)
        raise ValueError(f"Registered name '{name_id}' not found")

    def list_profiles(self) -> list[str]:
        """List saved profile IDs."""
        if not self.data_dir.exists():
            return []
        return sorted(p.stem for p in self.data_dir.glob("*.json"))
