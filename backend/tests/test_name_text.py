"""Unit tests for Method A multilingual name matching (Latin, Devanagari, Gurmukhi)."""

from __future__ import annotations

import pytest

from backend.config import NameMatchingConfig
from backend.detection.name_text import (
    build_stt_hints,
    consonant_skeleton,
    match_transcript,
    phonetic_normalize,
    sensitivity_to_threshold,
    transliterate_to_latin,
)
from backend.profile.store import RegisteredName


def test_transliterate_devanagari_and_gurmukhi() -> None:
    assert transliterate_to_latin("गुरप्रीत") == "gurpreet"
    assert transliterate_to_latin("ਗੁਰਪ੍ਰੀਤ") == "gurpreet"
    assert transliterate_to_latin("अमन") == "aman"
    assert transliterate_to_latin("ਹਰਪ੍ਰੀਤ") == "harpreet"


def test_phonetic_normalize_and_skeleton_collapse_indic_variants() -> None:
    assert phonetic_normalize("Gurpreet") == phonetic_normalize("Gurprit")
    assert phonetic_normalize("Vineet") == phonetic_normalize("Winit")
    assert phonetic_normalize("Phalguni") == phonetic_normalize("Falguni")
    assert consonant_skeleton("Gurpreet") == "grprt"
    assert consonant_skeleton("Garpreet") == "grprt"


def test_build_stt_hints_includes_variants_and_transliterations() -> None:
    names = [RegisteredName(canonical="ਗੁਰਪ੍ਰੀਤ", aliases=["Preet"])]
    prompt, hotwords = build_stt_hints(names)
    assert prompt is not None and hotwords is not None
    assert "ਗੁਰਪ੍ਰੀਤ" in hotwords
    assert "gurpreet" in hotwords.lower()
    assert "Preet" in prompt


@pytest.mark.parametrize(
    "transcript",
    [
        "Hey Gurpreet!",
        "gurprit come here",
        "good preet please listen",
        "guru preet",
        "go preet",
        "gorpreet",
        "garpreet",
        "gur preet ji",
        "karpreet",
        "गुरप्रीत इधर आओ",
        "ਗੁਰਪ੍ਰੀਤ ਸੁਣੋ",
    ],
)
def test_whisper_misspellings_of_gurpreet_match(transcript: str) -> None:
    names = [RegisteredName(canonical="Gurpreet", aliases=["ਗੁਰਪ੍ਰੀਤ", "गुरप्रीत"])]
    matches = match_transcript(transcript, names, sensitivity=0.65, config=NameMatchingConfig())
    assert matches, f"Expected a match candidate for {transcript!r}"
    assert matches[0].canonical_name == "Gurpreet"
    assert matches[0].passed_threshold is True, (
        f"Expected {transcript!r} to pass threshold, got {matches[0]}"
    )


def test_high_sensitivity_catches_harsher_misspellings() -> None:
    names = [RegisteredName(canonical="Gurpreet", aliases=[])]
    matches = match_transcript("good breath", names, sensitivity=0.90, config=NameMatchingConfig())
    assert matches
    assert matches[0].score >= 0.50
    assert matches[0].passed_threshold is True


def test_gurmukhi_only_registration_matches_latin_whisper_output() -> None:
    names = [RegisteredName(canonical="ਗੁਰਪ੍ਰੀਤ", aliases=[])]
    matches = match_transcript("hey gurprit", names, sensitivity=0.65)
    assert matches
    assert matches[0].canonical_name == "ਗੁਰਪ੍ਰੀਤ"
    assert matches[0].passed_threshold is True
    assert matches[0].score >= 0.90


@pytest.mark.parametrize(
    "transcript",
    [
        "my girlfriend is calling",
        "hello how are you doing today",
        "let us finish the presentation",
        "please close the door",
    ],
)
def test_unrelated_speech_does_not_false_match_gurpreet(transcript: str) -> None:
    names = [RegisteredName(canonical="Gurpreet", aliases=["Preet", "ਗੁਰਪ੍ਰੀਤ", "गुरप्रीत"])]
    matches = match_transcript(transcript, names, sensitivity=0.65)
    # Every utterance returns a best score for UI tuning, but unrelated text must stay below threshold.
    assert len(matches) == 1
    passed = [m for m in matches if m.passed_threshold]
    assert passed == [], f"Unexpected false match on {transcript!r}: {passed}"


def test_sensitivity_controls_threshold_direction() -> None:
    cfg = NameMatchingConfig()
    low_sens_thresh = sensitivity_to_threshold(0.1, cfg)
    high_sens_thresh = sensitivity_to_threshold(0.9, cfg)
    assert low_sens_thresh > high_sens_thresh


@pytest.mark.parametrize(
    "transcript,expected_fragment",
    [
        ("Please check your phone Ayush", "Ayush"),
        ("Please check your phone I use", "I use"),
        ("I yush come here", "yush"),
        ("eye use please", "eye use"),
        ("Aayush listen", "Aayush"),
    ],
)
def test_ayush_said_vs_heard_examples_match(transcript: str, expected_fragment: str) -> None:
    names = [RegisteredName(canonical="Ayush", aliases=["आयुष"])]
    matches = match_transcript(transcript, names, sensitivity=0.65, config=NameMatchingConfig())
    assert matches
    assert matches[0].canonical_name == "Ayush"
    assert matches[0].passed_threshold is True, f"Failed for {transcript!r}: {matches[0]}"
    assert matches[0].heard_fragment.lower() == expected_fragment.lower()


@pytest.mark.parametrize(
    "transcript",
    [
        "Please check your phone",
        "I am using my phone",
        "how are you doing today",
    ],
)
def test_ayush_negative_controls_stay_below_threshold(transcript: str) -> None:
    names = [RegisteredName(canonical="Ayush", aliases=["आयुष"])]
    matches = match_transcript(transcript, names, sensitivity=0.65, config=NameMatchingConfig())
    assert all(not m.passed_threshold for m in matches), f"False match on {transcript!r}: {matches}"
