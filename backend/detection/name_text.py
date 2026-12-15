"""Method A: Text-based fuzzy and phonetic name detection.

Combines:
1. Built-in Devanagari and Gurmukhi -> Latin transliteration (so Hindi/Punjabi
   registered names match Romanized Whisper output and vice-versa).
2. Indic-aware phonetic normalization + consonant skeleton comparison.
3. RapidFuzz similarity scoring over 1-, 2-, and 3-word transcript spans so
   split Whisper words like "good preet" or "guru preet" still match "Gurpreet".
4. Whisper `initial_prompt` & `hotwords` hint builder from registered names.

Returns scores in [0.0, 1.0].
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from metaphone import doublemetaphone
from rapidfuzz import fuzz

from backend.config import NameMatchingConfig
from backend.profile.store import RegisteredName, detect_scripts

_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u097F\u0A00-\u0A7F]", re.UNICODE)
_MULTI_SPACE_RE = re.compile(r"\s+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "am",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "for",
        "go",
        "he",
        "hi",
        "i",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "no",
        "of",
        "oh",
        "ok",
        "on",
        "or",
        "so",
        "to",
        "up",
        "us",
        "we",
        "you",
    }
)

# Common English words that must NOT reach HIGH on their own when saved as an alias
# (e.g. "I use", "you", "good", "eye", "ice"). Intentionally excludes common Indic names.
_COMMON_ENGLISH_WORDS = _STOPWORDS | frozenset(
    {
        "about",
        "after",
        "again",
        "air",
        "all",
        "also",
        "and",
        "any",
        "app",
        "ask",
        "bad",
        "been",
        "big",
        "book",
        "boy",
        "breath",
        "bus",
        "but",
        "bye",
        "call",
        "can",
        "car",
        "check",
        "class",
        "close",
        "come",
        "could",
        "day",
        "did",
        "does",
        "door",
        "down",
        "ear",
        "ears",
        "end",
        "even",
        "every",
        "eye",
        "eyes",
        "feel",
        "first",
        "friend",
        "from",
        "gave",
        "get",
        "girl",
        "give",
        "good",
        "got",
        "had",
        "has",
        "have",
        "hear",
        "heard",
        "hello",
        "help",
        "her",
        "here",
        "hey",
        "him",
        "his",
        "hold",
        "home",
        "house",
        "how",
        "ice",
        "its",
        "just",
        "keep",
        "know",
        "laptop",
        "last",
        "leave",
        "left",
        "let",
        "like",
        "listen",
        "look",
        "love",
        "made",
        "make",
        "man",
        "many",
        "may",
        "men",
        "might",
        "more",
        "most",
        "much",
        "must",
        "name",
        "need",
        "new",
        "next",
        "not",
        "now",
        "off",
        "okay",
        "old",
        "one",
        "only",
        "open",
        "our",
        "out",
        "over",
        "phone",
        "play",
        "please",
        "put",
        "read",
        "right",
        "room",
        "run",
        "said",
        "say",
        "school",
        "see",
        "seem",
        "she",
        "should",
        "show",
        "small",
        "some",
        "sorry",
        "speak",
        "start",
        "still",
        "stop",
        "take",
        "talk",
        "tell",
        "thank",
        "thanks",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "think",
        "this",
        "those",
        "three",
        "time",
        "told",
        "too",
        "took",
        "try",
        "turn",
        "two",
        "under",
        "use",
        "used",
        "using",
        "very",
        "wait",
        "want",
        "was",
        "water",
        "way",
        "well",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "woman",
        "work",
        "would",
        "write",
        "yes",
        "your",
    }
)


def is_common_phrase_alias(variant: str) -> bool:
    """Return True if all tokens of an alias are ordinary English words."""
    tokens = normalize_text(variant).split()
    if not tokens:
        return False
    return all(tok in _COMMON_ENGLISH_WORDS for tok in tokens)

# --- Devanagari (U+0900..U+097F) ---
_DEVA_VOWELS = {
    "अ": "a",
    "आ": "aa",
    "इ": "i",
    "ई": "ee",
    "उ": "u",
    "ऊ": "oo",
    "ऋ": "ri",
    "ए": "e",
    "ऐ": "ai",
    "ओ": "o",
    "औ": "au",
    "ऑ": "o",
}
_DEVA_MATRAS = {
    "ा": "aa",
    "ि": "i",
    "ी": "ee",
    "ु": "u",
    "ू": "oo",
    "ृ": "ri",
    "े": "e",
    "ै": "ai",
    "ो": "o",
    "ौ": "au",
    "ॉ": "o",
}
_DEVA_CONSONANTS = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "ङ": "ng",
    "च": "ch",
    "छ": "chh",
    "ज": "j",
    "झ": "jh",
    "ञ": "ny",
    "ट": "t",
    "ठ": "th",
    "ड": "d",
    "ढ": "dh",
    "ण": "n",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "प": "p",
    "फ": "ph",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ल": "l",
    "ळ": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
    "क़": "k",
    "ख़": "kh",
    "ग़": "g",
    "ज़": "z",
    "ड़": "r",
    "ढ़": "rh",
    "फ़": "f",
    "य़": "y",
}
_DEVA_NUKTA_BASE = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "ज": "z",
    "ड": "r",
    "ढ": "rh",
    "फ": "f",
    "य": "y",
}

# --- Gurmukhi (U+0A00..U+0A7F) ---
_GURU_VOWELS = {
    "ਅ": "a",
    "ਆ": "aa",
    "ਇ": "i",
    "ਈ": "ee",
    "ਉ": "u",
    "ਊ": "oo",
    "ਏ": "e",
    "ਐ": "ai",
    "ਓ": "o",
    "ਔ": "au",
}
_GURU_MATRAS = {
    "ਾ": "aa",
    "ਿ": "i",
    "ੀ": "ee",
    "ੁ": "u",
    "ੂ": "oo",
    "ੇ": "e",
    "ੈ": "ai",
    "ੋ": "o",
    "ੌ": "au",
}
_GURU_CONSONANTS = {
    "ਕ": "k",
    "ਖ": "kh",
    "ਗ": "g",
    "ਘ": "gh",
    "ਙ": "ng",
    "ਚ": "ch",
    "ਛ": "chh",
    "ਜ": "j",
    "ਝ": "jh",
    "ਞ": "ny",
    "ਟ": "t",
    "ਠ": "th",
    "ਡ": "d",
    "ਢ": "dh",
    "ਣ": "n",
    "ਤ": "t",
    "ਥ": "th",
    "ਦ": "d",
    "ਧ": "dh",
    "ਨ": "n",
    "ਪ": "p",
    "ਫ": "ph",
    "ਬ": "b",
    "ਭ": "bh",
    "ਮ": "m",
    "ਯ": "y",
    "ਰ": "r",
    "ਲ": "l",
    "ਲ਼": "l",
    "ਵ": "v",
    "ਸ਼": "sh",
    "ਸ": "s",
    "ਹ": "h",
    "ਖ਼": "kh",
    "ਗ਼": "g",
    "ਜ਼": "z",
    "ੜ": "r",
    "ਫ਼": "f",
}
_GURU_NUKTA_BASE = {
    "ਖ": "kh",
    "ਗ": "g",
    "ਜ": "z",
    "ਫ": "f",
    "ਲ": "l",
    "ਸ": "sh",
}


def _transliterate_indic_word(word: str) -> str:
    """Transliterate a Devanagari or Gurmukhi token into approximate spoken Latin."""
    chars = list(word)
    out: list[str] = []
    i = 0
    n = len(chars)
    geminate_next = False

    while i < n:
        ch = chars[i]

        if ch == "\u0A71":
            geminate_next = True
            i += 1
            continue

        if ch in {"\u0901", "\u0902", "\u0A02", "\u0A70"}:
            out.append("n")
            i += 1
            continue

        if ch == "\u0903":
            out.append("h")
            i += 1
            continue

        if ch in _DEVA_VOWELS:
            out.append(_DEVA_VOWELS[ch])
            i += 1
            continue
        if ch in _GURU_VOWELS:
            out.append(_GURU_VOWELS[ch])
            i += 1
            continue

        is_deva_c = ch in _DEVA_CONSONANTS
        is_guru_c = ch in _GURU_CONSONANTS
        if is_deva_c or is_guru_c:
            base = _DEVA_CONSONANTS[ch] if is_deva_c else _GURU_CONSONANTS[ch]
            nukta = "\u093C" if is_deva_c else "\u0A3C"
            halant = "\u094D" if is_deva_c else "\u0A4D"
            matras = _DEVA_MATRAS if is_deva_c else _GURU_MATRAS

            if i + 1 < n and chars[i + 1] == nukta:
                nukta_map = _DEVA_NUKTA_BASE if is_deva_c else _GURU_NUKTA_BASE
                base = nukta_map.get(ch, base)
                i += 1

            if geminate_next:
                out.append(base[0])
                geminate_next = False

            out.append(base)

            if i + 1 < n and chars[i + 1] == halant:
                i += 2
                continue

            if i + 1 < n and chars[i + 1] in matras:
                out.append(matras[chars[i + 1]])
                i += 2
                continue

            is_last = i == n - 1
            next_is_c = i + 1 < n and (
                chars[i + 1] in _DEVA_CONSONANTS or chars[i + 1] in _GURU_CONSONANTS
            )
            next_next_is_halant = (
                i + 2 < n and chars[i + 2] in {"\u094D", "\u0A4D"}
            )
            if not is_last and not (next_is_c and next_next_is_halant):
                out.append("a")
            i += 1
            continue

        if ch in _DEVA_MATRAS:
            out.append(_DEVA_MATRAS[ch])
        elif ch in _GURU_MATRAS:
            out.append(_GURU_MATRAS[ch])
        elif ch not in {"\u094D", "\u0A4D", "\u093C", "\u0A3C"}:
            out.append(ch)
        i += 1

    return "".join(out)


def transliterate_to_latin(text: str) -> str:
    """Convert Devanagari and Gurmukhi words in `text` to approximate Latin."""
    normalized = unicodedata.normalize("NFC", text)
    words = normalized.split()
    converted = [_transliterate_indic_word(w) for w in words]
    return " ".join(converted).strip()


def normalize_text(text: str) -> str:
    """Lowercase, transliterate Indic scripts to Latin, and strip punctuation."""
    latin = transliterate_to_latin(text).lower()
    cleaned = _PUNCT_RE.sub(" ", latin)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def phonetic_normalize(text: str) -> str:
    """Apply Indic-English phonetic normalization to Latin/transliterated text.

    Handles common Whisper cross-lingual homophones such as:
    - "I use" ("iuse") <-> "Ayush" ("ayush")
    - "gurprit" / "gorpreet" <-> "gurpreet"
    - "winit" <-> "vineet"
    """
    s = normalize_text(text).replace(" ", "")
    if not s:
        return ""

    # Drop silent trailing 'e' on longer English-like spellings (e.g. "iuse" -> "ius").
    if len(s) >= 4 and s.endswith("e") and s[-2] not in {"a", "e", "i", "o", "u"}:
        s = s[:-1]

    # Leading "i" + vowel ("iuse" -> "aiuse") and "eye" -> "ai" align spoken /aɪ/ with "ay"/"ai".
    if s.startswith("eye") and len(s) > 3:
        s = "ai" + s[3:]
    elif len(s) >= 3 and s[0] == "i" and s[1] in {"u", "o", "a"}:
        s = "ai" + s[1:]

    replacements = (
        ("chh", "c"),
        ("ch", "c"),
        ("sh", "s"),
        ("ph", "f"),
        ("bh", "b"),
        ("dh", "d"),
        ("th", "t"),
        ("kh", "k"),
        ("gh", "g"),
        ("jh", "j"),
        ("ck", "k"),
        ("qu", "k"),
        ("ee", "i"),
        ("ii", "i"),
        ("oo", "u"),
        ("uu", "u"),
        ("aa", "a"),
        ("ay", "ai"),
        ("ey", "ai"),
        ("ae", "e"),
        ("au", "o"),
        ("ou", "o"),
    )
    for src, dst in replacements:
        s = s.replace(src, dst)

    # Collapse glide "y" after "ai" ("aiyu..." -> "aiu...") so "ayush" and "iuse" align.
    s = s.replace("aiy", "ai")

    char_map = str.maketrans({"w": "v", "z": "j", "q": "k", "y": "i"})
    s = s.translate(char_map)

    out_chars: list[str] = []
    for idx, ch in enumerate(s):
        if ch == "c":
            nxt = s[idx + 1] if idx + 1 < len(s) else ""
            out_chars.append("s" if nxt in {"e", "i"} else "k")
        else:
            out_chars.append(ch)
    s = "".join(out_chars)

    deduped: list[str] = []
    for ch in s:
        if not deduped or deduped[-1] != ch:
            deduped.append(ch)
    return "".join(deduped)


def double_metaphone_ratio(text_a: str, text_b: str) -> float:
    """Compute best similarity [0, 1] across Double Metaphone primary/secondary codes."""
    codes_a = [c for c in doublemetaphone(text_a) if c]
    codes_b = [c for c in doublemetaphone(text_b) if c]
    if not codes_a or not codes_b:
        return 0.0
    # Treat sibilant X (sh) and S (s) as soft-equivalent in Whisper Indic-English errors.
    best = 0.0
    for ca in codes_a:
        for cb in codes_b:
            r_exact = fuzz.ratio(ca, cb) / 100.0
            r_sib = fuzz.ratio(ca.replace("X", "S"), cb.replace("X", "S")) / 100.0
            best = max(best, 0.5 * r_exact + 0.5 * r_sib)
    return best


def consonant_skeleton(text: str) -> str:
    """Extract a phonetic consonant skeleton (keeps leading vowel if word starts with one)."""
    phon = phonetic_normalize(text)
    if not phon:
        return ""
    vowels = {"a", "e", "i", "o", "u"}
    skeleton = [phon[0]]
    for ch in phon[1:]:
        if ch not in vowels:
            skeleton.append(ch)
    return "".join(skeleton)


def build_stt_hints(
    registered_names: list[RegisteredName],
    max_items: int = 12,
) -> tuple[str | None, str | None]:
    """Build concise `(initial_prompt, hotwords)` hints for faster-whisper."""
    if not registered_names:
        return None, None

    hints: list[str] = []
    seen_lower: set[str] = set()

    for entry in registered_names:
        for variant in entry.all_variants():
            for candidate in (variant, transliterate_to_latin(variant)):
                cleaned = " ".join(candidate.split()).strip()
                key = cleaned.lower()
                if cleaned and key not in seen_lower:
                    seen_lower.add(key)
                    hints.append(cleaned)
                if len(hints) >= max_items:
                    break
            if len(hints) >= max_items:
                break
        if len(hints) >= max_items:
            break

    if not hints:
        return None, None

    initial_prompt = ", ".join(hints) + "."
    hotwords = " ".join(hints)
    return initial_prompt, hotwords


def sensitivity_to_threshold(sensitivity: float, config: NameMatchingConfig) -> float:
    """Map user sensitivity [0, 1] to Method A match threshold."""
    s = max(0.0, min(1.0, float(sensitivity)))
    hi = config.threshold_at_min_sensitivity
    lo = config.threshold_at_max_sensitivity
    return round(hi - s * (hi - lo), 4)


@dataclass(frozen=True)
class NameMatchResult:
    """Single Method A name detection match against the transcript."""

    name_id: str
    canonical_name: str
    matched_alias: str
    heard_fragment: str
    score: float
    passed_threshold: bool
    threshold_used: float
    method: str
    match_type: str
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "name_id": self.name_id,
            "canonical_name": self.canonical_name,
            "matched_alias": self.matched_alias,
            "heard_fragment": self.heard_fragment,
            "score": round(self.score, 4),
            "passed_threshold": self.passed_threshold,
            "threshold_used": round(self.threshold_used, 4),
            "method": self.method,
            "match_type": self.match_type,
            "reason": self.reason,
        }


def _build_candidate_fragments(
    transcript: str,
    max_ngram_words: int,
    min_chars: int,
) -> list[tuple[str, str]]:
    """Return (display_fragment, compact_normalized_fragment) pairs from transcript."""
    cleaned = _PUNCT_RE.sub(" ", unicodedata.normalize("NFC", transcript))
    tokens = [t for t in cleaned.split() if t]
    if not tokens:
        return []

    candidates: list[tuple[str, str]] = []
    seen_compact: set[str] = set()

    for n in range(1, max_ngram_words + 1):
        for start in range(0, len(tokens) - n + 1):
            span_tokens = tokens[start : start + n]
            display = " ".join(span_tokens)
            norm = normalize_text(display)
            if n == 1 and norm in _STOPWORDS:
                continue
            compact = norm.replace(" ", "")
            if len(compact) < min_chars:
                continue
            if compact not in seen_compact:
                seen_compact.add(compact)
                candidates.append((display, compact))

    return candidates


def _score_pair(
    raw_fragment: str,
    compact_fragment: str,
    variant_raw: str,
    config: NameMatchingConfig,
    is_alias: bool = False,
) -> tuple[float, str]:
    """Score one transcript fragment against one registered name variant in [0, 1]."""
    compact_target = normalize_text(variant_raw).replace(" ", "")
    if not compact_target or not compact_fragment:
        return 0.0, "empty"

    len_ratio = min(len(compact_fragment), len(compact_target)) / max(
        len(compact_fragment), len(compact_target)
    )
    if len_ratio < 0.40:
        return 0.0, "length_mismatch"

    if raw_fragment.strip().lower() == variant_raw.strip().lower():
        if is_alias:
            return 1.0, "alias_fuzzy" if is_common_phrase_alias(variant_raw) else "alias"
        return 1.0, "exact"

    if compact_fragment == compact_target:
        src_scripts = detect_scripts(raw_fragment)
        tgt_scripts = detect_scripts(variant_raw)
        if src_scripts != tgt_scripts and any(
            s in {"Devanagari", "Gurmukhi"} for s in src_scripts + tgt_scripts
        ):
            return 1.0, "transliterated"
        if is_alias:
            return 1.0, "alias_fuzzy" if is_common_phrase_alias(variant_raw) else "alias"
        return 1.0, "exact"

    raw_ratio = fuzz.ratio(compact_fragment, compact_target) / 100.0

    phon_frag = phonetic_normalize(compact_fragment)
    phon_target = phonetic_normalize(compact_target)
    if not phon_frag or not phon_target:
        return raw_ratio, "fuzzy"

    phon_ratio = fuzz.ratio(phon_frag, phon_target) / 100.0
    skel_frag = consonant_skeleton(compact_fragment)
    skel_target = consonant_skeleton(compact_target)
    skel_ratio = (
        fuzz.ratio(skel_frag, skel_target) / 100.0
        if skel_frag and skel_target
        else phon_ratio
    )
    dm_ratio = double_metaphone_ratio(compact_fragment, compact_target)

    total_w = max(
        1e-6,
        config.raw_weight
        + config.phonetic_weight
        + config.skeleton_weight
        + config.metaphone_weight,
    )
    combined = (
        config.raw_weight * raw_ratio
        + config.phonetic_weight * phon_ratio
        + config.skeleton_weight * skel_ratio
        + config.metaphone_weight * dm_ratio
    ) / total_w

    if phon_frag == phon_target:
        score = max(combined, config.phonetic_exact_floor)
        return min(1.0, score), "phonetic"

    match_type = (
        "phonetic"
        if max(phon_ratio, skel_ratio, dm_ratio) > raw_ratio + 0.05
        else "fuzzy"
    )
    return min(1.0, combined), match_type


def match_transcript(
    transcript: str,
    registered_names: list[RegisteredName],
    sensitivity: float,
    config: NameMatchingConfig | None = None,
) -> list[NameMatchResult]:
    """Match a transcript against all registered names and return best score per name."""
    cfg = config or NameMatchingConfig()
    threshold = sensitivity_to_threshold(sensitivity, cfg)

    if not transcript.strip() or not registered_names:
        return []

    candidates = _build_candidate_fragments(
        transcript=transcript,
        max_ngram_words=cfg.max_ngram_words,
        min_chars=cfg.min_candidate_chars,
    )
    if not candidates:
        return []

    results: list[NameMatchResult] = []
    for entry in registered_names:
        best_score = -1.0
        best_result: NameMatchResult | None = None

        for v_idx, variant in enumerate(entry.all_variants()):
            is_alias = v_idx > 0
            for display_frag, compact_frag in candidates:
                score, match_type = _score_pair(
                    raw_fragment=display_frag,
                    compact_fragment=compact_frag,
                    variant_raw=variant,
                    config=cfg,
                    is_alias=is_alias,
                )
                if score > best_score:
                    best_score = score
                    passed = score >= threshold
                    pct = int(round(score * 100))
                    thresh_pct = int(round(threshold * 100))
                    reason = (
                        f'Heard "{display_frag}" -> "{entry.canonical}" '
                        f'(via "{variant}", {match_type}, {pct}% vs {thresh_pct}% threshold)'
                    )
                    best_result = NameMatchResult(
                        name_id=entry.id,
                        canonical_name=entry.canonical,
                        matched_alias=variant,
                        heard_fragment=display_frag,
                        score=round(score, 4),
                        passed_threshold=passed,
                        threshold_used=threshold,
                        method="text_fuzzy_phonetic",
                        match_type=match_type,
                        reason=reason,
                    )

        if best_result is not None:
            results.append(best_result)

    results.sort(key=lambda r: r.score, reverse=True)
    return results
