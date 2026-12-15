"""English constants, lexicons, and offline readability helpers."""

from __future__ import annotations

import re
from functools import lru_cache

DEFAULT_WPM_RANGE: tuple[float, float] = (130.0, 160.0)

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
        "from", "had", "has", "have", "he", "her", "his", "i", "if", "in", "into",
        "is", "it", "its", "just", "me", "my", "no", "not", "of", "on", "or",
        "our", "out", "she", "so", "than", "that", "the", "their", "them", "then",
        "there", "these", "they", "this", "to", "too", "up", "us", "very", "was",
        "we", "were", "what", "when", "where", "which", "who", "will", "with",
        "would", "you", "your",
    }
)

DIRECT_ADDRESS_WORDS: frozenset[str] = frozenset(
    {"you", "your", "you're", "you've", "you'll", "you'd", "yourself", "yourselves", "yours"}
)

CONTRACTIONS: frozenset[str] = frozenset(
    {
        "aren't", "can't", "couldn't", "didn't", "doesn't", "don't", "hadn't",
        "hasn't", "haven't", "he'd", "he'll", "he's", "here's", "i'd", "i'll",
        "i'm", "i've", "isn't", "it'd", "it'll", "it's", "let's", "mightn't",
        "mustn't", "she'd", "she'll", "she's", "shouldn't", "that's", "there's",
        "they'd", "they'll", "they're", "they've", "wasn't", "we'd", "we'll",
        "we're", "we've", "weren't", "what's", "where's", "who's", "won't",
        "wouldn't", "you'd", "you'll", "you're", "you've",
    }
)

DISCOURSE_MARKERS: tuple[str, ...] = (
    "first", "second", "third", "next", "then", "now", "but", "however",
    "instead", "because", "so", "that's why", "meanwhile", "finally",
    "in fact", "here's why", "even worse", "even better", "the result",
    "as a result", "for example", "which means",
)

CTA_PHRASES: tuple[str, ...] = (
    "follow", "subscribe", "comment", "share", "save this", "try this",
    "link in bio", "check out", "let me know", "tell me", "drop a",
    "hit the", "watch", "bookmark", "tag a",
)

VISUAL_CUE_WORDS: frozenset[str] = frozenset(
    {
        "look", "see", "watch", "show", "picture", "imagine", "screen", "chart",
        "graph", "map", "hand", "hands", "phone", "camera", "zoom", "flash",
        "split", "red", "blue", "green", "black", "white", "gold", "bright",
        "dark", "glow", "burn", "drop", "jump", "slide", "build", "cut", "pour",
        "click", "tap", "swipe", "walk", "run", "drive", "fly", "stack", "break",
        "open", "close", "hold", "grab", "face", "eye", "eyes", "desk", "room",
        "street", "city", "car", "paper", "clock", "timer", "number", "arrow",
        "box", "button", "door", "window", "water", "fire", "light", "shadow",
    }
)

_NUMERIC_RE = re.compile(r"^\d+([.,]\d+)?%?$")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")


@lru_cache(maxsize=1)
def _dale_chall_easy_words() -> frozenset[str]:
    """Load textstat's bundled Dale-Chall familiar word set completely offline."""
    try:
        from textstat.backend.utils._get_lang_easy_words import get_lang_easy_words

        return frozenset(str(w).lower() for w in get_lang_easy_words("en"))
    except ImportError:
        return STOPWORDS | CONTRACTIONS


def count_syllables(word: str) -> int:
    """Estimate English syllable count deterministically without network downloads."""
    cleaned = re.sub(r"[^a-z]", "", word.lower())
    if not cleaned:
        return 0
    if len(cleaned) <= 3:
        return 1
    groups = _VOWEL_GROUP_RE.findall(cleaned)
    count = len(groups)
    if cleaned.endswith("e") and not cleaned.endswith("le") and count > 1:
        count -= 1
    return max(1, count)


def _is_familiar_word(word: str, easy_words: frozenset[str]) -> bool:
    base = word.replace("'", "")
    if word in easy_words or base in easy_words or word in CONTRACTIONS:
        return True
    for suffix in ("s", "es", "ed", "ing"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            stem = word[: -len(suffix)]
            if stem in easy_words or f"{stem}e" in easy_words:
                return True
    return False


def difficult_word_ratio(words: tuple[str, ...]) -> float:
    """Compute share of non-numeric words outside the Dale-Chall familiar lexicon."""
    non_numeric = [w for w in words if not _NUMERIC_RE.match(w)]
    if not non_numeric:
        return 0.0
    easy = _dale_chall_easy_words()
    difficult = sum(
        1 for w in non_numeric if count_syllables(w) >= 2 and not _is_familiar_word(w, easy)
    )
    return min(1.0, difficult / len(non_numeric))


def syllables_per_word(words: tuple[str, ...]) -> float:
    """Compute average syllables per non-numeric word."""
    non_numeric = [w for w in words if not _NUMERIC_RE.match(w)]
    if not non_numeric:
        return 0.0
    total = sum(count_syllables(w) for w in non_numeric)
    return total / len(non_numeric)


def flesch_kincaid_grade(words: tuple[str, ...], sentence_count: int) -> float:
    """Compute Flesch-Kincaid Grade Level offline."""
    if not words:
        return 0.0
    sents = max(1, sentence_count)
    words_per_sent = len(words) / sents
    syl_per_word = syllables_per_word(words)
    return max(0.0, (0.39 * words_per_sent) + (11.8 * syl_per_word) - 15.59)


def dale_chall_score(words: tuple[str, ...], sentence_count: int) -> float:
    """Compute Dale-Chall readability score offline."""
    if not words:
        return 0.0
    sents = max(1, sentence_count)
    diff_pct = difficult_word_ratio(words) * 100.0
    words_per_sent = len(words) / sents
    raw = (0.1579 * diff_pct) + (0.0496 * words_per_sent)
    if diff_pct > 5.0:
        raw += 3.6365
    return raw
