"""Immutable, lazy-memoized shared evaluation context."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property

from script_reviewer.models import ScriptInput

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*%?")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def tokenize_words(text: str) -> tuple[str, ...]:
    """Tokenize text into canonical lowercase word tokens (preserving contractions)."""
    return tuple(match.group(0).replace("’", "'").lower() for match in _WORD_RE.finditer(text))


def split_sentences(text: str) -> tuple[str, ...]:
    """Split text into non-empty sentences."""
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(text.strip()) if part.strip()]
    return tuple(parts)


@dataclass(frozen=True)
class EvalContext:
    """Immutable per-run cache of genuinely shared script primitives.

    Note: frozen=True without slots=True is required in Python 3.13 so
    @cached_property can store memoized values in __dict__.
    """

    script: ScriptInput

    @cached_property
    def hook_words(self) -> tuple[str, ...]:
        return tokenize_words(self.script.hook)

    @cached_property
    def point_words(self) -> tuple[tuple[str, ...], ...]:
        return tuple(tokenize_words(point) for point in self.script.points)

    @cached_property
    def full_text(self) -> str:
        return "\n".join([self.script.hook, *self.script.points])

    @cached_property
    def full_words(self) -> tuple[str, ...]:
        words: list[str] = list(self.hook_words)
        for p_words in self.point_words:
            words.extend(p_words)
        return tuple(words)

    @cached_property
    def sentences(self) -> tuple[str, ...]:
        sents: list[str] = list(split_sentences(self.script.hook))
        for point in self.script.points:
            sents.extend(split_sentences(point))
        return tuple(sents)
