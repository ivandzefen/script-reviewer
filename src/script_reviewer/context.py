"""Immutable, lazy-memoized shared evaluation context."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

from script_reviewer.ml import chunk_text, cosine_similarity
from script_reviewer.models import MLConfig, ScriptInput
from script_reviewer.protocols import MLBackend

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
    ml_backend: MLBackend | None = None
    ml_config: MLConfig | None = None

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

    @cached_property
    def _script_embeddings(self) -> tuple[tuple[float, ...], ...] | None:
        """Batch-embed [hook, *points] in a single MLBackend call on first access."""
        if self.ml_backend is None:
            return None
        texts = [self.script.hook, *self.script.points]
        return tuple(tuple(vec) for vec in self.ml_backend.embed(texts))

    @cached_property
    def hook_embedding(self) -> tuple[float, ...] | None:
        if self._script_embeddings is None:
            return None
        return self._script_embeddings[0]

    @cached_property
    def point_embeddings(self) -> tuple[tuple[float, ...], ...] | None:
        if self._script_embeddings is None:
            return None
        return self._script_embeddings[1:]

    @cached_property
    def source_chunks(self) -> tuple[str, ...]:
        if self.script.source_text is None:
            return ()
        cfg = self.ml_config or MLConfig()
        return tuple(
            chunk_text(
                self.script.source_text,
                chunk_size_words=cfg.chunk_size_words,
                overlap_words=cfg.chunk_overlap_words,
            )
        )

    @cached_property
    def source_chunk_embeddings(self) -> tuple[tuple[float, ...], ...] | None:
        if self.ml_backend is None or not self.source_chunks:
            return None
        return tuple(tuple(vec) for vec in self.ml_backend.embed(self.source_chunks))

    def top_source_chunks(
        self,
        query_vec: Sequence[float],
        *,
        top_k: int | None = None,
    ) -> list[tuple[str, float]]:
        """Return top-k most similar source_text chunks and their cosine similarity."""
        if not self.source_chunks or self.source_chunk_embeddings is None:
            return []
        k = top_k if top_k is not None else (self.ml_config.top_k_chunks if self.ml_config else 3)
        scored = [
            (chunk, cosine_similarity(query_vec, chunk_vec))
            for chunk, chunk_vec in zip(
                self.source_chunks, self.source_chunk_embeddings, strict=True
            )
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]
