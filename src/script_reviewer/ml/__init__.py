"""Pure-Python ML helpers (chunking, cosine similarity) and lazy ONNX factory."""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Sequence

from script_reviewer.exceptions import ProviderConfigurationError
from script_reviewer.models import MLConfig
from script_reviewer.protocols import MLBackend

_REQUIRED_ML_MODULES: tuple[str, ...] = (
    "fastembed",
    "onnxruntime",
    "tokenizers",
    "huggingface_hub",
    "numpy",
)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors in pure Python."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def chunk_text(
    text: str,
    *,
    chunk_size_words: int = 120,
    overlap_words: int = 20,
) -> list[str]:
    """Split text into overlapping word chunks sized safely below 512 transformer tokens."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size_words:
        return [" ".join(words)]

    step = max(1, chunk_size_words - overlap_words)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size_words]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + chunk_size_words >= len(words):
            break
    return chunks


def is_ml_available() -> bool:
    """Return True when all optional [ml] dependencies are importable."""
    return all(importlib.util.find_spec(mod) is not None for mod in _REQUIRED_ML_MODULES)


def build_ml_backend(
    config: MLConfig | None = None,
    *,
    strict: bool = False,
) -> MLBackend | None:
    """Lazily construct the ONNX MLBackend if [ml] dependencies are installed."""
    if not is_ml_available():
        if strict:
            raise ProviderConfigurationError(
                "Optional [ml] dependencies are not installed. "
                "Install with: uv sync --extra ml"
            )
        return None
    from script_reviewer.ml.onnx import OnnxMLBackend

    return OnnxMLBackend(config or MLConfig())
