"""Lazy ONNX Runtime + FastEmbed backend for local embeddings and NLI entailment."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from script_reviewer.exceptions import ProviderConfigurationError
from script_reviewer.models import MLConfig, NLIScores

logger = logging.getLogger("script_reviewer.ml")


def _softmax(logits: Sequence[float]) -> list[float]:
    max_val = max(logits)
    exps = [math.exp(v - max_val) for v in logits]
    total = sum(exps)
    return [e / total for e in exps] if total > 0.0 else [0.0 for _ in logits]


class OnnxMLBackend:
    """Lazily loads FastEmbed embeddings and quantized ONNX DeBERTa-v3 NLI on first use."""

    def __init__(self, config: MLConfig | None = None) -> None:
        self._config = config or MLConfig()
        self._embedder: Any | None = None
        self._nli_session: Any | None = None
        self._nli_tokenizer: Any | None = None
        self._nli_label_map: dict[str, int] | None = None

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            from fastembed import TextEmbedding

            logger.info("Loading FastEmbed ONNX model: %s", self._config.embedding_model)
            kwargs: dict[str, Any] = {"model_name": self._config.embedding_model}
            if self._config.cache_dir:
                kwargs["cache_dir"] = self._config.cache_dir
            self._embedder = TextEmbedding(**kwargs)
        return self._embedder

    def _load_nli(self) -> tuple[Any, Any, dict[str, int]]:
        if (
            self._nli_session is not None
            and self._nli_tokenizer is not None
            and self._nli_label_map is not None
        ):
            return self._nli_session, self._nli_tokenizer, self._nli_label_map

        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        repo_id = self._config.nli_model
        cache_dir = self._config.cache_dir
        logger.info("Loading quantized ONNX NLI model: %s", repo_id)

        try:
            config_path = Path(
                hf_hub_download(repo_id=repo_id, filename="config.json", cache_dir=cache_dir)
            )
            tok_path = Path(
                hf_hub_download(repo_id=repo_id, filename="tokenizer.json", cache_dir=cache_dir)
            )
            model_path = self._download_onnx_weights(hf_hub_download, repo_id, cache_dir)
        except Exception as exc:
            raise ProviderConfigurationError(
                f"Failed to download/load ONNX NLI model '{repo_id}': {exc}"
            ) from exc

        model_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        default_labels = {"0": "contradiction", "1": "entailment", "2": "neutral"}
        id2label = model_cfg.get("id2label", default_labels)
        label_map = {str(label).lower(): int(idx) for idx, label in id2label.items()}

        tokenizer = Tokenizer.from_file(str(tok_path))
        tokenizer.enable_truncation(max_length=512)
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

        self._nli_session = session
        self._nli_tokenizer = tokenizer
        self._nli_label_map = label_map
        return session, tokenizer, label_map

    @staticmethod
    def _download_onnx_weights(
        hf_hub_download: Any,
        repo_id: str,
        cache_dir: str | None,
    ) -> Path:
        last_exc: Exception | None = None
        for candidate in ("onnx/model_quantized.onnx", "onnx/model.onnx", "model.onnx"):
            try:
                return Path(
                    hf_hub_download(repo_id=repo_id, filename=candidate, cache_dir=cache_dir)
                )
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"No ONNX weights found in '{repo_id}': {last_exc}")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        embedder = self._get_embedder()
        return [vec.tolist() for vec in embedder.embed(list(texts))]

    def nli_score(self, premise: str, hypothesis: str) -> NLIScores:
        import numpy as np

        session, tokenizer, label_map = self._load_nli()
        encoded = tokenizer.encode(premise, hypothesis)
        input_names = {inp.name for inp in session.get_inputs()}

        feeds: dict[str, Any] = {
            "input_ids": np.asarray([encoded.ids], dtype=np.int64),
            "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64),
        }
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.asarray([encoded.type_ids], dtype=np.int64)

        outputs = session.run(None, feeds)
        logits = [float(x) for x in outputs[0][0]]
        probs = _softmax(logits)

        ent_idx = label_map.get("entailment", 1)
        con_idx = label_map.get("contradiction", 0)
        neu_idx = label_map.get("neutral", 2)
        return NLIScores(
            entailment=round(probs[ent_idx], 4),
            neutral=round(probs[neu_idx], 4),
            contradiction=round(probs[con_idx], 4),
        )
