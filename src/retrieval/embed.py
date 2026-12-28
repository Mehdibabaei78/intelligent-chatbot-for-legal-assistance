"""Embedding backends. The real project uses BAAI/bge-small-en-v1.5 via sentence-transformers."""
from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str], batch_size: int = 64, is_query: bool = False) -> np.ndarray:
        ...


_MODEL_CACHE: dict[str, object] = {}


class SentenceTransformerEmbedder:
    """Lazy-loading wrapper around sentence-transformers (CPU by default).

    `model_name` is the artifact identity (stored in the index/classifier metadata).
    `local_path` optionally points to a local copy of the model files.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str | None = None, local_path: str | None = None) -> None:
        self.name = model_name
        self.source = local_path or model_name
        self.device = device
        self._model = None
        self._tokenizer = None
        self._dim: int | None = None

    def _ensure(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            cached = _MODEL_CACHE.get(self.source)
            if cached is None:
                cached = SentenceTransformer(self.source, device=self.device)
                _MODEL_CACHE[self.source] = cached
            self._model = cached
            self._dim = int(self._model.get_sentence_embedding_dimension())
        return self._model

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._ensure()
        return int(self._dim or 0)

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self.source, use_fast=True)
            except Exception:
                self._ensure()
                self._tokenizer = self._model.tokenizer
        return self._tokenizer

    @property
    def query_prefix(self) -> str:
        return BGE_QUERY_PREFIX if "bge" in self.name.lower() else ""

    def encode(self, texts: list[str], batch_size: int = 64, is_query: bool = False) -> np.ndarray:
        model = self._ensure()
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        inputs = [self.query_prefix + t for t in texts] if is_query and self.query_prefix else list(texts)
        emb = model.encode(
            inputs,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype="float32")


class HashingEmbedder:
    """Deterministic offline embedder for unit tests (no model download)."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype="float32")
        tokens = _TOKEN_RE.findall(text.lower())
        feats = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for feat in feats:
            h = int(hashlib.md5(feat.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 8) % 2 == 0 else -1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def encode(self, texts: list[str], batch_size: int = 64, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return np.vstack([self._vec(t) for t in texts]).astype("float32")


def get_embedder(cfg: dict) -> SentenceTransformerEmbedder:
    """Return the configured embedder. Prefers a local copy in models/<name> if present."""
    from src.config import resolve_path

    model_name = cfg["retrieval"]["embedding_model"]
    local_dir = resolve_path("models/" + model_name.split("/")[-1], cfg)
    has_weights = (local_dir / "model.safetensors").exists() or (local_dir / "pytorch_model.bin").exists()
    local_path = str(local_dir) if (local_dir / "config.json").exists() and has_weights else None
    return SentenceTransformerEmbedder(model_name, local_path=local_path)
