"""FAISS + BM25 index build and load."""
from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in", "on",
    "for", "and", "or", "if", "it", "its", "this", "that", "these", "those", "with", "as", "by",
    "at", "from", "can", "could", "would", "should", "do", "does", "did", "i", "my", "me", "you",
    "your", "we", "they", "he", "she", "what", "which", "who", "when", "where", "how", "why", "not",
    "have", "has", "had", "will", "about", "there", "their", "them", "but", "so", "than", "then",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


@dataclass
class IndexBundle:
    faiss_index: faiss.Index
    chunks: list[dict]
    bm25: BM25Okapi
    meta: dict


def build_index(
    chunks: list[dict],
    embedder,
    index_dir: str | Path,
    batch_size: int = 64,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
) -> dict:
    """Build FAISS inner-product index (normalized vectors) and BM25, save both."""
    if not chunks:
        raise ValueError("Cannot build an index with zero chunks.")
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    texts = [c["text"] for c in chunks]
    embs = embedder.encode(texts, batch_size=batch_size).astype("float32")
    dim = int(embs.shape[1])
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(np.ascontiguousarray(embs))
    faiss.write_index(faiss_index, str(index_dir / "faiss.index"))

    tokenized = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized, k1=bm25_k1, b=bm25_b)
    with open(index_dir / "bm25.pkl", "wb") as f:
        pickle.dump({"tokenized": tokenized, "bm25": bm25}, f)

    meta = {
        "embedder": embedder.name,
        "dim": dim,
        "n_chunks": len(chunks),
        "chunks": chunks,
    }
    with open(index_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    return {"n_chunks": len(chunks), "dim": dim, "embedder": embedder.name}


def load_index(index_dir: str | Path, embedder=None) -> IndexBundle:
    index_dir = Path(index_dir)
    faiss_path = index_dir / "faiss.index"
    meta_path = index_dir / "meta.json"
    bm25_path = index_dir / "bm25.pkl"
    for p in (faiss_path, meta_path, bm25_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Index file missing: {p}. Run `python -m src.retrieval.build_index` first."
            )
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if embedder is not None and meta.get("embedder") != embedder.name:
        raise ValueError(
            f"Index was built with embedder {meta.get('embedder')!r}, but {embedder.name!r} was given."
        )
    faiss_index = faiss.read_index(str(faiss_path))
    with open(bm25_path, "rb") as f:
        bm25_data = pickle.load(f)
    return IndexBundle(faiss_index=faiss_index, chunks=meta["chunks"], bm25=bm25_data["bm25"], meta=meta)
