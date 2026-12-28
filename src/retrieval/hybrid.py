"""Hybrid retrieval: dense (FAISS) + sparse (BM25) fused with Reciprocal Rank Fusion."""
from __future__ import annotations

import numpy as np

from src.retrieval.index import IndexBundle, build_index, load_index


class HybridRetriever:
    def __init__(
        self,
        embedder,
        bundle: IndexBundle,
        top_k: int = 5,
        rrf_k: int = 60,
        min_score: float = 0.5,
    ) -> None:
        self.embedder = embedder
        self.bundle = bundle
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.min_score = min_score

    @classmethod
    def from_chunks(cls, chunks: list[dict], embedder, index_dir, cfg: dict, save: bool = False):
        rcfg = cfg["retrieval"]
        if save:
            build_index(
                chunks,
                embedder,
                index_dir,
                batch_size=rcfg.get("batch_size", 64),
                bm25_k1=rcfg.get("bm25_k1", 1.5),
                bm25_b=rcfg.get("bm25_b", 0.75),
            )
        bundle = load_index(index_dir, embedder)
        return cls(
            embedder,
            bundle,
            top_k=rcfg.get("top_k", 5),
            rrf_k=rcfg.get("rrf_k", 60),
            min_score=rcfg.get("min_score", 0.5),
        )

    @classmethod
    def load(cls, embedder, index_dir, cfg: dict):
        rcfg = cfg["retrieval"]
        bundle = load_index(index_dir, embedder)
        return cls(
            embedder,
            bundle,
            top_k=rcfg.get("top_k", 5),
            rrf_k=rcfg.get("rrf_k", 60),
            min_score=rcfg.get("min_score", 0.5),
        )

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        k = top_k or self.top_k
        chunks = self.bundle.chunks
        n = len(chunks)
        if n == 0 or not query.strip():
            return []
        pool = min(n, max(k * 4, 20))

        # Dense ranking.
        q_emb = self.embedder.encode([query], is_query=True).astype("float32")
        _, dense_ids = self.bundle.faiss_index.search(np.ascontiguousarray(q_emb), pool)
        dense_ids = [int(i) for i in dense_ids[0] if 0 <= int(i) < n]
        dense_rank = {cid: r + 1 for r, cid in enumerate(dense_ids)}

        # Sparse ranking.
        q_tokens = _simple_tok(query)
        bm25_scores = self.bundle.bm25.get_scores(q_tokens) if q_tokens else np.zeros(n)
        bm25_order = list(np.argsort(-bm25_scores)[:pool])
        bm25_ids = [int(i) for i in bm25_order if bm25_scores[int(i)] > 0]
        bm25_rank = {cid: r + 1 for r, cid in enumerate(bm25_ids)}

        candidates = set(dense_rank) | set(bm25_rank)
        max_rrf = 2.0 / (self.rrf_k + 1)
        results: list[dict] = []
        for cid in candidates:
            rrf = 0.0
            if cid in dense_rank:
                rrf += 1.0 / (self.rrf_k + dense_rank[cid])
            if cid in bm25_rank:
                rrf += 1.0 / (self.rrf_k + bm25_rank[cid])
            score = rrf / max_rrf
            chunk = chunks[cid]
            results.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "record_id": chunk["record_id"],
                    "text": chunk["text"],
                    "source": chunk.get("source", ""),
                    "category": chunk.get("category", ""),
                    "score": round(float(score), 4),
                    "dense_rank": dense_rank.get(cid),
                    "bm25_rank": bm25_rank.get(cid),
                }
            )
        results.sort(key=lambda r: (-r["score"], r["chunk_id"]))
        return results[:k]


def _simple_tok(text: str) -> list[str]:
    import re

    stop = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in", "on",
        "for", "and", "or", "if", "it", "its", "this", "that", "these", "those", "with", "as", "by",
        "at", "from", "can", "could", "would", "should", "do", "does", "did", "i", "my", "me", "you",
        "your", "we", "they", "he", "she", "what", "which", "who", "when", "where", "how", "why", "not",
        "have", "has", "had", "will", "about", "there", "their", "them", "but", "so", "than", "then",
    }
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in stop and len(t) > 1]
