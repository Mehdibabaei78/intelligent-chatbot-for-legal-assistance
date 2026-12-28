"""Build the hybrid retrieval index (FAISS + BM25) from processed chunks.

Usage:
    python -m src.retrieval.build_index

Only chunks from retrieval.index_splits (default: train, val) are indexed.
Test data is never indexed.
"""
from __future__ import annotations

import argparse
import json

from src.config import load_config, resolve_path
from src.data.label import load_chunks_for_index
from src.retrieval.embed import get_embedder
from src.retrieval.index import build_index


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    chunks_path = resolve_path(cfg["data"]["chunks_path"], cfg)
    splits = cfg["retrieval"].get("index_splits", ["train", "val"])
    chunks = load_chunks_for_index(chunks_path, splits)
    embedder = get_embedder(cfg)
    rcfg = cfg["retrieval"]
    info = build_index(
        chunks,
        embedder,
        resolve_path(rcfg["index_dir"], cfg),
        batch_size=int(rcfg.get("batch_size", 64)),
        bm25_k1=float(rcfg.get("bm25_k1", 1.5)),
        bm25_b=float(rcfg.get("bm25_b", 0.75)),
    )
    info["index_splits"] = splits
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
