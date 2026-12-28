"""Chunk long contexts into ~max_tokens pieces with overlap, inside model limits."""
from __future__ import annotations

import re
from typing import Callable

_TOKEN_RE = re.compile(r"\S+")

# BAAI/bge-small-en-v1.5 max input is 512 tokens; keep a safety margin.
MODEL_MAX_TOKENS = 512


def _word_chunks(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    spans = [m.span() for m in _TOKEN_RE.finditer(text)]
    if not spans:
        return []
    chunks: list[str] = []
    step = max(1, max_tokens - overlap_tokens)
    start = 0
    while start < len(spans):
        end = min(len(spans), start + max_tokens)
        chunk = text[spans[start][0] : spans[end - 1][1]].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(spans):
            break
        start += step
    return chunks


def _tokenizer_chunks(text: str, max_tokens: int, overlap_tokens: int, tokenizer) -> list[str]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        return []
    max_tokens = min(max_tokens, MODEL_MAX_TOKENS - 8)
    chunks: list[str] = []
    step = max(1, max_tokens - overlap_tokens)
    start = 0
    while start < len(ids):
        end = min(len(ids), start + max_tokens)
        chunk = tokenizer.decode(ids[start:end], skip_special_tokens=True).strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(ids):
            break
        start += step
    return chunks


def chunk_text(
    text: str,
    max_tokens: int = 400,
    overlap_tokens: int = 50,
    tokenizer=None,
) -> list[str]:
    """Split text into overlapping chunks. Uses the model tokenizer when given."""
    text = (text or "").strip()
    if not text:
        return []
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be >= 0 and < max_tokens")
    max_tokens = min(max_tokens, MODEL_MAX_TOKENS - 8)
    overlap_tokens = min(overlap_tokens, max_tokens - 1)
    if tokenizer is not None:
        try:
            return _tokenizer_chunks(text, max_tokens, overlap_tokens, tokenizer)
        except Exception:
            pass
    return _word_chunks(text, max_tokens, overlap_tokens)


def build_chunks(records: list[dict], max_tokens: int, overlap_tokens: int, tokenizer=None) -> list[dict]:
    """Build chunk rows from records. Each chunk keeps a link to its record and split."""
    chunks: list[dict] = []
    for rec in records:
        pieces = chunk_text(rec["context"], max_tokens, overlap_tokens, tokenizer)
        for idx, piece in enumerate(pieces):
            chunks.append(
                {
                    "chunk_id": f"{rec['id']}::c{idx}",
                    "record_id": rec["id"],
                    "text": piece,
                    "category": rec["category"],
                    "source": rec["source"],
                    "split": rec.get("split", ""),
                    "chunk_index": idx,
                }
            )
    return chunks
