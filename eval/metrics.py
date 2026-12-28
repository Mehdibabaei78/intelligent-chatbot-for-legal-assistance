"""Metric helpers used by offline tests and eval/run.py (no network needed)."""
from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


def lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, start=1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l_f1(prediction: str, references: Sequence[str]) -> float:
    """ROUGE-L F1 against one or more references; returns the best F1."""
    p = _words(prediction)
    best = 0.0
    for ref in references:
        r = _words(ref)
        if not p or not r:
            continue
        lcs = lcs_length(p, r)
        if lcs == 0:
            continue
        prec = lcs / len(p)
        rec = lcs / len(r)
        f1 = 2 * prec * rec / (prec + rec)
        best = max(best, f1)
    return float(best)


def bleu_score(references: Sequence[str], predictions: Sequence[str]) -> float:
    """Corpus BLEU on a 0-100 scale (sacrebleu). Refusals are scored, not dropped."""
    if not predictions:
        return 0.0
    import sacrebleu

    return float(sacrebleu.corpus_bleu(list(predictions), [list(references)]).score)


def recall_at_k(gold_ids_per_query: Sequence[Sequence[str]], results: Sequence[dict], k: int = 5) -> float:
    """Share of queries whose top-k results contain any chunk of the gold record."""
    if not gold_ids_per_query:
        return 0.0
    hits = 0
    for gold_ids, res in zip(gold_ids_per_query, results):
        top = res.get("record_ids", [])[:k]
        if any(g in top for g in gold_ids):
            hits += 1
    return hits / len(gold_ids_per_query)


def latency_percentiles(values: Sequence[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "max": None}
    arr = np.asarray(list(values), dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def share_good_ratings(ratings: Iterable[int]) -> float | None:
    """Share of ratings equal to 4 or 5. None when there are no ratings."""
    values = [int(r) for r in ratings]
    if not values:
        return None
    return sum(1 for r in values if r in (4, 5)) / len(values)


def safe_ratio(num: float, den: float) -> float | None:
    if not den:
        return None
    return float(num) / float(den)


def fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "pending"
    return f"{value * 100:.{digits}f}%"


def fmt_num(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "pending"
    if isinstance(value, float) and math.isnan(value):
        return "pending"
    return f"{value:.{digits}f}"
