"""Stratified 80/10/10 split with near-duplicate questions kept in the same split."""
from __future__ import annotations

import collections
import random
import re

_WS_RE = re.compile(r"\s+")


def _shingles(text: str, k: int = 3) -> set[str]:
    words = re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def near_duplicate_groups(questions: list[str], threshold: float = 0.85, k: int = 3) -> list[list[int]]:
    """Group indices of near-duplicate questions (union-find over shingle Jaccard)."""
    n = len(questions)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    shingles = [_shingles(q, k) for q in questions]
    index: dict[str, list[int]] = collections.defaultdict(list)
    for i, sh in enumerate(shingles):
        for s in sh:
            index[s].append(i)

    checked: set[tuple[int, int]] = set()
    for i, sh in enumerate(shingles):
        if not sh:
            continue
        candidates: set[int] = set()
        # Rare shingles give the best blocking; cap to keep it fast.
        for s in sh:
            postings = index[s]
            if len(postings) <= 400:
                candidates.update(postings)
        for j in candidates:
            if j <= i:
                continue
            pair = (i, j)
            if pair in checked:
                continue
            checked.add(pair)
            if jaccard(sh, shingles[j]) >= threshold:
                union(i, j)

    groups: dict[int, list[int]] = collections.defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return list(groups.values())


def _allocate(sizes: list[int], target: int, rng: random.Random) -> set[int]:
    """Greedily pick groups up to target size. Deterministic for a fixed rng state."""
    order = list(range(len(sizes)))
    rng.shuffle(order)
    picked: set[int] = set()
    total = 0
    for idx in order:
        if total >= target:
            break
        if total + sizes[idx] <= target or total == 0:
            picked.add(idx)
            total += sizes[idx]
    return picked


def assign_splits(
    records: list[dict],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    near_dup_threshold: float = 0.85,
) -> list[dict]:
    """Assign rec['split'] in {train, val, test}, stratified by category.

    Near-duplicate questions (same category) always land in the same split.
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    rng = random.Random(seed)

    by_cat: dict[str, list[int]] = collections.defaultdict(list)
    for i, rec in enumerate(records):
        by_cat[rec["category"]].append(i)

    for cat in sorted(by_cat):
        indices = by_cat[cat]
        n = len(indices)
        local_groups = near_duplicate_groups([records[i]["question"] for i in indices], near_dup_threshold)
        sizes = [len(g) for g in local_groups]

        n_test = int(round(n * test_ratio))
        n_val = int(round(n * val_ratio))
        if n >= 3:
            n_test = max(1, n_test)
            n_val = max(1, n_val)
        n_train = n - n_test - n_val
        if n_train < 1:
            n_test = max(0, min(n_test, n - n_val - 1))
            n_train = n - n_test - n_val

        test_groups = _allocate(sizes, n_test, rng)
        remaining = [i for i in range(len(sizes)) if i not in test_groups]
        remaining_sizes = [sizes[i] for i in remaining]
        val_local = _allocate(remaining_sizes, n_val, rng)
        val_groups = {remaining[i] for i in val_local}

        for gi, group in enumerate(local_groups):
            split = "test" if gi in test_groups else ("val" if gi in val_groups else "train")
            for local_i in group:
                records[indices[local_i]]["split"] = split
    return records


def split_summary(records: list[dict]) -> dict:
    counts = collections.Counter((r["split"], r["category"]) for r in records)
    splits = sorted({r["split"] for r in records})
    cats = sorted({r["category"] for r in records})
    totals = collections.Counter(r["split"] for r in records)
    return {
        "totals": dict(totals),
        "by_split_category": {s: {c: counts.get((s, c), 0) for c in cats} for s in splits},
    }
