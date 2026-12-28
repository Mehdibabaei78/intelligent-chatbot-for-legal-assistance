"""Analyze survey responses (eval/survey/responses.csv) and write eval/survey/results.json.

Usage:
    python eval/survey_analysis.py [--responses path]

Input CSV columns: rater_id, item_id, rating (1-5), comment (optional).
The target is more than 70% of ratings equal to 4 or 5. With no responses,
the result is marked pending.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import share_good_ratings  # noqa: E402
from src.config import load_config, resolve_path  # noqa: E402


def analyze(cfg: dict, responses_path: Path | None = None) -> dict:
    survey_dir = resolve_path(cfg["eval"]["survey_dir"], cfg)
    responses_path = responses_path or (survey_dir / "responses.csv")
    items_path = survey_dir / "survey_items.csv"
    item_cat: dict[str, str] = {}
    if items_path.exists():
        with open(items_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                item_cat[row["item_id"]] = row["category"]

    ratings: list[int] = []
    by_rater: dict[str, list[int]] = collections.defaultdict(list)
    by_cat: dict[str, list[int]] = collections.defaultdict(list)
    invalid = 0
    if responses_path.exists():
        with open(responses_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                raw = (row.get("rating") or "").strip()
                if not raw:
                    continue
                try:
                    value = int(float(raw))
                except ValueError:
                    invalid += 1
                    continue
                if value < 1 or value > 5:
                    invalid += 1
                    continue
                ratings.append(value)
                by_rater[(row.get("rater_id") or "unknown").strip()].append(value)
                cat = item_cat.get(row.get("item_id", ""), "unknown")
                by_cat[cat].append(value)

    share = share_good_ratings(ratings)
    target = float(cfg["eval"]["targets"]["user_relevance"])
    result = {
        "status": "done" if ratings else "pending",
        "responses_file": str(responses_path),
        "n_raters": len(by_rater),
        "n_ratings": len(ratings),
        "invalid_rows": invalid,
        "share_ratings_4_or_5": share,
        "mean_rating": (sum(ratings) / len(ratings)) if ratings else None,
        "target_share_4_or_5": target,
        "target_met": (share > target) if share is not None else None,
        "by_rater": {
            r: {"n": len(v), "share_4_or_5": share_good_ratings(v), "mean": sum(v) / len(v)}
            for r, v in sorted(by_rater.items())
        },
        "by_category": {
            c: {"n": len(v), "share_4_or_5": share_good_ratings(v), "mean": sum(v) / len(v)}
            for c, v in sorted(by_cat.items())
        },
    }
    survey_dir.mkdir(parents=True, exist_ok=True)
    with open(survey_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--responses", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    result = analyze(cfg, Path(args.responses) if args.responses else None)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
