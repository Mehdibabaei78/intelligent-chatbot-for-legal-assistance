"""Prepare the user-relevance survey pack.

The user runs the survey. This script:
1. Reads the latest test outputs (eval/outputs/test_outputs.jsonl) and test rows.
2. Picks 15 answers per rater, balanced across categories, and repeats them for
   `survey.raters` (default 10) raters.
3. Writes:
   - eval/survey/survey_items.csv      (item_id, category, question, answer, sources)
   - eval/survey/responses_template.csv (rater_id, item_id, rating 1-5, comment)
   - eval/survey/README.md             (instructions for raters)

After raters fill responses.csv (copy of the template), run eval/survey_analysis.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path  # noqa: E402


def make_pack(cfg: dict) -> dict:
    out_path = resolve_path(cfg["eval"]["outputs_dir"], cfg) / "test_outputs.jsonl"
    test_path = resolve_path(cfg["data"]["splits_dir"], cfg) / "test.jsonl"
    if not out_path.exists():
        raise FileNotFoundError(f"{out_path} not found. Run `python eval/run.py` first.")
    outputs = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = {json.loads(l)["id"]: json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for o in outputs:
        r = rows.get(o["record_id"])
        if r is None or o["type"] not in ("answer", "refuse"):
            continue
        by_cat[r["category"]].append(
            {
                "record_id": r["id"],
                "category": r["category"],
                "question": r["question"],
                "system_type": o["type"],
                "answer": o["text"],
                "sources": ",".join(s["id"] for s in o.get("sources", [])),
            }
        )

    per_rater = int(cfg["eval"].get("survey_items_per_rater", 15))
    raters = int(cfg["eval"].get("survey_raters", 10))
    cats = [c for c in cfg["data"]["categories"] if by_cat.get(c)]
    # Balanced mix: round-robin across categories so 15 items cover as many categories as possible.
    selected: list[dict] = []
    banks = {c: list(by_cat[c]) for c in cats}
    idx = 0
    while len(selected) < per_rater and any(banks.values()):
        c = cats[idx % len(cats)]
        if banks[c]:
            selected.append(banks[c].pop(0))
        idx += 1
    items = []
    for i, item in enumerate(selected, start=1):
        items.append({"item_id": f"item-{i:02d}", **item})

    survey_dir = resolve_path(cfg["eval"]["survey_dir"], cfg)
    survey_dir.mkdir(parents=True, exist_ok=True)
    with open(survey_dir / "survey_items.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "record_id", "category", "question", "system_type", "answer", "sources"])
        w.writeheader()
        w.writerows(items)

    template_path = survey_dir / "responses_template.csv"
    with open(template_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rater_id", "item_id", "rating", "comment"])
        for rater in range(1, raters + 1):
            for item in items:
                w.writerow([f"rater-{rater:02d}", item["item_id"], "", ""])

    readme = survey_dir / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# User relevance survey",
                "",
                f"- Raters needed: **{raters}** (for example, students).",
                f"- Items per rater: **{per_rater}** answers, balanced across categories: {dict(Counter(i['category'] for i in items))}.",
                "- Each rater reads `survey_items.csv` and rates every item from 1 (not relevant / wrong) to 5 (very relevant / correct).",
                "- Copy `responses_template.csv` to `responses.csv` and fill the `rating` column for each row. Comments are optional.",
                "- Target: more than 70% of ratings are 4 or 5.",
                "- Then run: `python eval/survey_analysis.py` to get `eval/survey/results.json`.",
                "- Results are marked **pending** until `responses.csv` has ratings.",
                "",
                "Item categories: " + ", ".join(f"{k}={v}" for k, v in sorted(Counter(i['category'] for i in items).items())),
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "survey_dir": str(survey_dir),
        "items": len(items),
        "raters": raters,
        "rows_in_template": len(items) * raters,
        "categories": dict(Counter(i["category"] for i in items)),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    print(json.dumps(make_pack(cfg), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
