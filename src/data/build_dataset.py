"""One-command dataset rebuild.

Usage:
    python -m src.data.build_dataset            # uses cached raw files or downloads them
    python -m src.data.build_dataset --force    # re-download raw files

Steps: download (if needed) -> adapt -> clean -> label -> merge small categories
-> split 80/10/10 -> chunks -> save -> export test label CSV for human review.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
import urllib.request
from pathlib import Path

from src.config import load_config, resolve_path
from src.data.adapter import load_legalqaeval
from src.data.chunk import build_chunks
from src.data.clean import content_hash
from src.data.label import (
    label_records_weak,
    label_records_with_llm,
    merge_small_categories,
)
from src.data.split import assign_splits, split_summary

REMOTE_FILES = {"val": "val.jsonl", "test": "test.jsonl"}


def download_raw(cfg: dict, force: bool = False) -> None:
    base = cfg["data"]["hf_base_url"].rstrip("/")
    for key, rel in cfg["data"]["raw_files"].items():
        dest = resolve_path(rel, cfg)
        if dest.exists() and not force:
            print(f"[data] raw file exists: {dest}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{base}/{REMOTE_FILES.get(key, key)}"
        print(f"[data] downloading {url} -> {dest}")
        req = urllib.request.Request(url, headers={"User-Agent": "legal-chatbot/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
            out.write(resp.read())


def clean_records(records: list[dict]) -> tuple[list[dict], dict]:
    """Drop empty rows and exact duplicates (by normalized question)."""
    seen: set[str] = set()
    kept: list[dict] = []
    dropped_empty = 0
    dropped_duplicate = 0
    for rec in records:
        if not rec["question"] or not rec["context"]:
            dropped_empty += 1
            continue
        key = content_hash(rec["question"])
        if key in seen:
            dropped_duplicate += 1
            continue
        seen.add(key)
        kept.append(rec)
    report = {"dropped_empty": dropped_empty, "dropped_duplicate": dropped_duplicate}
    return kept, report


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def export_test_labels_csv(records: list[dict], csv_path: Path, reviewed_path: Path | None = None) -> int:
    """Export test-split auto labels for human review (human columns left blank)."""
    rows = [r for r in records if r["split"] == "test"]
    rows.sort(key=lambda r: (r["category"], r["id"]))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "record_id", "question", "auto_category", "label_source", "merged_from",
        "jurisdiction", "human_category", "reviewer", "notes",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "record_id": r["id"],
                    "question": r["question"],
                    "auto_category": r["category"],
                    "label_source": r.get("label_source", ""),
                    "merged_from": r.get("merged_from", ""),
                    "jurisdiction": r.get("jurisdiction", ""),
                    "human_category": "",
                    "reviewer": "",
                    "notes": "",
                }
            )
    # Create a working copy for reviewers. Never overwrite an existing reviewed file.
    if reviewed_path is not None and not reviewed_path.exists():
        reviewed_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "r", encoding="utf-8") as src, open(reviewed_path, "w", encoding="utf-8") as dst:
            dst.write(src.read())
    return len(rows)


def _get_tokenizer(cfg: dict):
    try:
        from transformers import AutoTokenizer

        model_name = cfg["retrieval"]["embedding_model"]
        return AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception as exc:  # pragma: no cover - depends on local model cache
        print(f"[data] tokenizer not available ({exc}); using word-based chunking")
        return None


def _label_records(records: list[dict], cfg: dict) -> tuple[list[dict], str]:
    """Label records by config: llm when configured, else weak keywords."""
    categories = cfg["data"]["categories"]
    method = cfg["data"].get("labeling", {}).get("method", "auto")
    use_llm = False
    if method == "llm":
        use_llm = True
    elif method == "auto":
        from src.config import llm_is_configured

        use_llm = llm_is_configured(cfg)

    if use_llm:
        try:
            from src.llm.factory import create_llm
            from src.llm.prompts import load_prompt

            llm = create_llm(cfg)
            template = load_prompt(resolve_path(cfg["prompts"]["classify"], cfg))
            label_records_with_llm(
                records,
                llm,
                categories,
                template,
                auto_label=cfg["llm"].get("auto_category_label", "auto"),
            )
            return records, f"llm:{cfg['llm'].get('model', 'unknown')}"
        except Exception as exc:
            print(f"[data] LLM labeling failed ({exc}); falling back to weak keywords")
    label_records_weak(records)
    return records, "weak_keyword_v2"


def build(cfg: dict, force_download: bool = False) -> dict:
    download_raw(cfg, force=force_download)

    raw_paths = {k: resolve_path(v, cfg) for k, v in cfg["data"]["raw_files"].items()}
    records_raw = load_legalqaeval(raw_paths, cfg["data"]["dataset_id"])
    records = [r.to_dict() for r in records_raw]
    n_raw = len(records)

    records, clean_report = clean_records(records)

    # Labeling: label, then merge small categories into 'other'.
    records, label_source = _label_records(records, cfg)
    categories = cfg["data"]["categories"]
    records, merge_report = merge_small_categories(
        records, categories, min_size=cfg["data"]["min_category_size"]
    )

    # Split: stratified, fixed seed, near-duplicates kept together.
    split_cfg = cfg["data"]["split"]
    records = assign_splits(
        records,
        train_ratio=split_cfg["train"],
        val_ratio=split_cfg["val"],
        test_ratio=split_cfg["test"],
        seed=split_cfg["seed"],
        near_dup_threshold=cfg["data"]["near_duplicate_jaccard"],
    )

    # Chunks (~400 tokens, 50 overlap) for retrieval.
    chunk_cfg = cfg["data"]["chunk"]
    tokenizer = _get_tokenizer(cfg)
    chunks = build_chunks(
        records,
        max_tokens=chunk_cfg["max_tokens"],
        overlap_tokens=chunk_cfg["overlap_tokens"],
        tokenizer=tokenizer,
    )

    # Save.
    processed_dir = resolve_path(cfg["data"]["processed_dir"], cfg)
    processed_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(resolve_path(cfg["data"]["records_path"], cfg), records)
    write_jsonl(resolve_path(cfg["data"]["chunks_path"], cfg), chunks)
    splits_dir = resolve_path(cfg["data"]["splits_dir"], cfg)
    for split in ("train", "val", "test"):
        write_jsonl(splits_dir / f"{split}.jsonl", [r for r in records if r["split"] == split])

    # Export test labels for human review.
    review_cfg = cfg["data"]["human_review"]
    n_review = export_test_labels_csv(
        records,
        resolve_path(review_cfg["test_labels_csv"], cfg),
        resolve_path(review_cfg["test_labels_reviewed_csv"], cfg),
    )

    cat_counts = collections.Counter(r["category"] for r in records)
    report = {
        "dataset_id": cfg["data"]["dataset_id"],
        "raw_rows": n_raw,
        "after_cleaning": len(records),
        "cleaning": clean_report,
        "label_source": label_source,
        "labeling": merge_report,
        "category_counts": dict(cat_counts),
        "split": split_summary(records),
        "n_chunks": len(chunks),
        "chunk_settings": chunk_cfg,
        "test_label_csv_rows": n_review,
        "test_label_csv": review_cfg["test_labels_csv"],
        "test_label_reviewed_csv": review_cfg["test_labels_reviewed_csv"],
    }
    report_path = resolve_path(cfg["data"]["report_path"], cfg)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Rebuild the processed dataset.")
    parser.add_argument("--force", action="store_true", help="Re-download raw dataset files.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    report = build(cfg, force_download=args.force)
    print(json.dumps(report, indent=2))
    if report["test_label_csv_rows"] < cfg["data"]["human_review"]["min_rows"]:
        print("[data] WARNING: fewer test rows than the human review minimum", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
