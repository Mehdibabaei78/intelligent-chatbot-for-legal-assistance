"""Train the category classifier and report validation metrics.

Usage:
    python -m src.nlp.train

Per spec: Logistic Regression on embeddings; try DistilBERT only if validation
accuracy is below classifier.distilbert_threshold (80%).
"""
from __future__ import annotations

import argparse
import json

from src.config import load_config, resolve_path
from src.data.adapter import Record
from src.nlp.classifier import CategoryClassifier, evaluate_classifier
from src.retrieval.embed import get_embedder


def load_split(cfg: dict, split: str) -> list[dict]:
    path = resolve_path(cfg["data"]["splits_dir"], cfg) / f"{split}.jsonl"
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def train(cfg: dict) -> dict:
    categories = cfg["data"]["categories"]
    train_rows = load_split(cfg, "train")
    val_rows = load_split(cfg, "val")
    embedder = get_embedder(cfg)

    clf_cfg = cfg["classifier"]
    classifier = CategoryClassifier(
        embedder,
        categories,
        C=float(clf_cfg.get("C", 4.0)),
        max_iter=int(clf_cfg.get("max_iter", 3000)),
        class_weight=clf_cfg.get("class_weight", "balanced"),
    ).fit([r["question"] for r in train_rows], [r["category"] for r in train_rows])

    train_metrics = evaluate_classifier(classifier, train_rows)
    val_metrics = evaluate_classifier(classifier, val_rows)
    label_sources = sorted({r.get("label_source", "") for r in train_rows})

    out = {
        "model_type": "logistic_regression_on_" + embedder.name,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "train_label_source": label_sources,
        "train_accuracy": train_metrics["accuracy"],
        "val_metrics": val_metrics,
        "distilbert_threshold": clf_cfg.get("distilbert_threshold", 0.80),
        "distilbert_triggered": bool(val_metrics["accuracy"] < clf_cfg.get("distilbert_threshold", 0.80)),
    }
    classifier.save(resolve_path(clf_cfg["model_path"], cfg))
    with open(resolve_path(clf_cfg["metrics_path"], cfg), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    out = train(cfg)
    print(json.dumps(out, indent=2))
    if out["distilbert_triggered"]:
        print("[train] Validation accuracy is below the DistilBERT threshold (80%). "
              "Consider trying DistilBERT (documented option in docs/DECISIONS.md).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
