"""Category classifier: Logistic Regression on embeddings (default), with metrics + persistence."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


@dataclass
class Prediction:
    category: str
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)
    ranking: list[tuple[str, float]] = field(default_factory=list)

    @property
    def top2(self) -> list[tuple[str, float]]:
        return self.ranking[:2]

    @property
    def margin(self) -> float:
        if len(self.ranking) < 2:
            return 1.0
        return float(self.ranking[0][1] - self.ranking[1][1])


class CategoryClassifier:
    def __init__(self, embedder, categories: list[str], C: float = 4.0, max_iter: int = 3000, class_weight: str | None = "balanced"):
        self.embedder = embedder
        self.categories = list(categories)
        self.C = C
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.model: LogisticRegression | None = None

    def fit(self, questions: list[str], labels: list[str]) -> "CategoryClassifier":
        if not questions:
            raise ValueError("No training examples.")
        X = self.embedder.encode(questions)
        y = np.array(labels)
        self.model = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            class_weight=self.class_weight,
            random_state=0,
        )
        self.model.fit(X, y)
        return self

    def _ensure(self) -> LogisticRegression:
        if self.model is None:
            raise RuntimeError("Classifier is not trained or loaded.")
        return self.model

    def predict_proba(self, text: str) -> dict[str, float]:
        model = self._ensure()
        X = self.embedder.encode([text])
        probs = model.predict_proba(X)[0]
        out = {c: 0.0 for c in self.categories}
        for cls, p in zip(model.classes_, probs):
            out[str(cls)] = float(p)
        return out

    def predict(self, text: str) -> Prediction:
        probs = self.predict_proba(text)
        ranking = sorted(probs.items(), key=lambda kv: (-kv[1], self.categories.index(kv[0]) if kv[0] in self.categories else 999))
        top_cat, top_p = ranking[0]
        return Prediction(category=top_cat, confidence=float(top_p), probabilities=probs, ranking=ranking)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self._ensure(),
                "categories": self.categories,
                "C": self.C,
                "max_iter": self.max_iter,
                "class_weight": self.class_weight,
                "embedder": self.embedder.name,
            },
            p,
        )

    @classmethod
    def load(cls, path: str | Path, embedder) -> "CategoryClassifier":
        data = joblib.load(path)
        if data.get("embedder") and data["embedder"] != embedder.name:
            raise ValueError(f"Classifier was trained with embedder {data['embedder']!r}, got {embedder.name!r}.")
        obj = cls(
            embedder,
            data["categories"],
            C=data.get("C", 4.0),
            max_iter=data.get("max_iter", 3000),
            class_weight=data.get("class_weight", "balanced"),
        )
        obj.model = data["model"]
        return obj


def evaluate_classifier(classifier: CategoryClassifier, records: list[dict]) -> dict:
    """Evaluate on records with category labels. Returns accuracy, macro-F1, per-class, confusion."""
    if not records:
        return {"n": 0, "accuracy": None, "macro_f1": None, "per_class": {}, "confusion": {}, "labels": classifier.categories}
    y_true = [r["category"] for r in records]
    y_pred = [classifier.predict(r["question"]).category for r in records]
    labels = [c for c in classifier.categories if c in set(y_true) | set(y_pred)]
    per_class = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "n": len(records),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {
            c: {
                "precision": float(per_class[c]["precision"]),
                "recall": float(per_class[c]["recall"]),
                "f1": float(per_class[c]["f1-score"]),
                "support": int(per_class[c]["support"]),
            }
            for c in labels
        },
        "confusion": {"labels": labels, "matrix": cm.tolist()},
    }
