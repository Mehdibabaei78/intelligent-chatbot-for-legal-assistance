"""Dataset adapters. Convert raw dataset rows into the normalized record schema:
id, question, answer, context, category, source (+ metadata fields).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.data.clean import clean_text

REQUIRED_FIELDS = ("id", "question", "answer", "context", "category", "source")

_JURISDICTIONS = [
    ("united_states", r"\b(united states|u\.?s\.?a?\.?|usa|american|federal|california|new york|texas|florida|illinois|virginia|washington|massachusetts|pennsylvania|ohio|georgia|arizona|colorado|michigan|new jersey|north carolina)\b"),
    ("united_kingdom", r"\b(united kingdom|uk|u\.k\.|britain|british|england|wales|scotland|northern ireland)\b"),
    ("australia", r"\b(australia|australian|new south wales|victoria|queensland)\b"),
    ("canada", r"\b(canada|canadian|ontario|quebec|british columbia)\b"),
    ("india", r"\b(india|indian|supreme court of india|ipc|crpc)\b"),
    ("european_union", r"\b(european union|eu law|gdpr|european)\b"),
    ("pakistan", r"\b(pakistan|pakistani)\b"),
    ("other", r"\b(south africa|nigeria|singapore|malaysia|china|japan|germany|france|brazil|mexico|russia|iran|iraq|turkey|israel|egypt|kenya|ghana|new zealand|ireland|philippines|indonesia)\b"),
]


def guess_jurisdiction(text: str) -> str:
    """Best-effort jurisdiction hint from a passage. Not a legal determination."""
    lowered = text.lower()
    best, best_pos = "unknown", len(lowered) + 1
    for name, pattern in _JURISDICTIONS:
        m = re.search(pattern, lowered)
        if m and m.start() < best_pos:
            best, best_pos = name, m.start()
    return best


@dataclass
class Record:
    id: str
    question: str
    answer: str
    context: str
    category: str
    source: str
    gold_answers: list[str] = field(default_factory=list)
    label_source: str = ""
    jurisdiction: str = "unknown"
    split: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Record":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


def normalize_record(raw: dict, source: str, id_prefix: str = "") -> Record | None:
    """Adapt one LegalQAEval row (id, text, question, answers) to a Record."""
    question = clean_text(str(raw.get("question", "")))
    context = clean_text(str(raw.get("text", "")))
    if not question or not context:
        return None

    answers_raw = raw.get("answers") or []
    gold_answers: list[str] = []
    for a in answers_raw:
        if isinstance(a, dict):
            text = clean_text(str(a.get("text", "")))
        else:
            text = clean_text(str(a))
        if text:
            gold_answers.append(text)
    # Keep unique gold answers, preserving order.
    gold_answers = list(dict.fromkeys(gold_answers))
    answer = gold_answers[0] if gold_answers else ""

    raw_id = str(raw.get("id", "")) or f"{id_prefix}{abs(hash(question))}"
    rid = (id_prefix + raw_id).replace(" ", "_")

    return Record(
        id=rid,
        question=question,
        answer=answer,
        context=context,
        category="other",  # assigned by labeling later
        source=source,
        gold_answers=gold_answers,
        label_source="",
        jurisdiction=guess_jurisdiction(question + " " + context),
    )


def load_legalqaeval(paths: dict[str, Path], dataset_id: str = "isaacus/LegalQAEval") -> list[Record]:
    """Load the downloaded LegalQAEval JSONL files (val.jsonl + test.jsonl)."""
    records: list[Record] = []
    for hf_split, path in paths.items():
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Raw dataset file not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                rec = normalize_record(raw, source=f"{dataset_id}/{hf_split}")
                if rec is None:
                    continue
                rec.split = ""  # original split kept out of normalized records
                records.append(rec)
    return records
