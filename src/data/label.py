"""Category labeling.

Preference order (per spec):
1. Dataset labels (LegalQAEval has none).
2. LLM labeling when a real LLM provider with a key is configured.
3. Deterministic weak keyword labeling on the question (used offline / with the mock LLM).

Weak labels come from the question text only, so the question-only category
classifier can learn them. Every record records its label_source.
Categories with fewer than `min_category_size` records are merged into `other`
and reported.
"""
from __future__ import annotations

import collections
import json
import re

CATEGORY_ORDER = ["contract", "criminal", "intellectual_property", "family", "employment", "property", "other"]

# Question-focused keyword lists (weak_keyword_v2). Tuned for coverage of the
# LegalQAEval question style, not for legal precision.
CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "contract": [
        r"contract\w*", r"agreement\w*", r"treat(y|ies)", r"breach\w*", r"consideration",
        r"clause\w*", r"obligation\w*", r"nda", r"non[- ]?compete", r"warrant(y|ies)",
        r"terms and conditions", r"terms of service", r"eula", r"covenant\w*", r"promise\w*",
    ],
    "criminal": [
        r"criminal\w*", r"crime\w*", r"felony\w*", r"misdemeanou?r\w*", r"arrest\w*",
        r"prosecut\w*", r"murder\w*", r"theft\w*", r"robbery", r"assault\w*", r"bail",
        r"convict\w*", r"sentenc\w*", r"defendant\w*", r"offen[cs]e\w*", r"prison\w*",
        r"jail\w*", r"probation", r"parole\w*", r"fraud\w*", r"homicide", r"manslaughter",
        r"police\w*", r"warrant\w*", r"guilty", r"plea\w*", r"trial\w*", r"jury",
        r"judge\w*", r"court\w*", r"appeal\w*", r"evidence", r"witness\w*",
        r"law enforcement", r"death penalty", r"dui", r"drunk driv\w*", r"accused",
        r"suspect\w*",
    ],
    "intellectual_property": [
        r"copyright\w*", r"patent\w*", r"trademark\w*", r"intellectual property",
        r"plagiar\w*", r"infring\w*", r"fair use", r"trade secret\w*", r"creative commons",
        r"licen[cs]ing", r"licen[cs]e agreement", r"software licen[cs]e", r"piracy",
        r"royalt\w*", r"dmca", r"authorship", r"inventor\w*", r"invention\w*",
        r"brand name", r"logo\w*",
    ],
    "family": [
        r"divorce\w*", r"custody", r"marriage", r"married", r"child support", r"adoption",
        r"alimony", r"spouse\w*", r"marital", r"prenup\w*", r"family law", r"parental",
        r"visitation", r"guardianship", r"domestic violence", r"child custody", r"wife",
        r"husband", r"inherit\w*", r"last will", r"will and testament", r"probate", r"estate\w*",
        r"matrimon\w*", r"child\w*", r"parent\w*",
    ],
    "employment": [
        r"employ\w*", r"worker\w*", r"workplace", r"wage\w*", r"discriminat\w*",
        r"dismissal", r"fired?", r"unemployment", r"labou?r law", r"union\w*",
        r"overtime", r"severance", r"resign\w*", r"quit\w*", r"job\w*", r"boss\w*",
        r"colleague\w*", r"vacation", r"maternity", r"paternity", r"pension\w*",
        r"retirement", r"benefits", r"hired?", r"hiring", r"harass\w*", r"sick leave",
        r"salary", r"salaries", r"working (hours|conditions|from home)", r"strike\w*",
        r"intern\w*",
    ],
    "property": [
        r"property", r"real estate", r"deed\w*", r"evict\w*", r"landlord\w*",
        r"tenant\w*", r"zoning", r"easement\w*", r"mortgage\w*", r"trespass\w*",
        r"premises", r"rent\w*", r"homeowner\w*", r"neighbou?r\w*", r"boundary",
        r"ownership", r"condominium", r"hoa", r"lease\w*", r"land", r"house\w*",
        r"apartment\w*", r"dwelling\w*", r"squatter\w*", r"adverse possession", r"flat",
        r"building code\w*", r"construct\w*",
    ],
}

# Pre-compiled to avoid repeated work.
_COMPILED: dict[str, list[re.Pattern]] = {
    cat: [re.compile(rf"\b(?:{p})\b", re.IGNORECASE) for p in pats]
    for cat, pats in CATEGORY_KEYWORDS.items()
}


def keyword_scores(question: str, context: str = "") -> dict[str, int]:
    """Score each category by the number of distinct keyword patterns in the question."""
    q = question or ""
    scores: dict[str, int] = {}
    for cat in CATEGORY_ORDER:
        if cat == "other":
            continue
        score = sum(1 for pat in _COMPILED.get(cat, []) if pat.search(q))
        if score:
            scores[cat] = score
    return scores


def weak_label(question: str, context: str = "", categories: list[str] | None = None) -> str:
    """Pick the category with the most keyword hits in the question; 'other' when none.

    `context` is accepted for signature compatibility and is not used: labels must
    be predictable from the question alone (the classifier only sees the question).
    """
    allowed = categories or CATEGORY_ORDER
    scores = keyword_scores(question)
    best_cat, best_score = "other", 0
    for cat in CATEGORY_ORDER:  # deterministic tie-break by CATEGORY_ORDER
        if cat not in allowed or cat == "other":
            continue
        s = scores.get(cat, 0)
        if s > best_score:
            best_cat, best_score = cat, s
    return best_cat if best_cat in allowed else "other"


def label_records_weak(records: list[dict], label_source: str = "weak_keyword_v2") -> list[dict]:
    for rec in records:
        rec["category"] = weak_label(rec["question"], rec.get("context", ""))
        rec["label_source"] = label_source
    return records


def label_records_with_llm(
    records: list[dict],
    llm,
    categories: list[str],
    prompt_template,
    classify_prompt=None,
    auto_label: str = "auto",
    label_source: str | None = None,
) -> list[dict]:
    """Label records with the LLM classifier prompt. Falls back to weak_label per row on failure."""
    from src.nlp.schema import SchemaError, parse_classifier_output

    source = label_source or f"llm:{getattr(llm, 'name', 'unknown')}"
    for rec in records:
        try:
            prompt = prompt_template.render(
                categories=", ".join(categories),
                selected_category=auto_label,
                history="(none)",
                question=rec["question"] + "\n\nContext: " + rec["context"][:1500],
            )
            out = parse_classifier_output(llm.generate(prompt).text, categories)
            cat = out.category if out.category in categories else "other"
            rec["category"] = cat
            rec["label_source"] = source
        except (SchemaError, Exception):
            rec["category"] = weak_label(rec["question"], rec.get("context", ""), categories)
            rec["label_source"] = "weak_keyword_fallback_v2"
    return records


def merge_small_categories(
    records: list[dict],
    categories: list[str],
    min_size: int = 50,
    protected: tuple[str, ...] = ("other",),
) -> tuple[list[dict], dict]:
    """Merge categories with fewer than min_size records into 'other'. Returns a report."""
    counts = collections.Counter(r["category"] for r in records)
    merged: dict[str, int] = {}
    for cat in categories:
        if cat in protected:
            continue
        n = counts.get(cat, 0)
        if n < min_size:
            merged[cat] = n
    for rec in records:
        if rec["category"] in merged:
            rec["merged_from"] = rec["category"]
            rec["category"] = "other"
    final_counts = collections.Counter(r["category"] for r in records)
    report = {
        "min_category_size": min_size,
        "counts_before_merge": {c: counts.get(c, 0) for c in categories},
        "merged_into_other": merged,
        "counts_after_merge": {c: final_counts.get(c, 0) for c in categories},
    }
    return records, report


def load_chunks_for_index(chunks_path, splits: list[str]) -> list[dict]:
    rows = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not splits or row.get("split") in splits:
                rows.append(row)
    return rows
