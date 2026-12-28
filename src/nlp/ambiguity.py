"""Ambiguity checks and safety/scope rules (deterministic, config-driven)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# --- Urgent danger -----------------------------------------------------------
URGENT_PATTERNS = [
    r"\b(suicid\w*|kill myself|end my life|self[- ]harm|hurt myself)\b",
    r"\b(beat me|hits me|hit me|abusing me|abuse me|threaten\w* (to|me)|threaten\w* my life|attack(ed)? me)\b",
    r"\b(kidnap\w*|held against my will|held hostage|weapon|gun pointed|knife)\b",
    r"\b(emergency|in danger|right now|immediately|urgent(ly)?|about to be evicted tonight|about to be arrested)\b",
]

# Broad legal vocabulary used to spot non-legal questions.
LEGAL_TERMS = [
    r"law\w*", r"legal\w*", r"illegal\w*", r"lawyer\w*", r"attorney\w*", r"court\w*", r"judge\w*",
    r"sue", r"sued", r"suing", r"lawsuit\w*", r"liab\w*", r"rights?\b", r"obligat\w*", r"contract\w*",
    r"agreement\w*", r"lease\w*", r"rent\w*", r"tenant\w*", r"landlord\w*", r"evict\w*", r"property\b",
    r"police\w*", r"arrest\w*", r"criminal\w*", r"crime\w*", r"charge\w*", r"prison\w*", r"jail\w*",
    r"fine\w*", r"penalt\w*", r"guilty", r"innocent", r"trial\w*", r"witness\w*", r"evidence\b",
    r"divorce\w*", r"custody", r"marriage\w*", r"spouse", r"child\b", r"parent\w*", r"inherit\w*",
    r"will\b", r"estate\w*", r"tax\w*", r"employ\w*", r"boss\b", r"fired?\b", r"wage\w*", r"salary\w*",
    r"workplace\w*", r"discriminat\w*", r"copyright\w*", r"patent\w*", r"trademark\w*", r"plagiar\w*",
    r"privacy\w*", r"gdpr\w*", r"fraud\w*", r"defam\w*", r"compensat\w*", r"damages\b", r"citizen\w*",
    r"immigra\w*", r"visa\w*", r"police\b", r"complaint\w*", r"claim\w*", r"settle\w*", r"deed\w*",
    r"notar\w*", r"sign\w*", r"terms\b", r"clause\w*", r"breach\w*", r"refund\w*", r"consumer\w*",
    r"accident\w*", r"injur\w*", r"neglig\w*", r"assault\w*", r"theft\w*", r"robbery\w*", r"bail\b",
    r"license\w*", r"permit\w*", r"zoning\b", r"mortgage\w*", r"loan\w*", r"debt\w*", r"bankrupt\w*",
    r"restraining order", r"job\w*", r"resign\w*", r"quit\w*", r"hired?\b", r"warrant\w*",
    r"overtime", r"deposit\w*", r"refund\w*", r"shop?lift\w*", r"neighbou?r\w*",
    r"business\b", r"company\b", r"corporat\w*", r"shareholder\w*", r"partner\w*", r"insurance\w*",
]

_URGENT_RE = [re.compile(p, re.IGNORECASE) for p in URGENT_PATTERNS]
_LEGAL_RE = [re.compile(rf"\b(?:{p})\b", re.IGNORECASE) for p in LEGAL_TERMS]
_PERSONAL_RE = re.compile(
    r"\b(i|i'm|i've|i'd|i'll|me|my|mine|myself|we|we're|we've|our|ours|us)\b", re.IGNORECASE
)


def is_personal_question(text: str) -> bool:
    """True when the question is about the user's own situation (first-person markers)."""
    return bool(_PERSONAL_RE.search(text or ""))


def is_urgent(text: str) -> bool:
    return any(p.search(text or "") for p in _URGENT_RE)


def has_legal_terms(text: str) -> bool:
    return any(p.search(text or "") for p in _LEGAL_RE)


def is_non_legal(question: str) -> bool:
    """True when the question has no legal vocabulary at all."""
    return not has_legal_terms(question)


def _has_any(patterns: list[str], text: str) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def has_jurisdiction(text: str, cfg_jurisdiction_patterns: list[str]) -> bool:
    return _has_any(cfg_jurisdiction_patterns, text or "")


def has_contract_type(text: str, cfg_contract_type_patterns: list[str]) -> bool:
    return _has_any(cfg_contract_type_patterns, text or "")


@dataclass
class MissingFact:
    kind: str                      # "jurisdiction" | "contract_type"
    question: str
    assumption: str


def check_missing_facts(question: str, category: str | None, cfg: dict, already: list[str] | None = None) -> MissingFact | None:
    """Check one missing key fact at a time, most important first.

    Jurisdiction and contract type are required only for personal questions
    (first-person markers), not for general "what is ..." questions.
    """
    amb = cfg["ambiguity"]
    already = set(already or [])
    only_personal = amb.get("jurisdiction_only_personal", True)
    if only_personal and not is_personal_question(question):
        return None
    if amb.get("require_jurisdiction", True) and "jurisdiction" not in already:
        if not has_jurisdiction(question, amb["jurisdiction_patterns"]):
            return MissingFact(
                kind="jurisdiction",
                question="Which country or state does this apply to?",
                assumption="No jurisdiction was given; this answer uses general principles that may differ where you live.",
            )
    if category == "contract" and "contract_type" not in already:
        if not has_contract_type(question, amb["contract_type_patterns"]):
            return MissingFact(
                kind="contract_type",
                question="What type of contract is this (for example, a lease, an employment contract, or a sale of goods)?",
                assumption="The contract type was not given; this answer covers general contract principles.",
            )
    return None


def detail_question(missing_info: list[str]) -> str:
    """Turn the classifier's missing_info list into one specific question."""
    templates = {
        "jurisdiction": "Which country or state does this apply to?",
        "location": "Which country or state does this apply to?",
        "state": "Which state does this apply to?",
        "country": "Which country does this apply to?",
        "contract type": "What type of contract is this (for example, a lease, an employment contract, or a sale of goods)?",
        "date": "When did this happen?",
        "time": "When did this happen?",
        "timeline": "When did this happen?",
    }
    for item in missing_info:
        low = item.lower().strip()
        for key, text in templates.items():
            if key in low:
                return text
        if low:
            cleaned = re.sub(r"[.?!]+$", "", low)
            return f"Could you clarify this detail: {cleaned}?"
    return "Could you give one more detail about your situation?"
