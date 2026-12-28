"""Deterministic offline mock LLM.

It mimics the two prompt contracts so the whole pipeline, API, UI and tests can
run without a provider key:
- classification prompt  -> JSON {"category", "intent", "is_ambiguous", "missing_info"}
- answer prompt          -> structured answer with [S#] citations, or INSUFFICIENT_CONTEXT

The mock treats question and sources strictly as data.
"""
from __future__ import annotations

import json
import re
import time

from src.data.label import weak_label
from src.llm.base import LLMClient, LLMResponse

_SOURCE_BLOCK_RE = re.compile(r"^\[(S\d+)\][^\n]*\n(.*?)(?=\n\[S\d+\]|\Z)", re.MULTILINE | re.DOTALL)
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in", "on",
    "for", "and", "or", "if", "it", "its", "this", "that", "these", "those", "with", "as", "by",
    "at", "from", "can", "could", "would", "should", "do", "does", "did", "i", "my", "me", "you",
    "your", "we", "they", "he", "she", "what", "which", "who", "when", "where", "how", "why", "not",
    "have", "has", "had", "will", "about", "there", "their", "them", "but", "so", "than", "then",
}

_INTENT_PATTERNS = [
    ("definition", r"\b(what is|what are|define|definition|meaning of|explain)\b"),
    ("procedure", r"\b(how (do|can|to|should)|steps|process|procedure|file|apply|sue|claim|appeal)\b"),
    ("consequence", r"\b(penalty|punishment|sentence|consequence|what happens|liable|damages|fine|prison|jail)\b"),
    ("rights", r"\b(rights?|entitled|can i|may i|am i allowed|legal to|lawful|permitted|obligat)\b"),
]


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS and len(w) > 2]


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    return [p.strip() for p in parts if len(p.strip()) > 25]


def _detect_intent(question: str) -> str:
    q = question.lower()
    for intent, pat in _INTENT_PATTERNS:
        if re.search(pat, q):
            return intent
    return "other"


def _extract_after(prompt: str, label: str) -> str:
    idx = prompt.rfind(f"\n{label}:")
    if idx == -1:
        return ""
    rest = prompt[idx + len(label) + 2 :]
    return rest.split("\n", 1)[0].strip()


def _classify(prompt: str) -> str:
    m = re.search(r"Allowed categories:\s*(.+)", prompt)
    categories = [c.strip() for c in m.group(1).split(",")] if m else []
    q_idx = prompt.rfind("\nQuestion:")
    question = prompt[q_idx + len("\nQuestion:") :] if q_idx != -1 else prompt
    question = question.split("\nRules:")[0].strip()
    category = weak_label(question, "", categories or None)
    if category not in categories:
        category = "other"
    words = _words(question)
    is_ambiguous = len(words) < 2
    missing_info = ["more details about the situation"] if is_ambiguous else []
    payload = {
        "category": category,
        "intent": _detect_intent(question),
        "is_ambiguous": is_ambiguous,
        "missing_info": missing_info,
    }
    return json.dumps(payload)


def _parse_sources(prompt: str) -> list[tuple[str, str]]:
    s_idx = prompt.rfind("\nSources:")
    q_idx = prompt.rfind("\nQuestion:")
    if s_idx == -1 or q_idx == -1 or q_idx <= s_idx:
        return []
    block = prompt[s_idx + len("\nSources:") : q_idx].strip()
    return [(m.group(1), m.group(2).strip()) for m in _SOURCE_BLOCK_RE.finditer(block)]


def _answer(prompt: str) -> str:
    sources = _parse_sources(prompt)
    q_idx = prompt.rfind("\nQuestion:")
    question = prompt[q_idx + len("\nQuestion:") :].strip() if q_idx != -1 else ""
    q_words = set(_words(question))
    if not sources or not q_words:
        return "INSUFFICIENT_CONTEXT"

    best = None  # (score, sid, sentence)
    second = None
    for rank, (sid, text) in enumerate(sources):
        for sent in _sentences(text):
            overlap = len(q_words & set(_words(sent)))
            if overlap == 0:
                continue
            # Prefer higher-ranked sources slightly; normalise by sentence length.
            score = overlap / (1.0 + 0.02 * len(sent.split())) + (0.05 if rank == 0 else 0.0)
            if best is None or score > best[0]:
                if best and best[1] == sid:
                    second = best
                best = (score, sid, sent)
            elif second is None or score > second[0]:
                second = (score, sid, sent)

    if best is None:
        return "INSUFFICIENT_CONTEXT"
    _, sid, sentence = best
    if second is None or second[1] != sid:
        explanation = f"The cited passage supports this point [{sid}]."
    else:
        explanation = f"{second[2]} [{sid}]"
    return (
        f"Direct answer: {sentence} [{sid}]\n"
        f"Explanation: {explanation}\n"
        "Limits: This is general legal information based on the cited source, not legal advice. "
        "Rules vary by jurisdiction and the facts of your case."
    )


class MockLLM(LLMClient):
    """Offline deterministic LLM used by default and in tests."""

    name = "mock"

    def generate(self, prompt: str) -> LLMResponse:
        t0 = time.perf_counter()
        if "Return JSON only" in prompt and "Allowed categories:" in prompt:
            text = _classify(prompt)
        else:
            text = _answer(prompt)
        return LLMResponse(text=text, model=self.name, latency_ms=(time.perf_counter() - t0) * 1000.0)
