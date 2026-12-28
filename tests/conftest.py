"""Shared pytest fixtures: offline stubs and fake LLM for unit tests."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.chat.pipeline import ChatPipeline  # noqa: E402
from src.chat.sessions import SessionStore  # noqa: E402
from src.config import load_config  # noqa: E402
from src.llm.base import LLMClient, LLMResponse  # noqa: E402
from src.nlp.classifier import Prediction  # noqa: E402

CATEGORIES = ["contract", "criminal", "intellectual_property", "family", "employment", "property", "other"]


def cls_json(category="employment", intent="rights", is_ambiguous=False, missing_info=None) -> str:
    return json.dumps(
        {
            "category": category,
            "intent": intent,
            "is_ambiguous": is_ambiguous,
            "missing_info": missing_info or [],
        }
    )


class StubClassifier:
    def __init__(self, category="employment", confidence=0.9, second=None, second_conf=None):
        self.category = category
        self.confidence = confidence
        self.second = second
        self.second_conf = second_conf

    def predict(self, text: str) -> Prediction:
        probs = {c: 0.0 for c in CATEGORIES}
        probs[self.category] = self.confidence
        if self.second:
            probs[self.second] = self.second_conf if self.second_conf is not None else max(0.0, 1.0 - self.confidence)
        ranking = sorted(probs.items(), key=lambda kv: (-kv[1], CATEGORIES.index(kv[0])))
        return Prediction(
            category=ranking[0][0],
            confidence=ranking[0][1],
            probabilities=probs,
            ranking=ranking,
        )


class StubRetriever:
    def __init__(self, results=None):
        if results is None:
            results = [
                {
                    "chunk_id": "c1",
                    "record_id": "r1",
                    "text": "In California, an employer can generally fire an at-will employee at any time without notice.",
                    "source": "fixture",
                    "category": "employment",
                    "score": 0.92,
                }
            ]
        self.results = results
        self.queries: list[str] = []

    def search(self, query: str, top_k: int = 5):
        self.queries.append(query)
        return self.results[:top_k]


class ScriptedLLM(LLMClient):
    """Returns canned responses in order; exceptions can be scripted too."""

    name = "scripted"

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> LLMResponse:
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError("Unexpected extra LLM call; no scripted response left.")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMResponse(text=item, model="scripted", latency_ms=1.0)


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(load_config())
    c["eval"]["feedback_path"] = str(tmp_path / "feedback.jsonl")
    return c


@pytest.fixture
def make_pipeline(cfg, tmp_path):
    def _make(llm, classifier=None, retriever=None, store=None):
        return ChatPipeline(
            cfg,
            classifier or StubClassifier(),
            retriever or StubRetriever(),
            llm,
            store or SessionStore(feedback_path=tmp_path / "feedback.jsonl"),
        )

    return _make


@pytest.fixture
def answer_text():
    return (
        "Direct answer: In California, an employer can fire an at-will employee at any time without notice [S1].\n"
        "Explanation: At-will employment allows either side to end the relationship [S1].\n"
        "Limits: This is general information, not legal advice."
    )
