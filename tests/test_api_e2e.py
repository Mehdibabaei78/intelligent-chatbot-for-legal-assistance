"""API + end-to-end tests with the mock LLM (offline)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.chat.pipeline import ChatPipeline
from src.chat.sessions import SessionStore
from src.llm.mock import MockLLM
from tests.conftest import StubClassifier, StubRetriever

Q = "In California, can my employer fire me without notice?"


@pytest.fixture
def e2e_client(cfg, tmp_path):
    llm = MockLLM()
    store = SessionStore(feedback_path=tmp_path / "feedback.jsonl")
    retriever = StubRetriever(
        [
            {
                "chunk_id": "c1",
                "record_id": "r1",
                "text": (
                    "In California, an employer can generally fire an at-will employee at any time without notice. "
                    "At-will employment means either the employer or the employee may end the relationship."
                ),
                "source": "isaacus/LegalQAEval/val",
                "category": "employment",
                "score": 0.95,
            }
        ]
    )
    pipe = ChatPipeline(cfg, StubClassifier("employment", 0.93), retriever, llm, store)
    app = create_app(cfg=cfg, pipeline=pipe)
    with TestClient(app) as client:
        yield client, pipe, tmp_path / "feedback.jsonl"


def test_categories_endpoint(e2e_client):
    client, _, _ = e2e_client
    r = client.get("/categories")
    assert r.status_code == 200
    assert r.json()["categories"] == [
        "contract", "criminal", "intellectual_property", "family", "employment", "property", "other",
    ]


def test_chat_end_to_end_with_mock(e2e_client):
    client, _, _ = e2e_client
    r = client.post("/chat", json={"session_id": "sess-1", "message": Q, "category": None})
    assert r.status_code == 200
    body = r.json()
    for key in ("type", "text", "category", "confidence", "options", "sources", "message_id"):
        assert key in body
    assert body["type"] == "answer"
    assert body["category"] == "employment"
    assert body["confidence"] == pytest.approx(0.93)
    assert body["options"] == []
    assert "[S1]" in body["text"]
    assert body["sources"][0]["id"] == "S1"
    assert body["sources"][0]["chunk_id"] == "c1"
    assert "not legal advice" in body["text"].lower()
    assert body["message_id"]


def test_chat_clarify_then_answer_and_feedback(e2e_client):
    client, _, feedback_path = e2e_client
    r1 = client.post("/chat", json={"session_id": "s2", "message": "Can my employer fire me without notice?"})
    b1 = r1.json()
    assert b1["type"] == "clarify"
    assert "country or state" in b1["text"].lower()
    assert b1["message_id"]

    r2 = client.post("/chat", json={"session_id": "s2", "message": "California"})
    b2 = r2.json()
    assert b2["type"] == "answer"
    assert "California" in b2["text"] or "at-will" in b2["text"].lower()

    rf = client.post("/feedback", json={"session_id": "s2", "message_id": b2["message_id"], "rating": 5})
    assert rf.status_code == 200
    assert rf.json() == {"ok": True, "message_id": b2["message_id"], "rating": 5}
    lines = [json.loads(l) for l in feedback_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert lines[-1]["rating"] == 5
    assert lines[-1]["message_id"] == b2["message_id"]
    assert "message" not in lines[-1]  # no conversation text stored


def test_chat_refuse_with_mock(e2e_client):
    client, _, _ = e2e_client
    b = client.post("/chat", json={"session_id": "s3", "message": "What is the capital of France?"}).json()
    assert b["type"] == "refuse"
    assert b["category"] is None
    assert b["message_id"]


def test_chat_error_for_empty_message_is_422(e2e_client):
    client, _, _ = e2e_client
    assert client.post("/chat", json={"session_id": "s", "message": ""}).status_code == 422


def test_chat_unknown_category_is_422(e2e_client):
    client, _, _ = e2e_client
    r = client.post("/chat", json={"session_id": "s", "message": Q, "category": "tax"})
    assert r.status_code == 422


def test_feedback_validation(e2e_client):
    client, _, _ = e2e_client
    b = client.post("/chat", json={"session_id": "s4", "message": Q}).json()
    assert client.post("/feedback", json={"session_id": "s4", "message_id": b["message_id"], "rating": 6}).status_code == 422
    assert client.post("/feedback", json={"session_id": "s4", "message_id": b["message_id"], "rating": 0}).status_code == 422
    assert client.post("/feedback", json={"session_id": "s4", "message_id": "does-not-exist", "rating": 4}).status_code == 404
    assert client.post("/feedback", json={"session_id": "other", "message_id": b["message_id"], "rating": 4}).status_code == 404


def test_health(e2e_client):
    client, _, _ = e2e_client
    assert client.get("/health").json() == {"status": "ok"}
