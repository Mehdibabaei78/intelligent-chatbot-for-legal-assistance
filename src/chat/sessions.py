"""In-memory session store and anonymous feedback log.

No personal data is stored: conversation text lives only in process memory and is
lost on restart. Feedback is appended as {timestamp, session_id, message_id, rating}
with no message text.
"""
from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class Message:
    message_id: str
    role: str  # "user" | "assistant"
    text: str
    type: str = "answer"
    category: str | None = None
    confidence: float = 0.0
    options: list[str] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    timestamp: str = ""
    intent: str | None = None

    def to_dict(self) -> dict:
        return {
            "message_id": self.message_id,
            "role": self.role,
            "text": self.text,
            "type": self.type,
            "category": self.category,
            "confidence": self.confidence,
            "options": self.options,
            "sources": self.sources,
            "timestamp": self.timestamp,
            "intent": self.intent,
        }


@dataclass
class Pending:
    kind: str  # jurisdiction | contract_type | detail | category | switch
    original_question: str
    options: list[str] = field(default_factory=list)
    suggested_category: str | None = None
    assumption: str = ""
    original_selected: str | None = None


@dataclass
class Session:
    session_id: str
    history: list[Message] = field(default_factory=list)
    pending: Pending | None = None
    clarify_count: int = 0
    provided_facts: list[str] = field(default_factory=list)
    ignore_switch: bool = False

    def last_turns(self, n_messages: int = 6) -> list[Message]:
        return self.history[-n_messages:] if n_messages > 0 else []

    def format_history(self, n_messages: int = 6, max_chars: int = 400) -> str:
        turns = self.last_turns(n_messages)
        if not turns:
            return "(none)"
        lines = []
        for m in turns:
            role = "User" if m.role == "user" else "Assistant"
            text = (m.text or "").replace("\n", " ")[:max_chars]
            lines.append(f"{role}: {text}")
        return "\n".join(lines)


class SessionStore:
    def __init__(self, feedback_path: str | Path | None = None, max_history: int = 24) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()
        self.feedback_path = str(feedback_path) if feedback_path is not None else None
        self.max_history = max_history

    def get_or_create(self, session_id: str) -> Session:
        sid = (session_id or "").strip() or uuid.uuid4().hex
        with self._lock:
            if sid not in self._sessions:
                self._sessions[sid] = Session(session_id=sid)
            return self._sessions[sid]

    def append_message(self, session_id: str, message: Message) -> Message:
        if not message.message_id:
            message.message_id = uuid.uuid4().hex
        if not message.timestamp:
            message.timestamp = datetime.now(timezone.utc).isoformat()
        with self._lock:
            session = self._sessions.setdefault(session_id, Session(session_id=session_id))
            session.history.append(message)
            if len(session.history) > self.max_history:
                session.history = session.history[-self.max_history :]
        return message

    def find_message(self, session_id: str, message_id: str) -> Message | None:
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return None
            for m in session.history:
                if m.message_id == message_id:
                    return m
        return None

    def reset(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session:
                session.history = []
                session.pending = None
                session.clarify_count = 0
                session.provided_facts = []
                session.ignore_switch = False

    def record_feedback(self, session_id: str, message_id: str, rating: int) -> dict:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": session_id,
            "message_id": message_id,
            "rating": int(rating),
        }
        if self.feedback_path:
            path = Path(self.feedback_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def clear_all(self) -> None:
        with self._lock:
            self._sessions.clear()
