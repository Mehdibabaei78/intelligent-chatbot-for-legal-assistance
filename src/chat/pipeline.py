"""Chat pipeline: classify -> ambiguity -> hybrid retrieval -> cited answer.

Flow (spec section 5):
  question + selected category
    -> classify category (ML) and intent/ambiguity (LLM)
    -> clarify when ambiguous
    -> hybrid retrieval top 5
    -> refuse when evidence is below threshold
    -> generate cited answer
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from src.chat import safety
from src.chat.sessions import Message, Pending, Session, SessionStore
from src.config import resolve_path
from src.data.clean import sanitize_user_input
from src.llm.base import LLMClient, LLMError
from src.llm.prompts import PromptTemplate, load_prompt
from src.nlp.ambiguity import (
    check_missing_facts,
    detail_question,
    has_contract_type,
    has_jurisdiction,
    is_non_legal,
    is_personal_question,
    is_urgent,
)
from src.nlp.schema import ClassifierOutput, SchemaError, parse_classifier_output

_CITATION_RE = re.compile(r"\[(S\d+)\]")


@dataclass
class ChatResult:
    type: str  # answer | clarify | refuse | error
    text: str
    category: str | None
    confidence: float
    options: list[str] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    message_id: str = ""

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "text": self.text,
            "category": self.category,
            "confidence": self.confidence,
            "options": self.options,
            "sources": self.sources,
            "message_id": self.message_id,
        }


class ChatPipeline:
    def __init__(
        self,
        cfg: dict,
        classifier,
        retriever,
        llm: LLMClient,
        session_store: SessionStore,
        classify_prompt: PromptTemplate | None = None,
        answer_prompt: PromptTemplate | None = None,
    ) -> None:
        self.cfg = cfg
        self.classifier = classifier
        self.retriever = retriever
        self.llm = llm
        self.store = session_store
        self.categories: list[str] = list(cfg["data"]["categories"])
        self.classify_prompt = classify_prompt or load_prompt(resolve_path(cfg["prompts"]["classify"], cfg))
        self.answer_prompt = answer_prompt or load_prompt(resolve_path(cfg["prompts"]["answer"], cfg))
        self.confident_threshold = float(cfg["classifier"]["confident_threshold"])
        self.close_margin = float(cfg["classifier"]["close_margin"])
        self.max_clarifications = int(cfg["ambiguity"]["max_clarifications"])
        self.max_retries = int(cfg["llm"].get("max_retries", 1))
        self.top_k = int(cfg["retrieval"]["top_k"])
        self.min_score = float(cfg["retrieval"]["min_score"])
        self.disclaimer = cfg["project"]["disclaimer"]
        self.auto_label = cfg["llm"].get("auto_category_label", "auto")

    # ------------------------------------------------------------------ public
    def handle(self, session_id: str, message: str, category: str | None = None) -> ChatResult:
        session = self.store.get_or_create(session_id)
        session_id = session.session_id

        message = sanitize_user_input(message or "", int(self.cfg["chat"].get("max_message_chars", 2000)))
        selected = self._normalize_category(category)
        if category is not None and selected is None and str(category).strip().lower() not in ("", "auto", "none", "null"):
            return self._respond(session, "error", f"Unknown category: {category}.", None, 0.0, options=list(self.categories))

        self.store.append_message(
            session_id, Message(message_id=uuid.uuid4().hex, role="user", text=message or "(empty)")
        )
        if not message:
            return self._respond(session, "error", "Please enter a question.", None, 0.0)

        # 1) Urgent danger always wins.
        if is_urgent(message):
            return self._refuse(session, safety.urgent_response(), None, 0.0)

        # 2) Resolve a pending clarification reply, or treat as a new question.
        effective_question = message
        assumptions: list[str] = []
        pending = session.pending
        resolved_pending = False
        ignore_switch = False
        if pending is not None:
            resolved = self._resolve_pending(session, pending, message)
            if resolved is not None:
                effective_question, selected, ignore_switch = resolved
                resolved_pending = True
            else:
                session.clarify_count = 0
                session.provided_facts = []
                session.ignore_switch = False
        session.pending = None

        # 3) Scope: non-legal question.
        if is_non_legal(effective_question):
            return self._refuse(session, safety.non_legal_response(), None, 0.0)

        # 4) ML category classifier.
        pred = self.classifier.predict(effective_question)
        category_final: str | None = None

        if selected is not None:
            confident = pred.confidence >= self.confident_threshold
            if selected != pred.category and confident and not ignore_switch and self._can_clarify(session):
                question = (
                    f"You selected {selected}, but this looks like a {pred.category} question. "
                    f"Should I answer it as {pred.category}?"
                )
                pending_new = Pending(
                    kind="switch",
                    original_question=effective_question,
                    options=[pred.category, selected],
                    suggested_category=pred.category,
                    original_selected=selected,
                )
                return self._clarify(session, question, pred.category, pred.confidence, pending_new, [pred.category, selected])
            category_final = selected
        else:
            if len(pred.ranking) >= 2 and pred.margin < self.close_margin and self._can_clarify(session):
                options = [pred.ranking[0][0], pred.ranking[1][0]]
                question = (
                    f"Your question could be about {options[0]} or {options[1]}. "
                    "Which one should I use?"
                )
                pending_new = Pending(kind="category", original_question=effective_question, options=options)
                return self._clarify(session, question, pred.category, pred.confidence, pending_new, options)
            category_final = pred.category

        # 5) LLM classifier: intent + ambiguity (with schema validation and one retry).
        history = session.format_history(int(self.cfg["chat"].get("max_history_turns", 6)))
        prompt = self.classify_prompt.render(
            categories=", ".join(self.categories),
            selected_category=selected or self.auto_label,
            history=history,
            question=effective_question,
        )
        try:
            cls_out = self._call_classifier(prompt)
        except (LLMError, SchemaError) as exc:
            return self._respond(
                session,
                "error",
                "I could not analyze your question right now. Please try again.",
                pred.category,
                pred.confidence,
            )

        # 6) Ambiguity checks: missing key facts, then classifier-flagged ambiguity.
        if self._can_clarify(session):
            missing = check_missing_facts(
                effective_question,
                category_final,
                self.cfg,
                already=session.provided_facts,
            )
            if missing is not None:
                pending_new = Pending(
                    kind=missing.kind,
                    original_question=effective_question,
                    assumption=missing.assumption,
                )
                return self._clarify(session, missing.question, category_final, pred.confidence, pending_new)
            if cls_out.is_ambiguous:
                question = detail_question(cls_out.missing_info)
                pending_new = Pending(
                    kind="detail",
                    original_question=effective_question,
                    assumption="Some details were not provided; this answer states assumptions.",
                )
                return self._clarify(session, question, category_final, pred.confidence, pending_new)
        else:
            assumptions = self._collect_assumptions(effective_question, category_final, session)
            if cls_out.is_ambiguous:
                assumptions.append("Some details were not provided; this answer states assumptions.")

        # 7) Hybrid retrieval.
        results = []
        try:
            results = self.retriever.search(effective_question, top_k=self.top_k)
        except Exception:
            results = []
        best_score = results[0]["score"] if results else 0.0
        if not results or best_score < self.min_score:
            return self._refuse(
                session,
                "I could not find enough reliable information in my legal sources to answer this. "
                "Try rephrasing your question or choose a category: " + ", ".join(self.categories) + ".",
                category_final,
                pred.confidence,
                options=list(self.categories),
            )

        # 8) Generate a cited answer from the sources only.
        sources_payload, chunks_text = self._format_sources(results)
        answer_prompt = self.answer_prompt.render(
            category=category_final,
            retrieved_chunks=chunks_text,
            question=effective_question,
        )
        try:
            raw_answer = self._call_answer(answer_prompt)
        except LLMError:
            return self._respond(
                session,
                "error",
                "The answer service is unavailable right now. Please try again.",
                category_final,
                pred.confidence,
            )

        text = raw_answer.strip()
        if text == "INSUFFICIENT_CONTEXT" or text.startswith("INSUFFICIENT_CONTEXT"):
            return self._refuse(
                session,
                "The sources I found are not enough to answer this question reliably. "
                "Try adding details or choose a category: " + ", ".join(self.categories) + ".",
                category_final,
                pred.confidence,
                options=list(self.categories),
            )

        valid_ids = {s["id"] for s in sources_payload}
        cited = set(_CITATION_RE.findall(text))
        if not cited or not cited.issubset(valid_ids):
            return self._respond(
                session,
                "error",
                "The answer could not be checked against the sources. Please try again.",
                category_final,
                pred.confidence,
            )

        if assumptions:
            text = "Assumptions: " + " ".join(dict.fromkeys(assumptions)) + "\n\n" + text
        text = text + "\n\n" + self.disclaimer

        # Only return the sources that are actually cited, renumbered in citation order.
        order = sorted(cited, key=lambda sid: int(sid[1:]))
        cited_sources = [s for s in sources_payload if s["id"] in cited]
        return self._respond(
            session,
            "answer",
            text,
            category_final,
            pred.confidence,
            sources=cited_sources,
            reset=True,
        )

    # --------------------------------------------------------------- helpers
    def _normalize_category(self, category: str | None) -> str | None:
        if category is None:
            return None
        c = str(category).strip().lower()
        if c in ("", "auto", "none", "null"):
            return None
        return c if c in self.categories else None

    def _can_clarify(self, session: Session) -> bool:
        return session.clarify_count < self.max_clarifications

    def _resolve_pending(
        self, session: Session, pending: Pending, message: str
    ) -> tuple[str, str | None, bool] | None:
        """Return (effective_question, selected_category, ignore_switch) if the reply resolves pending."""
        if pending.kind in ("jurisdiction", "contract_type", "detail"):
            words = message.split()
            if "?" in message or len(words) > 30:
                return None  # looks like a new question
            if pending.kind not in session.provided_facts:
                session.provided_facts.append(pending.kind)
            label = {"jurisdiction": "Jurisdiction", "contract_type": "Contract type", "detail": "Additional detail"}[pending.kind]
            effective = f"{pending.original_question} ({label}: {message})"
            return effective, None, session.ignore_switch
        if pending.kind in ("category", "switch"):
            if pending.kind == "switch" and message.strip().lower() in ("yes", "yeah", "y", "sure", "ok", "okay"):
                return pending.original_question, pending.suggested_category, session.ignore_switch
            choice = self._match_option(message, pending.options)
            if choice is None:
                return None
            ignore_switch = session.ignore_switch
            if pending.kind == "switch" and choice == pending.original_selected:
                ignore_switch = True
            if pending.kind == "category":
                return pending.original_question, choice, ignore_switch
            return pending.original_question, choice, ignore_switch
        return None

    @staticmethod
    def _match_option(message: str, options: list[str]) -> str | None:
        if not options:
            return None
        text = message.strip().lower()
        for opt in options:
            if text == opt.lower() or text.replace(" ", "_") == opt.lower():
                return opt
        # 1-based index ("1", "option 2")
        m = re.fullmatch(r"(?:option\s*)?(\d+)", text)
        if m:
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(options):
                return options[idx]
        # option name appears in a short reply
        if len(text.split()) <= 8:
            for opt in options:
                if opt.lower() in text:
                    return opt
        return None

    def _collect_assumptions(self, question: str, category: str | None, session: Session) -> list[str]:
        assumptions: list[str] = []
        provided = set(session.provided_facts)
        amb = self.cfg["ambiguity"]
        if amb.get("jurisdiction_only_personal", True) and not is_personal_question(question):
            return assumptions
        if amb.get("require_jurisdiction", True) and "jurisdiction" not in provided:
            if not has_jurisdiction(question, amb["jurisdiction_patterns"]):
                assumptions.append(
                    "No jurisdiction was given; this answer uses general principles that may differ where you live."
                )
        if category == "contract" and "contract_type" not in provided:
            if not has_contract_type(question, amb["contract_type_patterns"]):
                assumptions.append(
                    "The contract type was not given; this answer covers general contract principles."
                )
        return assumptions

    def _call_classifier(self, prompt: str) -> ClassifierOutput:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.llm.generate(prompt)
                return parse_classifier_output(resp.text, self.categories)
            except (LLMError, SchemaError) as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    def _call_answer(self, prompt: str) -> str:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.llm.generate(prompt)
                if not isinstance(resp.text, str) or not resp.text.strip():
                    raise LLMError("Empty answer from LLM.")
                return resp.text
            except LLMError as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _format_sources(results: list[dict]) -> tuple[list[dict], str]:
        sources_payload: list[dict] = []
        blocks: list[str] = []
        for i, r in enumerate(results, start=1):
            sid = f"S{i}"
            sources_payload.append(
                {
                    "id": sid,
                    "chunk_id": r["chunk_id"],
                    "record_id": r["record_id"],
                    "source": r.get("source", ""),
                    "category": r.get("category", ""),
                    "score": r.get("score", 0.0),
                }
            )
            blocks.append(f"[{sid}] (source: {r.get('source', '')}; category: {r.get('category', '')})\n{r['text']}")
        return sources_payload, "\n\n".join(blocks)

    # ------------------------------------------------------------- responding
    def _clarify(
        self,
        session: Session,
        text: str,
        category: str | None,
        confidence: float,
        pending: Pending,
        options: list[str] | None = None,
    ) -> ChatResult:
        session.clarify_count += 1
        session.pending = pending
        return self._respond(session, "clarify", text, category, confidence, options=options or [], reset=False)

    def _refuse(
        self,
        session: Session,
        text: str,
        category: str | None,
        confidence: float,
        options: list[str] | None = None,
    ) -> ChatResult:
        return self._respond(session, "refuse", text, category, confidence, options=options or [], reset=True)

    def _respond(
        self,
        session: Session,
        type_: str,
        text: str,
        category: str | None,
        confidence: float,
        options: list[str] | None = None,
        sources: list[dict] | None = None,
        reset: bool = False,
    ) -> ChatResult:
        message = Message(
            message_id=uuid.uuid4().hex,
            role="assistant",
            text=text,
            type=type_,
            category=category,
            confidence=round(float(confidence or 0.0), 4),
            options=list(options or []),
            sources=list(sources or []),
        )
        self.store.append_message(session.session_id, message)
        if reset or type_ in ("answer", "refuse"):
            session.pending = None
            session.clarify_count = 0
            session.provided_facts = []
            session.ignore_switch = False
        return ChatResult(
            type=type_,
            text=text,
            category=category,
            confidence=round(float(confidence or 0.0), 4),
            options=list(options or []),
            sources=list(sources or []),
            message_id=message.message_id,
        )
