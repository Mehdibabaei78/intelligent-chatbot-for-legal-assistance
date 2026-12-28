"""Streamlit UI for the Legal Assistance Chatbot.

Run:  streamlit run src/ui/app.py
It talks to the FastAPI service (default http://127.0.0.1:8000).
No personal data is stored: history lives in browser session state only.
"""
from __future__ import annotations

import os
import uuid

import requests
import streamlit as st

API_URL = os.getenv("LEGAL_API_URL", "http://127.0.0.1:8000").rstrip("/")
DEFAULT_CATEGORIES = [
    "contract", "criminal", "intellectual_property", "family", "employment", "property", "other",
]
AUTO_OPTION = "Auto-detect"
DISCLAIMER = (
    "This chatbot gives general legal information, not legal advice. "
    "For advice about your situation, talk to a licensed lawyer."
)


@st.cache_data(ttl=60)
def fetch_categories(api_url: str) -> list[str]:
    try:
        r = requests.get(f"{api_url}/categories", timeout=5)
        r.raise_for_status()
        return r.json().get("categories", DEFAULT_CATEGORIES)
    except Exception:
        return DEFAULT_CATEGORIES


def init_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "rated" not in st.session_state:
        st.session_state.rated = set()
    if "next_message" not in st.session_state:
        st.session_state.next_message = None


def call_chat(session_id: str, message: str, category: str | None) -> dict:
    try:
        r = requests.post(
            f"{API_URL}/chat",
            json={"session_id": session_id, "message": message, "category": category},
            timeout=60,
        )
        if r.status_code == 200:
            return r.json()
        return {
            "type": "error",
            "text": f"The service returned an error (HTTP {r.status_code}). Please try again.",
            "category": None,
            "confidence": 0.0,
            "options": [],
            "sources": [],
            "message_id": "",
        }
    except requests.RequestException:
        return {
            "type": "error",
            "text": "Cannot reach the chat service. Make sure the API is running (uvicorn src.api.main:app).",
            "category": None,
            "confidence": 0.0,
            "options": [],
            "sources": [],
            "message_id": "",
        }


def send_feedback(session_id: str, message_id: str, rating: int) -> bool:
    try:
        r = requests.post(
            f"{API_URL}/feedback",
            json={"session_id": session_id, "message_id": message_id, "rating": rating},
            timeout=10,
        )
        return r.status_code == 200
    except requests.RequestException:
        return False


def render_assistant(msg: dict) -> None:
    with st.chat_message("assistant"):
        st.markdown(msg["text"])
        if msg.get("category"):
            st.caption(f"Detected category: **{msg['category']}**  ·  confidence {msg.get('confidence', 0):.0%}")
        sources = msg.get("sources") or []
        if sources:
            with st.expander(f"Sources ({len(sources)})"):
                for s in sources:
                    st.markdown(f"**[{s['id']}]** `{s['source']}` · score {s.get('score', 0):.2f}")
                    st.caption(f"chunk `{s['chunk_id']}` · category `{s.get('category', '')}`")
        options = msg.get("options") or []
        if options:
            cols = st.columns(min(len(options), 4))
            for i, opt in enumerate(options):
                label = opt.replace("_", " ")
                if cols[i % len(cols)].button(label, key=f"opt_{msg.get('message_id', '')}_{i}"):
                    st.session_state.next_message = opt
                    st.rerun()
        mid = msg.get("message_id") or ""
        if msg.get("type") in ("answer", "refuse") and mid and mid not in st.session_state.rated:
            c1, c2, c3 = st.columns([1.2, 1, 2.5])
            rating = c1.selectbox(
                "Rate this answer (1 = poor, 5 = excellent)",
                [1, 2, 3, 4, 5],
                index=4,
                key=f"rate_{mid}",
            )
            if c2.button("Send rating", key=f"rate_btn_{mid}"):
                if send_feedback(st.session_state.session_id, mid, int(rating)):
                    st.session_state.rated.add(mid)
                    st.toast("Thank you for your rating.")
                    st.rerun()
                else:
                    st.error("Could not send the rating.")


def main() -> None:
    st.set_page_config(page_title="Legal Assistance Chatbot", page_icon="⚖️", layout="wide")
    init_state()

    st.title("⚖️ Legal Assistance Chatbot")
    st.warning("**Not legal advice.** " + DISCLAIMER, icon="⚠️")

    categories = fetch_categories(API_URL)
    with st.sidebar:
        st.header("Settings")
        pick = st.selectbox("Category", [AUTO_OPTION] + categories, index=0)
        st.caption("Auto-detect lets the classifier choose the category.")
        if st.button("🗑️ Clear conversation", use_container_width=True):
            st.session_state.session_id = uuid.uuid4().hex
            st.session_state.messages = []
            st.session_state.rated = set()
            st.session_state.next_message = None
            st.rerun()
        st.divider()
        st.caption("Answers come only from the indexed legal QA sources. "
                   "Conversation history is kept in memory for this browser session only.")

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(msg["text"])
        else:
            render_assistant(msg)

    typed = st.chat_input("Ask a basic legal question...")
    quick = st.session_state.next_message
    message = typed or quick
    if not message:
        return
    st.session_state.next_message = None

    st.session_state.messages.append({"role": "user", "text": message})
    selected_category = None if pick == AUTO_OPTION else pick
    with st.spinner("Thinking..."):
        resp = call_chat(st.session_state.session_id, message, selected_category)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "text": resp.get("text", ""),
            "type": resp.get("type", "error"),
            "category": resp.get("category"),
            "confidence": resp.get("confidence", 0.0),
            "options": resp.get("options", []),
            "sources": resp.get("sources", []),
            "message_id": resp.get("message_id", ""),
        }
    )
    st.rerun()


if __name__ == "__main__":
    main()
