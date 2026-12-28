"""Build the production pipeline from config + saved artifacts."""
from __future__ import annotations

from src.chat.pipeline import ChatPipeline
from src.chat.sessions import SessionStore
from src.config import resolve_path
from src.llm.factory import create_llm
from src.nlp.classifier import CategoryClassifier
from src.retrieval.embed import get_embedder
from src.retrieval.hybrid import HybridRetriever


def build_pipeline(cfg: dict) -> ChatPipeline:
    embedder = get_embedder(cfg)
    classifier_path = resolve_path(cfg["classifier"]["model_path"], cfg)
    if not classifier_path.exists():
        raise FileNotFoundError(
            f"Classifier not found: {classifier_path}. Run `python -m src.nlp.train` first."
        )
    classifier = CategoryClassifier.load(classifier_path, embedder)
    retriever = HybridRetriever.load(embedder, resolve_path(cfg["retrieval"]["index_dir"], cfg), cfg)
    llm = create_llm(cfg)
    store = SessionStore(
        feedback_path=resolve_path(cfg["eval"]["feedback_path"], cfg),
        max_history=int(cfg["chat"].get("max_history_turns", 6)) * 2 + 4,
    )
    return ChatPipeline(cfg, classifier, retriever, llm, store)
