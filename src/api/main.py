"""FastAPI service: POST /chat, POST /feedback, GET /categories."""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import load_config


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=4000)
    category: Optional[str] = None


class SourceModel(BaseModel):
    id: str
    chunk_id: str
    record_id: str
    source: str
    category: str
    score: float


class ChatResponse(BaseModel):
    type: Literal["answer", "clarify", "refuse", "error"]
    text: str
    category: Optional[str]
    confidence: float
    options: list[str]
    sources: list[SourceModel]
    message_id: str


class FeedbackRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    message_id: str = Field(min_length=1, max_length=128)
    rating: int = Field(ge=1, le=5)


class FeedbackResponse(BaseModel):
    ok: bool
    message_id: str
    rating: int


class CategoriesResponse(BaseModel):
    categories: list[str]


def create_app(cfg: dict | None = None, pipeline=None) -> FastAPI:
    """Application factory. Pass `pipeline` to inject a fake/mock pipeline in tests."""
    config = cfg or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.pipeline is None:
            from src.chat.factory import build_pipeline

            app.state.pipeline = build_pipeline(config)
        yield

    app = FastAPI(title="Legal Assistance Chatbot API", version="1.0.0", lifespan=lifespan)
    app.state.cfg = config
    app.state.pipeline = pipeline

    def get_pipeline():
        if app.state.pipeline is None:
            from src.chat.factory import build_pipeline

            app.state.pipeline = build_pipeline(config)
        return app.state.pipeline

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/categories", response_model=CategoriesResponse)
    def categories() -> CategoriesResponse:
        return CategoriesResponse(categories=list(config["data"]["categories"]))

    @app.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        pipe = get_pipeline()
        if req.category is not None:
            c = req.category.strip().lower()
            if c not in ("", "auto", "none", "null") and c not in config["data"]["categories"]:
                raise HTTPException(status_code=422, detail=f"Unknown category: {req.category}")
        result = pipe.handle(req.session_id, req.message, req.category)
        return ChatResponse(**result.to_dict())

    @app.post("/feedback", response_model=FeedbackResponse)
    def feedback(req: FeedbackRequest) -> FeedbackResponse:
        pipe = get_pipeline()
        message = pipe.store.find_message(req.session_id, req.message_id)
        if message is None:
            raise HTTPException(status_code=404, detail="Unknown session_id or message_id.")
        pipe.store.record_feedback(req.session_id, req.message_id, req.rating)
        return FeedbackResponse(ok=True, message_id=req.message_id, rating=req.rating)

    return app


app = create_app()
