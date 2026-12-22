"""A small REST API around the same pipeline."""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from docbot.answer import ask


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(3, ge=1, le=10)


def create_app(index, generator, min_score: float = 0.0):
    app = FastAPI(title="DocBot", description="Ask questions about a document (RAG)")

    @app.get("/health")
    def health():
        return {"status": "ok", "chunks": len(index.chunks), "embedder": index.embedder.name}

    @app.post("/ask")
    def ask_endpoint(body: AskRequest):
        return ask(body.question, index, generator, body.k, min_score)

    return app
