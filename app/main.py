"""FastAPI backend exposing endpoints for RAG ingestion, AI agent Q&A, and tickets."""

import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Load environment variables from .env before importing agent/rag modules.
load_dotenv()

from app.agent import load_tickets, run_agent  # noqa: E402
from app.rag import ingest_text  # noqa: E402

app = FastAPI(
    title="AI Knowledge & Support Agent API",
    description="A beginner-friendly FastAPI + LangGraph + Gemini + FAISS RAG backend.",
    version="1.0.0",
)


class IngestRequest(BaseModel):
    title: str = Field(..., examples=["Refund Policy"])
    content: str = Field(
        ...,
        examples=["Customers can request a full refund within 14 days of purchase."],
    )


class IngestResponse(BaseModel):
    message: str
    chunks_added: int


class AskRequest(BaseModel):
    question: str = Field(..., examples=["What is the refund policy?"])


class AskResponse(BaseModel):
    answer: str
    tools_used: list[str]


def _require_api_key() -> None:
    if not os.getenv("GOOGLE_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="GOOGLE_API_KEY is missing. Add it to your .env file.",
        )


@app.get("/health")
def health_check() -> dict:
    """Verify that the API server is running."""
    return {"status": "ok", "service": "ai-support-agent"}


@app.post("/ingest", response_model=IngestResponse)
def ingest_document(payload: IngestRequest) -> IngestResponse:
    """Chunk a document and store its embeddings in the local FAISS vector database."""
    _require_api_key()
    chunks_added = ingest_text(title=payload.title, content=payload.content)
    return IngestResponse(
        message=f"Ingested '{payload.title}' into vector store.",
        chunks_added=chunks_added,
    )


@app.post("/ask", response_model=AskResponse)
def ask_agent(payload: AskRequest) -> AskResponse:
    """Send a question to the LangGraph + Gemini agent."""
    _require_api_key()
    result = run_agent(payload.question)
    return AskResponse(**result)


@app.get("/tickets")
def get_tickets() -> dict:
    """List all support tickets created by the AI agent."""
    tickets = load_tickets()
    return {"count": len(tickets), "tickets": tickets}
