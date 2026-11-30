"""
src/schemas.py — Pydantic v2 schemas for structured RAG answers and LTM extraction.

Used by:
  - src/generator.py (`generate_structured`)
  - src/rag_pipeline.py (`RagPipeline.invoke_structured`)
  - src/memory.py (`LongTermMemoryStore.update_from_history`)
  - src/server.py (`/api/chat` with `structured=true` and `/api/chat/structured`)
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ABSTENTION_TEXT = "I don't have enough information in the course material to answer that."


class Citation(BaseModel):
    """A grounded reference to a specific retrieved source chunk."""

    source_index: int = Field(
        ...,
        ge=1,
        description="1-based index of the retrieved context chunk supporting the claim.",
    )
    quote: str = Field(
        default="",
        description="Short verbatim excerpt from that source chunk.",
    )


class StructuredAnswer(BaseModel):
    """Claude-style structured RAG response grounded in retrieved course context."""

    answer: str = Field(
        ...,
        description=(
            "Clear, conversational, grounded explanation answering all parts of the question. "
            "If the context is insufficient, must be the exact abstention sentence."
        ),
    )
    key_takeaways: list[str] = Field(
        default_factory=list,
        description="2 to 4 concise bullet takeaways summarizing the main points. Empty if abstained.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Grounded citations referencing 1-based source chunks. Empty if abstained.",
    )
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 relevant next questions the student could ask. Empty if abstained.",
    )
    abstained: bool = Field(
        default=False,
        description="True when the context lacked enough information or safety rules required abstention.",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        default="medium",
        description="Groundedness confidence: 'high' if directly supported, 'medium' if partial, 'low' if abstained.",
    )


class LtmExtraction(BaseModel):
    """Structured long-term learning profile update extracted from chat history."""

    preferences: list[str] = Field(
        default_factory=list,
        description="Short educational/style preferences expressed by the student.",
    )
    topics_explored: list[str] = Field(
        default_factory=list,
        description="Course topics discussed in the conversation.",
    )
    weak_areas: list[str] = Field(
        default_factory=list,
        description="Concepts the student found difficult or asked to clarify.",
    )
    session_summary: str = Field(
        default="",
        description="Brief 1-2 sentence summary of what was discussed, with zero PII.",
    )
