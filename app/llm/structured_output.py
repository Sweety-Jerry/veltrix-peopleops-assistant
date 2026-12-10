"""Structured Pydantic output models for LLM planning and grounded answer generation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas import Citation

PlannerIntent = Literal[
    "policy_question",
    "leave_balance",
    "list_requests",
    "team_leave",
    "apply_leave",
    "cancel_leave",
    "hybrid",
    "off_topic",
    "prompt_injection",
    "bulk_data",
    "ambiguous_clarify",
]


class PlannerOutput(BaseModel):
    """Structured intent and slot extraction output from Stage 1 LLM call."""

    intent: PlannerIntent
    needs_documents: bool = False
    doc_query: str = ""
    target_employee_ref: str | None = None
    leave_type: Literal["annual", "sick"] | None = None
    start_date: str | None = None
    end_date: str | None = None
    request_id: str | None = None
    request_status_filter: Literal["pending", "approved", "cancelled"] | None = None
    clarification_needed: str | None = None
    refusal_reason: str | None = None


class AnswerOutput(BaseModel):
    """Structured grounded answer and citations returned by Stage 2 LLM call."""

    answer: str = Field(..., min_length=1)
    is_unanswerable: bool = False
    used_citations: list[Citation] = Field(default_factory=list)
