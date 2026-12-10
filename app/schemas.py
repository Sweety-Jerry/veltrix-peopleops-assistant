"""Pydantic schemas for API requests, responses, and internal domain objects."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

RouteType = Literal["rag", "tool", "hybrid", "clarify", "no_answer", "refuse"]
ToolStatus = Literal["pending_confirmation", "success", "error"]
AccessLevel = Literal["all", "managers", "hr"]
RoleType = Literal["employee", "manager", "hr"]
DocType = Literal["policy", "addendum", "memo", "handbook", "calendar", "faq", "wiki"]


class ChatRequest(BaseModel):
    """POST /chat request payload."""

    session_id: str = Field(..., min_length=1, max_length=256)
    message: str = Field(..., min_length=1, max_length=4000)

    @field_validator("session_id", "message")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be empty or whitespace")
        return stripped


class Citation(BaseModel):
    """Citation entry referencing an eligible corpus document and locator."""

    doc_id: str
    locator: str


class ToolCallRecord(BaseModel):
    """Record of an executed or proposed tool call returned in POST /chat."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    status: ToolStatus


class ChatResponse(BaseModel):
    """POST /chat response payload matching Section 9.1 of TASK.pdf."""

    request_id: str
    answer: str
    route: RouteType
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    pending_confirmation: bool = False


class HealthResponse(BaseModel):
    """GET /health response payload."""

    status: Literal["ok"] = "ok"


class EmployeeRecord(BaseModel):
    """Employee row loaded from SQLite."""

    employee_id: str
    full_name: str
    email: str
    phone: str
    region: str
    join_date: str
    level: str
    role: RoleType
    manager_id: str | None = None


class ManifestEntry(BaseModel):
    """Authoritative document metadata entry from manifest.json."""

    doc_id: str
    file: str
    title: str
    doc_type: DocType
    regions: list[str]
    effective_date: date
    access_level: AccessLevel


class DocumentChunk(BaseModel):
    """Indexed section/table chunk with full citation and eligibility metadata."""

    chunk_id: str
    doc_id: str
    title: str
    doc_type: DocType
    regions: list[str]
    effective_date: date
    access_level: AccessLevel
    locator: str
    page_number: int | None = None
    text: str
    token_count: int
    is_table: bool = False
    has_headings: bool = True
    is_ocr: bool = False
