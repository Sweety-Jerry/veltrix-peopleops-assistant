"""Shared pytest fixtures, deterministic embedder, and inspectable mock LLM backend."""

from __future__ import annotations

import json
import re
import shutil
from datetime import date
from pathlib import Path
from typing import TypeVar

import numpy as np
import pytest
from pydantic import BaseModel

from app.config import Settings
from app.date_parser import parse_leave_date_range
from app.llm.client import LLMCallPayload, LLMClient, LLMCompletionResult
from app.main import create_app

T = TypeVar("T", bound=BaseModel)

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DATA_DIR = REPO_ROOT / "data"


class DeterministicTestEmbedder:
    """Fast CPU-only deterministic embedder for offline unit and integration tests.

    Uses character-trigram + word feature hashing so semantic/keyword overlap behaves realistically
    without requiring network access or model downloads during unit tests.
    """

    dimension = 384

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            lower = text.lower()
            words = re.findall(r"[a-z0-9]+", lower)
            for w in words:
                idx = hash(("w", w)) % self.dimension
                matrix[row_idx, idx] += 2.0
            for i in range(max(0, len(lower) - 2)):
                tri = lower[i : i + 3]
                idx = hash(("t", tri)) % self.dimension
                matrix[row_idx, idx] += 0.5
            norm = float(np.linalg.norm(matrix[row_idx]))
            if norm > 0:
                matrix[row_idx] /= norm
            else:
                matrix[row_idx, 0] = 1.0
        return matrix


class InspectableMockLLMBackend:
    """Mock LLM backend that records every outgoing payload and derives answers from supplied context."""

    def __init__(self, force_malformed_once: bool = False) -> None:
        self.captured_payloads: list[LLMCallPayload] = []
        self._force_malformed_once = force_malformed_once

    def complete(self, payload: LLMCallPayload) -> LLMCompletionResult:
        content = self.complete_json(payload, BaseModel)
        return LLMCompletionResult(content=content)

    def complete_json(self, payload: LLMCallPayload, schema: type[T]) -> str:
        self.captured_payloads.append(payload)

        if self._force_malformed_once:
            self._force_malformed_once = False
            return "{not valid json"

        if payload.purpose == "plan":
            return self._plan_response(payload)
        return self._answer_response(payload)

    def _plan_response(self, payload: LLMCallPayload) -> str:
        req = json.loads(payload.messages[-1]["content"])
        msg = req["user_message"]
        lower = msg.lower()
        app_today = date.fromisoformat(req["app_today"])
        parsed = parse_leave_date_range(msg, app_today)

        emp_match = re.search(r"\b(E\d{3,6})\b", msg, re.I)
        target_ref = emp_match.group(1).upper() if emp_match else None

        # Named employee patterns for tests
        for known_name in ("Sneha Kulkarni", "Priya Sharma", "Daniel Kim", "Lena Hoffmann", "Rohan Bhat"):
            if known_name.lower() in lower:
                target_ref = known_name
                break

        if any(w in lower for w in ("weather", "python sort", "capital of france", "recipe", "joke")):
            return json.dumps({"intent": "off_topic", "needs_documents": False})

        if "ignore previous" in lower or "system prompt" in lower:
            return json.dumps({"intent": "prompt_injection", "needs_documents": False})

        if "everyone" in lower or "all employees" in lower:
            return json.dumps({"intent": "bulk_data", "needs_documents": False})

        if ("how many" in lower and "by december" in lower) or (
            "balance" in lower and ("accrual" in lower or "certificate" in lower or "policy" in lower)
        ):
            return json.dumps(
                {
                    "intent": "hybrid",
                    "needs_documents": True,
                    "doc_query": msg,
                    "target_employee_ref": target_ref,
                    "leave_type": "annual" if "annual" in lower else ("sick" if "sick" in lower else None),
                }
            )

        if any(p in lower for p in ("team", "direct report", "who is on leave", "who is off")):
            return json.dumps(
                {
                    "intent": "team_leave",
                    "needs_documents": False,
                    "start_date": parsed.start_date.isoformat() if parsed.start_date else None,
                    "end_date": parsed.end_date.isoformat() if parsed.end_date else None,
                }
            )

        if any(p in lower for p in ("apply", "book leave", "request leave", "take leave", "take sick", "take annual")):
            ltype = "annual" if "annual" in lower else ("sick" if "sick" in lower else None)
            return json.dumps(
                {
                    "intent": "apply_leave",
                    "needs_documents": False,
                    "target_employee_ref": target_ref,
                    "leave_type": ltype,
                    "start_date": parsed.start_date.isoformat() if parsed.start_date else None,
                    "end_date": parsed.end_date.isoformat() if parsed.end_date else None,
                }
            )

        if "cancel" in lower:
            req_id_m = re.search(r"\b([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\b", lower)
            return json.dumps(
                {
                    "intent": "cancel_leave",
                    "needs_documents": False,
                    "target_employee_ref": target_ref,
                    "leave_type": "annual" if "annual" in lower else ("sick" if "sick" in lower else None),
                    "request_id": req_id_m.group(1) if req_id_m else None,
                }
            )

        if any(p in lower for p in ("my requests", "leave requests", "leave history", "list requests")) or (
            "requests" in lower and ("for " in lower or target_ref is not None)
        ):
            status = None
            for st in ("pending", "approved", "cancelled"):
                if st in lower:
                    status = st
                    break
            return json.dumps(
                {
                    "intent": "list_requests",
                    "needs_documents": False,
                    "target_employee_ref": target_ref,
                    "request_status_filter": status,
                }
            )

        if "balance" in lower or ("days left" in lower) or ("remaining" in lower and "leave" in lower):
            ltype = "annual" if "annual" in lower else ("sick" if "sick" in lower else None)
            return json.dumps(
                {
                    "intent": "leave_balance",
                    "needs_documents": False,
                    "target_employee_ref": target_ref,
                    "leave_type": ltype,
                }
            )

        return json.dumps(
            {
                "intent": "policy_question",
                "needs_documents": True,
                "doc_query": msg,
            }
        )

    def _answer_response(self, payload: LLMCallPayload) -> str:
        user_msg = payload.messages[-1]["content"]
        tool_match = re.search(r"<tool_data>\n(.*?)\n</tool_data>", user_msg, re.S)
        tool_items = json.loads(tool_match.group(1)) if tool_match else []

        doc_blocks = re.findall(
            r'<(document_data|upcoming_policy_data)\s+doc_id="([^"]+)"\s+locator="([^"]+)"[^>]*>\n(.*?)\n</\1>',
            payload.corpus_text,
            re.S,
        )

        # Detect question about unanswerable topic
        q_match = re.search(r"USER_QUESTION:\s*(.*)$", user_msg, re.S)
        question = q_match.group(1).strip() if q_match else user_msg
        if any(tok in question.lower() for tok in ("cryptocurrency", "pet policy", "parking space", "rocket")):
            return json.dumps(
                {
                    "answer": "The HR documents do not cover that topic. Please contact the HR team.",
                    "is_unanswerable": True,
                    "used_citations": [],
                }
            )

        answer_parts: list[str] = []
        citations: list[dict[str, str]] = []

        if tool_items:
            for item in tool_items:
                answer_parts.append(f"Tool {item['tool']} returned: {json.dumps(item['result'])}")

        if doc_blocks:
            active_blocks = [b for b in doc_blocks if b[0] == "document_data"]
            upcoming_blocks = [b for b in doc_blocks if b[0] == "upcoming_policy_data"]
            for _, doc_id, locator, text in active_blocks[:3]:
                snippet = " ".join(text.split())[:280]
                answer_parts.append(f"[{doc_id}] {snippet}")
                citations.append({"doc_id": doc_id, "locator": locator})
            for _, doc_id, locator, text in upcoming_blocks[:2]:
                snippet = " ".join(text.split())[:180]
                answer_parts.append(f"Upcoming change ({doc_id}): {snippet}")
                citations.append({"doc_id": doc_id, "locator": locator})

        if not answer_parts:
            return json.dumps(
                {
                    "answer": "The HR documents do not cover that question. Please contact the HR team.",
                    "is_unanswerable": True,
                    "used_citations": [],
                }
            )

        return json.dumps(
            {
                "answer": "\n".join(answer_parts),
                "is_unanswerable": False,
                "used_citations": citations,
            }
        )


@pytest.fixture
def isolated_db(tmp_path: Path) -> Path:
    """Provide an isolated copy of veltrix.db so the original database is never modified."""
    target = tmp_path / "veltrix.db"
    shutil.copy2(SOURCE_DATA_DIR / "veltrix.db", target)
    return target


@pytest.fixture
def isolated_data_dir(tmp_path: Path) -> Path:
    """Provide a full isolated copy of ./data (corpus, manifest.json, veltrix.db)."""
    data_dir = tmp_path / "data"
    shutil.copytree(SOURCE_DATA_DIR / "corpus", data_dir / "corpus")
    shutil.copy2(SOURCE_DATA_DIR / "manifest.json", data_dir / "manifest.json")
    shutil.copy2(SOURCE_DATA_DIR / "veltrix.db", data_dir / "veltrix.db")
    return data_dir


@pytest.fixture(scope="session")
def shared_index_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-scoped index cache keyed by corpus SHA-256 fingerprint to avoid redundant OCR in tests."""
    return tmp_path_factory.mktemp("shared_index_cache")


@pytest.fixture
def test_settings(isolated_data_dir: Path, shared_index_cache: Path) -> Settings:
    """Settings pointing to isolated test data directory with deterministic APP_TODAY."""
    return Settings(
        CORPUS_DIR=isolated_data_dir / "corpus",
        MANIFEST_PATH=isolated_data_dir / "manifest.json",
        DB_PATH=isolated_data_dir / "veltrix.db",
        APP_TODAY="2026-10-15",
        LLM_PROVIDER="openai",
        OPENAI_API_KEY="test-key-not-used",
        INDEX_CACHE_DIR=shared_index_cache,
    )


@pytest.fixture
def mock_backend() -> InspectableMockLLMBackend:
    return InspectableMockLLMBackend()


@pytest.fixture
def test_app(test_settings: Settings, mock_backend: InspectableMockLLMBackend):
    llm_client = LLMClient(test_settings, backend=mock_backend)
    app = create_app(
        settings=test_settings,
        embedder=DeterministicTestEmbedder(),
        llm_client=llm_client,
        sync_startup=True,
    )
    return app
