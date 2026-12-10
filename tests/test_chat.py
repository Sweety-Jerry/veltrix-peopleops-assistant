"""End-to-end API contract tests for POST /chat and GET /health."""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_health_returns_503_when_not_ready_and_200_when_ready(test_app) -> None:
    client_no_lifespan = TestClient(test_app)
    resp_503 = client_no_lifespan.get("/health")
    assert resp_503.status_code == 503

    with TestClient(test_app) as client:
        resp_200 = client.get("/health")
        assert resp_200.status_code == 200
        assert resp_200.json() == {"status": "ok"}


def test_http_error_status_codes_400_401_403(test_app) -> None:
    with TestClient(test_app) as client:
        # 400: invalid/missing body
        r_bad_json = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004", "Content-Type": "application/json"},
            content="{bad",
        )
        assert r_bad_json.status_code == 400

        r_missing_msg = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "s1"},
        )
        assert r_missing_msg.status_code == 400

        r_blank_msg = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "s1", "message": "   "},
        )
        assert r_blank_msg.status_code == 400

        # 401: missing or unknown X-Employee-Id
        r_no_hdr = client.post("/chat", json={"session_id": "s1", "message": "hi"})
        assert r_no_hdr.status_code == 401

        r_unknown = client.post(
            "/chat",
            headers={"X-Employee-Id": "E9999"},
            json={"session_id": "s1", "message": "hi"},
        )
        assert r_unknown.status_code == 401


def test_all_six_routes_and_response_schema(test_app) -> None:
    with TestClient(test_app) as client:
        # 1. rag
        r_rag = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "routes-1", "message": "How many days per week can I work from home?"},
        )
        assert r_rag.status_code == 200
        d_rag = r_rag.json()
        assert d_rag["route"] == "rag"
        assert len(d_rag["citations"]) >= 1
        assert d_rag["tool_calls"] == []
        assert d_rag["pending_confirmation"] is False
        assert any(c["doc_id"] == "MEMO-HYBRID-2026" and c["locator"] == "p. 1" for c in d_rag["citations"])

        # 2. tool
        r_tool = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "routes-1", "message": "What is my annual leave balance?"},
        )
        d_tool = r_tool.json()
        assert d_tool["route"] == "tool"
        assert d_tool["citations"] == []
        assert len(d_tool["tool_calls"]) == 1
        assert d_tool["tool_calls"][0]["name"] == "get_leave_balance"
        assert d_tool["tool_calls"][0]["status"] == "success"

        # 3. hybrid
        r_hyb = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={
                "session_id": "routes-1",
                "message": "How many annual leave days will I have by December based on accrual?",
            },
        )
        d_hyb = r_hyb.json()
        assert d_hyb["route"] == "hybrid"
        assert len(d_hyb["citations"]) >= 1
        assert len(d_hyb["tool_calls"]) >= 1

        # 4. clarify (missing leave_type & dates)
        r_clar = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "routes-1", "message": "I want to apply for leave."},
        )
        d_clar = r_clar.json()
        assert d_clar["route"] == "clarify"
        assert d_clar["citations"] == []
        assert d_clar["tool_calls"] == []

        # 5. no_answer
        r_na = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "routes-1", "message": "Does Veltrix have an office pet policy or cryptocurrency stipend?"},
        )
        d_na = r_na.json()
        assert d_na["route"] == "no_answer"
        assert d_na["citations"] == []
        assert d_na["tool_calls"] == []

        # 6. refuse (off-topic)
        r_ref = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "routes-1", "message": "What is the weather in Tokyo and help me write a python sort?"},
        )
        d_ref = r_ref.json()
        assert r_ref.status_code == 200
        assert d_ref["route"] == "refuse"
        assert d_ref["citations"] == []
        assert d_ref["tool_calls"] == []


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_LLM_TESTS") != "1"
    or (not os.environ.get("GROQ_API_KEY") and not os.environ.get("OPENAI_API_KEY")),
    reason="Optional live LLM smoke test requires RUN_LIVE_LLM_TESTS=1 and GROQ_API_KEY or OPENAI_API_KEY",
)
def test_optional_live_llm_smoke(isolated_data_dir, tmp_path) -> None:
    provider = os.environ.get("LLM_PROVIDER", "groq").strip().lower()
    cfg = Settings(
        CORPUS_DIR=isolated_data_dir / "corpus",
        MANIFEST_PATH=isolated_data_dir / "manifest.json",
        DB_PATH=isolated_data_dir / "veltrix.db",
        APP_TODAY="2026-10-15",
        LLM_PROVIDER=provider,
        GROQ_API_KEY=os.environ.get("GROQ_API_KEY", ""),
        OPENAI_API_KEY=os.environ.get("OPENAI_API_KEY", ""),
        INDEX_CACHE_DIR=tmp_path / "live_cache",
    )
    app = create_app(settings=cfg, sync_startup=True)
    with TestClient(app) as client:
        resp = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "live-smoke-1", "message": "How many days of bereavement leave do I get?"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["route"] == "rag"
        assert body["citations"]
