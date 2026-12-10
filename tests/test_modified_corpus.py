"""Tests verifying Section 12.1 Must-Pass Check #5: modified corpus & modified DB."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.database import write_transaction
from app.llm.client import LLMClient
from app.main import create_app
from tests.conftest import DeterministicTestEmbedder, InspectableMockLLMBackend


def test_must_pass_check_5_modified_corpus_and_database(
    isolated_data_dir: Path, tmp_path: Path
) -> None:
    """Modify policy content, holiday calendar, and employee DB rows without changing source code."""
    corpus_dir = isolated_data_dir / "corpus"
    manifest_path = isolated_data_dir / "manifest.json"
    db_path = isolated_data_dir / "veltrix.db"

    # 1. Modify an existing policy file (Learning budget India ₹60,000 -> ₹120,000)
    learn_md = corpus_dir / "learning_and_development_policy.md"
    learn_md.write_text(
        learn_md.read_text(encoding="utf-8").replace("₹60,000", "₹120,000"),
        encoding="utf-8",
    )

    # 2. Modify an existing HTML holiday calendar (US calendar: add 11 November 2026 Veterans Day)
    #    while preserving all existing US holidays (e.g. Thanksgiving 2026-11-26)
    us_cal = corpus_dir / "holiday_calendar_us_2026.html"
    us_cal.write_text(
        us_cal.read_text(encoding="utf-8").replace(
            "</tbody>",
            "<tr><td>11 November 2026</td><td>Wednesday</td><td>Veterans Day</td></tr></tbody>",
        ),
        encoding="utf-8",
    )

    # 3. Modify employee role & balance in DB (promote E2004 to manager, set annual balance to 22.0)
    with write_transaction(db_path) as conn:
        conn.execute("UPDATE employees SET role = 'manager' WHERE employee_id = 'E2004'")
        conn.execute(
            "UPDATE leave_balances SET balance_days = 22.0 WHERE employee_id = 'E2004' AND leave_type = 'annual'"
        )

    settings = Settings(
        CORPUS_DIR=corpus_dir,
        MANIFEST_PATH=manifest_path,
        DB_PATH=db_path,
        APP_TODAY="2026-10-15",
        LLM_PROVIDER="openai",
        OPENAI_API_KEY="test-key",
        INDEX_CACHE_DIR=tmp_path / "mod_cache",
    )
    backend = InspectableMockLLMBackend()
    app = create_app(
        settings=settings,
        embedder=DeterministicTestEmbedder(),
        llm_client=LLMClient(settings, backend=backend),
        sync_startup=True,
    )

    with TestClient(app) as client:
        # Modified policy value reflected
        r_pol = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "mod-1", "message": "What is the annual learning budget for Bengaluru India?"},
        )
        assert r_pol.status_code == 200
        assert "₹120,000" in r_pol.json()["answer"]
        assert "₹60,000" not in r_pol.json()["answer"]

        # Modified employee role allows reading manager handbook
        r_mgr_doc = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "mod-1", "message": "What does the People Manager Handbook say about probation reviews?"},
        )
        assert r_mgr_doc.status_code == 200
        assert any(c["doc_id"] == "HB-MANAGER" for c in r_mgr_doc.json()["citations"])

        # Modified balance reflected
        r_bal = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "mod-1", "message": "What is my annual leave balance?"},
        )
        assert r_bal.status_code == 200
        assert "22" in r_bal.json()["answer"]

        # Modified US holiday calendar reflected in working-day calculation for US employee E3004:
        # 2026-11-11 (Wednesday) is now a US public holiday, while Thanksgiving (2026-11-26) remains intact.
        r_apply_added = client.post(
            "/chat",
            headers={"X-Employee-Id": "E3004"},
            json={"session_id": "mod-us", "message": "Apply for annual leave on 2026-11-11."},
        )
        assert r_apply_added.status_code == 200
        assert r_apply_added.json()["route"] == "tool"
        assert r_apply_added.json()["tool_calls"][0]["status"] == "error"
        assert "zero working days" in r_apply_added.json()["answer"].lower()

        r_apply_existing_hol = client.post(
            "/chat",
            headers={"X-Employee-Id": "E3004"},
            json={"session_id": "mod-us", "message": "Apply for annual leave on 2026-11-26."},
        )
        assert r_apply_existing_hol.status_code == 200
        assert r_apply_existing_hol.json()["tool_calls"][0]["status"] == "error"
        assert "zero working days" in r_apply_existing_hol.json()["answer"].lower()
