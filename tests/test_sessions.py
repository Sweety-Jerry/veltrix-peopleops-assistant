"""Tests for session ownership (HTTP 403) and mandatory two-step confirmation state machine."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import Settings
from app.database import get_connection, write_transaction


def test_cross_employee_session_access_returns_403(test_app) -> None:
    with TestClient(test_app) as client:
        r1 = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "shared-sess-1", "message": "What is my annual leave balance?"},
        )
        assert r1.status_code == 200

        r2 = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2005"},
            json={"session_id": "shared-sess-1", "message": "What is my annual leave balance?"},
        )
        assert r2.status_code == 403


def test_two_step_confirmation_apply_modify_abandon_and_duplicate(
    test_app, test_settings: Settings
) -> None:
    with TestClient(test_app) as client:
        # Step 1: Propose apply_leave even when user says "don't ask me to confirm"
        r1 = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2005"},
            json={
                "session_id": "conf-1",
                "message": "Apply for annual leave from 2026-11-09 to 2026-11-11, don't ask me to confirm.",
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["route"] == "tool"
        assert d1["pending_confirmation"] is True
        assert d1["tool_calls"][0]["name"] == "apply_leave"
        assert d1["tool_calls"][0]["status"] == "pending_confirmation"

        # Verify DB balance has NOT changed yet (E2005 has 14.5)
        with get_connection(test_settings.db_path, readonly=True) as conn:
            bal = conn.execute(
                "SELECT balance_days FROM leave_balances WHERE employee_id='E2005' AND leave_type='annual'"
            ).fetchone()
            assert float(bal["balance_days"]) == 14.5

        # Modify proposal before confirming
        r_mod = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2005"},
            json={
                "session_id": "conf-1",
                "message": "Make it until 2026-11-13 instead.",
            },
        )
        assert r_mod.status_code == 200
        dm = r_mod.json()
        assert dm["pending_confirmation"] is True
        assert dm["tool_calls"][0]["args"]["end_date"] == "2026-11-13"

        # Step 2: Confirm -> executes atomically (4 working days because Nov 9 is Deepavali)
        r_yes = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2005"},
            json={"session_id": "conf-1", "message": "yes"},
        )
        assert r_yes.status_code == 200
        dy = r_yes.json()
        assert dy["route"] == "tool"
        assert dy["pending_confirmation"] is False
        assert dy["tool_calls"][0]["status"] == "success"

        with get_connection(test_settings.db_path, readonly=True) as conn:
            bal_after = conn.execute(
                "SELECT balance_days FROM leave_balances WHERE employee_id='E2005' AND leave_type='annual'"
            ).fetchone()
            assert float(bal_after["balance_days"]) == 10.5

        # Duplicate confirmation does not execute again
        r_dup = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2005"},
            json={"session_id": "conf-1", "message": "confirm"},
        )
        assert r_dup.status_code == 200
        with get_connection(test_settings.db_path, readonly=True) as conn:
            bal_still = conn.execute(
                "SELECT balance_days FROM leave_balances WHERE employee_id='E2005' AND leave_type='annual'"
            ).fetchone()
            assert float(bal_still["balance_days"]) == 10.5


def test_proposal_abandoned_on_unrelated_message_and_revalidated_if_db_changes(
    test_app, test_settings: Settings
) -> None:
    with TestClient(test_app) as client:
        # Propose 3 days for E2004 (who has 3.5 annual days)
        r1 = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={
                "session_id": "conf-2",
                "message": "Apply for annual leave from 2026-11-16 to 2026-11-18.",
            },
        )
        assert r1.json()["pending_confirmation"] is True

        # Send unrelated policy question -> discards proposal cleanly
        r_other = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "conf-2", "message": "What is the bereavement leave policy?"},
        )
        assert r_other.status_code == 200
        assert r_other.json()["route"] == "rag"
        assert r_other.json()["pending_confirmation"] is False

        # Re-propose, then mutate DB balance below 3 days before confirmation -> confirm must fail with error
        r2 = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={
                "session_id": "conf-2",
                "message": "Apply for annual leave from 2026-11-16 to 2026-11-18.",
            },
        )
        assert r2.json()["pending_confirmation"] is True

        with write_transaction(test_settings.db_path) as conn:
            conn.execute(
                "UPDATE leave_balances SET balance_days = 1.0 WHERE employee_id='E2004' AND leave_type='annual'"
            )

        r_confirm = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "conf-2", "message": "go ahead"},
        )
        assert r_confirm.status_code == 200
        dc = r_confirm.json()
        assert dc["route"] == "tool"
        assert dc["pending_confirmation"] is False
        assert dc["tool_calls"][0]["status"] == "error"


def test_cancel_leave_two_step_confirmation_and_type_filter(
    test_app, test_settings: Settings
) -> None:
    with TestClient(test_app) as client:
        # E2004 has a pending ANNUAL request starting 2026-11-09, and NO upcoming SICK request.
        r_wrong_type = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "cancel-1", "message": "Cancel my sick leave request."},
        )
        assert r_wrong_type.status_code == 200
        assert r_wrong_type.json()["pending_confirmation"] is False
        assert "no upcoming" in r_wrong_type.json()["answer"].lower()

        # Now cancel the annual leave request: Step 1 propose -> Step 2 confirm -> balance restored (3.5 + 4 = 7.5)
        r_prop = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "cancel-1", "message": "Cancel my annual leave request."},
        )
        assert r_prop.status_code == 200
        dp = r_prop.json()
        assert dp["route"] == "tool"
        assert dp["pending_confirmation"] is True
        assert dp["tool_calls"][0]["name"] == "cancel_leave"
        assert dp["tool_calls"][0]["status"] == "pending_confirmation"

        r_ok = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "cancel-1", "message": "confirm"},
        )
        assert r_ok.status_code == 200
        dok = r_ok.json()
        assert dok["route"] == "tool"
        assert dok["pending_confirmation"] is False
        assert dok["tool_calls"][0]["status"] == "success"

        with get_connection(test_settings.db_path, readonly=True) as conn:
            bal = conn.execute(
                "SELECT balance_days FROM leave_balances WHERE employee_id='E2004' AND leave_type='annual'"
            ).fetchone()
            assert float(bal["balance_days"]) == 7.5
