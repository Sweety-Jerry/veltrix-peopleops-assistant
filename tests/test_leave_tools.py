"""Tests for all five leave tools, validation rules, and atomic SQLite transactions."""

from __future__ import annotations

from datetime import date

import pytest

from app.config import Settings
from app.database import get_connection, get_employee
from app.exceptions import ToolAccessDeniedError, ToolValidationError
from app.ingestion.pipeline import run_ingestion
from app.tools.leave import (
    execute_apply_leave,
    execute_cancel_leave,
    tool_get_leave_balance,
    tool_get_team_leave,
    tool_list_leave_requests,
    validate_apply_leave,
    validate_cancel_leave,
)
from tests.conftest import DeterministicTestEmbedder


def _load_emp(settings: Settings, emp_id: str):
    with get_connection(settings.db_path, readonly=True) as conn:
        emp = get_employee(conn, emp_id)
        assert emp is not None
        return emp


def test_apply_and_cancel_leave_atomic_balance_updates(test_settings: Settings) -> None:
    run_ingestion(test_settings, embedder=DeterministicTestEmbedder())
    today = date(2026, 10, 15)
    emp = _load_emp(test_settings, "E2005")  # IN employee, annual balance = 14.5

    # 2026-11-09 (Deepavali) to 2026-11-13 -> 4 working days
    preview = validate_apply_leave(
        test_settings.db_path, emp, "annual", "2026-11-09", "2026-11-13", today
    )
    assert preview.working_days == 4
    assert preview.remaining_after == 10.5

    applied = execute_apply_leave(
        test_settings.db_path, emp, "annual", "2026-11-09", "2026-11-13", today
    )
    assert applied["status"] == "pending"
    assert applied["working_days"] == 4
    assert applied["remaining_balance"] == 10.5

    bal = tool_get_leave_balance(test_settings.db_path, emp, "E2005", "annual")
    assert bal["balances"]["annual"] == 10.5

    # Overlapping request must be rejected without modifying balance
    with pytest.raises(ToolValidationError, match="overlap"):
        execute_apply_leave(test_settings.db_path, emp, "annual", "2026-11-11", "2026-11-12", today)
    assert tool_get_leave_balance(test_settings.db_path, emp, "E2005", "annual")["balances"]["annual"] == 10.5

    # Cancel the newly created request and confirm balance is restored
    cancel_preview = validate_cancel_leave(test_settings.db_path, emp, applied["request_id"], today)
    assert cancel_preview.working_days == 4
    cancelled = execute_cancel_leave(test_settings.db_path, emp, applied["request_id"], today)
    assert cancelled["status"] == "cancelled"
    assert cancelled["restored_balance"] == 14.5

    # Double cancellation must fail without restoring balance again
    with pytest.raises(ToolValidationError, match="cancelled"):
        execute_cancel_leave(test_settings.db_path, emp, applied["request_id"], today)
    assert tool_get_leave_balance(test_settings.db_path, emp, "E2005", "annual")["balances"]["annual"] == 14.5


def test_apply_leave_validation_rejections(test_settings: Settings) -> None:
    run_ingestion(test_settings, embedder=DeterministicTestEmbedder())
    today = date(2026, 10, 15)
    emp = _load_emp(test_settings, "E2004")  # annual=3.5, sick=12.0

    # Invalid leave type
    with pytest.raises(ToolValidationError):
        validate_apply_leave(test_settings.db_path, emp, "bereavement", "2026-11-02", "2026-11-03", today)

    # Outside 2026
    with pytest.raises(ToolValidationError, match="2026"):
        validate_apply_leave(test_settings.db_path, emp, "annual", "2027-01-04", "2027-01-05", today)

    # Before today
    with pytest.raises(ToolValidationError, match="before today"):
        validate_apply_leave(test_settings.db_path, emp, "annual", "2026-10-01", "2026-10-02", today)

    # end < start
    with pytest.raises(ToolValidationError, match="on or after start_date"):
        validate_apply_leave(test_settings.db_path, emp, "annual", "2026-11-05", "2026-11-03", today)

    # Zero working days (weekend only)
    with pytest.raises(ToolValidationError, match="zero working days"):
        validate_apply_leave(test_settings.db_path, emp, "annual", "2026-11-07", "2026-11-08", today)

    # Insufficient balance (3.5 remaining, asking 5 working days)
    with pytest.raises(ToolValidationError, match="Insufficient"):
        validate_apply_leave(test_settings.db_path, emp, "annual", "2026-11-16", "2026-11-20", today)


def test_cancel_leave_start_date_must_be_strictly_after_today(test_settings: Settings) -> None:
    run_ingestion(test_settings, embedder=DeterministicTestEmbedder())
    emp = _load_emp(test_settings, "E2004")
    # E2004 has pending request 864fa3f3-eab0-4e9b-a5ed-0de47db4304d starting 2026-11-09
    req_id = "864fa3f3-eab0-4e9b-a5ed-0de47db4304d"

    # On 2026-11-09 (start_date == today), cancellation must be rejected
    with pytest.raises(ToolValidationError, match="after today"):
        validate_cancel_leave(test_settings.db_path, emp, req_id, date(2026, 11, 9))

    # Another employee cannot cancel E2004's request
    other = _load_emp(test_settings, "E2005")
    with pytest.raises(ToolValidationError):
        validate_cancel_leave(test_settings.db_path, other, req_id, date(2026, 10, 15))


def test_team_leave_and_list_requests(test_settings: Settings) -> None:
    run_ingestion(test_settings, embedder=DeterministicTestEmbedder())
    mgr = _load_emp(test_settings, "E2002")  # manages E2004, E2005, E2006, E2007
    res = tool_get_team_leave(test_settings.db_path, mgr, "2026-11-01", "2026-12-31")
    ids = {item["employee_id"] for item in res["team_leave"]}
    assert ids == {"E2004", "E2005", "E2007"}

    reqs = tool_list_leave_requests(test_settings.db_path, mgr, "E2004", status="pending")
    assert len(reqs["requests"]) == 1

    # Non-manager rejected
    emp = _load_emp(test_settings, "E2004")
    with pytest.raises(ToolAccessDeniedError):
        tool_get_team_leave(test_settings.db_path, emp, "2026-11-01", "2026-12-31")
