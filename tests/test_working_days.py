"""Tests for automatic holiday calendars and working-day calculation."""

from __future__ import annotations

from datetime import date

import pytest

from app.config import Settings
from app.database import get_connection
from app.exceptions import ToolValidationError
from app.ingestion.pipeline import run_ingestion
from app.tools.holidays import calculate_working_days, get_applicable_holidays
from tests.conftest import DeterministicTestEmbedder


def test_weekdays_weekends_and_regional_holidays(test_settings: Settings) -> None:
    run_ingestion(test_settings, embedder=DeterministicTestEmbedder())
    ref = date(2026, 10, 15)

    in_hols = set(get_applicable_holidays(test_settings.db_path, "IN", ref, 2026).keys())
    us_hols = set(get_applicable_holidays(test_settings.db_path, "US", ref, 2026).keys())
    de_hols = set(get_applicable_holidays(test_settings.db_path, "DE", ref, 2026).keys())

    # Normal Mon-Fri week with no holidays (2026-12-14 .. 2026-12-18) -> 5 days
    assert calculate_working_days(date(2026, 12, 14), date(2026, 12, 18), in_hols) == 5

    # Weekend-only range (Sat 2026-12-12 .. Sun 2026-12-13) -> 0 days
    assert calculate_working_days(date(2026, 12, 12), date(2026, 12, 13), in_hols) == 0

    # India Deepavali week (2026-11-09 Mon is Deepavali) -> 4 days in IN, 5 in US/DE
    assert calculate_working_days(date(2026, 11, 9), date(2026, 11, 13), in_hols) == 4
    assert calculate_working_days(date(2026, 11, 9), date(2026, 11, 13), us_hols) == 5

    # India restricted holiday (2026-11-24 Guru Nanak Jayanti) must still count as a working day
    assert calculate_working_days(date(2026, 11, 24), date(2026, 11, 24), in_hols) == 1

    # Dec 21..31 spans weekend + different regional Christmas/NYE holidays
    assert calculate_working_days(date(2026, 12, 21), date(2026, 12, 31), in_hols) == 8
    assert calculate_working_days(date(2026, 12, 21), date(2026, 12, 31), us_hols) == 7
    assert calculate_working_days(date(2026, 12, 21), date(2026, 12, 31), de_hols) == 6

    # Holiday on weekend (IN Aug 15 Saturday) -> Mon-Fri Aug 10..14 still 5, Sat Aug 15 is 0
    assert calculate_working_days(date(2026, 8, 15), date(2026, 8, 16), in_hols) == 0


def test_invalid_date_range_raises() -> None:
    with pytest.raises(ToolValidationError):
        calculate_working_days(date(2026, 12, 18), date(2026, 12, 14), set())


def test_all_existing_db_requests_match_calculated_working_days(test_settings: Settings) -> None:
    run_ingestion(test_settings, embedder=DeterministicTestEmbedder())
    with get_connection(test_settings.db_path, readonly=True) as conn:
        rows = conn.execute(
            """
            SELECT lr.employee_id, e.region, lr.start_date, lr.end_date, lr.working_days
            FROM leave_requests lr
            JOIN employees e ON e.employee_id = lr.employee_id
            """
        ).fetchall()

    assert len(rows) > 0
    for row in rows:
        hols = set(get_applicable_holidays(test_settings.db_path, row["region"], date(2026, 10, 15), 2026).keys())
        calc = calculate_working_days(
            date.fromisoformat(row["start_date"]),
            date.fromisoformat(row["end_date"]),
            hols,
        )
        assert calc == row["working_days"]
