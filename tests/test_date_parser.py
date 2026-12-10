"""Tests for Section 8.4 date parsing and Section 5 policy reference date resolution."""

from __future__ import annotations

from datetime import date

from app.date_parser import parse_leave_date_range, resolve_policy_reference_date


def test_relative_dates_today_tomorrow_next_week_and_next_friday() -> None:
    # 2026-10-15 is a Thursday
    today = date(2026, 10, 15)

    r_today = parse_leave_date_range("I need leave today", today)
    assert (r_today.start_date, r_today.end_date) == (date(2026, 10, 15), date(2026, 10, 15))

    r_tom = parse_leave_date_range("Apply for sick leave tomorrow", today)
    assert (r_tom.start_date, r_tom.end_date) == (date(2026, 10, 16), date(2026, 10, 16))

    # Next Friday from Thursday 2026-10-15 is Friday 2026-10-16
    r_nf_thu = parse_leave_date_range("Apply for annual leave next Friday", today)
    assert (r_nf_thu.start_date, r_nf_thu.end_date) == (date(2026, 10, 16), date(2026, 10, 16))

    # Next Friday from Friday 2026-10-16 is Friday 2026-10-23 (first Friday AFTER today)
    r_nf_fri = parse_leave_date_range("Apply for annual leave next Friday", date(2026, 10, 16))
    assert (r_nf_fri.start_date, r_nf_fri.end_date) == (date(2026, 10, 23), date(2026, 10, 23))

    # Next week from Thursday 2026-10-15 is Mon 2026-10-19 to Fri 2026-10-23
    r_nw = parse_leave_date_range("Take annual leave next week", today)
    assert (r_nw.start_date, r_nw.end_date) == (date(2026, 10, 19), date(2026, 10, 23))


def test_dates_without_year_default_to_2026_and_ambiguous_or_past_flagged() -> None:
    today = date(2026, 10, 15)

    r_no_yr = parse_leave_date_range("Apply for annual leave from December 14 to December 18", today)
    assert (r_no_yr.start_date, r_no_yr.end_date) == (date(2026, 12, 14), date(2026, 12, 18))
    assert not r_no_yr.is_ambiguous
    assert not r_no_yr.is_past_implicit

    r_ambig = parse_leave_date_range("Apply for annual leave next month", today)
    assert r_ambig.is_ambiguous

    r_past = parse_leave_date_range("Apply for annual leave on March 5", today)
    assert r_past.is_past_implicit

    r_this_fri = parse_leave_date_range("Apply for annual leave this Friday", today)
    assert r_this_fri.is_ambiguous

    r_last_fri = parse_leave_date_range("Apply for annual leave last Friday", today)
    assert r_last_fri.is_past_implicit


def test_policy_reference_date_resolution() -> None:
    today = date(2026, 10, 15)
    assert resolve_policy_reference_date("How many sick days do I get?", today) == today
    assert resolve_policy_reference_date("What was the sick leave allowance in 2025?", today) == date(2025, 12, 31)
    assert resolve_policy_reference_date("What was the sick leave allowance in March 2026?", today) == date(2026, 3, 31)
    assert resolve_policy_reference_date("What applied on 2025-08-01?", today) == date(2025, 8, 1)
    assert resolve_policy_reference_date("What was the carry forward limit in 2027?", today) == today
