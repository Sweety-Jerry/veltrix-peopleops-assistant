"""Regional public holiday lookup and working-day calculation."""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from pathlib import Path

from app.database import get_connection
from app.exceptions import ToolValidationError
from app.retrieval.precedence import get_scope_rank


def get_applicable_holidays_from_conn(
    conn: sqlite3.Connection,
    region: str,
    reference_date: date,
    target_year: int = 2026,
) -> dict[date, str]:
    """Resolve applicable public holidays for a region from ingested calendar records.

    Applies Section 5 eligibility (region/GLOBAL, effective_date <= reference_date)
    and precedence (regional scope over GLOBAL, latest effective_date).
    """
    rows = conn.execute(
        """
        SELECT doc_id, region, effective_date, holiday_date, holiday_name
        FROM public_holidays
        WHERE (UPPER(region) = UPPER(?) OR UPPER(region) = 'GLOBAL')
          AND effective_date <= ?
          AND holiday_date LIKE ?
        """,
        (region, reference_date.isoformat(), f"{target_year}-%"),
    ).fetchall()

    if not rows:
        return {}

    # Determine highest precedence key (scope_rank, effective_date) per calendar doc_id
    doc_keys: dict[str, tuple[int, int]] = {}
    for row in rows:
        doc_id = row["doc_id"]
        eff = date.fromisoformat(row["effective_date"])
        scope = get_scope_rank([row["region"]], region)
        key = (scope, eff.toordinal())
        if doc_id not in doc_keys or key > doc_keys[doc_id]:
            doc_keys[doc_id] = key

    best_key = max(doc_keys.values())
    winning_docs = {doc_id for doc_id, k in doc_keys.items() if k == best_key}

    holidays: dict[date, str] = {}
    for row in rows:
        if row["doc_id"] in winning_docs:
            hdate = date.fromisoformat(row["holiday_date"])
            holidays[hdate] = row["holiday_name"]
    return holidays


def get_applicable_holidays(
    db_path: Path,
    region: str,
    reference_date: date,
    target_year: int = 2026,
) -> dict[date, str]:
    """Open connection and return applicable public holidays for region and year."""
    with get_connection(db_path, readonly=True) as conn:
        return get_applicable_holidays_from_conn(conn, region, reference_date, target_year)


def calculate_working_days(
    start_date: date,
    end_date: date,
    public_holidays: set[date],
) -> int:
    """Count inclusive working days (Mon-Fri) excluding regional public holidays."""
    if end_date < start_date:
        raise ToolValidationError("end_date must be on or after start_date")

    working = 0
    cursor = start_date
    one_day = timedelta(days=1)
    while cursor <= end_date:
        if cursor.weekday() < 5 and cursor not in public_holidays:
            working += 1
        cursor += one_day
    return working
