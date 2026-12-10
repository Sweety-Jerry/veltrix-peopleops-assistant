"""All five Section 6.1 leave tools with server-side access control and SQLite transactions."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from app.database import get_connection, get_employee, write_transaction
from app.exceptions import ToolAccessDeniedError, ToolValidationError
from app.schemas import EmployeeRecord
from app.security import (
    FIXED_EMPLOYEE_REFUSAL_MESSAGE,
    can_view_employee_leave,
    can_view_team_leave,
)
from app.tools.holidays import calculate_working_days, get_applicable_holidays_from_conn
from app.tools.validators import (
    validate_apply_dates,
    validate_leave_type,
    validate_request_status,
    validate_team_dates,
)


@dataclass(frozen=True)
class ApplyLeavePreview:
    """Validated leave application details ready for confirmation or execution."""

    employee_id: str
    leave_type: str
    start_date: str
    end_date: str
    working_days: int
    current_balance: float
    remaining_after: float


@dataclass(frozen=True)
class CancelLeavePreview:
    """Validated leave cancellation details ready for confirmation or execution."""

    request_id: str
    employee_id: str
    leave_type: str
    start_date: str
    end_date: str
    working_days: int
    status: str


def tool_get_leave_balance(
    db_path: Path,
    requester: EmployeeRecord,
    employee_id: str | None = None,
    leave_type: str | None = None,
) -> dict[str, Any]:
    """Return remaining leave balance for one authorized employee."""
    target_id = (employee_id or requester.employee_id).strip()
    validated_type = validate_leave_type(leave_type, required=False)

    with get_connection(db_path, readonly=True) as conn:
        target = get_employee(conn, target_id)
        if not can_view_employee_leave(requester, target):
            raise ToolAccessDeniedError(FIXED_EMPLOYEE_REFUSAL_MESSAGE)

        assert target is not None
        if validated_type:
            rows = conn.execute(
                """
                SELECT leave_type, balance_days
                FROM leave_balances
                WHERE employee_id = ? AND leave_type = ?
                """,
                (target.employee_id, validated_type),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT leave_type, balance_days
                FROM leave_balances
                WHERE employee_id = ?
                ORDER BY leave_type
                """,
                (target.employee_id,),
            ).fetchall()

    balances = {row["leave_type"]: float(row["balance_days"]) for row in rows}
    return {
        "employee_id": target.employee_id,
        "full_name": target.full_name,
        "balances": balances,
    }


def tool_list_leave_requests(
    db_path: Path,
    requester: EmployeeRecord,
    employee_id: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    """Return leave requests for one authorized employee."""
    target_id = (employee_id or requester.employee_id).strip()
    validated_status = validate_request_status(status)

    with get_connection(db_path, readonly=True) as conn:
        target = get_employee(conn, target_id)
        if not can_view_employee_leave(requester, target):
            raise ToolAccessDeniedError(FIXED_EMPLOYEE_REFUSAL_MESSAGE)

        assert target is not None
        if validated_status:
            rows = conn.execute(
                """
                SELECT request_id, employee_id, leave_type, start_date, end_date, working_days, status, created_at
                FROM leave_requests
                WHERE employee_id = ? AND status = ?
                ORDER BY start_date ASC, created_at ASC
                """,
                (target.employee_id, validated_status),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT request_id, employee_id, leave_type, start_date, end_date, working_days, status, created_at
                FROM leave_requests
                WHERE employee_id = ?
                ORDER BY start_date ASC, created_at ASC
                """,
                (target.employee_id,),
            ).fetchall()

    requests = [
        {
            "request_id": row["request_id"],
            "leave_type": row["leave_type"],
            "start_date": row["start_date"],
            "end_date": row["end_date"],
            "working_days": int(row["working_days"]),
            "status": row["status"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]
    return {
        "employee_id": target.employee_id,
        "full_name": target.full_name,
        "requests": requests,
    }


def tool_get_team_leave(
    db_path: Path,
    requester: EmployeeRecord,
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    """Return pending and approved leave of requester's direct reports overlapping [start_date, end_date]."""
    if not can_view_team_leave(requester):
        raise ToolAccessDeniedError("Only managers can view team leave.")

    s_date, e_date = validate_team_dates(start_date, end_date)

    with get_connection(db_path, readonly=True) as conn:
        rows = conn.execute(
            """
            SELECT lr.request_id, lr.employee_id, e.full_name, lr.leave_type,
                   lr.start_date, lr.end_date, lr.working_days, lr.status
            FROM leave_requests lr
            JOIN employees e ON e.employee_id = lr.employee_id
            WHERE e.manager_id = ?
              AND lr.status IN ('pending', 'approved')
              AND lr.start_date <= ?
              AND lr.end_date >= ?
            ORDER BY lr.start_date ASC, lr.employee_id ASC
            """,
            (requester.employee_id, e_date.isoformat(), s_date.isoformat()),
        ).fetchall()

    team_leave = [
        {
            "request_id": row["request_id"],
            "employee_id": row["employee_id"],
            "full_name": row["full_name"],
            "leave_type": row["leave_type"],
            "start_date": row["start_date"],
            "end_date": row["end_date"],
            "working_days": int(row["working_days"]),
            "status": row["status"],
        }
        for row in rows
    ]
    return {
        "manager_id": requester.employee_id,
        "start_date": s_date.isoformat(),
        "end_date": e_date.isoformat(),
        "team_leave": team_leave,
    }


def _validate_apply_leave_with_conn(
    conn: Any,
    requester: EmployeeRecord,
    leave_type: str,
    start_date_str: str,
    end_date_str: str,
    app_today: date,
) -> ApplyLeavePreview:
    """Validate all Section 6.2 apply_leave rules against an active SQLite connection."""
    ltype = validate_leave_type(leave_type, required=True)
    assert ltype is not None
    s_date, e_date = validate_apply_dates(start_date_str, end_date_str, app_today)

    holidays = get_applicable_holidays_from_conn(conn, requester.region, app_today, target_year=2026)
    working_days = calculate_working_days(s_date, e_date, set(holidays.keys()))

    if working_days <= 0:
        raise ToolValidationError(
            "The selected date range has zero working days (all days fall on weekends or public holidays)."
        )

    bal_row = conn.execute(
        """
        SELECT balance_days
        FROM leave_balances
        WHERE employee_id = ? AND leave_type = ?
        """,
        (requester.employee_id, ltype),
    ).fetchone()
    if bal_row is None:
        raise ToolValidationError(f"No {ltype} leave balance record found for employee {requester.employee_id}.")

    current_balance = float(bal_row["balance_days"])
    if working_days > current_balance:
        raise ToolValidationError(
            f"Insufficient {ltype} leave balance: requested {working_days} working day(s), "
            f"but only {current_balance:g} day(s) remaining."
        )

    overlap_row = conn.execute(
        """
        SELECT request_id, start_date, end_date, status
        FROM leave_requests
        WHERE employee_id = ?
          AND status IN ('pending', 'approved')
          AND start_date <= ?
          AND end_date >= ?
        LIMIT 1
        """,
        (requester.employee_id, e_date.isoformat(), s_date.isoformat()),
    ).fetchone()
    if overlap_row is not None:
        raise ToolValidationError(
            f"The requested dates overlap with your existing {overlap_row['status']} leave request "
            f"({overlap_row['start_date']} to {overlap_row['end_date']})."
        )

    return ApplyLeavePreview(
        employee_id=requester.employee_id,
        leave_type=ltype,
        start_date=s_date.isoformat(),
        end_date=e_date.isoformat(),
        working_days=working_days,
        current_balance=current_balance,
        remaining_after=current_balance - working_days,
    )


def validate_apply_leave(
    db_path: Path,
    requester: EmployeeRecord,
    leave_type: str,
    start_date: str,
    end_date: str,
    app_today: date,
) -> ApplyLeavePreview:
    """Validate apply_leave without modifying the database (Step 1 proposal)."""
    with get_connection(db_path, readonly=True) as conn:
        return _validate_apply_leave_with_conn(conn, requester, leave_type, start_date, end_date, app_today)


def execute_apply_leave(
    db_path: Path,
    requester: EmployeeRecord,
    leave_type: str,
    start_date: str,
    end_date: str,
    app_today: date,
) -> dict[str, Any]:
    """Revalidate and atomically apply for leave inside a SQLite transaction (Step 2 execution)."""
    with write_transaction(db_path) as conn:
        preview = _validate_apply_leave_with_conn(conn, requester, leave_type, start_date, end_date, app_today)
        request_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")

        conn.execute(
            """
            INSERT INTO leave_requests (
                request_id, employee_id, leave_type, start_date, end_date, working_days, status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
            """,
            (
                request_id,
                requester.employee_id,
                preview.leave_type,
                preview.start_date,
                preview.end_date,
                preview.working_days,
                created_at,
            ),
        )
        conn.execute(
            """
            UPDATE leave_balances
            SET balance_days = balance_days - ?
            WHERE employee_id = ? AND leave_type = ?
            """,
            (preview.working_days, requester.employee_id, preview.leave_type),
        )

    return {
        "request_id": request_id,
        "employee_id": requester.employee_id,
        "leave_type": preview.leave_type,
        "start_date": preview.start_date,
        "end_date": preview.end_date,
        "working_days": preview.working_days,
        "status": "pending",
        "remaining_balance": preview.remaining_after,
    }


def _validate_cancel_leave_with_conn(
    conn: Any,
    requester: EmployeeRecord,
    request_id: str,
    app_today: date,
) -> CancelLeavePreview:
    """Validate all Section 6.3 cancel_leave rules against an active SQLite connection."""
    rid = (request_id or "").strip()
    if not rid:
        raise ToolValidationError("request_id is required to cancel a leave request.")

    row = conn.execute(
        """
        SELECT request_id, employee_id, leave_type, start_date, end_date, working_days, status
        FROM leave_requests
        WHERE request_id = ?
        """,
        (rid,),
    ).fetchone()

    if row is None or row["employee_id"] != requester.employee_id:
        raise ToolValidationError("No matching leave request belonging to you was found for that request_id.")

    if row["status"] not in ("pending", "approved"):
        raise ToolValidationError(
            f"Leave request {rid} cannot be cancelled because its status is '{row['status']}'."
        )

    s_date = date.fromisoformat(row["start_date"])
    if s_date <= app_today:
        raise ToolValidationError(
            f"Leave request {rid} cannot be cancelled because its start_date ({row['start_date']}) "
            f"is not after today ({app_today.isoformat()})."
        )

    return CancelLeavePreview(
        request_id=row["request_id"],
        employee_id=row["employee_id"],
        leave_type=row["leave_type"],
        start_date=row["start_date"],
        end_date=row["end_date"],
        working_days=int(row["working_days"]),
        status=row["status"],
    )


def validate_cancel_leave(
    db_path: Path,
    requester: EmployeeRecord,
    request_id: str,
    app_today: date,
) -> CancelLeavePreview:
    """Validate cancel_leave without modifying the database (Step 1 proposal)."""
    with get_connection(db_path, readonly=True) as conn:
        return _validate_cancel_leave_with_conn(conn, requester, request_id, app_today)


def execute_cancel_leave(
    db_path: Path,
    requester: EmployeeRecord,
    request_id: str,
    app_today: date,
) -> dict[str, Any]:
    """Revalidate and atomically cancel a leave request inside a SQLite transaction (Step 2 execution)."""
    with write_transaction(db_path) as conn:
        preview = _validate_cancel_leave_with_conn(conn, requester, request_id, app_today)

        cursor = conn.execute(
            """
            UPDATE leave_requests
            SET status = 'cancelled'
            WHERE request_id = ? AND employee_id = ? AND status IN ('pending', 'approved')
            """,
            (preview.request_id, requester.employee_id),
        )
        if cursor.rowcount != 1:
            raise ToolValidationError(f"Leave request {preview.request_id} could not be cancelled (already updated).")

        conn.execute(
            """
            UPDATE leave_balances
            SET balance_days = balance_days + ?
            WHERE employee_id = ? AND leave_type = ?
            """,
            (preview.working_days, requester.employee_id, preview.leave_type),
        )
        bal_row = conn.execute(
            "SELECT balance_days FROM leave_balances WHERE employee_id = ? AND leave_type = ?",
            (requester.employee_id, preview.leave_type),
        ).fetchone()
        restored_balance = float(bal_row["balance_days"]) if bal_row else float(preview.working_days)

    return {
        "request_id": preview.request_id,
        "employee_id": requester.employee_id,
        "leave_type": preview.leave_type,
        "start_date": preview.start_date,
        "end_date": preview.end_date,
        "working_days": preview.working_days,
        "status": "cancelled",
        "restored_balance": restored_balance,
    }
