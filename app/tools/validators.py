"""Server-side validators for leave tool arguments."""

from __future__ import annotations

from datetime import date

from app.exceptions import ToolValidationError

VALID_LEAVE_TYPES = frozenset({"annual", "sick"})
VALID_REQUEST_STATUSES = frozenset({"pending", "approved", "cancelled"})


def validate_leave_type(leave_type: str | None, *, required: bool = True) -> str | None:
    """Validate leave_type is 'annual' or 'sick'."""
    if leave_type is None:
        if required:
            raise ToolValidationError("leave_type is required and must be 'annual' or 'sick'")
        return None
    normalized = leave_type.strip().lower()
    if normalized not in VALID_LEAVE_TYPES:
        raise ToolValidationError("leave_type must be 'annual' or 'sick'")
    return normalized


def validate_request_status(status: str | None) -> str | None:
    """Validate optional leave request status filter."""
    if status is None:
        return None
    normalized = status.strip().lower()
    if normalized not in VALID_REQUEST_STATUSES:
        raise ToolValidationError("status must be 'pending', 'approved', or 'cancelled'")
    return normalized


def parse_iso_date(raw: str, field_name: str) -> date:
    """Parse strict YYYY-MM-DD calendar date."""
    if not isinstance(raw, str) or not raw.strip():
        raise ToolValidationError(f"{field_name} is required in YYYY-MM-DD format")
    try:
        return date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise ToolValidationError(f"{field_name} must be a valid YYYY-MM-DD date") from exc


def validate_apply_dates(start_raw: str, end_raw: str, app_today: date) -> tuple[date, date]:
    """Validate apply_leave date rules from Section 6.2."""
    start_date = parse_iso_date(start_raw, "start_date")
    end_date = parse_iso_date(end_raw, "end_date")

    if start_date.year != 2026 or end_date.year != 2026:
        raise ToolValidationError("start_date and end_date must both be in the 2026 calendar year")
    if start_date < app_today:
        raise ToolValidationError(f"start_date ({start_date.isoformat()}) cannot be before today ({app_today.isoformat()})")
    if end_date < start_date:
        raise ToolValidationError("end_date must be on or after start_date")
    return start_date, end_date


def validate_team_dates(start_raw: str, end_raw: str) -> tuple[date, date]:
    """Validate get_team_leave date range."""
    start_date = parse_iso_date(start_raw, "start_date")
    end_date = parse_iso_date(end_raw, "end_date")
    if end_date < start_date:
        raise ToolValidationError("end_date must be on or after start_date")
    return start_date, end_date
