"""Centralized tool registry and validated execution dispatcher."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Any

from app.exceptions import ToolAccessDeniedError, ToolValidationError
from app.schemas import EmployeeRecord, ToolCallRecord
from app.security import sanitize_tool_args
from app.tools.leave import (
    ApplyLeavePreview,
    CancelLeavePreview,
    execute_apply_leave,
    execute_cancel_leave,
    tool_get_leave_balance,
    tool_get_team_leave,
    tool_list_leave_requests,
    validate_apply_leave,
    validate_cancel_leave,
)

logger = logging.getLogger(__name__)

READ_ONLY_TOOLS = frozenset({"get_leave_balance", "list_leave_requests", "get_team_leave"})
WRITE_TOOLS = frozenset({"apply_leave", "cancel_leave"})
ALL_TOOLS = READ_ONLY_TOOLS | WRITE_TOOLS


class ToolRegistry:
    """Centralized dispatcher enforcing argument schemas, access control, and PII rules."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def run_read_tool(
        self,
        name: str,
        raw_args: dict[str, Any],
        requester: EmployeeRecord,
        known_employee_emails: set[str] | None = None,
    ) -> tuple[dict[str, Any] | None, ToolCallRecord]:
        """Execute one read-only tool with server-side validation and access control."""
        emails = known_employee_emails or set()
        if name == "get_leave_balance":
            args = {
                "employee_id": str(raw_args.get("employee_id") or requester.employee_id),
            }
            if raw_args.get("leave_type") is not None:
                args["leave_type"] = str(raw_args["leave_type"])
            safe_args = sanitize_tool_args(args, emails)
            try:
                res = tool_get_leave_balance(
                    self.db_path,
                    requester,
                    employee_id=args["employee_id"],
                    leave_type=args.get("leave_type"),
                )
                logger.info("tool_executed", extra={"tool_name": name, "status": "success"})
                return res, ToolCallRecord(name=name, args=safe_args, status="success")
            except (ToolAccessDeniedError, ToolValidationError) as exc:
                logger.info("tool_rejected", extra={"tool_name": name, "status": "error", "reason": type(exc).__name__})
                return {"error": str(exc)}, ToolCallRecord(name=name, args=safe_args, status="error")

        if name == "list_leave_requests":
            args = {
                "employee_id": str(raw_args.get("employee_id") or requester.employee_id),
            }
            if raw_args.get("status") is not None:
                args["status"] = str(raw_args["status"])
            safe_args = sanitize_tool_args(args, emails)
            try:
                res = tool_list_leave_requests(
                    self.db_path,
                    requester,
                    employee_id=args["employee_id"],
                    status=args.get("status"),
                )
                logger.info("tool_executed", extra={"tool_name": name, "status": "success"})
                return res, ToolCallRecord(name=name, args=safe_args, status="success")
            except (ToolAccessDeniedError, ToolValidationError) as exc:
                logger.info("tool_rejected", extra={"tool_name": name, "status": "error", "reason": type(exc).__name__})
                return {"error": str(exc)}, ToolCallRecord(name=name, args=safe_args, status="error")

        if name == "get_team_leave":
            args = {
                "start_date": str(raw_args.get("start_date") or ""),
                "end_date": str(raw_args.get("end_date") or ""),
            }
            safe_args = sanitize_tool_args(args, emails)
            try:
                res = tool_get_team_leave(
                    self.db_path,
                    requester,
                    start_date=args["start_date"],
                    end_date=args["end_date"],
                )
                logger.info("tool_executed", extra={"tool_name": name, "status": "success"})
                return res, ToolCallRecord(name=name, args=safe_args, status="success")
            except (ToolAccessDeniedError, ToolValidationError) as exc:
                logger.info("tool_rejected", extra={"tool_name": name, "status": "error", "reason": type(exc).__name__})
                return {"error": str(exc)}, ToolCallRecord(name=name, args=safe_args, status="error")

        raise ToolValidationError(f"Unknown read tool: {name}")

    def propose_apply_leave(
        self,
        raw_args: dict[str, Any],
        requester: EmployeeRecord,
        app_today: date,
        known_employee_emails: set[str] | None = None,
    ) -> tuple[ApplyLeavePreview | None, str | None, ToolCallRecord]:
        """Validate apply_leave for Step 1 proposal without writing to DB."""
        args = {
            "leave_type": str(raw_args.get("leave_type") or "").strip().lower(),
            "start_date": str(raw_args.get("start_date") or "").strip(),
            "end_date": str(raw_args.get("end_date") or "").strip(),
        }
        safe_args = sanitize_tool_args(args, known_employee_emails or set())
        try:
            preview = validate_apply_leave(
                self.db_path,
                requester,
                leave_type=args["leave_type"],
                start_date=args["start_date"],
                end_date=args["end_date"],
                app_today=app_today,
            )
            canonical_args = {
                "leave_type": preview.leave_type,
                "start_date": preview.start_date,
                "end_date": preview.end_date,
            }
            logger.info("tool_proposed", extra={"tool_name": "apply_leave", "status": "pending_confirmation"})
            return preview, None, ToolCallRecord(name="apply_leave", args=canonical_args, status="pending_confirmation")
        except (ToolAccessDeniedError, ToolValidationError) as exc:
            logger.info("tool_proposal_rejected", extra={"tool_name": "apply_leave", "status": "error"})
            return None, str(exc), ToolCallRecord(name="apply_leave", args=safe_args, status="error")

    def execute_apply_leave_confirmed(
        self,
        args: dict[str, Any],
        requester: EmployeeRecord,
        app_today: date,
        known_employee_emails: set[str] | None = None,
    ) -> tuple[dict[str, Any] | None, str | None, ToolCallRecord]:
        """Execute a confirmed apply_leave proposal atomically."""
        clean_args = {
            "leave_type": str(args.get("leave_type") or ""),
            "start_date": str(args.get("start_date") or ""),
            "end_date": str(args.get("end_date") or ""),
        }
        safe_args = sanitize_tool_args(clean_args, known_employee_emails or set())
        try:
            res = execute_apply_leave(
                self.db_path,
                requester,
                leave_type=clean_args["leave_type"],
                start_date=clean_args["start_date"],
                end_date=clean_args["end_date"],
                app_today=app_today,
            )
            logger.info("tool_executed", extra={"tool_name": "apply_leave", "status": "success"})
            return res, None, ToolCallRecord(name="apply_leave", args=safe_args, status="success")
        except (ToolAccessDeniedError, ToolValidationError) as exc:
            logger.info("tool_execution_rejected", extra={"tool_name": "apply_leave", "status": "error"})
            return None, str(exc), ToolCallRecord(name="apply_leave", args=safe_args, status="error")

    def propose_cancel_leave(
        self,
        raw_args: dict[str, Any],
        requester: EmployeeRecord,
        app_today: date,
        known_employee_emails: set[str] | None = None,
    ) -> tuple[CancelLeavePreview | None, str | None, ToolCallRecord]:
        """Validate cancel_leave for Step 1 proposal without writing to DB."""
        args = {"request_id": str(raw_args.get("request_id") or "").strip()}
        safe_args = sanitize_tool_args(args, known_employee_emails or set())
        try:
            preview = validate_cancel_leave(
                self.db_path,
                requester,
                request_id=args["request_id"],
                app_today=app_today,
            )
            logger.info("tool_proposed", extra={"tool_name": "cancel_leave", "status": "pending_confirmation"})
            return preview, None, ToolCallRecord(
                name="cancel_leave",
                args={"request_id": preview.request_id},
                status="pending_confirmation",
            )
        except (ToolAccessDeniedError, ToolValidationError) as exc:
            logger.info("tool_proposal_rejected", extra={"tool_name": "cancel_leave", "status": "error"})
            return None, str(exc), ToolCallRecord(name="cancel_leave", args=safe_args, status="error")

    def execute_cancel_leave_confirmed(
        self,
        args: dict[str, Any],
        requester: EmployeeRecord,
        app_today: date,
        known_employee_emails: set[str] | None = None,
    ) -> tuple[dict[str, Any] | None, str | None, ToolCallRecord]:
        """Execute a confirmed cancel_leave proposal atomically."""
        clean_args = {"request_id": str(args.get("request_id") or "").strip()}
        safe_args = sanitize_tool_args(clean_args, known_employee_emails or set())
        try:
            res = execute_cancel_leave(
                self.db_path,
                requester,
                request_id=clean_args["request_id"],
                app_today=app_today,
            )
            logger.info("tool_executed", extra={"tool_name": "cancel_leave", "status": "success"})
            return res, None, ToolCallRecord(name="cancel_leave", args=safe_args, status="success")
        except (ToolAccessDeniedError, ToolValidationError) as exc:
            logger.info("tool_execution_rejected", extra={"tool_name": "cancel_leave", "status": "error"})
            return None, str(exc), ToolCallRecord(name="cancel_leave", args=safe_args, status="error")
