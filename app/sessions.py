"""SQLite-backed session ownership, conversation turns, and single pending proposal state machine."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.database import get_connection, write_transaction
from app.exceptions import SessionOwnershipError


@dataclass(frozen=True)
class PendingProposal:
    """Single pending write-tool proposal stored for a session."""

    session_id: str
    employee_id: str
    tool_name: str
    args: dict[str, Any]
    summary: str
    created_at: str


class SessionStore:
    """Manages session ownership, bounded turn history, and atomic write proposals."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def verify_or_create_session(self, session_id: str, employee_id: str) -> None:
        """Bind a new session to employee_id or enforce ownership with HTTP 403."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with write_transaction(self.db_path) as conn:
            row = conn.execute(
                "SELECT owner_employee_id FROM chat_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO chat_sessions (session_id, owner_employee_id, created_at) VALUES (?, ?, ?)",
                    (session_id, employee_id, now_iso),
                )
            elif row["owner_employee_id"] != employee_id:
                raise SessionOwnershipError("Session belongs to another employee.")

    def append_turn(self, session_id: str, role: str, content: str) -> None:
        """Append a sanitized conversation turn to SQLite."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with write_transaction(self.db_path) as conn:
            conn.execute(
                "INSERT INTO chat_turns (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (session_id, role, content, now_iso),
            )

    def get_recent_turns(self, session_id: str, limit: int = 8) -> list[dict[str, str]]:
        """Return the most recent conversation turns in chronological order."""
        with get_connection(self.db_path, readonly=True) as conn:
            rows = conn.execute(
                """
                SELECT role, content
                FROM chat_turns
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        turns = [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]
        return turns

    def get_pending_proposal(self, session_id: str) -> PendingProposal | None:
        """Return current pending write proposal for session_id, if any."""
        with get_connection(self.db_path, readonly=True) as conn:
            row = conn.execute(
                """
                SELECT session_id, employee_id, tool_name, args_json, summary, created_at
                FROM pending_proposals
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return PendingProposal(
            session_id=row["session_id"],
            employee_id=row["employee_id"],
            tool_name=row["tool_name"],
            args=json.loads(row["args_json"]),
            summary=row["summary"],
            created_at=row["created_at"],
        )

    def set_pending_proposal(
        self,
        session_id: str,
        employee_id: str,
        tool_name: str,
        args: dict[str, Any],
        summary: str,
    ) -> None:
        """Store or replace the single pending write proposal for session_id."""
        now_iso = datetime.now(timezone.utc).isoformat()
        args_json = json.dumps(args, ensure_ascii=True)
        with write_transaction(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO pending_proposals (session_id, employee_id, tool_name, args_json, summary, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    employee_id = excluded.employee_id,
                    tool_name = excluded.tool_name,
                    args_json = excluded.args_json,
                    summary = excluded.summary,
                    created_at = excluded.created_at
                """,
                (session_id, employee_id, tool_name, args_json, summary, now_iso),
            )

    def pop_pending_proposal(self, session_id: str, employee_id: str) -> PendingProposal | None:
        """Atomically claim and remove the pending proposal so concurrent requests cannot double-execute."""
        with write_transaction(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT session_id, employee_id, tool_name, args_json, summary, created_at
                FROM pending_proposals
                WHERE session_id = ? AND employee_id = ?
                """,
                (session_id, employee_id),
            ).fetchone()
            if row is None:
                return None
            conn.execute("DELETE FROM pending_proposals WHERE session_id = ?", (session_id,))
        return PendingProposal(
            session_id=row["session_id"],
            employee_id=row["employee_id"],
            tool_name=row["tool_name"],
            args=json.loads(row["args_json"]),
            summary=row["summary"],
            created_at=row["created_at"],
        )

    def clear_pending_proposal(self, session_id: str) -> None:
        """Discard any pending write proposal for session_id."""
        with write_transaction(self.db_path) as conn:
            conn.execute("DELETE FROM pending_proposals WHERE session_id = ?", (session_id,))
