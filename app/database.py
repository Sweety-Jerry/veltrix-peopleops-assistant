"""SQLite database access layer with parameterized queries and transaction helpers."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from app.schemas import EmployeeRecord


@contextmanager
def get_connection(db_path: Path, readonly: bool = False) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with foreign keys and busy timeout enabled."""
    if readonly:
        uri = f"file:{db_path.resolve()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=30.0, check_same_thread=False)
    else:
        conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 10000")
        yield conn
    finally:
        conn.close()


@contextmanager
def write_transaction(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Execute database writes inside an immediate serialized SQLite transaction."""
    with get_connection(db_path, readonly=False) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def ensure_auxiliary_tables(db_path: Path) -> None:
    """Create application-owned tables without altering existing schema tables/columns."""
    with write_transaction(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS public_holidays (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                region TEXT NOT NULL,
                effective_date TEXT NOT NULL,
                holiday_date TEXT NOT NULL,
                holiday_name TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_public_holidays_region_date
            ON public_holidays (region, holiday_date)
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS corpus_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                fingerprint TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                owner_employee_id TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_chat_turns_session
            ON chat_turns (session_id, id)
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pending_proposals (
                session_id TEXT PRIMARY KEY REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
                employee_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                args_json TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def _row_to_employee(row: sqlite3.Row) -> EmployeeRecord:
    return EmployeeRecord(
        employee_id=row["employee_id"],
        full_name=row["full_name"],
        email=row["email"],
        phone=row["phone"],
        region=row["region"],
        join_date=row["join_date"],
        level=row["level"],
        role=row["role"],
        manager_id=row["manager_id"],
    )


def get_employee(conn: sqlite3.Connection, employee_id: str) -> EmployeeRecord | None:
    """Fetch a single employee record by exact employee_id."""
    row = conn.execute(
        """
        SELECT employee_id, full_name, email, phone, region, join_date, level, role, manager_id
        FROM employees
        WHERE UPPER(employee_id) = UPPER(?)
        """,
        (employee_id.strip(),),
    ).fetchone()
    return _row_to_employee(row) if row is not None else None


def get_direct_reports(conn: sqlite3.Connection, manager_id: str) -> list[EmployeeRecord]:
    """Return all employees whose manager_id equals manager_id."""
    rows = conn.execute(
        """
        SELECT employee_id, full_name, email, phone, region, join_date, level, role, manager_id
        FROM employees
        WHERE manager_id = ?
        ORDER BY employee_id
        """,
        (manager_id,),
    ).fetchall()
    return [_row_to_employee(r) for r in rows]


def get_all_employees(conn: sqlite3.Connection) -> list[EmployeeRecord]:
    """Return all employee records (used internally for access checks and PII scrubbing)."""
    rows = conn.execute(
        """
        SELECT employee_id, full_name, email, phone, region, join_date, level, role, manager_id
        FROM employees
        ORDER BY employee_id
        """
    ).fetchall()
    return [_row_to_employee(r) for r in rows]


def find_employees_by_name(conn: sqlite3.Connection, name_query: str) -> list[EmployeeRecord]:
    """Case-insensitive substring search on full_name (callers must enforce visibility)."""
    cleaned = name_query.strip()
    if not cleaned:
        return []
    rows = conn.execute(
        """
        SELECT employee_id, full_name, email, phone, region, join_date, level, role, manager_id
        FROM employees
        WHERE LOWER(full_name) LIKE LOWER(?)
        ORDER BY employee_id
        """,
        (f"%{cleaned}%",),
    ).fetchall()
    return [_row_to_employee(r) for r in rows]
