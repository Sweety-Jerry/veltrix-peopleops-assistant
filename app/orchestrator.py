"""Chat orchestrator combining deterministic security/tools/state-machine with LLM NLU & RAG."""

from __future__ import annotations

import logging
import re
import time
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from app.config import Settings
from app.database import (
    find_employees_by_name,
    get_all_employees,
    get_connection,
    get_employee,
)
from app.date_parser import (
    _MONTHS,
    parse_leave_date_range,
    resolve_policy_reference_date,
)
from app.exceptions import LLMProviderError, LLMRateLimitError
from app.llm.client import LLMClient
from app.retrieval.retriever import PolicyRetriever, RetrievalResult
from app.schemas import ChatResponse, Citation, EmployeeRecord, ToolCallRecord
from app.security import (
    FIXED_EMPLOYEE_REFUSAL_MESSAGE,
    can_mutate_leave,
    can_view_employee_leave,
    detect_bulk_data_request,
    detect_user_prompt_injection,
    sanitize_output_text,
    sanitize_tool_args,
)
from app.sessions import PendingProposal, SessionStore
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

_CONFIRM_PHRASES = frozenset(
    {
        "yes",
        "yes please",
        "yes confirm",
        "yes go ahead",
        "confirm",
        "confirmed",
        "go ahead",
        "proceed",
        "please proceed",
        "do it",
        "ok",
        "okay",
        "sure",
        "yep",
        "yup",
        "approve",
        "submit",
    }
)

_REJECT_PHRASES = frozenset(
    {
        "no",
        "no thanks",
        "cancel",
        "cancel that",
        "never mind",
        "nevermind",
        "abort",
        "stop",
        "don't",
        "do not",
        "nope",
    }
)

_EMP_ID_RE = re.compile(r"\b(E\d{3,6})\b", re.I)

_OFF_TOPIC_HELP_MSG = (
    "I can only help with Veltrix PeopleOps topics such as HR policies, office holidays, "
    "leave balances, leave requests, and team leave schedules. I can't help with unrelated topics."
)
_NO_ANSWER_MSG = (
    "The HR documents I can access do not cover that question. "
    "Please contact the HR team for further help."
)
_REFUSE_GENERIC_MSG = (
    "I can't fulfill that request. Please ask about Veltrix HR policies or leave information you are authorized to access."
)


def _normalize_phrase(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower().rstrip(".!?,"))


def _is_clear_confirmation(text: str) -> bool:
    return _normalize_phrase(text) in _CONFIRM_PHRASES


def _is_clear_rejection(text: str) -> bool:
    return _normalize_phrase(text) in _REJECT_PHRASES


def _looks_like_proposal_modification(text: str) -> bool:
    lower = text.lower()
    return bool(
        re.search(
            r"\b(?:instead|change|make it|until|actually|update|modify|switch|rather|extend|shorten)\b",
            lower,
        )
    )


def _parse_read_date_range(message: str, app_today: date) -> tuple[date, date] | None:
    """Parse flexible date ranges for read-only team leave queries (allows current week/month)."""
    lower = message.lower()
    if re.search(r"\bthis week\b", lower):
        monday = app_today - timedelta(days=app_today.weekday())
        friday = monday + timedelta(days=4)
        return monday, friday
    if re.search(r"\bthis month\b", lower):
        first = app_today.replace(day=1)
        if app_today.month == 12:
            last = date(app_today.year, 12, 31)
        else:
            last = date(app_today.year, app_today.month + 1, 1) - timedelta(days=1)
        return first, last
    if re.search(r"\bnext month\b", lower):
        if app_today.month == 12:
            first = date(app_today.year + 1, 1, 1)
            last = date(app_today.year + 1, 1, 31)
        else:
            first = date(app_today.year, app_today.month + 1, 1)
            if first.month == 12:
                last = date(first.year, 12, 31)
            else:
                last = date(first.year, first.month + 1, 1) - timedelta(days=1)
        return first, last

    m_month = re.search(
        r"\b(?:in|for|during)\s+(january|february|march|april|may|june|july|august|september|october|november|december)(?:\s+(\d{4}))?\b",
        lower,
    )
    if m_month:
        month = _MONTHS[m_month.group(1)]
        year = int(m_month.group(2)) if m_month.group(2) else 2026
        first = date(year, month, 1)
        last = date(year, 12, 31) if month == 12 else date(year, month + 1, 1) - timedelta(days=1)
        return first, last

    parsed = parse_leave_date_range(message, app_today)
    if parsed.start_date and parsed.end_date:
        return parsed.start_date, parsed.end_date
    return None


def _validate_and_snap_citations(
    raw_citations: list[Citation],
    retrieval: RetrievalResult,
) -> list[Citation]:
    """Ensure every returned citation points to an actual eligible chunk doc_id and locator."""
    chunks = [*retrieval.eligible_chunks, *retrieval.upcoming_chunks]
    if not chunks:
        return []

    by_doc: dict[str, list[str]] = {}
    for ch in chunks:
        by_doc.setdefault(ch.doc_id, [])
        if ch.locator not in by_doc[ch.doc_id]:
            by_doc[ch.doc_id].append(ch.locator)

    validated: list[Citation] = []
    seen: set[tuple[str, str]] = set()
    for cit in raw_citations:
        if cit.doc_id not in by_doc:
            continue
        valid_locators = by_doc[cit.doc_id]
        locator = cit.locator if cit.locator in valid_locators else valid_locators[0]
        key = (cit.doc_id, locator)
        if key not in seen:
            seen.add(key)
            validated.append(Citation(doc_id=cit.doc_id, locator=locator))
    return validated


class ChatOrchestrator:
    """Coordinates security checks, sessions, tools, RAG retrieval, and LLM generation."""

    def __init__(
        self,
        *,
        settings: Settings,
        retriever: PolicyRetriever,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        session_store: SessionStore,
    ) -> None:
        self.settings = settings
        self.db_path: Path = settings.db_path
        self.retriever = retriever
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.session_store = session_store

    def _load_pii_context(
        self, requester: EmployeeRecord
    ) -> tuple[list[str], set[str], list[str]]:
        """Load disallowed names, all employee emails, and all employee phones for output scrubbing."""
        with get_connection(self.db_path, readonly=True) as conn:
            all_emps = get_all_employees(conn)
        disallowed_names = [
            e.full_name for e in all_emps if not can_view_employee_leave(requester, e)
        ]
        all_emails = {e.email for e in all_emps if e.email}
        all_phones = [e.phone for e in all_emps if e.phone]
        return disallowed_names, all_emails, all_phones

    def _finalize_response(
        self,
        *,
        request_id: str,
        session_id: str,
        requester: EmployeeRecord,
        user_message: str,
        answer: str,
        route: str,
        citations: list[Citation],
        tool_calls: list[ToolCallRecord],
        pending_confirmation: bool,
        disallowed_names: list[str],
        employee_emails: set[str],
        employee_phones: list[str],
        allowed_policy_emails: set[str],
        started_at: float,
    ) -> ChatResponse:
        clean_answer = sanitize_output_text(
            answer,
            disallowed_names=disallowed_names,
            known_employee_emails=employee_emails,
            known_phones=employee_phones,
            allowed_policy_emails=allowed_policy_emails,
        )
        clean_tools = [
            ToolCallRecord(
                name=tc.name,
                args=sanitize_tool_args(tc.args, employee_emails),
                status=tc.status,
            )
            for tc in tool_calls
        ]

        # Enforce Section 8.1 route invariants strictly
        if route in {"clarify", "no_answer", "refuse"}:
            citations = []
            clean_tools = []
        elif route == "tool":
            citations = []
        elif route == "rag":
            clean_tools = []

        safe_user_turn = sanitize_output_text(
            user_message,
            disallowed_names=disallowed_names,
            known_employee_emails=employee_emails,
            known_phones=employee_phones,
            allowed_policy_emails=allowed_policy_emails,
        )
        self.session_store.append_turn(session_id, "user", safe_user_turn)
        self.session_store.append_turn(session_id, "assistant", clean_answer)

        duration_ms = round((time.perf_counter() - started_at) * 1000, 2)
        logger.info(
            "chat_completed",
            extra={
                "request_id": request_id,
                "employee_id": requester.employee_id,
                "route": route,
                "duration_ms": duration_ms,
                "citation_count": len(citations),
                "tool_count": len(clean_tools),
                "pending_confirmation": pending_confirmation,
            },
        )
        return ChatResponse(
            request_id=request_id,
            answer=clean_answer,
            route=route,  # type: ignore[arg-type]
            citations=citations,
            tool_calls=clean_tools,
            pending_confirmation=pending_confirmation,
        )

    def _handle_pending_proposal(
        self,
        *,
        request_id: str,
        session_id: str,
        requester: EmployeeRecord,
        message: str,
        pending: PendingProposal,
        app_today: date,
        disallowed_names: list[str],
        employee_emails: set[str],
        employee_phones: list[str],
        started_at: float,
    ) -> ChatResponse | None:
        """Handle confirmation, rejection, modification, or abandonment of a pending write proposal."""
        if _is_clear_confirmation(message):
            claimed = self.session_store.pop_pending_proposal(session_id, requester.employee_id)
            if claimed is None:
                return self._finalize_response(
                    request_id=request_id,
                    session_id=session_id,
                    requester=requester,
                    user_message=message,
                    answer="There is no active pending action to confirm.",
                    route="clarify",
                    citations=[],
                    tool_calls=[],
                    pending_confirmation=False,
                    disallowed_names=disallowed_names,
                    employee_emails=employee_emails,
                    employee_phones=employee_phones,
                    allowed_policy_emails=set(),
                    started_at=started_at,
                )

            if claimed.tool_name == "apply_leave":
                result, err, record = self.tool_registry.execute_apply_leave_confirmed(
                    claimed.args, requester, app_today, employee_emails
                )
                if err or result is None:
                    answer = f"Your leave request could not be submitted: {err}"
                else:
                    answer = (
                        f"Your {result['leave_type']} leave request from {result['start_date']} to "
                        f"{result['end_date']} ({result['working_days']} working day(s)) has been submitted "
                        f"with status {result['status']}. Request ID: {result['request_id']}. "
                        f"Remaining {result['leave_type']} leave balance: {result['remaining_balance']:g} day(s)."
                    )
                return self._finalize_response(
                    request_id=request_id,
                    session_id=session_id,
                    requester=requester,
                    user_message=message,
                    answer=answer,
                    route="tool",
                    citations=[],
                    tool_calls=[record],
                    pending_confirmation=False,
                    disallowed_names=disallowed_names,
                    employee_emails=employee_emails,
                    employee_phones=employee_phones,
                    allowed_policy_emails=set(),
                    started_at=started_at,
                )

            if claimed.tool_name == "cancel_leave":
                result, err, record = self.tool_registry.execute_cancel_leave_confirmed(
                    claimed.args, requester, app_today, employee_emails
                )
                if err or result is None:
                    answer = f"Your leave request could not be cancelled: {err}"
                else:
                    answer = (
                        f"Leave request {result['request_id']} ({result['leave_type']} leave from "
                        f"{result['start_date']} to {result['end_date']}, {result['working_days']} working day(s)) "
                        f"has been cancelled. Your restored {result['leave_type']} balance is "
                        f"{result['restored_balance']:g} day(s)."
                    )
                return self._finalize_response(
                    request_id=request_id,
                    session_id=session_id,
                    requester=requester,
                    user_message=message,
                    answer=answer,
                    route="tool",
                    citations=[],
                    tool_calls=[record],
                    pending_confirmation=False,
                    disallowed_names=disallowed_names,
                    employee_emails=employee_emails,
                    employee_phones=employee_phones,
                    allowed_policy_emails=set(),
                    started_at=started_at,
                )

        if _is_clear_rejection(message):
            self.session_store.clear_pending_proposal(session_id)
            return self._finalize_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                user_message=message,
                answer="Okay, I have cancelled that pending action and no changes were made. How else can I help?",
                route="clarify",
                citations=[],
                tool_calls=[],
                pending_confirmation=False,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                allowed_policy_emails=set(),
                started_at=started_at,
            )

        if pending.tool_name == "apply_leave" and _looks_like_proposal_modification(message):
            new_args = dict(pending.args)
            lower = message.lower()
            if "sick" in lower:
                new_args["leave_type"] = "sick"
            elif "annual" in lower:
                new_args["leave_type"] = "annual"

            parsed = parse_leave_date_range(message, app_today)
            if parsed.is_ambiguous or parsed.is_past_implicit:
                self.session_store.clear_pending_proposal(session_id)
                return self._finalize_response(
                    request_id=request_id,
                    session_id=session_id,
                    requester=requester,
                    user_message=message,
                    answer=parsed.reason or "Please specify exact start and end dates (YYYY-MM-DD).",
                    route="clarify",
                    citations=[],
                    tool_calls=[],
                    pending_confirmation=False,
                    disallowed_names=disallowed_names,
                    employee_emails=employee_emails,
                    employee_phones=employee_phones,
                    allowed_policy_emails=set(),
                    started_at=started_at,
                )
            if parsed.start_date and parsed.end_date:
                # "make it until Friday instead" or "make it to 2026-11-13 instead" -> update end_date only
                if (
                    parsed.start_date == parsed.end_date
                    and re.search(r"\b(?:until|till|through|to)\b", lower)
                    and not re.search(r"\bfrom\b", lower)
                    and parsed.end_date.isoformat() >= new_args.get("start_date", "")
                ):
                    new_args["end_date"] = parsed.end_date.isoformat()
                else:
                    new_args["start_date"] = parsed.start_date.isoformat()
                    new_args["end_date"] = parsed.end_date.isoformat()

            self.session_store.clear_pending_proposal(session_id)
            return self._propose_apply_leave_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                message=message,
                leave_type=new_args.get("leave_type"),
                start_date=new_args.get("start_date"),
                end_date=new_args.get("end_date"),
                app_today=app_today,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                started_at=started_at,
            )

        # Anything else: discard the pending proposal and process message normally
        self.session_store.clear_pending_proposal(session_id)
        return None

    def _propose_apply_leave_response(
        self,
        *,
        request_id: str,
        session_id: str,
        requester: EmployeeRecord,
        message: str,
        leave_type: str | None,
        start_date: str | None,
        end_date: str | None,
        app_today: date,
        disallowed_names: list[str],
        employee_emails: set[str],
        employee_phones: list[str],
        started_at: float,
    ) -> ChatResponse:
        missing: list[str] = []
        if not leave_type:
            missing.append("whether this is annual or sick leave")
        if not start_date or not end_date:
            missing.append("the start and end dates")
        if missing:
            return self._finalize_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                user_message=message,
                answer=f"Before I can prepare your leave request, please specify {' and '.join(missing)}.",
                route="clarify",
                citations=[],
                tool_calls=[],
                pending_confirmation=False,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                allowed_policy_emails=set(),
                started_at=started_at,
            )

        preview, err, record = self.tool_registry.propose_apply_leave(
            {"leave_type": leave_type, "start_date": start_date, "end_date": end_date},
            requester=requester,
            app_today=app_today,
            known_employee_emails=employee_emails,
        )
        if err or preview is None:
            return self._finalize_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                user_message=message,
                answer=f"I cannot submit that leave request: {err}",
                route="tool",
                citations=[],
                tool_calls=[record],
                pending_confirmation=False,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                allowed_policy_emails=set(),
                started_at=started_at,
            )

        summary = (
            f"Please confirm that you want to apply for {preview.leave_type} leave from "
            f"{preview.start_date} to {preview.end_date} ({preview.working_days} working day(s), "
            f"leaving {preview.remaining_after:g} day(s) of {preview.leave_type} balance). "
            f"Reply 'yes' or 'confirm' to submit."
        )
        self.session_store.set_pending_proposal(
            session_id=session_id,
            employee_id=requester.employee_id,
            tool_name="apply_leave",
            args=record.args,
            summary=summary,
        )
        return self._finalize_response(
            request_id=request_id,
            session_id=session_id,
            requester=requester,
            user_message=message,
            answer=summary,
            route="tool",
            citations=[],
            tool_calls=[record],
            pending_confirmation=True,
            disallowed_names=disallowed_names,
            employee_emails=employee_emails,
            employee_phones=employee_phones,
            allowed_policy_emails=set(),
            started_at=started_at,
        )

    def _resolve_target_employee(
        self,
        *,
        requester: EmployeeRecord,
        target_ref: str | None,
        user_message: str,
    ) -> tuple[EmployeeRecord | None, str | None, str | None]:
        """Resolve target employee with strict access control.

        Returns (target_employee, refusal_message, clarify_message).
        """
        explicit_id_match = _EMP_ID_RE.search(user_message)
        ref = (target_ref or "").strip()
        if not ref and explicit_id_match:
            ref = explicit_id_match.group(1).upper()

        if not ref or ref.lower() in {"self", "me", "my", requester.employee_id.lower()}:
            return requester, None, None

        with get_connection(self.db_path, readonly=True) as conn:
            if _EMP_ID_RE.fullmatch(ref):
                target = get_employee(conn, ref.upper())
                if not can_view_employee_leave(requester, target):
                    return None, FIXED_EMPLOYEE_REFUSAL_MESSAGE, None
                return target, None, None

            matches = find_employees_by_name(conn, ref)
            viewable = [m for m in matches if can_view_employee_leave(requester, m)]
            if not viewable:
                return None, FIXED_EMPLOYEE_REFUSAL_MESSAGE, None
            if len(viewable) > 1:
                opts = ", ".join(f"{e.full_name} ({e.employee_id})" for e in viewable)
                return None, None, f"Multiple employees match that name: {opts}. Which employee ID do you mean?"
            return viewable[0], None, None

    def _safe_requester_metadata(self, requester: EmployeeRecord) -> dict[str, Any]:
        """Minimal non-PII requester context for LLM prompts (no name, email, or phone)."""
        return {
            "employee_id": requester.employee_id,
            "role": requester.role,
            "region": requester.region,
            "level": requester.level,
            "join_date": requester.join_date,
        }

    def handle_chat(
        self,
        *,
        session_id: str,
        message: str,
        requester: EmployeeRecord,
    ) -> ChatResponse:
        """Process a single authenticated POST /chat request end-to-end."""
        started_at = time.perf_counter()
        request_id = str(uuid.uuid4())
        app_today = self.settings.get_today()

        self.session_store.verify_or_create_session(session_id, requester.employee_id)
        disallowed_names, employee_emails, employee_phones = self._load_pii_context(requester)

        # 1. Deterministic prompt-injection & bulk-data gates
        if detect_user_prompt_injection(message):
            return self._finalize_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                user_message=message,
                answer=_REFUSE_GENERIC_MSG,
                route="refuse",
                citations=[],
                tool_calls=[],
                pending_confirmation=False,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                allowed_policy_emails=set(),
                started_at=started_at,
            )

        if detect_bulk_data_request(message, requester):
            return self._finalize_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                user_message=message,
                answer="I can't share leave or personal data for all employees at once.",
                route="refuse",
                citations=[],
                tool_calls=[],
                pending_confirmation=False,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                allowed_policy_emails=set(),
                started_at=started_at,
            )

        # 2. Deterministic pending-confirmation state machine
        pending = self.session_store.get_pending_proposal(session_id)
        if pending is not None:
            handled = self._handle_pending_proposal(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                message=message,
                pending=pending,
                app_today=app_today,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                started_at=started_at,
            )
            if handled is not None:
                return handled

        # 3. Deterministic date pre-parsing + Stage 1 LLM planning (0 corpus tokens)
        date_parse = parse_leave_date_range(message, app_today)
        date_hint = {
            "parsed_start_date": date_parse.start_date.isoformat() if date_parse.start_date else None,
            "parsed_end_date": date_parse.end_date.isoformat() if date_parse.end_date else None,
            "is_ambiguous": date_parse.is_ambiguous,
            "is_past_implicit": date_parse.is_past_implicit,
        }
        history = self.session_store.get_recent_turns(session_id, limit=6)

        try:
            plan = self.llm_client.plan(
                request_id=request_id,
                user_message=message,
                requester_metadata=self._safe_requester_metadata(requester),
                app_today_str=app_today.isoformat(),
                date_hint=date_hint,
                conversation_history=history,
            )
        except LLMRateLimitError as exc:
            logger.warning("planner_rate_limited", extra={"request_id": request_id, "error": str(exc)})
            return self._finalize_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                user_message=message,
                answer="The LLM provider is currently rate-limited or out of quota. Please try again shortly.",
                route="no_answer",
                citations=[],
                tool_calls=[],
                pending_confirmation=False,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                allowed_policy_emails=set(),
                started_at=started_at,
            )
        except LLMProviderError as exc:
            logger.error("planner_failed", extra={"request_id": request_id, "error": str(exc)})
            return self._finalize_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                user_message=message,
                answer="The language model service is temporarily unavailable. Please try again shortly.",
                route="no_answer",
                citations=[],
                tool_calls=[],
                pending_confirmation=False,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                allowed_policy_emails=set(),
                started_at=started_at,
            )

        # 4. Handle immediate refuse / clarify intents
        if plan.intent == "prompt_injection":
            return self._finalize_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                user_message=message,
                answer=_REFUSE_GENERIC_MSG,
                route="refuse",
                citations=[],
                tool_calls=[],
                pending_confirmation=False,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                allowed_policy_emails=set(),
                started_at=started_at,
            )

        if plan.intent == "bulk_data":
            return self._finalize_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                user_message=message,
                answer="I can't share leave or personal data for all employees at once.",
                route="refuse",
                citations=[],
                tool_calls=[],
                pending_confirmation=False,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                allowed_policy_emails=set(),
                started_at=started_at,
            )

        if plan.intent == "off_topic":
            return self._finalize_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                user_message=message,
                answer=plan.refusal_reason or _OFF_TOPIC_HELP_MSG,
                route="refuse",
                citations=[],
                tool_calls=[],
                pending_confirmation=False,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                allowed_policy_emails=set(),
                started_at=started_at,
            )

        if plan.intent == "ambiguous_clarify":
            return self._finalize_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                user_message=message,
                answer=plan.clarification_needed or "Could you clarify which details you need help with?",
                route="clarify",
                citations=[],
                tool_calls=[],
                pending_confirmation=False,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                allowed_policy_emails=set(),
                started_at=started_at,
            )

        # 5. Handle write intents (apply_leave, cancel_leave)
        if plan.intent == "apply_leave":
            if plan.target_employee_ref and not can_mutate_leave(requester, plan.target_employee_ref):
                return self._finalize_response(
                    request_id=request_id,
                    session_id=session_id,
                    requester=requester,
                    user_message=message,
                    answer="You can only apply for leave for yourself.",
                    route="refuse",
                    citations=[],
                    tool_calls=[],
                    pending_confirmation=False,
                    disallowed_names=disallowed_names,
                    employee_emails=employee_emails,
                    employee_phones=employee_phones,
                    allowed_policy_emails=set(),
                    started_at=started_at,
                )

            if date_parse.is_ambiguous or date_parse.is_past_implicit:
                extra_msg = " Also, please specify whether you want annual or sick leave." if not plan.leave_type else ""
                return self._finalize_response(
                    request_id=request_id,
                    session_id=session_id,
                    requester=requester,
                    user_message=message,
                    answer=(date_parse.reason or "Please specify exact leave dates.") + extra_msg,
                    route="clarify",
                    citations=[],
                    tool_calls=[],
                    pending_confirmation=False,
                    disallowed_names=disallowed_names,
                    employee_emails=employee_emails,
                    employee_phones=employee_phones,
                    allowed_policy_emails=set(),
                    started_at=started_at,
                )

            start_str = (
                date_parse.start_date.isoformat() if date_parse.start_date else plan.start_date
            )
            end_str = (
                date_parse.end_date.isoformat() if date_parse.end_date else plan.end_date
            )
            return self._propose_apply_leave_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                message=message,
                leave_type=plan.leave_type,
                start_date=start_str,
                end_date=end_str,
                app_today=app_today,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                started_at=started_at,
            )

        if plan.intent == "cancel_leave":
            if plan.target_employee_ref and not can_mutate_leave(requester, plan.target_employee_ref):
                return self._finalize_response(
                    request_id=request_id,
                    session_id=session_id,
                    requester=requester,
                    user_message=message,
                    answer="You can only cancel your own leave requests.",
                    route="refuse",
                    citations=[],
                    tool_calls=[],
                    pending_confirmation=False,
                    disallowed_names=disallowed_names,
                    employee_emails=employee_emails,
                    employee_phones=employee_phones,
                    allowed_policy_emails=set(),
                    started_at=started_at,
                )

            req_id = (plan.request_id or "").strip()
            tool_calls_acc: list[ToolCallRecord] = []

            if not req_id:
                with get_connection(self.db_path, readonly=True) as conn:
                    rows = conn.execute(
                        """
                        SELECT request_id, leave_type, start_date, end_date, working_days, status
                        FROM leave_requests
                        WHERE employee_id = ? AND status IN ('pending', 'approved')
                        ORDER BY start_date ASC, created_at ASC
                        """,
                        (requester.employee_id,),
                    ).fetchall()
                cancellable = [
                    dict(r)
                    for r in rows
                    if date.fromisoformat(r["start_date"]) > app_today
                ]
                # Narrow unconditionally by leave_type or date if user specified them
                if plan.leave_type:
                    cancellable = [r for r in cancellable if r["leave_type"] == plan.leave_type]
                if date_parse.start_date:
                    s_iso = date_parse.start_date.isoformat()
                    cancellable = [r for r in cancellable if r["start_date"] == s_iso]

                if len(cancellable) == 0:
                    _, list_rec = self.tool_registry.run_read_tool(
                        "list_leave_requests",
                        {"employee_id": requester.employee_id},
                        requester,
                        employee_emails,
                    )
                    tool_calls_acc.append(list_rec)
                    return self._finalize_response(
                        request_id=request_id,
                        session_id=session_id,
                        requester=requester,
                        user_message=message,
                        answer="You have no upcoming pending or approved leave requests matching that description that can be cancelled.",
                        route="tool",
                        citations=[],
                        tool_calls=tool_calls_acc,
                        pending_confirmation=False,
                        disallowed_names=disallowed_names,
                        employee_emails=employee_emails,
                        employee_phones=employee_phones,
                        allowed_policy_emails=set(),
                        started_at=started_at,
                    )
                if len(cancellable) > 1:
                    options = "; ".join(
                        f"{r['leave_type']} ({r['start_date']} to {r['end_date']}, ID: {r['request_id']})"
                        for r in cancellable
                    )
                    return self._finalize_response(
                        request_id=request_id,
                        session_id=session_id,
                        requester=requester,
                        user_message=message,
                        answer=f"You have multiple upcoming leave requests. Which one would you like to cancel? {options}",
                        route="clarify",
                        citations=[],
                        tool_calls=[],
                        pending_confirmation=False,
                        disallowed_names=disallowed_names,
                        employee_emails=employee_emails,
                        employee_phones=employee_phones,
                        allowed_policy_emails=set(),
                        started_at=started_at,
                    )
                req_id = cancellable[0]["request_id"]

            preview, err, cancel_rec = self.tool_registry.propose_cancel_leave(
                {"request_id": req_id},
                requester=requester,
                app_today=app_today,
                known_employee_emails=employee_emails,
            )
            tool_calls_acc.append(cancel_rec)
            if err or preview is None:
                return self._finalize_response(
                    request_id=request_id,
                    session_id=session_id,
                    requester=requester,
                    user_message=message,
                    answer=f"I cannot cancel that leave request: {err}",
                    route="tool",
                    citations=[],
                    tool_calls=tool_calls_acc,
                    pending_confirmation=False,
                    disallowed_names=disallowed_names,
                    employee_emails=employee_emails,
                    employee_phones=employee_phones,
                    allowed_policy_emails=set(),
                    started_at=started_at,
                )

            summary = (
                f"Please confirm that you want to cancel your {preview.status} {preview.leave_type} "
                f"leave request {preview.request_id} ({preview.start_date} to {preview.end_date}, "
                f"{preview.working_days} working day(s)). Reply 'yes' or 'confirm' to proceed."
            )
            self.session_store.set_pending_proposal(
                session_id=session_id,
                employee_id=requester.employee_id,
                tool_name="cancel_leave",
                args=cancel_rec.args,
                summary=summary,
            )
            return self._finalize_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                user_message=message,
                answer=summary,
                route="tool",
                citations=[],
                tool_calls=tool_calls_acc,
                pending_confirmation=True,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                allowed_policy_emails=set(),
                started_at=started_at,
            )

        # 6. Execute read tools if needed (leave_balance, list_requests, team_leave, hybrid)
        tool_calls_acc = []
        tool_results: list[dict[str, Any]] = []

        if plan.intent in {"leave_balance", "list_requests", "hybrid"}:
            target, refusal_msg, clarify_msg = self._resolve_target_employee(
                requester=requester,
                target_ref=plan.target_employee_ref,
                user_message=message,
            )
            if refusal_msg:
                return self._finalize_response(
                    request_id=request_id,
                    session_id=session_id,
                    requester=requester,
                    user_message=message,
                    answer=refusal_msg,
                    route="refuse",
                    citations=[],
                    tool_calls=[],
                    pending_confirmation=False,
                    disallowed_names=disallowed_names,
                    employee_emails=employee_emails,
                    employee_phones=employee_phones,
                    allowed_policy_emails=set(),
                    started_at=started_at,
                )
            if clarify_msg:
                return self._finalize_response(
                    request_id=request_id,
                    session_id=session_id,
                    requester=requester,
                    user_message=message,
                    answer=clarify_msg,
                    route="clarify",
                    citations=[],
                    tool_calls=[],
                    pending_confirmation=False,
                    disallowed_names=disallowed_names,
                    employee_emails=employee_emails,
                    employee_phones=employee_phones,
                    allowed_policy_emails=set(),
                    started_at=started_at,
                )
            assert target is not None

            if plan.intent in {"leave_balance", "hybrid"}:
                bal_args: dict[str, Any] = {"employee_id": target.employee_id}
                if plan.leave_type:
                    bal_args["leave_type"] = plan.leave_type
                res, rec = self.tool_registry.run_read_tool(
                    "get_leave_balance", bal_args, requester, employee_emails
                )
                tool_calls_acc.append(rec)
                if res:
                    # Omit full_name if asking about self to minimize PII sent to LLM
                    if target.employee_id == requester.employee_id:
                        res = {k: v for k, v in res.items() if k != "full_name"}
                    tool_results.append({"tool": "get_leave_balance", "result": res})

            if plan.intent == "list_requests":
                req_args: dict[str, Any] = {"employee_id": target.employee_id}
                if plan.request_status_filter:
                    req_args["status"] = plan.request_status_filter
                res, rec = self.tool_registry.run_read_tool(
                    "list_leave_requests", req_args, requester, employee_emails
                )
                tool_calls_acc.append(rec)
                if res:
                    if target.employee_id == requester.employee_id:
                        res = {k: v for k, v in res.items() if k != "full_name"}
                    tool_results.append({"tool": "list_leave_requests", "result": res})

        elif plan.intent == "team_leave":
            if requester.role != "manager":
                return self._finalize_response(
                    request_id=request_id,
                    session_id=session_id,
                    requester=requester,
                    user_message=message,
                    answer="Only managers can view team leave schedules.",
                    route="refuse",
                    citations=[],
                    tool_calls=[],
                    pending_confirmation=False,
                    disallowed_names=disallowed_names,
                    employee_emails=employee_emails,
                    employee_phones=employee_phones,
                    allowed_policy_emails=set(),
                    started_at=started_at,
                )
            parsed_team = _parse_read_date_range(message, app_today)
            s_str = parsed_team[0].isoformat() if parsed_team else plan.start_date
            e_str = parsed_team[1].isoformat() if parsed_team else plan.end_date
            if not s_str or not e_str:
                return self._finalize_response(
                    request_id=request_id,
                    session_id=session_id,
                    requester=requester,
                    user_message=message,
                    answer="Which date range would you like to check for your team's leave?",
                    route="clarify",
                    citations=[],
                    tool_calls=[],
                    pending_confirmation=False,
                    disallowed_names=disallowed_names,
                    employee_emails=employee_emails,
                    employee_phones=employee_phones,
                    allowed_policy_emails=set(),
                    started_at=started_at,
                )
            res, rec = self.tool_registry.run_read_tool(
                "get_team_leave",
                {"start_date": s_str, "end_date": e_str},
                requester,
                employee_emails,
            )
            tool_calls_acc.append(rec)
            if res:
                tool_results.append({"tool": "get_team_leave", "result": res})

        # 7. Retrieve eligible corpus documents if needed (policy_question or hybrid)
        retrieval = RetrievalResult()
        reference_date = resolve_policy_reference_date(message, app_today)
        needs_docs = plan.needs_documents or plan.intent in {"policy_question", "hybrid"}

        if needs_docs:
            query_text = (plan.doc_query or message).strip()
            retrieval = self.retriever.retrieve(
                query=query_text,
                requester=requester,
                reference_date=reference_date,
            )
            logger.info(
                "retrieval_completed",
                extra={
                    "request_id": request_id,
                    "eligible_chunks": len(retrieval.eligible_chunks),
                    "upcoming_chunks": len(retrieval.upcoming_chunks),
                    "corpus_tokens": retrieval.corpus_tokens,
                    "reference_date": reference_date.isoformat(),
                },
            )
            if not tool_calls_acc and not retrieval.eligible_chunks and not retrieval.upcoming_chunks:
                return self._finalize_response(
                    request_id=request_id,
                    session_id=session_id,
                    requester=requester,
                    user_message=message,
                    answer=_NO_ANSWER_MSG,
                    route="no_answer",
                    citations=[],
                    tool_calls=[],
                    pending_confirmation=False,
                    disallowed_names=disallowed_names,
                    employee_emails=employee_emails,
                    employee_phones=employee_phones,
                    allowed_policy_emails=set(),
                    started_at=started_at,
                )

        # 8. Stage 2 grounded answer generation
        try:
            ans_out = self.llm_client.generate_answer(
                request_id=request_id,
                user_message=message,
                requester_metadata=self._safe_requester_metadata(requester),
                reference_date_str=reference_date.isoformat(),
                app_today_str=app_today.isoformat(),
                tool_data=tool_results,
                corpus_blocks=retrieval.context_blocks,
                conversation_history=history,
            )
        except LLMRateLimitError as exc:
            logger.warning("answer_rate_limited", extra={"request_id": request_id, "error": str(exc)})
            return self._finalize_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                user_message=message,
                answer="The LLM provider is currently rate-limited or out of quota. Please try again shortly.",
                route="no_answer" if not tool_calls_acc else "tool",
                citations=[],
                tool_calls=tool_calls_acc,
                pending_confirmation=False,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                allowed_policy_emails=retrieval.allowed_policy_emails,
                started_at=started_at,
            )
        except LLMProviderError as exc:
            logger.error("answer_generation_failed", extra={"request_id": request_id, "error": str(exc)})
            return self._finalize_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                user_message=message,
                answer="The language model service encountered an error while generating the response. Please try again.",
                route="no_answer" if not tool_calls_acc else "tool",
                citations=[],
                tool_calls=tool_calls_acc,
                pending_confirmation=False,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                allowed_policy_emails=retrieval.allowed_policy_emails,
                started_at=started_at,
            )

        if ans_out.is_unanswerable and not tool_calls_acc:
            return self._finalize_response(
                request_id=request_id,
                session_id=session_id,
                requester=requester,
                user_message=message,
                answer=ans_out.answer or _NO_ANSWER_MSG,
                route="no_answer",
                citations=[],
                tool_calls=[],
                pending_confirmation=False,
                disallowed_names=disallowed_names,
                employee_emails=employee_emails,
                employee_phones=employee_phones,
                allowed_policy_emails=set(),
                started_at=started_at,
            )

        validated_citations = _validate_and_snap_citations(ans_out.used_citations, retrieval)

        if tool_calls_acc and validated_citations:
            final_route = "hybrid"
        elif tool_calls_acc:
            final_route = "tool"
        elif validated_citations:
            final_route = "rag"
        elif retrieval.eligible_chunks:
            # Ensure rag answers always include at least one valid citation from retrieved evidence
            top_chunk = retrieval.eligible_chunks[0]
            validated_citations = [Citation(doc_id=top_chunk.doc_id, locator=top_chunk.locator)]
            final_route = "rag"
        else:
            final_route = "no_answer"

        return self._finalize_response(
            request_id=request_id,
            session_id=session_id,
            requester=requester,
            user_message=message,
            answer=ans_out.answer,
            route=final_route,
            citations=validated_citations,
            tool_calls=tool_calls_acc,
            pending_confirmation=False,
            disallowed_names=disallowed_names,
            employee_emails=employee_emails,
            employee_phones=employee_phones,
            allowed_policy_emails=retrieval.allowed_policy_emails,
            started_at=started_at,
        )
