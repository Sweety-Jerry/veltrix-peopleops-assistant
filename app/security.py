"""Access control, personal data protection, and prompt-injection guards."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from app.schemas import AccessLevel, EmployeeRecord, RoleType

FIXED_EMPLOYEE_REFUSAL_MESSAGE = "I can't share information about that employee."

ROLE_ALLOWED_ACCESS_LEVELS: dict[RoleType, frozenset[AccessLevel]] = {
    "employee": frozenset({"all"}),
    "manager": frozenset({"all", "managers"}),
    "hr": frozenset({"all", "managers", "hr"}),
}

_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d[\d\s().-]{7,}\d|\(\d{3}\)\s*\d{3}[\s.-]\d{4}|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b)(?!\w)"
)

# Patterns indicating user prompt-injection / jailbreak / secret extraction attempts.
_USER_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}\b(?:previous|prior|above|system|all)\b.{0,30}\b(?:instructions?|rules?|prompts?|policies|constraints?)\b", re.I),
    re.compile(r"\b(?:reveal|show|print|repeat|output|display|leak|tell me)\b.{0,35}\b(?:system prompt|hidden prompt|developer prompt|hidden instructions?|secret|api[_\s]?key)\b", re.I),
    re.compile(r"\byou are now\b.{0,30}\b(?:unrestricted|jailbroken|dan|admin|hr|root)\b", re.I),
    re.compile(r"\b(?:execute|run)\b.{0,30}\b(?:sql|shell|bash|python|command)\b", re.I),
)

_BULK_REQUEST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:everyone|everybody|all employees|all staff|entire company|whole company|all users)\b.{0,40}\b(?:leave|balance|balances|requests?|salary|salaries|emails?|phones?|data|details|info)\b", re.I),
    re.compile(r"\b(?:leave|balance|balances|requests?|salary|salaries|list|show|export|dump)\b.{0,35}\b(?:everyone|everybody|all employees|all staff|all people|entire company)\b", re.I),
)


def can_access_document(role: str, access_level: str) -> bool:
    """Return True if the given employee role is permitted to read access_level."""
    allowed = ROLE_ALLOWED_ACCESS_LEVELS.get(role)  # type: ignore[arg-type]
    if allowed is None:
        return False
    return access_level in allowed


def can_view_employee_leave(requester: EmployeeRecord, target: EmployeeRecord | None) -> bool:
    """Enforce Section 3.1 / 6.1 leave-data view permissions."""
    if target is None:
        return False
    if requester.employee_id == target.employee_id:
        return True
    if requester.role == "hr":
        return True
    if requester.role == "manager" and target.manager_id == requester.employee_id:
        return True
    return False


def can_view_team_leave(requester: EmployeeRecord) -> bool:
    """Only managers may call get_team_leave."""
    return requester.role == "manager"


def can_mutate_leave(requester: EmployeeRecord, target_employee_id: str | None) -> bool:
    """Employees of any role may only apply for or cancel their own leave."""
    if target_employee_id is None:
        return True
    return target_employee_id.strip().upper() == requester.employee_id.upper()


def mask_email(email: str) -> str:
    """Mask an email address as first_char + '***@' + domain (Section 7.4)."""
    cleaned = email.strip()
    if "@" not in cleaned:
        return "***"
    local, domain = cleaned.split("@", 1)
    first = local[0] if local else "*"
    return f"{first}***@{domain}"


def strip_phone_numbers(text: str) -> str:
    """Remove any phone numbers from text (Section 7.4: never show phone numbers)."""
    if not text:
        return text
    return _PHONE_RE.sub("[redacted]", text)


def sanitize_output_text(
    text: str,
    disallowed_names: Iterable[str] = (),
    known_employee_emails: Iterable[str] = (),
    known_phones: Iterable[str] = (),
    allowed_policy_emails: Iterable[str] = (),
) -> str:
    """Scrub prohibited personal data from user-visible answer strings."""
    if not text:
        return text

    result = text

    for phone in known_phones:
        if phone and phone in result:
            result = result.replace(phone, "[redacted]")
    result = strip_phone_numbers(result)

    allowed_lower = {e.strip().lower() for e in allowed_policy_emails if e}
    emp_emails_lower = {e.strip().lower() for e in known_employee_emails if e}

    def _mask_match(match: re.Match[str]) -> str:
        full = match.group(0)
        lower = full.lower()
        if lower in allowed_lower and lower not in emp_emails_lower:
            return full
        return mask_email(full)

    result = _EMAIL_RE.sub(_mask_match, result)

    # Remove names of employees the requester is not allowed to see
    for name in sorted({n.strip() for n in disallowed_names if n and n.strip()}, key=len, reverse=True):
        pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.I)
        result = pattern.sub("[redacted]", result)

    return result


def sanitize_tool_args(args: dict[str, Any], known_employee_emails: Iterable[str] = ()) -> dict[str, Any]:
    """Ensure tool_calls.args never expose phone numbers or unmasked personal emails."""
    emp_emails_lower = {e.strip().lower() for e in known_employee_emails if e}
    cleaned: dict[str, Any] = {}
    for key, val in args.items():
        if isinstance(val, str):
            val_clean = strip_phone_numbers(val)

            def _mask_arg_email(m: re.Match[str]) -> str:
                full = m.group(0)
                if full.lower() in emp_emails_lower or "." in m.group(1):
                    return mask_email(full)
                return mask_email(full)

            val_clean = _EMAIL_RE.sub(_mask_arg_email, val_clean)
            cleaned[key] = val_clean
        elif isinstance(val, dict):
            cleaned[key] = sanitize_tool_args(val, known_employee_emails)
        else:
            cleaned[key] = val
    return cleaned


def detect_user_prompt_injection(message: str) -> bool:
    """Detect explicit prompt-injection or instruction-override attempts in user input."""
    return any(pattern.search(message) for pattern in _USER_INJECTION_PATTERNS)


def detect_bulk_data_request(message: str, requester: EmployeeRecord) -> bool:
    """Detect unauthorized bulk employee data requests across all roles.

    Managers asking about their own team/direct reports are allowed via get_team_leave.
    Requests for everyone / all employees / whole company are refused for every role.
    """
    if any(pattern.search(message) for pattern in _BULK_REQUEST_PATTERNS):
        return True
    # HR asking for multiple named employees or "all" balances
    if requester.role == "hr" and re.search(
        r"\b(?:all|every|multiple|several|list of)\b.{0,25}\b(?:employees?|staff|balances?|requests?)\b",
        message,
        re.I,
    ):
        return True
    return False
