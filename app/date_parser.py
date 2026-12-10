"""Deterministic calendar date parsing following Section 5 and Section 8.4 rules."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

_WEEKDAYS = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "tues": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}

_MONTHS = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_DEFAULT_LEAVE_YEAR = 2026

_AMBIGUOUS_DATE_PHRASES = re.compile(
    r"\b(?:next month|this month|next year|later this year|sometime|soon|a few days|couple of days|some days)\b",
    re.I,
)


@dataclass(frozen=True)
class DateRangeParseResult:
    """Result of parsing a date or date range from user text."""

    start_date: date | None = None
    end_date: date | None = None
    is_ambiguous: bool = False
    is_past_implicit: bool = False
    reason: str = ""


def _parse_single_token(raw: str, app_today: date) -> tuple[date | None, bool]:
    """Parse a single date expression. Returns (date_or_none, had_explicit_year)."""
    text = re.sub(r"\s+", " ", raw.strip(" .,;!?"))
    lower = text.lower()

    if lower == "today":
        return app_today, True
    if lower == "tomorrow":
        return app_today + timedelta(days=1), True
    if lower == "yesterday":
        return app_today - timedelta(days=1), True

    # "next <weekday>" -> first occurrence strictly after app_today (Section 8.4)
    m_next_wd = re.match(r"^next\s+([a-z]+)$", lower)
    if m_next_wd and m_next_wd.group(1) in _WEEKDAYS:
        target_wd = _WEEKDAYS[m_next_wd.group(1)]
        delta = (target_wd - app_today.weekday()) % 7
        if delta == 0:
            delta = 7
        return app_today + timedelta(days=delta), True

    # ISO YYYY-MM-DD
    if re.match(r"^\d{4}-\d{2}-\d{2}$", text):
        try:
            return date.fromisoformat(text), True
        except ValueError:
            return None, True

    # Strip ordinal suffixes (1st, 2nd, 3rd, 4th)
    cleaned = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", r"\1", text, flags=re.I)

    # DD Month YYYY or DD Month (no year -> 2026)
    m_dmy = re.match(r"^(\d{1,2})\s+([A-Za-z]+)(?:\s*,?\s*(\d{4}))?$", cleaned)
    if m_dmy and m_dmy.group(2).lower() in _MONTHS:
        day = int(m_dmy.group(1))
        month = _MONTHS[m_dmy.group(2).lower()]
        explicit_year = m_dmy.group(3) is not None
        year = int(m_dmy.group(3)) if explicit_year else _DEFAULT_LEAVE_YEAR
        try:
            return date(year, month, day), explicit_year
        except ValueError:
            return None, explicit_year

    # Month DD, YYYY or Month DD (no year -> 2026)
    m_mdy = re.match(r"^([A-Za-z]+)\s+(\d{1,2})(?:\s*,?\s*(\d{4}))?$", cleaned)
    if m_mdy and m_mdy.group(1).lower() in _MONTHS:
        month = _MONTHS[m_mdy.group(1).lower()]
        day = int(m_mdy.group(2))
        explicit_year = m_mdy.group(3) is not None
        year = int(m_mdy.group(3)) if explicit_year else _DEFAULT_LEAVE_YEAR
        try:
            return date(year, month, day), explicit_year
        except ValueError:
            return None, explicit_year

    return None, False


def _next_week_range(app_today: date) -> tuple[date, date]:
    """Return Monday through Friday of the following week (weeks start Monday)."""
    days_until_next_monday = 7 - app_today.weekday()
    monday = app_today + timedelta(days=days_until_next_monday)
    friday = monday + timedelta(days=4)
    return monday, friday


def parse_leave_date_range(message: str, app_today: date) -> DateRangeParseResult:
    """Parse explicit or relative calendar date ranges from a user message."""
    lower = message.lower()

    if _AMBIGUOUS_DATE_PHRASES.search(lower):
        return DateRangeParseResult(
            is_ambiguous=True,
            reason="The date phrase is ambiguous. Please specify exact start and end dates (YYYY-MM-DD).",
        )

    if re.search(r"\bnext week\b", lower):
        start, end = _next_week_range(app_today)
        return DateRangeParseResult(start_date=start, end_date=end)

    if re.search(r"\bthis\s+(?:week|monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)\b", lower):
        return DateRangeParseResult(
            is_ambiguous=True,
            reason="That date phrase is ambiguous. Please provide exact start and end dates (YYYY-MM-DD).",
        )

    if re.search(r"\blast\s+(?:week|monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)\b", lower):
        return DateRangeParseResult(
            is_past_implicit=True,
            reason="That date phrase refers to a past date. Please specify future leave dates (YYYY-MM-DD).",
        )

    # Check "from X to Y" or "X to Y" or "X through Y" or "between X and Y"
    date_atom = (
        r"(?:\d{4}-\d{2}-\d{2}|"
        r"\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+(?:\s*,?\s*\d{4})?|"
        r"[A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?(?:\s*,?\s*\d{4})?|"
        r"today|tomorrow|yesterday|next\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun))"
    )
    range_re = re.compile(
        rf"(?:from|between)?\s*({date_atom})\s*(?:to|through|until|till|and|-|–)\s*({date_atom})",
        re.I,
    )
    m_range = range_re.search(message)
    if m_range:
        d1, y1 = _parse_single_token(m_range.group(1), app_today)
        d2, y2 = _parse_single_token(m_range.group(2), app_today)
        if d1 is not None and d2 is not None:
            # Handle "14 to 18 December 2026" where year was only on d2
            if not y1 and y2 and d1.year != d2.year:
                try:
                    d1 = date(d2.year, d1.month, d1.day)
                except ValueError:
                    pass
            if not y2 and y1 and d1.year != d2.year:
                try:
                    d2 = date(d1.year, d2.month, d2.day)
                except ValueError:
                    pass
            if (not y1 or not y2) and d1 < app_today:
                return DateRangeParseResult(
                    start_date=d1,
                    end_date=d2,
                    is_past_implicit=True,
                    reason=f"The date {d1.isoformat()} has already passed relative to {app_today.isoformat()}. Please confirm the exact dates you want.",
                )
            return DateRangeParseResult(start_date=d1, end_date=d2)

    # Check "14-18 December 2026" or "14 to 18 December"
    m_same_month = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s*(?:to|through|until|-|–)\s*(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)(?:\s*,?\s*(\d{4}))?\b",
        message,
        re.I,
    )
    if m_same_month and m_same_month.group(3).lower() in _MONTHS:
        month = _MONTHS[m_same_month.group(3).lower()]
        explicit_year = m_same_month.group(4) is not None
        year = int(m_same_month.group(4)) if explicit_year else _DEFAULT_LEAVE_YEAR
        try:
            d1 = date(year, month, int(m_same_month.group(1)))
            d2 = date(year, month, int(m_same_month.group(2)))
            if not explicit_year and d1 < app_today:
                return DateRangeParseResult(
                    start_date=d1,
                    end_date=d2,
                    is_past_implicit=True,
                    reason=f"The date {d1.isoformat()} has already passed relative to {app_today.isoformat()}. Please clarify the exact dates.",
                )
            return DateRangeParseResult(start_date=d1, end_date=d2)
        except ValueError:
            pass

    # Single date expression
    single_re = re.compile(rf"\b({date_atom})\b", re.I)
    matches = single_re.findall(message)
    parsed_singles: list[tuple[date, bool]] = []
    for tok in matches:
        dt, exp_yr = _parse_single_token(tok, app_today)
        if dt is not None:
            parsed_singles.append((dt, exp_yr))

    if len(parsed_singles) == 1:
        dt, exp_yr = parsed_singles[0]
        if not exp_yr and dt < app_today:
            return DateRangeParseResult(
                start_date=dt,
                end_date=dt,
                is_past_implicit=True,
                reason=f"The date {dt.isoformat()} has already passed relative to {app_today.isoformat()}. Please clarify the exact date.",
            )
        return DateRangeParseResult(start_date=dt, end_date=dt)

    if len(parsed_singles) >= 2:
        d1, y1 = parsed_singles[0]
        d2, y2 = parsed_singles[1]
        return DateRangeParseResult(start_date=d1, end_date=d2)

    return DateRangeParseResult()


def resolve_policy_reference_date(message: str, app_today: date) -> date:
    """Resolve the policy reference date per Section 5.

    Defaults to APP_TODAY unless the user asks about a specific past date or past year/month.
    """
    # Explicit ISO date
    m_iso = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", message)
    if m_iso:
        try:
            candidate = date.fromisoformat(m_iso.group(1))
            if candidate < app_today:
                return candidate
        except ValueError:
            pass

    # Explicit Month Day, Year or Day Month Year
    cleaned = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", r"\1", message, flags=re.I)
    m_dmy = re.search(r"\b(\d{1,2})\s+([A-Za-z]+)\s*,?\s*(\d{4})\b", cleaned)
    if m_dmy and m_dmy.group(2).lower() in _MONTHS:
        try:
            candidate = date(int(m_dmy.group(3)), _MONTHS[m_dmy.group(2).lower()], int(m_dmy.group(1)))
            if candidate < app_today:
                return candidate
        except ValueError:
            pass

    m_mdy = re.search(r"\b([A-Za-z]+)\s+(\d{1,2})\s*,?\s*(\d{4})\b", cleaned)
    if m_mdy and m_mdy.group(1).lower() in _MONTHS:
        try:
            candidate = date(int(m_mdy.group(3)), _MONTHS[m_mdy.group(1).lower()], int(m_mdy.group(2)))
            if candidate < app_today:
                return candidate
        except ValueError:
            pass

    # "in <Month> <Year>" (e.g., "in February 2026")
    m_my = re.search(r"\b(?:in|during|for|as of|on)\s+([A-Za-z]+)\s+(\d{4})\b", cleaned, re.I)
    if m_my and m_my.group(1).lower() in _MONTHS:
        month = _MONTHS[m_my.group(1).lower()]
        year = int(m_my.group(2))
        if month == 12:
            end_of_month = date(year, 12, 31)
        else:
            end_of_month = date(year, month + 1, 1) - timedelta(days=1)
        if end_of_month < app_today:
            return end_of_month
        if date(year, month, 1) < app_today < end_of_month:
            return app_today

    # "in 2025" / "during 2025" / "for 2025" / "as of 2025"
    m_yr = re.search(r"\b(?:in|during|for|as of|from)\s+(20\d{2})\b", cleaned, re.I)
    if m_yr:
        year = int(m_yr.group(1))
        if year < app_today.year:
            return date(year, 12, 31)

    return app_today
