"""Policy eligibility, authority/scope/recency precedence, and upcoming-change rules (Section 5)."""

from __future__ import annotations

from datetime import date

from app.schemas import DocType, DocumentChunk, EmployeeRecord, ManifestEntry
from app.security import can_access_document

# Authority hierarchy from Section 5.1:
# policy, addendum, memo, handbook, calendar outrank faq and wiki.
AUTHORITY_RANK: dict[DocType, int] = {
    "policy": 2,
    "addendum": 2,
    "memo": 2,
    "handbook": 2,
    "calendar": 2,
    "faq": 1,
    "wiki": 1,
}


def get_authority_rank(doc_type: DocType) -> int:
    """Return numeric authority rank (2 for authoritative docs, 1 for faq/wiki)."""
    return AUTHORITY_RANK.get(doc_type, 1)


def get_scope_rank(regions: list[str], requester_region: str) -> int:
    """Return 1 if document targets specific region(s) including requester, 0 for GLOBAL."""
    upper_regions = {r.upper() for r in regions}
    req = requester_region.upper()
    if req in upper_regions and "GLOBAL" not in upper_regions:
        return 1
    # If manifest lists specific regions (not GLOBAL), it is regional.
    if upper_regions and upper_regions != {"GLOBAL"}:
        return 1
    return 0


def precedence_key(
    doc_type: DocType,
    regions: list[str],
    effective_date: date,
    requester_region: str,
) -> tuple[int, int, int]:
    """Compute Section 5.1 precedence tuple: (authority, scope, recency)."""
    return (
        get_authority_rank(doc_type),
        get_scope_rank(regions, requester_region),
        effective_date.toordinal(),
    )


def is_document_eligible(
    *,
    access_level: str,
    regions: list[str],
    effective_date: date,
    requester_role: str,
    requester_region: str,
    reference_date: date,
) -> bool:
    """Check Section 5.1 eligibility: role access, region/GLOBAL match, and effective_date <= reference_date."""
    if not can_access_document(requester_role, access_level):
        return False
    upper_regions = {r.upper() for r in regions}
    if requester_region.upper() not in upper_regions and "GLOBAL" not in upper_regions:
        return False
    if effective_date > reference_date:
        return False
    return True


def is_document_upcoming_candidate(
    *,
    access_level: str,
    regions: list[str],
    effective_date: date,
    requester_role: str,
    requester_region: str,
    reference_date: date,
) -> bool:
    """Return True if document is readable by requester, matches region, and effective_date > reference_date."""
    if not can_access_document(requester_role, access_level):
        return False
    upper_regions = {r.upper() for r in regions}
    if requester_region.upper() not in upper_regions and "GLOBAL" not in upper_regions:
        return False
    return effective_date > reference_date


def rank_chunks_by_precedence(
    chunks: list[DocumentChunk],
    requester: EmployeeRecord,
) -> list[DocumentChunk]:
    """Order chunks by Section 5.1 precedence tuple descending, preserving relative order on ties."""
    return sorted(
        chunks,
        key=lambda c: precedence_key(c.doc_type, c.regions, c.effective_date, requester.region),
        reverse=True,
    )


def would_win_on_effective_date(
    future_doc: ManifestEntry | DocumentChunk,
    active_docs: list[ManifestEntry | DocumentChunk],
    requester_region: str,
) -> bool:
    """Check whether a future-effective document would win under Section 5.1 on its effective_date.

    If active_docs is empty, the future doc would win.
    Otherwise, compare (authority, scope, effective_date) of future_doc against the highest-precedence
    active document(s). If a regional active document outranks a GLOBAL future document on scope,
    the future document would NOT win for rules covered by that regional document.
    """
    if not active_docs:
        return True
    future_key = precedence_key(
        future_doc.doc_type,
        future_doc.regions,
        future_doc.effective_date,
        requester_region,
    )
    best_active_key = max(
        precedence_key(d.doc_type, d.regions, d.effective_date, requester_region)
        for d in active_docs
    )
    return future_key >= best_active_key


def describe_precedence(
    doc_type: DocType,
    regions: list[str],
    effective_date: date,
    requester_region: str,
) -> str:
    """Human-readable metadata tag used in LLM context blocks (contains no corpus text)."""
    auth = "authoritative" if get_authority_rank(doc_type) == 2 else "low-authority(faq/wiki)"
    scope = "regional" if get_scope_rank(regions, requester_region) == 1 else "global"
    return f"type={doc_type}({auth}), scope={scope}, effective={effective_date.isoformat()}"
