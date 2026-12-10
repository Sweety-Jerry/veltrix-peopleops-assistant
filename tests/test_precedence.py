"""Tests for Section 5 policy eligibility, precedence, conflicts, and upcoming changes."""

from __future__ import annotations

from datetime import date

from app.retrieval.precedence import (
    is_document_eligible,
    precedence_key,
    rank_chunks_by_precedence,
    would_win_on_effective_date,
)
from app.schemas import DocumentChunk, EmployeeRecord, ManifestEntry


def _make_emp(region: str = "IN", role: str = "employee") -> EmployeeRecord:
    return EmployeeRecord(
        employee_id="E9001",
        full_name="Test User",
        email="t@veltrix.example",
        phone="+91 90000 00000",
        region=region,
        join_date="2023-01-01",
        level="L3",
        role=role,  # type: ignore[arg-type]
        manager_id=None,
    )


def _make_chunk(
    doc_id: str,
    doc_type: str,
    regions: list[str],
    eff: str,
    access: str = "all",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"{doc_id}::1",
        doc_id=doc_id,
        title=doc_id,
        doc_type=doc_type,  # type: ignore[arg-type]
        regions=regions,
        effective_date=date.fromisoformat(eff),
        access_level=access,  # type: ignore[arg-type]
        locator="Section 1",
        text="Policy rule text",
        token_count=4,
    )


def test_eligibility_checks_role_region_and_effective_date() -> None:
    ref = date(2026, 9, 15)
    assert is_document_eligible(
        access_level="all",
        regions=["GLOBAL"],
        effective_date=date(2026, 4, 1),
        requester_role="employee",
        requester_region="IN",
        reference_date=ref,
    )
    assert not is_document_eligible(
        access_level="managers",
        regions=["GLOBAL"],
        effective_date=date(2026, 1, 1),
        requester_role="employee",
        requester_region="IN",
        reference_date=ref,
    )
    assert not is_document_eligible(
        access_level="all",
        regions=["DE"],
        effective_date=date(2025, 1, 1),
        requester_role="hr",
        requester_region="IN",
        reference_date=ref,
    )
    assert not is_document_eligible(
        access_level="all",
        regions=["GLOBAL"],
        effective_date=date(2027, 1, 1),
        requester_role="hr",
        requester_region="IN",
        reference_date=ref,
    )


def test_authority_outranks_newer_faq_and_wiki() -> None:
    # Policy (2026-04-01) outranks FAQ (2026-05-01) on Authority even though FAQ is newer
    v2 = _make_chunk("V2", "policy", ["GLOBAL"], "2026-04-01")
    faq = _make_chunk("FAQ", "faq", ["GLOBAL"], "2026-05-01")
    wiki = _make_chunk("WIKI", "wiki", ["IN"], "2026-06-01")

    ranked = rank_chunks_by_precedence([faq, wiki, v2], _make_emp("IN"))
    assert ranked[0].doc_id == "V2"


def test_scope_outranks_newer_global_policy() -> None:
    # Regional addendum (2025-01-01) outranks Global policy (2026-04-01) on Scope
    v2 = _make_chunk("V2", "policy", ["GLOBAL"], "2026-04-01")
    de_add = _make_chunk("ADD-DE", "addendum", ["DE"], "2025-01-01")
    ranked = rank_chunks_by_precedence([v2, de_add], _make_emp("DE"))
    assert [c.doc_id for c in ranked] == ["ADD-DE", "V2"]


def test_recency_breaks_tie_when_authority_and_scope_equal() -> None:
    v1 = _make_chunk("V1", "policy", ["GLOBAL"], "2025-01-01")
    v2 = _make_chunk("V2", "policy", ["GLOBAL"], "2026-04-01")
    ranked = rank_chunks_by_precedence([v1, v2], _make_emp("US"))
    assert [c.doc_id for c in ranked] == ["V2", "V1"]


def test_equal_precedence_ties_keep_equal_precedence_keys() -> None:
    doc_a = _make_chunk("POL-A", "policy", ["GLOBAL"], "2026-04-01")
    doc_b = _make_chunk("POL-B", "memo", ["GLOBAL"], "2026-04-01")
    assert precedence_key(doc_a.doc_type, doc_a.regions, doc_a.effective_date, "IN") == precedence_key(
        doc_b.doc_type, doc_b.regions, doc_b.effective_date, "IN"
    )


def test_upcoming_change_worked_example_india_vs_germany() -> None:
    # Section 5.2 worked example:
    # V3 (GLOBAL, 2027-01-01) would win for India (vs V2 GLOBAL),
    # but would NOT win for Germany if Germany addendum (DE, 2025-06-01) covers the rule.
    v2 = _make_chunk("V2", "policy", ["GLOBAL"], "2026-04-01")
    de_add = _make_chunk("ADD-DE", "addendum", ["DE"], "2025-06-01")
    v3 = ManifestEntry(
        doc_id="V3",
        file="v3.docx",
        title="V3",
        doc_type="policy",
        regions=["GLOBAL"],
        effective_date=date(2027, 1, 1),
        access_level="all",
    )

    assert would_win_on_effective_date(v3, [v2], "IN") is True
    assert would_win_on_effective_date(v3, [de_add, v2], "DE") is False
