"""Tests for hybrid retrieval, role/region/date filtering, and upcoming-change detection."""

from __future__ import annotations

from datetime import date

from app.config import Settings
from app.database import get_connection, get_employee
from app.ingestion.pipeline import run_ingestion
from app.retrieval.retriever import PolicyRetriever
from tests.conftest import DeterministicTestEmbedder


def _get_emp(settings: Settings, emp_id: str):
    with get_connection(settings.db_path, readonly=True) as conn:
        emp = get_employee(conn, emp_id)
        assert emp is not None
        return emp


def test_role_filtering_excludes_restricted_documents_before_llm(test_settings: Settings) -> None:
    store, _ = run_ingestion(test_settings, embedder=DeterministicTestEmbedder())
    retriever = PolicyRetriever(store, max_corpus_tokens=3000)

    emp = _get_emp(test_settings, "E2004")  # employee
    mgr = _get_emp(test_settings, "E2002")  # manager
    hr = _get_emp(test_settings, "E1001")  # hr

    ref = date(2026, 10, 15)

    res_emp = retriever.retrieve("What are the L4 salary compensation bands and PIP guidelines?", emp, ref)
    emp_doc_ids = {c.doc_id for c in [*res_emp.eligible_chunks, *res_emp.upcoming_chunks]}
    assert "HR-COMP-BANDS-2026" not in emp_doc_ids
    assert "HR-PIP-GUIDE" not in emp_doc_ids
    assert "HB-MANAGER" not in emp_doc_ids

    res_mgr_hr = retriever.retrieve("What are the L4 salary compensation bands?", mgr, ref)
    mgr_doc_ids = {c.doc_id for c in [*res_mgr_hr.eligible_chunks, *res_mgr_hr.upcoming_chunks]}
    assert "HR-COMP-BANDS-2026" not in mgr_doc_ids

    res_mgr = retriever.retrieve("People Manager Handbook approving leave 30% team", mgr, ref)
    assert "HB-MANAGER" in {c.doc_id for c in res_mgr.eligible_chunks}

    res_hr = retriever.retrieve("Annual base salary bands L4 India United States", hr, ref)
    assert "HR-COMP-BANDS-2026" in {c.doc_id for c in res_hr.eligible_chunks}


def test_region_and_date_filtering_and_ocr_memo_precedence(test_settings: Settings) -> None:
    store, _ = run_ingestion(test_settings, embedder=DeterministicTestEmbedder())
    retriever = PolicyRetriever(store, max_corpus_tokens=3000)

    in_emp = _get_emp(test_settings, "E2004")  # IN
    de_emp = _get_emp(test_settings, "E4004")  # DE

    # On 2026-10-15, IN gets MEMO-HYBRID-2026 (effective 2026-07-01, regions IN/US)
    res_in = retriever.retrieve("How many days per week can I work from home hybrid?", in_emp, date(2026, 10, 15))
    assert "MEMO-HYBRID-2026" in {c.doc_id for c in res_in.eligible_chunks}
    assert res_in.eligible_chunks[0].doc_id == "MEMO-HYBRID-2026"

    # DE does NOT get MEMO-HYBRID-2026; gets POL-REMOTE-WORK
    res_de = retriever.retrieve("How many days per week can I work from home hybrid?", de_emp, date(2026, 10, 15))
    de_docs = {c.doc_id for c in [*res_de.eligible_chunks, *res_de.upcoming_chunks]}
    assert "MEMO-HYBRID-2026" not in de_docs
    assert "POL-REMOTE-WORK" in de_docs

    # Historical 2025-08-01 query for IN: V1 eligible, V2 not eligible, MEMO-HYBRID-2026 not eligible
    res_2025 = retriever.retrieve("How many sick leave days per year?", in_emp, date(2025, 8, 1))
    doc_ids_2025 = {c.doc_id for c in res_2025.eligible_chunks}
    assert "POL-LEAVE-GLOBAL-V1" in doc_ids_2025
    assert "POL-LEAVE-GLOBAL-V2" not in doc_ids_2025


def test_upcoming_policy_detection(test_settings: Settings) -> None:
    store, _ = run_ingestion(test_settings, embedder=DeterministicTestEmbedder())
    retriever = PolicyRetriever(store, max_corpus_tokens=3000)

    in_emp = _get_emp(test_settings, "E2004")
    res = retriever.retrieve("annual leave accrual rates and wellbeing days 2027", in_emp, date(2026, 10, 15))
    upcoming_ids = {c.doc_id for c in res.upcoming_chunks}
    assert "POL-LEAVE-GLOBAL-V3" in upcoming_ids
    assert "POL-LEAVE-GLOBAL-V3" not in {c.doc_id for c in res.eligible_chunks}
