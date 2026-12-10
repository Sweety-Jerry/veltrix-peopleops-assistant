"""Tests for automatic document ingestion, OCR, tables, metadata, and cache invalidation."""

from __future__ import annotations

import json

from app.config import Settings
from app.database import get_connection
from app.ingestion.pipeline import run_ingestion
from tests.conftest import DeterministicTestEmbedder


def test_extracts_all_supported_formats_and_scanned_ocr(test_settings: Settings) -> None:
    store, manifest = run_ingestion(test_settings, embedder=DeterministicTestEmbedder())
    assert len(manifest) == 30
    assert len(store.chunks) > 50

    # Verify scanned PDF memo was OCR'd automatically
    memo_chunks = [c for c in store.chunks if c.doc_id == "MEMO-HYBRID-2026"]
    assert memo_chunks
    assert all(c.is_ocr for c in memo_chunks)
    assert all(c.locator == "p. 1" for c in memo_chunks)
    memo_text = " ".join(c.text.lower() for c in memo_chunks)
    assert "3 days per week" in memo_text
    assert "bengaluru" in memo_text
    assert "austin" in memo_text


def test_preserves_tables_headings_and_metadata(test_settings: Settings) -> None:
    store, _ = run_ingestion(test_settings, embedder=DeterministicTestEmbedder())

    accrual_chunks = [c for c in store.chunks if c.doc_id == "TBL-LEAVE-ACCRUAL"]
    assert accrual_chunks
    accrual_text = "\n".join(c.text for c in accrual_chunks)
    assert "1.75" in accrual_text
    assert "2.0" in accrual_text

    # DOCX table preservation
    de_hol_chunks = [c for c in store.chunks if c.doc_id == "CAL-HOL-DE-2026"]
    assert de_hol_chunks
    assert any("Karfreitag" in c.text for c in de_hol_chunks)
    assert all(c.regions == ["DE"] for c in de_hol_chunks)

    # HTML table & FAQ headings
    faq_chunks = [c for c in store.chunks if c.doc_id == "FAQ-LEAVE"]
    assert faq_chunks
    assert any(c.doc_type == "faq" for c in faq_chunks)
    assert any("?" in c.locator or "leave" in c.locator.lower() for c in faq_chunks)

    # Markdown extraction
    learn_chunks = [c for c in store.chunks if c.doc_id == "POL-LEARNING"]
    assert learn_chunks
    assert any("1. Learning budget" in c.locator for c in learn_chunks)


def test_extracts_public_holidays_excluding_india_restricted(test_settings: Settings) -> None:
    run_ingestion(test_settings, embedder=DeterministicTestEmbedder())
    with get_connection(test_settings.db_path, readonly=True) as conn:
        in_2026 = conn.execute(
            "SELECT holiday_date, holiday_name FROM public_holidays WHERE doc_id = 'CAL-HOL-IN-2026'"
        ).fetchall()
        us_2026 = conn.execute(
            "SELECT holiday_date FROM public_holidays WHERE doc_id = 'CAL-HOL-US-2026'"
        ).fetchall()
        de_2026 = conn.execute(
            "SELECT holiday_date FROM public_holidays WHERE doc_id = 'CAL-HOL-DE-2026'"
        ).fetchall()

    in_dates = {r["holiday_date"] for r in in_2026}
    assert len(in_dates) == 12
    assert "2026-11-09" in in_dates  # Deepavali
    assert "2026-03-04" not in in_dates  # Holi is restricted holiday, not office closure
    assert len(us_2026) == 10
    assert len(de_2026) == 12


def test_cache_invalidates_when_corpus_or_manifest_changes(test_settings: Settings) -> None:
    embedder = DeterministicTestEmbedder()
    store1, _ = run_ingestion(test_settings, embedder=embedder)
    assert any("₹60,000" in c.text for c in store1.chunks if c.doc_id == "POL-LEARNING")

    # Modify a markdown policy file on disk without changing code
    md_path = test_settings.corpus_dir / "learning_and_development_policy.md"
    md_path.write_text(md_path.read_text(encoding="utf-8").replace("₹60,000", "₹95,000"), encoding="utf-8")

    store2, _ = run_ingestion(test_settings, embedder=embedder)
    assert any("₹95,000" in c.text for c in store2.chunks if c.doc_id == "POL-LEARNING")

    # Modify manifest metadata
    manifest_raw = json.loads(test_settings.manifest_path.read_text(encoding="utf-8"))
    for entry in manifest_raw:
        if entry["doc_id"] == "POL-LEARNING":
            entry["effective_date"] = "2026-06-01"
    test_settings.manifest_path.write_text(json.dumps(manifest_raw), encoding="utf-8")

    store3, _ = run_ingestion(test_settings, embedder=embedder)
    assert all(
        c.effective_date.isoformat() == "2026-06-01"
        for c in store3.chunks
        if c.doc_id == "POL-LEARNING"
    )
