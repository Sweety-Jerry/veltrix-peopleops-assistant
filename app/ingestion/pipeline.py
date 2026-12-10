"""Automatic document ingestion pipeline: extraction, OCR, chunking, holiday DB sync, and indexing."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

from app.config import Settings
from app.database import ensure_auxiliary_tables, get_connection, write_transaction
from app.ingestion.chunking import chunk_document
from app.ingestion.extractors import ExtractedDocument, extract_document
from app.ingestion.metadata import compute_corpus_fingerprint, load_manifest
from app.retrieval.embeddings import EmbeddingProvider, SentenceTransformerEmbedder
from app.retrieval.vector_store import HybridVectorStore
from app.schemas import DocumentChunk, ManifestEntry

logger = logging.getLogger(__name__)

_META_ROW_KEYS = frozenset(
    {"document id", "version", "effective date", "applies to", "owner", "classification", "field"}
)
_DATE_FORMATS = (
    "%d %B %Y",
    "%d %b %Y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%d.%m.%Y",
)


@dataclass(frozen=True)
class ExtractedHoliday:
    """A public holiday automatically parsed from a corpus calendar document."""

    doc_id: str
    region: str
    effective_date: str
    holiday_date: str
    holiday_name: str


def _parse_holiday_date(raw: str) -> date | None:
    cleaned = re.sub(r"\s+", " ", raw.strip())
    if not cleaned:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def extract_holidays_from_document(entry: ManifestEntry, extracted: ExtractedDocument) -> list[ExtractedHoliday]:
    """Automatically extract public/company holidays from a calendar document.

    Skips metadata tables and optional/restricted holiday sections (which are not office closures).
    """
    if entry.doc_type != "calendar":
        return []

    holidays: list[ExtractedHoliday] = []
    current_heading = ""

    for block in extracted.blocks:
        if block.kind == "heading":
            current_heading = block.text.lower()
            continue

        # Restricted / optional holidays are NOT office closures and do not reduce working days.
        if "restricted" in current_heading or "optional" in current_heading:
            continue

        if block.kind == "table":
            lines = [ln.strip() for ln in block.text.splitlines() if ln.strip()]
            data_rows: list[list[str]] = []
            for ln in lines:
                if not ln.startswith("|"):
                    continue
                cells = [c.strip() for c in ln.strip("|").split("|")]
                if all(set(c) <= {"-", ":"} or c == "" for c in cells):
                    continue
                data_rows.append(cells)

            if not data_rows:
                continue

            # Skip document metadata tables (Document ID, Effective date, etc.)
            first_col_values = {r[0].lower() for r in data_rows if r}
            header_joined = " ".join(c.lower() for c in data_rows[0])
            if (first_col_values & _META_ROW_KEYS) or (
                "document id" in header_joined and "effective date" in header_joined
            ):
                continue

            # Identify header row if present
            header_lower = [c.lower() for c in data_rows[0]]
            start_idx = 1 if ("date" in header_lower or "holiday" in header_lower) else 0
            if start_idx == 1 and any("restricted" in h for h in header_lower):
                continue

            for row in data_rows[start_idx:]:
                parsed_date: date | None = None
                date_col_idx = -1
                for idx, cell in enumerate(row):
                    dt = _parse_holiday_date(cell)
                    if dt is not None:
                        parsed_date = dt
                        date_col_idx = idx
                        break
                if parsed_date is None:
                    continue

                # Holiday name is the last non-empty column that isn't the date or weekday name
                name_candidates = [
                    c for i, c in enumerate(row) if i != date_col_idx and c
                ]
                holiday_name = name_candidates[-1] if name_candidates else "Public Holiday"
                for reg in entry.regions:
                    holidays.append(
                        ExtractedHoliday(
                            doc_id=entry.doc_id,
                            region=reg.upper(),
                            effective_date=entry.effective_date.isoformat(),
                            holiday_date=parsed_date.isoformat(),
                            holiday_name=holiday_name,
                        )
                    )

        elif block.kind == "paragraph":
            # Support bullet/line-based calendars if a modified corpus uses lists instead of tables
            for line in block.text.splitlines():
                stripped = line.lstrip("-* ").strip()
                m = re.match(r"^(\d{4}-\d{2}-\d{2}|\d{1,2}\s+[A-Za-z]+\s+\d{4})\s*[:\-–|]\s*(.+)$", stripped)
                if not m:
                    continue
                parsed_date = _parse_holiday_date(m.group(1))
                if parsed_date is None:
                    continue
                holiday_name = m.group(2).strip()
                for reg in entry.regions:
                    holidays.append(
                        ExtractedHoliday(
                            doc_id=entry.doc_id,
                            region=reg.upper(),
                            effective_date=entry.effective_date.isoformat(),
                            holiday_date=parsed_date.isoformat(),
                            holiday_name=holiday_name,
                        )
                    )

    return holidays


def _sync_holidays_to_db(db_path: Path, holidays: list[ExtractedHoliday], fingerprint: str) -> None:
    """Persist automatically extracted holidays and corpus fingerprint in SQLite."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with write_transaction(db_path) as conn:
        conn.execute("DELETE FROM public_holidays")
        conn.executemany(
            """
            INSERT INTO public_holidays (doc_id, region, effective_date, holiday_date, holiday_name)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (h.doc_id, h.region, h.effective_date, h.holiday_date, h.holiday_name)
                for h in holidays
            ],
        )
        conn.execute(
            """
            INSERT INTO corpus_state (id, fingerprint, updated_at)
            VALUES (1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET fingerprint = excluded.fingerprint, updated_at = excluded.updated_at
            """,
            (fingerprint, now_iso),
        )


def _db_needs_holiday_sync(db_path: Path, fingerprint: str) -> bool:
    with get_connection(db_path, readonly=False) as conn:
        row = conn.execute("SELECT fingerprint FROM corpus_state WHERE id = 1").fetchone()
        if row is None:
            return True
        return row["fingerprint"] != fingerprint


def _save_holidays_cache(cache_dir: Path, fingerprint: str, holidays: list[ExtractedHoliday]) -> None:
    target = cache_dir / fingerprint
    target.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "doc_id": h.doc_id,
            "region": h.region,
            "effective_date": h.effective_date,
            "holiday_date": h.holiday_date,
            "holiday_name": h.holiday_name,
        }
        for h in holidays
    ]
    import json

    (target / "holidays.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _load_holidays_cache(cache_dir: Path, fingerprint: str) -> list[ExtractedHoliday] | None:
    import json

    hol_file = cache_dir / fingerprint / "holidays.json"
    if not hol_file.exists():
        return None
    raw = json.loads(hol_file.read_text(encoding="utf-8"))
    return [ExtractedHoliday(**item) for item in raw]


def run_ingestion(
    settings: Settings,
    embedder: EmbeddingProvider | None = None,
) -> tuple[HybridVectorStore, list[ManifestEntry]]:
    """Run full ingestion (or load valid cached index) and sync extracted holidays to SQLite."""
    ensure_auxiliary_tables(settings.db_path)
    manifest = load_manifest(settings.manifest_path)

    fingerprint = compute_corpus_fingerprint(
        manifest_path=settings.manifest_path,
        corpus_dir=settings.corpus_dir,
        embedding_model=settings.embedding_model,
        chunk_size_tokens=settings.chunk_size_tokens,
        chunk_overlap_tokens=settings.chunk_overlap_tokens,
    )

    active_embedder = embedder or SentenceTransformerEmbedder(settings.embedding_model)

    cached_store = HybridVectorStore.load(settings.index_cache_dir, fingerprint, active_embedder)
    if cached_store is not None:
        if not _db_needs_holiday_sync(settings.db_path, fingerprint):
            logger.info(
                "ingestion_cache_hit",
                extra={"chunk_count": len(cached_store.chunks), "doc_count": len(manifest)},
            )
            return cached_store, manifest
        cached_holidays = _load_holidays_cache(settings.index_cache_dir, fingerprint)
        if cached_holidays is not None:
            _sync_holidays_to_db(settings.db_path, cached_holidays, fingerprint)
            logger.info(
                "ingestion_cache_hit_db_synced",
                extra={
                    "chunk_count": len(cached_store.chunks),
                    "doc_count": len(manifest),
                    "holiday_count": len(cached_holidays),
                },
            )
            return cached_store, manifest

    logger.info("ingestion_started", extra={"doc_count": len(manifest)})

    all_chunks: list[DocumentChunk] = []
    all_holidays: list[ExtractedHoliday] = []

    for entry in manifest:
        file_path = settings.corpus_dir / entry.file
        if not file_path.exists():
            raise FileNotFoundError(f"Corpus file missing for {entry.doc_id}: {file_path}")

        extracted = extract_document(file_path)
        doc_chunks = chunk_document(
            entry=entry,
            extracted=extracted,
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
        )
        all_chunks.extend(doc_chunks)

        if entry.doc_type == "calendar":
            doc_holidays = extract_holidays_from_document(entry, extracted)
            all_holidays.extend(doc_holidays)

        logger.info(
            "document_ingested",
            extra={
                "doc_id": entry.doc_id,
                "chunks": len(doc_chunks),
                "has_ocr": extracted.has_ocr,
                "has_headings": extracted.has_headings,
            },
        )

    _sync_holidays_to_db(settings.db_path, all_holidays, fingerprint)

    if cached_store is not None:
        store = cached_store
    else:
        store = HybridVectorStore.build(all_chunks, active_embedder)
        store.save(settings.index_cache_dir, fingerprint)
    _save_holidays_cache(settings.index_cache_dir, fingerprint, all_holidays)

    logger.info(
        "ingestion_completed",
        extra={
            "doc_count": len(manifest),
            "chunk_count": len(store.chunks),
            "holiday_count": len(all_holidays),
        },
    )
    return store, manifest
