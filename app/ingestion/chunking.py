"""Section-aware and table-preserving chunking using tiktoken cl100k_base."""

from __future__ import annotations

import tiktoken

from app.ingestion.extractors import ExtractedDocument
from app.schemas import DocumentChunk, ManifestEntry

_ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken cl100k_base."""
    if not text:
        return 0
    return len(_ENCODING.encode(text))


def _split_large_table(table_text: str, max_tokens: int) -> list[str]:
    """Split a large Markdown table by rows while repeating the header in every chunk."""
    lines = [ln for ln in table_text.splitlines() if ln.strip()]
    if len(lines) <= 3 or count_tokens(table_text) <= max_tokens:
        return [table_text]

    header_lines = lines[:2]
    data_lines = lines[2:]
    header_block = "\n".join(header_lines)

    parts: list[str] = []
    current_rows: list[str] = []
    for row in data_lines:
        candidate = "\n".join([header_block, *current_rows, row])
        if current_rows and count_tokens(candidate) > max_tokens:
            parts.append("\n".join([header_block, *current_rows]))
            current_rows = [row]
        else:
            current_rows.append(row)

    if current_rows:
        parts.append("\n".join([header_block, *current_rows]))
    return parts


def _split_long_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split a single long paragraph by token window with overlap."""
    tokens = _ENCODING.encode(text)
    if len(tokens) <= max_tokens:
        return [text]

    step = max(1, max_tokens - max(0, overlap_tokens))
    parts: list[str] = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + max_tokens]
        parts.append(_ENCODING.decode(window).strip())
        if start + max_tokens >= len(tokens):
            break
    return [p for p in parts if p]


def chunk_document(
    entry: ManifestEntry,
    extracted: ExtractedDocument,
    chunk_size_tokens: int = 350,
    chunk_overlap_tokens: int = 50,
) -> list[DocumentChunk]:
    """Convert an ExtractedDocument into section-aware DocumentChunks with valid locators."""
    chunks: list[DocumentChunk] = []
    current_heading: str | None = None
    current_page: int = 1

    # Group blocks into section runs sharing a locator
    buffer_texts: list[str] = []
    buffer_locator: str = "p. 1" if not extracted.has_headings else entry.title
    buffer_page: int | None = 1 if extracted.blocks and extracted.blocks[0].page_number else None
    buffer_is_table = False
    buffer_is_ocr = extracted.has_ocr

    def _resolve_locator(heading: str | None, page: int | None) -> str:
        if extracted.has_headings and heading:
            return heading
        if page is not None:
            return f"p. {page}"
        return heading or entry.title

    def _flush() -> None:
        nonlocal buffer_texts, buffer_is_table
        if not buffer_texts:
            return
        combined = "\n\n".join(buffer_texts).strip()
        if not combined:
            buffer_texts = []
            buffer_is_table = False
            return

        for part in _split_long_text(combined, chunk_size_tokens, chunk_overlap_tokens):
            idx = len(chunks) + 1
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{entry.doc_id}::chunk-{idx}",
                    doc_id=entry.doc_id,
                    title=entry.title,
                    doc_type=entry.doc_type,
                    regions=list(entry.regions),
                    effective_date=entry.effective_date,
                    access_level=entry.access_level,
                    locator=buffer_locator,
                    page_number=buffer_page,
                    text=part,
                    token_count=count_tokens(part),
                    is_table=buffer_is_table,
                    has_headings=extracted.has_headings,
                    is_ocr=buffer_is_ocr,
                )
            )
        buffer_texts = []
        buffer_is_table = False

    for block in extracted.blocks:
        if block.page_number is not None:
            if not extracted.has_headings and block.page_number != current_page and buffer_texts:
                _flush()
            current_page = block.page_number

        if block.kind == "heading":
            if extracted.has_headings:
                if buffer_texts:
                    _flush()
                current_heading = block.text
                buffer_locator = _resolve_locator(current_heading, block.page_number or current_page)
                buffer_page = block.page_number or current_page
                # Include heading text at the start of its section buffer for retrieval context
                buffer_texts.append(f"## {block.text}")
            else:
                buffer_locator = _resolve_locator(None, block.page_number or current_page)
                buffer_page = block.page_number or current_page
                buffer_texts.append(block.text)
            continue

        if block.kind == "table":
            # Keep tables in dedicated chunk(s) with header repetition if huge
            table_parts = _split_large_table(block.text, chunk_size_tokens)
            for tpart in table_parts:
                candidate = "\n\n".join([*buffer_texts, tpart])
                if buffer_texts and count_tokens(candidate) > chunk_size_tokens:
                    _flush()
                    buffer_locator = _resolve_locator(current_heading, block.page_number or current_page)
                    buffer_page = block.page_number or current_page
                    if extracted.has_headings and current_heading:
                        buffer_texts.append(f"## {current_heading}")
                buffer_texts.append(tpart)
                buffer_is_table = True
                if count_tokens("\n\n".join(buffer_texts)) >= chunk_size_tokens * 0.85:
                    _flush()
                    buffer_locator = _resolve_locator(current_heading, block.page_number or current_page)
                    buffer_page = block.page_number or current_page
            continue

        # Paragraph block
        candidate = "\n\n".join([*buffer_texts, block.text])
        if buffer_texts and count_tokens(candidate) > chunk_size_tokens:
            _flush()
            buffer_locator = _resolve_locator(current_heading, block.page_number or current_page)
            buffer_page = block.page_number or current_page
            if extracted.has_headings and current_heading:
                buffer_texts.append(f"## {current_heading}")
        if not buffer_texts:
            buffer_locator = _resolve_locator(current_heading, block.page_number or current_page)
            buffer_page = block.page_number or current_page
        buffer_texts.append(block.text)

    _flush()
    return chunks
