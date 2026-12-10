"""Document extractors for PDF (with automatic OCR), DOCX, HTML, and Markdown."""

from __future__ import annotations

import io
import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pymupdf
from bs4 import BeautifulSoup, Tag
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph
from PIL import Image

logger = logging.getLogger(__name__)

BlockKind = Literal["heading", "paragraph", "table"]

_FOOTER_RE = re.compile(r"^(?:Veltrix Systems\s*\|\s*[^|]+\|.*|Page\s+\d+(?:\s+of\s+\d+)?)$", re.I)
_NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+)?\.\s+\S")

_rapidocr_engine = None


@dataclass
class ExtractedBlock:
    """A structural unit (heading, paragraph, or markdown table) extracted from a document."""

    kind: BlockKind
    text: str
    page_number: int | None = None
    heading: str | None = None
    is_ocr: bool = False


@dataclass
class ExtractedDocument:
    """Structured extraction result for a single corpus file."""

    blocks: list[ExtractedBlock] = field(default_factory=list)
    has_headings: bool = False
    has_ocr: bool = False


def _format_markdown_table(rows: list[list[str]]) -> str:
    """Convert a 2D table of strings into a clean Markdown table."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cleaned = [re.sub(r"\s+", " ", (cell or "").replace("|", "/")).strip() for cell in row]
        if any(cleaned):
            cleaned_rows.append(cleaned)
    if not cleaned_rows:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = padded[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in range(col_count)) + " |",
    ]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _run_ocr_on_image(image_bytes: bytes) -> str:
    """Run OCR using Tesseract if available on PATH, else RapidOCR (ONNX CPU)."""
    global _rapidocr_engine

    if shutil.which("tesseract"):
        try:
            import pytesseract

            with Image.open(io.BytesIO(image_bytes)) as img:
                text = pytesseract.image_to_string(img)
                if text and sum(c.isalnum() for c in text) >= 10:
                    return text
        except Exception as exc:
            logger.warning("tesseract_ocr_failed", extra={"error": type(exc).__name__})

    try:
        from rapidocr_onnxruntime import RapidOCR

        if _rapidocr_engine is None:
            _rapidocr_engine = RapidOCR()
        result, _ = _rapidocr_engine(image_bytes)
        if not result:
            return ""
        # RapidOCR returns list of [box, text, confidence]
        lines = [item[1] for item in result if len(item) >= 2 and item[1]]
        return "\n".join(lines)
    except Exception as exc:
        logger.warning("rapidocr_failed", extra={"error": type(exc).__name__})
        return ""


def _bbox_overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    """Return True if bounding box a significantly overlaps bounding box b."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter_area = (ix1 - ix0) * (iy1 - iy0)
    a_area = max((ax1 - ax0) * (ay1 - ay0), 1.0)
    return (inter_area / a_area) > 0.35


def _extract_pdf(path: Path) -> ExtractedDocument:
    """Extract text, tables, headings, and OCR pages from a PDF file."""
    blocks: list[ExtractedBlock] = []
    has_headings = False
    has_ocr = False

    with pymupdf.open(str(path)) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            raw_text = page.get_text("text") or ""
            alnum_count = sum(1 for ch in raw_text if ch.isalnum())

            if alnum_count < 30:
                # Scanned page with no usable text layer -> automatic OCR
                pix = page.get_pixmap(dpi=250)
                ocr_text = _run_ocr_on_image(pix.tobytes("png"))
                has_ocr = True
                paragraphs = [p.strip() for p in re.split(r"\n\s*\n", ocr_text) if p.strip()]
                if not paragraphs and ocr_text.strip():
                    paragraphs = [ocr_text.strip()]
                for para in paragraphs:
                    cleaned = re.sub(r"[ \t]+", " ", para).strip()
                    if cleaned:
                        blocks.append(
                            ExtractedBlock(
                                kind="paragraph",
                                text=cleaned,
                                page_number=page_num,
                                heading=None,
                                is_ocr=True,
                            )
                        )
                continue

            # Normal text-layer PDF: detect tables and text blocks in vertical order
            table_entries: list[tuple[float, tuple[float, float, float, float], str]] = []
            try:
                tabs = page.find_tables()
                for tab in tabs.tables:
                    rows = tab.extract() or []
                    md_table = _format_markdown_table(
                        [[str(c or "") for c in r] for r in rows]
                    )
                    if md_table:
                        bbox = tuple(float(v) for v in tab.bbox)
                        table_entries.append((bbox[1], bbox, md_table))
            except Exception as exc:
                logger.debug("pdf_table_detect_fallback", extra={"error": type(exc).__name__})

            table_bboxes = [bbox for _, bbox, _ in table_entries]
            page_height = float(page.rect.height or 800.0)
            page_dict = page.get_text("dict")

            # Compute median span font size to identify headings reliably
            font_sizes: list[float] = []
            for blk in page_dict.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                for line in blk.get("lines", []):
                    for span in line.get("spans", []):
                        txt = (span.get("text") or "").strip()
                        if txt and not _FOOTER_RE.match(txt):
                            font_sizes.append(float(span.get("size", 10.0)))
            sorted_sizes = sorted(font_sizes)
            body_size = sorted_sizes[len(sorted_sizes) // 2] if sorted_sizes else 10.5

            page_items: list[tuple[float, BlockKind, str]] = []
            for y0, _, md_table in table_entries:
                page_items.append((y0, "table", md_table))

            for blk in page_dict.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                bbox = tuple(float(v) for v in blk.get("bbox", (0, 0, 0, 0)))
                if any(_bbox_overlaps(bbox, tb) for tb in table_bboxes):
                    continue

                lines_text: list[str] = []
                max_span_size = 0.0
                all_bold = True
                for line in blk.get("lines", []):
                    spans = line.get("spans", [])
                    line_str = "".join(s.get("text") or "" for s in spans).strip()
                    if not line_str:
                        continue
                    if _FOOTER_RE.match(line_str) or bbox[1] > page_height * 0.93:
                        continue
                    lines_text.append(line_str)
                    for s in spans:
                        stxt = (s.get("text") or "").strip()
                        if stxt:
                            max_span_size = max(max_span_size, float(s.get("size", 0.0)))
                            flags = int(s.get("flags", 0))
                            font_name = str(s.get("font", "")).lower()
                            is_bold = bool(flags & 16) or "bold" in font_name
                            if not is_bold:
                                all_bold = False

                text_joined = " ".join(lines_text).strip()
                if not text_joined or _FOOTER_RE.match(text_joined):
                    continue

                is_heading = False
                if len(text_joined) <= 120:
                    if max_span_size >= body_size + 1.5 and (all_bold or _NUMBERED_HEADING_RE.match(text_joined)):
                        is_heading = True
                    elif all_bold and _NUMBERED_HEADING_RE.match(text_joined):
                        is_heading = True

                # Avoid treating document main title on page 1 as a section heading if numbered headings follow,
                # but keep it if it's larger than body so preamble has a locator.
                kind: BlockKind = "heading" if is_heading else "paragraph"
                if is_heading and _NUMBERED_HEADING_RE.match(text_joined):
                    has_headings = True
                elif is_heading and max_span_size < body_size + 5.0:
                    has_headings = True

                page_items.append((bbox[1], kind, text_joined))

            page_items.sort(key=lambda item: item[0])
            for _, kind, text_val in page_items:
                blocks.append(
                    ExtractedBlock(
                        kind=kind,
                        text=text_val,
                        page_number=page_num,
                    )
                )

    return ExtractedDocument(blocks=blocks, has_headings=has_headings, has_ocr=has_ocr)


def _extract_docx(path: Path) -> ExtractedDocument:
    """Extract paragraphs and tables in document order from a DOCX file."""
    doc = DocxDocument(str(path))
    blocks: list[ExtractedBlock] = []
    has_headings = False

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = DocxParagraph(child, doc)
            text = re.sub(r"\s+", " ", para.text or "").strip()
            if not text:
                continue
            style_name = (para.style.name if para.style else "") or ""
            style_lower = style_name.lower()
            if style_lower.startswith("heading"):
                has_headings = True
                blocks.append(ExtractedBlock(kind="heading", text=text))
            elif style_lower == "title":
                blocks.append(ExtractedBlock(kind="heading", text=text))
            elif "list" in style_lower:
                blocks.append(ExtractedBlock(kind="paragraph", text=f"- {text}"))
            else:
                blocks.append(ExtractedBlock(kind="paragraph", text=text))
        elif isinstance(child, CT_Tbl):
            tbl = DocxTable(child, doc)
            rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
            md_table = _format_markdown_table(rows)
            if md_table:
                blocks.append(ExtractedBlock(kind="table", text=md_table))

    return ExtractedDocument(blocks=blocks, has_headings=has_headings, has_ocr=False)


def _extract_html(path: Path) -> ExtractedDocument:
    """Extract headings, paragraphs, lists, and tables from HTML while removing boilerplate."""
    html = path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "lxml")

    for tag_name in ("script", "style", "nav", "footer", "head"):
        for tag in soup.find_all(tag_name):
            tag.decompose()

    root = soup.body if soup.body else soup
    blocks: list[ExtractedBlock] = []
    has_headings = False

    def _walk(node: Tag) -> None:
        nonlocal has_headings
        for child in node.children:
            if not isinstance(child, Tag):
                continue
            name = child.name.lower()
            if name in {"h1", "h2", "h3", "h4", "h5"}:
                txt = child.get_text(" ", strip=True)
                if txt:
                    if name in {"h2", "h3", "h4", "h5"}:
                        has_headings = True
                    blocks.append(ExtractedBlock(kind="heading", text=txt))
            elif name == "table":
                rows: list[list[str]] = []
                for tr in child.find_all("tr"):
                    cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                    if cells:
                        rows.append(cells)
                md_table = _format_markdown_table(rows)
                if md_table:
                    blocks.append(ExtractedBlock(kind="table", text=md_table))
            elif name in {"ul", "ol"}:
                items = [li.get_text(" ", strip=True) for li in child.find_all("li", recursive=False)]
                if items:
                    list_text = "\n".join(f"- {it}" for it in items if it)
                    if list_text:
                        blocks.append(ExtractedBlock(kind="paragraph", text=list_text))
            elif name == "p":
                txt = child.get_text(" ", strip=True)
                if txt:
                    blocks.append(ExtractedBlock(kind="paragraph", text=txt))
            else:
                _walk(child)

    _walk(root)
    return ExtractedDocument(blocks=blocks, has_headings=has_headings, has_ocr=False)


def _extract_markdown(path: Path) -> ExtractedDocument:
    """Extract headings, paragraphs, lists, and tables from a Markdown file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks: list[ExtractedBlock] = []
    has_headings = False
    para_buf: list[str] = []
    table_buf: list[str] = []

    def _flush_para() -> None:
        if para_buf:
            text = "\n".join(para_buf).strip()
            if text:
                blocks.append(ExtractedBlock(kind="paragraph", text=text))
            para_buf.clear()

    def _flush_table() -> None:
        if table_buf:
            text = "\n".join(table_buf).strip()
            if text:
                blocks.append(ExtractedBlock(kind="table", text=text))
            table_buf.clear()

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            _flush_para()
            _flush_table()
            level = len(stripped) - len(stripped.lstrip("#"))
            heading_text = stripped.lstrip("#").strip()
            if heading_text:
                if level >= 2:
                    has_headings = True
                blocks.append(ExtractedBlock(kind="heading", text=heading_text))
        elif stripped.startswith("|") and "|" in stripped[1:]:
            _flush_para()
            table_buf.append(stripped)
        elif not stripped:
            _flush_para()
            _flush_table()
        else:
            _flush_table()
            para_buf.append(stripped)

    _flush_para()
    _flush_table()
    return ExtractedDocument(blocks=blocks, has_headings=has_headings, has_ocr=False)


def extract_document(path: Path) -> ExtractedDocument:
    """Dispatch document extraction based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf(path)
    if suffix == ".docx":
        return _extract_docx(path)
    if suffix in {".html", ".htm"}:
        return _extract_html(path)
    if suffix in {".md", ".markdown", ".txt"}:
        return _extract_markdown(path)
    raise ValueError(f"Unsupported document format: {path.suffix}")
