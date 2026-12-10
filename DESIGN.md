# Veltrix PeopleOps Assistant — System Design

## 1. Document Ingestion (Tables & Scanned Documents)
Ingestion runs automatically at startup via `run_ingestion` (`app/ingestion/pipeline.py`), keyed by a SHA-256 fingerprint of `manifest.json`, all corpus files, embedding model, and chunking settings (`compute_corpus_fingerprint` in `app/ingestion/metadata.py`). Whenever `./data` changes, stale indexes and holiday rows are automatically invalidated and rebuilt.

- **PDF & Scanned OCR (`_extract_pdf`, `app/ingestion/extractors.py`)**: Each page is inspected with `pymupdf`. If a page contains fewer than 30 alphanumeric characters (such as `MEMO-HYBRID-2026`, which has no text layer), it is rendered at 250 DPI and passed to `_run_ocr_on_image` (`pytesseract` when `tesseract` is installed, with `rapidocr-onnxruntime` CPU fallback). For text-layer PDFs, `page.find_tables()` extracts structured tables into Markdown format, while non-overlapping text blocks preserve reading order and detect headings via font size, bold flags, and numbering while stripping running footers.
- **DOCX, HTML, Markdown (`_extract_docx`, `_extract_html`, `_extract_markdown`)**: DOCX body elements (`CT_P` and `CT_Tbl`) are iterated in document order so paragraphs, headings, lists, and Markdown-formatted tables remain aligned. HTML removes `<nav>`, `<footer>`, `<script>`, and `<style>` before walking headings, lists, paragraphs, and tables.
- **Automatic Holiday Extraction (`extract_holidays_from_document`)**: Calendar documents (`doc_type == "calendar"`) are parsed for public/company holiday tables and stored in SQLite (`public_holidays`), automatically skipping metadata tables and `restricted`/`optional` holiday sections.

## 2. Chunking and Retrieval Design
`chunk_document` (`app/ingestion/chunking.py`) builds section-aware chunks bounded by `CHUNK_SIZE_TOKENS=350` (`cl100k_base`) with 50-token overlap. Markdown tables are kept intact or split at row boundaries with headers repeated (`_split_large_table`). Every chunk records a citation `locator`: the nearest section heading, or `p. <N>` when a document has no headings (e.g., scanned memos).

Retrieval uses **hybrid FAISS cosine + BM25** (`HybridVectorStore` in `app/retrieval/vector_store.py`) with `sentence-transformers/all-MiniLM-L6-v2` on CPU (`SentenceTransformerEmbedder` in `app/retrieval/embeddings.py`). Hybrid retrieval was chosen because pure dense embeddings struggle with exact policy identifiers, employee levels (`L4`, `L6`), dates (`31 March`), and statutory terms (`BUrlG`, `EntgFG`, `FMLA`), while BM25 alone misses semantic paraphrases. Per-document diversity (up to 3 chunks per `doc_id`, `top_k=12`) ensures competing policies are surfaced rather than collapsed onto one document. `enforce_corpus_token_budget` (`app/retrieval/token_budget.py`) enforces the strict 3,000-token `cl100k_base` ceiling inside `LLMClient.invoke_structured` (`app/llm/client.py`) on every LLM call and logs `corpus_tokens`.

## 3. Policy Eligibility and Precedence (Section 5)
`app/retrieval/precedence.py` and `app/date_parser.py` implement Section 5 deterministically:
1. **Reference date (`resolve_policy_reference_date`)**: Defaults to `APP_TODAY` (or system date), shifting backward only when the user asks about a specific past date/year.
2. **Eligibility (`is_document_eligible`)**: Enforced **before** vector/BM25 scoring in `HybridVectorStore.search_eligible`: checks role access level, `region` or `GLOBAL`, and `effective_date <= reference_date`.
3. **Precedence (`precedence_key`)**: Ranks eligible chunks by `(authority_rank, scope_rank, effective_date.toordinal())`, where `policy`/`addendum`/`memo`/`handbook`/`calendar` (`2`) outrank `faq`/`wiki` (`1`), regional scope (`1`) outranks `GLOBAL` (`0`), and newer `effective_date` breaks ties.
4. **Upcoming changes (`search_upcoming` + `would_win_on_effective_date`)**: Future-effective readable regional/global docs are included in `<upcoming_policy_data>` only when their precedence key on `effective_date` would beat or tie the active matching documents.
5. **Unresolved conflicts**: Equal-precedence documents are both passed with explicit precedence tags and the LLM is instructed to report both and cite both without picking one.

## 4. Access Control Enforcement
Access control is enforced in deterministic Python at every boundary, never delegated to the LLM:
- **Authentication & Sessions**: `chat` (`app/main.py`) resolves `X-Employee-Id` exclusively via `get_employee` (`app/database.py`), returning HTTP `401` if missing/unknown. `SessionStore.verify_or_create_session` (`app/sessions.py`) binds each `session_id` to its creator and raises `SessionOwnershipError` (HTTP `403`) on cross-employee access.
- **Document Access**: `can_access_document` (`app/security.py`) maps `employee -> {all}`, `manager -> {all, managers}`, `hr -> {all, managers, hr}`. `HybridVectorStore.search_eligible` and `search_upcoming` (`app/retrieval/vector_store.py`) filter out restricted documents prior to scoring so restricted text never enters an LLM call.
- **Leave Data Access**: `can_view_employee_leave`, `can_view_team_leave`, and `can_mutate_leave` (`app/security.py`) are enforced inside `tool_get_leave_balance`, `tool_list_leave_requests`, `tool_get_team_leave`, `validate_apply_leave`, and `validate_cancel_leave` (`app/tools/leave.py`), plus `_resolve_target_employee` (`app/orchestrator.py`). Unauthorized or non-existent employee lookups return the identical fixed message (`FIXED_EMPLOYEE_REFUSAL_MESSAGE`) to prevent enumeration.
- **Write Confirmation**: `ChatOrchestrator._handle_pending_proposal` and `SessionStore.pop_pending_proposal` enforce two-step confirmation atomically inside `write_transaction` (`BEGIN IMMEDIATE`).

## 5. Protecting Personal Data in Logs and Prompts
- **Logs (`StructuredJsonFormatter`, `scrub_sensitive_text`, `app/logging_config.py`)**: All logs are structured JSON using `employee_id` only; a formatter-level scrubber redacts emails, phone numbers, API keys, and sensitive field keys (`full_name`, `email`, `phone`, `prompt`, `raw_text`).
- **Prompts (`_safe_requester_metadata`, `app/orchestrator.py`)**: Only `employee_id`, `role`, `region`, `level`, and `join_date` are sent to the LLM. Requester `full_name`, `email`, and `phone` are omitted; `get_team_leave` sends only direct reports' `full_name` (needed for team schedules) and never `email` or `phone`.
- **Outputs (`sanitize_output_text`, `sanitize_tool_args`, `app/security.py`)**: Strips all phone numbers, masks employee emails (`r***@veltrix.example`), and redacts names of employees the requester is not permitted to see.

## 6. Failure Modes Found and Fixed
1. **Optional holidays vs. public holidays**: `CAL-HOL-IN-2026` includes a Restricted Holidays table and metadata table; naive parsing inflated holiday counts. Fixed by skipping `_META_ROW_KEYS` tables and `restricted`/`optional` sections (verified 0/26 mismatches against `veltrix.db`).
2. **Scanned PDF text extraction**: `MEMO-HYBRID-2026` returned empty text from PyMuPDF. Fixed with automatic `< 30` alnum-char page detection + 250 DPI OCR and `p. 1` fallback locators.
3. **FastAPI 422 vs. 400 & SQLite bind-mount locking**: Registered a `RequestValidationError` handler returning HTTP `400`, used `DELETE` journal mode with `BEGIN IMMEDIATE` for Docker bind-mount safety, and moved startup ingestion to a background thread so `/health` immediately serves `503` until ready.
4. **Windows CUDA PyTorch DLL load failure & offline `tiktoken` fetch**: Pinned CPU-only PyTorch in Docker and pre-cached `cl100k_base` + embedding weights during `docker build`.

## 7. Scaling to 10,000 Documents
**What breaks first**: (1) Startup sequential ingestion/OCR and full in-memory embedding matrix masking (`embeddings[allowed_indices]`) would push startup past 10 minutes and increase per-query memory/latency; (2) full-corpus `BM25Okapi` scoring followed by Python filtering scales linearly per query.  
**Fixes**: (1) Incremental per-document ingestion keyed by individual file SHA-256 in SQLite/Parquet with worker-pool parallelism for PDF/OCR; (2) persist chunks and metadata in SQLite FTS5 (BM25 with SQL `WHERE` pre-filtering on `access_level`, `region`, and `effective_date`) alongside a partitioned/metadata-indexed vector store (e.g., Qdrant or FAISS `IDSelectorBatch` over pre-filtered integer IDs); (3) add a cross-encoder reranker over top-30 candidates before enforcing the 3,000-token context budget.
