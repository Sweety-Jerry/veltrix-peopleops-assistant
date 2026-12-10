"""Tests for strict 3,000-token cl100k_base corpus context budget enforcement."""

from __future__ import annotations

import logging

from app.config import Settings
from app.llm.client import LLMClient
from app.retrieval.token_budget import (
    CorpusContextBlock,
    count_cl100k_tokens,
    enforce_corpus_token_budget,
)
from tests.conftest import InspectableMockLLMBackend


def test_exact_3000_token_boundary_allowed() -> None:
    # Construct a block whose rendered form is <= 3000 and verify exact limit behavior
    words = " ".join(["policy"] * 2900)
    block = CorpusContextBlock(doc_id="DOC-1", locator="Sec 1", content=words)
    tokens = count_cl100k_tokens(block.render())
    assert tokens <= 3000
    kept, rendered, final_count = enforce_corpus_token_budget([block], max_tokens=3000)
    assert len(kept) == 1
    assert final_count == tokens
    assert count_cl100k_tokens(rendered) <= 3000


def test_over_3000_tokens_trimmed_across_multiple_blocks() -> None:
    blocks = [
        CorpusContextBlock(doc_id=f"DOC-{i}", locator=f"Sec {i}", content=" ".join(["leave"] * 900))
        for i in range(6)
    ]
    kept, rendered, final_count = enforce_corpus_token_budget(blocks, max_tokens=3000)
    assert len(kept) < len(blocks)
    assert final_count <= 3000
    assert count_cl100k_tokens(rendered) <= 3000


def test_single_oversized_block_truncated_to_3000_tokens() -> None:
    huge = CorpusContextBlock(
        doc_id="DOC-HUGE",
        locator="p. 1",
        content=" ".join([f"rule{i}" for i in range(5000)]),
    )
    kept, rendered, final_count = enforce_corpus_token_budget([huge], max_tokens=3000)
    assert len(kept) == 1
    assert 2900 <= final_count <= 3000
    assert count_cl100k_tokens(rendered) <= 3000


def test_llm_client_enforces_budget_on_retry_and_logs_tokens(
    test_settings: Settings, caplog
) -> None:
    caplog.set_level(logging.INFO)
    backend = InspectableMockLLMBackend(force_malformed_once=True)
    client = LLMClient(test_settings, backend=backend)

    # Mix document_data and upcoming_policy_data totaling > 5,000 tokens
    blocks = [
        CorpusContextBlock(
            doc_id=f"DOC-{i}",
            locator="Section 1",
            content=" ".join(["annual"] * 800),
            is_upcoming=(i % 2 == 1),
        )
        for i in range(8)
    ]
    out = client.generate_answer(
        request_id="req-budget-1",
        user_message="What is the annual leave rule?",
        requester_metadata={"employee_id": "E2004", "role": "employee", "region": "IN"},
        reference_date_str="2026-10-15",
        app_today_str="2026-10-15",
        tool_data=[],
        corpus_blocks=blocks,
        conversation_history=[],
    )
    assert out.answer
    # Both initial attempt and retry captured
    assert len(backend.captured_payloads) == 2
    for payload in backend.captured_payloads:
        assert payload.corpus_tokens <= 3000
        assert count_cl100k_tokens(payload.corpus_text) <= 3000

    # Verify structured log recorded corpus_tokens
    llm_logs = [r for r in caplog.records if r.message == "llm_call"]
    assert llm_logs
    assert llm_logs[-1].corpus_tokens <= 3000
