"""High-level retrieval service combining eligibility, precedence, upcoming changes, and token budget."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from app.retrieval.precedence import (
    describe_precedence,
    precedence_key,
    would_win_on_effective_date,
)
from app.retrieval.token_budget import CorpusContextBlock, enforce_corpus_token_budget
from app.retrieval.vector_store import HybridVectorStore, ScoredChunk
from app.schemas import DocumentChunk, EmployeeRecord


@dataclass
class RetrievalResult:
    """Verified eligible chunks, upcoming policy chunks, and budgeted context blocks."""

    eligible_chunks: list[DocumentChunk] = field(default_factory=list)
    upcoming_chunks: list[DocumentChunk] = field(default_factory=list)
    context_blocks: list[CorpusContextBlock] = field(default_factory=list)
    corpus_tokens: int = 0
    best_score: float = 0.0
    eligible_doc_count: int = 0
    allowed_policy_emails: set[str] = field(default_factory=set)


class PolicyRetriever:
    """Retrieves eligible, precedence-annotated chunks within the 3,000-token budget."""

    def __init__(self, store: HybridVectorStore, max_corpus_tokens: int = 3000) -> None:
        self.store = store
        self.max_corpus_tokens = max_corpus_tokens

    def retrieve(
        self,
        query: str,
        requester: EmployeeRecord,
        reference_date: date,
        top_k: int = 12,
    ) -> RetrievalResult:
        """Retrieve relevant eligible chunks and applicable upcoming changes."""
        scored_eligible = self.store.search_eligible(
            query=query,
            requester_role=requester.role,
            requester_region=requester.region,
            reference_date=reference_date,
            top_k=top_k,
        )

        if not scored_eligible:
            return RetrievalResult()

        best_score = max(item.score for item in scored_eligible)
        best_sem = max(item.semantic_score for item in scored_eligible)
        best_bm25 = max(item.bm25_score for item in scored_eligible)

        # Filter out noise when nothing in the eligible corpus actually matches the query
        if best_sem < 0.18 and best_bm25 < 0.8:
            return RetrievalResult(best_score=best_score)

        # Keep genuinely relevant chunks (balanced across top-scoring & competing docs)
        kept_scored: list[ScoredChunk] = [
            item
            for item in scored_eligible
            if item.score >= best_score * 0.72 or item.bm25_score >= 2.0
        ]
        if not kept_scored:
            kept_scored = scored_eligible[:4]

        # Prioritize top relevance tier (>= 80% of best authoritative score) ordered by Section 5.1 precedence,
        # so authoritative/regional winners appear first without low-authority FAQs or irrelevant regional docs crowding them out.
        best_auth_score = max(
            (
                item.score
                for item in kept_scored
                if item.chunk.doc_type not in {"faq", "wiki"}
            ),
            default=best_score,
        )
        tier_threshold = best_auth_score * 0.80
        kept_scored.sort(
            key=lambda item: (
                item.score >= tier_threshold,
                precedence_key(
                    item.chunk.doc_type,
                    item.chunk.regions,
                    item.chunk.effective_date,
                    requester.region,
                ),
                item.score,
            ),
            reverse=True,
        )

        eligible_chunks = [item.chunk for item in kept_scored]
        top_relevant_chunks = [
            item.chunk
            for item in sorted(kept_scored, key=lambda x: x.score, reverse=True)
            if item.score >= best_score * 0.82
        ][:4]

        # Upcoming changes (Section 5.1): future-effective docs readable by requester & for their region
        # that would win on their effective_date over the top relevant active matching docs.
        scored_upcoming = self.store.search_upcoming(
            query=query,
            requester_role=requester.role,
            requester_region=requester.region,
            reference_date=reference_date,
            top_k=4,
        )
        upcoming_chunks: list[DocumentChunk] = []
        for up_item in scored_upcoming:
            if would_win_on_effective_date(
                up_item.chunk, top_relevant_chunks or eligible_chunks[:3], requester.region
            ):
                upcoming_chunks.append(up_item.chunk)

        blocks: list[CorpusContextBlock] = []
        for chunk in eligible_chunks:
            blocks.append(
                CorpusContextBlock(
                    doc_id=chunk.doc_id,
                    locator=chunk.locator,
                    content=chunk.text,
                    precedence_note=describe_precedence(
                        chunk.doc_type,
                        chunk.regions,
                        chunk.effective_date,
                        requester.region,
                    ),
                    is_upcoming=False,
                )
            )
        for chunk in upcoming_chunks:
            blocks.append(
                CorpusContextBlock(
                    doc_id=chunk.doc_id,
                    locator=chunk.locator,
                    content=chunk.text,
                    precedence_note=f"UPCOMING effective={chunk.effective_date.isoformat()}",
                    is_upcoming=True,
                )
            )

        budgeted_blocks, _, total_tokens = enforce_corpus_token_budget(
            blocks, max_tokens=self.max_corpus_tokens
        )

        # Synchronize chunk lists with what actually survived the token budget
        kept_pairs = {(b.doc_id, b.locator, b.is_upcoming) for b in budgeted_blocks}
        final_eligible = [
            c for c in eligible_chunks if (c.doc_id, c.locator, False) in kept_pairs
        ]
        final_upcoming = [
            c for c in upcoming_chunks if (c.doc_id, c.locator, True) in kept_pairs
        ]

        import re

        email_re = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
        policy_emails: set[str] = set()
        for chunk in [*final_eligible, *final_upcoming]:
            for em in email_re.findall(chunk.text):
                policy_emails.add(em.lower())

        return RetrievalResult(
            eligible_chunks=final_eligible,
            upcoming_chunks=final_upcoming,
            context_blocks=budgeted_blocks,
            corpus_tokens=total_tokens,
            best_score=best_score,
            eligible_doc_count=len({c.doc_id for c in final_eligible}),
            allowed_policy_emails=policy_emails,
        )
