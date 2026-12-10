"""Local hybrid FAISS + BM25 vector store with pre-retrieval eligibility filtering."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.retrieval.embeddings import EmbeddingProvider
from app.retrieval.precedence import (
    is_document_eligible,
    is_document_upcoming_candidate,
)
from app.schemas import DocumentChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize_bm25(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class ScoredChunk:
    """A retrieved chunk with combined hybrid relevance score."""

    chunk: DocumentChunk
    score: float
    semantic_score: float
    bm25_score: float


class HybridVectorStore:
    """In-memory FAISS + BM25 index persisted by corpus fingerprint."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        embeddings: np.ndarray,
        embedder: EmbeddingProvider,
    ) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        if len(self.embeddings) > 0:
            faiss.normalize_L2(self.embeddings)
            dim = self.embeddings.shape[1]
            self.faiss_index = faiss.IndexFlatIP(dim)
            self.faiss_index.add(self.embeddings)
        else:
            self.faiss_index = faiss.IndexFlatIP(embedder.dimension)

        corpus_tokens = [
            _tokenize_bm25(f"{c.title} {c.locator} {c.text}") for c in self.chunks
        ]
        self.bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None

    @classmethod
    def build(cls, chunks: list[DocumentChunk], embedder: EmbeddingProvider) -> HybridVectorStore:
        """Build FAISS + BM25 indexes from DocumentChunks."""
        texts = [f"{c.title}\n{c.locator}\n{c.text}" for c in chunks]
        embeddings = embedder.encode(texts)
        return cls(chunks=chunks, embeddings=embeddings, embedder=embedder)

    def save(self, cache_dir: Path, fingerprint: str) -> None:
        """Persist chunks, embeddings, and fingerprint to cache_dir."""
        target = cache_dir / fingerprint
        target.mkdir(parents=True, exist_ok=True)
        chunks_payload = [c.model_dump(mode="json") for c in self.chunks]
        (target / "chunks.json").write_text(
            json.dumps(chunks_payload, ensure_ascii=False), encoding="utf-8"
        )
        np.save(str(target / "embeddings.npy"), self.embeddings)
        (target / "fingerprint.txt").write_text(fingerprint, encoding="utf-8")

    @classmethod
    def load(
        cls,
        cache_dir: Path,
        fingerprint: str,
        embedder: EmbeddingProvider,
    ) -> HybridVectorStore | None:
        """Load cached index if fingerprint matches; return None otherwise."""
        target = cache_dir / fingerprint
        chunks_file = target / "chunks.json"
        emb_file = target / "embeddings.npy"
        fp_file = target / "fingerprint.txt"
        if not (chunks_file.exists() and emb_file.exists() and fp_file.exists()):
            return None
        if fp_file.read_text(encoding="utf-8").strip() != fingerprint:
            return None
        raw_chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
        chunks = [DocumentChunk.model_validate(item) for item in raw_chunks]
        embeddings = np.load(str(emb_file))
        return cls(chunks=chunks, embeddings=embeddings, embedder=embedder)

    def _score_indices(
        self,
        query: str,
        allowed_indices: list[int],
    ) -> list[ScoredChunk]:
        """Score ONLY the pre-filtered allowed_indices using FAISS cosine + BM25."""
        if not allowed_indices:
            return []

        query_vec = self.embedder.encode([query])
        if len(query_vec) == 0:
            return []
        q = query_vec[0]

        sub_embs = self.embeddings[allowed_indices]
        sem_scores_raw = sub_embs @ q  # cosine similarity in [-1, 1]

        bm25_scores_all = (
            self.bm25.get_scores(_tokenize_bm25(query)) if self.bm25 is not None else np.zeros(len(self.chunks))
        )
        bm25_sub = np.array([bm25_scores_all[idx] for idx in allowed_indices], dtype=np.float32)
        max_bm25 = float(np.max(bm25_sub)) if len(bm25_sub) > 0 else 0.0
        bm25_norm = (bm25_sub / max_bm25) if max_bm25 > 0 else np.zeros_like(bm25_sub)

        sem_norm = np.clip((sem_scores_raw + 1.0) / 2.0, 0.0, 1.0)

        scored: list[ScoredChunk] = []
        for pos, chunk_idx in enumerate(allowed_indices):
            s_val = float(sem_scores_raw[pos])
            b_val = float(bm25_sub[pos])
            combined = 0.65 * float(sem_norm[pos]) + 0.35 * float(bm25_norm[pos])
            scored.append(
                ScoredChunk(
                    chunk=self.chunks[chunk_idx],
                    score=combined,
                    semantic_score=s_val,
                    bm25_score=b_val,
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored

    def search_eligible(
        self,
        query: str,
        *,
        requester_role: str,
        requester_region: str,
        reference_date: date,
        top_k: int = 12,
    ) -> list[ScoredChunk]:
        """Filter chunks by Section 5.1 eligibility BEFORE retrieval scoring."""
        eligible_indices = [
            idx
            for idx, chunk in enumerate(self.chunks)
            if is_document_eligible(
                access_level=chunk.access_level,
                regions=chunk.regions,
                effective_date=chunk.effective_date,
                requester_role=requester_role,
                requester_region=requester_region,
                reference_date=reference_date,
            )
        ]
        ranked = self._score_indices(query, eligible_indices)
        if not ranked:
            return []

        # Ensure competing relevant documents are represented, ordered by relevance + precedence
        selected: list[ScoredChunk] = []
        per_doc_counts: dict[str, int] = {}
        for item in ranked:
            doc_id = item.chunk.doc_id
            if per_doc_counts.get(doc_id, 0) >= 3:
                continue
            selected.append(item)
            per_doc_counts[doc_id] = per_doc_counts.get(doc_id, 0) + 1
            if len(selected) >= top_k:
                break

        # Return top-k diverse candidates sorted by hybrid relevance; retriever applies Section 5 precedence tiers
        selected.sort(key=lambda item: item.score, reverse=True)
        return selected

    def search_upcoming(
        self,
        query: str,
        *,
        requester_role: str,
        requester_region: str,
        reference_date: date,
        top_k: int = 4,
    ) -> list[ScoredChunk]:
        """Search future-effective documents that the requester is allowed to read."""
        upcoming_indices = [
            idx
            for idx, chunk in enumerate(self.chunks)
            if is_document_upcoming_candidate(
                access_level=chunk.access_level,
                regions=chunk.regions,
                effective_date=chunk.effective_date,
                requester_role=requester_role,
                requester_region=requester_region,
                reference_date=reference_date,
            )
        ]
        ranked = self._score_indices(query, upcoming_indices)
        return [item for item in ranked[:top_k] if item.semantic_score >= 0.25 or item.bm25_score > 0.5]
