"""Manifest loading and corpus fingerprinting for cache invalidation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from app.schemas import ManifestEntry


def load_manifest(manifest_path: Path) -> list[ManifestEntry]:
    """Load and validate manifest.json as the authoritative document metadata source."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("manifest.json must contain a JSON array")
    return [ManifestEntry.model_validate(item) for item in raw]


def compute_corpus_fingerprint(
    manifest_path: Path,
    corpus_dir: Path,
    embedding_model: str,
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
) -> str:
    """Compute a deterministic SHA-256 fingerprint across manifest, corpus files, and index settings."""
    hasher = hashlib.sha256()
    hasher.update(f"emb={embedding_model}|cs={chunk_size_tokens}|co={chunk_overlap_tokens}\n".encode())

    manifest_bytes = manifest_path.read_bytes()
    hasher.update(b"MANIFEST:")
    hasher.update(hashlib.sha256(manifest_bytes).digest())

    entries = load_manifest(manifest_path)
    for entry in sorted(entries, key=lambda e: e.doc_id):
        file_path = corpus_dir / entry.file
        hasher.update(f"\nDOC:{entry.doc_id}:{entry.file}:".encode())
        if file_path.exists():
            hasher.update(hashlib.sha256(file_path.read_bytes()).digest())
        else:
            hasher.update(b"MISSING")

    return hasher.hexdigest()
