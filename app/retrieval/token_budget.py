"""Strict 3,000-token cl100k_base context budget enforcement for corpus text."""

from __future__ import annotations

from dataclasses import dataclass

import tiktoken

from app.exceptions import TokenBudgetExceededError

_ENCODING = tiktoken.get_encoding("cl100k_base")
DEFAULT_MAX_CORPUS_TOKENS = 3000


def count_cl100k_tokens(text: str) -> int:
    """Count tokens using tiktoken cl100k_base encoding."""
    if not text:
        return 0
    return len(_ENCODING.encode(text))


@dataclass(frozen=True)
class CorpusContextBlock:
    """A single unit of corpus-derived text destined for an LLM prompt."""

    doc_id: str
    locator: str
    content: str
    precedence_note: str = ""
    is_upcoming: bool = False

    def render(self) -> str:
        """Render block with untrusted-data framing and citation metadata."""
        tag = "upcoming_policy_data" if self.is_upcoming else "document_data"
        meta = f'doc_id="{self.doc_id}" locator="{self.locator}"'
        if self.precedence_note:
            meta += f' precedence="{self.precedence_note}"'
        return f"<{tag} {meta}>\n{self.content}\n</{tag}>"


def enforce_corpus_token_budget(
    blocks: list[CorpusContextBlock],
    max_tokens: int = DEFAULT_MAX_CORPUS_TOKENS,
) -> tuple[list[CorpusContextBlock], str, int]:
    """Select and trim corpus blocks so rendered corpus text never exceeds max_tokens.

    Returns (kept_blocks, rendered_text, exact_token_count).
    """
    if not blocks:
        return [], "", 0

    kept: list[CorpusContextBlock] = []
    rendered_parts: list[str] = []

    for block in blocks:
        rendered = block.render()
        candidate_parts = [*rendered_parts, rendered]
        candidate_text = "\n\n".join(candidate_parts)
        candidate_tokens = count_cl100k_tokens(candidate_text)

        if candidate_tokens <= max_tokens:
            kept.append(block)
            rendered_parts.append(rendered)
            continue

        # If even the first block exceeds max_tokens, truncate its content cleanly to fit.
        if not kept:
            overhead = count_cl100k_tokens(
                CorpusContextBlock(
                    doc_id=block.doc_id,
                    locator=block.locator,
                    content="",
                    precedence_note=block.precedence_note,
                    is_upcoming=block.is_upcoming,
                ).render()
            )
            remaining = max(0, max_tokens - overhead - 2)
            encoded = _ENCODING.encode(block.content)[:remaining]
            trimmed_block = CorpusContextBlock(
                doc_id=block.doc_id,
                locator=block.locator,
                content=_ENCODING.decode(encoded),
                precedence_note=block.precedence_note,
                is_upcoming=block.is_upcoming,
            )
            trimmed_rendered = trimmed_block.render()
            if count_cl100k_tokens(trimmed_rendered) <= max_tokens:
                kept.append(trimmed_block)
                rendered_parts.append(trimmed_rendered)
        break

    final_text = "\n\n".join(rendered_parts)
    final_tokens = count_cl100k_tokens(final_text)
    if final_tokens > max_tokens:
        raise TokenBudgetExceededError(
            f"Corpus token budget exceeded: {final_tokens} > {max_tokens}"
        )
    return kept, final_text, final_tokens
