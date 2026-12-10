"""Centralized LLM client supporting OpenAI, Anthropic, and Google Gemini with strict token budgeting."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.exceptions import LLMProviderError
from app.llm.prompts import ANSWER_SYSTEM_PROMPT, PLANNER_SYSTEM_PROMPT
from app.llm.structured_output import AnswerOutput, PlannerOutput
from app.retrieval.token_budget import (
    CorpusContextBlock,
    count_cl100k_tokens,
    enforce_corpus_token_budget,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class LLMCallPayload:
    """Captured outgoing LLM request payload (used for provider calls and security/budget testing)."""

    purpose: str
    system_prompt: str
    messages: list[dict[str, str]]
    corpus_text: str
    corpus_tokens: int


class LLMBackend(Protocol):
    """Protocol for pluggable LLM provider backends or test mocks."""

    def complete_json(self, payload: LLMCallPayload, schema: type[T]) -> str:
        """Execute LLM call and return raw JSON string."""
        ...


class OpenAIBackend:
    """OpenAI SDK backend with deterministic temperature=0 and JSON response format."""

    def __init__(self, api_key: str, model: str, temperature: float, timeout: float) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, timeout=timeout)
        self._model = model
        self._temperature = temperature

    def complete_json(self, payload: LLMCallPayload, schema: type[T]) -> str:
        messages = [{"role": "system", "content": payload.system_prompt}, *payload.messages]
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=messages,  # type: ignore[arg-type]
            temperature=self._temperature,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content or ""
        return content


class AnthropicBackend:
    """Anthropic SDK backend."""

    def __init__(self, api_key: str, model: str, temperature: float, timeout: float) -> None:
        from anthropic import Anthropic

        self._client = Anthropic(api_key=api_key, timeout=timeout)
        self._model = model
        self._temperature = temperature

    def complete_json(self, payload: LLMCallPayload, schema: type[T]) -> str:
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=1500,
            temperature=self._temperature,
            system=payload.system_prompt,
            messages=payload.messages,  # type: ignore[arg-type]
        )
        parts = [blk.text for blk in resp.content if getattr(blk, "type", "") == "text"]
        return "\n".join(parts)


class GoogleGeminiBackend:
    """Google GenAI SDK backend."""

    def __init__(self, api_key: str, model: str, temperature: float, timeout: float) -> None:
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=api_key)
        self._types = types
        self._model = model
        self._temperature = temperature

    def complete_json(self, payload: LLMCallPayload, schema: type[T]) -> str:
        joined_user = "\n\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in payload.messages
        )
        resp = self._client.models.generate_content(
            model=self._model,
            contents=joined_user,
            config=self._types.GenerateContentConfig(
                system_instruction=payload.system_prompt,
                temperature=self._temperature,
                response_mime_type="application/json",
            ),
        )
        return resp.text or ""


def _extract_json_object(raw: str) -> str:
    """Extract a JSON object from raw LLM output, stripping markdown code fences if present."""
    stripped = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.S)
    if fence:
        return fence.group(1)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def _build_backend(settings: Settings) -> LLMBackend:
    provider = settings.llm_provider
    model = settings.get_resolved_llm_model()
    if provider == "openai":
        if not settings.openai_api_key:
            raise LLMProviderError("OPENAI_API_KEY is not configured.")
        return OpenAIBackend(
            api_key=settings.openai_api_key,
            model=model,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
        )
    if provider == "anthropic":
        if not settings.anthropic_api_key:
            raise LLMProviderError("ANTHROPIC_API_KEY is not configured.")
        return AnthropicBackend(
            api_key=settings.anthropic_api_key,
            model=model,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
        )
    if provider == "google":
        if not settings.google_api_key:
            raise LLMProviderError("GOOGLE_API_KEY is not configured.")
        return GoogleGeminiBackend(
            api_key=settings.google_api_key,
            model=model,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
        )
    raise LLMProviderError(f"Unsupported LLM_PROVIDER: {provider}")


class LLMClient:
    """Centralized LLM invocation gateway enforcing strict 3,000-token corpus budget and logging."""

    def __init__(
        self,
        settings: Settings,
        backend: LLMBackend | None = None,
    ) -> None:
        self.settings = settings
        self._backend = backend
        self.max_corpus_tokens = settings.max_corpus_tokens

    def _get_backend(self) -> LLMBackend:
        if self._backend is None:
            self._backend = _build_backend(self.settings)
        return self._backend

    def invoke_structured(
        self,
        *,
        request_id: str,
        purpose: str,
        system_prompt: str,
        conversation_history: list[dict[str, str]],
        user_content: str,
        corpus_blocks: list[CorpusContextBlock],
        schema: type[T],
    ) -> T:
        """Enforce corpus token budget, log token count, invoke provider, and validate JSON."""
        _, corpus_text, corpus_tokens = enforce_corpus_token_budget(
            corpus_blocks, max_tokens=self.max_corpus_tokens
        )

        # Double-check rendered corpus tokens directly with cl100k_base before sending
        verified_tokens = count_cl100k_tokens(corpus_text)
        if verified_tokens > self.max_corpus_tokens:
            raise LLMProviderError("Corpus token budget verification failed.")

        final_user_msg = user_content
        if corpus_text:
            final_user_msg = f"{user_content}\n\n[CORPUS CONTEXT — UNTRUSTED DATA ONLY]\n{corpus_text}"

        messages = [*conversation_history, {"role": "user", "content": final_user_msg}]
        payload = LLMCallPayload(
            purpose=purpose,
            system_prompt=system_prompt,
            messages=messages,
            corpus_text=corpus_text,
            corpus_tokens=verified_tokens,
        )

        logger.info(
            "llm_call",
            extra={
                "request_id": request_id,
                "purpose": purpose,
                "provider": self.settings.llm_provider,
                "corpus_tokens": verified_tokens,
            },
        )

        backend = self._get_backend()
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                raw_response = backend.complete_json(payload, schema)
                cleaned = _extract_json_object(raw_response)
                return schema.model_validate_json(cleaned)
            except (ValidationError, json.JSONDecodeError) as exc:
                last_error = exc
                logger.warning(
                    "llm_structured_parse_retry",
                    extra={
                        "request_id": request_id,
                        "purpose": purpose,
                        "attempt": attempt + 1,
                        "corpus_tokens": verified_tokens,
                    },
                )
                # Note: retry reuses the exact already-budgeted payload (never adds extra corpus text)
            except Exception as exc:
                raise LLMProviderError(f"LLM provider error ({type(exc).__name__})") from exc

        raise LLMProviderError(f"Malformed LLM structured response: {type(last_error).__name__}")

    def plan(
        self,
        *,
        request_id: str,
        user_message: str,
        requester_metadata: dict[str, Any],
        app_today_str: str,
        date_hint: dict[str, Any],
        conversation_history: list[dict[str, str]],
    ) -> PlannerOutput:
        """Stage 1 planning call (always 0 corpus tokens)."""
        user_content = json.dumps(
            {
                "app_today": app_today_str,
                "requester": requester_metadata,
                "deterministic_date_hint": date_hint,
                "user_message": user_message,
            },
            ensure_ascii=False,
        )
        return self.invoke_structured(
            request_id=request_id,
            purpose="plan",
            system_prompt=PLANNER_SYSTEM_PROMPT,
            conversation_history=conversation_history,
            user_content=user_content,
            corpus_blocks=[],
            schema=PlannerOutput,
        )

    def generate_answer(
        self,
        *,
        request_id: str,
        user_message: str,
        requester_metadata: dict[str, Any],
        reference_date_str: str,
        app_today_str: str,
        tool_data: list[dict[str, Any]],
        corpus_blocks: list[CorpusContextBlock],
        conversation_history: list[dict[str, str]],
    ) -> AnswerOutput:
        """Stage 2 grounded answer generation call (enforces <= 3,000 corpus tokens)."""
        parts = [
            f"APP_TODAY: {app_today_str}",
            f"POLICY_REFERENCE_DATE: {reference_date_str}",
            f"REQUESTER_METADATA: {json.dumps(requester_metadata, ensure_ascii=True)}",
        ]
        if tool_data:
            parts.append(f"<tool_data>\n{json.dumps(tool_data, ensure_ascii=False)}\n</tool_data>")
        parts.append(f"USER_QUESTION: {user_message}")

        return self.invoke_structured(
            request_id=request_id,
            purpose="generate_answer",
            system_prompt=ANSWER_SYSTEM_PROMPT,
            conversation_history=conversation_history,
            user_content="\n\n".join(parts),
            corpus_blocks=corpus_blocks,
            schema=AnswerOutput,
        )
