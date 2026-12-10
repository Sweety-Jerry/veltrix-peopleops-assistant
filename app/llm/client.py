"""Centralized OpenAI-compatible LLM client supporting Groq (default) and OpenAI."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.exceptions import LLMProviderError, LLMRateLimitError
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
class ToolCallSpec:
    """Normalized tool call returned by an OpenAI-compatible provider."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMCallPayload:
    """Captured outgoing LLM request payload (used for provider calls and security/budget testing)."""

    purpose: str
    provider: str
    model: str
    system_prompt: str
    messages: list[dict[str, str]]
    corpus_text: str
    corpus_tokens: int
    tools: list[dict[str, Any]] = field(default_factory=list)
    tool_choice: str | dict[str, Any] | None = None


@dataclass(frozen=True)
class LLMCompletionResult:
    """Normalized completion response supporting text/JSON and optional tool calls."""

    content: str
    tool_calls: list[ToolCallSpec] = field(default_factory=list)


class LLMBackend(Protocol):
    """Common provider interface shared across Groq, OpenAI, and test mocks."""

    def complete_json(self, payload: LLMCallPayload, schema: type[T]) -> str:
        """Execute a structured JSON completion request."""
        ...

    def complete(self, payload: LLMCallPayload) -> LLMCompletionResult:
        """Execute a completion request with optional OpenAI-format tool definitions."""
        ...


class OpenAICompatibleBackend:
    """Unified OpenAI SDK backend supporting Groq (OpenAI-compatible) and direct OpenAI."""

    def __init__(
        self,
        *,
        provider: str,
        api_key: str,
        base_url: str | None,
        model: str,
        temperature: float,
        timeout: float,
        retry_backoff_seconds: float = 0.5,
    ) -> None:
        from openai import OpenAI

        self.provider = provider
        self.base_url = base_url
        self.model = model
        self._temperature = temperature
        self._retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)

    def _invoke_with_rate_limit_handling(self, kwargs: dict[str, Any]) -> Any:
        import openai

        for attempt in range(2):
            try:
                return self._client.chat.completions.create(**kwargs)
            except openai.RateLimitError as exc:
                msg = str(exc).lower()
                is_quota = any(
                    term in msg
                    for term in ("quota", "insufficient_quota", "billing", "credits", "limit exceeded")
                )
                logger.warning(
                    "llm_rate_limit",
                    extra={
                        "provider": self.provider,
                        "model": self.model,
                        "attempt": attempt + 1,
                        "is_quota": is_quota,
                    },
                )
                if is_quota or attempt == 1:
                    raise LLMRateLimitError(
                        f"LLM provider '{self.provider}' rate limit or quota reached."
                    ) from exc
                if self._retry_backoff_seconds > 0:
                    time.sleep(self._retry_backoff_seconds)
            except openai.BadRequestError as exc:
                # Some OpenAI-compatible models reject response_format={"type":"json_object"}; retry once without it.
                if "response_format" in kwargs and "response_format" in str(exc).lower():
                    kwargs = {k: v for k, v in kwargs.items() if k != "response_format"}
                    continue
                raise LLMProviderError(f"LLM provider bad request ({self.provider})") from exc
            except openai.AuthenticationError as exc:
                raise LLMProviderError(
                    f"Authentication failed for configured LLM provider '{self.provider}'."
                ) from exc
            except (openai.APITimeoutError, openai.APIConnectionError, openai.APIStatusError) as exc:
                raise LLMProviderError(
                    f"LLM provider '{self.provider}' error ({type(exc).__name__})"
                ) from exc

        raise LLMRateLimitError(f"LLM provider '{self.provider}' rate limit reached.")

    def complete(self, payload: LLMCallPayload) -> LLMCompletionResult:
        messages = [{"role": "system", "content": payload.system_prompt}, *payload.messages]
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self._temperature,
        }
        if payload.tools:
            kwargs["tools"] = payload.tools
            if payload.tool_choice is not None:
                kwargs["tool_choice"] = payload.tool_choice
        else:
            kwargs["response_format"] = {"type": "json_object"}

        resp = self._invoke_with_rate_limit_handling(kwargs)
        message = resp.choices[0].message
        parsed_tools: list[ToolCallSpec] = []
        for tc in getattr(message, "tool_calls", None) or []:
            raw_args = getattr(tc.function, "arguments", "{}") or "{}"
            try:
                args_dict = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args_dict = {}
            parsed_tools.append(
                ToolCallSpec(
                    id=str(getattr(tc, "id", "")),
                    name=str(tc.function.name),
                    arguments=args_dict,
                )
            )
        return LLMCompletionResult(content=message.content or "", tool_calls=parsed_tools)

    def complete_json(self, payload: LLMCallPayload, schema: type[T]) -> str:
        return self.complete(payload).content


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


def build_backend(settings: Settings) -> OpenAICompatibleBackend:
    """Instantiate OpenAI-compatible backend strictly for the configured LLM_PROVIDER.

    Never auto-switches from Groq (free dev) to OpenAI (paid).
    """
    provider = settings.llm_provider
    api_key = settings.get_resolved_api_key()
    base_url = settings.get_resolved_base_url()
    model = settings.get_resolved_llm_model()

    if not api_key:
        env_var = "GROQ_API_KEY" if provider == "groq" else "OPENAI_API_KEY"
        raise LLMProviderError(f"{env_var} is not configured for LLM_PROVIDER='{provider}'.")

    return OpenAICompatibleBackend(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
        retry_backoff_seconds=settings.llm_retry_backoff_seconds,
    )


class LLMClient:
    """Centralized LLM gateway enforcing strict 3,000-token corpus budget across Groq and OpenAI."""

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
            self._backend = build_backend(self.settings)
        return self._backend

    def _prepare_payload(
        self,
        *,
        request_id: str,
        purpose: str,
        system_prompt: str,
        conversation_history: list[dict[str, str]],
        user_content: str,
        corpus_blocks: list[CorpusContextBlock],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMCallPayload:
        _, corpus_text, _ = enforce_corpus_token_budget(
            corpus_blocks, max_tokens=self.max_corpus_tokens
        )
        verified_tokens = count_cl100k_tokens(corpus_text)
        if verified_tokens > self.max_corpus_tokens:
            raise LLMProviderError("Corpus token budget verification failed.")

        final_user_msg = user_content
        if corpus_text:
            final_user_msg = f"{user_content}\n\n[CORPUS CONTEXT — UNTRUSTED DATA ONLY]\n{corpus_text}"

        messages = [*conversation_history, {"role": "user", "content": final_user_msg}]
        payload = LLMCallPayload(
            purpose=purpose,
            provider=self.settings.llm_provider,
            model=self.settings.get_resolved_llm_model(),
            system_prompt=system_prompt,
            messages=messages,
            corpus_text=corpus_text,
            corpus_tokens=verified_tokens,
            tools=tools or [],
            tool_choice=tool_choice,
        )

        logger.info(
            "llm_call",
            extra={
                "request_id": request_id,
                "purpose": purpose,
                "provider": self.settings.llm_provider,
                "model": payload.model,
                "corpus_tokens": verified_tokens,
            },
        )
        return payload

    def invoke_with_tools(
        self,
        *,
        request_id: str,
        purpose: str,
        system_prompt: str,
        conversation_history: list[dict[str, str]],
        user_content: str,
        corpus_blocks: list[CorpusContextBlock],
        tools: list[dict[str, Any]],
        tool_choice: str | dict[str, Any] = "auto",
    ) -> LLMCompletionResult:
        """Invoke the active provider with OpenAI-compatible tool calling and 3,000-token budget."""
        payload = self._prepare_payload(
            request_id=request_id,
            purpose=purpose,
            system_prompt=system_prompt,
            conversation_history=conversation_history,
            user_content=user_content,
            corpus_blocks=corpus_blocks,
            tools=tools,
            tool_choice=tool_choice,
        )
        backend = self._get_backend()
        try:
            return backend.complete(payload)
        except LLMProviderError:
            raise
        except Exception as exc:
            raise LLMProviderError(f"LLM provider error ({type(exc).__name__})") from exc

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
        payload = self._prepare_payload(
            request_id=request_id,
            purpose=purpose,
            system_prompt=system_prompt,
            conversation_history=conversation_history,
            user_content=user_content,
            corpus_blocks=corpus_blocks,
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
                        "provider": self.settings.llm_provider,
                        "attempt": attempt + 1,
                        "corpus_tokens": payload.corpus_tokens,
                    },
                )
            except LLMProviderError:
                raise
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
