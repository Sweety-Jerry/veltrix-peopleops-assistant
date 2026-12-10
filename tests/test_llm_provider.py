"""Tests for unified OpenAI-compatible LLM provider interface (Groq default + OpenAI)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import GROQ_DEFAULT_BASE_URL, GROQ_DEFAULT_MODEL, Settings
from app.exceptions import LLMProviderError, LLMRateLimitError
from app.llm.client import (
    LLMCallPayload,
    LLMClient,
    OpenAICompatibleBackend,
    build_backend,
)
from app.llm.structured_output import AnswerOutput
from app.main import create_app
from app.retrieval.token_budget import CorpusContextBlock, count_cl100k_tokens
from tests.conftest import DeterministicTestEmbedder


def _make_rate_limit_error(msg: str = "Rate limit exceeded") -> openai.RateLimitError:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(429, request=req)
    return openai.RateLimitError(msg, response=resp, body=None)


def test_default_provider_is_groq_with_openai_compatible_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("GROQ_BASE_URL", raising=False)

    cfg = Settings(_env_file=None, GROQ_API_KEY="gsk-test-123")
    assert cfg.llm_provider == "groq"
    assert cfg.get_resolved_base_url() == GROQ_DEFAULT_BASE_URL
    assert cfg.get_resolved_llm_model() == GROQ_DEFAULT_MODEL
    assert cfg.get_resolved_api_key() == "gsk-test-123"

    backend = build_backend(cfg)
    assert isinstance(backend, OpenAICompatibleBackend)
    assert backend.provider == "groq"
    assert backend.base_url == "https://api.groq.com/openai/v1"
    assert backend.model == "openai/gpt-oss-120b"


def test_direct_openai_provider_configuration() -> None:
    cfg = Settings(
        _env_file=None,
        LLM_PROVIDER="openai",
        OPENAI_API_KEY="sk-eval-123",
        OPENAI_MODEL="gpt-4o-mini",
    )
    assert cfg.llm_provider == "openai"
    assert cfg.get_resolved_base_url() is None
    assert cfg.get_resolved_llm_model() == "gpt-4o-mini"
    assert cfg.get_resolved_api_key() == "sk-eval-123"

    backend = build_backend(cfg)
    assert isinstance(backend, OpenAICompatibleBackend)
    assert backend.provider == "openai"
    assert backend.base_url is None
    assert backend.model == "gpt-4o-mini"

    # LLM_MODEL overrides provider-specific model cleanly
    cfg_override = Settings(
        _env_file=None,
        LLM_PROVIDER="openai",
        OPENAI_API_KEY="sk-eval-123",
        LLM_MODEL="gpt-4.1-mini",
    )
    assert cfg_override.get_resolved_llm_model() == "gpt-4.1-mini"


def test_unsupported_providers_rejected_including_gemini_and_local() -> None:
    for bad in ("google", "gemini", "anthropic", "ollama", "local"):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, LLM_PROVIDER=bad)


def test_never_auto_switches_to_paid_openai_when_groq_missing_or_exhausted() -> None:
    # Even if OPENAI_API_KEY is present, LLM_PROVIDER=groq must strictly require GROQ_API_KEY
    cfg_missing_groq = Settings(
        _env_file=None,
        LLM_PROVIDER="groq",
        GROQ_API_KEY="",
        OPENAI_API_KEY="sk-paid-key-must-not-be-used",
    )
    with pytest.raises(LLMProviderError, match="GROQ_API_KEY"):
        build_backend(cfg_missing_groq)

    # On Groq rate limit / quota exhaustion, must raise LLMRateLimitError without falling back to OpenAI
    cfg_groq = Settings(
        _env_file=None,
        LLM_PROVIDER="groq",
        GROQ_API_KEY="gsk-free-key",
        OPENAI_API_KEY="sk-paid-key-must-not-be-used",
        LLM_RETRY_BACKOFF_SECONDS=0.0,
    )
    backend = build_backend(cfg_groq)
    calls: list[str] = []

    def _fake_create(**kwargs):
        calls.append(kwargs["model"])
        raise _make_rate_limit_error("Quota exceeded for free tier")

    backend._client.chat.completions.create = _fake_create  # type: ignore[method-assign]
    payload = LLMCallPayload(
        purpose="plan",
        provider="groq",
        model="openai/gpt-oss-120b",
        system_prompt="sys",
        messages=[{"role": "user", "content": "hi"}],
        corpus_text="",
        corpus_tokens=0,
    )
    with pytest.raises(LLMRateLimitError):
        backend.complete_json(payload, AnswerOutput)
    assert calls == ["openai/gpt-oss-120b"]


def test_rate_limit_transient_retry_then_graceful_chat_response(
    test_settings: Settings,
) -> None:
    cfg = test_settings.model_copy(
        update={
            "llm_provider": "groq",
            "groq_api_key": "gsk-test",
            "llm_retry_backoff_seconds": 0.0,
        }
    )
    backend = build_backend(cfg)

    attempt_count = 0

    def _always_429(**kwargs):
        nonlocal attempt_count
        attempt_count += 1
        raise _make_rate_limit_error("Too Many Requests")

    backend._client.chat.completions.create = _always_429  # type: ignore[method-assign]
    llm_client = LLMClient(cfg, backend=backend)
    app = create_app(
        settings=cfg,
        embedder=DeterministicTestEmbedder(),
        llm_client=llm_client,
        sync_startup=True,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/chat",
            headers={"X-Employee-Id": "E2004"},
            json={"session_id": "rl-1", "message": "How many sick days do I get?"},
        )
    assert resp.status_code == 200
    assert attempt_count == 2  # Bounded single retry on transient 429, never switches provider
    body = resp.json()
    assert body["route"] == "no_answer"
    assert "rate-limited" in body["answer"].lower() or "quota" in body["answer"].lower()


def test_common_interface_supports_tool_calling_and_3000_token_limit_for_both_providers() -> None:
    for provider, key in (("groq", "gsk-test"), ("openai", "sk-test")):
        cfg = Settings(
            _env_file=None,
            LLM_PROVIDER=provider,
            GROQ_API_KEY=key if provider == "groq" else "",
            OPENAI_API_KEY=key if provider == "openai" else "",
        )
        backend = build_backend(cfg)
        captured_kwargs: list[dict] = []

        def _fake_create(sink=captured_kwargs, **kwargs):
            sink.append(kwargs)
            tc = SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(
                    name="get_leave_balance",
                    arguments=json.dumps({"employee_id": "E2004"}),
                ),
            )
            msg = SimpleNamespace(content="", tool_calls=[tc])
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

        backend._client.chat.completions.create = _fake_create  # type: ignore[method-assign]
        client = LLMClient(cfg, backend=backend)

        oversized_blocks = [
            CorpusContextBlock(doc_id=f"D{i}", locator="S1", content=" ".join(["policy"] * 900))
            for i in range(6)
        ]
        result = client.invoke_with_tools(
            request_id="req-tools",
            purpose="tool_test",
            system_prompt="System instructions only.",
            conversation_history=[],
            user_content="Check balance",
            corpus_blocks=oversized_blocks,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_leave_balance",
                        "parameters": {"type": "object", "properties": {"employee_id": {"type": "string"}}},
                    },
                }
            ],
        )
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "get_leave_balance"
        assert result.tool_calls[0].arguments == {"employee_id": "E2004"}
        assert len(captured_kwargs) == 1
        sent_user = captured_kwargs[0]["messages"][-1]["content"]
        corpus_part = sent_user.split("[CORPUS CONTEXT — UNTRUSTED DATA ONLY]\n", 1)[1]
        assert count_cl100k_tokens(corpus_part) <= 3000
