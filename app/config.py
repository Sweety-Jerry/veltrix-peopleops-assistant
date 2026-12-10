"""Centralized environment-based configuration for Veltrix PeopleOps Assistant."""

from __future__ import annotations

import os
from datetime import date
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

GROQ_DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"
SUPPORTED_LLM_PROVIDERS = frozenset({"groq", "openai"})


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    corpus_dir: Path = Field(default=Path("./data/corpus"), alias="CORPUS_DIR")
    manifest_path: Path = Field(default=Path("./data/manifest.json"), alias="MANIFEST_PATH")
    db_path: Path = Field(default=Path("./data/veltrix.db"), alias="DB_PATH")
    app_today: str = Field(default="", alias="APP_TODAY")

    llm_provider: str = Field(default="groq", alias="LLM_PROVIDER")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_base_url: str = Field(default=GROQ_DEFAULT_BASE_URL, alias="GROQ_BASE_URL")
    groq_model: str = Field(default=GROQ_DEFAULT_MODEL, alias="GROQ_MODEL")

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_base_url: str = Field(default="", alias="OPENAI_BASE_URL")
    openai_model: str = Field(default=OPENAI_DEFAULT_MODEL, alias="OPENAI_MODEL")

    llm_model: str = Field(default="", alias="LLM_MODEL")
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    llm_timeout_seconds: float = Field(default=20.0, alias="LLM_TIMEOUT_SECONDS")
    llm_retry_backoff_seconds: float = Field(default=0.5, alias="LLM_RETRY_BACKOFF_SECONDS")

    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
    )
    chunk_size_tokens: int = Field(default=350, alias="CHUNK_SIZE_TOKENS")
    chunk_overlap_tokens: int = Field(default=50, alias="CHUNK_OVERLAP_TOKENS")
    max_corpus_tokens: int = Field(default=3000, alias="MAX_CORPUS_TOKENS")

    index_cache_dir: Path = Field(default=Path("./.cache/veltrix_index"), alias="INDEX_CACHE_DIR")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @field_validator("app_today")
    @classmethod
    def validate_app_today(cls, value: str) -> str:
        stripped = (value or "").strip()
        if stripped:
            date.fromisoformat(stripped)
        return stripped

    @field_validator("llm_provider")
    @classmethod
    def validate_provider(cls, value: str) -> str:
        normalized = (value or "groq").strip().lower()
        if normalized not in SUPPORTED_LLM_PROVIDERS:
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{normalized}'. Supported providers: groq, openai."
            )
        return normalized

    def get_today(self) -> date:
        """Return APP_TODAY if set (including dynamic env override), else system date."""
        env_today = os.environ.get("APP_TODAY")
        raw = env_today.strip() if env_today is not None else self.app_today.strip()
        if raw:
            return date.fromisoformat(raw)
        return date.today()

    def get_resolved_llm_model(self) -> str:
        """Return configured LLM_MODEL or provider-specific model/default."""
        if self.llm_model.strip():
            return self.llm_model.strip()
        if self.llm_provider == "groq":
            return self.groq_model.strip() or GROQ_DEFAULT_MODEL
        return self.openai_model.strip() or OPENAI_DEFAULT_MODEL

    def get_resolved_api_key(self) -> str:
        """Return API key exclusively for the active LLM_PROVIDER (never cross-fallback)."""
        if self.llm_provider == "groq":
            return self.groq_api_key.strip()
        return self.openai_api_key.strip()

    def get_resolved_base_url(self) -> str | None:
        """Return OpenAI-compatible base_url for the active LLM_PROVIDER."""
        if self.llm_provider == "groq":
            return self.groq_base_url.strip() or GROQ_DEFAULT_BASE_URL
        return self.openai_base_url.strip() or None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
