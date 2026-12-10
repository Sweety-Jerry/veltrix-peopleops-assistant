"""Centralized environment-based configuration for Veltrix PeopleOps Assistant."""

from __future__ import annotations

import os
from datetime import date
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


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

    llm_provider: str = Field(default="openai", alias="LLM_PROVIDER")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    llm_model: str = Field(default="", alias="LLM_MODEL")
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    llm_timeout_seconds: float = Field(default=20.0, alias="LLM_TIMEOUT_SECONDS")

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
    def normalize_provider(cls, value: str) -> str:
        normalized = (value or "openai").strip().lower()
        if normalized in {"gemini", "google-genai", "google_genai"}:
            return "google"
        return normalized

    def get_today(self) -> date:
        """Return APP_TODAY if set (including dynamic env override), else system date."""
        env_today = os.environ.get("APP_TODAY")
        raw = env_today.strip() if env_today is not None else self.app_today.strip()
        if raw:
            return date.fromisoformat(raw)
        return date.today()

    def get_resolved_llm_model(self) -> str:
        """Return configured LLM_MODEL or sensible default for the active provider."""
        if self.llm_model.strip():
            return self.llm_model.strip()
        defaults = {
            "openai": "gpt-4o-mini",
            "anthropic": "claude-3-5-haiku-latest",
            "google": "gemini-2.5-flash",
        }
        return defaults.get(self.llm_provider, "gpt-4o-mini")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
