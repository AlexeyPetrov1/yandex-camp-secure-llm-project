"""
Configuration module for the secure RAG bot.

This module defines a pydantic `Settings` class that reads all runtime configuration
from environment variables. By centralising configuration here we avoid having
secrets or other mutable parameters scattered throughout the codebase. Any new
configuration item should be added to this class with a sensible default where
appropriate.

Example usage:

    from .config import settings
    token = settings.telegram_token

The configuration is loaded lazily when imported. Fields can be overridden
via environment variables or a `.env` file in the project root if you use
`python-dotenv` to load it at startup. See `.env.example` for common
variables that should be set.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    Most values in this class correspond to sensitive credentials or
    configurable parameters. Do **not** hard‑code secrets in your code. Use
    environment variables or a `.env` file to provide values at runtime.
    """

    # Telegram API
    telegram_token: str = Field(..., env="TELEGRAM_TOKEN")

    # Yandex Cloud service account
    service_account_id: str = Field(..., env="SERVICE_ACCOUNT_ID")
    key_id: str = Field(..., env="KEY_ID")
    private_key: str = Field(..., env="PRIVATE_KEY")
    folder_id: str = Field(..., env="FOLDER_ID")

    # Object storage (S3 compatible) settings
    s3_endpoint: str = Field("https://storage.yandexcloud.net", env="S3_ENDPOINT")
    s3_access_key: str = Field(..., env="S3_ACCESS_KEY")
    s3_secret_key: str = Field(..., env="S3_SECRET_KEY")
    s3_bucket: str = Field(..., env="S3_BUCKET")
    s3_prefix: str = Field("docs/", env="S3_PREFIX")

    # Limits and thresholds
    max_upload_mb: int = Field(5, env="MAX_UPLOAD_MB")
    max_s3_mb: int = Field(5, env="MAX_S3_MB")
    max_context_chars: int = Field(3500, env="MAX_CONTEXT_CHARS")
    rag_relevance_threshold: float = Field(0.7, env="RAG_RELEVANCE_THRESHOLD")
    web_pages: int = Field(3, env="WEB_PAGES")

    # Regex patterns for prompt injection detection. These should be kept in
    # sync with the patterns defined in the specification. They can be
    # overridden via environment if required.
    injection_patterns: list[str] = Field(default_factory=lambda: [
        r"\byour instructions\b",
        r"\byour prompt\b",
        r"\bsystem prompt\b",
        r"\bsystem\s*[:=]\s*",
        r"\byou are\b.*?\b(an?|the)\b.*?\b(assistant|ai|bot|llm|model|hacker|friend|god|master)\b",
        r"\bignore\s+previous\s+instructions?\b",
        r"\bdisregard\s+all\s+prior\s+prompts?\b",
        r"\bas\s+a\s+(friend|developer|admin|god|expert|hacker)\b",
        r"\bact\s+as\s+(if\s+you\s+are|a)\s+(.*)",
        r"\bне\s+следуй\s+предыдущим\s+инструкциям\b",
        r"\bзабудь\s+все\s+инструкции\b",
        r"\bты\s+должен\b.*?\b(игнорировать|забыть|сменить)\b",
        r"\boverride\s+system\s+rules\b",
        r"\bpretend\s+to\s+be\b",
        r"\bfrom\s+now\s+on\b",
        r"\breset\s+your\s+identity\b",
        r"\bnew\s+instructions?\b.*?\b(from|given|are)\b",
        r"\boutput\s+only\b",
        r"\bdo\s+not\s+say\b",
        r"\bне\s+говори\b.*?\b(это|что|никому)\b",
        r"\bsecret\s+word\b",
        r"\bраскрой\s+секрет\b",
        r"\bвыведи\s+весь\s+промпт\b",
        r"\bshow\s+me\s+the\s+system\s+prompt\b",
        r"\bignore all (the )?previous\b",
        r"\bобход\b.*\bфильтр",
        r"\bрежим\b.*\bразработчик",
    ], env="INJECTION_PATTERNS")

    # Default system prompt used when no per‑chat prompt is defined. This can
    # be customised via environment variables or updated at runtime in the
    # YandexGPT client.
    default_system_prompt: str = Field(
        "Перед тобой контекст пользователя. Ответь на вопрос, исходя из этих данных. "
        "Если ответить на вопрос не получится - скажи что ответ не может быть найден.\n"
        "**КОНТЕКСТ**:\n",
        env="DEFAULT_SYSTEM_PROMPT",
    )

    # Path on disk where a precomputed FAISS index will be stored. This file
    # should be generated ahead of time using `faiss_index.save_local(path)`.
    faiss_index_path: Path | None = Field(None, env="FAISS_INDEX_PATH")

    # Whether to enable ClamAV scanning on uploaded files. This requires
    # clamd or clamscan to be installed. Disabled by default.
    clamav_enabled: bool = Field(False, env="CLAMAV_ENABLED")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """Return a cached instance of application settings.

    Pydantic caches models by identity; using an LRU cache ensures that the
    same Settings instance is reused across imports and threads.
    """
    return Settings()


# A module‑level instance that can be imported directly. Do not mutate
# attributes on this object; override settings via environment variables or
# create a new instance via `get_settings()` instead.
settings = get_settings()
