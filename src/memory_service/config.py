"""Runtime configuration, resolved from environment variables.

Everything has a sane default so the service boots with zero configuration.
API keys are optional: without them the service degrades to rule-based
extraction and BM25-only retrieval instead of failing.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

log = logging.getLogger("memory.config")

_EXTRACTION_PROVIDERS = {"anthropic", "openai", "rule_based"}
_EMBEDDING_PROVIDERS = {"openai", "voyage", "none"}


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _resolve_extraction_provider() -> str:
    """Pick the extraction backend from explicit config or available keys.

    An explicit value is only honored if it's a known provider — this guards
    against a misconfigured env var (e.g. a key pasted into EXTRACTION_PROVIDER)
    becoming the provider and leaking into logs.
    """
    explicit = _env("EXTRACTION_PROVIDER").lower()
    if explicit in _EXTRACTION_PROVIDERS:
        return explicit
    if explicit:
        log.warning("ignoring unrecognized EXTRACTION_PROVIDER; auto-detecting from keys")
    if _env("ANTHROPIC_API_KEY"):
        return "anthropic"
    if _env("OPENAI_API_KEY"):
        return "openai"
    return "rule_based"


def _resolve_embedding_provider() -> str:
    explicit = _env("EMBEDDING_PROVIDER").lower()
    if explicit in _EMBEDDING_PROVIDERS:
        return explicit
    if explicit:
        log.warning("ignoring unrecognized EMBEDDING_PROVIDER; auto-detecting from keys")
    if _env("OPENAI_API_KEY"):
        return "openai"
    if _env("VOYAGE_API_KEY"):
        return "voyage"
    return "none"


_DEFAULT_MODELS = {
    "anthropic": "claude-haiku-4-5",
    "openai": "gpt-4o-mini",
}

_DEFAULT_EMBED_MODELS = {
    "openai": ("text-embedding-3-small", 1536),
    "voyage": ("voyage-3-lite", 512),
}


@dataclass
class Settings:
    db_path: str = field(default_factory=lambda: _env("DB_PATH", "/data/memory.db"))
    auth_token: str = field(default_factory=lambda: _env("MEMORY_AUTH_TOKEN"))

    extraction_provider: str = field(default_factory=_resolve_extraction_provider)
    embedding_provider: str = field(default_factory=_resolve_embedding_provider)

    anthropic_api_key: str = field(default_factory=lambda: _env("ANTHROPIC_API_KEY"))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    voyage_api_key: str = field(default_factory=lambda: _env("VOYAGE_API_KEY"))

    anthropic_base: str = field(default_factory=lambda: _env("ANTHROPIC_BASE_URL", "https://api.anthropic.com"))
    openai_base: str = field(default_factory=lambda: _env("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    voyage_base: str = field(default_factory=lambda: _env("VOYAGE_BASE_URL", "https://api.voyageai.com/v1"))

    extraction_model: str = ""
    embedding_model: str = ""
    embedding_dim: int = 1536

    llm_timeout: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT", "45")))
    request_max_bytes: int = field(default_factory=lambda: int(_env("REQUEST_MAX_BYTES", str(2 * 1024 * 1024))))

    def __post_init__(self) -> None:
        self.extraction_model = _env("EXTRACTION_MODEL") or _DEFAULT_MODELS.get(
            self.extraction_provider, ""
        )
        if self.embedding_provider in _DEFAULT_EMBED_MODELS:
            default_model, default_dim = _DEFAULT_EMBED_MODELS[self.embedding_provider]
            self.embedding_model = _env("EMBEDDING_MODEL") or default_model
            self.embedding_dim = int(_env("EMBEDDING_DIM", str(default_dim)))

    @property
    def llm_extraction_enabled(self) -> bool:
        return self.extraction_provider in ("anthropic", "openai")

    @property
    def embeddings_enabled(self) -> bool:
        return self.embedding_provider in ("openai", "voyage")


settings = Settings()
