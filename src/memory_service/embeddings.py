"""Embedding provider abstraction.

Talks to OpenAI or Voyage over plain HTTP (no heavyweight SDKs to drift).
When no embedding key is configured this returns None for every vector, which
the recall layer treats as a signal to fall back to BM25-only retrieval.
"""

from __future__ import annotations

import logging
import struct
from typing import Optional

import httpx

from .config import settings

log = logging.getLogger("memory.embeddings")


def pack(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def unpack(blob: bytes) -> list[float]:
    n = len(blob) // 4
    return list(struct.unpack(f"{n}f", blob))


class Embedder:
    def __init__(self) -> None:
        self.provider = settings.embedding_provider
        self.model = settings.embedding_model
        self.dim = settings.embedding_dim
        self.enabled = settings.embeddings_enabled

    def embed(self, texts: list[str]) -> list[Optional[list[float]]]:
        """Return one vector per input, or all None if embeddings are off/failing."""
        if not self.enabled or not texts:
            return [None] * len(texts)
        cleaned = [t if t.strip() else " " for t in texts]
        try:
            if self.provider == "openai":
                return self._openai(cleaned)
            if self.provider == "voyage":
                return self._voyage(cleaned)
        except Exception as exc:  # network/auth/quota — degrade, never crash
            log.warning("embedding call failed (%s); falling back to BM25-only", exc)
        return [None] * len(texts)

    def embed_one(self, text: str) -> Optional[list[float]]:
        return self.embed([text])[0]

    def _openai(self, texts: list[str]) -> list[list[float]]:
        resp = httpx.post(
            f"{settings.openai_base}/embeddings",
            headers={"Authorization": f"Bearer {settings.openai_api_key}"},
            json={"model": self.model, "input": texts},
            timeout=settings.llm_timeout,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]

    def _voyage(self, texts: list[str]) -> list[list[float]]:
        resp = httpx.post(
            f"{settings.voyage_base}/embeddings",
            headers={"Authorization": f"Bearer {settings.voyage_api_key}"},
            json={"model": self.model, "input": texts},
            timeout=settings.llm_timeout,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]


embedder = Embedder()
