"""Pydantic request/response models matching the HTTP contract.

Models are deliberately lenient on inputs (extra fields ignored, unknown
roles tolerated) so the service stays up on odd-but-valid payloads, while
still rejecting structurally broken bodies with a 422.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class Message(BaseModel):
    model_config = {"extra": "ignore"}

    role: str = "user"
    content: str = ""
    name: Optional[str] = None

    @field_validator("content", mode="before")
    @classmethod
    def _coerce_content(cls, v: Any) -> str:
        if v is None:
            return ""
        if not isinstance(v, str):
            return str(v)
        return v


class TurnRequest(BaseModel):
    model_config = {"extra": "ignore"}

    session_id: str
    user_id: Optional[str] = None
    messages: list[Message] = Field(default_factory=list)
    timestamp: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TurnResponse(BaseModel):
    id: str


class RecallRequest(BaseModel):
    model_config = {"extra": "ignore"}

    query: str = ""
    session_id: str
    user_id: Optional[str] = None
    max_tokens: int = 1024


class Citation(BaseModel):
    turn_id: str
    score: float
    snippet: str


class RecallResponse(BaseModel):
    context: str
    citations: list[Citation]


class SearchRequest(BaseModel):
    model_config = {"extra": "ignore"}

    query: str = ""
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    limit: int = 10


class SearchResult(BaseModel):
    content: str
    score: float
    session_id: Optional[str]
    timestamp: Optional[str]
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    results: list[SearchResult]


class MemoryOut(BaseModel):
    id: str
    type: str
    subject: str = "user"
    key: str
    value: str
    confidence: float
    source_session: Optional[str]
    source_turn: Optional[str]
    created_at: str
    updated_at: str
    supersedes: Optional[str]
    active: bool


class MemoriesResponse(BaseModel):
    memories: list[MemoryOut]
