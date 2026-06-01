"""FastAPI application exposing the memory-service HTTP contract."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from .config import settings
from .db import Database
from .memory_store import MemoryStore
from .models import (
    MemoriesResponse,
    MemoryOut,
    RecallRequest,
    RecallResponse,
    SearchRequest,
    SearchResponse,
    TurnRequest,
    TurnResponse,
)
from .recall import Recall

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("memory.api")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    db = Database(settings.db_path)
    state["db"] = db
    state["store"] = MemoryStore(db)
    state["recall"] = Recall(db)
    log.info(
        "ready: extraction=%s embeddings=%s db=%s",
        settings.extraction_provider,
        settings.embedding_provider,
        settings.db_path,
    )
    yield
    db.close()


app = FastAPI(title="memory-service", version="1.1.0", lifespan=lifespan)


def auth(authorization: str | None = Header(default=None)) -> None:
    if not settings.auth_token:
        return
    expected = f"Bearer {settings.auth_token}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="invalid or missing bearer token")


@app.middleware("http")
async def limit_body(request: Request, call_next):
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > settings.request_max_bytes:
        return JSONResponse(status_code=413, content={"detail": "payload too large"})
    return await call_next(request)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "internal error"})


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/turns", response_model=TurnResponse, status_code=201, dependencies=[Depends(auth)])
def post_turn(req: TurnRequest) -> TurnResponse:
    turn_id = state["store"].add_turn(req)
    return TurnResponse(id=turn_id)


@app.post("/recall", response_model=RecallResponse, dependencies=[Depends(auth)])
def post_recall(req: RecallRequest) -> RecallResponse:
    result = state["recall"].recall(
        req.query, req.user_id, req.session_id, req.max_tokens
    )
    return RecallResponse(**result)


@app.post("/search", response_model=SearchResponse, dependencies=[Depends(auth)])
def post_search(req: SearchRequest) -> SearchResponse:
    results = state["recall"].search(req.query, req.user_id, req.session_id, req.limit)
    return SearchResponse(results=results)


@app.get("/users/{user_id}/memories", response_model=MemoriesResponse, dependencies=[Depends(auth)])
def get_memories(user_id: str) -> MemoriesResponse:
    rows = state["store"].get_user_memories(user_id)
    memories = [
        MemoryOut(
            id=r["id"],
            type=r["type"],
            subject=r["subject"],
            key=r["key"],
            value=r["value"],
            confidence=r["confidence"],
            source_session=r["source_session"],
            source_turn=r["source_turn"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
            supersedes=r["supersedes"],
            active=bool(r["active"]),
        )
        for r in rows
    ]
    return MemoriesResponse(memories=memories)


@app.delete("/sessions/{session_id}", status_code=204, dependencies=[Depends(auth)])
def delete_session(session_id: str) -> Response:
    state["store"].delete_session(session_id)
    return Response(status_code=204)


@app.delete("/users/{user_id}", status_code=204, dependencies=[Depends(auth)])
def delete_user(user_id: str) -> Response:
    state["store"].delete_user(user_id)
    return Response(status_code=204)
