r"""
src/server.py — FastAPI + Uvicorn web server for the RAG chatbot with Supabase Auth,
STM/LTM, and per-user Voice & Document uploads.

Run from the PROJECT ROOT:
    $env:HF_HUB_OFFLINE = "1"
    .\.venv\Scripts\python.exe -m src.server
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
import uvicorn
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from langsmith import trace
from pydantic import BaseModel
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from src.config import OLLAMA_CHAT_MODEL, SUPABASE_ANON_KEY, SUPABASE_URL
from src.ingestion import SUPPORTED_EXTENSIONS, UserUploadManager
from src.memory import LongTermMemoryStore
from src.rag_pipeline import RagPipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"

_pipeline: RagPipeline | None = None
_ltm_store = LongTermMemoryStore()
_upload_manager = UserUploadManager()
_http_client = httpx.AsyncClient(timeout=15.0)


def _get_pipeline() -> RagPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RagPipeline(fetch_k=10, top_k=5)
    return _pipeline


def _safe_json(resp: httpx.Response) -> dict[str, Any]:
    try:
        return resp.json()
    except Exception:
        return {"error": resp.text or f"HTTP {resp.status_code}"}


def _supabase_headers(access_token: str | None = None) -> dict[str, str]:
    headers = {
        "apikey": SUPABASE_ANON_KEY,
        "Content-Type": "application/json",
    }
    if access_token:
        headers["Authorization"] = f"Bearer {access_token}"
    return headers


def _extract_bearer(request: Request) -> str | None:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    return None


async def _verify_supabase_user(token: str | None) -> dict[str, Any] | None:
    if not token or not SUPABASE_URL or not SUPABASE_ANON_KEY:
        return None
    resp = await _http_client.get(
        f"{SUPABASE_URL}/auth/v1/user",
        headers=_supabase_headers(token),
    )
    if resp.status_code != 200:
        return None
    data = _safe_json(resp)
    return {"id": data.get("id"), "email": data.get("email")}


async def require_user(request: Request) -> dict[str, Any]:
    user = await _verify_supabase_user(_extract_bearer(request))
    if not user or not user.get("id"):
        raise HTTPException(status_code=401, detail="Please sign in to continue.")
    return user


class AuthCredentials(BaseModel):
    email: str
    password: str


class SaveLtmRequest(BaseModel):
    history: list[dict[str, Any]] = []


class ChatRequest(BaseModel):
    query: str
    history: list[dict[str, Any]] | None = None
    scope: Literal["all", "course", "uploads"] = "all"
    stream: bool = True
    structured: bool = False


app = FastAPI(title="LLM Evals TA")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model": OLLAMA_CHAT_MODEL,
        "auth_enabled": bool(SUPABASE_URL and SUPABASE_ANON_KEY),
        "supabase_url": SUPABASE_URL,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
    }


@app.post("/api/auth/signup")
async def auth_signup(body: AuthCredentials):
    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
        return JSONResponse({"error": "Supabase is not configured on the server."}, status_code=500)
    email = body.email.strip()
    if not email or len(body.password) < 6:
        return JSONResponse(
            {"error": "Please provide a valid email and a password of at least 6 characters."},
            status_code=400,
        )

    resp = await _http_client.post(
        f"{SUPABASE_URL}/auth/v1/signup",
        headers=_supabase_headers(),
        json={"email": email, "password": body.password},
    )
    data = _safe_json(resp)
    if resp.status_code >= 400:
        msg = data.get("msg") or data.get("error_description") or data.get("error") or "Sign up failed."
        return JSONResponse({"error": msg}, status_code=resp.status_code)

    access_token = data.get("access_token")
    user = data.get("user") or {}
    return {
        "access_token": access_token,
        "user": {"id": user.get("id"), "email": user.get("email") or email},
        "needs_email_confirm": access_token is None,
    }


@app.post("/api/auth/login")
async def auth_login(body: AuthCredentials):
    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
        return JSONResponse({"error": "Supabase is not configured on the server."}, status_code=500)
    email = body.email.strip()
    if not email or not body.password:
        return JSONResponse({"error": "Email and password are required."}, status_code=400)

    resp = await _http_client.post(
        f"{SUPABASE_URL}/auth/v1/token?grant_type=password",
        headers=_supabase_headers(),
        json={"email": email, "password": body.password},
    )
    data = _safe_json(resp)
    if resp.status_code >= 400:
        msg = data.get("error_description") or data.get("msg") or data.get("error") or "Invalid email or password."
        return JSONResponse({"error": msg}, status_code=resp.status_code)

    user = data.get("user") or {}
    return {
        "access_token": data.get("access_token"),
        "user": {"id": user.get("id"), "email": user.get("email") or email},
    }


@app.get("/api/auth/me")
async def auth_me(user: dict[str, Any] = Depends(require_user)):
    return {"user": user}


@app.post("/api/auth/logout")
async def auth_logout(request: Request):
    token = _extract_bearer(request)
    if token and SUPABASE_URL and SUPABASE_ANON_KEY:
        await _http_client.post(
            f"{SUPABASE_URL}/auth/v1/logout",
            headers=_supabase_headers(token),
        )
    return {"ok": True}


@app.post("/api/ltm/save")
async def save_ltm(body: SaveLtmRequest, user: dict[str, Any] = Depends(require_user)):
    if len(body.history) < 2:
        return {"ok": True, "skipped": True}
    await run_in_threadpool(_ltm_store.update_from_history, user["id"], body.history)
    return {"ok": True}


@app.get("/api/files")
async def list_files(user: dict[str, Any] = Depends(require_user)):
    files = await run_in_threadpool(_upload_manager.list_files, user["id"])
    return {"files": files}


@app.post("/api/files/upload")
async def upload_file(
    file: UploadFile = File(...),
    user: dict[str, Any] = Depends(require_user),
):
    filename = file.filename or "upload.txt"
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        entry = await run_in_threadpool(
            _upload_manager.ingest_bytes, user["id"], filename, content
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"file": entry}


@app.delete("/api/files/{file_id}")
async def delete_file(file_id: str, user: dict[str, Any] = Depends(require_user)):
    deleted = await run_in_threadpool(_upload_manager.delete_file, user["id"], file_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="File not found.")
    return {"ok": True}


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/chat")
async def chat(body: ChatRequest, user: dict[str, Any] = Depends(require_user)):
    query = body.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Empty query")

    user_id = user["id"]
    rag = await run_in_threadpool(_get_pipeline)

    if not body.stream:
        started = time.perf_counter()
        if body.structured:
            result = await run_in_threadpool(
                rag.invoke_structured,
                query,
                body.history,
                user_id,
                True,
                body.scope,
                langsmith_extra={"metadata": {"user_id": user_id, "scope": body.scope, "structured": True}},
            )
            latency = time.perf_counter() - started
            return {
                "answer": result["answer"],
                "structured": result["structured"],
                "context": result["context"],
                "latency": latency,
                "ttft": None,
            }

        result = await run_in_threadpool(
            rag.invoke,
            query,
            body.history,
            user_id,
            True,
            body.scope,
            langsmith_extra={"metadata": {"user_id": user_id, "scope": body.scope}},
        )
        latency = time.perf_counter() - started
        return {
            "answer": result["answer"],
            "context": result["context"],
            "latency": latency,
            "ttft": None,
        }

    async def event_stream():
        started = time.perf_counter()
        collected: list[str] = []
        with trace(
            "RagPipeline",
            run_type="chain",
            inputs={"query": query, "scope": body.scope, "structured": body.structured},
            metadata={"user_id": user_id, "scope": body.scope, "structured": body.structured},
        ) as ls_run:
            try:
                if body.structured:
                    result = await run_in_threadpool(
                        rag.invoke_structured,
                        query,
                        body.history,
                        user_id,
                        True,
                        body.scope,
                    )
                    yield _sse(
                        "meta",
                        {
                            "context": result["context"],
                            "small_talk": False,
                        },
                    )
                    yield _sse("structured", result["structured"])
                    ttft = time.perf_counter() - started
                    yield _sse("token", {"text": result["answer"]})
                    latency = time.perf_counter() - started
                    ls_run.end(
                        outputs={
                            "query": query,
                            "rewritten_query": result.get("rewritten_query", query),
                            "context": result["context"],
                            "answer": result["answer"],
                            "structured": result["structured"],
                        }
                    )
                    yield _sse("done", {"latency": latency, "ttft": ttft})
                    return

                prepared, token_iter = await run_in_threadpool(
                    rag.stream,
                    query,
                    body.history,
                    user_id,
                    True,
                    body.scope,
                )
                yield _sse(
                    "meta",
                    {
                        "context": prepared["context"],
                        "small_talk": prepared.get("small_talk_answer") is not None,
                    },
                )
                ttft: float | None = None
                async for piece in iterate_in_threadpool(token_iter):
                    if ttft is None:
                        ttft = time.perf_counter() - started
                    collected.append(piece)
                    yield _sse("token", {"text": piece})
                latency = time.perf_counter() - started
                ls_run.end(
                    outputs={
                        "query": query,
                        "rewritten_query": prepared.get("rewritten_query", query),
                        "context": prepared["context"],
                        "answer": "".join(collected),
                    }
                )
                yield _sse("done", {"latency": latency, "ttft": ttft})
            except Exception as exc:
                ls_run.end(error=str(exc))
                yield _sse("error", {"message": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/chat/structured")
async def chat_structured(body: ChatRequest, user: dict[str, Any] = Depends(require_user)):
    """Dedicated endpoint returning a Claude-style StructuredAnswer JSON payload."""
    query = body.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Empty query")

    user_id = user["id"]
    rag = await run_in_threadpool(_get_pipeline)
    started = time.perf_counter()
    result = await run_in_threadpool(
        rag.invoke_structured,
        query,
        body.history,
        user_id,
        True,
        body.scope,
        langsmith_extra={"metadata": {"user_id": user_id, "scope": body.scope, "structured": True}},
    )
    latency = time.perf_counter() - started
    return {
        "answer": result["answer"],
        "structured": result["structured"],
        "context": result["context"],
        "latency": latency,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
