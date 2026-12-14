"""HTTP API and web UI. n8n talks to these endpoints; the browser UI streams investigations."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from . import agent, service, store
from .config import settings

app = FastAPI(title="bLLaMe", description="Ask why your code is the way it is.")
WEB = Path(__file__).parent / "web"


class Ask(BaseModel):
    question: str
    repo: str | None = None


class SyncRequest(BaseModel):
    repo: str | None = None


def _repo(repo: str | None) -> str:
    try:
        r = service.resolve_repo(repo)
        service.require_indexed(r)
        return r
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/api/health")
def health() -> dict:
    try:
        tags = httpx.get(f"{settings.ollama_url}/api/tags", timeout=3).json()
        models = [m["name"] for m in tags.get("models", [])]
    except httpx.HTTPError:
        models = None
    return {
        "ok": models is not None,
        "ollama": "up" if models is not None else "down",
        "chat_model": settings.chat_model,
        "chat_model_ready": bool(models) and any(m.startswith(settings.chat_model) for m in models),
        "repos": store.indexed_repos(store.connect()),
    }


@app.get("/api/repos")
def repos() -> list[dict]:
    conn = store.connect()
    return [store.stats(conn, r) for r in store.indexed_repos(conn)]


@app.get("/api/activity")
def activity(repo: str | None = None) -> dict:
    """Commits, PRs and issues per month: the web UI draws the repository's history from it."""
    return store.activity(store.connect(), _repo(repo))


@app.post("/api/ask")
def ask_stream(body: Ask) -> StreamingResponse:
    """Server-sent events: `step` for each investigation step, `token` while the answer is
    written, then `done` with the answer and sources."""
    repo = _repo(body.repo)

    def events():
        try:
            for kind, data in agent.investigate_stream(repo, body.question):
                if kind == "done":
                    data = {"answer": data.get("answer", ""), "sources": data.get("sources", [])}
                yield f"event: {kind}\ndata: {json.dumps(data)}\n\n"
        except Exception as exc:  # report it in the stream; the HTTP status is already sent
            yield f"event: error\ndata: {json.dumps({'message': str(exc)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/api/ask/sync")
def ask(body: Ask) -> dict:
    """The whole investigation in one JSON response (for n8n, scripts and evals)."""
    repo = _repo(body.repo)
    state = agent.investigate(repo, body.question)
    return {
        "repo": repo,
        "question": body.question,
        "answer": state.get("answer", ""),
        "sources": state.get("sources", []),
        "trail": [{"node": t["node"], "message": t["message"]} for t in state.get("trail", [])],
        "markdown": service.format_answer(state),
    }


@app.post("/api/sync")
def sync(body: SyncRequest | None = None) -> dict:
    """Pull new commits, PRs and issues into the index. n8n calls this on a schedule."""
    repo = _repo(body.repo if body else None)
    return service.sync(repo)


@app.post("/api/github/webhook", status_code=202)
async def github_webhook(request: Request) -> dict:
    """Receives a GitHub event (forwarded by n8n) and syncs that repo in the background."""
    payload = await request.json()
    full_name = (payload.get("repository") or {}).get("full_name")
    if not full_name:
        raise HTTPException(400, "payload has no repository.full_name")
    if full_name not in store.indexed_repos(store.connect()):
        return {"accepted": False, "reason": f"{full_name} is not indexed"}
    threading.Thread(target=service.sync, args=(full_name,), daemon=True).start()
    return {"accepted": True, "repo": full_name}
