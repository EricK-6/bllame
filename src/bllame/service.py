"""Shared helpers for the HTTP API, the MCP server and the CLI."""

from __future__ import annotations

import threading

from . import store
from .config import parse_repo, settings

_sync_lock = threading.Lock()


def resolve_repo(repo: str | None) -> str:
    """Use the given repo, else BLLAME_REPO, else the only indexed repo."""
    if repo:
        owner, name = parse_repo(repo)
        return f"{owner}/{name}"
    if settings.default_repo:
        return resolve_repo(settings.default_repo)
    repos = store.indexed_repos(store.connect())
    if len(repos) == 1:
        return repos[0]
    if not repos:
        raise ValueError("No repository is indexed yet. Run `bllame ingest owner/name` first.")
    raise ValueError(
        f"Several repositories are indexed ({', '.join(repos)}). Pick one with --repo, "
        f"e.g. --repo {repos[0]}, or set BLLAME_REPO."
    )


def require_indexed(repo: str) -> None:
    if repo not in store.indexed_repos(store.connect()):
        raise ValueError(f"{repo} is not indexed yet. Run `bllame ingest {repo}` first.")


def sync(repo: str, limit: int = 600, progress=lambda _m: None) -> dict:
    """Incremental ingest, one at a time (n8n's schedule and a webhook may overlap)."""
    from .ingest import ingest

    if not _sync_lock.acquire(timeout=1):
        return {"repo": repo, "skipped": "a sync is already running", "new_items": 0}
    try:
        return ingest(repo, limit=limit, progress=progress).as_dict()
    finally:
        _sync_lock.release()


def format_answer(state: dict) -> str:
    """Answer plus a numbered source list, as Markdown."""
    lines = [state.get("answer", "").strip(), "", "Sources:"]
    for s in state.get("sources", []):
        mark = "" if s["cited"] else " (not cited)"
        lines.append(f"[{s['n']}] {s['kind']} {s['date']} {s['title']} {s['url']}{mark}")
    return "\n".join(lines)
