"""MCP server: lets Claude Code, Claude Desktop, Cursor and other MCP clients use bLLaMe.

Run with `bllame mcp` (stdio). Nothing here may print to stdout: that is the protocol channel.
"""

from __future__ import annotations

import logging

from mcp.server.mcpserver import MCPServer

from . import agent, gitlocal, service, store

mcp = MCPServer(
    name="bllame",
    instructions=(
        "bLLaMe answers why code is the way it is, from a repository's commits, pull requests "
        "and issues. Use `why` for a full investigation (slow: runs a local model, 20-60 s). "
        "Use `file_history` or `find_discussions` for quick lookups without a model."
    ),
)


def _repo(repo: str | None) -> str:
    r = service.resolve_repo(repo)
    service.require_indexed(r)
    return r


@mcp.tool()
def why(question: str, repo: str | None = None) -> str:
    """Investigate why code is the way it is. Follows commits, the PRs that merged them and the
    issues behind them, then answers with numbered citations and links.

    Args:
        question: e.g. "Why does `get_terminal_size` fall back to 80 columns?"
        repo: GitHub "owner/name"; optional when only one repo is indexed.
    """
    state = agent.investigate(_repo(repo), question)
    return service.format_answer(state)


@mcp.tool()
def file_history(path: str, repo: str | None = None, limit: int = 10) -> str:
    """Recent commits that changed a file, each with the pull request that merged it.

    Args:
        path: path in the repository, e.g. "src/click/core.py"
        repo: GitHub "owner/name"; optional when only one repo is indexed.
        limit: how many commits to list (max 30).
    """
    r = _repo(repo)
    conn = store.connect()
    shas = store.commits_touching(conn, r, path, limit=min(limit, 30))
    if not shas:
        matches = [f for f in gitlocal.ls_files(r) if f.endswith(path)]
        hint = f" Did you mean: {', '.join(matches[:5])}?" if matches else ""
        return f"No commits found for {path} in {r}.{hint}"
    lines = []
    for sha in shas:
        c = store.commit(conn, r, sha)
        prs = store.prs_for_commit(conn, r, sha)
        pr = f" (PR #{prs[0]}: https://github.com/{r}/pull/{prs[0]})" if prs else ""
        lines.append(f"{c['date'][:10]} {sha[:8]} {c['author']}: {c['subject']}{pr}")
    return "\n".join(lines)


@mcp.tool()
def find_discussions(query: str, repo: str | None = None, k: int = 6) -> str:
    """Semantic search over commit messages, pull requests and issues (no model call, fast).

    Args:
        query: what to look for, e.g. "why default values are hidden in help output"
        repo: GitHub "owner/name"; optional when only one repo is indexed.
        k: number of results (max 15).
    """
    r = _repo(repo)
    hits = store.vectorstore(r).similarity_search_with_score(query, k=min(k, 15) * 2)
    seen, lines = set(), []
    for doc, distance in hits:
        m = doc.metadata
        if m["ref"] in seen:
            continue
        seen.add(m["ref"])
        snippet = doc.page_content.split("\n", 2)[-1][:240].replace("\n", " ")
        lines.append(f"- [{m['kind']} {m['date'][:10]}] {m['title']} ({1 - distance:.2f})\n  {m['url']}\n  {snippet}")
        if len(lines) >= k:
            break
    return "\n".join(lines) or "Nothing found."


@mcp.tool()
def list_repos() -> str:
    """Repositories bLLaMe has indexed, with counts and last sync time."""
    conn = store.connect()
    rows = [store.stats(conn, r) for r in store.indexed_repos(conn)]
    return "\n".join(
        f"{s['repo']}: {s['commits']} commits, {s['pull_requests']} PRs, {s['issues']} issues "
        f"(synced {s['prs_synced_at'] or 'never'})"
        for s in rows
    ) or "No repositories indexed yet."


def run() -> None:
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per Ollama call is noise
    mcp.run()  # stdio
