"""Fetch pull requests and issues (with their discussions) from the GitHub GraphQL API.

Lists are ordered by last update, newest first, so the same code serves a first
import (stop after `limit` items) and an incremental sync (stop at `since`).
`fetch_item` loads a single PR or issue on demand, for history older than the import.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Iterator
from functools import cache

import httpx

from .config import parse_repo

API = "https://api.github.com/graphql"

_COMMENTS = "comments(first: 30) { nodes { author { login } body } }"

PR_FIELDS = f"""
  number title body state url createdAt mergedAt updatedAt
  author {{ login }}
  mergeCommit {{ oid }}
  commits(first: 50) {{ nodes {{ commit {{ oid }} }} }}
  closingIssuesReferences(first: 10) {{ nodes {{ number }} }}
  files(first: 50) {{ nodes {{ path }} }}
  {_COMMENTS}
  reviews(first: 20) {{
    nodes {{ author {{ login }} body comments(first: 20) {{ nodes {{ path body }} }} }}
  }}
"""

ISSUE_FIELDS = f"""
  number title body state url createdAt closedAt updatedAt
  author {{ login }}
  {_COMMENTS}
"""

PR_QUERY = f"""
query($owner: String!, $name: String!, $cursor: String, $page: Int!) {{
  repository(owner: $owner, name: $name) {{
    pullRequests(first: $page, after: $cursor, orderBy: {{field: UPDATED_AT, direction: DESC}}) {{
      pageInfo {{ hasNextPage endCursor }}
      nodes {{ {PR_FIELDS} }}
    }}
  }}
}}
"""

ISSUE_QUERY = f"""
query($owner: String!, $name: String!, $cursor: String, $page: Int!) {{
  repository(owner: $owner, name: $name) {{
    issues(first: $page, after: $cursor, orderBy: {{field: UPDATED_AT, direction: DESC}}) {{
      pageInfo {{ hasNextPage endCursor }}
      nodes {{ {ISSUE_FIELDS} }}
    }}
  }}
}}
"""

ITEM_QUERY = f"""
query($owner: String!, $name: String!, $number: Int!) {{
  repository(owner: $owner, name: $name) {{
    issueOrPullRequest(number: $number) {{
      __typename
      ... on PullRequest {{ {PR_FIELDS} }}
      ... on Issue {{ {ISSUE_FIELDS} }}
    }}
  }}
}}
"""


@cache
def _token() -> str:
    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if token:
        return token
    try:
        return subprocess.run(
            ["gh", "auth", "token"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "No GitHub token. Set GITHUB_TOKEN or log in with `gh auth login`."
        ) from exc


def _client(timeout: float = 60) -> httpx.Client:
    headers = {"Authorization": f"Bearer {_token()}", "User-Agent": "bllame"}
    return httpx.Client(headers=headers, timeout=timeout)


def _query(client: httpx.Client, query: str, variables: dict) -> dict:
    for attempt in range(4):
        resp = client.post(API, json={"query": query, "variables": variables})
        if resp.status_code in (502, 503, 504) or (resp.status_code == 403 and attempt < 3):
            time.sleep(2**attempt)
            continue
        resp.raise_for_status()
        data = resp.json()
        if data.get("errors"):
            raise RuntimeError(f"GitHub GraphQL error: {data['errors'][0].get('message')}")
        return data["data"]
    resp.raise_for_status()
    raise RuntimeError("GitHub API kept failing")


def _paginate(repo: str, query: str, key: str, limit: int, since: str | None, page: int) -> Iterator[dict]:
    owner, name = parse_repo(repo)
    cursor, seen = None, 0
    with _client() as client:
        while True:
            conn = _query(client, query, {"owner": owner, "name": name, "cursor": cursor, "page": page})
            conn = conn["repository"][key]
            for node in conn["nodes"]:
                if since and node["updatedAt"] <= since:
                    return
                yield node
                seen += 1
                if seen >= limit:
                    return
            if not conn["pageInfo"]["hasNextPage"]:
                return
            cursor = conn["pageInfo"]["endCursor"]


def _login(node: dict | None) -> str:
    return (node or {}).get("login") or "ghost"


def _discussion(node: dict) -> str:
    parts = []
    for c in node.get("comments", {}).get("nodes", []):
        if c["body"].strip():
            parts.append(f"@{_login(c['author'])}: {c['body'].strip()}")
    for r in node.get("reviews", {}).get("nodes", []):
        if r["body"].strip():
            parts.append(f"@{_login(r['author'])} (review): {r['body'].strip()}")
        for rc in r["comments"]["nodes"]:
            if rc["body"].strip():
                parts.append(f"@{_login(r['author'])} on {rc['path']}: {rc['body'].strip()}")
    return "\n\n".join(parts)


def _pr(n: dict) -> dict:
    return {
        "number": n["number"],
        "title": n["title"],
        "body": n["body"] or "",
        "state": n["state"],
        "url": n["url"],
        "author": _login(n["author"]),
        "created_at": n["createdAt"],
        "merged_at": n["mergedAt"],
        "updated_at": n["updatedAt"],
        "merge_sha": (n["mergeCommit"] or {}).get("oid"),
        "commit_shas": [c["commit"]["oid"] for c in n["commits"]["nodes"]],
        "closes": [i["number"] for i in n["closingIssuesReferences"]["nodes"]],
        "files": [f["path"] for f in (n["files"] or {}).get("nodes", [])],
        "discussion": _discussion(n),
    }


def _issue(n: dict) -> dict:
    return {
        "number": n["number"],
        "title": n["title"],
        "body": n["body"] or "",
        "state": n["state"],
        "url": n["url"],
        "author": _login(n["author"]),
        "created_at": n["createdAt"],
        "closed_at": n["closedAt"],
        "updated_at": n["updatedAt"],
        "discussion": _discussion(n),
    }


def fetch_prs(repo: str, limit: int = 10_000, since: str | None = None) -> Iterator[dict]:
    for n in _paginate(repo, PR_QUERY, "pullRequests", limit, since, page=25):
        yield _pr(n)


def fetch_issues(repo: str, limit: int = 10_000, since: str | None = None) -> Iterator[dict]:
    for n in _paginate(repo, ISSUE_QUERY, "issues", limit, since, page=50):
        yield _issue(n)


def fetch_item(repo: str, number: int) -> tuple[str, dict] | None:
    """One PR or issue by number (they share numbering). Returns ("pr"|"issue", item)."""
    owner, name = parse_repo(repo)
    with _client(timeout=30) as client:
        try:
            data = _query(client, ITEM_QUERY, {"owner": owner, "name": name, "number": number})
        except (RuntimeError, httpx.HTTPError):  # e.g. "Could not resolve to an issue or pull request"
            return None
    node = data["repository"]["issueOrPullRequest"]
    if not node:
        return None
    return ("pr", _pr(node)) if node["__typename"] == "PullRequest" else ("issue", _issue(node))
