"""Build the index: clone, read history and GitHub discussions, store links, embed text.

Every run is incremental: commits after the last indexed HEAD, and PRs or issues
updated since the last sync. The first run simply has nothing to start from.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from langchain_core.documents import Document

from . import github, gitlocal, store
from .config import parse_repo

CHUNK_CHARS = 1500
EMBED_BATCH = 64

Progress = Callable[[str], None]


@dataclass
class IngestReport:
    repo: str
    commits: int = 0
    prs: int = 0
    issues: int = 0
    chunks: int = 0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return self.__dict__ | {"new_items": self.commits + self.prs + self.issues}


def clean(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text or "", flags=re.S)  # PR template comments
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk(header: str, text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Split on paragraphs; repeat the header in every chunk so each one stands alone."""
    text = clean(text)
    if not text:
        return [header]
    chunks, current = [], ""
    for para in text.split("\n\n"):
        while len(para) > size:  # one giant paragraph (a log dump, usually)
            chunks.append(para[:size])
            para = para[size:]
        if len(current) + len(para) > size and current:
            chunks.append(current)
            current = ""
        current += para + "\n\n"
    if current.strip():
        chunks.append(current)
    return [f"{header}\n\n{c.strip()}" for c in chunks]


def _url(repo: str, kind: str, ident: str | int) -> str:
    owner, name = parse_repo(repo)
    path = {"commit": "commit", "pr": "pull", "issue": "issues"}[kind]
    return f"https://github.com/{owner}/{name}/{path}/{ident}"


def commit_docs(repo: str, c: gitlocal.Commit) -> list[Document]:
    files = ", ".join(c.files[:15]) + (f" (+{len(c.files) - 15} more)" if len(c.files) > 15 else "")
    text = f"Commit {c.sha[:8]} by {c.author} on {c.date[:10]}: {c.subject}\n\n{c.body}\n\nFiles: {files}"
    meta = {
        "kind": "commit", "ref": f"commit:{c.sha}", "title": c.subject, "date": c.date,
        "url": _url(repo, "commit", c.sha),
    }
    return [Document(page_content=text[:CHUNK_CHARS * 2], metadata=meta)]


def pr_docs(repo: str, pr: dict) -> list[Document]:
    status = f"merged {pr['merged_at'][:10]}" if pr["merged_at"] else pr["state"].lower()
    header = f"Pull request #{pr['number']}: {pr['title']} (by @{pr['author']}, {status})"
    meta = {
        "kind": "pr", "ref": f"pr:{pr['number']}", "title": pr["title"],
        "date": pr["merged_at"] or pr["created_at"], "url": pr["url"],
    }
    body = pr["body"] + ("\n\nDiscussion:\n\n" + pr["discussion"] if pr["discussion"] else "")
    return [Document(page_content=t, metadata=meta) for t in chunk(header, body)]


def issue_docs(repo: str, issue: dict) -> list[Document]:
    header = f"Issue #{issue['number']}: {issue['title']} (by @{issue['author']}, {issue['state'].lower()})"
    meta = {
        "kind": "issue", "ref": f"issue:{issue['number']}", "title": issue["title"],
        "date": issue["created_at"], "url": issue["url"],
    }
    body = issue["body"] + ("\n\nDiscussion:\n\n" + issue["discussion"] if issue["discussion"] else "")
    return [Document(page_content=t, metadata=meta) for t in chunk(header, body)]


def _embed(repo: str, docs: list[Document], progress: Progress) -> int:
    vs = store.vectorstore(repo)
    refs = sorted({d.metadata["ref"] for d in docs})
    for i in range(0, len(refs), 200):  # drop old chunks of items that changed
        vs.delete(where={"ref": {"$in": refs[i : i + 200]}})
    counters: dict[str, int] = {}
    ids = []
    for d in docs:
        ref = d.metadata["ref"]
        counters[ref] = counters.get(ref, 0) + 1
        ids.append(f"{ref}#{counters[ref]}")
    for i in range(0, len(docs), EMBED_BATCH):
        vs.add_documents(docs[i : i + EMBED_BATCH], ids=ids[i : i + EMBED_BATCH])
        progress(f"embedded {min(i + EMBED_BATCH, len(docs))}/{len(docs)} chunks")
    return len(docs)


def ingest(repo: str, limit: int = 600, progress: Progress = print) -> IngestReport:
    """Index (or update) `repo`. `limit` caps PRs and issues on the first run only."""
    owner, name = parse_repo(repo)
    repo = f"{owner}/{name}"
    report = IngestReport(repo)
    conn = store.connect()
    state = store.get_state(conn, repo)
    docs: list[Document] = []

    progress(f"updating local clone of {repo}")
    gitlocal.clone_or_fetch(repo)
    since_sha = state["head_sha"] if state else None
    commits = gitlocal.log(repo, since_sha)
    store.upsert_commits(conn, repo, commits)
    linked = store.link_merged_branches(conn, repo, commits)
    for c in commits:
        if not c.is_merge:
            docs += commit_docs(repo, c)
    report.commits = len(commits)
    progress(f"read {len(commits)} new commits; linked {linked} of them to PRs through merge commits")

    prs_since = state["prs_synced_at"] if state else None
    newest = prs_since
    for i, pr in enumerate(github.fetch_prs(repo, limit=limit, since=prs_since), 1):
        store.upsert_pr(conn, repo, pr)
        docs += pr_docs(repo, pr)
        newest = max(newest or "", pr["updated_at"])
        if i % 50 == 0:
            progress(f"fetched {i} pull requests")
    report.prs = len({d.metadata["ref"] for d in docs if d.metadata["kind"] == "pr"})
    progress(f"fetched {report.prs} pull requests")

    issues_since = state["issues_synced_at"] if state else None
    newest_issue = issues_since
    for i, issue in enumerate(github.fetch_issues(repo, limit=limit, since=issues_since), 1):
        store.upsert_issue(conn, repo, issue)
        docs += issue_docs(repo, issue)
        newest_issue = max(newest_issue or "", issue["updated_at"])
        if i % 100 == 0:
            progress(f"fetched {i} issues")
    report.issues = len({d.metadata["ref"] for d in docs if d.metadata["kind"] == "issue"})
    progress(f"fetched {report.issues} issues")

    if docs:
        progress(f"embedding {len(docs)} chunks with Ollama (this is the slow part)")
        report.chunks = _embed(repo, docs, progress)

    # Only record progress once everything is stored, so a crash just repeats work.
    store.set_state(
        conn, repo, head_sha=gitlocal.head_sha(repo),
        prs_synced_at=newest, issues_synced_at=newest_issue,
    )
    conn.commit()
    progress(f"done: {report.as_dict()}")
    return report
