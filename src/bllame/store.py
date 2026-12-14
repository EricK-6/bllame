"""Two stores, used together.

* SQLite keeps the *links*: which commits touched a file, which PR a commit belongs
  to, which issues a PR closes or mentions. The agent walks these like a graph.
* Chroma keeps *embeddings* of commits, PRs and issues for semantic search (the RAG part).
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable
from functools import cache

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from .config import repo_slug, settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS repos (
  repo TEXT PRIMARY KEY, head_sha TEXT, prs_synced_at TEXT, issues_synced_at TEXT
);
CREATE TABLE IF NOT EXISTS commits (
  repo TEXT, sha TEXT, author TEXT, date TEXT, subject TEXT, body TEXT, is_merge INTEGER,
  PRIMARY KEY (repo, sha)
);
CREATE TABLE IF NOT EXISTS commit_files (repo TEXT, sha TEXT, path TEXT);
CREATE INDEX IF NOT EXISTS commit_files_path ON commit_files (repo, path);
CREATE INDEX IF NOT EXISTS commit_files_sha ON commit_files (repo, sha);
CREATE TABLE IF NOT EXISTS prs (
  repo TEXT, number INTEGER, title TEXT, body TEXT, state TEXT, url TEXT, author TEXT,
  created_at TEXT, merged_at TEXT, updated_at TEXT, merge_sha TEXT, discussion TEXT,
  PRIMARY KEY (repo, number)
);
CREATE TABLE IF NOT EXISTS pr_commits (repo TEXT, pr INTEGER, sha TEXT, UNIQUE (repo, pr, sha));
CREATE INDEX IF NOT EXISTS pr_commits_sha ON pr_commits (repo, sha);
CREATE TABLE IF NOT EXISTS pr_files (repo TEXT, pr INTEGER, path TEXT, UNIQUE (repo, pr, path));
CREATE TABLE IF NOT EXISTS refs (
  repo TEXT, src TEXT, dst INTEGER, how TEXT, UNIQUE (repo, src, dst)
);
CREATE TABLE IF NOT EXISTS issues (
  repo TEXT, number INTEGER, title TEXT, body TEXT, state TEXT, url TEXT, author TEXT,
  created_at TEXT, closed_at TEXT, updated_at TEXT, discussion TEXT,
  PRIMARY KEY (repo, number)
);
"""

# "(#123)" in a squash-merge subject, or "Merge pull request #123 from ..."
PR_IN_SUBJECT = re.compile(r"(?:\(#(\d+)\)|Merge pull request #(\d+))")
# "fixes #12", "see #34", "gh-56" in free text
ISSUE_MENTION = re.compile(r"(?:^|[\s(])(?:#|gh-|GH-)(\d{1,6})\b")


def connect() -> sqlite3.Connection:
    settings.home.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


class NomicEmbeddings(OllamaEmbeddings):
    """nomic-embed-text retrieves noticeably better with its task prefixes."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return super().embed_documents([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(f"search_query: {text}")


@cache
def embeddings() -> OllamaEmbeddings:
    cls = NomicEmbeddings if settings.embed_model.startswith("nomic") else OllamaEmbeddings
    return cls(model=settings.embed_model, base_url=settings.ollama_url)


@cache
def vectorstore(repo: str) -> Chroma:
    return Chroma(
        collection_name=repo_slug(repo).replace(".", "-"),
        embedding_function=embeddings(),
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


# ---------- writes ----------


def upsert_commits(conn: sqlite3.Connection, repo: str, commits: Iterable) -> None:
    for c in commits:
        conn.execute(
            "INSERT OR REPLACE INTO commits VALUES (?,?,?,?,?,?,?)",
            (repo, c.sha, c.author, c.date, c.subject, c.body, int(c.is_merge)),
        )
        conn.execute("DELETE FROM commit_files WHERE repo=? AND sha=?", (repo, c.sha))
        conn.executemany(
            "INSERT INTO commit_files VALUES (?,?,?)", [(repo, c.sha, f) for f in c.files]
        )
        m = PR_IN_SUBJECT.search(c.subject)
        if m:
            pr = int(m.group(1) or m.group(2))
            conn.execute("INSERT OR IGNORE INTO pr_commits VALUES (?,?,?)", (repo, pr, c.sha))
        for num in ISSUE_MENTION.findall(c.body):
            conn.execute(
                "INSERT OR IGNORE INTO refs VALUES (?,?,?,?)", (repo, f"commit:{c.sha}", int(num), "mentions")
            )


def upsert_pr(conn: sqlite3.Connection, repo: str, pr: dict) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO prs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            repo, pr["number"], pr["title"], pr["body"], pr["state"], pr["url"], pr["author"],
            pr["created_at"], pr["merged_at"], pr["updated_at"], pr["merge_sha"], pr["discussion"],
        ),
    )
    shas = list(pr["commit_shas"]) + ([pr["merge_sha"]] if pr["merge_sha"] else [])
    conn.executemany(
        "INSERT OR IGNORE INTO pr_commits VALUES (?,?,?)", [(repo, pr["number"], s) for s in shas]
    )
    conn.executemany(
        "INSERT OR IGNORE INTO pr_files VALUES (?,?,?)", [(repo, pr["number"], p) for p in pr["files"]]
    )
    src = f"pr:{pr['number']}"
    for num in pr["closes"]:
        conn.execute("INSERT OR REPLACE INTO refs VALUES (?,?,?,?)", (repo, src, num, "closes"))
    for num in ISSUE_MENTION.findall(pr["body"] + "\n" + pr["title"]):
        if int(num) != pr["number"]:
            conn.execute("INSERT OR IGNORE INTO refs VALUES (?,?,?,?)", (repo, src, int(num), "mentions"))


def upsert_issue(conn: sqlite3.Connection, repo: str, issue: dict) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO issues VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (
            repo, issue["number"], issue["title"], issue["body"], issue["state"], issue["url"],
            issue["author"], issue["created_at"], issue["closed_at"], issue["updated_at"],
            issue["discussion"],
        ),
    )


def get_state(conn: sqlite3.Connection, repo: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM repos WHERE repo=?", (repo,)).fetchone()


def set_state(conn: sqlite3.Connection, repo: str, **fields: str | None) -> None:
    conn.execute("INSERT OR IGNORE INTO repos (repo) VALUES (?)", (repo,))
    for key, value in fields.items():
        if key not in {"head_sha", "prs_synced_at", "issues_synced_at"}:
            raise ValueError(key)
        conn.execute(f"UPDATE repos SET {key}=? WHERE repo=?", (value, repo))


# ---------- reads (the graph the agent walks) ----------


def commits_touching(conn: sqlite3.Connection, repo: str, path: str, limit: int = 8) -> list[str]:
    rows = conn.execute(
        """SELECT c.sha FROM commit_files f JOIN commits c ON c.repo=f.repo AND c.sha=f.sha
           WHERE f.repo=? AND f.path=? AND c.is_merge=0 ORDER BY c.date DESC LIMIT ?""",
        (repo, path, limit),
    ).fetchall()
    return [r["sha"] for r in rows]


def commit(conn: sqlite3.Connection, repo: str, sha: str) -> sqlite3.Row | None:
    row = conn.execute("SELECT * FROM commits WHERE repo=? AND sha=?", (repo, sha)).fetchone()
    if row is None and len(sha) < 40:
        row = conn.execute(
            "SELECT * FROM commits WHERE repo=? AND sha LIKE ?", (repo, sha + "%")
        ).fetchone()
    return row


def commit_files(conn: sqlite3.Connection, repo: str, sha: str) -> list[str]:
    rows = conn.execute("SELECT path FROM commit_files WHERE repo=? AND sha=?", (repo, sha))
    return [r["path"] for r in rows]


def prs_for_commit(conn: sqlite3.Connection, repo: str, sha: str) -> list[int]:
    """PRs containing a commit, smallest first: the specific change, not a bulk sync PR."""
    rows = conn.execute(
        """SELECT p.pr, (SELECT COUNT(*) FROM pr_commits q WHERE q.repo=p.repo AND q.pr=p.pr) AS size
           FROM pr_commits p WHERE p.repo=? AND p.sha=? GROUP BY p.pr ORDER BY size, p.pr""",
        (repo, sha),
    )
    return [r["pr"] for r in rows]


def link_merged_branches(conn: sqlite3.Connection, repo: str, commits: Iterable) -> int:
    """Attribute every commit on a merged branch to the PR named in the merge commit's subject."""
    from . import gitlocal

    linked = 0
    for c in commits:
        m = PR_IN_SUBJECT.search(c.subject) if c.is_merge else None
        if not m:
            continue
        pr = int(m.group(1) or m.group(2))
        shas = gitlocal.merged_branch(repo, c)
        conn.executemany("INSERT OR IGNORE INTO pr_commits VALUES (?,?,?)", [(repo, pr, s) for s in shas])
        linked += len(shas)
    return linked


def pr(conn: sqlite3.Connection, repo: str, number: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM prs WHERE repo=? AND number=?", (repo, number)).fetchone()


def issue(conn: sqlite3.Connection, repo: str, number: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM issues WHERE repo=? AND number=?", (repo, number)).fetchone()


def refs_from(conn: sqlite3.Connection, repo: str, src: str) -> list[tuple[int, str]]:
    rows = conn.execute("SELECT dst, how FROM refs WHERE repo=? AND src=?", (repo, src))
    return [(r["dst"], r["how"]) for r in rows]


def refs_to(conn: sqlite3.Connection, repo: str, number: int) -> list[tuple[str, str]]:
    """Who points at issue/PR `number`: [("pr:12", "closes"), ...], closing PRs first."""
    rows = conn.execute(
        "SELECT src, how FROM refs WHERE repo=? AND dst=? ORDER BY how='closes' DESC, src",
        (repo, number),
    )
    return [(r["src"], r["how"]) for r in rows]


def stats(conn: sqlite3.Connection, repo: str) -> dict:
    count = lambda table: conn.execute(  # noqa: E731
        f"SELECT COUNT(*) FROM {table} WHERE repo=?", (repo,)
    ).fetchone()[0]
    state = get_state(conn, repo)
    return {
        "repo": repo,
        "commits": count("commits"),
        "pull_requests": count("prs"),
        "issues": count("issues"),
        "links": count("refs") + count("pr_commits"),
        "head_sha": state["head_sha"] if state else None,
        "prs_synced_at": state["prs_synced_at"] if state else None,
    }


def activity(conn: sqlite3.Connection, repo: str) -> dict:
    """Items per month for each kind, over the months the index covers (for the web UI's
    picture of a repository's history). Months with no activity are filled with zeros."""
    queries = {
        "commit": "SELECT substr(date,1,7) m, COUNT(*) c FROM commits WHERE repo=? AND date>'' GROUP BY m",
        "pr": "SELECT substr(created_at,1,7) m, COUNT(*) c FROM prs WHERE repo=? AND created_at>'' GROUP BY m",
        "issue": "SELECT substr(created_at,1,7) m, COUNT(*) c FROM issues WHERE repo=? AND created_at>'' GROUP BY m",
    }
    counts = {k: {r["m"]: r["c"] for r in conn.execute(q, (repo,))} for k, q in queries.items()}
    seen = sorted({m for c in counts.values() for m in c})
    if not seen:
        return {"months": [], **{k: [] for k in queries}}
    months, (y, mo) = [], map(int, seen[0].split("-"))
    while (last := f"{y:04d}-{mo:02d}") <= seen[-1]:
        months.append(last)
        y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
    return {"months": months, **{k: [c.get(m, 0) for m in months] for k, c in counts.items()}}


def indexed_repos(conn: sqlite3.Connection) -> list[str]:
    return [r["repo"] for r in conn.execute("SELECT repo FROM repos ORDER BY repo")]
