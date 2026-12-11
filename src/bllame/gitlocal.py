"""Read-only access to a local clone: log, pickaxe search, grep and diffs."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import parse_repo, repo_slug, settings

SEP = "\x1f"  # unit separator between fields
REC = "\x1e"  # record separator between commits


@dataclass
class Commit:
    sha: str
    author: str
    date: str  # ISO 8601
    subject: str
    body: str
    parents: list[str]
    files: list[str]

    @property
    def is_merge(self) -> bool:
        return len(self.parents) > 1


def repo_path(repo: str) -> Path:
    return settings.repos_dir / repo_slug(repo)


def _git(repo_dir: Path, *args: str, check: bool = True) -> str:
    out = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if check and out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout


def clone_or_fetch(repo: str) -> Path:
    path = repo_path(repo)
    if (path / ".git").exists():
        _git(path, "fetch", "--quiet", "origin")
        _git(path, "reset", "--quiet", "--hard", "origin/HEAD")
    else:
        owner, name = parse_repo(repo)
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--quiet", f"https://github.com/{owner}/{name}.git", str(path)],
            check=True,
        )
    return path


def head_sha(repo: str) -> str:
    return _git(repo_path(repo), "rev-parse", "HEAD").strip()


_LOG_FORMAT = REC + SEP.join(["%H", "%an", "%aI", "%P", "%s", "%b"]) + SEP


def _parse_log(raw: str) -> list[Commit]:
    commits: list[Commit] = []
    for rec in raw.split(REC):
        if not rec.strip():
            continue
        parts = rec.split(SEP)
        if len(parts) < 7:
            continue
        sha, author, date, parents, subject, body, files_blob = parts[:7]
        files = [f for f in files_blob.strip().splitlines() if f.strip()]
        commits.append(
            Commit(sha, author, date, subject.strip(), body.strip(), parents.split(), files)
        )
    return commits


def log(repo: str, since_sha: str | None = None) -> list[Commit]:
    """All commits on HEAD (newest first), or only those after `since_sha`."""
    rev = f"{since_sha}..HEAD" if since_sha else "HEAD"
    raw = _git(repo_path(repo), "log", rev, f"--format={_LOG_FORMAT}", "--name-only")
    return _parse_log(raw)


# Prose files: a term's count there changes whenever docs or the changelog are rewritten,
# which says nothing about why the code changed.
NOT_CODE = [":(exclude)docs/**", ":(exclude)*.md", ":(exclude)*.rst", ":(exclude)*.txt", ":(exclude)CHANGES*"]


def pickaxe(repo: str, term: str, paths: list[str] | None = None, limit: int = 6, code_only: bool = False) -> list[str]:
    """Commits that added or removed `term` (git log -S): the ones that introduced or changed it.
    Renames are detected, so moving a file does not count as changing what is in it."""
    args = ["log", f"-S{term}", "-M", "--format=%H", f"-n{limit}", "--"]
    args += paths or ["."]
    if code_only:
        args += NOT_CODE
    return _git(repo_path(repo), *args, check=False).split()


def grep_files(repo: str, term: str, limit: int = 5) -> list[str]:
    """Tracked files that currently contain `term` as a whole word."""
    out = _git(repo_path(repo), "grep", "-l", "-w", "-F", term, check=False)
    return out.split()[:limit]


def ls_files(repo: str) -> list[str]:
    return _git(repo_path(repo), "ls-files").split()


def diff_excerpt(repo: str, sha: str, paths: list[str] | None = None, max_lines: int = 40) -> str:
    """A short excerpt of what a commit changed, optionally limited to some paths."""
    args = ["show", "--format=", "--unified=1", "--no-color", sha]
    if paths:
        args += ["--", *paths]
    lines = [
        ln
        for ln in _git(repo_path(repo), *args, check=False).splitlines()
        if ln.startswith(("+", "-", "@@")) and not ln.startswith(("+++", "---"))
    ]
    clipped = lines[:max_lines]
    if len(lines) > max_lines:
        clipped.append(f"... ({len(lines) - max_lines} more lines)")
    return "\n".join(clipped)


def merged_branch(repo: str, merge: Commit, cap: int = 60) -> list[str]:
    """Commits a merge commit brought in (parent1..parent2). Empty for huge merges (syncs)."""
    if len(merge.parents) < 2:
        return []
    out = _git(repo_path(repo), "rev-list", f"--max-count={cap + 1}", f"{merge.parents[0]}..{merge.parents[1]}", check=False)
    shas = out.split()
    return [] if len(shas) > cap else shas
