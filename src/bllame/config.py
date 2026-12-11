"""Runtime settings, read from environment variables with local-first defaults."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    home: Path = field(default_factory=lambda: Path(os.getenv("BLLAME_HOME", Path.home() / ".bllame")).expanduser())
    ollama_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    chat_model: str = os.getenv("BLLAME_CHAT_MODEL", "qwen3:4b-instruct")
    embed_model: str = os.getenv("BLLAME_EMBED_MODEL", "nomic-embed-text")
    num_ctx: int = int(os.getenv("BLLAME_NUM_CTX", "8192"))
    default_repo: str | None = os.getenv("BLLAME_REPO")
    api_port: int = int(os.getenv("BLLAME_PORT", "8765"))

    @property
    def repos_dir(self) -> Path:
        return self.home / "repos"

    @property
    def db_path(self) -> Path:
        return self.home / "bllame.db"

    @property
    def chroma_dir(self) -> Path:
        return self.home / "chroma"


settings = Settings()


def repo_slug(repo: str) -> str:
    """'pallets/click' -> 'pallets__click' (safe for paths and collection names)."""
    owner, name = parse_repo(repo)
    return f"{owner}__{name}"


def parse_repo(repo: str) -> tuple[str, str]:
    m = re.fullmatch(r"(?:https?://github\.com/)?([\w.-]+)/([\w.-]+?)(?:\.git)?/?", repo.strip())
    if not m:
        raise ValueError(f"Expected a GitHub repo like 'owner/name', got {repo!r}")
    return m.group(1), m.group(2)
