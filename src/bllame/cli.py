"""Command line: `bllame ingest | ask | serve | mcp | stats | eval`."""

from __future__ import annotations

from typing import Annotated

import typer
from rich.console import Console
from rich.text import Text

from . import service
from .config import settings

app = typer.Typer(help="bLLaMe: ask why your code is the way it is.", no_args_is_help=True)
console = Console()


@app.command()
def ingest(
    repo: Annotated[str, typer.Argument(help="GitHub repo, e.g. pallets/click")],
    limit: Annotated[int, typer.Option(help="Most PRs and issues to import on the first run")] = 600,
) -> None:
    """Index a repository (first run) or pull in what changed since the last run."""
    from .ingest import ingest as run

    run(repo, limit=limit, progress=lambda m: console.print(f"[dim]•[/dim] {m}"))


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help='e.g. "Why does click strip ANSI codes on Windows?"')],
    repo: Annotated[str | None, typer.Option(help="GitHub repo; optional if only one is indexed")] = None,
) -> None:
    """Investigate a question and print the cited answer, showing each step as it happens."""
    from .agent import investigate_stream

    try:
        r = service.resolve_repo(repo)
        service.require_indexed(r)
    except ValueError as exc:  # a usage problem, not a crash: say what to do, skip the traceback
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    streamed = False
    for kind, data in investigate_stream(r, question):
        if kind == "step":
            if streamed:
                console.print()
            console.print(f"[cyan]{data['node']:>9}[/cyan]  {data['message']}")
        elif kind == "token":
            if not streamed:
                console.print()
                streamed = True
            console.print(data, end="", soft_wrap=True, highlight=False)
        elif kind == "done":
            console.print()
            for s in data.get("sources", []):
                line = f"[{s['n']}] {s['kind']} {s['date']}  {s['title']}\n    {s['url']}  (found by: {s['via']})"
                console.print(Text(line) if s["cited"] else Text(line + " (not cited)", style="dim"))


@app.command()
def serve(
    port: Annotated[int, typer.Option()] = settings.api_port,
    host: Annotated[str, typer.Option(help="Use 0.0.0.0 only on a trusted network")] = "127.0.0.1",
) -> None:
    """Start the web UI and HTTP API (used by n8n)."""
    import uvicorn

    console.print(f"bLLaMe on http://{host}:{port}")
    uvicorn.run("bllame.api:app", host=host, port=port, log_level="warning")


@app.command()
def mcp() -> None:
    """Run the MCP server on stdio (for Claude Code, Claude Desktop, Cursor...)."""
    from .mcp_server import run

    run()


@app.command()
def stats() -> None:
    """Show indexed repositories."""
    from . import store

    conn = store.connect()
    for r in store.indexed_repos(conn):
        console.print(store.stats(conn, r))


@app.command(name="eval")
def evaluate(
    path: Annotated[str, typer.Argument(help="JSONL file of questions")] = "eval/questions.jsonl",
    only: Annotated[int | None, typer.Option(help="Run only the first N questions")] = None,
) -> None:
    """Measure how often the investigation finds and cites the known source."""
    from .evaluate import run

    run(path, only=only, console=console)


def main() -> None:
    app()
