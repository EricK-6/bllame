"""A small benchmark: questions whose real answer lives in a known PR or issue.

Each line of the JSONL file: {"question": ..., "repo": ..., "expect": ["pr:123", "issue:45"]}
A question passes "found" if any expected item reached the final evidence, and "cited"
if the answer actually cites one of them.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .agent import investigate
from .config import PROJECT_ROOT


def run(path: str, only: int | None = None, console: Console | None = None) -> dict:
    console = console or Console()
    file = Path(path) if Path(path).is_absolute() else PROJECT_ROOT / path
    cases = [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
    cases = cases[:only] if only else cases

    table = Table(title=f"bLLaMe eval: {file.name}")
    for col in ("#", "question", "found", "cited", "seconds"):
        table.add_column(col)
    rows = []
    for i, case in enumerate(cases, 1):
        start = time.perf_counter()
        state = investigate(case["repo"], case["question"])
        secs = time.perf_counter() - start
        sources = state.get("sources", [])
        expect = set(case["expect"])
        found = any(s["ref"] in expect for s in sources)
        cited = any(s["ref"] in expect and s["cited"] for s in sources)
        rows.append({"question": case["question"], "found": found, "cited": cited, "seconds": round(secs, 1)})
        table.add_row(str(i), case["question"][:70], "✓" if found else "✗", "✓" if cited else "✗", f"{secs:.0f}")
        console.print(f"[dim]{i}/{len(cases)}[/dim] {'✓' if cited else ('~' if found else '✗')} {case['question']} ({secs:.0f}s)")

    n = len(rows) or 1
    summary = {
        "questions": len(rows),
        "found_rate": round(sum(r["found"] for r in rows) / n, 3),
        "cited_rate": round(sum(r["cited"] for r in rows) / n, 3),
        "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2] if rows else 0,
    }
    console.print(table)
    console.print(summary)
    out = PROJECT_ROOT / "eval" / f"results-{file.stem}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    return summary
