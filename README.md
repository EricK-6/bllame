# bLLaMe

[![CI](https://github.com/EricK-6/bllame/actions/workflows/ci.yml/badge.svg)](https://github.com/EricK-6/bllame/actions/workflows/ci.yml)

**`git blame` tells you who. bLLaMe tells you why.**

The name is `blame` with an LLM inside it: b**LL**a**M**e.

Most code assistants explain *what* code does. The harder question is *why*: why there's a retry loop, why an option was renamed, why a dependency disappeared. That answer is rarely in the code. It's scattered across commit messages, pull request discussions and issues.

bLLaMe is a local agent that investigates like a developer would. It traces a function back to the commit that introduced it, follows that commit to the PR that merged it, reads the issue the PR closed, and writes a short, dated explanation in which every claim links to its source.

Everything runs on your machine: no API keys and no cost.

![bLLaMe investigating why isolated_filesystem is deprecated](docs/demo.gif)

In the web UI, each question opens its own investigation. Before you ask, the evidence panel draws the repository's whole history, month by month, in lanes for issues, pull requests and commits. While the agent works you see each step, and every lead it finds lands on that timeline. When the answer arrives, its sources are numbered and joined in story order, and the story reads like `git blame` for a decision: dates and sources in a gutter, each claim beside them. Pointing at a citation lights up its source. You can stop an investigation at any time, and the page follows your system's light or dark mode. (The clip above shortens the wait for the model.)

The same investigation from the terminal, recorded from a real run against [pallets/click](https://github.com/pallets/click) (long waits for the model are shortened):

![bLLaMe in the terminal, explaining why colorama was removed](docs/demo-cli.webp)

The same run as text:

```
$ bllame ask "Why was colorama removed?" --repo pallets/click
     plan  Focusing on code terms `colorama`. Queries: why was colorama removed
 dig_code  `git log -S colorama` found 2 commits → 2 commits
   search  Semantic search ('Why was colorama removed?'; 'why was colorama removed') → 10 items
   follow  Followed links: 74546476 → PR #3505, PR #3505 → #2986, PR #1784 → #1546, ...
    grade  7 of 12 items are relevant; enough to explain
   answer  Wrote the answer from 7 sources (5 cited)

Colorama was removed because modern Windows versions natively support ANSI terminal
escape sequences, making colorama obsolete, and colorama had not been actively
maintained. [3]

How it happened:
2020-05-05 Issue #1546 proposed using setuptools' extras to install colorama on Windows. [1]
2021-02-16 PR #1784 made colorama a required dependency on Windows. [2]
2025-06-26 Issue #2986 proposed removing colorama: Windows 10+ supports ANSI natively. [3]
2026-05-22 Commit 74546476 removed colorama as a dependency. [4]
2026-05-24 PR #3505 confirmed styles work in Windows 11 Terminal and cmd.exe. [5]

Confidence: high, ...
```

(Answer lightly trimmed for width; sources print below it with links.)

## Results

Measured on an 8 GB M2 MacBook with `qwen3:4b-instruct`. Each question's real answer lives in a known PR or issue. **Found** means that item reached the final evidence; **cited** means the answer actually used it.

| Set | Questions | Found | Cited | Median time |
|---|---|---|---|---|
| Development (used to tune the agent) | 12 | 12/12 | 12/12 | 60 s* |
| Held-out (written before any run, never tuned on) | 8 | 8/8 | 7/8 | 75 s* |

\* Both sets were last run with the 8 GB machine already deep in swap (5.6 to 7.9 GB in use, with the editor, a browser and the API server open), which slows a 4B model. An earlier development run with less memory pressure took a median of 33 s per question.

The first version scored 5/12 on the development set. The evaluation showed why: `git log -S` hits from file moves and changelog rewrites outranked the PRs that held the real reasons. Ranking all evidence on a single similarity scale, and following links in both directions, fixed that. The held-out set checks that the fix generalizes and isn't overfitted to those 12 questions.

## How the pieces fit

| Piece | Role in bLLaMe |
|---|---|
| **Ollama** | Runs `qwen3:4b-instruct` (reasoning) and `nomic-embed-text` (embeddings) locally. |
| **LangChain** | Model and embedding wrappers, documents, the Chroma vector store. |
| **LangGraph** | The investigator: a state machine with a loop that digs again when the evidence is thin. |
| **RAG** | Semantic search over commits, PRs and issues, combined with exact git lookups and link-following. |
| **MCP** | `bllame mcp` exposes the tools to Claude Code, Claude Desktop, Cursor or any MCP client. |
| **n8n** | Keeps the index fresh (schedule plus GitHub webhook) and offers a webhook to ask questions from Slack, Discord or anywhere else. |

```mermaid
flowchart LR
  subgraph n8n
    S[Every 15 min] --> SY[POST /api/sync]
    GH[GitHub webhook] --> WH[POST /api/github/webhook]
    Q[Webhook: question] --> AS[POST /api/ask/sync] --> R[Reply]
  end
  SY & WH --> I[Ingest: git log + GitHub GraphQL]
  I --> DB[(SQLite: commit ↔ PR ↔ issue links)]
  I --> V[(Chroma: embeddings)]
  AS --> A
  UI[Web UI] --> A
  MCP[MCP clients] --> A
  subgraph A[LangGraph agent]
    plan --> dig_code --> search --> follow --> grade
    grade -- not enough --> search
    grade -- enough --> answer
  end
  A --- DB & V
  A --- O[Ollama]
```

### The agent

| Step | What it does | Uses the model? |
|---|---|---|
| `plan` | Finds file paths and identifiers in the question and writes search queries. Identifiers the model suggests are kept only if `git grep` or `git log -S` finds them, so it can't invent code that isn't there. | yes |
| `dig_code` | `git log -S <term>` finds the commits that introduced or changed a term in the code (the oldest one is usually the origin). Docs, changelogs and sweeping commits (more than 20 files) are skipped: they change a word's count without saying anything about why. Named files get their recent history. | no |
| `search` | Semantic search over commit messages, PR and issue text, including discussions and review comments. | embeddings only |
| `follow` | Walks the links both ways: commit → the PR that merged it → the issue it closes, and issue → the PR that fixed it. Anything older than the import is fetched live from GitHub. | no |
| `grade` | Picks the relevant evidence and decides whether it explains *why* or only *what*. Near-duplicate issues or PRs (a re-filed bug, a reopened PR) are merged so they don't take two source slots. If not enough, it writes a new query and loops (at most 2 extra rounds, and only for a query it hasn't tried). | yes |
| `answer` | Writes a dated story from the evidence, in chronological order, citing `[n]`. Citations that point at nothing are flagged, not hidden. | yes |

**Design choices:**

- **The model only handles language.** Every lookup is deterministic code, so a 4B model on an 8 GB laptop never has to choose between a dozen tools.
- **One ranking for all evidence.** Every item, however it was found, is scored by embedding similarity to the question plus a small bonus for how it was found (introduced the term, merged the commit, closed the issue). A precise git hit and a good semantic match compete fairly, and noise like a file move sinks on its own.
- **Code doesn't fall out of context.** If the grader keeps a commit, the PR that merged it and the issue that PR closed come along, because that's usually where people wrote the reason. The best match is never dropped.

## Run it

Requirements: macOS or Linux, [Ollama](https://ollama.com), [uv](https://docs.astral.sh/uv/), `git`, and the GitHub CLI logged in (`gh auth login`) or a `GITHUB_TOKEN`. Node.js 20+ for n8n.

```bash
ollama pull qwen3:4b-instruct && ollama pull nomic-embed-text
uv sync

uv run bllame ingest pallets/click --limit 700   # about 10 min on an 8 GB M2; later syncs take seconds
uv run bllame ask "Why was colorama removed?"     # with several repos indexed, add --repo owner/name
uv run bllame serve                               # web UI at http://127.0.0.1:8765
```

### Use it from Claude Code (MCP)

```bash
claude mcp add bllame -- uv --directory /path/to/bllame run bllame mcp
```

Then ask Claude Code something like *"use bllame to find out why `isolated_filesystem` is deprecated"*. Tools:

| Tool | Speed | What it returns |
|---|---|---|
| `why(question)` | 20–60 s | The full investigation, with cited sources |
| `file_history(path)` | instant | Recent commits to a file, each with its PR |
| `find_discussions(query)` | ~1 s | Semantic search hits across commits, PRs and issues |
| `list_repos()` | instant | What's indexed |

For Claude Desktop, add the same command to `claude_desktop_config.json` under `mcpServers`.

### Keep it fresh with n8n

```bash
npx n8n import:workflow --separate --input=n8n/
npx n8n update:workflow --all --active=true
npx n8n start                                     # http://localhost:5678
```

| Workflow | Trigger | Does |
|---|---|---|
| `bllame-sync.json` | every 15 min, or a GitHub webhook at `/webhook/bllame-github` | Pulls new commits, PRs and issues into the index. The *Summarize the update* node is where to plug in Slack, Discord or email. |
| `bllame-ask.json` | `POST /webhook/bllame-ask` with `{"question": "..."}` | Runs an investigation and replies with JSON (answer, sources, Markdown). Swap the trigger for a chat app to ask from there. |

```bash
curl -s localhost:5678/webhook/bllame-ask -H 'content-type: application/json' \
  -d '{"question": "Why was colorama removed?"}' | jq -r .markdown
```

GitHub can't reach `localhost`. For live webhooks, run a free tunnel (`cloudflared tunnel --url http://localhost:5678`) and point the repo's webhook at it. The 15-minute schedule works without one.

## Evaluate and test

```bash
uv run bllame eval eval/questions.jsonl    # development set
uv run bllame eval eval/heldout.jsonl      # held-out set
uv run pytest                               # unit tests (no Ollama or network needed)
uv run ruff check                           # lint
```

GitHub Actions runs the lint and unit tests on every push.

Each JSONL line is `{"repo": ..., "question": ..., "expect": ["pr:123", "issue:45"]}`. Results are written to `eval/results-<set>.json`.

## API

| Endpoint | |
|---|---|
| `POST /api/ask` | Server-sent events: `step`, `token`, `done` |
| `POST /api/ask/sync` | The whole investigation as JSON |
| `POST /api/sync` | Incremental ingest |
| `POST /api/github/webhook` | GitHub event → background sync of that repo |
| `GET /api/health`, `GET /api/repos` | Status |
| `GET /api/activity?repo=` | Commits, PRs and issues per month (the web UI draws the repo's history from it) |

## Configuration

| Variable | Default |
|---|---|
| `BLLAME_CHAT_MODEL` | `qwen3:4b-instruct` (try a larger model with 16 GB of RAM) |
| `BLLAME_EMBED_MODEL` | `nomic-embed-text` |
| `BLLAME_NUM_CTX` | `8192` |
| `BLLAME_REPO` | the only indexed repo |
| `BLLAME_HOME` | `~/.bllame` (index, clones and database) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` |

## Limits

- The first import is capped (`--limit`) to keep it fast. Older PRs and issues are fetched on demand when the trail leads to them, but they're not in semantic search until imported.
- Commits are linked to PRs three ways: a `(#123)` suffix, GitHub's PR commit list, and the branch a merge commit brought in. A repo that rebases without any of those loses the commit → PR hop.
- If the project folder is in iCloud-synced Documents on macOS, iCloud marks `.venv` files hidden and Python skips the hidden `.pth` file, so `import bllame` fails. Use a `.venv.nosync` folder (`uv venv .venv.nosync && ln -s .venv.nosync .venv`) or keep the project outside iCloud.
- A 4B model writes plainly and sometimes misses nuance in long discussions. A bigger model is one environment variable away.

## License

[MIT](LICENSE)
