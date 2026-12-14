"""The investigator: a LangGraph state machine that answers "why is the code like this?".

    plan -> dig_code -> search -> follow -> grade --(enough)--> answer
                          ^                  |
                          +--(not enough, at most 2 extra rounds)

* plan      finds the files and code terms the question is about (regex + LLM, checked
            against the repo so the model cannot invent identifiers) and writes search queries.
* dig_code  uses git itself: `git log -S` finds the commits that introduced or changed a term
            in the code, and the commit index finds recent changes to a named file.
* search    is the RAG step: semantic search over commits, PRs and issues in Chroma.
* follow    walks the links: commit -> the PR that merged it -> issues that PR closes.
            Items older than the import are fetched from GitHub on demand.
* grade     asks the model which evidence explains the question, and whether to dig again.
* answer    writes a cited, date-ordered explanation from the relevant evidence only.

Every piece of evidence, however it was found, gets one comparable score: its embedding
similarity to the question plus a small bonus for how it was found. So a precise git hit
and a good semantic match compete fairly, and a noisy git hit (a file move, a changelog
rewrite) sinks on its own.

The model is only used where language matters (plan, grade, answer); every lookup is
deterministic. That keeps a 4B local model reliable.
"""

from __future__ import annotations

import operator
import re
from difflib import SequenceMatcher
from functools import cache
from typing import Annotated, TypedDict

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from . import github, gitlocal, store
from .config import settings

MAX_ROUNDS = 2  # extra search rounds the grader may ask for
MAX_CANDIDATES = 12  # evidence shown to the grader
MAX_LEADS = 6  # strongest items whose links `follow` walks each round
MAX_FOLLOW_FETCHES = 6  # on-demand GitHub fetches per question
MAX_RELEVANT = 7  # evidence given to the answer step
BULK_COMMIT_FILES = 20  # a commit touching more files is a sweep (rename, reformat), not a decision
ANSWER_BUDGET = 14_000  # characters of evidence given to the answer step

# Bonus by how an item was found, added to its similarity to the question.
PRIOR = {
    "introduced": 0.06,  # git log -S: the commit that first added the term
    "changed": 0.04,
    "recent": 0.03,
    "merged": 0.06,  # the PR that merged a relevant commit: where the reasoning usually is
    "closed": 0.05,
    "fixes": 0.05,  # a PR that closed a relevant issue
    "mentioned": 0.0,
    "matched": 0.0,  # semantic search
}


class Evidence(TypedDict):
    ref: str  # "commit:<sha>", "pr:12", "issue:34"
    kind: str
    title: str
    date: str
    url: str
    text: str
    via: str  # how the investigator found it, shown in the UI
    score: float


def merge_evidence(old: dict[str, Evidence], new: dict[str, Evidence]) -> dict[str, Evidence]:
    merged = dict(old)
    for ref, ev in new.items():
        if ref not in merged or ev["score"] > merged[ref]["score"]:
            merged[ref] = ev
    return merged


class State(TypedDict, total=False):
    repo: str
    question: str
    qvec: list[float]
    paths: list[str]
    terms: list[str]
    queries: list[str]
    queries_done: Annotated[list[str], operator.add]
    rounds: int
    evidence: Annotated[dict[str, Evidence], merge_evidence]
    followed: Annotated[list[str], operator.add]
    trail: Annotated[list[dict], operator.add]
    relevant: list[str]
    next_step: str  # set by grade: "search" or "answer"
    answer: str
    sources: list[dict]


def step(node: str, message: str, **extra) -> dict:
    return {"trail": [{"node": node, "message": message, **extra}]}


@cache
def llm() -> ChatOllama:
    return ChatOllama(
        model=settings.chat_model,
        base_url=settings.ollama_url,
        temperature=0.1,
        num_ctx=settings.num_ctx,
        reasoning=False,  # no "thinking" pass: too slow on a laptop, and the graph does the reasoning
        keep_alive="30m",
    )


# ---------------------------------------------------------------- scoring


def rescore(state: State, found: dict[str, Evidence]) -> dict[str, Evidence]:
    """Score = cosine similarity between the question and the evidence text + a bonus for how it
    was found. One scale for everything, so git hits and semantic hits compete fairly."""
    if not found:
        return found
    refs = list(found)
    vecs = np.array(store.embeddings().embed_documents([found[r]["text"][:1500] for r in refs]))
    q = np.array(state["qvec"])
    sims = vecs @ q / (np.linalg.norm(vecs, axis=1) * np.linalg.norm(q) + 1e-9)
    for ref, sim in zip(refs, sims, strict=True):
        how = found[ref]["via"].split()[0]
        found[ref]["score"] = round(float(sim) + PRIOR.get(how, 0.0), 4)
    return found


def keep_best(found: dict[str, Evidence], ev: Evidence | None) -> None:
    if ev and (ev["ref"] not in found or ev["score"] > found[ev["ref"]]["score"]):
        found[ev["ref"]] = ev


# ---------------------------------------------------------------- evidence builders


def short(sha: str) -> str:
    return sha[:8]


def commit_evidence(conn, repo: str, sha: str, via: str, paths=None) -> Evidence | None:
    c = store.commit(conn, repo, sha)
    if c is None or c["is_merge"]:
        return None
    files = store.commit_files(conn, repo, c["sha"])
    diff = gitlocal.diff_excerpt(repo, c["sha"], paths or None, max_lines=30)
    text = (
        f"Commit {short(c['sha'])} by {c['author']} on {c['date'][:10]}: {c['subject']}\n"
        f"{c['body']}\nFiles: {', '.join(files[:10])}\n"
        + (f"Diff excerpt:\n{diff}" if diff else "")
    )
    return Evidence(
        ref=f"commit:{c['sha']}", kind="commit", title=c["subject"], date=c["date"],
        url=f"https://github.com/{repo}/commit/{c['sha']}", text=text.strip(), via=via, score=0.0,
    )


def item_text(row, kind: str) -> str:
    label = "Pull request" if kind == "pr" else "Issue"
    body = (row["body"] or "").strip()
    talk = (row["discussion"] or "").strip()
    text = f"{label} #{row['number']}: {row['title']} (by @{row['author']})\n{body[:1500]}"
    if talk:
        text += f"\n\nDiscussion:\n{talk[:1200]}"
    return text


def item_evidence(conn, repo: str, number: int, via: str, allow_fetch: bool) -> tuple[Evidence | None, bool]:
    """A PR or issue by number, fetched from GitHub when it predates the import.

    Returns (evidence, fetched_from_github)."""
    row, kind, fetched = store.pr(conn, repo, number), "pr", False
    if row is None:
        row, kind = store.issue(conn, repo, number), "issue"
    if row is None and allow_fetch:
        got = github.fetch_item(repo, number)
        fetched = True
        if got:
            kind, item = got
            (store.upsert_pr if kind == "pr" else store.upsert_issue)(conn, repo, item)
            conn.commit()
            row = store.pr(conn, repo, number) if kind == "pr" else store.issue(conn, repo, number)
    if row is None:
        return None, fetched
    date = (row["merged_at"] if kind == "pr" else None) or row["created_at"]
    ev = Evidence(
        ref=f"{kind}:{number}", kind=kind, title=row["title"], date=date, url=row["url"],
        text=item_text(row, kind), via=via, score=0.0,
    )
    return ev, fetched


# ---------------------------------------------------------------- plan


class Plan(BaseModel):
    code_terms: list[str] = Field(
        default_factory=list,
        description="Names from the question that would appear in source code: functions, classes, variables, options, constants, modules or third-party packages. Empty if none.",
    )
    search_queries: list[str] = Field(
        description="1 or 2 short search queries for commit messages, pull requests and issues that would explain the reason."
    )


PLAN_SYSTEM = """You help investigate the history of a code repository.
1. code_terms: every name in the question that could appear in source code or a dependency list: functions, classes, variables, options, modules, third-party packages. Copy them exactly.
2. search_queries: one or two short queries in plain words, like a commit message or issue title.

Examples:
Question: Why was requests replaced?  -> code_terms: ["requests"]
Question: Why does the parser ignore --verbose?  -> code_terms: ["parser", "--verbose"]
Question: Why was Python 3.8 support dropped?  -> code_terms: []
Answer in JSON."""

PATHLIKE = re.compile(r"[\w./-]+\.[A-Za-z]{1,5}\b")
TERMLIKE = re.compile(
    r"`([^`]{2,60})`"  # anything in backticks
    r"|\b([A-Za-z_]\w*)\(\)"  # call()
    r"|\b([a-z]\w*_\w+)\b"  # snake_case
    r"|\b([a-z]+[A-Z]\w*|[A-Z][a-z]+[A-Z]\w*)\b"  # camelCase / PascalCase
    r"|(--[a-z][\w-]+)"  # --cli-option
)


def plan(state: State) -> dict:
    repo, q = state["repo"], state["question"]
    files = gitlocal.ls_files(repo)
    fileset = set(files)
    paths: list[str] = []
    for tok in PATHLIKE.findall(q):
        tok = tok.strip("./")
        if tok in fileset:
            paths.append(tok)
        else:
            paths += [f for f in files if f.endswith("/" + tok) or f == tok][:3]

    exact = [next(g for g in m if g) for m in TERMLIKE.findall(q)]
    try:
        out = llm().with_structured_output(Plan, method="json_schema").invoke(
            [SystemMessage(PLAN_SYSTEM), HumanMessage(f"Question: {q}")]
        )
        suggested = out.code_terms
        queries = [s.strip() for s in out.search_queries if s.strip()][:2]
    except Exception:  # a malformed reply from a small model should not end the investigation
        suggested, queries = [], []
    # The question itself is often the best query: issues are written the same way.
    queries = list(dict.fromkeys([q, *queries]))

    # Keep only terms that really exist in the code or its history (the model may not invent
    # identifiers) and that are specific: a word found in dozens of files says nothing.
    repo_name = repo.split("/")[1].lower()
    scored, seen = [], set()
    for rank, t in enumerate(exact + suggested):
        t = t.strip().strip("`")
        if not t or len(t) < 3 or t.lower() in seen or t.lower() == repo_name or any(t.endswith(p) for p in paths):
            continue
        seen.add(t.lower())
        n_files = len(gitlocal.grep_files(repo, t, limit=1000))
        if n_files > 25 or (n_files == 0 and not gitlocal.pickaxe(repo, t, limit=1)):
            continue
        scored.append((rank >= len(exact), n_files, t))
    checked = [t for *_, t in sorted(scored)[:3]]

    bits = []
    if paths:
        bits.append("files " + ", ".join(paths))
    if checked:
        bits.append("code terms " + ", ".join(f"`{t}`" for t in checked))
    msg = ("Focusing on " + " and ".join(bits) if bits else "No specific file or identifier; searching history")
    msg += f". Queries: {'; '.join(queries[1:]) or 'the question itself'}"
    return {
        "qvec": store.embeddings().embed_query(q),
        "paths": paths, "terms": checked, "queries": queries, "rounds": 0,
    } | step("plan", msg)


# ---------------------------------------------------------------- dig_code, search, follow


def dig_code(state: State) -> dict:
    repo, paths, terms = state["repo"], state.get("paths", []), state.get("terms", [])
    if not paths and not terms:
        return step("dig_code", "Nothing to trace in the code itself; relying on search")
    conn = store.connect()
    found: dict[str, Evidence] = {}
    notes = []
    for term in terms:
        scope = paths or gitlocal.grep_files(repo, term, limit=3)
        shas = gitlocal.pickaxe(repo, term, scope or None, limit=40, code_only=True)
        shas = [s for s in shas if len(store.commit_files(conn, repo, s)) <= BULK_COMMIT_FILES]
        if not shas:
            continue
        # the newest changes, plus the oldest: the commit that introduced the term
        picks = [(s, f"changed `{term}`") for s in shas[:4]]
        picks.append((shas[-1], f"introduced `{term}`"))
        for sha, via in picks:
            keep_best(found, commit_evidence(conn, repo, sha, via, scope))
        notes.append(f"`git log -S {term}` found {len(shas)} commits")
    for path in paths:
        for sha in store.commits_touching(conn, repo, path, limit=4):
            keep_best(found, commit_evidence(conn, repo, sha, f"recent change to {path}", [path]))
        notes.append(f"read recent history of {path}")
    rescore(state, found)
    msg = "; ".join(notes) + f" → {len(found)} commits" if notes else "No commits matched in git"
    return {"evidence": found} | step("dig_code", msg, refs=list(found))


def search(state: State) -> dict:
    repo = state["repo"]
    vs = store.vectorstore(repo)
    found: dict[str, Evidence] = {}
    conn = store.connect()
    queries = [q for q in state["queries"] if q not in state.get("queries_done", [])]
    for query in queries:
        for doc, _distance in vs.similarity_search_with_score(query, k=10):
            meta, ref = doc.metadata, doc.metadata["ref"]
            if ref in found:
                continue
            via = f'matched "{query}"'
            if meta["kind"] == "commit":
                ev = commit_evidence(conn, repo, ref.split(":", 1)[1], via)
            else:
                ev, _ = item_evidence(conn, repo, int(ref.split(":", 1)[1]), via, allow_fetch=False)
            keep_best(found, ev)
    rescore(state, found)
    shown = [q if len(q) < 60 else q[:57] + "..." for q in queries]
    return {"evidence": found, "queries_done": queries} | step(
        "search", f"Semantic search ({'; '.join(repr(q) for q in shown)}) → {len(found)} items",
        refs=list(found),
    )


def follow(state: State) -> dict:
    """Walk commit -> PR -> closed issue links from the strongest leads not yet followed."""
    repo = state["repo"]
    conn = store.connect()
    evidence = state.get("evidence", {})
    done = set(state.get("followed", []))
    leads = [e for e in sorted(evidence.values(), key=lambda e: -e["score"]) if e["ref"] not in done][:MAX_LEADS]
    found: dict[str, Evidence] = {}
    fetches, hops = 0, []

    def add(number: int, via: str) -> Evidence | None:
        nonlocal fetches
        ev, fetched = item_evidence(conn, repo, number, via, fetches < MAX_FOLLOW_FETCHES)
        fetches += fetched
        keep_best(found, ev)
        return ev

    def follow_pr(number: int) -> None:
        for num, how in store.refs_from(conn, repo, f"pr:{number}")[:3]:
            if how == "closes" or len(hops) < 12:
                if add(num, f"{'closed' if how == 'closes' else 'mentioned'} by PR #{number}"):
                    hops.append(f"PR #{number} → #{num}")

    for lead in leads:
        kind, ident = lead["ref"].split(":", 1)
        if kind == "commit":
            for num in store.prs_for_commit(conn, repo, ident)[:1]:
                pr_ev = add(num, f"merged commit {short(ident)}")
                if pr_ev and pr_ev["kind"] == "pr":
                    hops.append(f"{short(ident)} → PR #{num}")
                    follow_pr(num)  # second hop in the same pass: the issue behind the PR
            for num, _ in store.refs_from(conn, repo, lead["ref"])[:2]:
                if add(num, f"mentioned by commit {short(ident)}"):
                    hops.append(f"{short(ident)} → #{num}")
        elif kind == "pr":
            follow_pr(int(ident))
        elif kind == "issue":  # backwards: the PR that fixed this issue
            for src, how in store.refs_to(conn, repo, int(ident))[:2]:
                if src.startswith("pr:") and how == "closes":
                    num = int(src.split(":")[1])
                    if add(num, f"fixes issue #{ident}"):
                        hops.append(f"#{ident} → PR #{num}")
    rescore(state, found)
    msg = ("Followed links: " + ", ".join(dict.fromkeys(hops))) if hops else "No further links to follow"
    if fetches:
        msg += f" ({fetches} fetched live from GitHub)"
    return {"evidence": found, "followed": [lead["ref"] for lead in leads]} | step(
        "follow", msg, refs=list(found)
    )


# ---------------------------------------------------------------- grade


class Grade(BaseModel):
    relevant_ids: list[str] = Field(description="IDs of the evidence items that help explain the answer, e.g. [\"E1\", \"E4\"].")
    enough: bool = Field(description="True if the relevant items explain WHY, not only WHAT changed.")
    next_query: str = Field(default="", description="If not enough: one short search query for what is missing, different from the question. Otherwise empty.")


def ranked(state: State) -> list[Evidence]:
    return sorted(state.get("evidence", {}).values(), key=lambda e: -e["score"])[:MAX_CANDIDATES]


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def grade(state: State) -> dict:
    cands = ranked(state)
    if not cands:
        return {"relevant": [], "next_step": "answer"} | step("grade", "No evidence found at all")
    listing = "\n".join(
        f"E{i} [{e['kind']} {e['date'][:10]}] {e['title']}\n    {e['text'][:260].replace(chr(10), ' ')}"
        for i, e in enumerate(cands, 1)
    )
    try:
        g = llm().with_structured_output(Grade, method="json_schema").invoke(
            [
                SystemMessage(
                    "You review evidence from a repository's history. Pick the items that help answer the "
                    "question and decide whether they explain the reason (why), not just the change (what). "
                    "Answer in JSON."
                ),
                HumanMessage(f"Question: {state['question']}\n\nEvidence:\n{listing}"),
            ]
        )
        ids = [int(m) for x in g.relevant_ids for m in re.findall(r"\d+", x)]
        relevant = [cands[i - 1]["ref"] for i in ids if 1 <= i <= len(cands)]
        enough, next_query = g.enough, g.next_query.strip()
        if next_query.lower().strip(".") in {"none", "null", "n/a", "na", ""}:
            next_query = ""
    except Exception:
        relevant, enough, next_query = [], True, ""
    if not relevant:  # never answer from nothing when we do have leads
        relevant = [e["ref"] for e in cands[:4]]
    if cands[0]["ref"] not in relevant:  # the best match is never dropped by a small grader
        relevant.insert(0, cands[0]["ref"])
    evidence = state.get("evidence", {})
    deduped = drop_duplicates(relevant, evidence)
    dropped = len(dict.fromkeys(relevant)) - len(deduped)
    widened = with_context(deduped, evidence)
    relevant = drop_duplicates(widened, evidence)
    dropped += len(widened) - len(relevant)

    # Only dig again for a genuinely new query; repeating one finds the same things.
    asked = {_norm(q) for q in state.get("queries_done", [])} | {_norm(state["question"])}
    rounds = state.get("rounds", 0)
    again = bool(not enough and next_query and _norm(next_query) not in asked and rounds < MAX_ROUNDS)
    msg = f"{len(relevant)} of {len(cands)} items are relevant"
    if dropped:
        msg += f", after merging {dropped} near-duplicate{'s' if dropped > 1 else ''}"
    msg += f"; not enough yet, digging again for '{next_query}'" if again else "; enough to explain"
    update = {"relevant": relevant, "next_step": "search" if again else "answer"}
    update |= step("grade", msg, refs=relevant)
    if again:
        update |= {"queries": [next_query], "rounds": rounds + 1}
    return update


def with_context(relevant: list[str], evidence: dict[str, Evidence], cap: int = MAX_RELEVANT) -> list[str]:
    """If a commit is relevant, so is the PR that merged it (and an issue that PR closed):
    that is usually where people wrote down the reason. A small grader tends to miss this."""
    out = list(dict.fromkeys(relevant))
    for ref in list(out):
        kind, ident = ref.split(":", 1)
        marker = {
            "commit": f"merged commit {short(ident)}",
            "pr": f"closed by PR #{ident}",
            "issue": f"fixes issue #{ident}",
        }[kind]
        for ev in evidence.values():
            if ev["via"] == marker and ev["ref"] not in out:
                out.insert(out.index(ref) + 1, ev["ref"])
                if ev["kind"] == "pr":  # and the issue that PR closed
                    for issue in evidence.values():
                        if issue["via"] == f"closed by PR #{ev['ref'].split(':')[1]}" and issue["ref"] not in out:
                            out.insert(out.index(ev["ref"]) + 1, issue["ref"])
    return out[:cap]


DUPLICATE_TITLE = 0.9  # title similarity at which two issues (or two PRs) count as one


def drop_duplicates(refs: list[str], evidence: dict[str, Evidence]) -> list[str]:
    """Two issues, or two PRs, with nearly the same title are one story told twice: a re-filed
    bug, a reopened PR. Keep the first, which ranks higher, so the duplicate does not take a
    source slot. Commits are left alone: unrelated commits often share generic titles."""
    kept: list[str] = []
    seen: list[tuple[str, str]] = []
    for ref in dict.fromkeys(refs):
        ev = evidence.get(ref)
        if not ev:
            continue
        title = _norm(ev["title"])
        if ev["kind"] != "commit" and any(
            kind == ev["kind"] and SequenceMatcher(None, title, other).ratio() >= DUPLICATE_TITLE
            for kind, other in seen
        ):
            continue
        kept.append(ref)
        seen.append((ev["kind"], title))
    return kept


def after_grade(state: State) -> str:
    return state.get("next_step", "answer")


# ---------------------------------------------------------------- answer


ANSWER_SYSTEM = """You are bLLaMe, a code historian. You explain WHY code in the {repo} repository is the way it is, using only the numbered evidence from its commits, pull requests and issues.

Format:
Start with the direct answer in one or two sentences, with citations (no bullet, no heading).
Then write the line "How it happened:" followed by 2 to 5 bullets in date order. Each bullet starts with the date (YYYY-MM-DD) and ends with citations. Leave out evidence that does not help explain the answer.
End with one line: "Confidence: high", "Confidence: medium" or "Confidence: low", then a short reason.

Rules:
- Cite every claim with the evidence number in square brackets, like [2].
- Use only facts in the evidence. Never invent PR numbers, people, dates or reasons.
- Prefer the reasons people gave in pull requests and issues over guesses from the diff.
- If the evidence shows what changed but not why, say so plainly and use low confidence."""


def answer_items(state: State) -> list[Evidence]:
    """The evidence the answer is written from, in the numbered order its citations use."""
    evidence = state.get("evidence", {})
    items = [evidence[r] for r in state.get("relevant", []) if r in evidence]
    return sorted(items, key=lambda e: e["date"])  # chronological, so the story reads in order


def answer(state: State) -> dict:
    items = answer_items(state)
    if not items:
        msg = "I couldn't find anything in this repository's history about that. Try naming a file, function or option."
        return {"answer": msg, "sources": []} | step("answer", "Nothing to answer from")
    per_item = ANSWER_BUDGET // len(items)
    blocks = []
    for i, e in enumerate(items, 1):
        ident = e["ref"].split(":", 1)[1]
        label = {"commit": f"Commit {short(ident)}", "pr": f"PR #{ident}", "issue": f"Issue #{ident}"}[e["kind"]]
        blocks.append(f"[{i}] {label} ({e['date'][:10]})\n{e['text'][:per_item]}")
    reply = llm().invoke(
        [
            SystemMessage(ANSWER_SYSTEM.format(repo=state["repo"])),
            HumanMessage("Evidence:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {state['question']}"),
        ]
    )
    text = fix_citations(reply.content.strip(), items)
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    sources = [
        {
            "n": i, "ref": e["ref"], "kind": e["kind"], "title": e["title"], "date": e["date"][:10],
            "url": e["url"], "via": e["via"], "cited": i in cited,
        }
        for i, e in enumerate(items, 1)
    ]
    bad = sorted(n for n in cited if not 1 <= n <= len(items))
    if bad:  # a citation pointing at nothing is a hallucination: flag it rather than hide it
        text += f"\n\n(Note: citation{'s' if len(bad) > 1 else ''} {', '.join(f'[{n}]' for n in bad)} did not match any evidence.)"
    return {"answer": text, "sources": sources} | step(
        "answer", f"Wrote the answer from {len(items)} sources ({len(cited & set(range(1, len(items) + 1)))} cited)"
    )


def fix_citations(text: str, items: list[Evidence]) -> str:
    """Small models sometimes cite "[74546476]" or "[PR #12]" instead of "[3]". Map those back."""

    def number_for(token: str) -> int | None:
        token = token.strip()
        # "#12", "PR #12", "PR 12", "issue #12": an explicit PR or issue number
        m = re.fullmatch(r"(?:(?:PR|pr|Issue|issue)\s*)?#(\d+)|(?:PR|pr|Issue|issue)\s+(\d+)", token)
        number = (m.group(1) or m.group(2)) if m else None
        for i, e in enumerate(items, 1):
            kind, ident = e["ref"].split(":", 1)
            if kind == "commit" and len(token) >= 7 and ident.startswith(token.lower()):
                return i
            if kind != "commit" and number == ident:
                return i
        return None

    def is_number(p: str) -> bool:  # "3" is a citation; "745464765" is a hash that happens to be all digits
        return p.isdigit() and len(p) < 7

    def repl(m: re.Match) -> str:
        parts = [p.strip() for p in m.group(1).split(",")]
        if all(is_number(p) for p in parts):
            return m.group(0)
        nums = [p if is_number(p) else str(number_for(p)) for p in parts]
        return m.group(0) if "None" in nums else "".join(f"[{n}]" for n in nums)

    return re.sub(r"\[([^\[\]]{1,40})\]", repl, text)


class CitationStream:
    """fix_citations for an answer that arrives in pieces: text after an unclosed "[" is held
    back until its "]" arrives, so a reader never sees "[108786ce]" before it becomes "[3]"."""

    def __init__(self, items: list[Evidence]):
        self.items, self.held = items, ""

    def feed(self, text: str) -> str:
        self.held += text
        out = []
        while (i := self.held.find("[")) >= 0:
            out.append(self.held[:i])
            self.held = self.held[i:]
            j = self.held.find("]")
            if j >= 0:
                out.append(fix_citations(self.held[: j + 1], self.items))
                self.held = self.held[j + 1:]
            elif len(self.held) > 41 or "\n" in self.held:  # too long or broken to be a citation
                out.append(self.held[0])
                self.held = self.held[1:]
            else:
                return "".join(out)
        out.append(self.held)
        self.held = ""
        return "".join(out)

    def flush(self) -> str:
        rest, self.held = self.held, ""
        return rest


# ---------------------------------------------------------------- graph


def build_graph():
    g = StateGraph(State)
    for name, fn in [("plan", plan), ("dig_code", dig_code), ("search", search), ("follow", follow), ("grade", grade), ("answer", answer)]:
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_edge("plan", "dig_code")
    g.add_edge("dig_code", "search")
    g.add_edge("search", "follow")
    g.add_edge("follow", "grade")
    g.add_conditional_edges("grade", after_grade, {"search": "search", "answer": "answer"})
    g.add_edge("answer", END)
    return g.compile()


@cache
def graph():
    return build_graph()


def investigate(repo: str, question: str) -> State:
    return graph().invoke({"repo": repo, "question": question})


def investigate_stream(repo: str, question: str):
    """Yield ("step", trail_entry) as nodes finish, ("token", text) while the answer is written,
    and finally ("done", final_state)."""
    final: dict = {"repo": repo, "question": question}
    cites: CitationStream | None = None  # citations are fixed as the answer streams, not after
    for mode, payload in graph().stream(
        {"repo": repo, "question": question}, stream_mode=["updates", "messages"]
    ):
        if mode == "messages":
            chunk, meta = payload
            if meta.get("langgraph_node") == "answer" and chunk.content:
                cites = cites or CitationStream(answer_items(final))
                if text := cites.feed(chunk.content):
                    yield "token", text
            continue
        if cites and "answer" in payload:  # the answer is written: release what was held back
            rest, written = cites.flush(), (payload["answer"] or {}).get("answer", "")
            if "(Note: citation" in written:  # the note answer() adds about citations that match nothing
                rest += "\n\n(Note: citation" + written.split("(Note: citation", 1)[1]
            if rest:
                yield "token", rest
        for node, update in payload.items():
            if not update:
                continue
            new_evidence = update.get("evidence", {})
            for entry in update.get("trail", []):
                refs = entry.get("refs", [])
                pool = new_evidence if node != "grade" else final.get("evidence", {})
                yield "step", {k: v for k, v in entry.items() if k != "refs"} | {
                    "evidence": [_public(pool.get(r)) for r in refs if pool.get(r)]
                }
            for key, value in update.items():
                if key == "evidence":
                    final["evidence"] = merge_evidence(final.get("evidence", {}), value)
                elif key in ("trail", "followed", "queries_done"):
                    final[key] = final.get(key, []) + value
                elif key != "qvec":
                    final[key] = value
    yield "done", final


def _public(ev: Evidence | None) -> dict | None:
    if not ev:
        return None
    return {k: ev[k] for k in ("ref", "kind", "title", "url", "via")} | {"date": ev["date"][:10]}
