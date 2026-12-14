"""Tests for the deterministic parts: no Ollama, no network, no repository needed."""

import pytest

from bllame.agent import Evidence, drop_duplicates, fix_citations, with_context
from bllame.config import parse_repo, repo_slug
from bllame.ingest import chunk, clean
from bllame.store import ISSUE_MENTION, PR_IN_SUBJECT


def ev(ref: str, via: str = 'matched "q"', score: float = 0.5) -> Evidence:
    kind = ref.split(":")[0]
    return Evidence(ref=ref, kind=kind, title=ref, date="2026-01-01", url="", text="", via=via, score=score)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("pallets/click", ("pallets", "click")),
        ("https://github.com/pallets/click", ("pallets", "click")),
        ("https://github.com/pallets/click.git", ("pallets", "click")),
        ("encode/httpx/", ("encode", "httpx")),
    ],
)
def test_parse_repo(raw, expected):
    assert parse_repo(raw) == expected


def test_parse_repo_rejects_garbage():
    with pytest.raises(ValueError):
        parse_repo("not a repo")


def test_repo_slug_is_path_safe():
    assert repo_slug("pallets/click") == "pallets__click"


@pytest.mark.parametrize(
    "subject, pr",
    [
        ("remove colorama (#3505)", 3505),
        ("Merge pull request #1784 from pallets/windows-requires-colorama", 1784),
        ("remove colorama", None),
    ],
)
def test_pr_number_in_commit_subject(subject, pr):
    m = PR_IN_SUBJECT.search(subject)
    assert (int(m.group(1) or m.group(2)) if m else None) == pr


def test_issue_mentions():
    text = "fixes #12, see gh-34 and (#56). Not a#78 or #abc."
    assert [int(n) for n in ISSUE_MENTION.findall(text)] == [12, 34, 56]


def test_clean_strips_template_comments():
    assert clean("Hi\n<!-- fill this in -->\n\n\n\nThere") == "Hi\n\nThere"


def test_chunk_repeats_header_and_respects_size():
    body = "\n\n".join(f"paragraph {i} " + "x" * 300 for i in range(12))
    chunks = chunk("PR #1: title", body, size=1000)
    assert len(chunks) > 1
    assert all(c.startswith("PR #1: title\n\n") for c in chunks)
    assert all(len(c) <= 1000 + len("PR #1: title\n\n") + 400 for c in chunks)


def test_chunk_splits_one_giant_paragraph():
    chunks = chunk("H", "y" * 3500, size=1000)
    assert len(chunks) == 4


def test_chunk_empty_body_keeps_header():
    assert chunk("Issue #9: crash", "") == ["Issue #9: crash"]


ITEMS = [ev("commit:745464765a3fc9ddd5f9"), ev("pr:3505"), ev("issue:2986")]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("plain [1] and [2, 3]", "plain [1] and [2, 3]"),
        ("by hash [74546476]", "by hash [1]"),
        ("all-digit hash [745464765]", "all-digit hash [1]"),
        ("by number [PR #3505] and [#2986]", "by number [2] and [3]"),
        ("mixed [74546476, PR #3505]", "mixed [1][2]"),
        ("unknown [deadbeef1] and [note]", "unknown [deadbeef1] and [note]"),
    ],
)
def test_fix_citations(text, expected):
    assert fix_citations(text, ITEMS) == expected


def test_context_pulls_in_merging_pr_and_its_issue():
    evidence = {
        e["ref"]: e
        for e in [
            ev("commit:745464765a3fc9ddd5f9"),
            ev("pr:3505", via="merged commit 74546476"),
            ev("issue:2986", via="closed by PR #3505"),
            ev("pr:1", via="merged commit 00000000"),
        ]
    }
    assert with_context(["commit:745464765a3fc9ddd5f9"], evidence) == [
        "commit:745464765a3fc9ddd5f9",
        "pr:3505",
        "issue:2986",
    ]


def test_context_pulls_in_fixing_pr_for_an_issue():
    evidence = {e["ref"]: e for e in [ev("issue:3740"), ev("pr:3739", via="fixes issue #3740")]}
    assert with_context(["issue:3740"], evidence) == ["issue:3740", "pr:3739"]


def test_context_respects_cap():
    evidence = {f"pr:{i}": ev(f"pr:{i}") for i in range(10)}
    assert len(with_context(list(evidence), evidence, cap=7)) == 7


def titled(ref: str, title: str) -> Evidence:
    e = ev(ref)
    e["title"] = title
    return e


def test_duplicates_merge_a_refiled_issue():
    evidence = {e["ref"]: e for e in [
        titled("issue:3416", "_pipepager mis-detects raw-mode flag, enabling color from any 'r'/'R' substring"),
        titled("issue:3417", "_pipepager mis-detects raw-mode flag, enabling colour from any 'r'/'R' substring"),
        titled("issue:3731", "echo_via_pager on Windows fails with WinError 32"),
    ]}
    assert drop_duplicates(["issue:3416", "issue:3417", "issue:3731"], evidence) == ["issue:3416", "issue:3731"]


def test_duplicates_keep_a_pr_and_its_issue_with_the_same_title():
    evidence = {e["ref"]: e for e in [titled("issue:3700", "Deprecate isolated_filesystem()"), titled("pr:3704", "Deprecate isolated_filesystem()")]}
    assert drop_duplicates(["issue:3700", "pr:3704"], evidence) == ["issue:3700", "pr:3704"]


def test_duplicates_leave_commits_alone():
    evidence = {e["ref"]: e for e in [titled("commit:aaaa1111", "Merge branch 'stable'"), titled("commit:bbbb2222", "Merge branch 'stable'")]}
    assert drop_duplicates(["commit:aaaa1111", "commit:bbbb2222"], evidence) == ["commit:aaaa1111", "commit:bbbb2222"]


def test_activity_fills_empty_months():
    import sqlite3

    from bllame.store import SCHEMA, activity

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    conn.execute("INSERT INTO commits (repo, sha, date) VALUES ('o/r', 'a', '2023-11-02T10:00:00Z')")
    conn.execute("INSERT INTO commits (repo, sha, date) VALUES ('o/r', 'b', '2023-11-20T10:00:00Z')")
    conn.execute("INSERT INTO issues (repo, number, created_at) VALUES ('o/r', 1, '2024-01-05T00:00:00Z')")
    conn.execute("INSERT INTO prs (repo, number, created_at) VALUES ('x/y', 9, '2020-01-01T00:00:00Z')")
    got = activity(conn, "o/r")
    assert got["months"] == ["2023-11", "2023-12", "2024-01"]
    assert got["commit"] == [2, 0, 0] and got["issue"] == [0, 0, 1] and got["pr"] == [0, 0, 0]
    assert activity(conn, "none/here") == {"months": [], "commit": [], "pr": [], "issue": []}


@pytest.mark.parametrize("size", [1, 2, 3, 5, 8, 40])
def test_citation_stream_matches_fix_citations_however_the_text_is_split(size):
    from bllame.agent import CitationStream

    text = (
        "Removed [74546476] after [PR #3505, #2986] and [1]. Arrays [0:3] stay, as does a\n"
        "[bracket that opens\nand never closes, or one far too long to be a citation at all, ever] and [2]"
    )
    stream = CitationStream(ITEMS)
    out = "".join(stream.feed(text[i:i + size]) for i in range(0, len(text), size)) + stream.flush()
    assert out == fix_citations(text, ITEMS)
    assert out.startswith("Removed [1] after [2][3] and [1].")


def test_citation_stream_holds_only_an_open_bracket():
    from bllame.agent import CitationStream

    stream = CitationStream(ITEMS)
    assert stream.feed("as shown in [745") == "as shown in "
    assert stream.feed("46476] today") == "[1] today"
    assert stream.feed(" [unfinished") == " " and stream.flush() == "[unfinished"
