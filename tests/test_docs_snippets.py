"""Documentation integrity, schema/CLI sync, and executable snippet tests."""

from __future__ import annotations

import argparse
import pathlib
import re

import pytest

from canonarc.cli import build_parser
from canonarc.store.sqlite.schema import SCHEMA_SQL, SCHEMA_VERSION

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"

EXECUTABLE_DOC_FILES: tuple[str, ...] = (
    "quickstart.md",
    "handbook.md",
    "episodic-memory.md",
    "series-bible.md",
    "auditing-and-entity-hygiene.md",
    "situated-intent.md",
    "extending-canonarc.md",
    "textbook/ch01-stories-are-not-chat-logs.md",
    "textbook/ch02-identity-archetypes-and-mentions.md",
    "textbook/ch03-asymmetric-social-multigraph.md",
    "textbook/ch04-change-events-and-causality.md",
    "textbook/ch05-branching-realities-and-counterfactual-time.md",
    "textbook/ch06-epistemic-logic-1-knowledge-and-stale-worlds.md",
    "textbook/ch07-epistemic-logic-2-deception-disguises-and-nested-minds.md",
    "textbook/ch08-remembering-what-matters-salience-and-consolidation.md",
    "textbook/ch09-character-voice-and-anti-drift-gates.md",
    "textbook/ch10-closing-the-neuro-symbolic-loop.md",
    "textbook/ch11-under-the-hood-storage-and-recursive-sql.md",
    "textbook/ch12-engineering-and-evaluating-at-scale.md",
    "textbook/appendices.md",
)

_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)#]*)(#[^)]+)?\)")
_PY_BLOCK_RE = re.compile(r"```python\n(.*?)```", re.DOTALL)
_FENCED_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)
_TABLE_RE = re.compile(
    r"CREATE\s+(?:VIRTUAL\s+)?TABLE\s+IF\s+NOT\s+EXISTS\s+(\w+)",
    re.IGNORECASE,
)


def _github_slug(heading: str) -> str:
    # Strip inline markdown formatting (`code`, **bold**, *italic*, [text](url))
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading)
    text = text.replace("`", "").replace("*", "").strip().lower()
    # Keep unicode word chars, spaces, and hyphens; drop punctuation
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r" ", "-", text)


def _collect_heading_anchors(md_path: pathlib.Path) -> set[str]:
    raw = md_path.read_text(encoding="utf-8")
    stripped = _FENCED_BLOCK_RE.sub("", raw)
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    for match in _HEADING_RE.finditer(stripped):
        base = _github_slug(match.group(1))
        if not base:
            continue
        idx = counts.get(base, 0)
        anchors.add(base if idx == 0 else f"{base}-{idx}")
        counts[base] = idx + 1
    return anchors


def _extract_runnable_snippets() -> list[tuple[str, int, str]]:
    cases: list[tuple[str, int, str]] = []
    for filename in EXECUTABLE_DOC_FILES:
        md_path = DOCS_DIR / filename
        text = md_path.read_text(encoding="utf-8")
        for idx, code in enumerate(_PY_BLOCK_RE.findall(text), start=1):
            # Allow explicit opt-out for pseudo-code snippets illustrating external SDKs.
            if code.lstrip().startswith("# doctest: skip"):
                continue
            # Skip short non-standalone API call fragments that assume an existing `tl`.
            if "import " not in code and "from " not in code:
                continue
            cases.append((filename, idx, code))
    return cases


def test_no_broken_relative_links_in_docs() -> None:
    broken: list[tuple[str, str]] = []
    anchor_cache: dict[pathlib.Path, set[str]] = {}
    for md_path in sorted(DOCS_DIR.rglob("*.md")):
        text = _FENCED_BLOCK_RE.sub("", md_path.read_text(encoding="utf-8"))
        for match in _LINK_RE.finditer(text):
            target = match.group(1).strip()
            fragment = (match.group(2) or "").strip()
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = md_path if not target else (md_path.parent / target).resolve()
            if not resolved.exists():
                broken.append((str(md_path.relative_to(DOCS_DIR)), target + fragment))
                continue
            if fragment and resolved.suffix == ".md":
                slug = fragment[1:]
                anchors = anchor_cache.setdefault(resolved, _collect_heading_anchors(resolved))
                if slug not in anchors:
                    broken.append((str(md_path.relative_to(DOCS_DIR)), target + fragment))
    assert broken == [], f"Broken relative doc links or anchors: {broken}"


def test_architecture_docs_match_sqlite_schema() -> None:
    expected_tables = sorted(set(_TABLE_RE.findall(SCHEMA_SQL)))
    assert len(expected_tables) >= 9

    for doc_name in ("architecture.md", "handbook.md"):
        content = (DOCS_DIR / doc_name).read_text(encoding="utf-8")
        missing = [table for table in expected_tables if table not in content]
        assert missing == [], f"{doc_name} is missing SQLite tables: {missing}"
        assert f"Schema v{SCHEMA_VERSION}" in content

    handbook_content = (DOCS_DIR / "handbook.md").read_text(encoding="utf-8")
    assert "on_rejected" not in handbook_content, "handbook.md references non-existent hook on_rejected"


def test_api_reference_documents_all_cli_subcommands() -> None:
    parser = build_parser()
    subcommands: set[str] = set()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            subcommands.update(action.choices.keys())
    assert subcommands

    api_ref = (DOCS_DIR / "api-reference.md").read_text(encoding="utf-8")
    missing = sorted(cmd for cmd in subcommands if f"canonarc {cmd}" not in api_ref)
    assert missing == [], f"api-reference.md is missing CLI subcommands: {missing}"


@pytest.mark.parametrize(
    ("doc_name", "block_index", "code"),
    _extract_runnable_snippets(),
    ids=lambda item: item if isinstance(item, str) else None,
)
def test_doc_python_snippets_execute_cleanly(
    doc_name: str,
    block_index: int,
    code: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {}
    exec(compile(code, f"docs/{doc_name}#block-{block_index}", "exec"), namespace)  # noqa: S102


def test_handbook_capstone_walkthrough_invariants(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    handbook = (DOCS_DIR / "handbook.md").read_text(encoding="utf-8")
    capstone_blocks = [
        code for code in _PY_BLOCK_RE.findall(handbook) if "arthur_study.sqlite" in code
    ]
    assert len(capstone_blocks) == 1, "Expected exactly one Arthur & Merlin capstone block in handbook.md"

    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {}
    exec(compile(capstone_blocks[0], "docs/handbook.md#capstone", "exec"), namespace)  # noqa: S102

    output = capsys.readouterr().out
    assert "=== ARTHUR POV ===" in output
    assert "=== MORDRED POV ===" in output
    assert "=== TIMELINE DIFF" in output

    arthur_part = output.split("=== ARTHUR POV ===")[1].split("=== MORDRED POV ===")[0]
    mordred_part = output.split("=== MORDRED POV ===")[1].split("=== TIMELINE DIFF")[0]
    diff_part = output.split("=== TIMELINE DIFF")[1]

    # Arthur pierces disguise, sees private suspicion, and recalls the dragon prophecy.
    assert "dragon prophecy" in arthur_part
    assert "suspicion=merlin_hiding_prophecy" in arthur_part
    assert "The Grey Pilgrim (pierced)" in arthur_part

    # Mordred is fooled by the disguise, sees only the cover story, and receives zero prophecy leaks.
    assert "dragon prophecy" not in mordred_part
    assert "suspicion=merlin_hiding_prophecy" not in mordred_part
    assert "missing grain ledger" in mordred_part
    assert "masked:char_merlin" in mordred_part

    # Counterfactual branch diff highlights Arthur's state and stance divergence.
    assert "char_arthur:stance->char_merlin" in diff_part


def test_textbook_part1_no_forward_api_leaks() -> None:
    """Enforces the spiral pedagogy contract: Part I code blocks never use Parts II-IV APIs."""
    forbidden_tokens = (
        "POVSpec",
        "VoiceExemplar",
        "StepRunner",
        "BibleService",
        "VerificationService",
        "plan_resume",
        ".branch(",
        ".rollback_to(",
    )
    part1_files = (
        "textbook/ch01-stories-are-not-chat-logs.md",
        "textbook/ch02-identity-archetypes-and-mentions.md",
        "textbook/ch03-asymmetric-social-multigraph.md",
        "textbook/ch04-change-events-and-causality.md",
    )
    leaks: list[tuple[str, str]] = []
    for rel_path in part1_files:
        text = (DOCS_DIR / rel_path).read_text(encoding="utf-8")
        for block in _PY_BLOCK_RE.findall(text):
            for token in forbidden_tokens:
                if token in block:
                    leaks.append((rel_path, token))
    assert leaks == [], f"Part I textbook code blocks leaked forward APIs: {leaks}"


def test_textbook_part2_no_forward_api_leaks() -> None:
    """Enforces the spiral pedagogy contract across Part II (Chapters 5-7)."""
    ch5_path = "textbook/ch05-branching-realities-and-counterfactual-time.md"
    part2_files = (
        ch5_path,
        "textbook/ch06-epistemic-logic-1-knowledge-and-stale-worlds.md",
        "textbook/ch07-epistemic-logic-2-deception-disguises-and-nested-minds.md",
    )
    forbidden_part3_4 = (
        "VoiceExemplar",
        "IngestionGate",
        "StepRunner",
        "InteractiveFictionAdapter",
        "TranslationAdapter",
        "BibleService",
        "VerificationService",
        "plan_resume",
    )
    leaks: list[tuple[str, str]] = []
    for rel_path in part2_files:
        text = (DOCS_DIR / rel_path).read_text(encoding="utf-8")
        for block in _PY_BLOCK_RE.findall(text):
            for token in forbidden_part3_4:
                if token in block:
                    leaks.append((rel_path, token))
            if rel_path == ch5_path and "POVSpec" in block:
                leaks.append((rel_path, "POVSpec"))
    assert leaks == [], f"Part II textbook code blocks leaked forward APIs: {leaks}"


def test_textbook_part3_no_forward_api_leaks() -> None:
    """Enforces the spiral pedagogy contract across Part III (Chapters 8-10)."""
    ch8_path = "textbook/ch08-remembering-what-matters-salience-and-consolidation.md"
    ch9_path = "textbook/ch09-character-voice-and-anti-drift-gates.md"
    ch10_path = "textbook/ch10-closing-the-neuro-symbolic-loop.md"
    part3_files = (ch8_path, ch9_path, ch10_path)
    forbidden_part4 = (
        "BibleService",
        "VerificationService",
        "FuzzyEntityGuardConfig",
        "plan_resume",
        "SQLiteStore",
        "StorageBackend",
    )
    forbidden_before_ch10 = (
        "StepRunner",
        "InteractiveFictionAdapter",
        "TranslationAdapter",
        "SimulationAdapter",
        "ConversationalAdapter",
        "NarrativeToMAdapter",
    )
    forbidden_before_ch9 = ("VoiceExemplar", "IngestionGate", "VoiceBank")
    leaks: list[tuple[str, str]] = []
    for rel_path in part3_files:
        text = (DOCS_DIR / rel_path).read_text(encoding="utf-8")
        for block in _PY_BLOCK_RE.findall(text):
            for token in forbidden_part4:
                if token in block:
                    leaks.append((rel_path, token))
            if rel_path in (ch8_path, ch9_path):
                for token in forbidden_before_ch10:
                    if token in block:
                        leaks.append((rel_path, token))
            if rel_path == ch8_path:
                for token in forbidden_before_ch9:
                    if token in block:
                        leaks.append((rel_path, token))
    assert leaks == [], f"Part III textbook code blocks leaked forward APIs: {leaks}"


def test_textbook_part4_and_completeness() -> None:
    """Verifies Part IV forward-leak discipline and full 12-chapter textbook completeness."""
    textbook_dir = DOCS_DIR / "textbook"
    expected_chapters = [
        "ch01-stories-are-not-chat-logs.md",
        "ch02-identity-archetypes-and-mentions.md",
        "ch03-asymmetric-social-multigraph.md",
        "ch04-change-events-and-causality.md",
        "ch05-branching-realities-and-counterfactual-time.md",
        "ch06-epistemic-logic-1-knowledge-and-stale-worlds.md",
        "ch07-epistemic-logic-2-deception-disguises-and-nested-minds.md",
        "ch08-remembering-what-matters-salience-and-consolidation.md",
        "ch09-character-voice-and-anti-drift-gates.md",
        "ch10-closing-the-neuro-symbolic-loop.md",
        "ch11-under-the-hood-storage-and-recursive-sql.md",
        "ch12-engineering-and-evaluating-at-scale.md",
    ]
    for filename in ("index.md", "appendices.md", *expected_chapters):
        assert (textbook_dir / filename).exists(), f"Missing textbook file: {filename}"

    # Chapter 11 must not forward-leak Chapter 12 Layer 3 hygiene toolkits
    ch11_text = (textbook_dir / expected_chapters[10]).read_text(encoding="utf-8")
    for block in _PY_BLOCK_RE.findall(ch11_text):
        for token in ("BibleService", "VerificationService", "FuzzyEntityGuardConfig", "entities.merge("):
            assert token not in block, f"Chapter 11 leaked Chapter 12 API: {token}"

    # Zero remaining "(Planned" placeholders anywhere in the completed textbook
    for md_path in sorted(textbook_dir.glob("*.md")):
        assert "*(Planned" not in md_path.read_text(encoding="utf-8"), f"Stale Planned marker in {md_path.name}"

    # Sequential Next-chapter chain from Ch. 1 -> Ch. 12 -> appendices.md
    for idx, ch_file in enumerate(expected_chapters):
        content = (textbook_dir / ch_file).read_text(encoding="utf-8")
        next_target = expected_chapters[idx + 1] if idx + 1 < len(expected_chapters) else "appendices.md"
        assert f"]({next_target})" in content, f"{ch_file} does not link forward to {next_target}"
