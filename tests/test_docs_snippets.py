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
    "episodic-memory.md",
    "series-bible.md",
    "auditing-and-entity-hygiene.md",
    "extending-canonarc.md",
)

_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)#]+)(#[^)]+)?\)")
_PY_BLOCK_RE = re.compile(r"```python\n(.*?)```", re.DOTALL)
_TABLE_RE = re.compile(
    r"CREATE\s+(?:VIRTUAL\s+)?TABLE\s+IF\s+NOT\s+EXISTS\s+(\w+)",
    re.IGNORECASE,
)


def _extract_runnable_snippets() -> list[tuple[str, int, str]]:
    cases: list[tuple[str, int, str]] = []
    for filename in EXECUTABLE_DOC_FILES:
        md_path = DOCS_DIR / filename
        text = md_path.read_text(encoding="utf-8")
        for idx, code in enumerate(_PY_BLOCK_RE.findall(text), start=1):
            # Skip short non-standalone API call fragments that assume an existing `tl`.
            if "import " not in code and "from " not in code:
                continue
            cases.append((filename, idx, code))
    return cases


def test_no_broken_relative_links_in_docs() -> None:
    broken: list[tuple[str, str]] = []
    for md_path in sorted(DOCS_DIR.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        for match in _LINK_RE.finditer(text):
            target = match.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md_path.parent / target).resolve()
            if not resolved.exists():
                broken.append((md_path.name, target))
    assert broken == [], f"Broken relative doc links: {broken}"


def test_architecture_docs_match_sqlite_schema() -> None:
    expected_tables = sorted(set(_TABLE_RE.findall(SCHEMA_SQL)))
    assert len(expected_tables) >= 9

    for doc_name in ("architecture.md", "handbook.md"):
        content = (DOCS_DIR / doc_name).read_text(encoding="utf-8")
        missing = [table for table in expected_tables if table not in content]
        assert missing == [], f"{doc_name} is missing SQLite tables: {missing}"

    arch_content = (DOCS_DIR / "architecture.md").read_text(encoding="utf-8")
    assert f"Schema v{SCHEMA_VERSION}" in arch_content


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
    doc_name: str, block_index: int, code: str
) -> None:
    namespace: dict[str, object] = {}
    exec(compile(code, f"docs/{doc_name}#block-{block_index}", "exec"), namespace)  # noqa: S102
