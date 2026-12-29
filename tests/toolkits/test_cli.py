"""End-to-end tests for the ``canonarc.cli`` subpackage."""

from __future__ import annotations

import json
from pathlib import Path

from canonarc import EntityRecord, EpisodeInput, EpistemicUpdate, StepDelta, World
from canonarc.cli import build_parser, main
from canonarc.models import EdgeDelta, EntityDelta


def _build_sample_db(db_path: Path) -> None:
    with World(db_path) as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(
                entity_id="char_alice",
                canonical_name="Alice",
                base_attributes={"target_name": "Alisa"},
                state={"mood": "calm"},
            ),
            step=0,
        )
        tl.entities.register(
            EntityRecord(
                entity_id="char_bob",
                canonical_name="Bob",
                state={"mood": "guarded"},
            ),
            step=0,
        )
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="char_alice", state={"mood": "alert"})],
                edges=[
                    EdgeDelta(
                        source_id="char_alice",
                        target_id="char_bob",
                        relation_type="stance",
                        state={"register": "formal"},
                    )
                ],
                episodes=[
                    EpisodeInput(
                        episode_id="ep_secret",
                        predicate="discovery",
                        summary="Alice found the hidden seal.",
                        participants={"char_alice": "actor"},
                        witnesses=["char_alice"],
                    )
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["char_alice"],
                        target_type="entity",
                        target_key="char_alice",
                        as_of_step=1,
                    )
                ],
            ),
            record_checkpoint=True,
        )
        alt = tl.branch(0, "alt")
        alt.commit_step(
            1,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="char_alice", state={"mood": "asleep"})]
            ),
            record_checkpoint=True,
        )


def test_cli_build_parser_lists_all_subcommands() -> None:
    parser = build_parser()
    subcommands: set[str] = set()
    for action in parser._actions:
        if hasattr(action, "choices") and isinstance(action.choices, dict):
            subcommands.update(action.choices.keys())
    assert subcommands == {
        "tree",
        "inspect",
        "epistemic-diff",
        "trace-gaps",
        "diff",
        "history",
        "export",
        "import",
        "verify",
        "duplicates",
        "merge",
    }


def test_cli_inspection_commands_and_error_codes(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "world.sqlite"
    _build_sample_db(db_path)

    # tree (text + json)
    assert main(["tree", str(db_path)]) == 0
    assert "main" in capsys.readouterr().out
    assert main(["tree", str(db_path), "--json"]) == 0
    tree_json = json.loads(capsys.readouterr().out)
    assert {t["timeline_id"] for t in tree_json} == {"main", "alt"}

    # inspect
    assert main(["inspect", str(db_path), "--timeline", "main", "--json"]) == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["timeline_id"] == "main"

    # epistemic-diff with observer chain / public / omniscient
    assert (
        main(
            [
                "epistemic-diff",
                str(db_path),
                "omniscient",
                "public",
                "--perspective",
                "omniscient",
                "--json",
            ]
        )
        == 0
    )
    ediff = json.loads(capsys.readouterr().out)
    assert ediff["observer_a"] == "omniscient"
    assert ediff["observer_b"] == "public"

    # invalid target type -> exit 2
    assert (
        main(
            [
                "epistemic-diff",
                str(db_path),
                "char_alice",
                "char_bob",
                "--target-types",
                "invalid_kind",
            ]
        )
        == 2
    )
    capsys.readouterr()

    # trace-gaps
    assert main(["trace-gaps", str(db_path), "char_alice", "char_bob", "--json"]) == 0
    tg = json.loads(capsys.readouterr().out)
    assert tg["timeline_id"] == "main"

    # diff + missing timeline error
    assert main(["diff", str(db_path), "main", "alt", "--step", "1", "--json"]) == 0
    diff_json = json.loads(capsys.readouterr().out)
    assert diff_json["changed"][0]["subject_key"] == "char_alice"

    assert main(["diff", str(db_path), "main", "nonexistent", "--step", "1"]) == 1
    assert "not found" in capsys.readouterr().err.lower()

    # history + missing timeline
    assert main(["history", str(db_path), "char_alice", "--json"]) == 0
    hist_json = json.loads(capsys.readouterr().out)
    assert len(hist_json) == 2

    assert main(["history", str(db_path), "char_alice", "--timeline", "missing"]) == 1
    capsys.readouterr()


def test_cli_bible_verify_duplicates_and_merge(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "world.sqlite"
    _build_sample_db(db_path)

    # export & import roundtrip
    csv_path = tmp_path / "bible.csv"
    assert main(["export", str(db_path), str(csv_path), "--json"]) == 0
    exp_json = json.loads(capsys.readouterr().out)
    assert exp_json["entity_count"] == 2
    assert csv_path.is_file()

    assert main(["import", str(db_path), str(csv_path), "--dry-run", "--json"]) == 0
    imp_json = json.loads(capsys.readouterr().out)
    assert imp_json["dry_run"] is True

    # verify with conflicting flags -> exit 2
    assert main(["verify", str(db_path), "--json", "--format", "csv"]) == 2
    capsys.readouterr()

    # verify to markdown file
    md_out = tmp_path / "verify.md"
    assert main(["verify", str(db_path), "-o", str(md_out), "--fail-on", "none"]) == 0
    assert "# Verification" in md_out.read_text(encoding="utf-8")

    # duplicates + merge (dry-run)
    assert main(["duplicates", str(db_path), "--json"]) == 0
    assert isinstance(json.loads(capsys.readouterr().out), list)

    assert (
        main(
            [
                "merge",
                str(db_path),
                "char_bob",
                "char_alice",
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    merge_json = json.loads(capsys.readouterr().out)
    assert merge_json["dry_run"] is True
    assert merge_json["duplicate_id"] == "char_bob"
    assert merge_json["canonical_id"] == "char_alice"
