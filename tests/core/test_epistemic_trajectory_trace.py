from __future__ import annotations

import json
from pathlib import Path

from canonarc import POVSpec, StepDelta, World
from canonarc.cli import main as cli_main
from canonarc.engine import Timeline
from canonarc.models import EpisodeInput


def _build_world(db_path: str | Path = ":memory:") -> tuple[World, Timeline]:
    world = World(db_path)
    tl = world.timeline("main")
    tl.commit_step(
        1,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_secret",
                    predicate="event",
                    summary="Alice hid the key.",
                    participants={"alice": "actor"},
                ),
                EpisodeInput(
                    episode_id="ep_sealed",
                    predicate="event",
                    summary="Alice sealed the letter.",
                    participants={"alice": "actor"},
                ),
            ],
        ),
    )
    for episode_id in ("ep_secret", "ep_sealed"):
        tl.epistemics.record_belief(
            1,
            observer_chain=["alice"],
            target_type="episode",
            target_key=episode_id,
            source="perception",
        )

    # Step 2: public truth about ep_sealed, public cover story about ep_secret.
    tl.epistemics.record_common_knowledge(
        2,
        public=True,
        target_type="episode",
        target_key="ep_sealed",
        source="testimony",
    )
    tl.epistemics.record_common_knowledge(
        2,
        public=True,
        target_type="episode",
        target_key="ep_secret",
        source="testimony",
        believed_payload={"summary": "Alice was reading quietly."},
        is_deceptive=True,
    )

    # Step 3: truthful recap closes the gap on ep_secret and pierces the cover story.
    tl.epistemics.record_common_knowledge(
        3,
        public=True,
        target_type="episode",
        target_key="ep_secret",
        source="testimony",
    )
    return world, tl


def test_trace_gaps_reports_creation_deception_and_recap_closure() -> None:
    world, tl = _build_world()
    report = tl.epistemics.trace_gaps(
        "alice", POVSpec.public(), from_step=0, to_step=3
    )
    assert report.observer_a_label == "alice"
    assert report.observer_b_label == "public"
    assert report.start_step == 0
    assert report.end_step == 3

    points = {
        (point.step, point.kind, point.target_type, point.target_key)
        for point in report.turning_points
    }
    assert (1, "gap_opened", "episode", "ep_secret") in points
    assert (1, "gap_opened", "episode", "ep_sealed") in points
    assert (2, "gap_closed", "episode", "ep_sealed") in points
    assert (2, "deception_started", "episode", "ep_secret") in points
    assert (3, "deception_pierced", "episode", "ep_secret") in points
    assert report.final_diff.gaps == []

    # The generalized diff accepts POVSpec and literal special observers.
    public_diff = tl.epistemics.diff("alice", POVSpec.public(), at_step=2)
    assert public_diff.observer_b == "public"
    omniscient_diff = tl.epistemics.diff("alice", "omniscient", at_step=2)
    assert omniscient_diff.observer_b == "omniscient"
    assert omniscient_diff.perspective == "omniscient"
    world.close()


def test_cli_trace_gaps_accepts_public_reader_and_omniscient(
    tmp_path: Path, capsys
) -> None:
    db_path = tmp_path / "trajectory.db"
    world, _ = _build_world(db_path)
    world.close()

    rc = cli_main(
        [
            "trace-gaps",
            str(db_path),
            "alice",
            "public",
            "--from-step",
            "0",
            "--to-step",
            "3",
            "--json",
        ]
    )
    assert rc == 0
    public_out = json.loads(capsys.readouterr().out)
    assert public_out["observer_a_label"] == "alice"
    assert public_out["observer_b_label"] == "public"
    assert public_out["start_step"] == 0
    assert public_out["end_step"] == 3
    point_tuples = {
        (point["step"], point["kind"], point["target_key"])
        for point in public_out["turning_points"]
    }
    assert (2, "deception_started", "ep_secret") in point_tuples
    assert (3, "deception_pierced", "ep_secret") in point_tuples
    assert public_out["final_diff"]["gaps"] == []

    rc = cli_main(
        [
            "trace-gaps",
            str(db_path),
            "alice",
            "reader",
            "--from-step",
            "0",
            "--to-step",
            "3",
            "--json",
        ]
    )
    assert rc == 0
    reader_out = json.loads(capsys.readouterr().out)
    assert reader_out["observer_b_label"] == "reader"
    assert any(
        point["kind"] == "deception_started"
        for point in reader_out["turning_points"]
    )

    rc = cli_main(
        [
            "trace-gaps",
            str(db_path),
            "alice",
            "omniscient",
            "--from-step",
            "0",
            "--to-step",
            "3",
            "--json",
        ]
    )
    assert rc == 0
    omniscient_out = json.loads(capsys.readouterr().out)
    assert omniscient_out["observer_b_label"] == "omniscient"
    assert omniscient_out["final_diff"]["perspective"] == "omniscient"
