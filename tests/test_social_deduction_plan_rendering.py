"""Tests for opt-in social-deduction plan and board-invariant rendering."""

from __future__ import annotations

from canonarc.models import StepContext
from canonarc.presets import SocialDeductionAdapter


def test_social_deduction_adapter_renders_plan_and_board_invariants_opt_in() -> None:
    ctx = StepContext(
        timeline_id="main",
        step=3,
        tentative_turn_plan="- Tentative team proposal: [0, 1] (confident).",
        board_invariants=[
            "Board slots: exactly 2 players.",
            "A successful quest does not prove its team Good.",
        ],
    )
    plain = SocialDeductionAdapter().render(ctx)
    assert "Pre-Computed Tentative Turn Plan" not in plain
    assert "Active Board Invariants" not in plain
    rendered = SocialDeductionAdapter(
        include_tentative_turn_plan=True,
        include_board_invariants=True,
    ).render(ctx)
    assert "#### Pre-Computed Tentative Turn Plan:" in rendered
    assert "Tentative team proposal: [0, 1]" in rendered
    assert "#### Active Board Invariants:" in rendered
    assert "exactly 2 players" in rendered


def test_social_deduction_adapter_reads_plan_from_focal_entity_state() -> None:
    from canonarc.models import ProjectedEntity

    ctx = StepContext(
        timeline_id="main",
        step=2,
        entities=[
            ProjectedEntity(
                entity_id="p0",
                canonical_name="Player 0",
                kind="character",
                state={"tentative_turn_plan": "- vote Approve"},
                private_state={"board_invariants": ["Rejection count 4."]},
            )
        ],
    )
    rendered = SocialDeductionAdapter(
        focal_entity_id="p0",
        include_tentative_turn_plan=True,
        include_board_invariants=True,
    ).render(ctx)
    assert "vote Approve" in rendered
    assert "Rejection count 4." in rendered
