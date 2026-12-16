from __future__ import annotations

from canonarc import EntityRecord, EpisodeRecord, StepContext
from canonarc.models import DirectedEdgeRecord, POVView, SituatedDigest, VoiceExemplar
from canonarc.presets import SituatedPromptAdapter, SocialDeductionAdapter


def _social_context() -> StepContext:
    discussions = [
        EpisodeRecord(
            episode_id=f"ep_disc_{index:02d}",
            predicate="discussion",
            summary=f"Discussion marker d{index:02d} about the table.",
            step=10 + index,
            seq=index,
            witnesses=["char_merlin", "char_arthur", "char_gwen"],
        )
        for index in range(1, 13)
    ]
    actions = [
        EpisodeRecord(
            episode_id="ep_prop",
            predicate="team_proposal",
            summary="Leader proposed team [0, 1].",
            step=2,
            witnesses=["char_merlin", "char_arthur", "char_gwen"],
        ),
        EpisodeRecord(
            episode_id="ep_vote",
            predicate="team_vote",
            summary="Team [0, 1] was approved.",
            step=3,
            witnesses=["char_merlin", "char_arthur", "char_gwen"],
        ),
        EpisodeRecord(
            episode_id="ep_quest",
            predicate="quest_outcome",
            summary="Mission 1 failed with 1 fail card.",
            step=4,
            witnesses=["char_merlin", "char_arthur", "char_gwen"],
        ),
    ]
    private_episode = EpisodeRecord(
        episode_id="ep_night",
        predicate="night_reveal",
        summary="SECRET NIGHT REVEAL: char_arthur is Evil.",
        step=0,
        witnesses=[],
    )
    common_ids = [episode.episode_id for episode in (*actions, *discussions)]
    view = POVView(
        pov_chain=["char_merlin"],
        common_knowledge_episode_ids=common_ids,
    )
    edges = (
        DirectedEdgeRecord(
            source_id="char_merlin",
            target_id="char_arthur",
            relation_type="stance",
            state={"suspicion": 0.9, "confidence": 0.8},
        ),
        DirectedEdgeRecord(
            source_id="char_arthur",
            target_id="char_gwen",
            relation_type="facade",
            state={"stated_stance": 0.5, "evidence": "Arthur praised Gwen."},
        ),
        DirectedEdgeRecord(
            source_id="char_merlin",
            target_id="char_arthur",
            relation_type="facade",
            state={"stated_stance": 0.0, "source": "night_phase_facade"},
        ),
        DirectedEdgeRecord(
            source_id="char_merlin",
            target_id="char_arthur",
            relation_type="contradiction",
            state={
                "count": 2,
                "latest_kind": "commitment_breach",
                "latest_summary": "bait switch",
            },
        ),
    )
    voice = [
        VoiceExemplar(
            exemplar_id="vx1",
            step=20,
            speaker_id="char_merlin",
            text="Discussion marker d12 about the table.",
        ),
        VoiceExemplar(
            exemplar_id="vx2",
            step=20,
            speaker_id="char_merlin",
            text="A distinct voice anchor survives.",
        ),
    ]
    return StepContext(
        timeline_id="main",
        step=30,
        entities=[
            EntityRecord(
                entity_id="char_merlin",
                canonical_name="Merlin",
                kind="character",
                state={"seat": 0},
                private_state={"role": "Merlin"},
            ),
            EntityRecord(
                entity_id="char_arthur",
                canonical_name="Arthur",
                kind="character",
            ),
            EntityRecord(
                entity_id="char_gwen",
                canonical_name="Gwen",
                kind="character",
            ),
        ],
        active_edges=list(edges),
        episodes=[private_episode, *actions, *discussions],
        voice_exemplars=voice,
        view=view,
        entity_names={
            "char_merlin": "Merlin",
            "char_arthur": "Arthur",
            "char_gwen": "Gwen",
        },
    )


def test_social_deduction_adapter_five_blocks_and_closed_pov_separation() -> None:
    ctx = _social_context()
    adapter = SocialDeductionAdapter(max_discussion_episodes=10)
    rendered = adapter.render(ctx)

    headings = [
        "#### Focal Identity & Private Knowledge:",
        "#### Public Action, Vote & Outcome Ledger:",
        "#### Private Episodes:",
        "#### Private Stance Edges:",
        "#### Public Stances & Credibility:",
        "#### Recent Public Discussion:",
        "#### Voice Anchors:",
    ]
    assert [rendered.index(heading) for heading in headings] == sorted(
        rendered.index(heading) for heading in headings
    )
    # Prefix-cache layout: the stable identity and append-only ledger come
    # first, and the volatile current-step marker is below them.
    assert rendered.startswith("#### Focal Identity & Private Knowledge:")
    assert not rendered.startswith("### Social Deduction Context")
    step_header = f"### Social Deduction Context (Step {ctx.step})"
    assert rendered.index(step_header) > rendered.index(
        "#### Public Action, Vote & Outcome Ledger:"
    )
    # Static private reveal episodes stay in the cacheable prefix.
    assert rendered.index(step_header) > rendered.index(
        "#### Private Episodes:"
    )
    assert rendered.index(step_header) < rendered.index(
        "#### Recent Public Discussion:"
    )

    private_block = rendered.split("#### Public Stances & Credibility:")[0]
    public_and_after = rendered.split("#### Public Stances & Credibility:", 1)[1]
    assert "role=Merlin" in private_block
    assert "SECRET NIGHT REVEAL" in private_block
    assert "suspicion=0.9" in private_block
    assert "role=Merlin" not in public_and_after
    assert "SECRET NIGHT REVEAL" not in public_and_after
    assert "suspicion=0.9" not in public_and_after
    # Private seeded facade edges must not be presented as public stances.
    assert "night_phase_facade" not in public_and_after
    assert "stated_stance=0.5" in public_and_after
    assert "bait switch" in public_and_after

    action_block = rendered.split(
        "#### Public Action, Vote & Outcome Ledger:"
    )[1].split("#### Recent Public Discussion:")[0]
    assert "Leader proposed team [0, 1]." in action_block
    assert "Team [0, 1] was approved." in action_block
    assert "Mission 1 failed with 1 fail card." in action_block

    discussion_block = rendered.split("#### Recent Public Discussion:")[1].split(
        "#### Voice Anchors:"
    )[0]
    assert "Discussion marker d01" not in discussion_block
    assert "Discussion marker d02" not in discussion_block
    assert "Discussion marker d03" in discussion_block
    assert "Discussion marker d12" in discussion_block
    # The action ledger is never truncated by the discussion tail.
    assert "Leader proposed team [0, 1]." in action_block

    voice_block = rendered.split("#### Voice Anchors:")[1]
    assert "A distinct voice anchor survives." in voice_block
    assert "Discussion marker d12" not in voice_block


def test_social_deduction_adapter_composes_with_situated_adapter() -> None:
    ctx = _social_context()
    adapter = SocialDeductionAdapter(max_discussion_episodes=4)
    wrapped = SituatedPromptAdapter(adapter)
    digest = SituatedDigest(
        focal_entity_id="char_merlin",
        step=30,
        private_state={"role": "Merlin"},
    )
    rendered = wrapped.render_turn(ctx, digest=digest)
    assert "#### Situated Subtext & Response Directives:" in rendered
    assert rendered.index("#### Situated Subtext & Response Directives:") > rendered.index(
        "#### Voice Anchors:"
    )
    assert "#### Public Action, Vote & Outcome Ledger:" in rendered


def test_social_deduction_config_is_exported() -> None:
    from canonarc.presets import social_deduction_config

    config = social_deduction_config()
    assert config.graph.has_tier(1)
    assert config.graph.has_tier(6)


def test_social_deduction_adapter_cacheable_prefix_survives_step_and_discussion() -> None:
    ctx = _social_context()
    adapter = SocialDeductionAdapter(max_discussion_episodes=5)
    first = adapter.render(ctx)

    extra_discussion = EpisodeRecord(
        episode_id="ep_disc_new",
        predicate="discussion",
        summary="A new public discussion line.",
        step=31,
        seq=13,
        witnesses=["char_merlin", "char_arthur", "char_gwen"],
    )
    changed = ctx.model_copy(
        update={"step": 31, "episodes": [*ctx.episodes, extra_discussion]}
    )
    second = adapter.render(changed)

    # The identity + append-only action ledger prefix must be byte-identical
    # across turns; only the volatile tail beginning at the step marker may
    # change.
    marker = "\n### Social Deduction Context (Step"
    assert first.split(marker, 1)[0] == second.split(marker, 1)[0]
    assert first != second
