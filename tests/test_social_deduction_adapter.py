from __future__ import annotations

from canonarc import EntityRecord, EpisodeRecord, StepContext
from canonarc.episodic import CallableEpisodeConsolidator, ConsolidationSummary
from canonarc.models import DirectedEdgeRecord, POVView, SituatedDigest, VoiceExemplar
from canonarc.presets import (
    DEFAULT_DIGEST_PREDICATES,
    PhaseDigestConsolidator,
    SituatedPromptAdapter,
    SocialDeductionAdapter,
    build_phase_digest_episode,
)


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


def _phase_digest_episode() -> EpisodeRecord:
    return EpisodeRecord(
        episode_id="ep_digest_m0",
        predicate="phase_digest",
        summary="Mission 1: team [0, 1] failed; Player 2 opposed it.",
        step=5,
        seq=0,
        witnesses=["char_merlin", "char_arthur", "char_gwen"],
        metadata={
            "kind": "phase_digest",
            "phase_id": "Mission 1",
            "source_episode_ids": ["ep_disc_01", "ep_disc_02"],
        },
    )


def test_phase_digest_rendering_suppresses_consolidated_discussion() -> None:
    ctx = _social_context()
    digest = _phase_digest_episode()
    ctx = ctx.model_copy(update={"episodes": [*ctx.episodes, digest]})
    adapter = SocialDeductionAdapter(max_discussion_episodes=10)
    rendered = adapter.render(ctx)

    assert "#### Consolidated Phase Digests:" in rendered
    assert "Mission 1: team [0, 1] failed; Player 2 opposed it." in rendered
    assert "[id=ep_digest_m0]" in rendered
    step_header = f"### Social Deduction Context (Step {ctx.step})"
    assert (
        rendered.index("#### Private Episodes:")
        < rendered.index("#### Consolidated Phase Digests:")
        < rendered.index(step_header)
        < rendered.index("#### Recent Public Discussion:")
    )

    discussion_block = rendered.split("#### Recent Public Discussion:")[1].split(
        "#### Voice Anchors:"
    )[0]
    # The two covered turns are replaced by the digest and no longer rendered.
    assert "Discussion marker d01" not in discussion_block
    assert "Discussion marker d02" not in discussion_block
    # Active-phase and later unconsolidated turns remain verbatim.
    assert "Discussion marker d03" in discussion_block
    assert "Discussion marker d12" in discussion_block
    assert "Mission 1: team [0, 1] failed" not in discussion_block


def test_phase_digest_prefix_stays_byte_identical_within_a_phase() -> None:
    ctx = _social_context()
    digest = _phase_digest_episode()
    ctx = ctx.model_copy(update={"episodes": [*ctx.episodes, digest]})
    adapter = SocialDeductionAdapter(max_discussion_episodes=5)
    first = adapter.render(ctx)

    extra_discussion = EpisodeRecord(
        episode_id="ep_disc_new",
        predicate="discussion",
        summary="A unconsolidated active-phase line.",
        step=31,
        seq=13,
        witnesses=["char_merlin", "char_arthur", "char_gwen"],
    )
    changed = ctx.model_copy(
        update={"step": 31, "episodes": [*ctx.episodes, extra_discussion]}
    )
    second = adapter.render(changed)

    marker = "\n### Social Deduction Context (Step"
    assert first.split(marker, 1)[0] == second.split(marker, 1)[0]
    assert first != second
    assert "#### Consolidated Phase Digests:" in first.split(marker, 1)[0]


def _discussion_with_acts(
    episode_id: str,
    *,
    step: int,
    actor_id: str,
    speech_acts: list[dict],
    text: str,
) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=episode_id,
        predicate="discussion",
        summary=f"{actor_id} says: {text}",
        step=step,
        witnesses=["player_0", "player_1", "player_2", "player_3"],
        participants={actor_id: "speaker"},
        metadata={
            "kind": "discussion",
            "actor_id": actor_id,
            "speaker": int(actor_id.split("_")[1]),
            "text": text,
            "speech_acts": speech_acts,
        },
    )


def _phase_with_discussion() -> list[EpisodeRecord]:
    return [
        EpisodeRecord(
            episode_id="ep_night_secret",
            predicate="night_reveal",
            summary="SECRET NIGHT REVEAL: player_1 is Evil.",
            step=0,
            witnesses=[],
            metadata={"private": True},
        ),
        _discussion_with_acts(
            "d1",
            step=1,
            actor_id="player_0",
            speech_acts=[
                {"kind": "endorse", "actor_id": "player_0", "targets": ["player_1"]}
            ],
            text="I trust Player 1.",
        ),
        _discussion_with_acts(
            "d2",
            step=2,
            actor_id="player_2",
            speech_acts=[
                {"kind": "endorse", "actor_id": "player_2", "targets": ["player_0"]},
                {"kind": "accuse", "actor_id": "player_2", "targets": ["player_1"]},
            ],
            text="Player 0 looks fine and Player 1 is suspicious.",
        ),
        _discussion_with_acts(
            "d3",
            step=3,
            actor_id="player_3",
            speech_acts=[
                {"kind": "accuse", "actor_id": "player_3", "targets": ["player_0"]}
            ],
            text="Player 0 is Evil.",
        ),
        _discussion_with_acts(
            "d4",
            step=4,
            actor_id="player_1",
            speech_acts=[
                {"kind": "accuse", "actor_id": "player_1", "targets": ["player_2"]},
                {"kind": "endorse", "actor_id": "player_1", "targets": ["player_0"]},
            ],
            text="Player 2 is suspicious but Player 0 is clean.",
        ),
        EpisodeRecord(
            episode_id="prop1",
            predicate="team_proposal",
            summary="Mission 1, round 0: leader Player 0 proposed team [0, 1].",
            step=5,
            witnesses=["player_0", "player_1", "player_2", "player_3"],
            participants={"player_0": "proposer"},
            metadata={
                "kind": "team_proposal",
                "mission_id": 0,
                "actor_id": "player_0",
                "leader": 0,
                "team": [0, 1],
                "selected_targets": ["player_0", "player_1"],
            },
        ),
        EpisodeRecord(
            episode_id="vote1",
            predicate="team_vote",
            summary="Mission 1, round 0: team [0, 1] was approved.",
            step=6,
            witnesses=["player_0", "player_1", "player_2", "player_3"],
            metadata={
                "kind": "team_vote",
                "mission_id": 0,
                "team": [0, 1],
                "approved": True,
                "vote_records": [
                    {
                        "actor_id": "player_1",
                        "approved_targets": ["player_0", "player_1", "player_2"],
                    },
                    {
                        "actor_id": "player_0",
                        "opposed_targets": ["player_0", "player_1"],
                    },
                    {
                        "actor_id": "player_2",
                        "approved_targets": ["player_0", "player_1"],
                    },
                ],
            },
        ),
        EpisodeRecord(
            episode_id="quest1",
            predicate="quest_outcome",
            summary="Mission 1: team [0, 1] failed with 1 fail card(s).",
            step=7,
            witnesses=["player_0", "player_1", "player_2", "player_3"],
            metadata={
                "kind": "quest_outcome",
                "mission_id": 0,
                "team": [0, 1],
                "team_ids": ["player_0", "player_1"],
                "num_fails": 1,
                "success": False,
            },
        ),
    ]


def test_phase_digest_consolidator_closed_pov_advocacy_and_flips() -> None:
    names = {
        "player_0": "Alice",
        "player_1": "Bob",
        "player_2": "Cara",
        "player_3": "Dan",
    }
    summary = PhaseDigestConsolidator().summarize_episodes(
        _phase_with_discussion(),
        entity_names=names,
        chapter_id="Mission 1",
    )

    assert "SECRET NIGHT REVEAL" not in summary.summary
    assert "player_1 is Evil" not in summary.summary
    assert "Mission 1: team [0, 1] failed" in summary.summary
    assert "Proposal rounds: 1" in summary.summary
    assert "leaders: Alice" in summary.summary
    parts = summary.summary.split(" | ")
    advocated = next(part for part in parts if part.startswith("Advocated:"))
    opposed = next(part for part in parts if part.startswith("Opposed:"))
    flips = next(part for part in parts if part.startswith("Flips:"))
    assert "Alice" in advocated and "Bob" in advocated
    assert "Cara" in opposed and "Dan" in opposed
    assert "accuse_then_support" in flips
    assert "endorse_then_oppose" in flips
    # The failed mission raises the consolidation salience above the base.
    assert summary.salience == 7.5


def test_build_phase_digest_episode_intersects_witnesses_and_supports_plugins() -> None:
    assert "phase_digest" in DEFAULT_DIGEST_PREDICATES
    episodes = [
        EpisodeRecord(
            episode_id="d1",
            predicate="discussion",
            summary="A plain prose turn.",
            step=1,
            witnesses=["a", "b", "c"],
        ),
        EpisodeRecord(
            episode_id="d2",
            predicate="discussion",
            summary="Another plain prose turn.",
            step=2,
            witnesses=["b", "c", "d"],
        ),
        EpisodeRecord(
            episode_id="night",
            predicate="night_reveal",
            summary="PRIVATE secret.",
            step=0,
            witnesses=[],
            metadata={"private": True},
        ),
    ]
    calls: list[tuple[tuple[str, ...], str | None]] = []

    def summarize(eps, **kwargs):
        calls.append((tuple(ep.episode_id for ep in eps), kwargs.get("chapter_id")))
        return ConsolidationSummary(
            summary="custom plugin digest",
            salience=7.0,
            key_participant_ids=("b",),
            location_id="loc_hall",
        )

    digest = build_phase_digest_episode(
        episodes,
        phase_id="Mission 7",
        episode_id="ep_phase_digest_m7",
        consolidator=CallableEpisodeConsolidator(summarize),
        entity_names={"a": "A", "b": "B", "c": "C", "d": "D"},
    )
    assert digest is not None
    assert digest.episode_id == "ep_phase_digest_m7"
    assert digest.predicate == "phase_digest"
    assert digest.summary == "custom plugin digest"
    assert digest.salience == 7.0
    assert digest.witnesses == ["b", "c"]
    assert digest.participants == {"b": "participant"}
    assert digest.location_id == "loc_hall"
    assert digest.metadata["phase_id"] == "Mission 7"
    assert digest.metadata["source_episode_ids"] == ["d1", "d2"]
    assert digest.metadata["kind"] == "phase_digest"
    assert calls and calls[0][0] == ("d1", "d2")
    assert calls and calls[0][1] == "Mission 7"

    # No public discussion means no digest and no bloat for --no-discussion.
    assert (
        build_phase_digest_episode(
            [
                episodes[2],
                EpisodeRecord(
                    episode_id="proposal",
                    predicate="team_proposal",
                    summary="Leader proposed a team.",
                    step=3,
                    witnesses=["a", "b"],
                ),
            ],
            phase_id="Mission 8",
        )
        is None
    )


def test_phase_digest_falls_back_to_heuristic_for_plain_prose() -> None:
    episodes = [
        EpisodeRecord(
            episode_id="d1",
            predicate="discussion",
            summary="The table debated whether the quiet player was trustworthy.",
            step=1,
            witnesses=["a", "b"],
        ),
        EpisodeRecord(
            episode_id="d2",
            predicate="discussion",
            summary="The leader promised a different roster next round.",
            step=2,
            witnesses=["a", "b"],
        ),
    ]
    summary = PhaseDigestConsolidator().summarize_episodes(episodes)
    assert "The table debated" in summary.summary
    assert "The leader promised" in summary.summary
    assert summary.salience == 6.5
