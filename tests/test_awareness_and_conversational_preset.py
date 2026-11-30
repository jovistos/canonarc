from __future__ import annotations

import pytest

from canonarc import (
    AliasRecord,
    CanonArcEngine,
    CoLocationObservabilityPolicy,
    ConversationalPreset,
    EntityDelta,
    EntityRecord,
    EpisodeRecord,
    EpistemicUpdate,
    InteractiveFictionPreset,
    SimulationPreset,
    StepContext,
    StepDelta,
    TargetAwarenessReport,
    TranslationPreset,
)


def _seed_three_party_engine(
    *,
    preset=None,
    observability_policy=None,
    epistemic_default: str = "open",
) -> CanonArcEngine:
    engine = CanonArcEngine(
        ":memory:",
        preset=preset or ConversationalPreset(),
        observability_policy=observability_policy,
        epistemic_default=epistemic_default,
    )
    engine.commit_step(
        1,
        StepDelta(
            entities=[
                EntityDelta(entity_id="alice", canonical_name="Alice", kind="character", state={"location_id": "room"}),
                EntityDelta(entity_id="bob", canonical_name="Bob", kind="character", state={"location_id": "room"}),
                EntityDelta(entity_id="charlie", canonical_name="Charlie", kind="character", state={"location_id": "away"}),
                EntityDelta(entity_id="dave", canonical_name="Dave", kind="character", state={"location_id": "away"}),
                EntityDelta(entity_id="loc_room", canonical_name="Conference Room", kind="location"),
            ]
        ),
    )
    return engine


# ---------------------------------------------------------------------------
# 1. Inverse Epistemic Query API (query_awareness)
# ---------------------------------------------------------------------------


def test_query_awareness_episode_lifecycle_and_timetravel() -> None:
    engine = _seed_three_party_engine()

    # Step 2: Alice and Bob witness ep_secret; Charlie and Dave are ignorant.
    engine.commit_step(
        2,
        StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_secret",
                    step=2,
                    predicate="disclosure",
                    summary="Alice reveals the merger will close Friday.",
                    participants={"alice": "speaker"},
                    witnesses=["bob"],
                    location_id="room",
                )
            ]
        ),
    )

    rep_s2 = engine.query_awareness("episode", "ep_secret", at_step=2)
    assert isinstance(rep_s2, TargetAwarenessReport)
    assert rep_s2.aware == ["alice", "bob"]
    assert rep_s2.deceived == []
    assert rep_s2.forgotten == []
    assert rep_s2.suppressed == []
    assert rep_s2.ignorant == ["charlie", "dave"]
    assert rep_s2.unaware == ["charlie", "dave"]
    assert not rep_s2.is_public
    assert not rep_s2.has_divergent_belief

    # Step 3: Charlie is told the truth (testimony), Dave is deceived, Bob forgets.
    engine.commit_step(
        3,
        StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_secret",
                    status="active",
                    source="testimony",
                ),
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["dave"],
                    target_type="episode",
                    target_key="ep_secret",
                    status="active",
                    source="testimony",
                    believed_payload={"summary": "They only talked about lunch."},
                ),
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["bob"],
                    target_type="episode",
                    target_key="ep_secret",
                    status="forgotten",
                    source="memory",
                ),
            ]
        ),
    )

    rep_s3 = engine.query_awareness("episode", "ep_secret")
    assert rep_s3.step == 3
    assert rep_s3.aware == ["alice", "charlie"]
    assert rep_s3.deceived == ["dave"]
    assert rep_s3.forgotten == ["bob"]
    assert rep_s3.ignorant == []
    assert rep_s3.unaware == ["bob"]
    assert rep_s3.has_divergent_belief

    # Time-travel back to step 2 still reflects pre-recap state.
    rep_back = engine.query_awareness("episode", "ep_secret", at_step=2)
    assert rep_back.aware == ["alice", "bob"]
    assert rep_back.ignorant == ["charlie", "dave"]

    # Session wrapper matches engine output.
    session = engine.session("main")
    rep_sess = session.query_awareness("episode", "ep_secret", candidate_observers=["alice", "bob", "dave"])
    assert rep_sess.aware == ["alice", "charlie"]
    assert rep_sess.deceived == ["dave"]
    assert rep_sess.forgotten == ["bob"]
    assert rep_sess.ignorant == []


def test_query_awareness_public_with_suppressed_override() -> None:
    engine = _seed_three_party_engine()
    engine.commit_step(
        2,
        StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_announce",
                    step=2,
                    predicate="statement",
                    summary="Public fire drill announcement.",
                )
            ]
        ),
    )
    engine.record_common_knowledge(
        2,
        target_type="episode",
        target_key="ep_announce",
        public=True,
    )
    engine.record_epistemics(
        3,
        [
            EpistemicUpdate(
                scope="chain",
                observer_chain=["dave"],
                target_type="episode",
                target_key="ep_announce",
                status="suppressed",
                source="memory",
            )
        ],
    )

    rep = engine.query_awareness("episode", "ep_announce")
    assert rep.is_public is True
    assert rep.aware == ["alice", "bob", "charlie"]
    assert rep.suppressed == ["dave"]
    assert rep.ignorant == []
    assert rep.unaware == ["dave"]


def test_query_awareness_open_vs_closed_for_entity_and_disguise_alias() -> None:
    engine = _seed_three_party_engine(epistemic_default="open")
    engine.commit_step(
        2,
        StepDelta(
            entities=[
                EntityDelta(
                    entity_id="alice",
                    add_aliases=[
                        AliasRecord(
                            alias="The Phantom",
                            entity_id="alice",
                            kind="disguise",
                            persona_name="Phantom",
                        )
                    ],
                )
            ],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="group",
                    group_members=["alice", "bob"],
                    target_type="alias",
                    target_key="alice::the phantom",
                    status="active",
                    source="perception",
                    as_of_step=2,
                )
            ],
        ),
    )

    # Open-world entity: all active agents are implicitly aware.
    rep_open = engine.query_awareness("entity", "alice", epistemic_default="open")
    assert rep_open.aware == ["alice", "bob", "charlie", "dave"]
    assert rep_open.ignorant == []

    # Closed-world entity without explicit epistemic rows: all candidates are ignorant.
    rep_closed = engine.query_awareness("entity", "alice", epistemic_default="closed")
    assert rep_closed.aware == []
    assert rep_closed.ignorant == ["alice", "bob", "charlie", "dave"]

    # Disguise alias is NEVER open-world visible: only alice & bob know.
    alias_key = "alice::the phantom"
    rep_disguise = engine.query_awareness("alias", alias_key, epistemic_default="open")
    assert rep_disguise.aware == ["alice", "bob"]
    assert rep_disguise.ignorant == ["charlie", "dave"]


# ---------------------------------------------------------------------------
# 2 & 3. Preset Formatting Knobs & ConversationalPreset
# ---------------------------------------------------------------------------


def _sample_step_context() -> StepContext:
    return StepContext(
        timeline_id="main",
        step=5,
        entities=[
            EntityRecord(entity_id="alice", canonical_name="Alice", kind="character", state={"location_id": "room"}),
            EntityRecord(entity_id="bob", canonical_name="Bob", kind="character", state={"location_id": "room"}),
            EntityRecord(entity_id="charlie", canonical_name="Charlie", kind="character", state={"location_id": "away"}),
        ],
        episodes=[
            EpisodeRecord(
                episode_id="ep_4",
                step=4,
                predicate="disclosure",
                summary="Fourth turn event.",
                participants={"alice": "speaker"},
                witnesses=["bob"],
                location_id="room",
            ),
            EpisodeRecord(
                episode_id="ep_2",
                step=2,
                predicate="statement",
                summary="Second turn event.",
                participants={"alice": "speaker"},
                witnesses=["bob"],
                location_id="room",
            ),
        ],
    )


def test_interactive_fiction_preset_formatting_knobs() -> None:
    ctx = _sample_step_context()

    # Default preserves backwards-compatible score ordering and witness/ignorant tags.
    default_out = InteractiveFictionPreset().format_prompt_context(ctx)
    assert default_out.index("Fourth turn event.") < default_out.index("Second turn event.")
    assert "| known to: alice, bob" in default_out
    assert "| ignorant: charlie" in default_out

    # Chronological + epistemic-safe suppresses ignorant (and optionally witnesses).
    safe_out = InteractiveFictionPreset(
        order_episodes_by="step",
        show_ignorant=False,
        show_witnesses=False,
    ).format_prompt_context(ctx)
    assert safe_out.index("Second turn event.") < safe_out.index("Fourth turn event.")
    assert "| ignorant:" not in safe_out
    assert "| known to:" not in safe_out

    with pytest.raises(ValueError, match="order_episodes_by"):
        InteractiveFictionPreset(order_episodes_by="invalid")  # type: ignore[arg-type]


def test_simulation_and_translation_preset_formatting_knobs() -> None:
    ctx = _sample_step_context()

    sim_out = SimulationPreset(order_episodes_by="step", show_witnesses=False).format_prompt_context(ctx)
    assert sim_out.index("Second turn event.") < sim_out.index("Fourth turn event.")
    assert "witnesses=" not in sim_out

    tr_out = TranslationPreset(
        order_episodes_by="step",
        show_witnesses=False,
        show_ignorant=False,
    ).format_prompt_context(ctx)
    assert tr_out.index("Second turn event.") < tr_out.index("Fourth turn event.")
    assert "| known to:" not in tr_out
    assert "| ignorant:" not in tr_out


def test_conversational_preset_defaults_and_instructions() -> None:
    ctx = _sample_step_context()
    preset = ConversationalPreset(default_location_id="lounge", away_location_id="hallway")

    # Defaults: chronological & epistemic-safe (no witness/ignorant tags).
    out = preset.format_prompt_context(ctx)
    assert out.index("Second turn event.") < out.index("Fourth turn event.")
    assert "| known to:" not in out
    assert "| ignorant:" not in out

    # Opt-in witness/ignorant display works when requested.
    verbose_out = ConversationalPreset(show_witnesses=True, show_ignorant=True).format_prompt_context(ctx)
    assert "| known to: alice, bob" in verbose_out
    assert "| ignorant: charlie" in verbose_out

    # Extraction instructions cover presence transitions and testimony/recap propagation.
    instr = preset.extraction_instructions()
    assert "'lounge'" in instr
    assert "'hallway'" in instr
    assert "source='testimony'" in instr
    assert "believed_payload" in instr


# ---------------------------------------------------------------------------
# 4. CoLocationObservabilityPolicy Episode Participant-Location Fallback
# ---------------------------------------------------------------------------


def test_colocation_policy_infers_episode_witnesses_without_explicit_location_id() -> None:
    engine = _seed_three_party_engine(
        preset=ConversationalPreset(),
        observability_policy=CoLocationObservabilityPolicy(),
    )

    # Commit an episode with NO witnesses and NO location_id — only speaker participant.
    # Alice and Bob are in "room"; Charlie and Dave are "away".
    engine.commit_step(
        2,
        StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_turn2",
                    step=2,
                    predicate="disclosure",
                    summary="Alice says the launch date is moved to Monday.",
                    participants={"alice": "speaker"},
                )
            ]
        ),
    )

    rep = engine.query_awareness("episode", "ep_turn2")
    assert rep.aware == ["alice", "bob"]
    assert rep.ignorant == ["charlie", "dave"]

    # Step 3: Charlie enters the room and is recapped via testimony; Dave remains away.
    engine.commit_step(
        3,
        StepDelta(
            entities=[EntityDelta(entity_id="charlie", state={"location_id": "room"})],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_turn2",
                    status="active",
                    source="testimony",
                    believed_payload={
                        "summary": "Alice says the launch date is moved to Monday.",
                        "deceptive": False,
                    },
                )
            ],
        ),
    )

    rep3 = engine.query_awareness("episode", "ep_turn2")
    assert rep3.aware == ["alice", "bob", "charlie"]
    assert rep3.ignorant == ["dave"]

    # Formatting context via engine.format_context() at step 4 (after step 3's recap).
    ctx = engine.retrieve_context(step=4, text="When is the launch date?", pov_entity_ids=["charlie"])
    formatted = engine.format_context(ctx)
    assert "Alice says the launch date is moved to Monday." in formatted
    assert "| ignorant:" not in formatted
