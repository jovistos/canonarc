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
    assert rep_s2.direct_aware == ["alice", "bob"]
    assert rep_s2.indirect_aware == []
    assert rep_s2.aware_by_source == {"perception": ["alice", "bob"]}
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
                    is_deceptive=True,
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
    assert rep_s3.direct_aware == ["alice"]
    assert rep_s3.indirect_aware == ["charlie"]
    assert rep_s3.aware_by_source == {"perception": ["alice"], "testimony": ["charlie"]}
    assert rep_s3.deceived == ["dave"]
    assert rep_s3.forgotten == ["bob"]
    assert rep_s3.ignorant == []
    assert rep_s3.unaware == ["bob"]
    assert rep_s3.has_divergent_belief

    # Source filtering narrows direct_aware/indirect_aware/aware_by_source without misclassifying
    # filtered-out aware observers as ignorant.
    rep_direct = engine.query_awareness("episode", "ep_secret", sources=("perception",))
    assert rep_direct.direct_aware == ["alice"]
    assert rep_direct.indirect_aware == []
    assert rep_direct.aware == ["alice"]
    assert rep_direct.aware_by_source == {"perception": ["alice"]}
    assert rep_direct.ignorant == []

    rep_testimony = engine.query_awareness("episode", "ep_secret", sources=("testimony",))
    assert rep_testimony.direct_aware == []
    assert rep_testimony.indirect_aware == ["charlie"]
    assert rep_testimony.aware == ["charlie"]
    assert rep_testimony.aware_by_source == {"testimony": ["charlie"]}
    assert rep_testimony.ignorant == []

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
        episode_awareness={
            "ep_4": TargetAwarenessReport(
                timeline_id="main",
                step=4,
                target_type="episode",
                target_key="ep_4",
                direct_aware=["alice", "bob"],
                aware_by_source={"perception": ["alice", "bob"]},
                ignorant=["charlie"],
            ),
            "ep_2": TargetAwarenessReport(
                timeline_id="main",
                step=4,
                target_type="episode",
                target_key="ep_2",
                direct_aware=["alice", "bob"],
                aware_by_source={"perception": ["alice", "bob"]},
                ignorant=["charlie"],
            ),
        },
    )


def test_interactive_fiction_preset_formatting_knobs() -> None:
    ctx = _sample_step_context()

    # Default uses score ordering, shows resolved awareness, and keeps ignorant opt-in (False).
    default_out = InteractiveFictionPreset().format_prompt_context(ctx)
    assert default_out.index("Fourth turn event.") < default_out.index("Second turn event.")
    assert "| witnessed by: alice, bob" in default_out
    assert "| ignorant:" not in default_out

    # Opt-in show_ignorant=True emits ignorant tag scoped to scene characters.
    with_ignorant = InteractiveFictionPreset(show_ignorant=True).format_prompt_context(ctx)
    assert "| ignorant: charlie" in with_ignorant

    # Chronological + epistemic-safe suppresses awareness and ignorant tags.
    safe_out = InteractiveFictionPreset(
        order_episodes_by="step",
        show_ignorant=False,
        show_awareness=False,
    ).format_prompt_context(ctx)
    assert safe_out.index("Second turn event.") < safe_out.index("Fourth turn event.")
    assert "| ignorant:" not in safe_out
    assert "| witnessed by:" not in safe_out
    assert "| indirectly aware:" not in safe_out

    with pytest.raises(ValueError, match="order_episodes_by"):
        InteractiveFictionPreset(order_episodes_by="invalid")  # type: ignore[arg-type]


def test_simulation_and_translation_preset_formatting_knobs() -> None:
    ctx = _sample_step_context()

    sim_default = SimulationPreset(order_episodes_by="step").format_prompt_context(ctx)
    assert sim_default.index("Second turn event.") < sim_default.index("Fourth turn event.")
    assert "| witnessed by: alice, bob" in sim_default
    assert "| ignorant:" not in sim_default

    sim_out = SimulationPreset(order_episodes_by="step", show_awareness=False).format_prompt_context(ctx)
    assert "| witnessed by:" not in sim_out
    assert "| indirectly aware:" not in sim_out

    tr_out = TranslationPreset(
        order_episodes_by="step",
        show_awareness=False,
        show_ignorant=False,
    ).format_prompt_context(ctx)
    assert tr_out.index("Second turn event.") < tr_out.index("Fourth turn event.")
    assert "| witnessed by:" not in tr_out
    assert "| indirectly aware:" not in tr_out
    assert "| ignorant:" not in tr_out


def test_conversational_preset_defaults_and_instructions() -> None:
    ctx = _sample_step_context()
    preset = ConversationalPreset(default_location_id="lounge", away_location_id="hallway")

    # Defaults: chronological & epistemic-safe (no awareness/ignorant tags).
    out = preset.format_prompt_context(ctx)
    assert out.index("Second turn event.") < out.index("Fourth turn event.")
    assert "| witnessed by:" not in out
    assert "| indirectly aware:" not in out
    assert "| ignorant:" not in out

    # Opt-in awareness/ignorant display works when requested.
    verbose_out = ConversationalPreset(show_awareness=True, show_ignorant=True).format_prompt_context(ctx)
    assert "| witnessed by: alice, bob" in verbose_out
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


# ---------------------------------------------------------------------------
# 5. Resolved Epistemic Awareness in format_prompt_context & POV Guard
# ---------------------------------------------------------------------------


def test_format_prompt_context_uses_resolved_awareness_not_raw_witnesses() -> None:
    engine = _seed_three_party_engine()

    # Step 2: Alice and Bob witness ep_secret; Charlie and Dave are absent.
    engine.commit_step(
        2,
        StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_secret",
                    step=2,
                    predicate="confrontation",
                    summary="Alice reveals the vault key is hidden in the clock.",
                    participants={"alice": "speaker"},
                    witnesses=["bob"],
                    location_id="room",
                )
            ]
        ),
    )

    # Step 3: Charlie is briefed truthfully via testimony, Dave is fed a lie (deceived),
    # and Bob's memory is wiped (forgotten). Raw ep.witnesses is still ["bob"]!
    engine.commit_step(
        3,
        StepDelta(
            entities=[
                EntityDelta(entity_id="charlie", state={"location_id": "room"}),
                EntityDelta(entity_id="dave", state={"location_id": "room"}),
            ],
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
                    believed_payload={"summary": "The vault key was lost at sea."},
                    is_deceptive=True,
                ),
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["bob"],
                    target_type="episode",
                    target_key="ep_secret",
                    status="forgotten",
                    source="memory",
                ),
            ],
        ),
    )

    # Omniscient retrieval at step 4: awareness matches query_awareness(), NOT raw ep.witnesses.
    ctx_omni = engine.retrieve_context(
        step=4,
        text="Alice, Bob, Charlie, and Dave discussed the vault key.",
        mentions=["Alice", "Bob", "Charlie", "Dave"],
    )
    assert "ep_secret" in ctx_omni.episode_awareness
    rep = ctx_omni.episode_awareness["ep_secret"]
    assert rep == engine.query_awareness("episode", "ep_secret", at_step=3)
    assert rep.aware == ["alice", "charlie"]
    assert rep.deceived == ["dave"]
    assert rep.forgotten == ["bob"]
    assert rep.ignorant == []

    # InteractiveFictionPreset & SimulationPreset reflect resolved awareness with raw IDs.
    for preset in (
        InteractiveFictionPreset(show_awareness=True, show_ignorant=True),
        SimulationPreset(show_awareness=True, show_ignorant=True),
    ):
        rendered = preset.format_prompt_context(ctx_omni)
        assert "| witnessed by: alice | indirectly aware: charlie" in rendered
        assert "| deceived: dave" in rendered
        assert "| forgotten: bob" in rendered
        assert "| ignorant:" not in rendered

    # ConversationalPreset & TranslationPreset resolve human display names even for observers
    # added via later testimony/deception.
    for preset in (
        ConversationalPreset(show_awareness=True, show_ignorant=True),
        TranslationPreset(show_awareness=True, show_ignorant=True),
    ):
        rendered = preset.format_prompt_context(ctx_omni)
        assert "| witnessed by: Alice | indirectly aware: Charlie" in rendered
        assert "| deceived: Dave" in rendered
        assert "| forgotten: Bob" in rendered
        assert "| ignorant:" not in rendered

    # Step 4: Public broadcast makes ep_secret public (while Dave remains deceived and Bob forgotten).
    engine.commit_step(
        4,
        StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="public",
                    target_type="episode",
                    target_key="ep_secret",
                    status="active",
                    source="testimony",
                )
            ]
        ),
    )
    ctx_pub = engine.retrieve_context(step=5, text="vault key", mentions=["Alice", "Charlie"])
    pub_rendered = InteractiveFictionPreset().format_prompt_context(ctx_pub)
    assert "| public" in pub_rendered
    assert "| deceived: dave" in pub_rendered
    assert "| forgotten: bob" in pub_rendered


def test_pov_anti_metagaming_guard_blocks_omniscient_awareness() -> None:
    engine = _seed_three_party_engine()

    engine.commit_step(
        2,
        StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_secret",
                    step=2,
                    predicate="disclosure",
                    summary="Alice tells Bob the secret code is 4815.",
                    participants={"alice": "speaker"},
                    witnesses=["bob"],
                    location_id="room",
                )
            ],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["dave"],
                    target_type="episode",
                    target_key="ep_secret",
                    status="active",
                    source="testimony",
                    believed_payload={"summary": "The code is 9999."},
                    is_deceptive=True,
                )
            ],
        ),
    )

    # 1. retrieve_context with POV never populates episode_awareness.
    ctx_pov = engine.retrieve_context(step=3, text="secret code", pov_entity_ids=["alice"])
    assert ctx_pov.episode_awareness == {}

    ctx_chain = engine.retrieve_context(step=3, text="secret code", pov_chain=["alice", "bob"])
    assert ctx_chain.episode_awareness == {}

    # 2. Even if someone manually attaches episode_awareness to a POV StepContext,
    #    no preset leaks omniscient awareness tags.
    polluted_ctx = ctx_pov.model_copy(
        update={
            "episode_awareness": {
                "ep_secret": TargetAwarenessReport(
                    timeline_id="main",
                    step=2,
                    target_type="episode",
                    target_key="ep_secret",
                    direct_aware=["alice", "bob"],
                    aware_by_source={"perception": ["alice", "bob"]},
                    deceived=["dave"],
                    ignorant=["charlie"],
                )
            }
        }
    )
    for preset in (
        InteractiveFictionPreset(show_awareness=True, show_ignorant=True),
        TranslationPreset(show_awareness=True, show_ignorant=True),
        ConversationalPreset(show_awareness=True, show_ignorant=True),
        SimulationPreset(show_awareness=True, show_ignorant=True),
    ):
        rendered = preset.format_prompt_context(polluted_ctx)
        for forbidden in (
            "witnessed by:",
            "indirectly aware:",
            "deceived:",
            "forgotten:",
            "suppressed:",
            "ignorant:",
            "| public",
        ):
            assert forbidden not in rendered


def test_query_awareness_sticky_perception_and_relearning_and_public_source() -> None:
    engine = _seed_three_party_engine()

    # Step 2: Alice and Bob directly witness ep_vault.
    engine.commit_step(
        2,
        StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_vault",
                    step=2,
                    predicate="discovery",
                    summary="Alice and Bob find the hidden vault.",
                    participants={"alice": "actor"},
                    witnesses=["bob"],
                    location_id="room",
                )
            ]
        ),
    )

    # Step 3: Alice is included in a group testimony recap with Charlie; Bob forgets.
    engine.commit_step(
        3,
        StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="group",
                    group_members=["alice", "charlie"],
                    target_type="episode",
                    target_key="ep_vault",
                    status="active",
                    source="testimony",
                ),
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["bob"],
                    target_type="episode",
                    target_key="ep_vault",
                    status="forgotten",
                    source="memory",
                ),
            ]
        ),
    )

    # Alice retains direct perception despite later testimony recap; Charlie is indirect.
    rep_s3 = engine.query_awareness("episode", "ep_vault", at_step=3)
    assert rep_s3.direct_aware == ["alice"]
    assert rep_s3.indirect_aware == ["charlie"]
    assert rep_s3.aware_by_source == {"perception": ["alice"], "testimony": ["charlie"]}
    assert rep_s3.forgotten == ["bob"]
    assert rep_s3.ignorant == ["dave"]

    # Step 4: Bob re-learns via testimony after forgetting, and Dave infers it.
    engine.commit_step(
        4,
        StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["bob"],
                    target_type="episode",
                    target_key="ep_vault",
                    status="active",
                    source="testimony",
                ),
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["dave"],
                    target_type="episode",
                    target_key="ep_vault",
                    status="active",
                    source="inference",
                ),
            ]
        ),
    )

    rep_s4 = engine.query_awareness("episode", "ep_vault", at_step=4)
    assert rep_s4.direct_aware == ["alice"]
    assert rep_s4.indirect_aware == ["bob", "charlie", "dave"]
    assert rep_s4.aware_by_source == {
        "perception": ["alice"],
        "testimony": ["bob", "charlie"],
        "inference": ["dave"],
    }

    # Session wrapper forwards sources filter cleanly.
    session = engine.session("main")
    rep_inf = session.query_awareness("episode", "ep_vault", at_step=4, sources=("inference",))
    assert rep_inf.direct_aware == []
    assert rep_inf.indirect_aware == ["dave"]
    assert rep_inf.aware == ["dave"]
    assert rep_inf.ignorant == []

    # Public broadcast with source="narration" assigns "narration" to candidates without explicit rows.
    engine.commit_step(
        5,
        StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_rumor",
                    step=5,
                    predicate="rumor",
                    summary="A rumor spreads through the town.",
                    participants={"alice": "speaker"},
                    location_id="room",
                )
            ],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="public",
                    target_type="episode",
                    target_key="ep_rumor",
                    status="active",
                    source="narration",
                )
            ],
        ),
    )
    rep_pub = engine.query_awareness("episode", "ep_rumor", at_step=5)
    assert rep_pub.is_public is True
    assert rep_pub.direct_aware == ["alice"]
    assert rep_pub.indirect_aware == ["bob", "charlie", "dave"]
    assert rep_pub.aware_by_source == {
        "perception": ["alice"],
        "narration": ["bob", "charlie", "dave"],
    }
