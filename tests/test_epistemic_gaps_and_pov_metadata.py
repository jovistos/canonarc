from __future__ import annotations

from canonarc import (
    CanonArcEngine,
    ConversationalPreset,
    EntityDelta,
    EpisodeGap,
    EpisodeRecord,
    EpistemicUpdate,
    StepDelta,
)


def _seed_dialogue_engine(*, preset: ConversationalPreset | None = None) -> CanonArcEngine:
    engine = CanonArcEngine(
        ":memory:",
        preset=preset or ConversationalPreset(),
        epistemic_default="closed",
    )
    engine.commit_step(
        1,
        StepDelta(
            entities=[
                EntityDelta(entity_id="alice", canonical_name="Alice", kind="character", state={"location_id": "room"}),
                EntityDelta(entity_id="bob", canonical_name="Bob", kind="character", state={"location_id": "room"}),
                EntityDelta(entity_id="charlie", canonical_name="Charlie", kind="character", state={"location_id": "away"}),
                EntityDelta(entity_id="loc_room", canonical_name="Lounge", kind="location"),
            ]
        ),
    )
    return engine


# ---------------------------------------------------------------------------
# A. Non-Leaking Epistemic Gap Markers
# ---------------------------------------------------------------------------


def test_epistemic_gaps_opt_in_default_is_empty() -> None:
    engine = _seed_dialogue_engine()
    engine.commit_step(
        2,
        StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_2",
                    step=2,
                    predicate="disclosure",
                    summary="Alice whispers the vault code 7742 to Bob.",
                    participants={"alice": "speaker"},
                    witnesses=["bob"],
                    location_id="loc_room",
                )
            ]
        ),
    )

    ctx_default = engine.retrieve_context(3, pov_entity_ids=["charlie"], top_k_episodes=10)
    assert ctx_default.episode_gaps == []
    assert ctx_default.pov_entity_ids == ["charlie"]
    assert ctx_default.pov_chain == []

    rendered = engine.preset.format_prompt_context(ctx_default)
    assert "absent/unobserved" not in rendered
    assert "7742" not in rendered


def test_epistemic_gaps_leading_middle_single_and_zero_leakage() -> None:
    engine = _seed_dialogue_engine()

    # Turns 2-4: Alice & Bob talk while Charlie is away (3 unobserved turns).
    for s in (2, 3, 4):
        engine.commit_step(
            s,
            StepDelta(
                episodes=[
                    EpisodeRecord(
                        episode_id=f"ep_{s}",
                        step=s,
                        predicate="secret_plan",
                        summary=f"SecretCode{s} discussed at VaultRoom{s}.",
                        participants={"alice": "speaker"},
                        witnesses=["bob"],
                        location_id="loc_room",
                    )
                ]
            ),
        )

    # Turn 5: Charlie arrives and witnesses turn 5.
    engine.commit_step(
        5,
        StepDelta(
            entities=[EntityDelta(entity_id="charlie", state={"location_id": "room"})],
            episodes=[
                EpisodeRecord(
                    episode_id="ep_5",
                    step=5,
                    predicate="greeting",
                    summary="Charlie joins and greets Alice and Bob.",
                    participants={"charlie": "speaker"},
                    witnesses=["alice", "bob"],
                    location_id="loc_room",
                )
            ],
        ),
    )

    # Turn 6: Charlie steps out for 1 turn.
    engine.commit_step(
        6,
        StepDelta(
            entities=[EntityDelta(entity_id="charlie", state={"location_id": "away"})],
            episodes=[
                EpisodeRecord(
                    episode_id="ep_6",
                    step=6,
                    predicate="whisper",
                    summary="Bob mentions SecretCode6 in private.",
                    participants={"bob": "speaker"},
                    witnesses=["alice"],
                    location_id="loc_room",
                )
            ],
        ),
    )

    # Turn 7: Charlie returns and hears turn 7.
    engine.commit_step(
        7,
        StepDelta(
            entities=[EntityDelta(entity_id="charlie", state={"location_id": "room"})],
            episodes=[
                EpisodeRecord(
                    episode_id="ep_7",
                    step=7,
                    predicate="statement",
                    summary="Alice asks if everyone wants coffee.",
                    participants={"alice": "speaker"},
                    witnesses=["bob", "charlie"],
                    location_id="loc_room",
                )
            ],
        ),
    )

    ctx = engine.retrieve_context(
        8,
        pov_entity_ids=["charlie"],
        top_k_episodes=10,
        include_epistemic_gaps=True,
    )
    assert ctx.episode_gaps == [
        EpisodeGap(start_step=2, end_step=4, count=3),
        EpisodeGap(start_step=6, end_step=6, count=1),
    ]
    assert [ep.episode_id for ep in sorted(ctx.episodes, key=lambda e: e.step)] == ["ep_5", "ep_7"]

    rendered = engine.preset.format_prompt_context(ctx)
    # Chronological interleaving check
    idx_gap1 = rendered.index("[Turns 2\u20134: 3 turns occurred while absent/unobserved]")
    idx_ep5 = rendered.index("[Turn 5 |")
    idx_gap2 = rendered.index("[Turn 6: 1 turn occurred while absent/unobserved]")
    idx_ep7 = rendered.index("[Turn 7 |")
    assert idx_gap1 < idx_ep5 < idx_gap2 < idx_ep7

    # Zero-leakage check: no secrets, predicates, or locations from unobserved turns
    for leaked in ("SecretCode2", "SecretCode3", "SecretCode4", "SecretCode6", "VaultRoom", "secret_plan", "whisper"):
        assert leaked not in rendered

    # Summary counts check
    summary = ctx.to_summary()
    assert summary.counts["episode_gaps"] == 2


def test_epistemic_gaps_total_absence_still_renders_history_section() -> None:
    engine = _seed_dialogue_engine()
    for s in (2, 3):
        engine.commit_step(
            s,
            StepDelta(
                episodes=[
                    EpisodeRecord(
                        episode_id=f"ep_{s}",
                        step=s,
                        predicate="disclosure",
                        summary=f"Private turn {s}.",
                        participants={"alice": "speaker"},
                        witnesses=["bob"],
                    )
                ]
            ),
        )

    session = engine.session("main")
    ctx = session.retrieve_context(
        4,
        pov_entity_ids=["charlie"],
        top_k_episodes=10,
        include_epistemic_gaps=True,
    )
    assert ctx.episodes == []
    assert ctx.episode_gaps == [EpisodeGap(start_step=2, end_step=3, count=2)]

    rendered = engine.preset.format_prompt_context(ctx)
    assert "#### Conversation History:" in rendered
    assert "[Turns 2\u20133: 2 turns occurred while absent/unobserved]" in rendered
    assert "Private turn" not in rendered


def test_epistemic_gaps_not_falsely_triggered_by_top_k_truncation() -> None:
    engine = _seed_dialogue_engine()
    # Alice witnesses all 12 turns (steps 2..13).
    for s in range(2, 14):
        engine.commit_step(
            s,
            StepDelta(
                episodes=[
                    EpisodeRecord(
                        episode_id=f"ep_{s}",
                        step=s,
                        predicate="statement",
                        summary=f"Turn {s} normal conversation.",
                        participants={"alice": "speaker"},
                        witnesses=["bob"],
                        location_id="loc_room",
                    )
                ]
            ),
        )

    # Retrieve only top 3 episodes for Alice, with gaps enabled.
    ctx = engine.retrieve_context(
        14,
        pov_entity_ids=["alice"],
        top_k_episodes=3,
        include_epistemic_gaps=True,
    )
    assert len(ctx.episodes) == 3
    # Key invariant: truncated episodes MUST NOT be labeled as epistemic absences.
    assert ctx.episode_gaps == []


def test_epistemic_gaps_not_interleaved_when_order_is_score() -> None:
    preset = ConversationalPreset(order_episodes_by="score")
    engine = _seed_dialogue_engine(preset=preset)
    engine.commit_step(
        2,
        StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_2",
                    step=2,
                    predicate="disclosure",
                    summary="Private secret.",
                    participants={"alice": "speaker"},
                    witnesses=["bob"],
                )
            ]
        ),
    )
    ctx = engine.retrieve_context(3, pov_entity_ids=["charlie"], include_epistemic_gaps=True)
    assert ctx.episode_gaps == [EpisodeGap(start_step=2, end_step=2, count=1)]
    rendered = preset.format_prompt_context(ctx)
    assert "absent/unobserved" not in rendered


# ---------------------------------------------------------------------------
# B. POV & Co-Witness / Common-Knowledge Metadata
# ---------------------------------------------------------------------------


def test_nested_pov_common_knowledge_vs_private_testimony_and_rendering() -> None:
    preset = ConversationalPreset(show_witnesses=False, show_ignorant=False)
    engine = _seed_dialogue_engine(preset=preset)

    # Step 2: Alice and Bob co-witness ep_shared (group common knowledge).
    engine.commit_step(
        2,
        StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_shared",
                    step=2,
                    predicate="disclosure",
                    summary="Alice says the dinner is at 8pm.",
                    participants={"alice": "speaker"},
                    witnesses=["bob"],
                    location_id="loc_room",
                )
            ]
        ),
    )

    # Step 3: Charlie alone does something (ep_private); then Alice is told that Bob knows about it
    # via a 2nd-order chain belief (scope="chain"), NOT group co-witnessing.
    engine.commit_step(
        3,
        StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_private",
                    step=3,
                    predicate="statement",
                    summary="Charlie left the keys under the mat.",
                    participants={"charlie": "speaker"},
                    witnesses=[],
                    location_id="loc_room",
                )
            ],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["alice", "bob"],
                    target_type="episode",
                    target_key="ep_private",
                    status="active",
                    source="testimony",
                    believed_payload={
                        "summary": "Charlie left the keys under the mat.",
                        "deceptive": False,
                    },
                )
            ],
        ),
    )

    ctx = engine.retrieve_context(
        4,
        pov_chain=["alice", "bob"],
        top_k_episodes=10,
        include_epistemic_gaps=True,
    )
    assert ctx.pov_chain == ["alice", "bob"]
    assert ctx.pov_entity_ids == []
    assert ctx.pov_mode == "all"
    assert ctx.entity_names["alice"] == "Alice"
    assert ctx.entity_names["bob"] == "Bob"

    returned_ids = {ep.episode_id for ep in ctx.episodes}
    assert returned_ids == {"ep_shared", "ep_private"}
    # Only ep_shared is group/public common knowledge; ep_private is scope="chain" testimony.
    assert ctx.common_knowledge_episode_ids == ["ep_shared"]
    assert ctx.to_summary().counts["common_knowledge_episodes"] == 1

    rendered = preset.format_prompt_context(ctx)
    assert "Perspective: What Alice knows about Bob's knowledge" in rendered
    assert "Co-presence: Alice and Bob were co-present and directly heard the turns marked `co-present` together." in rendered
    assert "known to:" not in rendered  # show_witnesses=False still respected

    # ep_shared has | co-present, ep_private does not.
    shared_line = next(line for line in rendered.splitlines() if "dinner is at 8pm" in line)
    private_line = next(line for line in rendered.splitlines() if "keys under the mat" in line)
    assert "| co-present" in shared_line
    assert "| co-present" not in private_line


def test_nested_pov_all_co_present_header_and_third_order_chain() -> None:
    preset = ConversationalPreset(show_witnesses=False)
    engine = _seed_dialogue_engine(preset=preset)

    engine.commit_step(
        2,
        StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_all",
                    step=2,
                    predicate="statement",
                    summary="Alice announces the meeting starts now.",
                    participants={"alice": "speaker"},
                    witnesses=["bob", "charlie"],
                    location_id="loc_room",
                )
            ]
        ),
    )

    ctx = engine.retrieve_context(3, pov_chain=["alice", "bob", "charlie"], top_k_episodes=10)
    assert ctx.pov_chain == ["alice", "bob", "charlie"]
    assert ctx.common_knowledge_episode_ids == ["ep_all"]

    rendered = preset.format_prompt_context(ctx)
    assert "Perspective: What Alice knows about what Bob knows about Charlie's knowledge" in rendered
    assert "Co-presence: Alice, Bob, and Charlie were co-present and directly heard the turns below together." in rendered
