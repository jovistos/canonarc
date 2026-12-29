from __future__ import annotations

from canonarc import EpisodeRecord, EpistemicUpdate, POVSpec, StepDelta, Timeline, World, WorldPolicy
from canonarc.engine import RetrievalQuery
from canonarc.models import EntityDelta, EpisodeGap
from canonarc.presets import ConversationalAdapter


def _seed_dialogue_timeline(*, preset: ConversationalAdapter | None = None) -> Timeline:
    _ = preset
    world = World(":memory:", policy=WorldPolicy(epistemic_default="closed"))
    tl = world.timeline("main")
    tl.commit_step(
        1,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="alice", canonical_name="Alice", kind="character", state={"location_id": "room"}),
                EntityDelta(entity_id="bob", canonical_name="Bob", kind="character", state={"location_id": "room"}),
                EntityDelta(entity_id="charlie", canonical_name="Charlie", kind="character", state={"location_id": "away"}),
                EntityDelta(entity_id="loc_room", canonical_name="Lounge", kind="location"),
            ]
        ),
    )
    return tl


# ---------------------------------------------------------------------------
# A. Non-Leaking Epistemic Gap Markers
# ---------------------------------------------------------------------------


def test_epistemic_gaps_opt_in_default_is_empty() -> None:
    tl = _seed_dialogue_timeline()
    tl.commit_step(
        2,
        delta=StepDelta(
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

    ctx_default = tl.retrieve_context(
        3, RetrievalQuery(pov=POVSpec.single("charlie"), top_k_episodes=10)
    )
    assert ctx_default.view.episode_gaps == []  # type: ignore[union-attr]
    assert ctx_default.view.pov_entity_ids == ["charlie"]  # type: ignore[union-attr]
    assert ctx_default.view.pov_chain == []  # type: ignore[union-attr]

    rendered = ConversationalAdapter().render(ctx_default)
    assert "absent/unobserved" not in rendered
    assert "7742" not in rendered


def test_epistemic_gaps_leading_middle_single_and_zero_leakage() -> None:
    tl = _seed_dialogue_timeline()

    # Turns 2-4: Alice & Bob talk while Charlie is away (3 unobserved turns).
    for s in (2, 3, 4):
        tl.commit_step(
            s,
            delta=StepDelta(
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
    tl.commit_step(
        5,
        delta=StepDelta(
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
    tl.commit_step(
        6,
        delta=StepDelta(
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
    tl.commit_step(
        7,
        delta=StepDelta(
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

    ctx = tl.retrieve_context(
        8,
        RetrievalQuery(
            pov=POVSpec.single("charlie", include_epistemic_gaps=True),
            top_k_episodes=10,
        ),
    )
    assert ctx.view.episode_gaps == [  # type: ignore[union-attr]
        EpisodeGap(start_step=2, end_step=4, count=3),
        EpisodeGap(start_step=6, end_step=6, count=1),
    ]
    assert [ep.episode_id for ep in sorted(ctx.episodes, key=lambda e: e.step)] == ["ep_5", "ep_7"]

    rendered = ConversationalAdapter().render(ctx)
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
    tl = _seed_dialogue_timeline()
    for s in (2, 3):
        tl.commit_step(
            s,
            delta=StepDelta(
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

    ctx = tl.retrieve_context(
        4,
        RetrievalQuery(
            pov=POVSpec.single("charlie", include_epistemic_gaps=True),
            top_k_episodes=10,
        ),
    )
    assert ctx.episodes == []
    assert ctx.view.episode_gaps == [EpisodeGap(start_step=2, end_step=3, count=2)]  # type: ignore[union-attr]

    rendered = ConversationalAdapter().render(ctx)
    assert "#### Conversation History:" in rendered
    assert "[Turns 2\u20133: 2 turns occurred while absent/unobserved]" in rendered
    assert "Private turn" not in rendered


def test_epistemic_gaps_not_falsely_triggered_by_top_k_truncation() -> None:
    tl = _seed_dialogue_timeline()
    # Alice witnesses all 12 turns (steps 2..13).
    for s in range(2, 14):
        tl.commit_step(
            s,
            delta=StepDelta(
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
    ctx = tl.retrieve_context(
        14,
        RetrievalQuery(
            pov=POVSpec.single("alice", include_epistemic_gaps=True),
            top_k_episodes=3,
        ),
    )
    assert len(ctx.episodes) == 3
    # Key invariant: truncated episodes MUST NOT be labeled as epistemic absences.
    assert ctx.view.episode_gaps == []  # type: ignore[union-attr]


def test_epistemic_gaps_not_interleaved_when_order_is_score() -> None:
    preset = ConversationalAdapter(order_episodes_by="score")
    tl = _seed_dialogue_timeline(preset=preset)
    tl.commit_step(
        2,
        delta=StepDelta(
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
    ctx = tl.retrieve_context(
        3, RetrievalQuery(pov=POVSpec.single("charlie", include_epistemic_gaps=True))
    )
    assert ctx.view.episode_gaps == [EpisodeGap(start_step=2, end_step=2, count=1)]  # type: ignore[union-attr]
    rendered = preset.render(ctx)
    assert "absent/unobserved" not in rendered


def test_gap_to_recap_cross_referencing_partial_upgrade_and_truncation() -> None:
    """Gap banners cross-reference partial/full/mixed recaps, upgrade partial->full, and survive top_k truncation."""
    from canonarc.models import GapRecapRef

    preset = ConversationalAdapter(order_episodes_by="step")
    tl = _seed_dialogue_timeline(preset=preset)

    # Charlie misses Turns 2, 3, 4.
    for s, summary in [
        (2, "Alice sets the migration to Friday and plans to cut legacy billing."),
        (3, "Bob revokes Dave's admin key."),
        (4, "Alice and Bob agree not to announce yet."),
    ]:
        tl.commit_step(
            s,
            delta=StepDelta(
                episodes=[
                    EpisodeRecord(
                        episode_id=f"ep_{s}",
                        step=s,
                        predicate="statement",
                        summary=summary,
                        participants={"alice": "speaker"},
                        witnesses=["bob"],
                        location_id="loc_room",
                    )
                ]
            ),
        )

    # Turn 5: Charlie arrives and gets a PARTIAL recap of ep_2.
    tl.commit_step(
        5,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_5",
                    step=5,
                    predicate="utterance",
                    summary="Charlie joins and Alice mentions the Friday migration.",
                    participants={"alice": "speaker"},
                    witnesses=["bob", "charlie"],
                    location_id="loc_room",
                )
            ],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_2",
                    status="active",
                    source="testimony",
                    believed_payload={"summary": "Migration is set to Friday."},
                    metadata={"recap_completeness": "partial"},
                )
            ],
        ),
    )

    ctx_partial = tl.retrieve_context(
        6,
        RetrievalQuery(
            pov=POVSpec.single("charlie", include_epistemic_gaps=True),
            top_k_episodes=10,
        ),
    )
    assert ctx_partial.view.episode_gaps == [  # type: ignore[union-attr]
        EpisodeGap(
            start_step=2,
            end_step=4,
            count=3,
            reported_episodes=[
                GapRecapRef(
                    episode_id="ep_2",
                    episode_step=2,
                    reported_at_step=5,
                    source="testimony",
                    completeness="partial",
                )
            ],
        )
    ]
    rendered_partial = preset.render(ctx_partial)
    assert (
        "[Turns 2\u20134: 3 turns occurred while absent/unobserved; 1 of 3 partially reported at Turn 5]"
        in rendered_partial
    )
    assert "[Turn 2 | partially reported at Turn 5 (secondhand)] Migration is set to Friday." in rendered_partial

    # Truncation resilience: top_k_episodes=1 drops ep_2 from ctx.episodes, but gap still cross-references it.
    ctx_trunc = tl.retrieve_context(
        6,
        RetrievalQuery(
            pov=POVSpec.single("charlie", include_epistemic_gaps=True),
            top_k_episodes=1,
        ),
    )
    assert len(ctx_trunc.view.episode_gaps) == 1  # type: ignore[union-attr]
    assert len(ctx_trunc.view.episode_gaps[0].reported_episodes) == 1  # type: ignore[union-attr]
    assert ctx_trunc.view.episode_gaps[0].reported_episodes[0].completeness == "partial"  # type: ignore[union-attr]

    # Turn 6: Alice gives the FULL recap of ep_2 (upgrades partial -> full) AND a deceptive recap of ep_3.
    tl.commit_step(
        6,
        delta=StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_2",
                    status="active",
                    source="testimony",
                    believed_payload={
                        "summary": "Migration is Friday and legacy billing will be cut."
                    },
                    metadata={"recap_completeness": "full"},
                ),
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_3",
                    status="active",
                    source="testimony",
                    believed_payload={"summary": "Dave still has full admin access."},
                    is_deceptive=True,
                    metadata={"recap_completeness": "partial"},
                ),
            ]
        ),
    )

    ctx_upgraded = tl.retrieve_context(
        7,
        RetrievalQuery(
            pov=POVSpec.single("charlie", include_epistemic_gaps=True),
            top_k_episodes=10,
        ),
    )
    assert ctx_upgraded.view.episode_provenance["ep_2"].recap_completeness == "full"  # type: ignore[union-attr]
    rendered_upgraded = preset.render(ctx_upgraded)
    assert (
        "[Turns 2\u20134: 3 turns occurred while absent/unobserved; 2 of 3 reported at Turn 6 (1 full, 1 partial)]"
        in rendered_upgraded
    )
    assert "[Turn 2 | fully reported at Turn 6 (secondhand)]" in rendered_upgraded
    # Deceptive recap must not leak "deceived" into Charlie's POV prompt.
    assert "deceived" not in rendered_upgraded.lower()


# ---------------------------------------------------------------------------
# B. POV & Co-Witness / Common-Knowledge Metadata
# ---------------------------------------------------------------------------


def test_nested_pov_common_knowledge_vs_private_testimony_and_rendering() -> None:
    preset = ConversationalAdapter(show_awareness=False, show_ignorant=False)
    tl = _seed_dialogue_timeline(preset=preset)

    # Step 2: Alice and Bob co-witness ep_shared (group common knowledge).
    tl.commit_step(
        2,
        delta=StepDelta(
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
    tl.commit_step(
        3,
        delta=StepDelta(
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
                    },
                )
            ],
        ),
    )

    ctx = tl.retrieve_context(
        4,
        RetrievalQuery(
            pov=POVSpec.nested("alice", "bob", include_epistemic_gaps=True),
            top_k_episodes=10,
        ),
    )
    assert ctx.view.pov_chain == ["alice", "bob"]  # type: ignore[union-attr]
    assert ctx.view.pov_entity_ids == []  # type: ignore[union-attr]
    assert ctx.view.pov_mode == "all"  # type: ignore[union-attr]
    assert ctx.entity_names["alice"] == "Alice"
    assert ctx.entity_names["bob"] == "Bob"

    returned_ids = {ep.episode_id for ep in ctx.episodes}
    assert returned_ids == {"ep_shared", "ep_private"}
    # Only ep_shared is group/public common knowledge; ep_private is scope="chain" testimony.
    assert ctx.view.common_knowledge_episode_ids == ["ep_shared"]  # type: ignore[union-attr]
    assert ctx.to_summary().counts["common_knowledge_episodes"] == 1

    rendered = preset.render(ctx)
    assert "Perspective: What Alice knows about Bob's knowledge" in rendered
    assert "Co-presence: Alice and Bob were co-present and directly heard the turns marked `co-present` together." in rendered
    assert "witnessed by:" not in rendered  # show_awareness=False still respected
    assert "indirectly aware:" not in rendered

    # ep_shared has | co-present, ep_private does not.
    shared_line = next(line for line in rendered.splitlines() if "dinner is at 8pm" in line)
    private_line = next(line for line in rendered.splitlines() if "keys under the mat" in line)
    assert "| co-present" in shared_line
    assert "| co-present" not in private_line


def test_nested_pov_all_co_present_header_and_third_order_chain() -> None:
    preset = ConversationalAdapter(show_awareness=False)
    tl = _seed_dialogue_timeline(preset=preset)

    tl.commit_step(
        2,
        delta=StepDelta(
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

    ctx = tl.retrieve_context(
        3,
        RetrievalQuery(
            pov=POVSpec.nested("alice", "bob", "charlie"),
            top_k_episodes=10,
        ),
    )
    assert ctx.view.pov_chain == ["alice", "bob", "charlie"]  # type: ignore[union-attr]
    assert ctx.view.common_knowledge_episode_ids == ["ep_all"]  # type: ignore[union-attr]

    rendered = preset.render(ctx)
    assert "Perspective: What Alice knows about what Bob knows about Charlie's knowledge" in rendered
    assert "Co-presence: Alice, Bob, and Charlie were co-present and directly heard the turns below together." in rendered
