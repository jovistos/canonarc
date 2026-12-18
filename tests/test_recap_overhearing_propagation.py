from __future__ import annotations

import json
from typing import Any

from canonarc import EpisodeRecord, EpistemicUpdate, POVSpec, StepDelta, Timeline, World, WorldPlugins
from canonarc.engine import RetrievalQuery
from canonarc.extractors import TokenUsage
from canonarc.models import EntityDelta
from canonarc.observability import CoLocationObservabilityPolicy
from canonarc.presets import ConversationalAdapter, conversational_config
from canonarc.tom import (
    build_recap_overhearing_prompt,
    detect_joining_participants,
    find_unobserved_episodes,
    link_recap_or_overhearing,
)


def _seed_conversation_timeline() -> Timeline:
    world = World(":memory:", policy=conversational_config())
    tl = world.timeline("main")
    tl.commit_step(
        1,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="alice",
                    canonical_name="Alice",
                    kind="character",
                    state={"location_id": "room"},
                ),
                EntityDelta(
                    entity_id="bob",
                    canonical_name="Bob",
                    kind="character",
                    state={"location_id": "room"},
                ),
                EntityDelta(
                    entity_id="charlie",
                    canonical_name="Charlie",
                    kind="character",
                    state={"location_id": "away"},
                ),
            ]
        ),
    )
    tl.commit_step(
        2,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_vault",
                    step=2,
                    predicate="disclosure",
                    summary="Alice tells Bob the vault code is 4815.",
                    participants={"alice": "speaker"},
                    witnesses=["bob"],
                    location_id="room",
                ),
                EpisodeRecord(
                    episode_id="ep_distrust",
                    step=2,
                    predicate="disclosure",
                    summary="Alice tells Bob she does not trust Charlie.",
                    participants={"alice": "speaker"},
                    witnesses=["bob"],
                    location_id="room",
                ),
            ]
        ),
    )
    return tl


class _StubJsonClient:
    """Minimal JsonCompletionClient implementation for testing."""

    def __init__(self, response: dict[str, Any] | list[Any]) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def call_json_api(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> tuple[str, TokenUsage]:
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        return json.dumps(self.response), TokenUsage(prompt_tokens=10, completion_tokens=5)


# ---------------------------------------------------------------------------
# 1. ConversationalAdapter.extraction_instructions()
# ---------------------------------------------------------------------------


def test_conversational_preset_extraction_instructions_cover_overhearing_and_recaps() -> None:
    preset = ConversationalAdapter()
    instructions = preset.extraction_instructions()

    # Recaps / briefings
    assert "source='testimony'" in instructions
    # Overhearing / eavesdropping
    assert "overhear" in instructions.lower()
    assert "eavesdrop" in instructions.lower()
    assert "source='perception'" in instructions
    assert "scope='chain'" in instructions
    assert "scope='group'" in instructions
    # Partial-recap guardrail
    assert "partial" in instructions.lower()
    # Topic-callback / meta-reference guardrail (must forbid bare topic mentions, not encourage them)
    recap_section = instructions.split("Strict Scope Guardrail")[0]
    guardrail_section = instructions.split("Strict Scope Guardrail")[1]
    assert "We were just talking about X" not in recap_section
    assert "bare topic callbacks" in guardrail_section.lower()
    assert "meta-references" in guardrail_section.lower()
    assert "We were just talking about X" in guardrail_section


# ---------------------------------------------------------------------------
# 2. tl.epistemics.propagate_episode_awareness & Timeline handles
# ---------------------------------------------------------------------------


def test_propagate_episode_awareness_common_knowledge_and_private_overhearing() -> None:
    tl = _seed_conversation_timeline()

    # Step 3: Bob recaps ep_vault to Charlie in front of Alice (common knowledge)
    ids_recap = tl.epistemics.propagate_episode_awareness(
        3,
        episode_ids=["ep_vault", "ep_vault"],  # deduplicated
        listeners=["charlie"],
        co_present=["alice", "bob"],
        source="testimony",
        common_knowledge=True,
    )
    assert len(ids_recap) == 1

    # Charlie knows ep_vault, and Alice knows Charlie knows ep_vault
    charlie_eps = {
        b.target_key for b in tl.epistemics.resolve_pov(["charlie"], at_step=3) if b.target_type == "episode"
    }
    alice_about_charlie_eps = {
        b.target_key
        for b in tl.epistemics.resolve_pov(["alice", "charlie"], at_step=3)
        if b.target_type == "episode"
    }
    assert charlie_eps == {"ep_vault"}
    assert alice_about_charlie_eps == {"ep_vault"}

    # ep_distrust remains hidden from Charlie
    distrust_aw = tl.epistemics.query_awareness("episode", "ep_distrust", at_step=3)
    assert distrust_aw.aware == ["alice", "bob"]
    assert distrust_aw.ignorant == ["charlie"]

    # Step 4: Charlie secretly overhears ep_distrust (common_knowledge=False, source="perception")
    ids_overhear = tl.epistemics.propagate_episode_awareness(
        4,
        episode_ids=["ep_distrust"],
        listeners=["charlie"],
        source="perception",
        common_knowledge=False,
    )
    assert len(ids_overhear) == 1

    charlie_s4 = {
        b.target_key for b in tl.epistemics.resolve_pov(["charlie"], at_step=4) if b.target_type == "episode"
    }
    alice_about_charlie_s4 = {
        b.target_key
        for b in tl.epistemics.resolve_pov(["alice", "charlie"], at_step=4)
        if b.target_type == "episode"
    }
    assert charlie_s4 == {"ep_vault", "ep_distrust"}
    # Secret overhearing: Alice still does NOT know Charlie knows ep_distrust
    assert alice_about_charlie_s4 == {"ep_vault"}


def test_propagate_episode_awareness_deceived_payload_empty_and_session() -> None:
    tl = _seed_conversation_timeline()
    tl2 = tl.clone()

    # Empty inputs are no-ops
    assert tl2.epistemics.propagate_episode_awareness(3, episode_ids=[], listeners=["charlie"]) == []
    assert tl2.epistemics.propagate_episode_awareness(3, episode_ids=["ep_vault"], listeners=[]) == []

    # False recap via second Timeline handle
    row_ids = tl2.epistemics.propagate_episode_awareness(
        3,
        episode_ids=["ep_vault"],
        listeners=["charlie"],
        source="testimony",
        common_knowledge=False,
        believed_payload={"summary": "The vault code is 0000."},
        is_deceptive=True,
    )
    assert len(row_ids) == 1

    aw = tl2.epistemics.query_awareness("episode", "ep_vault", at_step=3)
    assert aw.aware == ["alice", "bob"]
    assert aw.deceived == ["charlie"]
    assert aw.ignorant == []


# ---------------------------------------------------------------------------
# 3. Join / Re-entry Detection, Unobserved Episodes, and Recap/Overhearing Linker
# ---------------------------------------------------------------------------


def test_detect_joining_and_find_unobserved_episodes() -> None:
    tl = _seed_conversation_timeline()

    # No one joined at step 2
    assert detect_joining_participants(tl, 2, location_id="room") == []

    # Step 3: Charlie enters the room
    tl.commit_step(
        3,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="charlie",
                    canonical_name="Charlie",
                    kind="character",
                    state={"location_id": "room"},
                )
            ]
        ),
    )
    assert detect_joining_participants(tl, 3, location_id="room") == ["charlie"]

    unobserved = find_unobserved_episodes(tl, "charlie", before_step=3)
    assert [ep.episode_id for ep in unobserved] == ["ep_vault", "ep_distrust"]

    # Alice already observed both episodes at step 2
    assert find_unobserved_episodes(tl, "alice", before_step=3) == []


def test_link_recap_or_overhearing_skips_llm_when_no_join_turn() -> None:
    tl = _seed_conversation_timeline()
    calls = 0

    def _fail_if_called(prompt: str) -> str:
        nonlocal calls
        calls += 1
        raise AssertionError("LLM should not be invoked when nobody joined")

    # Step 3: normal turn, Charlie is still away
    tl.commit_step(3, delta=StepDelta())
    updates = link_recap_or_overhearing(
        tl,
        3,
        "Bob: Let's double-check the schedule.",
        _fail_if_called,
    )
    assert updates == []
    assert calls == 0


def test_link_recap_or_overhearing_partial_recap_and_hallucination_guard() -> None:
    tl = _seed_conversation_timeline()
    # Step 3: Charlie walks in
    tl.commit_step(
        3,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="charlie",
                    canonical_name="Charlie",
                    kind="character",
                    state={"location_id": "room"},
                )
            ]
        ),
    )

    stub = _StubJsonClient(
        {
            "links": [
                {
                    "episode_id": "ep_vault",
                    "listeners": ["charlie", "alice"],  # alice already knew -> filtered out
                    "source": "testimony",
                    "common_knowledge": True,
                    "relayed_summary": "The vault code is 4815.",
                    "believed_summary": None,
                },
                {
                    "episode_id": "ep_hallucinated_999",
                    "listeners": ["charlie"],
                    "source": "testimony",
                    "common_knowledge": True,
                    "relayed_summary": "Hallucinated recap.",
                },
            ]
        }
    )

    updates = link_recap_or_overhearing(
        tl,
        3,
        "Bob: Hey Charlie, quick catch-up—the vault code is 4815.",
        stub,
        apply=True,
    )
    assert len(stub.calls) == 1
    assert "ep_vault" in stub.calls[0]["prompt"]
    assert "ep_distrust" in stub.calls[0]["prompt"]

    # Only ep_vault is emitted; hallucinated episode is dropped; ep_distrust stays secret
    assert len(updates) == 1
    upd = updates[0]
    assert isinstance(upd, EpistemicUpdate)
    assert upd.target_type == "episode"
    assert upd.target_key == "ep_vault"
    assert upd.source == "testimony"
    assert upd.scope == "group"
    assert set(upd.group_members) == {"alice", "bob", "charlie"}
    assert upd.believed_payload == {
        "summary": "The vault code is 4815.",
    }
    assert upd.is_deceptive is False

    # Verify committed state
    vault_aw = tl.epistemics.query_awareness("episode", "ep_vault", at_step=3)
    distrust_aw = tl.epistemics.query_awareness("episode", "ep_distrust", at_step=3)
    assert vault_aw.aware == ["alice", "bob", "charlie"]
    assert distrust_aw.aware == ["alice", "bob"]
    assert distrust_aw.ignorant == ["charlie"]


def test_link_recap_or_overhearing_secret_vs_acknowledged_overhearing() -> None:
    tl = _seed_conversation_timeline()
    # Step 3: Charlie speaks from outside (not yet in room state), secretly overhears ep_vault
    tl.commit_step(3, delta=StepDelta())

    def _secret_overhear_callable(prompt: str) -> dict[str, Any]:
        return {
            "links": [
                {
                    "episode_id": "ep_vault",
                    "listeners": ["charlie"],
                    "source": "perception",
                    "common_knowledge": False,
                    "believed_summary": None,
                }
            ]
        }

    updates_secret = link_recap_or_overhearing(
        tl,
        3,
        "(Charlie listens silently from the hallway and catches the vault code.)",
        _secret_overhear_callable,
        speakers=["charlie"],
        apply=True,
    )
    assert len(updates_secret) == 3
    assert updates_secret[0].scope == "chain"
    assert updates_secret[0].observer_chain == ["charlie"]
    assert updates_secret[0].source == "perception"
    # Charlie also knows that the room witnesses (Alice and Bob) heard the
    # overheard episode, while their own Order-1 beliefs stay untouched.
    assert [sorted(update.observer_chain) for update in updates_secret[1:]] == [
        ["alice", "charlie"],
        ["bob", "charlie"],
    ]
    assert {
        update.observer_chain[0] for update in updates_secret[1:]
    } == {"charlie"}

    # Charlie knows ep_vault, Alice does NOT know Charlie knows it
    assert {
        b.target_key for b in tl.epistemics.resolve_pov(["charlie"], at_step=3) if b.target_type == "episode"
    } == {"ep_vault"}
    assert {
        b.target_key
        for b in tl.epistemics.resolve_pov(["alice", "charlie"], at_step=3)
        if b.target_type == "episode"
    } == set()

    # Step 4: Charlie enters room and acknowledges overhearing ep_distrust
    tl.commit_step(
        4,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="charlie",
                    canonical_name="Charlie",
                    kind="character",
                    state={"location_id": "room"},
                )
            ]
        ),
    )

    def _ack_overhear_callable(prompt: str) -> str:
        # Note: ep_vault is already known to Charlie, so only ep_distrust is in candidates
        assert "ep_vault" not in prompt
        assert "ep_distrust" in prompt
        return json.dumps(
            {
                "links": [
                    {
                        "episode_id": "ep_distrust",
                        "listeners": ["charlie"],
                        "source": "perception",
                        "common_knowledge": True,
                    }
                ]
            }
        )

    updates_ack = link_recap_or_overhearing(
        tl,
        4,
        "Charlie: Sorry, I couldn't help but overhear you saying you don't trust me.",
        _ack_overhear_callable,
        apply=True,
    )
    assert len(updates_ack) == 1
    assert updates_ack[0].scope == "group"
    assert updates_ack[0].source == "perception"
    assert set(updates_ack[0].group_members) == {"alice", "bob", "charlie"}

    assert {
        b.target_key
        for b in tl.epistemics.resolve_pov(["alice", "charlie"], at_step=4)
        if b.target_type == "episode"
    } == {"ep_distrust"}


def test_build_recap_overhearing_prompt_format() -> None:
    ep = EpisodeRecord(
        episode_id="ep_1",
        step=2,
        predicate="disclosure",
        summary="Alice reveals the code.",
    )
    prompt = build_recap_overhearing_prompt(
        turn_text="Bob: The code is 4815.",
        joining_participants=["charlie"],
        present_participants=["alice", "bob", "charlie"],
        candidate_episodes_by_participant={"charlie": [ep]},
    )
    assert "ep_1 (Turn 2, missed by: charlie): Alice reveals the code." in prompt
    assert "Joining/Returning Participants: charlie" in prompt
    assert "Present Participants: alice, bob, charlie" in prompt
    # Substantive-claim, relayed_summary, and bare-topic-callback guardrails
    assert "specific substantive claim" in prompt.lower()
    assert "bare topic callbacks" in prompt.lower()
    assert "meta-references" in prompt.lower()
    assert "sounds like a great plan" in prompt.lower()
    assert '"relayed_summary"' in prompt

    from canonarc.tom.recap import _LINKER_SYSTEM_PROMPT

    assert "substantive claim" in _LINKER_SYSTEM_PROMPT.lower()
    assert "bare topic mention" in _LINKER_SYSTEM_PROMPT.lower()
    assert "relayed_summary" in _LINKER_SYSTEM_PROMPT


def test_link_recap_or_overhearing_drops_testimony_without_relayed_summary() -> None:
    """Regression: testimony links with believed_payload=None must be dropped by default
    so opaque/off-by-one join turns never leak raw missed turns verbatim."""
    world = World(":memory:", policy=conversational_config(), plugins=WorldPlugins(observability=CoLocationObservabilityPolicy()))
    tl = world.timeline("main")
    tl.commit_step(
        0,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="room", canonical_name="Room", kind="location"),
                EntityDelta(entity_id="away", canonical_name="Away", kind="location"),
                EntityDelta(
                    entity_id="sophia",
                    canonical_name="Sophia",
                    kind="character",
                    state={"location_id": "room"},
                ),
                EntityDelta(
                    entity_id="bethany",
                    canonical_name="Bethany",
                    kind="character",
                    state={"location_id": "room"},
                ),
                EntityDelta(
                    entity_id="amber",
                    canonical_name="Amber",
                    kind="character",
                    state={"location_id": "away"},
                ),
            ]
        ),
    )
    tl.commit_step(
        20,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="turn_20",
                    step=20,
                    predicate="statement",
                    summary="Sophia: Yes, Settlers of Catan is also a big hit in my group of friends.",
                    participants={"sophia": "speaker"},
                )
            ]
        ),
    )
    # Presence segmentation places Amber's arrival 1 turn early on an opaque line
    tl.commit_step(
        21,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="amber",
                    canonical_name="Amber",
                    kind="character",
                    state={"location_id": "room"},
                )
            ],
            episodes=[
                EpisodeRecord(
                    episode_id="turn_21",
                    step=21,
                    predicate="statement",
                    summary="Bethany: Sounds like a great plan!",
                    participants={"bethany": "speaker"},
                )
            ],
        ),
    )

    # Even if the linker LLM mistakenly emits a testimony link with believed_summary=None
    # and no relayed_summary, link_recap_or_overhearing must drop it by default.
    bad_stub = _StubJsonClient(
        {
            "links": [
                {
                    "episode_id": "turn_20",
                    "listeners": ["amber"],
                    "source": "testimony",
                    "common_knowledge": True,
                    "relayed_summary": None,
                    "believed_summary": None,
                }
            ]
        }
    )
    updates = link_recap_or_overhearing(
        tl,
        21,
        "Bethany: Sounds like a great plan!",
        bad_stub,
        apply=True,
    )
    assert updates == []

    # Amber must NOT receive turn_20 (Settlers of Catan) in her POV context
    ctx_amber = tl.retrieve_context(22, RetrievalQuery(text="Settlers of Catan", pov=POVSpec.single("amber")))
    assert all(ep.episode_id != "turn_20" for ep in ctx_amber.episodes)
    assert "Settlers of Catan" not in ConversationalAdapter().render(ctx_amber)


def test_partial_recap_relayed_summary_prevents_subturn_leakage_across_nested_pov() -> None:
    """Regression: on a multi-sentence missed turn, partial recap via relayed_summary must
    expose ONLY the recapped claim to both first-order POV and nested ToM chains."""
    world = World(":memory:", policy=conversational_config(), plugins=WorldPlugins(observability=CoLocationObservabilityPolicy()))
    tl = world.timeline("main")
    tl.commit_step(
        0,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="room", canonical_name="Room", kind="location"),
                EntityDelta(entity_id="away", canonical_name="Away", kind="location"),
                EntityDelta(
                    entity_id="marvin",
                    canonical_name="Marvin",
                    kind="character",
                    state={"location_id": "room"},
                ),
                EntityDelta(
                    entity_id="kira",
                    canonical_name="Kira",
                    kind="character",
                    state={"location_id": "room"},
                ),
                EntityDelta(
                    entity_id="natasha",
                    canonical_name="Natasha",
                    kind="character",
                    state={"location_id": "away"},
                ),
            ]
        ),
    )
    tl.commit_step(
        4,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="turn_4",
                    step=4,
                    predicate="statement",
                    summary="Marvin: That's a great improvement, Kira. My personal goal was to run a 10K.",
                    participants={"marvin": "speaker"},
                )
            ]
        ),
    )
    tl.commit_step(
        12,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="natasha",
                    canonical_name="Natasha",
                    kind="character",
                    state={"location_id": "room"},
                )
            ],
            episodes=[
                EpisodeRecord(
                    episode_id="turn_12",
                    step=12,
                    predicate="recap",
                    summary="Marvin: Welcome Natasha! I was just saying my personal goal was to run a 10K.",
                    participants={"marvin": "speaker"},
                )
            ],
        ),
    )

    stub = _StubJsonClient(
        {
            "links": [
                {
                    "episode_id": "turn_4",
                    "listeners": ["natasha"],
                    "source": "testimony",
                    "common_knowledge": True,
                    "relayed_summary": "Marvin's personal goal was to run a 10K.",
                    "believed_summary": None,
                }
            ]
        }
    )
    updates = link_recap_or_overhearing(
        tl,
        12,
        "Marvin: Welcome Natasha! I was just saying my personal goal was to run a 10K.",
        stub,
        apply=True,
    )
    assert len(updates) == 1
    assert updates[0].believed_payload == {
        "summary": "Marvin's personal goal was to run a 10K.",
    }
    assert updates[0].is_deceptive is False

    # Natasha's first-order POV sees Marvin's goal, NOT Kira's improvement
    ctx_natasha = tl.retrieve_context(13, RetrievalQuery(pov=POVSpec.single("natasha"), top_k_episodes=10))
    rendered_natasha = ConversationalAdapter().render(ctx_natasha)
    assert "run a 10K" in rendered_natasha
    assert "Kira" not in rendered_natasha
    assert "improvement" not in rendered_natasha

    # Nested ToM chain [marvin, natasha] ("what Marvin knows Natasha knows") also must not leak Kira
    ctx_nested = tl.retrieve_context(13, RetrievalQuery(pov=POVSpec.nested("marvin", "natasha"), top_k_episodes=10))
    rendered_nested = ConversationalAdapter().render(ctx_nested)
    assert "run a 10K" in rendered_nested
    assert "Kira" not in rendered_nested
    assert "improvement" not in rendered_nested


def test_link_recap_completeness_metadata_and_default_partial() -> None:
    """Linker persists recap_completeness in EpistemicUpdate.metadata and defaults missing testimony completeness to 'partial'."""
    tl = _seed_conversation_timeline()
    tl.commit_step(
        3,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="charlie", state={"location_id": "room"}),
            ],
            episodes=[
                EpisodeRecord(
                    episode_id="turn_3",
                    step=3,
                    predicate="recap",
                    summary="Alice briefs Charlie on the vault code and mentions part of her concern.",
                    participants={"alice": "speaker"},
                    witnesses=["bob", "charlie"],
                    location_id="room",
                )
            ],
        ),
    )

    stub = _StubJsonClient(
        {
            "links": [
                {
                    "episode_id": "ep_vault",
                    "listeners": ["charlie"],
                    "source": "testimony",
                    "common_knowledge": True,
                    "recap_completeness": "full",
                    "relayed_summary": "The vault code is 4815.",
                    "believed_summary": None,
                },
                {
                    "episode_id": "ep_distrust",
                    "listeners": ["charlie"],
                    "source": "testimony",
                    "common_knowledge": True,
                    # Omitted recap_completeness -> must default conservatively to "partial"
                    "relayed_summary": "Alice mentioned having some reservations.",
                    "believed_summary": None,
                },
            ]
        }
    )
    updates = link_recap_or_overhearing(
        tl,
        3,
        "Alice: The vault code is 4815, and I had some reservations earlier.",
        stub,
        apply=True,
    )
    assert len(updates) == 2
    by_ep = {u.target_key: u for u in updates}
    assert by_ep["ep_vault"].metadata["recap_completeness"] == "full"
    assert by_ep["ep_distrust"].metadata["recap_completeness"] == "partial"

    ctx = tl.retrieve_context(
        4,
        RetrievalQuery(
            pov=POVSpec.single("charlie", include_epistemic_gaps=True),
            top_k_episodes=10,
        ),
    )
    assert ctx.view.episode_provenance["ep_vault"].recap_completeness == "full"  # type: ignore[union-attr]
    assert ctx.view.episode_provenance["ep_distrust"].recap_completeness == "partial"  # type: ignore[union-attr]
    rendered = ConversationalAdapter().render(ctx)
    assert (
        "[Turn 2: 1 turn occurred while absent/unobserved; reported at Turn 3 (1 full, 1 partial)]"
        in rendered
    )
    assert "[Turn 2 | fully reported at Turn 3 (secondhand)] The vault code is 4815." in rendered
    assert (
        "[Turn 2 | partially reported at Turn 3 (secondhand)] Alice mentioned having some reservations."
        in rendered
    )


def test_link_recap_multi_turn_window_and_prior_turns() -> None:
    """Configurable recap_window_steps detects delayed recaps on post-join turns and passes prior_turns context."""
    from canonarc.tom import detect_recently_joined_participants

    tl = _seed_conversation_timeline()
    # Turn 3: Charlie joins and asks what he missed (no recap yet).
    tl.commit_step(
        3,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="charlie", state={"location_id": "room"})],
            episodes=[
                EpisodeRecord(
                    episode_id="turn_3",
                    step=3,
                    predicate="utterance",
                    summary="Charlie: Hey everyone, what did I miss?",
                    participants={"charlie": "speaker"},
                    witnesses=["alice", "bob"],
                    location_id="room",
                )
            ],
        ),
    )
    # Turn 4: Charlie is still in the room; Alice answers with the recap.
    tl.commit_step(
        4,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="turn_4",
                    step=4,
                    predicate="utterance",
                    summary="Alice: The vault code is 4815.",
                    participants={"alice": "speaker"},
                    witnesses=["bob", "charlie"],
                    location_id="room",
                )
            ],
        ),
    )
    # Turn 5: Still in room, now outside window_steps=2 (joined at 3, 5 - 3 = 2 >= 2).
    tl.commit_step(
        5,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="turn_5",
                    step=5,
                    predicate="utterance",
                    summary="Bob: Let's grab coffee.",
                    participants={"bob": "speaker"},
                    witnesses=["alice", "charlie"],
                    location_id="room",
                )
            ],
        ),
    )

    assert detect_recently_joined_participants(tl, 4, window_steps=1) == []
    assert detect_recently_joined_participants(tl, 4, window_steps=2) == ["charlie"]
    assert detect_recently_joined_participants(tl, 5, window_steps=2) == []
    assert detect_recently_joined_participants(tl, 5, window_steps=3) == ["charlie"]

    stub = _StubJsonClient(
        {
            "links": [
                {
                    "episode_id": "ep_vault",
                    "listeners": ["charlie"],
                    "source": "testimony",
                    "common_knowledge": True,
                    "recap_completeness": "full",
                    "relayed_summary": "The vault code is 4815.",
                    "believed_summary": None,
                }
            ]
        }
    )
    updates = link_recap_or_overhearing(
        tl,
        4,
        "Alice: The vault code is 4815.",
        stub,
        recap_window_steps=2,
        prior_turns=["Charlie: Hey everyone, what did I miss?"],
        apply=True,
    )
    assert len(updates) == 1
    assert len(stub.calls) == 1
    assert "Recent Prior Turns" in stub.calls[0]["prompt"]
    assert "Charlie: Hey everyone, what did I miss?" in stub.calls[0]["prompt"]
    assert updates[0].metadata["recap_completeness"] == "full"

    # Turn 5 with window_steps=2 makes ZERO LLM calls
    stub_after = _StubJsonClient({"links": []})
    updates_after = link_recap_or_overhearing(
        tl,
        5,
        "Bob: Let's grab coffee.",
        stub_after,
        recap_window_steps=2,
    )
    assert updates_after == []
    assert len(stub_after.calls) == 0
