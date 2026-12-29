from __future__ import annotations

import pytest

from canonarc import (
    AliasRecord,
    EntityRecord,
    EpisodeRecord,
    EpistemicUpdate,
    POVSpec,
    StepDelta,
    Timeline,
    World,
    WorldPolicy,
)
from canonarc.engine import RetrievalQuery
from canonarc.extractors import CallableExtractor
from canonarc.models import AliasInput, ContinuityWarning, EdgeDelta, EntityDelta, FuzzyEntityMatch
from canonarc.policy import FuzzyEntityGuardConfig
from canonarc.workflows import StepRunner
from canonarc.workflows.extraction import (
    normalize_delta_for_timeline,
)


def _seed_base_cast(tl: Timeline) -> None:
    tl.entities.seed(
        [
            EntityRecord(entity_id="char_mackenzie", kind="character", canonical_name="Mackenzie"),
            EntityRecord(entity_id="char_everett", kind="character", canonical_name="Everett"),
            EntityRecord(entity_id="loc_library", kind="location", canonical_name="Grand Library"),
        ],
        step=0,
    )


def test_fuzzy_guard_disabled_by_default() -> None:
    world = World()
    tl = world.timeline("main")
    _seed_base_cast(tl)

    raw = StepDelta(
        entities=[
            EntityDelta(
                entity_id="char_makenzie",
                kind="character",
                canonical_name="Makenzie",
                state={"mood": "tense"},
            )
        ]
    )
    norm = normalize_delta_for_timeline(tl, raw, step=1)
    assert len(norm.entities) == 1
    assert norm.entities[0].entity_id == "char_makenzie"
    assert norm.entities[0].canonical_name == "Makenzie"


def test_fuzzy_guard_canonicalizes_1char_typos_and_rewrites_all_refs() -> None:
    world = World(policy=WorldPolicy(fuzzy_guard=FuzzyEntityGuardConfig(max_edit_distance=1)))
    tl = world.timeline("main")
    _seed_base_cast(tl)

    raw = StepDelta(
        entities=[
            EntityDelta(
                entity_id="char_makenzie",
                kind="character",
                canonical_name="Makenzie",
                state={"mood": "suspicious", "location_id": "loc_librery"},
            ),
            EntityDelta(
                entity_id="char_everevt",
                kind="character",
                canonical_name="Everevt",
                state={"mood": "calm"},
            ),
        ],
        edges=[
            EdgeDelta(
                source_id="char_makenzie",
                target_id="char_everevt",
                relation_type="stance",
                state={"trust": 0.4},
            )
        ],
        episodes=[
            EpisodeRecord(
                episode_id="ep_1",
                step=1,
                predicate="confront",
                summary="Makenzie questions Everevt in the Grand Library.",
                participants={"Makenzie": "speaker", "char_everevt": "listener"},
                witnesses=["char_makenzie", "Everevt"],
                location_id="loc_librery",
            )
        ],
        epistemic_updates=[
            EpistemicUpdate(
                scope="chain",
                observer_chain=["char_makenzie"],
                target_type="entity",
                target_key="char_everevt",
                believed_payload={"mood": "guilty"},
            )
        ],
    )

    matches: list[FuzzyEntityMatch] = []
    norm = normalize_delta_for_timeline(tl, raw, step=1, matches_out=matches)

    by_id = {e.entity_id: e for e in norm.entities}
    assert set(by_id.keys()) == {"char_mackenzie", "char_everett"}

    # Canonical names must not be overwritten by typos
    assert by_id["char_mackenzie"].canonical_name is None
    assert by_id["char_everett"].canonical_name is None

    # Location reference inside state was also fuzzy-normalized
    assert by_id["char_mackenzie"].state["location_id"] == "loc_library"

    # Typos recorded as permanent aliases
    mack_aliases = [
        a.alias if isinstance(a, AliasInput) else a for a in by_id["char_mackenzie"].add_aliases
    ]
    ever_aliases = [
        a.alias if isinstance(a, AliasInput) else a for a in by_id["char_everett"].add_aliases
    ]
    assert "Makenzie" in mack_aliases
    assert "Everevt" in ever_aliases

    # Edges, episodes, and epistemic updates all rewritten to canonical IDs
    assert norm.edges[0].source_id == "char_mackenzie"
    assert norm.edges[0].target_id == "char_everett"
    assert norm.episodes[0].participants == {
        "char_mackenzie": "speaker",
        "char_everett": "listener",
    }
    assert norm.episodes[0].witnesses == ["char_mackenzie", "char_everett"]
    assert norm.episodes[0].location_id == "loc_library"
    assert norm.epistemic_updates[0].observer_chain == ["char_mackenzie"]
    assert norm.epistemic_updates[0].target_key == "char_everett"

    # Commit and verify store integrity + exact alias lookup on next step
    tl.commit_step(1, delta=norm)
    active = {e.entity_id: e for e in world.store.graph.get_all_entities("main", 1)}
    assert set(active.keys()) == {"char_mackenzie", "char_everett", "loc_library"}
    assert active["char_mackenzie"].canonical_name == "Mackenzie"
    assert active["char_everett"].canonical_name == "Everett"

    # Subsequent step using "Makenzie" resolves via exact alias lookup (no fuzzy match needed)
    step2_matches: list[FuzzyEntityMatch] = []
    step2 = normalize_delta_for_timeline(tl, 
        StepDelta(
            episodes=[
                EpisodeRecord(
                    step=2,
                    predicate="speak",
                    summary="Makenzie speaks again.",
                    participants={"Makenzie": "speaker"},
                    witnesses=["Makenzie"],
                )
            ]
        ),
        step=2,
        matches_out=step2_matches,
    )
    assert step2.episodes[0].participants == {"char_mackenzie": "speaker"}
    assert step2_matches == []


def test_fuzzy_guard_merges_same_step_canonical_and_typo() -> None:
    world = World(policy=WorldPolicy(fuzzy_guard=FuzzyEntityGuardConfig(max_edit_distance=1)))
    tl = world.timeline("main")
    _seed_base_cast(tl)

    raw = StepDelta(
        entities=[
            EntityDelta(entity_id="char_everett", state={"mood": "focused"}),
            EntityDelta(
                entity_id="char_everevt",
                canonical_name="Everevt",
                state={"holding": "key"},
            ),
        ]
    )
    norm = normalize_delta_for_timeline(tl, raw, step=1)
    assert len(norm.entities) == 1
    assert norm.entities[0].entity_id == "char_everett"
    assert norm.entities[0].state == {"mood": "focused", "holding": "key"}


def test_fuzzy_guard_handles_transposition_and_insertion() -> None:
    world = World(policy=WorldPolicy(fuzzy_guard=FuzzyEntityGuardConfig(max_edit_distance=1)))
    tl = world.timeline("main")
    _seed_base_cast(tl)

    # Transposition: Evreett -> Everett (Damerau-Levenshtein distance 1)
    # Insertion: Mackenzzie -> Mackenzie (distance 1)
    raw = StepDelta(
        entities=[
            EntityDelta(entity_id="char_evreett", kind="character", canonical_name="Evreett"),
            EntityDelta(entity_id="char_mackenzzie", kind="character", canonical_name="Mackenzzie"),
        ]
    )
    norm = normalize_delta_for_timeline(tl, raw, step=1)
    assert {e.entity_id for e in norm.entities} == {"char_everett", "char_mackenzie"}


def test_fuzzy_guard_safety_rails_same_initial_same_kind_min_length() -> None:
    world = World(policy=WorldPolicy(fuzzy_guard=FuzzyEntityGuardConfig(
                max_edit_distance=1,
                min_length=5,
                same_initial=True,
                same_kind=True,
            )))
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityRecord(entity_id="char_mackenzie", kind="character", canonical_name="Mackenzie"),
            EntityRecord(entity_id="char_everett", kind="character", canonical_name="Everett"),
            EntityRecord(entity_id="char_ana", kind="character", canonical_name="Ana"),
        ],
        step=0,
    )

    raw = StepDelta(
        entities=[
            # Different initial (D vs M) -> blocked by same_initial
            EntityDelta(entity_id="char_dackenzie", kind="character", canonical_name="Dackenzie"),
            # Different kind (location vs character) -> blocked by same_kind
            EntityDelta(entity_id="loc_everevt", kind="location", canonical_name="Everevt"),
            # Short name (< min_length=5) -> blocked by min_length
            EntityDelta(entity_id="char_ada", kind="character", canonical_name="Ada"),
        ]
    )
    norm = normalize_delta_for_timeline(tl, raw, step=1)
    assert {e.entity_id for e in norm.entities} == {
        "char_dackenzie",
        "loc_everevt",
        "char_ada",
    }


def test_fuzzy_guard_ambiguous_tie_warns_without_merging() -> None:
    world = World(policy=WorldPolicy(fuzzy_guard=FuzzyEntityGuardConfig(max_edit_distance=1, mode="canonicalize")))
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityRecord(entity_id="char_alison", kind="character", canonical_name="Alison"),
            EntityRecord(entity_id="char_alyson", kind="character", canonical_name="Alyson"),
        ],
        step=0,
        apply_fuzzy_guard=False,
    )

    raw = StepDelta(
        entities=[
            EntityDelta(entity_id="char_aleson", kind="character", canonical_name="Aleson"),
        ]
    )
    matches: list[FuzzyEntityMatch] = []
    with pytest.warns(ContinuityWarning, match="Ambiguous near-duplicate"):
        norm = normalize_delta_for_timeline(tl, raw, step=1, matches_out=matches)

    assert norm.entities[0].entity_id == "char_aleson"
    assert len(matches) == 1
    assert matches[0].action == "ambiguous"
    assert matches[0].ambiguous_candidates == ["char_alison", "char_alyson"]


def test_fuzzy_guard_respects_ignore_duplicate_of_and_disguises_and_removals() -> None:
    world = World(policy=WorldPolicy(fuzzy_guard=FuzzyEntityGuardConfig(max_edit_distance=1)))
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(entity_id="char_mackenzie", kind="character", canonical_name="Mackenzie"),
        aliases=[AliasRecord(alias="Mordecai", entity_id="char_mackenzie", kind="disguise")],
        step=0,
    )

    raw = StepDelta(
        entities=[
            # Explicitly opted out via ignore_duplicate_of
            EntityDelta(
                entity_id="char_makenzie",
                kind="character",
                canonical_name="Makenzie",
                base_attributes={"ignore_duplicate_of": "char_mackenzie"},
            ),
            # Near-duplicate of a disguise alias must NOT collapse into the disguised entity
            EntityDelta(
                entity_id="char_mordekai",
                kind="character",
                canonical_name="Mordekai",
            ),
            # Removals are never fuzzy-remapped
            EntityDelta(entity_id="char_mackenzee", remove=True),
        ]
    )
    norm = normalize_delta_for_timeline(tl, raw, step=1)
    assert {e.entity_id for e in norm.entities} == {
        "char_makenzie",
        "char_mordekai",
        "char_mackenzee",
    }


def test_fuzzy_guard_warn_mode_emits_warning_without_rewriting() -> None:
    world = World(policy=WorldPolicy(fuzzy_guard=FuzzyEntityGuardConfig(max_edit_distance=1, mode="warn")))
    tl = world.timeline("main")
    _seed_base_cast(tl)

    raw = StepDelta(
        entities=[
            EntityDelta(entity_id="char_makenzie", kind="character", canonical_name="Makenzie"),
        ]
    )
    matches: list[FuzzyEntityMatch] = []
    with pytest.warns(ContinuityWarning, match="Near-duplicate entity 'char_makenzie'"):
        norm = normalize_delta_for_timeline(tl, raw, step=1, matches_out=matches)

    assert norm.entities[0].entity_id == "char_makenzie"
    assert len(matches) == 1
    assert matches[0].action == "warned"
    assert matches[0].matched_entity_id == "char_mackenzie"


def test_fuzzy_guard_register_entity_canonicalize_and_warn() -> None:
    # Canonicalize mode
    world_canon = World(policy=WorldPolicy(fuzzy_guard=FuzzyEntityGuardConfig(max_edit_distance=1, mode="canonicalize")))
    tl_canon = world_canon.timeline("main")
    tl_canon.entities.register(
        EntityRecord(entity_id="char_everett", kind="character", canonical_name="Everett"),
        step=0,
    )
    tl_canon.entities.register(
        EntityRecord(
            entity_id="char_everevt",
            kind="character",
            canonical_name="Everevt",
            state={"mood": "alert"},
        ),
        step=1,
    )
    entities = world_canon.store.graph.get_all_entities("main", 1)
    assert [e.entity_id for e in entities] == ["char_everett"]
    assert entities[0].canonical_name == "Everett"
    assert entities[0].state["mood"] == "alert"
    aliases = [a.alias for a in world_canon.store.graph.get_all_aliases("main", 1)]
    assert "Everevt" in aliases

    # Warn mode
    world_warn = World(policy=WorldPolicy(fuzzy_guard=FuzzyEntityGuardConfig(max_edit_distance=1, mode="warn")))
    tl_warn = world_warn.timeline("main")
    tl_warn.entities.register(
        EntityRecord(entity_id="char_everett", kind="character", canonical_name="Everett"),
        step=0,
    )
    with pytest.warns(ContinuityWarning, match="char_everevt"):
        tl_warn.entities.register(
            EntityRecord(entity_id="char_everevt", kind="character", canonical_name="Everevt"),
            step=1,
        )
    assert {e.entity_id for e in world_warn.store.graph.get_all_entities("main", 1)} == {
        "char_everett",
        "char_everevt",
    }


def test_step_transaction_extract_and_commit_records_fuzzy_matches_in_trace() -> None:
    def _mock_extract(_prompt: str, _scene_text: str) -> StepDelta:
        return StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_makenzie",
                    kind="character",
                    canonical_name="Makenzie",
                    state={"location_id": "loc_library"},
                )
            ],
            episodes=[
                EpisodeRecord(
                    step=1,
                    predicate="discover",
                    summary="Makenzie finds a hidden ledger.",
                    participants={"Makenzie": "actor"},
                    witnesses=["char_makenzie"],
                    location_id="loc_library",
                )
            ],
        )

    extractor = CallableExtractor(_mock_extract)  # type: ignore[arg-type]
    world = World(policy=WorldPolicy(fuzzy_guard=FuzzyEntityGuardConfig(max_edit_distance=1)))
    tl = world.timeline("main")
    _seed_base_cast(tl)

    res = StepRunner(tl, extractor=extractor).run_step(
        1,
        "Mackenzie finds a hidden ledger.",
        query=RetrievalQuery(text="Mackenzie searches the Grand Library."),
    )
    delta = res.trace.staged_delta
    assert delta is not None
    assert [e.entity_id for e in delta.entities] == ["char_mackenzie"]
    tr = res.trace
    assert len(tr.fuzzy_entity_matches) == 1
    assert tr.fuzzy_entity_matches[0].raw_entity_id == "char_makenzie"
    assert tr.fuzzy_entity_matches[0].matched_entity_id == "char_mackenzie"
    assert tr.fuzzy_entity_matches[0].action == "canonicalized"
    assert tr.fuzzy_entity_matches[0].alias_recorded == "Makenzie"

    # Presence / witnesses / entity table remain unfragmented
    active_ids = {e.entity_id for e in world.store.graph.get_all_entities("main", 1)}
    assert active_ids == {"char_mackenzie", "char_everett", "loc_library"}
    ctx = tl.retrieve_context(
        step=2,
        query=RetrievalQuery(text="Mackenzie", pov=POVSpec.single("char_mackenzie")),
    )
    assert len(ctx.episodes) == 1
    assert "char_mackenzie" in ctx.episodes[0].witnesses
