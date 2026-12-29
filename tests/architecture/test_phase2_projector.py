from __future__ import annotations

import inspect
from pathlib import Path

import canonarc
import canonarc.engine.retrieval as retrieval_module
import canonarc.episodic as episodic_module
from canonarc import EntityRecord, EpisodeRecord, EpistemicUpdate, POVSpec, StepDelta, World, WorldPlugins, WorldPolicy
from canonarc.engine import RetrievalQuery
from canonarc.epistemics.pov import ResolvedPOV
from canonarc.epistemics.projector import EpistemicProjector
from canonarc.models import (
    EntityDelta,
    EpisodeGap,
    GapRecapRef,
    ProjectedEntity,
    ProjectedEpisode,
)
from canonarc.policy import DEFAULT_EPISODIC_POLICY, EpisodicPolicy, GraphPolicy
from canonarc.store import EpisodeQuery


class _SpyRanker:
    """Custom ranker that records exactly what the projector hands it."""

    def __init__(self) -> None:
        self.candidates: list[ProjectedEpisode] = []
        self.calls = 0

    def rank_episodes(
        self,
        *,
        current_step: int,
        query_text: str,
        candidates,
        scene_entity_ids: set[str],
        pinned_episode_ids: set[str] | None = None,
        policy=DEFAULT_EPISODIC_POLICY,
        top_k: int = 5,
    ) -> list[EpisodeRecord]:
        self.calls += 1
        self.candidates = list(candidates)
        newest_first = sorted(
            self.candidates,
            key=lambda cand: (-cand.episode.step, cand.episode.seq),
        )
        return [cand.episode.model_copy() for cand in newest_first[:top_k]]


def _seed_characters(world: World) -> None:
    tl = world.timeline("main")
    tl.commit_step(
        1,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="alice", canonical_name="Alice", kind="character"),
                EntityDelta(entity_id="bob", canonical_name="Bob", kind="character"),
                EntityDelta(entity_id="charlie", canonical_name="Charlie", kind="character"),
                EntityDelta(entity_id="dave", canonical_name="Dave", kind="character"),
                EntityDelta(entity_id="loc_vault", canonical_name="Vault", kind="location"),
            ]
        ),
    )


def test_project_episodes_zero_ground_truth_leak_into_custom_ranker() -> None:
    spy = _SpyRanker()
    with World(":memory:", policy=WorldPolicy(epistemic_default="closed"), plugins=WorldPlugins(episode_ranker=spy)) as world:
        _seed_characters(world)
        tl = world.timeline("main")
        tl.commit_step(
            2,
            delta=StepDelta(
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_secret",
                        step=2,
                        summary="Alice hid the vault code 7742 in the east wall.",
                        participants={"alice": "speaker"},
                        witnesses=["bob"],
                        location_id="loc_vault",
                        salience=9.0,
                    )
                ]
            ),
        )
        tl.commit_step(
            4,
            delta=StepDelta(
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["charlie"],
                        target_type="episode",
                        target_key="ep_secret",
                        source="testimony",
                        believed_payload={"summary": "Alice mentioned a vault code."},
                        metadata={"informed_by": "bob"},
                    ),
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["dave"],
                        target_type="episode",
                        target_key="ep_secret",
                        source="testimony",
                        believed_payload={"summary": "Alice lost the vault code."},
                        is_deceptive=True,
                    ),
                ]
            ),
        )

        raw = world.store.episodes.get_lineage_candidates(
            "main", 5, EpisodeQuery(episode_ids=("ep_secret",))
        )
        assert len(raw) == 1
        ground_truth_embedding = raw[0][1]

        # --- Secondhand (truthful partial recap) POV ---
        ctx_c = tl.retrieve_context(
            5, RetrievalQuery(pov=POVSpec.single("charlie"), top_k_episodes=5)
        )
        assert spy.calls == 1
        assert len(spy.candidates) == 1
        cand = spy.candidates[0]
        assert isinstance(cand, ProjectedEpisode)
        assert cand.episode.summary == "Alice mentioned a vault code."
        assert "7742" not in cand.episode.summary
        assert cand.episode.location_id is None
        assert cand.embedding != ground_truth_embedding
        assert cand.embedding != b""
        assert cand.suppress_location_bonus is True
        assert cand.provenance is not None
        assert cand.provenance.is_direct_witness is False
        assert cand.provenance.is_relayed_summary is True
        assert cand.provenance.is_deceived is False
        assert cand.provenance.source == "testimony"
        assert cand.provenance.formed_at_step == 4
        assert cand.provenance.informed_by == "bob"
        assert ctx_c.episodes[0].summary == "Alice mentioned a vault code."
        assert ctx_c.episodes[0].location_id is None

        # --- Deceived POV ---
        spy.candidates = []
        spy.calls = 0
        ctx_d = tl.retrieve_context(
            5, RetrievalQuery(pov=POVSpec.single("dave"), top_k_episodes=5)
        )
        assert spy.calls == 1
        cand_d = spy.candidates[0]
        assert cand_d.episode.summary == "Alice lost the vault code."
        assert "7742" not in cand_d.episode.summary
        assert cand_d.episode.location_id is None
        assert cand_d.embedding != ground_truth_embedding
        assert cand_d.provenance is not None
        assert cand_d.provenance.is_deceived is True
        assert cand_d.provenance.is_direct_witness is False
        assert cand_d.provenance.source == "testimony"
        assert ctx_d.episodes[0].summary == "Alice lost the vault code."
        assert "7742" not in ctx_d.episodes[0].summary


def test_project_episodes_common_knowledge_group_vs_public_multi_chain_parity() -> None:
    with World(":memory:", policy=WorldPolicy(epistemic_default="closed")) as world:
        _seed_characters(world)
        tl = world.timeline("main")

        # ep_shared: alice + bob co-witness -> one shared group belief.
        tl.commit_step(
            2,
            delta=StepDelta(
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_shared",
                        step=2,
                        summary="Alice says the dinner is at 8pm.",
                        participants={"alice": "speaker"},
                        witnesses=["bob"],
                    )
                ]
            ),
        )

        # ep_private: separate one-member group beliefs -> no shared group belief ID.
        tl.commit_step(
            3,
            delta=StepDelta(
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_private",
                        step=3,
                        summary="Charlie hid the keys.",
                        participants={"charlie": "speaker"},
                    )
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="group",
                        group_members=["alice"],
                        target_type="episode",
                        target_key="ep_private",
                        source="testimony",
                        believed_payload={"summary": "Charlie hid the keys."},
                    ),
                    EpistemicUpdate(
                        scope="group",
                        group_members=["bob"],
                        target_type="episode",
                        target_key="ep_private",
                        source="testimony",
                        believed_payload={"summary": "Charlie hid the keys."},
                    ),
                ],
            ),
        )

        # ep_public: a genuinely public fact visible to every observer.
        tl.commit_step(
            4,
            delta=StepDelta(
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_public",
                        step=4,
                        summary="The town crier announced a festival.",
                        participants={"charlie": "speaker"},
                    )
                ]
            ),
        )
        tl.epistemics.record_common_knowledge(
            4,
            target_type="episode",
            target_key="ep_public",
            public=True,
        )

        pov = ResolvedPOV.from_spec(
            POVSpec.multi(["alice", "bob"], mode="all"),
            default_visibility="closed",
        )
        projector = EpistemicProjector(
            world.store,
            "main",
            4,
            pov,
            WorldPolicy().graph,
            EpisodicPolicy(),
        )
        candidates = world.store.episodes.get_lineage_candidates("main", 4)
        projected = projector.project_episodes(candidates)
        projected_by_id = {cand.episode.episode_id: cand for cand in projected}

        assert set(projected_by_id) == {"ep_shared", "ep_private", "ep_public"}
        assert projected_by_id["ep_shared"].is_common_knowledge is True
        assert projected_by_id["ep_public"].is_common_knowledge is True
        assert projected_by_id["ep_private"].is_common_knowledge is False

        # Provenance and the projected flag agree in the single classification pass.
        for cand in projected_by_id.values():
            assert cand.provenance is not None
            assert cand.provenance.is_common_knowledge is cand.is_common_knowledge

        view = projector.build_pov_view(
            [cand.episode for cand in projected],
            projected_by_id,
            include_gaps=False,
        )
        assert set(view.common_knowledge_episode_ids) == {"ep_shared", "ep_public"}
        for episode_id in ("ep_shared", "ep_public"):
            assert view.episode_provenance[episode_id].is_common_knowledge is True

        # pov_mode="any" treats any active group/public backing as common knowledge.
        pov_any = ResolvedPOV.from_spec(
            POVSpec.multi(["alice", "bob"], mode="any"),
            default_visibility="closed",
        )
        projector_any = EpistemicProjector(
            world.store,
            "main",
            4,
            pov_any,
            WorldPolicy().graph,
            EpisodicPolicy(),
        )
        projected_any = {
            cand.episode.episode_id: cand
            for cand in projector_any.project_episodes(candidates)
        }
        assert set(projected_any) == {"ep_shared", "ep_private", "ep_public"}
        assert all(cand.is_common_knowledge for cand in projected_any.values())
        assert all(
            cand.provenance is not None and cand.provenance.is_common_knowledge
            for cand in projected_any.values()
        )

        # End-to-end retrieval must agree with the direct projector pass.
        ctx = tl.retrieve_context(
            5,
            RetrievalQuery(
                pov=POVSpec.multi(["alice", "bob"], mode="all"),
                top_k_episodes=10,
            ),
        )
        assert set(ctx.view.common_knowledge_episode_ids) == {  # type: ignore[union-attr]
            "ep_shared",
            "ep_public",
        }


def test_compute_episode_gaps_consistent_with_project_episodes() -> None:
    with World(":memory:", policy=WorldPolicy(epistemic_default="closed")) as world:
        _seed_characters(world)
        tl = world.timeline("main")

        tl.commit_step(
            2,
            delta=StepDelta(
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_launch",
                        step=2,
                        summary="Alice tells Bob the launch is Friday and secretly she is resigning.",
                        participants={"alice": "speaker"},
                        witnesses=["bob"],
                        location_id="loc_vault",
                    )
                ]
            ),
        )
        for s in (3, 4):
            tl.commit_step(
                s,
                delta=StepDelta(
                    episodes=[
                        EpisodeRecord(
                            episode_id=f"ep_{s}",
                            step=s,
                            summary=f"Alice and Bob discuss confidential plan {s}.",
                            participants={"alice": "speaker"},
                            witnesses=["bob"],
                            location_id="loc_vault",
                        )
                    ]
                ),
            )
        tl.commit_step(
            5,
            delta=StepDelta(
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_5",
                        step=5,
                        summary="Charlie joins the room and says hello.",
                        participants={"charlie": "speaker"},
                        witnesses=["alice", "bob"],
                        location_id="loc_vault",
                    )
                ]
            ),
        )
        tl.commit_step(
            6,
            delta=StepDelta(
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["charlie"],
                        target_type="episode",
                        target_key="ep_launch",
                        source="testimony",
                        believed_payload={
                            "summary": "Dave told Charlie the launch is Friday.",
                        },
                        metadata={"informed_by": "dave"},
                    )
                ]
            ),
        )

        pov = ResolvedPOV.from_spec(
            POVSpec.single("charlie", include_epistemic_gaps=True),
            default_visibility="closed",
        )
        projector = EpistemicProjector(
            world.store,
            "main",
            6,
            pov,
            WorldPolicy().graph,
            EpisodicPolicy(),
        )
        gaps = projector.compute_episode_gaps()
        assert gaps == [
            EpisodeGap(
                start_step=2,
                end_step=4,
                count=3,
                reported_episodes=[
                    GapRecapRef(
                        episode_id="ep_launch",
                        episode_step=2,
                        reported_at_step=6,
                        source="testimony",
                        completeness=None,
                    )
                ],
            )
        ]

        candidates = world.store.episodes.get_lineage_candidates("main", 6)
        projected = projector.project_episodes(candidates)
        projected_by_id = {cand.episode.episode_id: cand for cand in projected}

        # The reported recap stays non-direct in the same classification used by the gap.
        launch = projected_by_id["ep_launch"]
        assert launch.provenance is not None
        assert launch.provenance.is_direct_witness is False
        assert launch.provenance.formed_at_step == 6
        assert launch.episode.summary == "Dave told Charlie the launch is Friday."
        assert launch.episode.location_id is None

        # A genuine direct-witnessed episode remains direct and is not reported in a gap.
        direct = projected_by_id["ep_5"]
        assert direct.provenance is not None
        assert direct.provenance.is_direct_witness is True
        assert all(
            ref.episode_id != "ep_5"
            for gap in gaps
            for ref in gap.reported_episodes
        )

        view = projector.build_pov_view(
            [cand.episode for cand in projected],
            projected_by_id,
            include_gaps=True,
        )
        assert view.episode_gaps == gaps
        assert view.episode_provenance["ep_launch"].is_direct_witness is False


def test_episodic_and_retrieval_have_zero_beliefrow_dependency() -> None:
    for module in (episodic_module, retrieval_module):
        source = inspect.getsource(module)
        assert "BeliefRow" not in source
        assert "store.records" not in source

    episodic_source = inspect.getsource(episodic_module)
    assert "from .store" not in episodic_source

    package_root = Path(canonarc.__file__).parent
    offenders: list[str] = []
    for path in package_root.rglob("*.py"):
        if "BeliefRow" not in path.read_text(encoding="utf-8"):
            continue
        rel = path.relative_to(package_root)
        if rel.parts[0] == "store" or rel in {
            Path("epistemics/projector.py"),
            Path("epistemics/_episode_projection.py"),
        }:
            continue
        offenders.append(str(rel))
    assert offenders == []


def test_include_epistemic_gaps_skips_tier6_disabled(monkeypatch) -> None:
    """A state-only world must not query episodes when include_epistemic_gaps=True."""
    config = WorldPolicy(
        graph=GraphPolicy.state_only(),
        epistemic_default="closed",
    )

    def _unexpected_gap_computation(self) -> list[EpisodeGap]:
        raise AssertionError("compute_episode_gaps must not run with Tier 6 disabled")

    with World(":memory:", policy=config) as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(entity_id="charlie", canonical_name="Charlie", kind="character"),
            step=0,
        )
        monkeypatch.setattr(
            EpistemicProjector,
            "compute_episode_gaps",
            _unexpected_gap_computation,
        )

        ctx = tl.retrieve_context(
            1,
            RetrievalQuery(
                pov=POVSpec.single("charlie", include_epistemic_gaps=True),
            ),
        )
        assert ctx.view.episode_gaps == []  # type: ignore[union-attr]


def test_compute_episode_gaps_returns_empty_when_tier6_disabled(monkeypatch) -> None:
    """The projector's gap API is also self-defensive against a disabled Tier 6."""
    config = WorldPolicy(
        graph=GraphPolicy.state_only(),
        epistemic_default="closed",
    )
    with World(":memory:", policy=config) as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(entity_id="charlie", canonical_name="Charlie", kind="character"),
            step=0,
        )
        pov = ResolvedPOV.from_spec(
            POVSpec.single("charlie", include_epistemic_gaps=True),
            default_visibility="closed",
        )
        projector = EpistemicProjector(
            world.store,
            "main",
            0,
            pov,
            GraphPolicy.state_only(),
            EpisodicPolicy(),
        )

        def _boom(*args, **kwargs):
            raise AssertionError("episode lineage must not be queried with Tier 6 disabled")

        monkeypatch.setattr(world.store.episodes, "get_lineage_candidates", _boom)
        assert projector.compute_episode_gaps() == []


def test_project_graph_returns_projected_entities_in_omniscient_mode() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(entity_id="char_alice", canonical_name="Alice", kind="character"),
            step=0,
        )
        pov = ResolvedPOV.from_spec(None, default_visibility="open")
        projector = EpistemicProjector(
            world.store,
            "main",
            0,
            pov,
            WorldPolicy().graph,
            EpisodicPolicy(),
        )
        entities, _, edges = world.store.graph.get_active_state("main", 0)
        projection = projector.project_graph(
            entities,
            edges,
            [],
            [],
            disguise_masks={},
            pierced_disguises={},
            has_episodes=False,
        )

        assert projection.entities
        assert all(isinstance(e, ProjectedEntity) for e in projection.entities)
        assert all(e.is_masked is False for e in projection.entities)
