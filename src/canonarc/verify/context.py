"""Read-only VerifyContext assembly for committed steps and pre-commit drafts (Layer 3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ..engine.snapshot import TimelineSnapshot
from ..epistemics import POVSpec
from ..models import (
    CommitmentRecord,
    EntityRecord,
    EpisodeInput,
    EpisodeRecord,
    EpistemicDiffReport,
    ObservedBehavior,
    POVView,
    StepContext,
)
from ..policy import VerificationPolicy
from .models import VerifyContext

if TYPE_CHECKING:
    from ..engine.timeline import Timeline

_CO_PRESENT_KINDS: frozenset[str] = frozenset({"character", "agent"})
_MAX_AUTO_OBSERVERS = 12


def derive_author_pov(
    explicit: POVSpec | None, step_context: StepContext | None
) -> POVSpec | None:
    if explicit is not None:
        return explicit
    if step_context is None or not isinstance(step_context.view, POVView):
        return None
    view = step_context.view
    if view.pov_chain:
        return POVSpec(chain=tuple(view.pov_chain), mode="all")
    if view.pov_entity_ids:
        return POVSpec(entity_ids=tuple(view.pov_entity_ids), mode=view.pov_mode)
    return None


def derive_observer_povs(
    explicit: Sequence[POVSpec] | None,
    policy: VerificationPolicy,
    *,
    step_context: StepContext | None,
    entities: Sequence[EntityRecord],
) -> tuple[POVSpec, ...]:
    if explicit is not None:
        return tuple(explicit)

    mode = policy.default_observer_povs
    if mode == "public":
        return (POVSpec.public(),)
    if mode == "reader":
        return (POVSpec.reader(),)

    candidates: list[EntityRecord] = []
    if step_context is not None:
        candidates.extend(step_context.entities)
        candidates.extend(step_context.related_entities)
    else:
        candidates.extend(entities)
    ids: list[str] = []
    for entity in candidates:
        if getattr(entity, "is_masked", False):
            continue
        if entity.kind not in _CO_PRESENT_KINDS:
            continue
        if entity.entity_id.startswith("masked:"):
            continue
        if entity.entity_id not in ids:
            ids.append(entity.entity_id)
        if len(ids) >= _MAX_AUTO_OBSERVERS:
            break
    observers = [POVSpec.single(entity_id) for entity_id in ids]
    if mode == "co_present_and_public":
        observers.append(POVSpec.public())
    return tuple(observers)


def build_belief_gaps(
    timeline: Timeline,
    *,
    author_pov: POVSpec | None,
    observer_povs: Sequence[POVSpec],
    cutoff_step: int,
) -> dict[str, EpistemicDiffReport]:
    gaps: dict[str, EpistemicDiffReport] = {}
    author_arg: POVSpec | str = author_pov if author_pov is not None else "omniscient"
    for observer in observer_povs:
        label = observer.to_label()
        report = timeline.epistemics.diff(
            author_arg,
            observer,
            at_step=cutoff_step,
            perspective="subjective",
        )
        gaps[label] = report
        gaps.setdefault(report.observer_b, report)
    return gaps


def _assemble_context(
    *,
    timeline: Timeline,
    snapshot: TimelineSnapshot,
    ctx_fields: Mapping[str, Any],
    author_pov: POVSpec | None,
    observer_povs: Sequence[POVSpec],
    belief_gaps: Mapping[str, EpistemicDiffReport],
    staged_commitments: Sequence[CommitmentRecord],
    staged_facts: Sequence[EpisodeInput],
    committed_commitments: Sequence[CommitmentRecord],
    committed_behaviors: Sequence[ObservedBehavior],
) -> VerifyContext:
    return VerifyContext(
        timeline_id=timeline.timeline_id,
        snapshot=snapshot,
        timeline=timeline,
        author_pov=author_pov,
        observer_povs=tuple(observer_povs),
        belief_gaps=dict(belief_gaps),
        staged_commitments=tuple(staged_commitments),
        staged_facts=tuple(staged_facts),
        committed_commitments=tuple(committed_commitments),
        committed_behaviors=tuple(committed_behaviors),
        **ctx_fields,
    )


def build_verify_context(
    timeline: Timeline,
    step: int,
    *,
    source_text: str = "",
    target_text: str = "",
    lang: str | None = None,
    load_episodes: bool | None = None,
    load_episodes_if_edge_refs: bool = False,
    author_pov: POVSpec | None = None,
    observer_povs: Sequence[POVSpec] | None = None,
    staged_commitments: Sequence[CommitmentRecord] = (),
    staged_facts: Sequence[EpisodeInput] = (),
    committed_commitments: Sequence[CommitmentRecord] = (),
    committed_behaviors: Sequence[ObservedBehavior] = (),
) -> VerifyContext:
    """Builds a read-only :class:`VerifyContext` for a committed step."""
    tier6 = timeline.policy.graph.has_tier(6)
    wants_episodes = bool(tier6 and load_episodes is not False)
    snapshot = timeline.snapshot(step, include_episodes=wants_episodes)
    entities, aliases, edges = (
        list(snapshot.entities),
        list(snapshot.aliases),
        list(snapshot.edges),
    )
    new_entities = tuple(
        entity
        for entity in entities
        if entity.valid_from_step == step and entity.revision_count <= 1
    )
    mutated_edges = tuple(edge for edge in edges if edge.valid_from_step == step)
    if (
        not wants_episodes
        and tier6
        and load_episodes_if_edge_refs
        and any(edge.caused_by_episode_id for edge in mutated_edges)
    ):
        snapshot = timeline.snapshot(step, include_episodes=True)
        wants_episodes = True
    episodes_at_step: tuple[EpisodeRecord, ...] = ()
    all_episode_ids: frozenset[str] = frozenset()
    if wants_episodes:
        all_episode_ids = frozenset(
            episode.episode_id for episode in snapshot.episodes if episode.episode_id
        )
        episodes_at_step = tuple(
            episode for episode in snapshot.episodes if episode.step == step
        )
    effective_author = derive_author_pov(author_pov, None)
    effective_observers = derive_observer_povs(
        observer_povs,
        timeline.policy.verification,
        step_context=None,
        entities=entities,
    )
    belief_gaps = (
        build_belief_gaps(
            timeline,
            author_pov=effective_author,
            observer_povs=effective_observers,
            cutoff_step=step,
        )
        if effective_observers
        else {}
    )
    text_processor = snapshot.text_processor or timeline.text_processor
    return _assemble_context(
        timeline=timeline,
        snapshot=snapshot,
        ctx_fields={
            "step": step,
            "source_text": source_text,
            "target_text": target_text,
            "entities": tuple(entities),
            "new_entities": new_entities,
            "aliases": tuple(aliases),
            "edges": tuple(edges),
            "mutated_edges": mutated_edges,
            "episodes": episodes_at_step,
            "all_episode_ids": all_episode_ids,
            "all_episodes": tuple(snapshot.episodes) if wants_episodes else (),
            "config": snapshot.policy or timeline.policy,
            "lang": lang,
            "ignore_patterns": text_processor.ignore_patterns,
            "text_normalizer": text_processor.normalizer,
        },
        author_pov=effective_author,
        observer_povs=effective_observers,
        belief_gaps=belief_gaps,
        staged_commitments=staged_commitments,
        staged_facts=staged_facts,
        committed_commitments=committed_commitments,
        committed_behaviors=committed_behaviors,
    )


def build_draft_verify_context(
    timeline: Timeline,
    step: int,
    *,
    source_text: str,
    target_text: str,
    context: StepContext | None,
    lang: str | None,
    load_episodes: bool | None,
    load_episodes_if_edge_refs: bool,
    include_all_timeline_entities: bool,
    author_pov: POVSpec | None,
    observer_povs: Sequence[POVSpec] | None,
    staged_commitments: Sequence[CommitmentRecord],
    staged_facts: Sequence[EpisodeInput],
    committed_commitments: Sequence[CommitmentRecord],
    committed_behaviors: Sequence[ObservedBehavior],
) -> VerifyContext:
    cutoff_step = max(0, step - 1)
    tier6 = timeline.policy.graph.has_tier(6)
    wants_episodes = bool(tier6 and (load_episodes is True or load_episodes is None))
    snapshot = timeline.snapshot(cutoff_step, include_episodes=wants_episodes)
    all_entities = list(snapshot.entities)
    all_aliases = list(snapshot.aliases)
    all_edges = list(snapshot.edges)
    if (
        not wants_episodes
        and tier6
        and load_episodes_if_edge_refs
        and any(
            edge.caused_by_episode_id
            for edge in all_edges
            if edge.valid_from_step == step
        )
    ):
        snapshot = timeline.snapshot(cutoff_step, include_episodes=True)
        wants_episodes = True

    if context is not None and not include_all_timeline_entities:
        entity_map: dict[str, EntityRecord] = {
            entity.entity_id: entity
            for entity in [*context.entities, *context.related_entities]
        }
        entities = tuple(entity_map.values())
        active_ids = set(entity_map)
        aliases = tuple(
            alias for alias in all_aliases if alias.entity_id in active_ids
        )
        edges = tuple(context.active_edges)
        resolved_mentions = tuple(context.resolved_mentions)
    else:
        entities = tuple(all_entities)
        aliases = tuple(all_aliases)
        edges = tuple(all_edges)
        resolved_mentions = (
            tuple(context.resolved_mentions) if context is not None else ()
        )

    episodes = tuple(context.episodes) if context is not None else ()
    episode_ids = frozenset(
        episode.episode_id for episode in episodes if episode.episode_id
    )
    effective_author = derive_author_pov(author_pov, context)
    effective_observers = derive_observer_povs(
        observer_povs,
        timeline.policy.verification,
        step_context=context,
        entities=entities,
    )
    belief_gaps = (
        build_belief_gaps(
            timeline,
            author_pov=effective_author,
            observer_povs=effective_observers,
            cutoff_step=cutoff_step,
        )
        if effective_observers
        else {}
    )
    config = snapshot.policy or timeline.policy
    return _assemble_context(
        timeline=timeline,
        snapshot=snapshot,
        ctx_fields={
            "step": step,
            "step_context": context,
            "source_text": source_text,
            "target_text": target_text,
            "entities": entities,
            "new_entities": (),
            "aliases": aliases,
            "edges": edges,
            "mutated_edges": (),
            "episodes": episodes,
            "all_episode_ids": episode_ids,
            "all_episodes": tuple(snapshot.episodes) if wants_episodes else (),
            "background_edges": (
                tuple(context.background_edges) if context is not None else ()
            ),
            "view": context.view if context is not None else None,
            "resolved_mentions": resolved_mentions,
            "config": config,
            "lang": lang,
            "ignore_patterns": timeline.text_processor.ignore_patterns,
            "text_normalizer": timeline.text_processor.normalizer,
        },
        author_pov=effective_author,
        observer_povs=effective_observers,
        belief_gaps=belief_gaps,
        staged_commitments=staged_commitments,
        staged_facts=staged_facts,
        committed_commitments=committed_commitments,
        committed_behaviors=committed_behaviors,
    )


__all__ = ["build_draft_verify_context", "build_verify_context"]
