from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from rapidfuzz import fuzz

from ..embedders import Embedder, OfflineNgramEmbedder, cosine_similarity
from ..keys import edge_subject_key
from ..lexical import (
    ignored_duplicate_targets,
    normalize_entity_label,
    strip_entity_id_slug,
)
from ..models import AliasRecord, DirectedEdgeRecord, EntityRecord, POVView
from ..voice import VoiceTarget, resolve_speaker_voice_targets
from .models import VerificationDimension, VerificationIssue, VerificationSeverity, VerifyContext, make_issue

_TV_REGISTER_TOKENS: frozenset[str] = frozenset(
    {"vi", "ti", "vous", "tu", "sie", "du", "usted", "lei", "vy", "ty"}
)
_GENERIC_REGISTER_TOKENS: frozenset[str] = frozenset(
    {"formal", "informal", "casual", "polite", "intimate", "familiar"}
)


class NearDuplicateEntityRule:
    """Detects near-duplicate EntityRecord creation via fuzzy name or alias/exonym collision."""

    name: str = "near_duplicate_entity"
    required_tiers: frozenset[int] = frozenset({1})
    dimension: VerificationDimension = "ledger_consistency"

    def __init__(
        self,
        *,
        fuzzy_threshold: float = 88.0,
        severity: VerificationSeverity = "warning",
        same_kind_only: bool = True,
        check_all_entities: bool = False,
    ) -> None:
        self.fuzzy_threshold = fuzzy_threshold
        self.severity: VerificationSeverity = severity
        self.same_kind_only = same_kind_only
        self.check_all_entities = check_all_entities

    @staticmethod
    def _ignored_targets(entity: EntityRecord) -> set[str]:
        return ignored_duplicate_targets(entity.base_attributes)

    @staticmethod
    def _candidate_labels(entity: EntityRecord) -> list[tuple[str, str]]:
        labels: list[tuple[str, str]] = []
        if entity.canonical_name.strip():
            labels.append(("canonical_name", normalize_entity_label(entity.canonical_name)))
        tname = entity.base_attributes.get("target_name")
        if isinstance(tname, str) and tname.strip():
            norm_t = normalize_entity_label(tname)
            if norm_t and norm_t not in {lbl for _, lbl in labels}:
                labels.append(("target_name", norm_t))
        slug = strip_entity_id_slug(entity.entity_id)
        if slug and len(slug) >= 4 and slug not in {lbl for _, lbl in labels}:
            labels.append(("entity_id", slug))
        return [(src, lbl) for src, lbl in labels if lbl]

    def _compare_pair(
        self,
        candidate: EntityRecord,
        existing: EntityRecord,
        existing_aliases: Sequence[AliasRecord],
    ) -> tuple[float, str, str, str] | None:
        """Returns (similarity, candidate_field, existing_field, matched_value) if colliding."""
        if existing.entity_id in self._ignored_targets(candidate):
            return None
        if candidate.entity_id in self._ignored_targets(existing):
            return None

        cand_labels = self._candidate_labels(candidate)

        exist_labels: list[tuple[str, str]] = []
        if existing.canonical_name.strip():
            exist_labels.append(("canonical_name", normalize_entity_label(existing.canonical_name)))
        etname = existing.base_attributes.get("target_name")
        if isinstance(etname, str) and etname.strip():
            exist_labels.append(("target_name", normalize_entity_label(etname)))
        for al in existing_aliases:
            if al.alias.strip():
                exist_labels.append((f"alias:{al.alias}", normalize_entity_label(al.alias)))
            if al.persona_name and al.persona_name.strip():
                exist_labels.append((f"persona:{al.persona_name}", normalize_entity_label(al.persona_name)))

        best: tuple[float, str, str, str] | None = None
        for c_src, c_lbl in cand_labels:
            for e_src, e_lbl in exist_labels:
                if not e_lbl:
                    continue
                is_alias = e_src.startswith(("alias:", "persona:"))
                if self.same_kind_only and not is_alias and candidate.kind != existing.kind:
                    continue
                if c_lbl == e_lbl:
                    score = 100.0
                elif len(c_lbl) >= 4 and len(e_lbl) >= 4:
                    score = float(fuzz.ratio(c_lbl, e_lbl))
                else:
                    continue

                if score >= self.fuzzy_threshold and (best is None or score > best[0]):
                    best = (score, c_src, e_src, e_lbl)
        return best

    def check(self, ctx: VerifyContext) -> list[VerificationIssue]:
        if len(ctx.entities) < 2:
            return []

        aliases_by_entity: dict[str, list[AliasRecord]] = {}
        for al in ctx.aliases:
            aliases_by_entity.setdefault(al.entity_id, []).append(al)

        issues: list[VerificationIssue] = []
        seen_pairs: set[tuple[str, str]] = set()

        if self.check_all_entities:
            def _canonical_sort_key(e: EntityRecord) -> tuple[int, int, int, int, int, int, str]:
                has_target = 1 if isinstance(e.base_attributes.get("target_name"), str) and e.base_attributes["target_name"].strip() else 0
                alias_count = len(aliases_by_entity.get(e.entity_id, ()))
                attr_count = len(e.base_attributes)
                name_len = len(e.canonical_name.strip())
                first_known_step = (
                    e.prior_step
                    if (e.revision_count > 1 and e.prior_step is not None)
                    else e.valid_from_step
                )
                return (
                    -e.revision_count,
                    first_known_step,
                    -has_target,
                    -alias_count,
                    -attr_count,
                    -name_len,
                    e.entity_id,
                )

            sorted_entities = sorted(ctx.entities, key=_canonical_sort_key)
            pairs_to_check: list[tuple[EntityRecord, EntityRecord]] = []
            for idx, cand in enumerate(sorted_entities):
                for prev in sorted_entities[:idx]:
                    pairs_to_check.append((cand, prev))
        else:
            if not ctx.new_entities:
                return []
            new_ids = {e.entity_id for e in ctx.new_entities}
            prior_entities = [e for e in ctx.entities if e.entity_id not in new_ids]
            pairs_to_check = []
            sorted_new = sorted(ctx.new_entities, key=lambda e: e.entity_id)
            for idx, cand in enumerate(sorted_new):
                for existing in prior_entities:
                    pairs_to_check.append((cand, existing))
                for earlier_new in sorted_new[:idx]:
                    pairs_to_check.append((cand, earlier_new))

        for cand, existing in pairs_to_check:
            pair_key = (
                min(cand.entity_id, existing.entity_id),
                max(cand.entity_id, existing.entity_id),
            )
            if pair_key in seen_pairs:
                continue
            hit = self._compare_pair(
                cand, existing, aliases_by_entity.get(existing.entity_id, ())
            )
            if hit is None:
                continue
            score, c_src, e_src, matched_val = hit
            seen_pairs.add(pair_key)
            issues.append(
                make_issue(
                    code="near_duplicate_entity",
                    rule_name=self.name,
                    severity=self.severity,
                    step=ctx.step,
                    timeline_id=ctx.timeline_id,
                    subject_key=cand.entity_id,
                    entity_ids=[cand.entity_id, existing.entity_id],
                    message=(
                        f"Entity '{cand.entity_id}' ({cand.canonical_name}) collides with existing "
                        f"entity '{existing.entity_id}' ({existing.canonical_name}) via {e_src} "
                        f"(similarity={score:.1f})."
                    ),
                    evidence={
                        "new_entity_id": cand.entity_id,
                        "new_canonical_name": cand.canonical_name,
                        "new_kind": cand.kind,
                        "existing_entity_id": existing.entity_id,
                        "existing_canonical_name": existing.canonical_name,
                        "existing_kind": existing.kind,
                        "candidate_field": c_src,
                        "matched_against": e_src,
                        "matched_value": matched_val,
                        "similarity": round(score, 2),
                    },
                    suggestion=(
                        f"Merge '{cand.entity_id}' into '{existing.entity_id}' via "
                        f"engine.merge_entities('{cand.entity_id}', '{existing.entity_id}') "
                        f"(or register '{cand.canonical_name}' as an AliasRecord on '{existing.entity_id}')."
                    ),
                )
            )

        return issues


class UnexplainedRegisterFlipRule:
    """Flags mutations to hard-filter edge keys (e.g. 'register') lacking causal provenance."""

    name: str = "unexplained_register_flip"
    required_tiers: frozenset[int] = frozenset({2, 3})
    dimension: VerificationDimension = "register_compliance"

    def __init__(
        self,
        *,
        severity: VerificationSeverity = "warning",
        keys: Sequence[str] | None = None,
        skip_step_zero: bool = True,
        check_dangling_episode: bool = True,
    ) -> None:
        self.severity: VerificationSeverity = severity
        self.keys: tuple[str, ...] | None = tuple(keys) if keys is not None else None
        self.skip_step_zero = skip_step_zero
        self.check_dangling_episode = check_dangling_episode

    def check(self, ctx: VerifyContext) -> list[VerificationIssue]:
        if self.skip_step_zero and ctx.step == 0:
            return []

        tracked_keys = self.keys if self.keys is not None else ctx.config.voice.hard_filter_keys
        if not tracked_keys:
            return []

        issues: list[VerificationIssue] = []
        for edge in ctx.mutated_edges:
            if edge.prior_state is None or edge.revision_count <= 1:
                continue
            subject_key = edge_subject_key(
                edge.source_id, edge.target_id, edge.relation_type
            )

            for key in tracked_keys:
                prior_val = edge.prior_state.get(key)
                new_val = edge.state.get(key)
                if prior_val is None or new_val is None:
                    continue
                if str(prior_val).strip().lower() == str(new_val).strip().lower():
                    continue

                has_ep = bool(edge.caused_by_episode_id and edge.caused_by_episode_id.strip())
                has_reason = bool(edge.reason and edge.reason.strip())

                if not has_ep and not has_reason:
                    issues.append(
                        make_issue(
                            code="unexplained_register_flip",
                            rule_name=self.name,
                            severity=self.severity,
                            step=ctx.step,
                            timeline_id=ctx.timeline_id,
                            subject_key=subject_key,
                            entity_ids=[edge.source_id, edge.target_id],
                            message=(
                                f"Edge {edge.source_id} → {edge.target_id} ({edge.relation_type}) "
                                f"flipped '{key}' from '{prior_val}' to '{new_val}' without "
                                "caused_by_episode_id or reason."
                            ),
                            evidence={
                                "key": key,
                                "prior_value": prior_val,
                                "new_value": new_val,
                                "prior_step": edge.prior_step,
                                "caused_by_episode_id": edge.caused_by_episode_id,
                                "reason": edge.reason,
                                "source_id": edge.source_id,
                                "target_id": edge.target_id,
                                "relation_type": edge.relation_type,
                                "current_edge_state": dict(edge.state),
                            },
                            suggestion=(
                                "Attach caused_by_episode_id or a concise reason on the EdgeDelta "
                                "to document why this register shift occurred."
                            ),
                        )
                    )
                elif (
                    self.check_dangling_episode
                    and has_ep
                    and ctx.config.graph.has_tier(6)
                    and edge.caused_by_episode_id not in ctx.all_episode_ids
                ):
                    issues.append(
                        make_issue(
                            code="dangling_causal_episode",
                            rule_name=self.name,
                            severity="error",
                            step=ctx.step,
                            timeline_id=ctx.timeline_id,
                            subject_key=subject_key,
                            entity_ids=[edge.source_id, edge.target_id],
                            message=(
                                f"Edge {edge.source_id} → {edge.target_id} ({edge.relation_type}) "
                                f"flipped '{key}' referencing unknown caused_by_episode_id "
                                f"'{edge.caused_by_episode_id}'."
                            ),
                            evidence={
                                "key": key,
                                "prior_value": prior_val,
                                "new_value": new_val,
                                "caused_by_episode_id": edge.caused_by_episode_id,
                                "source_id": edge.source_id,
                                "target_id": edge.target_id,
                                "relation_type": edge.relation_type,
                                "current_edge_state": dict(edge.state),
                            },
                            suggestion="Ensure caused_by_episode_id matches a committed EpisodeRecord.episode_id.",
                        )
                    )

        return issues


class RegisterVocabularyDriftRule:
    """Detects mixed register vocabularies (e.g. Vi/ti mixed with formal/informal) or invalid values."""

    name: str = "register_vocabulary_drift"
    required_tiers: frozenset[int] = frozenset({2})
    dimension: VerificationDimension = "register_compliance"

    def __init__(
        self,
        *,
        severity: VerificationSeverity = "warning",
        key: str = "register",
        allowed_values: Sequence[str] | None = None,
    ) -> None:
        self.severity: VerificationSeverity = severity
        self.key = key
        self.allowed_values: frozenset[str] | None = (
            frozenset(v.strip().lower() for v in allowed_values if v.strip())
            if allowed_values is not None
            else None
        )

    def check(self, ctx: VerifyContext) -> list[VerificationIssue]:
        issues: list[VerificationIssue] = []

        if self.allowed_values is not None:
            for edge in ctx.edges:
                val = edge.state.get(self.key)
                if val is None or not str(val).strip():
                    continue
                if str(val).strip().lower() not in self.allowed_values:
                    subject_key = edge_subject_key(
                edge.source_id, edge.target_id, edge.relation_type
            )
                    issues.append(
                        make_issue(
                            code="register_vocabulary_drift",
                            rule_name=self.name,
                            severity=self.severity,
                            step=ctx.step,
                            timeline_id=ctx.timeline_id,
                            subject_key=subject_key,
                            entity_ids=[edge.source_id, edge.target_id],
                            message=(
                                f"Edge {edge.source_id} → {edge.target_id} has {self.key}='{val}', "
                                f"which is outside allowed values {sorted(self.allowed_values)}."
                            ),
                            evidence={
                                "key": self.key,
                                "value": val,
                                "allowed_values": sorted(self.allowed_values),
                                "source_id": edge.source_id,
                                "target_id": edge.target_id,
                                "relation_type": edge.relation_type,
                                "current_edge_state": dict(edge.state),
                            },
                            suggestion=f"Normalize '{val}' to one of {sorted(self.allowed_values)}.",
                        )
                    )
            return issues

        tv_seen: set[str] = set()
        generic_seen: set[str] = set()
        for edge in ctx.edges:
            val = edge.state.get(self.key)
            if val is None:
                continue
            low = str(val).strip().lower()
            if low in _TV_REGISTER_TOKENS:
                tv_seen.add(str(val).strip())
            elif low in _GENERIC_REGISTER_TOKENS:
                generic_seen.add(str(val).strip())

        if tv_seen and generic_seen:
            issues.append(
                make_issue(
                    code="register_vocabulary_drift",
                    rule_name=self.name,
                    severity=self.severity,
                    step=ctx.step,
                    timeline_id=ctx.timeline_id,
                    message=(
                        f"Mixed '{self.key}' vocabularies active on timeline '{ctx.timeline_id}': "
                        f"T-V tokens {sorted(tv_seen)} mixed with generic labels {sorted(generic_seen)}."
                    ),
                    evidence={
                        "key": self.key,
                        "tv_values": sorted(tv_seen),
                        "generic_values": sorted(generic_seen),
                    },
                    suggestion=(
                        "Standardize on one register vocabulary (e.g. Vi/ti or formal/informal) "
                        "so VoiceBank hard-filtering stays consistent."
                    ),
                )
            )
        return issues


class VoiceTargetAlignmentRule:
    """Measures draft dialogue alignment with the speaker's active dyadic voice target.

    The rule resolves the focal speaker's active ``facade`` (preferred) or
    ``stance`` edge toward the addressee, asks ``timeline.voice`` to rank the
    relevant voice exemplars, and blends a normalized cosine similarity into the
    ``voice_similarity`` dimension.  It never writes to the timeline.
    """

    name: str = "voice_target_alignment"
    required_tiers: frozenset[int] = frozenset({2, 5})
    dimension: VerificationDimension = "voice_similarity"

    def __init__(
        self,
        *,
        speaker_id: str | None = None,
        addressee_id: str | None = None,
        min_voice_similarity: float = 0.55,
        severity: VerificationSeverity = "warning",
        top_k: int = 5,
        embedder: Embedder | None = None,
    ) -> None:
        if not 0.0 <= float(min_voice_similarity) <= 1.0:
            raise ValueError("min_voice_similarity must be in [0.0, 1.0].")
        self.speaker_id = speaker_id
        self.addressee_id = addressee_id
        self.min_voice_similarity = float(min_voice_similarity)
        self.severity = severity
        self.top_k = max(1, int(top_k))
        self.embedder: Embedder = embedder or OfflineNgramEmbedder()

    @staticmethod
    def _resolve_speaker(ctx: VerifyContext) -> str | None:
        step_context = ctx.step_context
        if step_context is not None and isinstance(step_context.view, POVView):
            if step_context.view.pov_chain:
                return step_context.view.pov_chain[0]
            if step_context.view.pov_entity_ids:
                return step_context.view.pov_entity_ids[0]
        if ctx.author_pov is not None:
            if ctx.author_pov.chain:
                return ctx.author_pov.chain[0]
            if ctx.author_pov.entity_ids:
                return ctx.author_pov.entity_ids[0]
        return None

    def _active_edges(self, ctx: VerifyContext) -> list[DirectedEdgeRecord]:
        if ctx.step_context is not None:
            return [*ctx.step_context.active_edges, *ctx.step_context.background_edges]
        return [*ctx.edges, *ctx.background_edges]

    def _resolve_targets(
        self, ctx: VerifyContext, speaker_id: str
    ) -> list[VoiceTarget]:
        if self.addressee_id:
            constraints: dict[str, str] = {}
            edges = [
                edge
                for edge in self._active_edges(ctx)
                if edge.source_id == speaker_id
                and edge.target_id == self.addressee_id
                and edge.relation_type
                in {
                    ctx.config.graph.facade_relation,
                    "stance",
                }
            ]
            edges.sort(
                key=lambda edge: (
                    0 if edge.relation_type == ctx.config.graph.facade_relation else 1,
                    edge.valid_from_step,
                )
            )
            for edge in edges:
                for key in (
                    *ctx.config.voice.hard_filter_keys,
                    *(k for k, _ in ctx.config.voice.soft_boost_weights),
                ):
                    value = edge.state.get(key)
                    if value is not None and str(value).strip():
                        constraints[key] = str(value)
            return [VoiceTarget(addressee_id=self.addressee_id, constraints=constraints)]

        edges = self._active_edges(ctx)
        if ctx.step_context is not None:
            in_scene_ids = {
                entity.entity_id for entity in ctx.step_context.entities
            } | {mention.entity_id for mention in ctx.step_context.resolved_mentions}
            mentions = ctx.step_context.resolved_mentions
        else:
            in_scene_ids = {entity.entity_id for entity in ctx.entities}
            mentions = list(ctx.resolved_mentions)
        return resolve_speaker_voice_targets(
            real_speaker_id=speaker_id,
            is_masked_speaker=False,
            edges=edges,
            in_scene_ids=in_scene_ids,
            resolved_mentions=mentions,
            text=ctx.target_text,
            graph=ctx.config.graph,
            voice=ctx.config.voice,
        )

    def _score(
        self, ctx: VerifyContext
    ) -> tuple[float, str, str, str] | None:
        timeline = ctx.timeline
        if timeline is None or not ctx.target_text.strip():
            return None
        if not timeline.policy.graph.has_tier(5) or not timeline.policy.graph.has_tier(2):
            return None
        speaker_id = self.speaker_id or self._resolve_speaker(ctx)
        if not speaker_id:
            return None
        targets = self._resolve_targets(ctx, speaker_id)
        if not targets:
            return None
        addressee_id = targets[0].addressee_id
        if not addressee_id:
            return None

        cutoff_step = (
            max(0, ctx.step) if ctx.step_context is None else max(0, ctx.step - 1)
        )
        exemplars = timeline.voice.rank_for_targets(
            speaker_id,
            targets,
            at_step=cutoff_step,
            query_text=ctx.target_text,
            top_k=self.top_k,
        )
        if not exemplars:
            return None
        top = exemplars[0]
        query_vec = self.embedder.embed_text(ctx.target_text)
        query_norm = float(np.linalg.norm(query_vec))
        if query_norm <= 1e-6:
            return None
        # The retrieved exemplar text is re-embedded by the same normalized
        # embedder, giving a bounded [0.0, 1.0] alignment score.
        similarity = cosine_similarity(
            self.embedder, query_vec, query_norm, b"", top.text
        )
        similarity = max(0.0, min(1.0, float(similarity)))
        exemplar_ref = top.exemplar_id or top.text[:60]
        return similarity, speaker_id, addressee_id, exemplar_ref

    def continuous_scores(self, ctx: VerifyContext) -> dict[str, float]:
        result = self._score(ctx)
        if result is None:
            return {}
        return {"voice_similarity": result[0]}

    def check(self, ctx: VerifyContext) -> Sequence[VerificationIssue]:
        result = self._score(ctx)
        if result is None:
            return []
        similarity, speaker_id, addressee_id, exemplar_ref = result
        if similarity >= self.min_voice_similarity:
            return []
        pair = f"{speaker_id}:{addressee_id}"
        return [
            make_issue(
                code="voice_target_alignment",
                rule_name=self.name,
                severity=self.severity,
                step=ctx.step,
                timeline_id=ctx.timeline_id,
                message=(
                    f"Draft dialogue from {speaker_id} toward {addressee_id} has low "
                    f"voice similarity ({similarity:.2f} < {self.min_voice_similarity:.2f}) "
                    f"against exemplar {exemplar_ref}."
                ),
                subject_key=pair,
                entity_ids=[speaker_id, addressee_id],
                evidence={
                    "speaker_id": speaker_id,
                    "addressee_id": addressee_id,
                    "voice_similarity": round(similarity, 4),
                    "min_voice_similarity": self.min_voice_similarity,
                    "exemplar": exemplar_ref,
                },
                suggestion=(
                    f"Revise the line to match {speaker_id}'s established voice "
                    f"toward {addressee_id} (facade/stance register and cadence)."
                ),
            )
        ]


__all__ = [
    "NearDuplicateEntityRule",
    "RegisterVocabularyDriftRule",
    "UnexplainedRegisterFlipRule",
    "VoiceTargetAlignmentRule",
]
