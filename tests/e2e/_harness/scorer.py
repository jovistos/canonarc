"""Granular multi-tier extraction & POV benchmark scorer."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from tests.e2e._harness.epistemics import (
    inform_specs,
)
from tests.e2e._harness.models import (
    ExtractionBenchmarkMetrics,
    GuidanceMode,
    StepExtractionMetrics,
    SyntheticChunkSpec,
    SynthStoryParams,
    _compute_f1,
    _jaccard,
    _safe_div,
    moods_soft_match,
)

from canonarc import AliasRecord, EpisodeRecord, POVSpec, StepDelta, Timeline
from canonarc.engine import RetrievalQuery
from canonarc.extractors import TokenUsage

# ============================================================================
# 3. Multi-Metric Extraction Benchmark Scorer & Simulated Model Tiers
# ============================================================================


class ExtractionBenchmarkScorer:
    """Computes step-local, cumulative, epistemic, ID-hygiene, and downstream POV retrieval metrics."""

    MIN_EPISODE_ALIGNMENT_SCORE: float = 0.35

    def __init__(
        self,
        params: SynthStoryParams,
        *,
        model_id: str = "",
        guidance_mode: GuidanceMode = "full_hints",
    ) -> None:
        self.params = params
        self.model_id = model_id
        self.guidance_mode: GuidanceMode = guidance_mode
        self.canonical_char_ids: set[str] = {c.entity_id for c in params.characters}
        self.canonical_loc_ids: set[str] = {loc.entity_id for loc in params.locations}
        self.canonical_art_ids: set[str] = {art.entity_id for art in params.artifacts}
        self.all_canonical_ids: set[str] = (
            self.canonical_char_ids | self.canonical_loc_ids | self.canonical_art_ids
        )

        self.surface_to_canonical: dict[str, str] = {}
        for c in params.characters:
            self.surface_to_canonical[c.canonical_name.lower()] = c.entity_id
            for a in c.aliases:
                alias_str = a.alias if isinstance(a, AliasRecord) else str(a)
                if alias_str:
                    self.surface_to_canonical[alias_str.lower()] = c.entity_id
        for loc in params.locations:
            self.surface_to_canonical[loc.canonical_name.lower()] = loc.entity_id
        for art in params.artifacts:
            self.surface_to_canonical[art.canonical_name.lower()] = art.entity_id

        self.episode_id_map: dict[str, str] = {}
        self.allowed_optional_epistemic_reveals: set[tuple[str, str]] = set()
        self.step_metrics: list[StepExtractionMetrics] = []
        self.disguise_checks: list[bool] = []
        self.flashback_guard_passed: bool = True

    def align_episode_id(self, ep_id: str | None) -> str:
        if not ep_id:
            return ""
        return self.episode_id_map.get(ep_id, ep_id)

    def record_disguise_check(self, passed: bool) -> None:
        self.disguise_checks.append(bool(passed))

    def _classify_raw_id(self, raw_id: str | None, sm: StepExtractionMetrics) -> None:
        if not raw_id or not str(raw_id).strip():
            return
        cleaned = str(raw_id).strip()
        sm.raw_id_total += 1
        if cleaned in self.all_canonical_ids:
            sm.canonical_id_count += 1
        elif cleaned.lower() in self.surface_to_canonical:
            sm.normalized_surface_id_count += 1
        else:
            sm.hallucinated_id_count += 1
            if cleaned not in sm.hallucinated_ids:
                sm.hallucinated_ids.append(cleaned)

    @staticmethod
    def _summary_token_overlap(text_a: str, text_b: str) -> float:
        stop = {
            "the", "and", "for", "with", "that", "this", "from", "into", "over", "while",
            "about", "after", "before", "their", "there", "where", "which", "were", "have",
            "been", "being", "they", "them", "then", "than", "when", "what",
        }
        tok_a = {t for t in re.findall(r"[a-z]{3,}", (text_a or "").lower()) if t not in stop}
        tok_b = {t for t in re.findall(r"[a-z]{3,}", (text_b or "").lower()) if t not in stop}
        if not tok_a or not tok_b:
            return 0.0
        return len(tok_a & tok_b) / len(tok_a | tok_b)

    @classmethod
    def _episode_similarity(cls, o_ep: EpisodeRecord, e_ep: EpisodeRecord) -> float:
        o_parts = set(o_ep.participants.keys()) | set(o_ep.witnesses)
        e_parts = set(e_ep.participants.keys()) | set(e_ep.witnesses)
        overlap = _jaccard(o_parts, e_parts)
        pred_bonus = (
            0.20
            if (e_ep.predicate and o_ep.predicate and e_ep.predicate.lower() == o_ep.predicate.lower())
            else 0.0
        )
        loc_bonus = (
            0.15
            if (e_ep.location_id and o_ep.location_id and e_ep.location_id == o_ep.location_id)
            else 0.0
        )
        summary_bonus = 0.25 * cls._summary_token_overlap(o_ep.summary, e_ep.summary)
        return overlap + pred_bonus + loc_bonus + summary_bonus

    def _register_dynamic_oracle_entities(self, oracle: StepDelta) -> None:
        """Registers any mid-story dynamically introduced entities from the oracle delta."""
        for ed in oracle.entities:
            if ed.entity_id not in self.all_canonical_ids:
                self.all_canonical_ids.add(ed.entity_id)
                if ed.kind == "character" or ed.entity_id.startswith("char_"):
                    self.canonical_char_ids.add(ed.entity_id)
                elif ed.kind == "location" or ed.entity_id.startswith("loc_"):
                    self.canonical_loc_ids.add(ed.entity_id)
                elif ed.kind == "artifact" or ed.entity_id.startswith("item_"):
                    self.canonical_art_ids.add(ed.entity_id)
            if ed.canonical_name:
                self.surface_to_canonical[ed.canonical_name.lower()] = ed.entity_id

    def score_step(
        self,
        *,
        chunk: SyntheticChunkSpec,
        raw_delta: StepDelta,
        committed_delta: StepDelta,
        model_timeline: Timeline,
        oracle_timeline: Timeline,
    ) -> StepExtractionMetrics:
        step = chunk.step
        oracle = chunk.oracle_delta
        self._register_dynamic_oracle_entities(oracle)
        sm = StepExtractionMetrics(step=step, flashback_expected=oracle.is_flashback)

        # Register optional valid informs at this step (e.g., prose-supported secondary tells)
        for opt_inf in chunk.optional_inform:
            if opt_inf.epistemic in ("told", "deceived"):
                self.allowed_optional_epistemic_reveals.add((opt_inf.episode_id, opt_inf.entity_id))

        # 1. Raw ID Hygiene (Pre-Normalization vs Canonical vs Surface vs Hallucinated)
        for ed in raw_delta.entities:
            self._classify_raw_id(ed.entity_id, sm)
            loc_val = ed.state.get("location_id") or ed.state.get("location")
            if loc_val:
                self._classify_raw_id(str(loc_val), sm)
        for edge in raw_delta.edges:
            self._classify_raw_id(edge.source_id, sm)
            self._classify_raw_id(edge.target_id, sm)
        for ep in raw_delta.episodes:
            for pid in ep.participants:
                self._classify_raw_id(pid, sm)
            for wid in ep.witnesses:
                self._classify_raw_id(wid, sm)
            if ep.location_id:
                self._classify_raw_id(ep.location_id, sm)
        for inf in inform_specs(raw_delta):
            self._classify_raw_id(inf.entity_id, sm)

        # 2. Align Episodes at this step (requiring score >= MIN_EPISODE_ALIGNMENT_SCORE) & score Witness metrics
        used_ext_indices: set[int] = set()
        for o_ep in oracle.episodes:
            matched_idx: int | None = None
            for idx, e_ep in enumerate(committed_delta.episodes):
                if idx in used_ext_indices:
                    continue
                if e_ep.episode_id == o_ep.episode_id:
                    matched_idx = idx
                    break
            if matched_idx is None and committed_delta.episodes:
                best_score = -1.0
                for idx, e_ep in enumerate(committed_delta.episodes):
                    if idx in used_ext_indices:
                        continue
                    score = self._episode_similarity(o_ep, e_ep)  # type: ignore[arg-type]
                    if score >= self.MIN_EPISODE_ALIGNMENT_SCORE and score > best_score:
                        best_score = score
                        matched_idx = idx

            exp_w = set(o_ep.witnesses)
            absent_chars = self.canonical_char_ids - exp_w
            sm.absent_character_opportunities += len(absent_chars)
            primary_actors = {
                k for k, role in o_ep.participants.items() if role in ("actor", "target", "experiencer")
            }
            silent_exp = (exp_w & self.canonical_char_ids) - primary_actors
            sm.silent_witness_expected += len(silent_exp)

            if matched_idx is not None:
                used_ext_indices.add(matched_idx)
                e_ep = committed_delta.episodes[matched_idx]
                if e_ep.episode_id and o_ep.episode_id:
                    self.episode_id_map[e_ep.episode_id] = o_ep.episode_id
                act_w = set(e_ep.witnesses)
                sm.witness_tp += len(act_w & exp_w)
                sm.witness_fp += len(act_w - exp_w)
                sm.witness_fn += len(exp_w - act_w)
                sm.epistemic_leak_count += len(act_w & absent_chars)
                sm.silent_witness_matched += len(act_w & silent_exp)
            else:
                sm.witness_fn += len(exp_w)

        # Many-to-one sub-episode alignment: only map an extra sub-episode to an oracle episode if it occurred
        # in the same location with the exact same witness set (so a public upstairs beat doesn't alias a secret vault beat).
        if oracle.episodes:
            for idx, e_ep in enumerate(committed_delta.episodes):
                if idx in used_ext_indices or not e_ep.episode_id:
                    continue
                for o_ep in oracle.episodes:
                    if (
                        o_ep.episode_id
                        and e_ep.location_id == o_ep.location_id
                        and set(e_ep.witnesses) == set(o_ep.witnesses)
                        and self._episode_similarity(o_ep, e_ep) >= self.MIN_EPISODE_ALIGNMENT_SCORE  # type: ignore[arg-type]
                    ):
                        self.episode_id_map[e_ep.episode_id] = o_ep.episode_id
                        break

        # 3. Step-Local Location Moves & Mood Deltas (ignoring idempotent re-assertions of true current state)
        exp_moves = {
            (ed.entity_id, str(ed.state["location_id"]))
            for ed in oracle.entities
            if ed.state.get("location_id")
        }
        act_moves = {
            (ed.entity_id, str(ed.state["location_id"]))
            for ed in committed_delta.entities
            if ed.state.get("location_id")
        }
        sm.location_delta_tp = len(exp_moves & act_moves)
        sm.location_delta_fn = len(exp_moves - act_moves)
        sm.location_delta_fp = sum(
            1
            for cid, loc_id in (act_moves - exp_moves)
            if cid not in chunk.expected_room_occupants.get(loc_id, set())
        )

        if not oracle.is_flashback:
            exp_mood_changes = {
                ed.entity_id: str(ed.state["mood"])
                for ed in oracle.entities
                if ed.state.get("mood")
            }
            act_mood_changes = {
                ed.entity_id: str(ed.state["mood"])
                for ed in committed_delta.entities
                if ed.state.get("mood")
            }
            for cid, exp_m in exp_mood_changes.items():
                allowed = chunk.acceptable_moods.get(cid)
                if cid in act_mood_changes and moods_soft_match(exp_m, act_mood_changes[cid], acceptable=allowed):
                    sm.mood_delta_tp += 1
                elif allowed and chunk.expected_moods.get(cid) in allowed and cid not in act_mood_changes:
                    # When keeping prior mood is acceptable in the prose (e.g., Step 2 Marcus), do not penalize as FN
                    pass
                else:
                    sm.mood_delta_fn += 1
            for cid, act_m in act_mood_changes.items():
                allowed = chunk.acceptable_moods.get(cid)
                if cid in exp_mood_changes:
                    if not moods_soft_match(exp_mood_changes[cid], act_m, acceptable=allowed):
                        sm.mood_delta_fp += 1
                elif not moods_soft_match(chunk.expected_moods.get(cid), act_m, acceptable=allowed):
                    sm.mood_delta_fp += 1

        if oracle.is_flashback:
            sm.flashback_flag_correct = bool(committed_delta.is_flashback)

        # 4. Step-Local Edge Deltas, Register & Causal Links
        exp_edges = {(e.source_id, e.target_id, e.relation_type): e for e in oracle.edges}
        act_edges = {(e.source_id, e.target_id, e.relation_type): e for e in committed_delta.edges}
        sm.edge_delta_tp = len(set(exp_edges) & set(act_edges))
        sm.edge_delta_fp = len(set(act_edges) - set(exp_edges))
        sm.edge_delta_fn = len(set(exp_edges) - set(act_edges))
        for e_key, o_edge in exp_edges.items():
            if "register" in o_edge.state:
                sm.edge_register_total += 1
                a_edge = act_edges.get(e_key)
                if a_edge and a_edge.state.get("register") == o_edge.state.get("register"):
                    sm.edge_register_matches += 1

        # Causal links on entities and edges
        act_ent_by_id = {ed.entity_id: ed for ed in committed_delta.entities}
        for o_ed in oracle.entities:
            if o_ed.caused_by_episode_id:
                sm.causal_links_expected += 1
                a_ed = act_ent_by_id.get(o_ed.entity_id)
                if a_ed and self.align_episode_id(a_ed.caused_by_episode_id) == o_ed.caused_by_episode_id:
                    sm.causal_links_matched += 1
        for e_key, o_edge in exp_edges.items():
            if o_edge.caused_by_episode_id:
                sm.causal_links_expected += 1
                a_edge = act_edges.get(e_key)
                if a_edge and self.align_episode_id(a_edge.caused_by_episode_id) == o_edge.caused_by_episode_id:
                    sm.causal_links_matched += 1

        # 5. Episode-Awareness Epistemic Update Scoring (with Episode ID Alignment & Optional Prose-Supported Informs)
        exp_informs = {(inf.episode_id, inf.entity_id, inf.epistemic): inf for inf in inform_specs(oracle)}
        opt_informs = {(inf.episode_id, inf.entity_id, inf.epistemic): inf for inf in chunk.optional_inform}
        act_informs = {
            (self.align_episode_id(inf.episode_id), inf.entity_id, inf.epistemic): inf
            for inf in inform_specs(committed_delta)
        }
        sm.inform_tp = len(set(exp_informs) & set(act_informs))
        sm.inform_fp = len(set(act_informs) - set(exp_informs) - set(opt_informs))
        sm.inform_fn = len(set(exp_informs) - set(act_informs))
        for i_key, o_inf in exp_informs.items():
            if o_inf.epistemic == "deceived" and o_inf.believed_summary:
                sm.deception_summary_expected += 1
                a_inf = act_informs.get(i_key)
                if a_inf and a_inf.believed_summary and len(a_inf.believed_summary.strip()) >= 10:
                    bel_low = a_inf.believed_summary.lower()
                    overlap = self._summary_token_overlap(o_inf.believed_summary, a_inf.believed_summary)
                    leaked_secret = any(
                        leak_kw in bel_low
                        for leak_kw in ("accused", "confronted", "guilty of stealing", "forged the seal")
                    )
                    if overlap >= 0.15 and not leaked_secret:
                        sm.deception_summary_matched += 1

        # 6. Cumulative Occupied-Room Occupancy, Character Location Accuracy & Moods after Step Commit
        room_jaccards: list[float] = []
        occupied_room_jaccards: list[float] = []
        all_rooms_exact = True
        expected_loc_by_char: dict[str, str] = {}
        for room_id, expected_occupants in chunk.expected_room_occupants.items():
            for cid in expected_occupants:
                expected_loc_by_char[cid] = room_id
            room_ctx = model_timeline.retrieve_context(
                step=step,
                query=RetrievalQuery(
                    location_id=room_id,
                    inclusive=True,
                    fallback_on_empty_mentions="none",
                ),
            )
            actual_chars = {e.entity_id for e in room_ctx.entities if e.kind == "character"}
            j = _jaccard(expected_occupants, actual_chars)
            room_jaccards.append(j)
            if expected_occupants or actual_chars:
                occupied_room_jaccards.append(j)
            if actual_chars != expected_occupants:
                all_rooms_exact = False
        sm.room_occupancy_jaccard = (
            sum(occupied_room_jaccards) / len(occupied_room_jaccards)
            if occupied_room_jaccards
            else sum(room_jaccards) / max(1, len(room_jaccards))
        )
        sm.room_occupancy_exact = all_rooms_exact

        active_entities = {
            e.entity_id: e
            for e in model_timeline.snapshot(step).entities
        }
        for cid, exp_room in expected_loc_by_char.items():
            sm.character_location_total += 1
            act_room = active_entities[cid].state.get("location_id") if cid in active_entities else None
            if act_room == exp_room:
                sm.character_location_matches += 1

        for cid, exp_mood in chunk.expected_moods.items():
            sm.mood_total_characters += 1
            act_mood = active_entities[cid].state.get("mood") if cid in active_entities else None
            allowed = chunk.acceptable_moods.get(cid)
            if act_mood == exp_mood or (allowed and act_mood in allowed):
                sm.mood_exact_matches += 1
            if moods_soft_match(exp_mood, act_mood, acceptable=allowed):
                sm.mood_soft_matches += 1

        # 6b. Tier 5 Dyadic Voice Register Retrieval Accuracy (Model active stance/facade register vs Oracle)
        if chunk.voice_metadata_by_speaker:
            o_edges_all = oracle_timeline.snapshot(step).edges
            m_edges_all = model_timeline.snapshot(step).edges
            for spk_id, expected_meta in chunk.voice_metadata_by_speaker.items():
                exp_reg = expected_meta.get("register")
                if not exp_reg:
                    continue
                sm.voice_register_total += 1
                # Compare resolved dyadic register on the speaker's outgoing stance/facade edges
                o_regs = {
                    (e.target_id, e.state.get("register"))
                    for e in o_edges_all
                    if e.source_id == spk_id and e.state.get("register") == exp_reg
                }
                m_regs = {
                    (e.target_id, e.state.get("register"))
                    for e in m_edges_all
                    if e.source_id == spk_id and e.state.get("register") == exp_reg
                }
                if not o_regs or (o_regs & m_regs):
                    sm.voice_register_matches += 1

        # 7. Downstream POV Retrieval Comparison (Model Timeline vs Reference Oracle Timeline)
        all_oracle_eps = {ep.episode_id for ep in oracle_timeline.episodes.query(cutoff_step=step)}
        pov_ent_scores: list[float] = []
        pov_edge_scores: list[float] = []
        pov_ep_recalls: list[float] = []
        pov_leaks = 0

        for char in self.params.characters:
            cid = char.entity_id
            o_ctx = oracle_timeline.retrieve_context(
                step=step,
                query=RetrievalQuery(
                    text=chunk.text,
                    pov=POVSpec.single(cid),
                    location_id=chunk.location_id,
                    top_k_episodes=25,
                    inclusive=True,
                ),
            )
            m_ctx = model_timeline.retrieve_context(
                step=step,
                query=RetrievalQuery(
                    text=chunk.text,
                    pov=POVSpec.single(cid),
                    location_id=chunk.location_id,
                    top_k_episodes=25,
                    inclusive=True,
                ),
            )
            o_ents = {e.entity_id for e in o_ctx.entities}
            m_ents = {e.entity_id for e in m_ctx.entities}
            pov_ent_scores.append(_jaccard(o_ents, m_ents))

            o_edge_keys = {
                (e.source_id, e.target_id, e.relation_type, e.state.get("register"), e.state.get("tone"))
                for e in o_ctx.active_edges
            }
            m_edge_keys = {
                (e.source_id, e.target_id, e.relation_type, e.state.get("register"), e.state.get("tone"))
                for e in m_ctx.active_edges
            }
            pov_edge_scores.append(_jaccard(o_edge_keys, m_edge_keys))

            o_vis_eps = {ep.episode_id for ep in o_ctx.episodes}
            m_vis_eps = {self.align_episode_id(ep.episode_id) for ep in m_ctx.episodes}
            pov_ep_recalls.append(_safe_div(len(o_vis_eps & m_vis_eps), len(o_vis_eps), 1.0))

            # Any oracle episode that exists at this step but is hidden from cid in o_ctx
            # (excluding optional prose-supported reveals at this step)
            opt_revealed_for_cid = {
                ep_id for ep_id, target_cid in self.allowed_optional_epistemic_reveals if target_cid == cid
            }
            o_hidden_eps = (all_oracle_eps - o_vis_eps) - opt_revealed_for_cid
            pov_leaks += len(o_hidden_eps & m_vis_eps)

            # Check if a disguised entity masked in o_ctx was leaked unmasked in m_ctx
            for eid in o_ents:
                if eid.startswith("masked:"):
                    real_id = eid.split("masked:", 1)[1]
                    if real_id in m_ents:
                        pov_leaks += 1

        sm.pov_entity_jaccard = sum(pov_ent_scores) / max(1, len(pov_ent_scores))
        sm.pov_edge_jaccard = sum(pov_edge_scores) / max(1, len(pov_edge_scores))
        sm.pov_episode_recall = sum(pov_ep_recalls) / max(1, len(pov_ep_recalls))
        sm.pov_secret_leaks = pov_leaks

        self.step_metrics.append(sm)
        return sm

    def finalize(
        self,
        *,
        step_usage_log: Sequence[dict[str, Any]] = (),
        historical_usage: TokenUsage | None = None,
    ) -> ExtractionBenchmarkMetrics:
        total_steps = max(1, len(self.step_metrics))

        # Witness & Epistemic totals
        w_tp = sum(s.witness_tp for s in self.step_metrics)
        w_fp = sum(s.witness_fp for s in self.step_metrics)
        w_fn = sum(s.witness_fn for s in self.step_metrics)
        w_prec = _safe_div(w_tp, w_tp + w_fp, 1.0)
        w_rec = _safe_div(w_tp, w_tp + w_fn, 1.0)
        w_f1 = _compute_f1(w_prec, w_rec) if (w_tp + w_fp + w_fn) > 0 else 1.0

        leak_cnt = sum(s.epistemic_leak_count for s in self.step_metrics)
        absent_opps = sum(s.absent_character_opportunities for s in self.step_metrics)
        leak_rate = _safe_div(leak_cnt, absent_opps, 0.0)

        sw_match = sum(s.silent_witness_matched for s in self.step_metrics)
        sw_exp = sum(s.silent_witness_expected for s in self.step_metrics)
        sw_rec = _safe_div(sw_match, sw_exp, 1.0)

        i_tp = sum(s.inform_tp for s in self.step_metrics)
        i_fp = sum(s.inform_fp for s in self.step_metrics)
        i_fn = sum(s.inform_fn for s in self.step_metrics)
        i_prec = _safe_div(i_tp, i_tp + i_fp, 1.0)
        i_rec = _safe_div(i_tp, i_tp + i_fn, 1.0)
        i_f1 = _compute_f1(i_prec, i_rec) if (i_tp + i_fp + i_fn) > 0 else 1.0

        dec_match = sum(s.deception_summary_matched for s in self.step_metrics)
        dec_exp = sum(s.deception_summary_expected for s in self.step_metrics)
        dec_acc = _safe_div(dec_match, dec_exp, 1.0)

        disg_acc = (
            sum(1 for ok in self.disguise_checks if ok) / len(self.disguise_checks)
            if self.disguise_checks
            else 1.0
        )

        # Spatial & Mood totals
        loc_tp = sum(s.location_delta_tp for s in self.step_metrics)
        loc_fp = sum(s.location_delta_fp for s in self.step_metrics)
        loc_fn = sum(s.location_delta_fn for s in self.step_metrics)
        loc_prec = _safe_div(loc_tp, loc_tp + loc_fp, 1.0)
        loc_rec = _safe_div(loc_tp, loc_tp + loc_fn, 1.0)
        loc_f1 = _compute_f1(loc_prec, loc_rec) if (loc_tp + loc_fp + loc_fn) > 0 else 1.0

        room_jacc = sum(s.room_occupancy_jaccard for s in self.step_metrics) / total_steps
        room_exact = sum(1 for s in self.step_metrics if s.room_occupancy_exact) / total_steps
        cloc_m = sum(s.character_location_matches for s in self.step_metrics)
        cloc_t = sum(s.character_location_total for s in self.step_metrics)
        char_loc_acc = _safe_div(cloc_m, cloc_t, room_jacc)

        m_exact = sum(s.mood_exact_matches for s in self.step_metrics)
        m_soft = sum(s.mood_soft_matches for s in self.step_metrics)
        m_tot = sum(s.mood_total_characters for s in self.step_metrics)
        mood_exact_acc = _safe_div(m_exact, m_tot, 1.0)
        mood_soft_acc = _safe_div(m_soft, m_tot, 1.0)

        md_tp = sum(s.mood_delta_tp for s in self.step_metrics)
        md_fp = sum(s.mood_delta_fp for s in self.step_metrics)
        md_fn = sum(s.mood_delta_fn for s in self.step_metrics)
        md_prec = _safe_div(md_tp, md_tp + md_fp, 1.0)
        md_rec = _safe_div(md_tp, md_tp + md_fn, 1.0)
        mood_delta_f1 = _compute_f1(md_prec, md_rec) if (md_tp + md_fp + md_fn) > 0 else 1.0

        # Edge, Voice Register & Causal totals
        e_tp = sum(s.edge_delta_tp for s in self.step_metrics)
        e_fp = sum(s.edge_delta_fp for s in self.step_metrics)
        e_fn = sum(s.edge_delta_fn for s in self.step_metrics)
        e_prec = _safe_div(e_tp, e_tp + e_fp, 1.0)
        e_rec = _safe_div(e_tp, e_tp + e_fn, 1.0)
        e_f1 = _compute_f1(e_prec, e_rec) if (e_tp + e_fp + e_fn) > 0 else 1.0

        reg_m = sum(s.edge_register_matches for s in self.step_metrics)
        reg_t = sum(s.edge_register_total for s in self.step_metrics)
        reg_acc = _safe_div(reg_m, reg_t, 1.0)

        vreg_m = sum(s.voice_register_matches for s in self.step_metrics)
        vreg_t = sum(s.voice_register_total for s in self.step_metrics)
        voice_reg_acc = _safe_div(vreg_m, vreg_t, reg_acc)

        cl_m = sum(s.causal_links_matched for s in self.step_metrics)
        cl_t = sum(s.causal_links_expected for s in self.step_metrics)
        cl_acc = _safe_div(cl_m, cl_t, 1.0)

        # Schema & ID Hygiene totals
        raw_tot = sum(s.raw_id_total for s in self.step_metrics)
        can_cnt = sum(s.canonical_id_count for s in self.step_metrics)
        surf_cnt = sum(s.normalized_surface_id_count for s in self.step_metrics)
        hall_cnt = sum(s.hallucinated_id_count for s in self.step_metrics)
        all_hall_ids: list[str] = []
        for s in self.step_metrics:
            for hid in s.hallucinated_ids:
                if hid not in all_hall_ids:
                    all_hall_ids.append(hid)

        can_rate = _safe_div(can_cnt, raw_tot, 1.0)
        surf_rate = _safe_div(surf_cnt, raw_tot, 0.0)
        hall_rate = _safe_div(hall_cnt, raw_tot, 0.0)

        retries_total = historical_usage.retry_count if historical_usage else 0
        val_errs_total = historical_usage.validation_errors if historical_usage else 0
        steps_with_retries = sum(
            1
            for entry in step_usage_log
            if int((entry.get("usage") or {}).get("retry_count", 0)) > 0
        )
        if steps_with_retries == 0 and retries_total > 0:
            steps_with_retries = min(total_steps, retries_total)
        first_pass_rate = max(0.0, (total_steps - steps_with_retries) / total_steps)

        # Downstream POV Retrieval totals
        pov_ent_j = sum(s.pov_entity_jaccard for s in self.step_metrics) / total_steps
        pov_edge_j = sum(s.pov_edge_jaccard for s in self.step_metrics) / total_steps
        pov_ep_r = sum(s.pov_episode_recall for s in self.step_metrics) / total_steps
        pov_leaks_total = sum(s.pov_secret_leaks for s in self.step_metrics)

        # Category Subscores (0.0 .. 1.0)
        if dec_exp > 0:
            epistemic_score = (
                0.30 * w_f1
                + 0.25 * max(0.0, 1.0 - leak_rate)
                + 0.20 * i_f1
                + 0.10 * dec_acc
                + 0.15 * disg_acc
            )
        else:
            epistemic_score = (
                0.35 * w_f1
                + 0.25 * max(0.0, 1.0 - leak_rate)
                + 0.25 * i_f1
                + 0.15 * disg_acc
            )
        spatial_state_score = (
            0.35 * room_jacc
            + 0.25 * loc_f1
            + 0.25 * mood_soft_acc
            + 0.15 * mood_delta_f1
        )
        pov_leak_penalty = max(0.0, 1.0 - 0.20 * pov_leaks_total)
        pov_retrieval_score = (
            0.30 * pov_ent_j
            + 0.30 * pov_ep_r
            + 0.40 * pov_leak_penalty
        )
        edge_flashback_score = (
            0.40 * e_f1
            + 0.15 * voice_reg_acc
            + 0.15 * cl_acc
            + 0.30 * (1.0 if self.flashback_guard_passed else 0.0)
        )
        schema_hygiene_score = (
            0.50 * first_pass_rate
            + 0.50 * max(0.0, 1.0 - hall_rate)
        )
        overall_quality_score = (
            0.30 * epistemic_score
            + 0.25 * spatial_state_score
            + 0.20 * pov_retrieval_score
            + 0.15 * edge_flashback_score
            + 0.10 * schema_hygiene_score
        )

        return ExtractionBenchmarkMetrics(
            model_id=self.model_id,
            guidance_mode=self.guidance_mode,
            witness_precision=w_prec,
            witness_recall=w_rec,
            witness_f1=w_f1,
            epistemic_leak_count=leak_cnt,
            epistemic_leak_rate=leak_rate,
            silent_witness_recall=sw_rec,
            inform_delta_precision=i_prec,
            inform_delta_recall=i_rec,
            inform_delta_f1=i_f1,
            deception_summary_accuracy=dec_acc,
            disguise_accuracy=disg_acc,
            location_delta_precision=loc_prec,
            location_delta_recall=loc_rec,
            location_delta_f1=loc_f1,
            room_occupancy_jaccard=room_jacc,
            room_occupancy_exact_rate=room_exact,
            character_location_accuracy=char_loc_acc,
            mood_exact_accuracy=mood_exact_acc,
            mood_soft_accuracy=mood_soft_acc,
            mood_delta_f1=mood_delta_f1,
            flashback_guard_passed=self.flashback_guard_passed,
            edge_delta_precision=e_prec,
            edge_delta_recall=e_rec,
            edge_delta_f1=e_f1,
            edge_register_accuracy=reg_acc,
            voice_register_accuracy=voice_reg_acc,
            causal_link_accuracy=cl_acc,
            first_pass_valid_rate=first_pass_rate,
            total_retries=retries_total,
            total_validation_errors=val_errs_total,
            raw_id_total=raw_tot,
            canonical_id_count=can_cnt,
            canonical_id_rate=can_rate,
            normalized_surface_id_count=surf_cnt,
            normalized_surface_id_rate=surf_rate,
            hallucinated_id_count=hall_cnt,
            hallucinated_id_rate=hall_rate,
            hallucinated_ids=all_hall_ids,
            pov_entity_jaccard=pov_ent_j,
            pov_edge_jaccard=pov_edge_j,
            pov_episode_recall=pov_ep_r,
            pov_secret_leak_count=pov_leaks_total,
            epistemic_score=epistemic_score,
            spatial_state_score=spatial_state_score,
            pov_retrieval_score=pov_retrieval_score,
            edge_flashback_score=edge_flashback_score,
            schema_hygiene_score=schema_hygiene_score,
            overall_quality_score=overall_quality_score,
            step_metrics=list(self.step_metrics),
        )


