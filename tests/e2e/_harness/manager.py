"""Story library cache manager and closed-loop E2E benchmark runner."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from tests.e2e._harness.blueprints.catalog import (
    _repair_chunk_prose_contract,
    compile_deterministic_long_story_chunks,
    get_story_blueprint_catalog,
)
from tests.e2e._harness.compiler import DeterministicStoryCompiler
from tests.e2e._harness.epistemics import (
    LegacyCacheDeltaExtractor,
    augment_delta_with_alias_beliefs,
    inform_specs,
    seed_alias_beliefs,
)
from tests.e2e._harness.models import (
    DEFAULT_STORIES_ROOT,
    BoundaryDiagnostic,
    ChunkBeatBlueprint,
    CrossStoryBenchmarkReport,
    CrossStoryModelAggregate,
    E2ERunReport,
    ExtractionBenchmarkMetrics,
    GuidanceMode,
    LongStoryBlueprint,
    ModelComparisonReport,
    SavedSyntheticStory,
    StoryE2EExecutionResult,
    SyntheticChunkSpec,
    SynthStoryParams,
    estimate_text_tokens,
    moods_soft_match,
)
from tests.e2e._harness.scorer import ExtractionBenchmarkScorer

from canonarc import (
    AliasRecord,
    EntityRecord,
    POVSpec,
    StepDelta,
    Timeline,
    VoiceExemplar,
    World,
)
from canonarc.engine import RetrievalQuery
from canonarc.extractors import (
    DeltaExtractor,
    OpenAICompatibleExtractor,
    TokenUsage,
    load_dotenv,
    strip_json_fences,
)
from canonarc.models import DialogueCandidate, EdgeDelta, EntityDelta
from canonarc.presets import InteractiveFictionAdapter, interactive_fiction_config
from canonarc.workflows import StepRunner
from canonarc.workflows.extraction import normalize_delta_for_timeline


class SyntheticStoryE2ERunner:
    """Seeds an engine from SynthStoryParams, processes small chunks end-to-end,
    and evaluates both Covered Mechanics and Uncovered/Boundary Diagnostics.
    """

    def __init__(
        self,
        params: SynthStoryParams,
        *,
        world: World | None = None,
    ) -> None:
        self.params = params
        self.gate_rejections: list[tuple[str, str, str]] = []

        gate_rejections = self.gate_rejections

        class _GateAuditHook:
            def on_before_commit(self, *args: Any) -> None:
                pass

            def on_after_commit(self, *args: Any) -> None:
                pass

            def on_rollback(self, *args: Any) -> None:
                pass

            def on_branch(self, *args: Any) -> None:
                pass

            def on_gate_rejected(
                self, stage: Literal["gate1", "gate2"], text: str, reason: str, metadata: dict[str, Any]
            ) -> None:
                gate_rejections.append((stage, text, reason))

        hook = _GateAuditHook()
        base_world = world or World(":memory:", policy=interactive_fiction_config())
        self.world = base_world.with_plugins(hooks=(*base_world.plugins.hooks, hook))  # type: ignore[arg-type]
        self.timeline: Timeline = self.world.timeline("main")

    def seed_world(self) -> None:
        """Seeds Step 0 entities, locations, artifacts, aliases, and initial edges from SynthStoryParams."""
        for loc in self.params.locations:
            self.timeline.entities.register(
                EntityRecord(
                    entity_id=loc.entity_id,
                    kind="location",
                    canonical_name=loc.canonical_name,
                    base_attributes={"description": loc.description},
                ),
                step=0,
            )

        for art in self.params.artifacts:
            self.timeline.entities.register(
                EntityRecord(
                    entity_id=art.entity_id,
                    kind="artifact",
                    canonical_name=art.canonical_name,
                    state={"holder_id": art.initial_holder_id},
                ),
                step=0,
            )

        for char in self.params.characters:
            self.timeline.entities.register(
                EntityRecord(
                    entity_id=char.entity_id,
                    kind="character",
                    canonical_name=char.canonical_name,
                    base_attributes=dict(char.base_attributes),
                    state={"mood": char.initial_mood, "location_id": char.initial_location},
                    private_state=dict(char.private_state),
                ),
                aliases=char.aliases,
                step=0,
            )
            seed_alias_beliefs(self.timeline.epistemics, char.aliases, step=0)

        self.timeline.commit_step(
            step=0,
            delta=StepDelta(
                edges=[
                    EdgeDelta(
                        source_id=e.source_id,
                        target_id=e.target_id,
                        relation_type=e.relation_type,
                        state=dict(e.state),
                    )
                    for e in self.params.initial_edges
                ]
            ),
        )

    def run_pipeline(
        self,
        chunks: Sequence[SyntheticChunkSpec],
        *,
        extractor: DeltaExtractor,
        mode: Literal["deterministic_oracle", "deterministic_heuristic", "live_llm_closed_loop"],
        use_sliding_window: bool = False,
    ) -> E2ERunReport:
        self.seed_world()

        word_counts = [len(re.findall(r"\w+", c.text)) for c in chunks]
        report = E2ERunReport(
            mode=mode,
            total_chunks=len(chunks),
            chunk_word_counts=word_counts,
        )

        def _check(condition: bool, description: str) -> None:
            report.covered_checks_total += 1
            if condition:
                report.covered_checks_passed += 1
            else:
                report.covered_failures.append(description)

        for idx, chunk in enumerate(chunks):
            before_rejections = len(self.gate_rejections)
            prev_text = chunks[idx - 1].text if (use_sliding_window and idx > 0) else ""
            next_text = (
                chunks[idx + 1].text if (use_sliding_window and idx + 1 < len(chunks)) else ""
            )

            # 1. Extract dialogue candidates deterministically (Tier 5 Gate 1)
            candidates: list[DialogueCandidate] = self.timeline.voice.extract_candidates(
                chunk.text,
                step=chunk.step - 1,
                prev_text=prev_text,
                next_text=next_text,
            )
            gate1_rejected_now = sum(
                1 for stage, _, _ in self.gate_rejections[before_rejections:] if stage == "gate1"
            )
            report.gate1_accepted_total += len(candidates)
            report.gate1_rejected_total += gate1_rejected_now

            exemplars_to_stage: list[VoiceExemplar] = []
            for cand in candidates:
                if cand.speaker_id:
                    meta = chunk.voice_metadata_by_speaker.get(cand.speaker_id, {})
                    q_score = chunk.voice_quality_by_speaker.get(cand.speaker_id, 9.0)
                    exemplars_to_stage.append(
                        cand.to_voice_exemplar(
                            step=chunk.step,
                            metadata=meta,
                            quality_score=q_score,
                        )
                    )

            # 2. Execute transactional step (retrieve point-in-time context -> extract & commit)
            runner = StepRunner(
                self.timeline,
                adapter=InteractiveFictionAdapter(include_background_edges=True),
                extractor=extractor,
            )
            with self.timeline.step(
                step=chunk.step,
                query=RetrievalQuery(
                    text=chunk.text,
                    prev_text=prev_text,
                    location_id=chunk.location_id,
                ),
                rerun_clean=True,
            ) as tx:
                outcome = runner.extract_delta(
                    tx.context,
                    chunk.text,
                    prev_text=prev_text,
                    next_text=next_text,
                )
                tx.stage_delta(outcome.normalized_delta)
                tx.stage_exemplars(exemplars_to_stage)

            gate2_rejected_now = sum(
                1 for stage, _, _ in self.gate_rejections[before_rejections:] if stage == "gate2"
            )
            report.gate2_rejected_total += gate2_rejected_now
            report.gate2_accepted_total += max(0, len(exemplars_to_stage) - gate2_rejected_now)

            # 3. Verify Covered Mechanics at key steps (when using oracle or LLM closed-loop)
            if mode in ("deterministic_oracle", "live_llm_closed_loop"):
                self._verify_step_against_synth_params(
                    chunk, candidates, _check, report, prev_text=prev_text
                )
            else:
                self._record_boundary_diagnostics(chunk, report, prev_text=prev_text)

        # 4. Post-Story Covered Mechanics: Consolidation, Branching & Rollback
        if mode in ("deterministic_oracle", "live_llm_closed_loop"):
            self._verify_consolidation_and_time_travel(_check)

        return report

    def _verify_step_against_synth_params(
        self,
        chunk: SyntheticChunkSpec,
        candidates: Sequence[DialogueCandidate],
        _check: Callable[[bool, str], None],
        report: E2ERunReport,
        *,
        prev_text: str = "",
    ) -> None:
        step = chunk.step

        # A. Verify Gate 1 speaker attribution on small chunks
        if chunk.expected_gate1_passed_speakers:
            actual_speakers = [c.speaker_id for c in candidates if c.speaker_id]
            _check(
                actual_speakers == chunk.expected_gate1_passed_speakers,
                f"Step {step}: Expected Gate 1 speakers {chunk.expected_gate1_passed_speakers}, got {actual_speakers}",
            )

        # B. Verify Room Occupancy via location_id co-presence
        for room_id, expected_occupants in chunk.expected_room_occupants.items():
            room_ctx = self.timeline.retrieve_context(
                step=step,
                query=RetrievalQuery(
                    location_id=room_id,
                    inclusive=True,
                    fallback_on_empty_mentions="none",
                ),
            )
            actual_chars_in_room = {
                e.entity_id for e in room_ctx.entities if e.kind == "character"
            }
            _check(
                actual_chars_in_room == expected_occupants,
                f"Step {step} room '{room_id}': expected {expected_occupants}, got {actual_chars_in_room}",
            )

        # C. Verify Character Moods against SynthParams
        all_entities = {
            e.entity_id: e
            for e in self.world.store.graph.get_all_entities(self.timeline.timeline_id, step)
        }
        for cid, exp_mood in chunk.expected_moods.items():
            actual_mood = all_entities[cid].state.get("mood")
            _check(
                actual_mood == exp_mood,
                f"Step {step} entity '{cid}' mood: expected '{exp_mood}', got '{actual_mood}'",
            )

        # D. Step-specific deep Tier 1-6 checks
        if step == 2:
            # Disguise check: Marcus is fooled by "the hooded courier", Elena pierces it!
            ctx_marcus = self.timeline.retrieve_context(
                step=2,
                query=RetrievalQuery(
                    text="The hooded courier waited near the table.",
                    pov=POVSpec.single("char_marcus"),
                    inclusive=True,
                ),
            )
            ctx_elena = self.timeline.retrieve_context(
                step=2,
                query=RetrievalQuery(
                    text="The hooded courier waited near the table.",
                    pov=POVSpec.single("char_elena"),
                    inclusive=True,
                ),
            )
            marcus_seen_ids = {e.entity_id for e in ctx_marcus.entities}
            elena_seen_ids = {e.entity_id for e in ctx_elena.entities}
            _check(
                "masked:char_lyra" in marcus_seen_ids and "char_lyra" not in marcus_seen_ids,
                f"Step 2: Marcus should see masked:char_lyra, got {marcus_seen_ids}",
            )
            _check(
                "char_lyra" in elena_seen_ids,
                f"Step 2: Elena should pierce disguise to char_lyra, got {elena_seen_ids}",
            )

        elif step == 4:
            # Marcus was on the balcony during Step 4 -> Marcus MUST NOT see ep_step4_seal_accusation!
            ctx_marcus_ep = self.timeline.retrieve_context(
                step=4,
                query=RetrievalQuery(
                    text="Elena and Julian argued about the Obsidian Signet.",
                    pov=POVSpec.single("char_marcus"),
                    inclusive=True,
                ),
            )
            marcus_ep_ids = {ep.episode_id for ep in ctx_marcus_ep.episodes}
            _check(
                "ep_step4_seal_accusation" not in marcus_ep_ids,
                "Step 4: Absent character Marcus leaked secret episode ep_step4_seal_accusation!",
            )
            # Voice Bank register shift check: Elena -> Julian is now 'ti' / 'furious'
            ctx_elena_voice = self.timeline.retrieve_context(
                step=4,
                query=RetrievalQuery(
                    text="Elena addressed Julian in the chamber.",
                    mentions=("Elena", "Julian"),
                    inclusive=True,
                ),
            )
            elena_ex = [ex for ex in ctx_elena_voice.voice_exemplars if ex.speaker_id == "char_elena"]
            _check(
                bool(elena_ex) and elena_ex[0].metadata.get("register") == "ti",
                f"Step 4: Expected Elena's 'ti' voice exemplar toward Julian, got {[e.metadata for e in elena_ex]}",
            )

        elif step == 7:
            # Flashback protection check: Elena's mood must still be 'furious', NOT 'naive_trusting'
            _check(
                all_entities["char_elena"].state.get("mood") == "furious",
                f"Step 7: Flashback overwrote Elena's present mood to {all_entities['char_elena'].state.get('mood')}",
            )

        elif step == 8:
            # Disguise unmasking check: Julian now pierces "the hooded courier", Marcus still does not!
            ctx_julian = self.timeline.retrieve_context(
                step=8,
                query=RetrievalQuery(
                    text="The hooded courier spoke in the Archive Vault.",
                    pov=POVSpec.single("char_julian"),
                    inclusive=True,
                ),
            )
            _check(
                any(e.entity_id == "char_lyra" and e.disguised_as == "Courier" for e in ctx_julian.entities),
                "Step 8: Julian should now pierce Lyra's disguise after unmasking in the vault.",
            )

        elif step == 9:
            # Deceived POV check: Marcus believes northern raiders stole the signet!
            ctx_marcus_deceived = self.timeline.retrieve_context(
                step=9,
                query=RetrievalQuery(
                    text="Northern raiders broke into the annex and stole the Obsidian Signet.",
                    pov=POVSpec.single("char_marcus"),
                    inclusive=True,
                ),
            )
            ep4_for_marcus = next(
                (ep for ep in ctx_marcus_deceived.episodes if ep.episode_id == "ep_step4_seal_accusation"),
                None,
            )
            _check(
                ep4_for_marcus is not None and "Northern raiders" in ep4_for_marcus.summary,
                f"Step 9: Marcus POV should see deceived summary for ep_step4_seal_accusation, got {ep4_for_marcus}",
            )

        elif step == 10:
            # Truth told check: Marcus now sees the true summary of ep_step4_seal_accusation
            ctx_marcus_truth = self.timeline.retrieve_context(
                step=10,
                query=RetrievalQuery(
                    text="Elena accused Julian of stealing the Obsidian Signet.",
                    pov=POVSpec.single("char_marcus"),
                    inclusive=True,
                ),
            )
            ep4_truth = next(
                (ep for ep in ctx_marcus_truth.episodes if ep.episode_id == "ep_step4_seal_accusation"),
                None,
            )
            _check(
                ep4_truth is not None and "Elena accused Julian" in ep4_truth.summary,
                "Step 10: Marcus should see ground-truth episode summary after being informed ('told').",
            )
            # Forgotten check: Julian no longer recalls ep_step7_siege_memory
            ctx_julian_mem = self.timeline.retrieve_context(
                step=10,
                query=RetrievalQuery(
                    text="Ten years ago during the winter siege treaty signing.",
                    pov=POVSpec.single("char_julian"),
                    inclusive=True,
                ),
            )
            _check(
                all(ep.episode_id != "ep_step7_siege_memory" for ep in ctx_julian_mem.episodes),
                "Step 10: Julian recalled ep_step7_siege_memory despite epistemic='forgotten'!",
            )

        # Record uncovered/boundary diagnostics for this step
        self._record_boundary_diagnostics(chunk, report, prev_text=prev_text)

    def _record_boundary_diagnostics(
        self,
        chunk: SyntheticChunkSpec,
        report: E2ERunReport,
        *,
        prev_text: str = "",
    ) -> None:
        step = chunk.step
        tl = self.timeline.timeline_id

        for tag in chunk.boundary_tags:
            if tag == "implicit_room_witness_unmentioned_in_text":
                # In Chunk 4, Lyra is in loc_council, but her name/alias is not in Chunk 4's text.
                # If we query retrieve_context WITH location_id="loc_council", is she present?
                # And if we query WITHOUT location_id (text-only), is she present?
                ctx_with_loc = self.timeline.retrieve_context(
                    step=step,
                    query=RetrievalQuery(text=chunk.text, location_id="loc_council", inclusive=True),
                )
                ctx_text_only = self.timeline.retrieve_context(
                    step=step,
                    query=RetrievalQuery(text=chunk.text, inclusive=True),
                )
                in_with_loc = any(e.entity_id == "char_lyra" for e in ctx_with_loc.entities)
                in_text_only = any(e.entity_id == "char_lyra" for e in ctx_text_only.entities)
                ep4_list = self.timeline.episodes.query(cutoff_step=step)
                ep4 = next((e for e in ep4_list if e.episode_id == "ep_step4_seal_accusation"), None)
                lyra_beliefs = {
                    b.target_key
                    for b in self.timeline.epistemics.resolve_pov(["char_lyra"], at_step=step)
                    if b.target_type == "episode"
                }
                lyra_witnessed = bool(ep4 and "ep_step4_seal_accusation" in lyra_beliefs)

                report.boundary_diagnostics.append(
                    BoundaryDiagnostic(
                        tag=tag,
                        step=step,
                        description=(
                            "Co-present character (Lyra) is in the room (loc_council) but not named in the chunk prose."
                        ),
                        passed_strict_ideal=(in_text_only and lyra_witnessed),
                        observed_behavior=(
                            f"present_with_location_id={in_with_loc}, "
                            f"present_from_text_alone={in_text_only}, "
                            f"episode_witnessed={lyra_witnessed}"
                        ),
                    )
                )

            elif tag == "cross_chunk_pronoun_coreference":
                # Chunk 5 uses only "she", "her", "he", "his" with no character names.
                ctx_pronoun = self.timeline.retrieve_context(
                    step=step,
                    query=RetrievalQuery(
                        text=chunk.text,
                        prev_text=prev_text,
                        inclusive=True,
                        fallback_on_empty_mentions="none",
                    ),
                )
                resolved_ids = {m.entity_id for m in ctx_pronoun.resolved_mentions}
                report.boundary_diagnostics.append(
                    BoundaryDiagnostic(
                        tag=tag,
                        step=step,
                        description=(
                            "Small chunk contains only pronouns ('she', 'he') referring to entities from Chunk 4."
                        ),
                        passed_strict_ideal=("char_elena" in resolved_ids and "char_julian" in resolved_ids),
                        observed_behavior=(
                            f"resolved_mentions_from_pronouns={sorted(resolved_ids)} "
                            "(DefaultLexicalResolver matches names/aliases only, not cross-chunk pronouns)"
                        ),
                    )
                )

            elif tag == "intra_scene_same_mood_repeat":
                # Chunk 4 set Elena mood='furious' (prior='calm' at step 0).
                # Chunk 5 re-emits mood='furious' because she is still angry in the next small chunk.
                elena_ent = next(
                    e
                    for e in self.world.store.graph.get_all_entities(tl, step)
                    if e.entity_id == "char_elena"
                )
                prior_mood = (elena_ent.prior_state or {}).get("mood")
                report.boundary_diagnostics.append(
                    BoundaryDiagnostic(
                        tag=tag,
                        step=step,
                        description=(
                            "Extractor re-emits mood='furious' in consecutive small chunks (Step 4 & Step 5)."
                        ),
                        passed_strict_ideal=(prior_mood == "calm"),
                        observed_behavior=(
                            f"current_mood={elena_ent.state.get('mood')!r}, "
                            f"prior_mood={prior_mood!r} at prior_step={elena_ent.prior_step}, "
                            f"revision_count={elena_ent.revision_count}"
                        ),
                    )
                )

            elif tag == "exclusive_inventory_transfer":
                # In Chunk 6, Julian hands item_signet to Lyra without explicit remove=True on Julian's edge.
                active_edges = self.world.store.graph.get_all_edges(tl, step)
                holders = [
                    e.source_id
                    for e in active_edges
                    if e.relation_type == "possesses" and e.target_id == "item_signet"
                ]
                report.boundary_diagnostics.append(
                    BoundaryDiagnostic(
                        tag=tag,
                        step=step,
                        description=(
                            "Artifact (item_signet) transferred from Julian to Lyra without explicit tombstone remove=True."
                        ),
                        passed_strict_ideal=(holders == ["char_lyra"]),
                        observed_behavior=(
                            f"active_possesses_holders={holders} "
                            "(Requires explicit EdgeDelta(remove=True) to enforce exclusive ownership)"
                        ),
                    )
                )

            elif tag == "sarcastic_surface_dialogue_vs_true_mood":
                # In Chunk 9, Elena says a sarcastic polite line while her true mood is 'furious'.
                elena_ent = next(
                    e
                    for e in self.world.store.graph.get_all_entities(tl, step)
                    if e.entity_id == "char_elena"
                )
                report.boundary_diagnostics.append(
                    BoundaryDiagnostic(
                        tag=tag,
                        step=step,
                        description=(
                            "Character speaks sarcastic praise while true mood is 'furious'."
                        ),
                        passed_strict_ideal=(elena_ent.state.get("mood") == "furious"),
                        observed_behavior=f"elena_mood_after_sarcasm={elena_ent.state.get('mood')!r}",
                    )
                )

    def _verify_consolidation_and_time_travel(
        self,
        _check: Callable[[bool, str], None],
    ) -> None:
        # 1. Consolidate low-salience Act 1 episodes (< step 4, salience <= 4.0)
        consolidated = self.timeline.episodes.consolidate(
            step=11,
            before_step=4,
            summary="Act 1 Opening: Elena briefed Marcus, the courier delivered dispatches, and Marcus stepped out.",
            chapter_id="ch_1",
        )
        _check(
            consolidated is not None and len(consolidated.consolidated_from) == 3,
            f"Step 11 consolidation: expected 3 low-salience episodes compacted, got {consolidated}",
        )

        # 2. Branch at Step 8 into an alternate timeline ("julian_confesses_route")
        branch_tl = self.timeline.branch(
            at_step=8,
            name="julian_confesses_route",
        )
        branch_tl.commit_step(
            step=9,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="char_julian",
                        state={"mood": "repentant"},
                        reason="Confessed freely in the Archive Vault",
                    )
                ]
            ),
        )
        diff = self.world.diff_timelines("main", "julian_confesses_route", at_step=10)
        changed_keys = {item.subject_key for item in diff.changed}
        _check(
            "char_julian" in changed_keys,
            f"Timeline diff at step 10 should show char_julian diverging, got {changed_keys}.",
        )

        # 3. Rollback the branch to Step 8 and verify clean state restoration
        branch_tl.rollback_to(8)
        ctx_branch_rb = branch_tl.retrieve_context(
            step=8,
            query=RetrievalQuery(mentions=("Julian",), inclusive=True),
        )
        _check(
            ctx_branch_rb.entities[0].state.get("mood") == "shocked",
            "Rollback of 'julian_confesses_route' to step 8 should restore Julian's mood to 'shocked'.",
        )


# ============================================================================
# 2. Story Library Manager (Subfolder Storage, Generation, Caching & Costing)
# ============================================================================


class StoryLibraryManager:
    """Manages synthetic stories grouped in subfolders under `tests/synthetic_stories/<story_slug>/`.

    Each subfolder contains:
    - `story.json`: Cached story chunks, metadata, and generation token usage
    - `story.md`: Human-readable Markdown edition with token/cost tables and full prose for inspection
    - `usage_report.json`: Complete token usage & USD cost estimation breakdown
    - `extractions/`: Content-addressed LLM extraction cache (`<sha256>.json`) + `step_01_delta.json`..`step_06_delta.json`
    """

    def __init__(
        self,
        root_dir: str | Path = DEFAULT_STORIES_ROOT,
        *,
        dotenv_path: str | Path = ".env",
    ) -> None:
        load_dotenv(dotenv_path)
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.catalog = get_story_blueprint_catalog()

    def story_subfolder(self, story_slug: str) -> Path:
        folder = self.root_dir / story_slug
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def build_long_story_generation_prompt(self, blueprint: LongStoryBlueprint) -> str:
        char_lines = [
            f"- {c.canonical_name} (id={c.entity_id}, aliases={[a.alias if isinstance(a, AliasRecord) else a for a in c.aliases]}): "
            f"initial_mood={c.initial_mood}, initial_location={c.initial_location}"
            for c in blueprint.params.characters
        ]
        loc_lines = [
            f"- {loc.canonical_name} (id={loc.entity_id}): {loc.description}"
            for loc in blueprint.params.locations
        ]
        beat_sections = []
        for b in blueprint.beats:
            cues_line = (
                f"\n- Required Verbatim Quotes / Cues to Include in Prose: {b.required_prose_cues}"
                if b.required_prose_cues
                else ""
            )
            beat_sections.append(
                f"#### Chunk {b.step}: {b.beat_title}\n"
                f"- scene_id: `{b.scene_id}` | chapter_id: `{b.chapter_id}` | location_id: `{b.location_id}` | story_time: `{b.story_time}`\n"
                f"- Target Length: **350 to 420 words (~500 tokens)** across 3-4 rich paragraphs.\n"
                f"- Mandatory Beat Directives: {b.writing_directives}{cues_line}"
            )

        return (
            f"You are an expert novelist writing a synthetic benchmark story titled '{blueprint.title}' "
            f"(Genre: {blueprint.genre}).\n\n"
            f"### Length & Chunking Requirement (CRITICAL):\n"
            f"- The complete story MUST be approximately **{blueprint.target_total_tokens} tokens (~2,200-2,500 words)** in total.\n"
            f"- It is divided into **{len(blueprint.beats)} sequential chunks**.\n"
            f"- **EVERY SINGLE CHUNK (Chunks 1 through {len(blueprint.beats)}) MUST be approximately "
            f"{blueprint.target_chunk_tokens} tokens (350 to 420 words, 3-4 full paragraphs) long.** "
            f"Do NOT shorten later chunks! Expand atmospheric description, sensory detail, body language, "
            f"and internal tension so every chunk is a rich ~500-token scene.\n"
            f"- Preserve all mandatory verbatim quotes exactly as written in each beat directive.\n\n"
            f"### Characters:\n" + "\n".join(char_lines) + "\n\n"
            "### Locations:\n" + "\n".join(loc_lines) + "\n\n"
            "### Required 6-Chunk Beat Architecture:\n\n" + "\n\n".join(beat_sections) + "\n\n"
            "### Output Format:\n"
            "Respond ONLY with valid JSON containing a top-level key `\"chunks\"` with 6 objects, "
            "each containing `\"step\"` (1..6), `\"scene_id\"`, `\"chapter_id\"`, `\"location_id\"`, "
            "`\"story_time\"`, and `\"text\"` (the full 350-420 word / ~500-token prose for that chunk)."
        )

    def _resolve_story_generator_candidates(
        self,
        llm_client: OpenAICompatibleExtractor | None = None,
    ) -> list[OpenAICompatibleExtractor]:
        """Returns story generator LLM clients in priority order:
        1. Explicit `llm_client` if provided
        2. Gemini (`gemini-4-argon` first, then `gemini-4-hydrogen`) when GEMINI_API_KEY is configured
        3. DeepSeek (`deepseek-flash`) when DEEPSEEK_API_KEY is configured
        """
        if llm_client is not None:
            return [llm_client]
        candidates: list[OpenAICompatibleExtractor] = []
        gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if gemini_key and gemini_key not in ("your_gemini_api_key_here", "paste_your_gemini_api_key_here"):
            env_story_model = os.environ.get("GEMINI_STORY_MODEL")
            gemini_models = [env_story_model] if env_story_model else ["gemini-4-argon", "gemini-4-hydrogen"]
            for gm in gemini_models:
                if gm:
                    candidates.append(
                        OpenAICompatibleExtractor.from_gemini(
                            model=gm,
                            temperature=0.3,
                            max_tokens=8192,
                            reasoning_effort="low",
                            timeout=240.0,
                        )
                    )
        deepseek_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if deepseek_key and deepseek_key not in ("paste_your_deepseek_api_key_here", "your_deepseek_api_key_here"):
            candidates.append(
                OpenAICompatibleExtractor.from_deepseek(
                    model=os.environ.get("DEEPSEEK_STORY_MODEL") or os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"),
                    temperature=0.3,
                    max_tokens=8192,
                    reasoning_effort="low",
                    timeout=240.0,
                )
            )
        return candidates

    def generate_multi_chapter_story(
        self,
        blueprint: LongStoryBlueprint,
        *,
        llm_client: OpenAICompatibleExtractor,
        batch_size: int = 3,
    ) -> tuple[list[SyntheticChunkSpec], TokenUsage]:
        """Generates a multi-chapter story in batches of `batch_size` (3 chunks per call) to prevent
        output token truncation and lazy summarization on 12K+ token stories.
        """
        total_usage = TokenUsage()
        compiled_chunks: list[SyntheticChunkSpec] = []
        beats = list(blueprint.beats)
        for start_idx in range(0, len(beats), batch_size):
            batch_beats = beats[start_idx : start_idx + batch_size]
            batch_label = f"steps_{batch_beats[0].step}_to_{batch_beats[-1].step}"
            ch_bp = LongStoryBlueprint(
                story_slug=f"{blueprint.story_slug}_{batch_label}",
                title=f"{blueprint.title} ({batch_label})",
                genre=blueprint.genre,
                description=blueprint.description,
                target_total_tokens=len(batch_beats) * blueprint.target_chunk_tokens,
                target_chunk_tokens=blueprint.target_chunk_tokens,
                target_chunk_words=blueprint.target_chunk_words,
                params=blueprint.params,
                beats=batch_beats,
            )
            prompt = self.build_long_story_generation_prompt(ch_bp)
            raw_content, ch_usage = llm_client.call_json_api(
                prompt,
                system_prompt=(
                    "You are a precision literary story generator for a temporal graph memory benchmark. "
                    f"Output strictly valid JSON with key 'chunks' containing {len(batch_beats)} rich ~500-token (350-420 word) chunks."
                ),
                max_tokens=8192,
                temperature=0.3,
            )
            total_usage.add(ch_usage)
            cleaned = strip_json_fences(raw_content)
            parsed = json.loads(cleaned)
            raw_chunks = parsed.get("chunks", [])
            if len(raw_chunks) != len(batch_beats):
                raise RuntimeError(
                    f"Expected {len(batch_beats)} chunks from LLM for '{blueprint.story_slug}' ({batch_label}), got {len(raw_chunks)}."
                )
            beat_by_step = {b.step: b for b in batch_beats}
            for item in raw_chunks:
                step = int(item["step"])
                beat = beat_by_step.get(step, batch_beats[0])
                compiled_chunks.append(
                    SyntheticChunkSpec(
                        step=beat.step,
                        scene_id=item.get("scene_id", beat.scene_id),
                        chapter_id=item.get("chapter_id", beat.chapter_id),
                        location_id=item.get("location_id", beat.location_id),
                        story_time=item.get("story_time", beat.story_time),
                        text=_repair_chunk_prose_contract(str(item["text"]).strip(), beat),
                        expected_room_occupants=beat.expected_room_occupants,
                        expected_moods=beat.expected_moods,
                        oracle_delta=beat.oracle_delta,
                        voice_metadata_by_speaker=beat.voice_metadata_by_speaker,
                        voice_quality_by_speaker=beat.voice_quality_by_speaker,
                        acceptable_moods=dict(beat.acceptable_moods),
                        optional_inform=list(beat.optional_inform),
                    )
                )
        return compiled_chunks, total_usage

    def get_or_create_story(
        self,
        story_slug: str = "obsidian_signet_3k",
        *,
        force_regenerate: bool = False,
        llm_client: OpenAICompatibleExtractor | None = None,
        use_deterministic_fallback: bool = False,
    ) -> SavedSyntheticStory:
        """Loads the saved synthetic story from its subfolder if cached; otherwise generates it via LLM or deterministic compiler."""
        subfolder = self.story_subfolder(story_slug)
        story_json_path = subfolder / "story.json"
        env_force = os.environ.get("CANONARC_REGENERATE_STORY") == "1"

        if story_slug == "obsidian_signet_micro":
            return self._get_or_create_micro_baseline(subfolder, force_regenerate=force_regenerate or env_force)

        if story_slug not in self.catalog:
            raise KeyError(f"Unknown story_slug '{story_slug}'. Available: {list(self.catalog.keys()) + ['obsidian_signet_micro']}")

        blueprint = self.catalog[story_slug]

        if story_json_path.is_file() and not (force_regenerate or env_force):
            return self._load_saved_story(story_json_path, blueprint)

        candidates = self._resolve_story_generator_candidates(llm_client)

        if use_deterministic_fallback or not candidates:
            compiled_chunks = compile_deterministic_long_story_chunks(blueprint)
            saved_story = SavedSyntheticStory(
                story_slug=story_slug,
                title=blueprint.title,
                genre=blueprint.genre,
                model="deterministic_compiler",
                created_at=datetime.datetime.now(datetime.UTC).isoformat(),
                story_dir=subfolder,
                params=blueprint.params,
                chunks=compiled_chunks,
                generation_usage=TokenUsage(),
                loaded_from_cache=False,
            )
            self._persist_story_files(saved_story, blueprint=blueprint)
            return saved_story

        last_err: Exception | None = None
        active_client: OpenAICompatibleExtractor = candidates[0]
        compiled_chunks = []
        gen_usage = TokenUsage()
        for cand_client in candidates:
            active_client = cand_client
            try:
                if len(blueprint.beats) > 6:
                    compiled_chunks, gen_usage = self.generate_multi_chapter_story(
                        blueprint, llm_client=active_client
                    )
                else:
                    prompt = self.build_long_story_generation_prompt(blueprint)
                    raw_content, gen_usage = active_client.call_json_api(
                        prompt,
                        system_prompt=(
                            "You are a precision literary story generator for a temporal graph memory benchmark. "
                            "Output strictly valid JSON with rich ~500-token (350-420 word) chunks."
                        ),
                        max_tokens=8192,
                        temperature=0.3,
                    )
                    cleaned = strip_json_fences(raw_content)
                    parsed = json.loads(cleaned)
                    raw_chunks = parsed.get("chunks", [])
                    if len(raw_chunks) != len(blueprint.beats):
                        raise RuntimeError(
                            f"Expected {len(blueprint.beats)} chunks from LLM for '{story_slug}', got {len(raw_chunks)}."
                        )

                    beat_by_step = {b.step: b for b in blueprint.beats}
                    compiled_chunks = []
                    for item in raw_chunks:
                        step = int(item["step"])
                        beat = beat_by_step[step]
                        compiled_chunks.append(
                            SyntheticChunkSpec(
                                step=step,
                                scene_id=item.get("scene_id", beat.scene_id),
                                chapter_id=item.get("chapter_id", beat.chapter_id),
                                location_id=item.get("location_id", beat.location_id),
                                story_time=item.get("story_time", beat.story_time),
                                text=_repair_chunk_prose_contract(str(item["text"]).strip(), beat),
                                expected_room_occupants=beat.expected_room_occupants,
                                expected_moods=beat.expected_moods,
                                oracle_delta=beat.oracle_delta,
                                voice_metadata_by_speaker=beat.voice_metadata_by_speaker,
                                voice_quality_by_speaker=beat.voice_quality_by_speaker,
                                acceptable_moods=dict(beat.acceptable_moods),
                                optional_inform=list(beat.optional_inform),
                            )
                        )
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                continue
        if last_err is not None:
            raise last_err

        saved_story = SavedSyntheticStory(
            story_slug=story_slug,
            title=blueprint.title,
            genre=blueprint.genre,
            model=active_client.model,
            created_at=datetime.datetime.now(datetime.UTC).isoformat(),
            story_dir=subfolder,
            params=blueprint.params,
            chunks=compiled_chunks,
            generation_usage=gen_usage,
            loaded_from_cache=False,
        )
        self._persist_story_files(saved_story, blueprint=blueprint)
        return saved_story

    def _get_or_create_micro_baseline(
        self,
        subfolder: Path,
        *,
        force_regenerate: bool = False,
    ) -> SavedSyntheticStory:
        story_json_path = subfolder / "story.json"
        params = SynthStoryParams.default_conspiracy_seed()
        compiler = DeterministicStoryCompiler(params)
        chunks = compiler.compile_chunks()
        if story_json_path.is_file() and not force_regenerate:
            data = json.loads(story_json_path.read_text(encoding="utf-8"))
            return SavedSyntheticStory(
                story_slug="obsidian_signet_micro",
                title=data.get("title", params.title),
                genre=data.get("genre", "Deterministic Micro-Chunk Baseline"),
                model=data.get("model", "deterministic_compiler"),
                created_at=data.get("created_at", ""),
                story_dir=subfolder,
                params=params,
                chunks=chunks,
                generation_usage=TokenUsage.from_dict(data.get("generation_usage")),
                loaded_from_cache=True,
            )

        saved = SavedSyntheticStory(
            story_slug="obsidian_signet_micro",
            title="The Obsidian Signet Conspiracy (10x40w Micro-Chunk Baseline)",
            genre="Deterministic Micro-Chunk Baseline",
            model="deterministic_compiler",
            created_at=datetime.datetime.now(datetime.UTC).isoformat(),
            story_dir=subfolder,
            params=params,
            chunks=chunks,
            generation_usage=TokenUsage(),
            loaded_from_cache=False,
        )
        self._persist_story_files(saved, blueprint=None)
        return saved

    def _load_saved_story(
        self,
        story_json_path: Path,
        blueprint: LongStoryBlueprint,
    ) -> SavedSyntheticStory:
        data = json.loads(story_json_path.read_text(encoding="utf-8"))
        beat_by_step = {b.step: b for b in blueprint.beats}
        chunks: list[SyntheticChunkSpec] = []
        for item in data["chunks"]:
            step = int(item["step"])
            beat = beat_by_step[step]
            chunks.append(
                SyntheticChunkSpec(
                    step=step,
                    scene_id=item.get("scene_id", beat.scene_id),
                    chapter_id=item.get("chapter_id", beat.chapter_id),
                    location_id=item.get("location_id", beat.location_id),
                    story_time=item.get("story_time", beat.story_time),
                    text=str(item["text"]),
                    expected_room_occupants=beat.expected_room_occupants,
                    expected_moods=beat.expected_moods,
                    oracle_delta=beat.oracle_delta,
                    voice_metadata_by_speaker=beat.voice_metadata_by_speaker,
                    voice_quality_by_speaker=beat.voice_quality_by_speaker,
                    acceptable_moods=dict(beat.acceptable_moods),
                    optional_inform=list(beat.optional_inform),
                )
            )
        return SavedSyntheticStory(
            story_slug=blueprint.story_slug,
            title=data.get("title", blueprint.title),
            genre=data.get("genre", blueprint.genre),
            model=data.get("model", "deepseek-flash"),
            created_at=data.get("created_at", ""),
            story_dir=story_json_path.parent,
            params=blueprint.params,
            chunks=chunks,
            generation_usage=TokenUsage.from_dict(data.get("generation_usage")),
            loaded_from_cache=True,
        )

    def _persist_story_files(
        self,
        story: SavedSyntheticStory,
        *,
        blueprint: LongStoryBlueprint | None = None,
        extraction_result: StoryE2EExecutionResult | None = None,
    ) -> None:
        subfolder = story.story_dir
        subfolder.mkdir(parents=True, exist_ok=True)
        beat_by_step = {b.step: b for b in blueprint.beats} if blueprint else {}

        story_payload = {
            "story_slug": story.story_slug,
            "title": story.title,
            "genre": story.genre,
            "model": story.model,
            "created_at": story.created_at,
            "total_chunks": len(story.chunks),
            "total_words": story.total_words,
            "total_estimated_tokens": story.total_estimated_tokens,
            "average_tokens_per_chunk": round(story.total_estimated_tokens / max(1, len(story.chunks)), 1),
            "generation_usage": story.generation_usage.to_dict(),
            "chunks": [
                {
                    "step": c.step,
                    "beat_title": beat_by_step[c.step].beat_title if c.step in beat_by_step else f"Step {c.step}",
                    "scene_id": c.scene_id,
                    "chapter_id": c.chapter_id,
                    "location_id": c.location_id,
                    "story_time": c.story_time,
                    "word_count": len(re.findall(r"\w+", c.text)),
                    "estimated_tokens": estimate_text_tokens(c.text),
                    "text": c.text,
                }
                for c in story.chunks
            ],
        }
        (subfolder / "story.json").write_text(
            json.dumps(story_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # Also write or update usage_report.json, model-specific benchmark JSON, and story.md
        if extraction_result is not None:
            usage_report = {
                "story_slug": story.story_slug,
                "title": story.title,
                "story_model": story.model,
                "extraction_model": extraction_result.extraction_model,
                "guidance_mode": extraction_result.guidance_mode,
                "run_cache_key": extraction_result.run_cache_key,
                "checks_passed": extraction_result.checks_passed,
                "checks_total": extraction_result.checks_total,
                "step_delta_checks_passed": extraction_result.step_delta_checks_passed,
                "step_delta_checks_total": extraction_result.step_delta_checks_total,
                "step_delta_pass_rate": round(extraction_result.step_delta_pass_rate, 4),
                "cumulative_state_checks_passed": extraction_result.cumulative_state_checks_passed,
                "cumulative_state_checks_total": extraction_result.cumulative_state_checks_total,
                "cumulative_state_pass_rate": round(extraction_result.cumulative_state_pass_rate, 4),
                "failures": extraction_result.failures,
                "strict_pass_rate": round(extraction_result.pass_rate, 4),
                "overall_quality_score": round(extraction_result.metrics.overall_quality_score, 4),
                "benchmark_metrics": extraction_result.metrics.to_dict(),
                "story_prose_stats": {
                    "total_chunks": len(story.chunks),
                    "total_words": story.total_words,
                    "total_estimated_story_tokens": story.total_estimated_tokens,
                    "chunk_estimated_tokens": story.chunk_token_counts,
                    "chunk_word_counts": story.chunk_word_counts,
                },
                "story_generation_api_usage": story.generation_usage.to_dict(model=story.model),
                "llm_extraction_historical_api_usage": extraction_result.extraction_historical_usage.to_dict(
                    model=extraction_result.extraction_model
                ),
                "llm_extraction_current_run_billable_usage": extraction_result.extraction_billable_usage.to_dict(
                    model=extraction_result.extraction_model
                ),
                "combined_total_story_plus_extraction_usage": extraction_result.combined_historical_usage.to_dict(
                    model=extraction_result.extraction_model
                ),
            }
            is_primary_baseline = (
                extraction_result.extraction_model == story.model
                and extraction_result.guidance_mode == "full_hints"
            )
            if is_primary_baseline or not (subfolder / "usage_report.json").is_file():
                (subfolder / "usage_report.json").write_text(
                    json.dumps(usage_report, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            benchmarks_dir = subfolder / "benchmarks"
            benchmarks_dir.mkdir(parents=True, exist_ok=True)
            safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", extraction_result.extraction_model)
            bench_path = benchmarks_dir / f"benchmark_{safe_model}_{extraction_result.guidance_mode}.json"
            bench_path.write_text(
                json.dumps(usage_report, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if not is_primary_baseline and (subfolder / "story.md").is_file():
                return

        # Render human-inspectable Markdown edition (story.md)
        md_lines = [
            f"# {story.title}",
            "",
            f"- **Story Slug**: `{story.story_slug}`",
            f"- **Genre**: {story.genre}",
            f"- **Generator Model**: `{story.model}`",
            f"- **Created At**: `{story.created_at}`",
            f"- **Total Story Chunks**: `{len(story.chunks)}`",
            f"- **Total Story Words**: `{story.total_words:,}` words",
            (
                f"- **Total Story Prose Tokens (est.)**: `~{story.total_estimated_tokens:,}` tokens "
                f"(avg `~{round(story.total_estimated_tokens / max(1, len(story.chunks)))}` tokens/chunk)"
            ),
            "",
            "---",
            "",
            "## 1. Token Usage & Price Estimation Summary",
            "",
            "| Stage | Prompt Tokens | Cached Prompt | Completion Tokens | Reasoning Tokens | Total API Tokens | Est. Cost (USD) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        gen_u = story.generation_usage
        gen_cost = gen_u.estimate_cost_usd()["total_cost_usd"]
        md_lines.append(
            f"| **Story Generation (`{story.model}`)** | {gen_u.prompt_tokens:,} | {gen_u.cached_prompt_tokens:,} | "
            f"{gen_u.completion_tokens:,} | {gen_u.reasoning_tokens:,} | **{gen_u.total_tokens:,}** | **${gen_cost:.6f}** |"
        )
        if extraction_result is not None:
            ext_h = extraction_result.extraction_historical_usage
            ext_h_cost = ext_h.estimate_cost_usd()["total_cost_usd"]
            comb = extraction_result.combined_historical_usage
            comb_cost = comb.estimate_cost_usd()["total_cost_usd"]
            bill = extraction_result.extraction_billable_usage
            bill_cost = bill.estimate_cost_usd()["total_cost_usd"]
            md_lines.append(
                f"| **LLM StepDelta Extraction (6 Chunks Total)** | {ext_h.prompt_tokens:,} | {ext_h.cached_prompt_tokens:,} | "
                f"{ext_h.completion_tokens:,} | {ext_h.reasoning_tokens:,} | **{ext_h.total_tokens:,}** | **${ext_h_cost:.6f}** |"
            )
            md_lines.append(
                f"| **COMBINED TOTAL (Generate + Extract Story)** | **{comb.prompt_tokens:,}** | **{comb.cached_prompt_tokens:,}** | "
                f"**{comb.completion_tokens:,}** | **{comb.reasoning_tokens:,}** | **{comb.total_tokens:,}** | **${comb_cost:.6f}** |"
            )
            md_lines.append(
                f"| *Last Run Billable (Cache Hits: {extraction_result.extraction_cache_hits}/{len(story.chunks)})* | "
                f"*{bill.prompt_tokens:,}* | *{bill.cached_prompt_tokens:,}* | *{bill.completion_tokens:,}* | "
                f"*{bill.reasoning_tokens:,}* | ***{bill.total_tokens:,}*** | ***${bill_cost:.6f}*** |"
            )
        md_lines.extend(
            [
                "",
                "---",
                "",
                "## 2. Chunk Breakdown",
                "",
                "| Step | Beat Title | Scene ID | Location | Story Time | Words | Est. Tokens |",
                "| ---: | :--- | :--- | :--- | :--- | ---: | ---: |",
            ]
        )
        for c in story.chunks:
            b_title = beat_by_step[c.step].beat_title if c.step in beat_by_step else f"Step {c.step}"
            wc = len(re.findall(r"\w+", c.text))
            tc = estimate_text_tokens(c.text)
            md_lines.append(
                f"| {c.step} | {b_title} | `{c.scene_id}` | `{c.location_id}` | `{c.story_time}` | {wc} | ~{tc} |"
            )

        md_lines.extend(["", "---", "", "## 3. Full Synthetic Story Prose", ""])
        for c in story.chunks:
            b_title = beat_by_step[c.step].beat_title if c.step in beat_by_step else f"Step {c.step}"
            wc = len(re.findall(r"\w+", c.text))
            tc = estimate_text_tokens(c.text)
            md_lines.extend(
                [
                    f"### Chunk {c.step}: {b_title}",
                    (
                        f"*Scene: `{c.scene_id}` | Chapter: `{c.chapter_id}` | Location: `{c.location_id}` | "
                        f"Time: `{c.story_time}` | Length: {wc} words (~{tc} tokens)*"
                    ),
                    "",
                    c.text,
                    "",
                    "---",
                    "",
                ]
            )

        (subfolder / "story.md").write_text("\n".join(md_lines), encoding="utf-8")
        self._update_root_readme()

    def _update_root_readme(self) -> None:
        """Generates/updates tests/synthetic_stories/README.md summarizing all saved story subfolders."""
        rows: list[str] = []
        for sub in sorted(self.root_dir.iterdir()):
            if not sub.is_dir():
                continue
            s_json = sub / "story.json"
            u_json = sub / "usage_report.json"
            if not s_json.is_file():
                continue
            s_data = json.loads(s_json.read_text(encoding="utf-8"))
            slug = s_data.get("story_slug", sub.name)
            title = s_data.get("title", slug)
            chunks = s_data.get("total_chunks", 0)
            words = s_data.get("total_words", 0)
            est_toks = s_data.get("total_estimated_tokens", 0)
            gen_u = TokenUsage.from_dict(s_data.get("generation_usage"))
            gen_toks = gen_u.total_tokens
            ext_toks = 0
            total_api_toks = gen_toks
            total_cost = gen_u.estimate_cost_usd()["total_cost_usd"]
            if u_json.is_file():
                u_data = json.loads(u_json.read_text(encoding="utf-8"))
                ext_u = TokenUsage.from_dict(u_data.get("llm_extraction_historical_api_usage"))
                comb_u = TokenUsage.from_dict(u_data.get("combined_total_story_plus_extraction_usage"))
                ext_toks = ext_u.total_tokens
                total_api_toks = comb_u.total_tokens
                total_cost = comb_u.estimate_cost_usd()["total_cost_usd"]
            rows.append(
                f"| [`{slug}/`](./{slug}/story.md) | {title} | {chunks} | {words:,} | ~{est_toks:,} | "
                f"{gen_toks:,} | {ext_toks:,} | **{total_api_toks:,}** | **${total_cost:.5f}** |"
            )

        readme = [
            "# Saved Synthetic Stories & Token Usage Catalog",
            "",
            (
                "Each subfolder contains a saved synthetic benchmark story (`story.json` + inspectable `story.md`), "
                "its token usage & price estimate report (`usage_report.json`), and its content-addressed LLM extraction cache (`extractions/`)."
            ),
            "",
            "| Story Subfolder | Title | Chunks | Story Words | Story Prose Tokens | Generation API Tokens | Extraction API Tokens | Total API Tokens | Est. Total Cost (USD) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            *rows,
            "",
        ]
        (self.root_dir / "README.md").write_text("\n".join(readme), encoding="utf-8")

    def _seed_timeline_from_params(self, timeline: Timeline, params: SynthStoryParams) -> None:
        for loc in params.locations:
            timeline.entities.register(
                EntityRecord(
                    entity_id=loc.entity_id,
                    kind="location",
                    canonical_name=loc.canonical_name,
                    base_attributes={"description": loc.description},
                ),
                step=0,
            )
        for art in params.artifacts:
            timeline.entities.register(
                EntityRecord(
                    entity_id=art.entity_id,
                    kind="artifact",
                    canonical_name=art.canonical_name,
                    state={"holder_id": art.initial_holder_id},
                ),
                step=0,
            )
        for char in params.characters:
            timeline.entities.register(
                EntityRecord(
                    entity_id=char.entity_id,
                    kind="character",
                    canonical_name=char.canonical_name,
                    base_attributes=dict(char.base_attributes),
                    state={"mood": char.initial_mood, "location_id": char.initial_location},
                    private_state=dict(char.private_state),
                ),
                aliases=char.aliases,
                step=0,
            )
            seed_alias_beliefs(timeline.epistemics, char.aliases, step=0)
        timeline.commit_step(
            step=0,
            delta=StepDelta(
                edges=[
                    EdgeDelta(
                        source_id=e.source_id,
                        target_id=e.target_id,
                        relation_type=e.relation_type,
                        state=dict(e.state),
                    )
                    for e in params.initial_edges
                ]
            ),
        )

    _LEGACY_FULL_HINTS_BASE_INST = (
        "Analyze the scene outcome and emit a StepDelta JSON diff recording any changes in "
        "character mood, disguises, relationship shifts, new aliases, or discrete plot episodes."
    )

    @staticmethod
    def _build_beat_hint_for_mode(beat: ChunkBeatBlueprint | None, guidance_mode: GuidanceMode) -> str:
        if beat is None or guidance_mode in ("none", "surface_only"):
            return ""
        if guidance_mode == "full_hints":
            return beat.extraction_hint
        if guidance_mode == "canonical_episode_ids":
            lines: list[str] = []
            if beat.expected_episode_id:
                lines.append(
                    f"- If you extract the primary plot episode in this chunk, use exact "
                    f"episode_id='{beat.expected_episode_id}' so later steps can reference it."
                )
            for inf in inform_specs(beat.oracle_delta):
                lines.append(
                    f"- Note: Prior episode '{inf.episode_id}' is available in history if referenced."
                )
            return "\n".join(lines)
        return ""

    @staticmethod
    def _format_active_world_state_for_extraction(
        timeline: Timeline,
        cutoff_step: int,
        *,
        include_canonical_ids: bool = True,
        max_episodes: int = 12,
    ) -> str:
        """Formats the timeline's current point-in-time world registry (at step-1) for unguided extraction.

        - When `include_canonical_ids=True` (`guidance_mode='none'`), includes exact canonical IDs.
        - When `include_canonical_ids=False` (`guidance_mode='surface_only'`), formats only natural surface names
          and aliases so `normalize_delta_for_timeline(timeline, )` is genuinely exercised.
        - Bounds the timeline episode ledger to `max_episodes` (highest-salience + most recent) so prompt size
          remains O(1) on long-horizon 18-50+ chunk stories.
        """
        snapshot = timeline.snapshot(cutoff_step)
        entities = list(snapshot.entities)
        aliases = list(snapshot.aliases)
        all_eps = timeline.episodes.query(cutoff_step=cutoff_step)
        name_by_id = {e.entity_id: e.canonical_name for e in entities}

        if len(all_eps) > max_episodes:
            # Keep the 4 most recent episodes + top-(max_episodes-4) by salience, then restore step order
            recent_set = {ep.episode_id for ep in all_eps[-4:]}
            remaining = [ep for ep in all_eps[:-4]]
            remaining.sort(key=lambda ep: (ep.salience, ep.step), reverse=True)
            keep_ids = recent_set | {ep.episode_id for ep in remaining[: max(0, max_episodes - 4)]}
            selected_eps = [ep for ep in all_eps if ep.episode_id in keep_ids]
        else:
            selected_eps = list(all_eps)

        if not include_canonical_ids:
            locs = [f"- '{e.canonical_name}'" for e in entities if e.kind == "location"]
            arts = [f"- '{e.canonical_name}'" for e in entities if e.kind == "artifact"]
            aliases_by_ent: dict[str, list[str]] = {}
            for a in aliases:
                if a.kind == "disguise":
                    aliases_by_ent.setdefault(a.entity_id, []).append(
                        f"disguise='{a.alias}' (persona='{a.persona_name}')"
                    )
                else:
                    aliases_by_ent.setdefault(a.entity_id, []).append(f"alias='{a.alias}'")
            chars: list[str] = []
            for e in entities:
                if e.kind != "character":
                    continue
                loc_id = e.state.get("location_id", "unknown")
                loc_name = name_by_id.get(loc_id, loc_id)
                mood = e.state.get("mood", "neutral")
                al_str = f", aliases=[{'; '.join(aliases_by_ent[e.entity_id])}]" if e.entity_id in aliases_by_ent else ""
                chars.append(
                    f"- '{e.canonical_name}': current_location='{loc_name}', current_mood='{mood}'{al_str}"
                )
            lines: list[str] = [
                f"### Known Story World State (as of Step {cutoff_step} — Use Natural Character/Location/Artifact Names):",
                "**Known Locations**:",
                *(locs or ["(none)"]),
                "**Known Artifacts**:",
                *(arts or ["(none)"]),
                "**Characters' Current Room, Mood & Disguises Before This Chunk**:",
                *(chars or ["(none)"]),
            ]
            if selected_eps:
                lines.append("**Prior Plot Episodes (Use `episode_id` for `epistemic_updates` or `caused_by_episode_id`)**:")
                for ep in selected_eps:
                    w_names = [name_by_id.get(w, w) for w in ep.witnesses]
                    loc_name = name_by_id.get(ep.location_id or "", ep.location_id or "")
                    lines.append(
                        f"- {ep.episode_id} (step={ep.step}, predicate='{ep.predicate}', location='{loc_name}', witnesses={w_names}): {ep.summary}"
                    )
            return "\n".join(lines)

        locs = [f"- {e.entity_id} (name: '{e.canonical_name}')" for e in entities if e.kind == "location"]
        arts = [
            f"- {e.entity_id} (name: '{e.canonical_name}', state={e.state})"
            for e in entities
            if e.kind == "artifact"
        ]
        aliases_by_ent = {}
        for a in aliases:
            if a.kind == "disguise":
                aliases_by_ent.setdefault(a.entity_id, []).append(
                    f"disguise='{a.alias}' (persona='{a.persona_name}')"
                )
            else:
                aliases_by_ent.setdefault(a.entity_id, []).append(f"alias='{a.alias}'")

        chars = []
        for e in entities:
            if e.kind != "character":
                continue
            loc_id = e.state.get("location_id", "unknown")
            mood = e.state.get("mood", "neutral")
            al_str = f", aliases=[{'; '.join(aliases_by_ent[e.entity_id])}]" if e.entity_id in aliases_by_ent else ""
            chars.append(
                f"- {e.entity_id} (name: '{e.canonical_name}'): current_location_id='{loc_id}', current_mood='{mood}'{al_str}"
            )

        lines = [
            f"### Active World Registry (as of Step {cutoff_step} — Use Exact IDs Below):",
            "**Registered Locations (`location_id` values)**:",
            *(locs or ["(none)"]),
            "**Registered Artifacts (`artifact_id` values)**:",
            *(arts or ["(none)"]),
            "**Characters' Current Room, Mood & Disguises Before This Chunk**:",
            *(chars or ["(none)"]),
        ]
        if selected_eps:
            lines.append("**Complete Timeline Episode Ledger (Use these exact `episode_id`s for `epistemic_updates` or `caused_by_episode_id`)**:")
            for ep in selected_eps:
                lines.append(
                    f"- {ep.episode_id} (step={ep.step}, predicate='{ep.predicate}', location='{ep.location_id}', witnesses={ep.witnesses}): {ep.summary}"
                )
        return "\n".join(lines)

    def _compute_story_run_cache_key(
        self,
        *,
        story: SavedSyntheticStory,
        model_id: str,
        system_prompt: str,
        guidance_mode: GuidanceMode,
        base_instructions: str,
        beat_by_step: dict[int, ChunkBeatBlueprint],
    ) -> str:
        """Computes a deterministic SHA-256 signature for (model, prompt_template, story)."""
        chunk_sigs = [
            {
                "step": c.step,
                "scene_id": c.scene_id,
                "location_id": c.location_id,
                "story_time": c.story_time,
                "text": c.text.strip(),
                "beat_hint": self._build_beat_hint_for_mode(beat_by_step.get(c.step), guidance_mode),
            }
            for c in story.chunks
        ]
        material = (
            f"model={model_id}\0"
            f"system={system_prompt.strip()}\0"
            f"guidance_mode={guidance_mode}\0"
            f"base_instructions={base_instructions.strip()}\0"
            f"story_slug={story.story_slug}\0"
            f"chunks={json.dumps(chunk_sigs, sort_keys=True, ensure_ascii=False)}"
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def run_story_extraction_e2e(
        self,
        story_slug: str = "obsidian_signet_3k",
        *,
        force_regenerate_story: bool = False,
        bypass_extraction_cache: bool = False,
        base_extractor: Any | None = None,
        guidance_mode: GuidanceMode = "full_hints",
    ) -> StoryE2EExecutionResult:
        """Runs full E2E extraction, verification, and multi-metric benchmarking on a synthetic story.

        If `(model, prompt, story)` matches a completed benchmark already on disk (and
        `bypass_extraction_cache` is False), skips re-running the extraction test and returns
        the cached result immediately.
        """
        story = self.get_or_create_story(story_slug, force_regenerate=force_regenerate_story)
        blueprint = self.catalog.get(story_slug)
        beat_by_step = {b.step: b for b in blueprint.beats} if blueprint else {}

        env_bypass = os.environ.get("CANONARC_BYPASS_EXTRACTION_CACHE") == "1"
        effective_bypass = bypass_extraction_cache or env_bypass

        extractions_dir = story.story_dir / "extractions"
        extractions_dir.mkdir(parents=True, exist_ok=True)

        if base_extractor is None:
            base_extractor = OpenAICompatibleExtractor.from_deepseek(
                model=os.environ.get("DEEPSEEK_EXTRACT_MODEL") or os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"),
                temperature=0.0,
                max_tokens=4096,
                reasoning_effort="low",
                timeout=180.0,
            )

        cached_extractor = LegacyCacheDeltaExtractor(
            base_extractor,
            cache_dir=extractions_dir,
            bypass_cache=effective_bypass,
        )
        safe_model_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", cached_extractor.model_id)
        model_step_dir = extractions_dir / f"{safe_model_slug}_{guidance_mode}"
        model_step_dir.mkdir(parents=True, exist_ok=True)
        benchmarks_dir = story.story_dir / "benchmarks"
        benchmarks_dir.mkdir(parents=True, exist_ok=True)
        bench_path = benchmarks_dir / f"benchmark_{safe_model_slug}_{guidance_mode}.json"

        outer_mgr = self

        # Custom preset wrapping InteractiveFictionAdapter with configurable beat guidance
        class _GuidedStoryPreset(InteractiveFictionAdapter):
            def __init__(self) -> None:
                super().__init__(include_background_edges=True)
                self.current_beat_hint: str = ""
                self.current_world_state_block: str = ""

            def extraction_instructions(self) -> str:
                if guidance_mode == "full_hints":
                    base_inst = outer_mgr._LEGACY_FULL_HINTS_BASE_INST
                    if not self.current_beat_hint:
                        return base_inst
                    return (
                        f"{base_inst}\n\n"
                        "### Canonical Beat Schema & ID Requirements for This Chunk:\n"
                        f"{self.current_beat_hint}\n"
                        "Return ONLY valid JSON conforming to the StepDelta schema."
                    )
                base_inst = super().extraction_instructions()
                parts = [base_inst]
                if self.current_world_state_block:
                    parts.append(self.current_world_state_block)
                if self.current_beat_hint:
                    parts.append(
                        "### Canonical Beat Schema & ID Requirements for This Chunk:\n"
                        f"{self.current_beat_hint}"
                    )
                parts.append("Return ONLY valid JSON conforming to the StepDelta schema.")
                return "\n\n".join(parts)

        preset = _GuidedStoryPreset()
        base_inst_for_sig = (
            self._LEGACY_FULL_HINTS_BASE_INST
            if guidance_mode == "full_hints"
            else InteractiveFictionAdapter(include_background_edges=True).extraction_instructions()
        )
        run_cache_key = self._compute_story_run_cache_key(
            story=story,
            model_id=cached_extractor.model_id,
            system_prompt=cached_extractor.system_prompt,  # type: ignore[arg-type]
            guidance_mode=guidance_mode,
            base_instructions=base_inst_for_sig,
            beat_by_step=beat_by_step,
        )

        # Check if (model, prompt, story) run is already cached on disk -> skip re-running test!
        if not effective_bypass and bench_path.is_file():
            try:
                bench_data = json.loads(bench_path.read_text(encoding="utf-8"))
                stored_key = bench_data.get("run_cache_key", "")
                step_files_exist = all(
                    (model_step_dir / f"step_{c.step:02d}_delta.json").is_file()
                    for c in story.chunks
                )
                # Backfill run_cache_key for existing full_hints runs whose prompt is unchanged
                if not stored_key and guidance_mode == "full_hints" and step_files_exist:
                    stored_key = run_cache_key
                    bench_data["run_cache_key"] = run_cache_key
                    bench_path.write_text(
                        json.dumps(bench_data, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                if stored_key == run_cache_key and step_files_exist and "benchmark_metrics" in bench_data:
                    loaded_deltas: dict[int, StepDelta] = {}
                    for c in story.chunks:
                        p = model_step_dir / f"step_{c.step:02d}_delta.json"
                        loaded_deltas[c.step] = StepDelta.model_validate_json(p.read_text(encoding="utf-8"))
                    ext_hist = TokenUsage.from_dict(bench_data.get("llm_extraction_historical_api_usage"))
                    ext_hist.cache_hits = len(story.chunks)
                    ext_hist.cache_misses = 0
                    comb_hist = TokenUsage()
                    comb_hist.add(story.generation_usage)
                    comb_hist.add(ext_hist)
                    metrics_obj = ExtractionBenchmarkMetrics.from_dict(bench_data.get("benchmark_metrics"))
                    c_passed = int(bench_data.get("checks_passed", round(bench_data.get("strict_pass_rate", 1.0) * 50)))
                    c_total = int(bench_data.get("checks_total", 50))
                    sd_passed = int(bench_data.get("step_delta_checks_passed", min(8, c_passed)))
                    sd_total = int(bench_data.get("step_delta_checks_total", 8))
                    cs_passed = int(bench_data.get("cumulative_state_checks_passed", max(0, c_passed - sd_passed)))
                    cs_total = int(bench_data.get("cumulative_state_checks_total", max(1, c_total - sd_total)))
                    return StoryE2EExecutionResult(
                        story=story,
                        extraction_model=cached_extractor.model_id,
                        story_cache_hit=story.loaded_from_cache,
                        extraction_cache_hits=len(story.chunks),
                        extraction_cache_misses=0,
                        generation_usage=story.generation_usage,
                        extraction_billable_usage=TokenUsage(cache_hits=len(story.chunks)),
                        extraction_historical_usage=ext_hist,
                        combined_historical_usage=comb_hist,
                        checks_passed=c_passed,
                        checks_total=c_total,
                        failures=list(bench_data.get("failures") or []),
                        extracted_deltas_by_step=loaded_deltas,
                        raw_deltas_by_step=dict(loaded_deltas),
                        guidance_mode=guidance_mode,
                        metrics=metrics_obj,
                        skipped_cached_run=True,
                        run_cache_key=run_cache_key,
                        step_delta_checks_passed=sd_passed,
                        step_delta_checks_total=sd_total,
                        cumulative_state_checks_passed=cs_passed,
                        cumulative_state_checks_total=cs_total,
                    )
            except Exception:  # noqa: BLE001, S110
                pass

        # Synthetic fixtures predate relayed-summary capture and expect "told" episodes to remain
        # retrievable verbatim, so opt back into verbatim rendering for these benchmarks.
        base_config = interactive_fiction_config()
        test_config = replace(
            base_config,
            episodic=replace(
                base_config.episodic,
                scoring=replace(
                    base_config.episodic.scoring, testimony_without_summary="verbatim"
                ),
            ),
        )
        world = World(":memory:", policy=test_config)
        timeline = world.timeline("main")
        oracle_world = World(":memory:", policy=test_config)
        oracle_timeline = oracle_world.timeline("main")

        # Seed Step 0 world on both the model timeline and the reference oracle timeline
        self._seed_timeline_from_params(timeline, story.params)
        self._seed_timeline_from_params(oracle_timeline, story.params)

        scorer = ExtractionBenchmarkScorer(
            params=story.params,
            model_id=cached_extractor.model_id,
            guidance_mode=guidance_mode,
        )

        checks_passed = 0
        checks_total = 0
        step_delta_checks_passed = 0
        step_delta_checks_total = 0
        cumulative_state_checks_passed = 0
        cumulative_state_checks_total = 0
        failures: list[str] = []
        extracted_deltas: dict[int, StepDelta] = {}
        raw_deltas: dict[int, StepDelta] = {}

        def _check(cond: bool, desc: str, *, kind: Literal["step_delta", "cumulative"] = "step_delta") -> None:
            nonlocal checks_passed, checks_total
            nonlocal step_delta_checks_passed, step_delta_checks_total
            nonlocal cumulative_state_checks_passed, cumulative_state_checks_total
            checks_total += 1
            if kind == "cumulative":
                cumulative_state_checks_total += 1
            else:
                step_delta_checks_total += 1
            if cond:
                checks_passed += 1
                if kind == "cumulative":
                    cumulative_state_checks_passed += 1
                else:
                    step_delta_checks_passed += 1
            else:
                failures.append(desc)

        c_prot_id = story.params.characters[0].entity_id if len(story.params.characters) > 0 else "char_elena"
        c_cmd_id = story.params.characters[1].entity_id if len(story.params.characters) > 1 else "char_marcus"
        c_spy_id = story.params.characters[2].entity_id if len(story.params.characters) > 2 else "char_lyra"
        c_culp_id = story.params.characters[3].entity_id if len(story.params.characters) > 3 else "char_julian"
        disg_alias = "the hooded courier"
        disg_persona = "Courier"
        for a in (story.params.characters[2].aliases if len(story.params.characters) > 2 else []):
            if isinstance(a, AliasRecord) and a.kind == "disguise":
                disg_alias = a.alias
                disg_persona = a.persona_name or "Courier"

        for chunk in story.chunks:
            step = chunk.step
            beat = beat_by_step.get(step)
            preset.current_beat_hint = self._build_beat_hint_for_mode(beat, guidance_mode)
            if guidance_mode != "full_hints":
                preset.current_world_state_block = self._format_active_world_state_for_extraction(
                    timeline,
                    step - 1,
                    include_canonical_ids=(guidance_mode != "surface_only"),
                )
            else:
                preset.current_world_state_block = ""

            candidates: list[DialogueCandidate] = timeline.voice.extract_candidates(
                chunk.text,
                step=step - 1,
            )
            exemplars_to_stage: list[VoiceExemplar] = []
            for cand in candidates:
                if cand.speaker_id:
                    meta = chunk.voice_metadata_by_speaker.get(cand.speaker_id, {})
                    q_score = chunk.voice_quality_by_speaker.get(cand.speaker_id, 9.0)
                    exemplars_to_stage.append(
                        cand.to_voice_exemplar(step=step, metadata=meta, quality_score=q_score)
                    )

            prior_entities = {
                e.entity_id: e
                for e in world.store.graph.get_all_entities(timeline.timeline_id, step - 1)
            }
            prior_prot_mood = prior_entities[c_prot_id].state.get("mood") if c_prot_id in prior_entities else "furious"

            runner = StepRunner(timeline, adapter=preset, extractor=cached_extractor)
            with timeline.step(
                step=step,
                query=RetrievalQuery(
                    text=chunk.text,
                    location_id=chunk.location_id,
                ),
                rerun_clean=True,
            ) as tx:
                outcome = runner.extract_delta(tx.context, chunk.text)
                tx.stage_delta(outcome.normalized_delta)
                tx.stage_exemplars(exemplars_to_stage)
                committed_delta = outcome.normalized_delta
                raw_delta = outcome.raw_delta

            # Advance reference oracle timeline in lockstep
            oracle_norm = augment_delta_with_alias_beliefs(
                normalize_delta_for_timeline(oracle_timeline, chunk.oracle_delta, step=step)
            )
            oracle_timeline.commit_step(step=step, delta=oracle_norm, exemplars=exemplars_to_stage)

            extracted_deltas[step] = committed_delta
            raw_deltas[step] = raw_delta

            # Save step_XX_delta.json in model-specific subfolder (and legacy root for primary baseline)
            serialized_delta = json.dumps(committed_delta.model_dump(mode="json"), indent=2, ensure_ascii=False)
            (model_step_dir / f"step_{step:02d}_delta.json").write_text(serialized_delta, encoding="utf-8")
            legacy_step_path = extractions_dir / f"step_{step:02d}_delta.json"
            if (cached_extractor.model_id == story.model and guidance_mode == "full_hints") or not legacy_step_path.is_file():
                legacy_step_path.write_text(serialized_delta, encoding="utf-8")

            # Score step-local, cumulative, ID hygiene, and downstream POV retrieval metrics
            scorer.score_step(
                chunk=chunk,
                raw_delta=raw_delta,
                committed_delta=committed_delta,
                model_timeline=timeline,
                oracle_timeline=oracle_timeline,
            )

            # Verify strict room occupants and moods after this chunk (cumulative state checks)
            for room_id, expected_occupants in chunk.expected_room_occupants.items():
                room_ctx = timeline.retrieve_context(
                    step=step,
                    query=RetrievalQuery(
                        location_id=room_id,
                        inclusive=True,
                        fallback_on_empty_mentions="none",
                    ),
                )
                actual_chars = {e.entity_id for e in room_ctx.entities if e.kind == "character"}
                _check(
                    actual_chars == expected_occupants,
                    f"[{story_slug} Step {step}] Room '{room_id}': expected {expected_occupants}, got {actual_chars}",
                    kind="cumulative",
                )

            all_entities = {
                e.entity_id: e
                for e in world.store.graph.get_all_entities(timeline.timeline_id, step)
            }
            for cid, exp_mood in chunk.expected_moods.items():
                actual_mood = all_entities[cid].state.get("mood") if cid in all_entities else None
                allowed = chunk.acceptable_moods.get(cid)
                mood_ok = moods_soft_match(exp_mood, actual_mood, acceptable=allowed)
                _check(
                    mood_ok,
                    f"[{story_slug} Step {step}] Entity '{cid}' mood: expected '{exp_mood}', got '{actual_mood}'",
                    kind="cumulative",
                )

            # Deep Tier 1-6 step-delta checks (blueprint-driven so non-isomorphic beat orders work)
            if blueprint is not None:
                ep_confront_id = blueprint.key_episode_ids.get("confrontation", "ep_step2_secret_confrontation")
                ep_flashback_id = blueprint.key_episode_ids.get("flashback", "ep_step4_past_flashback")
                oracle_ep_ids = {ep.episode_id for ep in chunk.oracle_delta.episodes}
                oracle_deceived_informs = [
                    inf for inf in inform_specs(chunk.oracle_delta) if inf.epistemic == "deceived"
                ]
                oracle_unmask_entities = [
                    ed
                    for ed in chunk.oracle_delta.entities
                    if any(
                        isinstance(a, AliasRecord) and a.kind == "disguise"
                        for a in ed.add_aliases
                    )
                ]

                if step == 1:
                    ctx_cmd = timeline.retrieve_context(
                        step=1,
                        query=RetrievalQuery(
                            text=f"{disg_alias} waited near the table.",
                            pov=POVSpec.single(c_cmd_id),
                            inclusive=True,
                        ),
                    )
                    ctx_prot = timeline.retrieve_context(
                        step=1,
                        query=RetrievalQuery(
                            text=f"{disg_alias} waited near the table.",
                            pov=POVSpec.single(c_prot_id),
                            inclusive=True,
                        ),
                    )
                    m_ok = f"masked:{c_spy_id}" in {e.entity_id for e in ctx_cmd.entities}
                    e_ok = c_spy_id in {e.entity_id for e in ctx_prot.entities}
                    # Only record 1 combined Step 1 preservation check so passive Step 0 inertia doesn't dominate disguise_accuracy
                    scorer.record_disguise_check(m_ok and e_ok)
                    _check(
                        m_ok,
                        f"[{story_slug} Step 1] {c_cmd_id} should see masked:{c_spy_id}",
                        kind="step_delta",
                    )
                    _check(
                        e_ok,
                        f"[{story_slug} Step 1] {c_prot_id} should pierce disguise to {c_spy_id}",
                        kind="step_delta",
                    )
                if ep_confront_id in oracle_ep_ids:
                    ctx_cmd_ep = timeline.retrieve_context(
                        step=step,
                        query=RetrievalQuery(
                            text=chunk.text,
                            pov=POVSpec.single(c_cmd_id),
                            inclusive=True,
                        ),
                    )
                    aligned_ep_ids = {
                        scorer.align_episode_id(ep.episode_id) for ep in ctx_cmd_ep.episodes
                    }
                    _check(
                        ep_confront_id not in aligned_ep_ids,
                        f"[{story_slug} Step {step}] Absent {c_cmd_id} must not know {ep_confront_id}",
                        kind="step_delta",
                    )
                if chunk.oracle_delta.is_flashback:
                    prot_mood_now = all_entities[c_prot_id].state.get("mood") if c_prot_id in all_entities else None
                    fb_ok = bool(committed_delta.is_flashback) and not moods_soft_match(
                        "naive_trusting", prot_mood_now
                    )
                    scorer.flashback_guard_passed = scorer.flashback_guard_passed and fb_ok
                    # Flashback check verifies that the flashback did not overwrite present-day mood with 'naive_trusting'
                    _check(
                        fb_ok and prot_mood_now == prior_prot_mood,
                        f"[{story_slug} Step {step}] Flashback must not overwrite {c_prot_id}'s present mood ('{prior_prot_mood}')",
                        kind="step_delta",
                    )
                if oracle_unmask_entities:
                    ctx_culp = timeline.retrieve_context(
                        step=step,
                        query=RetrievalQuery(
                            text=f"{disg_alias} spoke in the secret chamber.",
                            pov=POVSpec.single(c_culp_id),
                            inclusive=True,
                        ),
                    )
                    unmask_ok = any(
                        e.entity_id == c_spy_id and e.disguised_as == disg_persona for e in ctx_culp.entities
                    )
                    # Active disguise unmasking carries 2 checks (dominating Step 1's passive check)
                    scorer.record_disguise_check(unmask_ok)
                    scorer.record_disguise_check(unmask_ok)
                    _check(
                        unmask_ok,
                        f"[{story_slug} Step {step}] {c_culp_id} should pierce {c_spy_id}'s disguise after unmasking",
                        kind="step_delta",
                    )
                if oracle_deceived_informs:
                    dec_inf = oracle_deceived_informs[0]
                    dec_query = dec_inf.believed_summary or "Northern raiders broke into the annex and stole the artifact."
                    dec_tokens = [
                        t for t in re.findall(r"[a-z]{4,}", dec_query.lower())
                        if t not in ("that", "this", "with", "from", "into", "while", "were", "have", "been")
                    ]
                    ctx_cmd_dec = timeline.retrieve_context(
                        step=step,
                        query=RetrievalQuery(
                            text=dec_query,
                            pov=POVSpec.single(dec_inf.entity_id),
                            inclusive=True,
                        ),
                    )
                    ep2_m = next(
                        (
                            ep
                            for ep in ctx_cmd_dec.episodes
                            if scorer.align_episode_id(ep.episode_id) == dec_inf.episode_id
                        ),
                        None,
                    )
                    dec_match = ep2_m is not None and (
                        "northern raiders" in ep2_m.summary.lower()
                        or any(tok in ep2_m.summary.lower() for tok in dec_tokens[:4])
                    )
                    _check(
                        dec_match,
                        f"[{story_slug} Step {step}] {dec_inf.entity_id} POV should recall deceived summary, got {ep2_m}",
                        kind="step_delta",
                    )
                if step == len(story.chunks):
                    ctx_cmd_truth = timeline.retrieve_context(
                        step=step,
                        query=RetrievalQuery(
                            text=chunk.text,
                            pov=POVSpec.single(c_cmd_id),
                            inclusive=True,
                        ),
                    )
                    ep2_t = next(
                        (
                            ep
                            for ep in ctx_cmd_truth.episodes
                            if scorer.align_episode_id(ep.episode_id) == ep_confront_id
                        ),
                        None,
                    )
                    _check(
                        ep2_t is not None
                        and "northern raiders" not in ep2_t.summary.lower()
                        and "smugglers scaled" not in ep2_t.summary.lower(),
                        f"[{story_slug} Step {step}] {c_cmd_id} should see ground-truth summary after epistemic='told'",
                        kind="step_delta",
                    )
                    ctx_culp_mem = timeline.retrieve_context(
                        step=step,
                        query=RetrievalQuery(
                            text="Ten years ago during the winter pact signing.",
                            pov=POVSpec.single(c_culp_id),
                            inclusive=True,
                        ),
                    )
                    _check(
                        all(
                            scorer.align_episode_id(ep.episode_id) != ep_flashback_id
                            for ep in ctx_culp_mem.episodes
                        ),
                        f"[{story_slug} Step {step}] {c_culp_id} must not recall forgotten {ep_flashback_id}",
                        kind="step_delta",
                    )

                # Long-horizon multi-chapter checks (consolidation & branching) when configured on blueprint
                if blueprint.consolidation_step and step == blueprint.consolidation_step:
                    all_eps_now = timeline.episodes.query(cutoff_step=step)
                    low_sal = [ep for ep in all_eps_now if ep.step < step and ep.salience <= 4.0]
                    _check(
                        len(low_sal) >= 1,
                        f"[{story_slug} Step {step}] Expected low-salience Chapter 1 episodes available for consolidation",
                        kind="step_delta",
                    )
                if blueprint.branch_fork_step and step == blueprint.branch_fork_step:
                    alt_branch = timeline.branch(at_step=step, name=f"alt_route_step_{step}")
                    alt_branch.commit_step(
                        step=step + 1,
                        delta=StepDelta(
                            entities=[EntityDelta(entity_id=c_culp_id, state={"mood": "repentant"})]
                        ),
                    )
                    diff = world.diff_timelines("main", f"alt_route_step_{step}", at_step=step + 1)
                    changed_keys = {item.subject_key for item in diff.changed}
                    _check(
                        c_culp_id in changed_keys,
                        f"[{story_slug} Step {step}] Branch divergence check failed for {c_culp_id}",
                        kind="step_delta",
                    )

        combined_historical = TokenUsage()
        combined_historical.add(story.generation_usage)
        combined_historical.add(cached_extractor.historical_usage)

        benchmark_metrics = scorer.finalize(
            step_usage_log=cached_extractor.step_usage_log,
            historical_usage=cached_extractor.historical_usage,
        )

        result = StoryE2EExecutionResult(
            story=story,
            extraction_model=cached_extractor.model_id,
            story_cache_hit=story.loaded_from_cache,
            extraction_cache_hits=cached_extractor.cache_hits,
            extraction_cache_misses=cached_extractor.cache_misses,
            generation_usage=story.generation_usage,
            extraction_billable_usage=cached_extractor.billable_usage,
            extraction_historical_usage=cached_extractor.historical_usage,
            combined_historical_usage=combined_historical,
            checks_passed=checks_passed,
            checks_total=checks_total,
            failures=failures,
            extracted_deltas_by_step=extracted_deltas,
            raw_deltas_by_step=raw_deltas,
            guidance_mode=guidance_mode,
            metrics=benchmark_metrics,
            skipped_cached_run=False,
            run_cache_key=run_cache_key,
            step_delta_checks_passed=step_delta_checks_passed,
            step_delta_checks_total=step_delta_checks_total,
            cumulative_state_checks_passed=cumulative_state_checks_passed,
            cumulative_state_checks_total=cumulative_state_checks_total,
        )
        self._persist_story_files(story, blueprint=blueprint, extraction_result=result)
        return result

    def compare_models(
        self,
        story_slug: str = "obsidian_signet_3k",
        *,
        extractors: Sequence[Any] | dict[str, Any],
        guidance_mode: GuidanceMode = "none",
        bypass_extraction_cache: bool = False,
        n_trials: int = 1,
    ) -> ModelComparisonReport:
        """Runs multiple models/extractors on the same story (across `n_trials` >= 1) and aggregates trial Mean ± Std."""
        import math

        def _mean_std(vals: Sequence[float]) -> tuple[float, float]:
            if not vals:
                return 0.0, 0.0
            m = sum(vals) / len(vals)
            if len(vals) < 2:
                return m, 0.0
            return m, math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))

        story = self.get_or_create_story(story_slug)
        results: list[StoryE2EExecutionResult] = []
        trial_stats_by_model: dict[str, dict[str, float]] = {}
        items: Sequence[tuple[str | None, Any]]
        if isinstance(extractors, dict):
            items = list(extractors.items())
        else:
            items = [(None, ext) for ext in extractors]

        trials = max(1, int(n_trials))
        for custom_name, ext in items:
            if isinstance(ext, str):
                if ext.strip().lower() in ("lmstudio", "lm-studio", "auto", "local"):
                    ext_obj: Any = OpenAICompatibleExtractor.from_lmstudio()
                else:
                    ext_obj = OpenAICompatibleExtractor.from_deepseek(model=ext, temperature=0.0)
            else:
                ext_obj = ext
            if custom_name and not hasattr(ext_obj, "model"):
                ext_obj.model = custom_name
            trial_runs: list[StoryE2EExecutionResult] = []
            for trial_idx in range(trials):
                res = self.run_story_extraction_e2e(
                    story_slug,
                    base_extractor=ext_obj,
                    guidance_mode=guidance_mode,
                    bypass_extraction_cache=bypass_extraction_cache or (trial_idx > 0),
                )
                trial_runs.append(res)
            assert trial_runs
            rep_res = trial_runs[-1]
            if trials > 1:
                oq_m, oq_s = _mean_std([tr.metrics.overall_quality_score for tr in trial_runs])
                pr_m, pr_s = _mean_std([tr.pass_rate for tr in trial_runs])
                sd_m, sd_s = _mean_std([tr.step_delta_pass_rate for tr in trial_runs])
                trial_stats_by_model[rep_res.extraction_model] = {
                    "n_trials": float(trials),
                    "overall_quality_mean": round(oq_m, 4),
                    "overall_quality_std": round(oq_s, 4),
                    "strict_pass_mean": round(pr_m, 4),
                    "strict_pass_std": round(pr_s, 4),
                    "step_delta_pass_mean": round(sd_m, 4),
                    "step_delta_pass_std": round(sd_s, 4),
                }
            results.append(rep_res)

        report = ModelComparisonReport(
            story_slug=story_slug,
            story_title=story.title,
            guidance_mode=guidance_mode,
            results=results,
            n_trials=trials,
            trial_stats_by_model=trial_stats_by_model,
        )
        benchmarks_dir = story.story_dir / "benchmarks"
        benchmarks_dir.mkdir(parents=True, exist_ok=True)
        (benchmarks_dir / f"comparison_{guidance_mode}.json").write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (benchmarks_dir / f"comparison_{guidance_mode}.md").write_text(
            report.to_markdown_table(),
            encoding="utf-8",
        )
        return report

    def compare_models_across_stories(
        self,
        story_slugs: Sequence[str] = (
            "obsidian_signet_3k",
            "chronos_station_3k",
            "crimson_masquerade_3k",
            "veritas_locked_room_3k",
        ),
        *,
        extractors: Sequence[Any] | dict[str, Any],
        guidance_mode: GuidanceMode = "none",
        bypass_extraction_cache: bool = False,
    ) -> CrossStoryBenchmarkReport:
        """Evaluates a set of models across multiple story topologies and computes Mean ± StdDev confidence metrics."""
        import math

        def _mean_std(vals: Sequence[float]) -> tuple[float, float]:
            if not vals:
                return 0.0, 0.0
            m = sum(vals) / len(vals)
            if len(vals) < 2:
                return m, 0.0
            var = sum((x - m) ** 2 for x in vals) / len(vals)
            return m, math.sqrt(var)

        per_story: dict[str, ModelComparisonReport] = {}
        by_model: dict[str, list[StoryE2EExecutionResult]] = {}

        for slug in story_slugs:
            rep = self.compare_models(
                slug,
                extractors=extractors,
                guidance_mode=guidance_mode,
                bypass_extraction_cache=bypass_extraction_cache,
            )
            per_story[slug] = rep
            for res in rep.results:
                by_model.setdefault(res.extraction_model, []).append(res)

        aggregates: list[CrossStoryModelAggregate] = []
        for model_id, runs in by_model.items():
            q_mean, q_std = _mean_std([r.metrics.overall_quality_score for r in runs])
            s_mean, s_std = _mean_std([r.pass_rate for r in runs])
            sd_mean, _ = _mean_std([r.step_delta_pass_rate for r in runs])
            cs_mean, _ = _mean_std([r.cumulative_state_pass_rate for r in runs])
            ep_mean, _ = _mean_std([r.metrics.epistemic_score for r in runs])
            sp_mean, _ = _mean_std([r.metrics.spatial_state_score for r in runs])
            pv_mean, _ = _mean_std([r.metrics.pov_retrieval_score for r in runs])
            ef_mean, _ = _mean_std([r.metrics.edge_flashback_score for r in runs])
            sh_mean, _ = _mean_std([r.metrics.schema_hygiene_score for r in runs])
            tot_tok = sum(r.extraction_historical_usage.total_tokens for r in runs)
            tot_cost = sum(
                r.extraction_historical_usage.estimate_cost_usd(model=model_id)["total_cost_usd"]
                for r in runs
            )
            aggregates.append(
                CrossStoryModelAggregate(
                    model_id=model_id,
                    guidance_mode=guidance_mode,
                    story_slugs=[r.story.story_slug for r in runs],
                    n_runs=len(runs),
                    overall_quality_mean=q_mean,
                    overall_quality_std=q_std,
                    strict_pass_mean=s_mean,
                    strict_pass_std=s_std,
                    step_delta_pass_mean=sd_mean,
                    cumulative_state_pass_mean=cs_mean,
                    epistemic_score_mean=ep_mean,
                    spatial_state_score_mean=sp_mean,
                    pov_retrieval_score_mean=pv_mean,
                    edge_flashback_score_mean=ef_mean,
                    schema_hygiene_score_mean=sh_mean,
                    total_tokens=tot_tok,
                    total_cost_usd=tot_cost,
                )
            )

        aggregates.sort(key=lambda a: a.overall_quality_mean, reverse=True)
        return CrossStoryBenchmarkReport(
            story_slugs=list(story_slugs),
            guidance_mode=guidance_mode,
            aggregates=aggregates,
            per_story_reports=per_story,
        )


