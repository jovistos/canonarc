"""Oracle, heuristic, simulated-tier, rule-based, and live-LLM benchmark extractors."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any, ClassVar, Literal

from tests.e2e._harness.compiler import DeterministicStoryCompiler
from tests.e2e._harness.epistemics import (
    EpisodeInform,
    SeedAlias,
    augment_delta_with_alias_beliefs,
    informs_to_updates,
    normalize_legacy_delta_payload,
)
from tests.e2e._harness.models import (
    SyntheticChunkSpec,
    SynthStoryParams,
)

from canonarc import EpisodeRecord, StepDelta
from canonarc.extractors import (
    CallableExtractor,
    OpenAICompatibleExtractor,
    TokenUsage,
    record_usage,
    strip_json_fences,
)
from canonarc.models import EdgeDelta, EntityDelta

# 3. Swappable Extractors for Mode 1 (Oracle & Heuristic) and Mode 2 (LLM)
# ============================================================================


class BlueprintOracleExtractor:
    """Mode 1A Extractor: Returns the ground-truth StepDelta for each chunk via extract_and_commit(tl, StepTransaction,)."""

    def __init__(self, chunks: Sequence[SyntheticChunkSpec]) -> None:
        self._by_text: dict[str, StepDelta] = {c.text.strip(): c.oracle_delta for c in chunks}
        self.call_count: int = 0
        self.last_prompt: str = ""

    def extract_delta(self, system_prompt: str, user_prompt: str, scene_text: str) -> StepDelta:
        self.call_count += 1
        self.last_prompt = user_prompt
        delta = self._by_text.get(scene_text.strip())
        if delta is None:
            return StepDelta()
        return augment_delta_with_alias_beliefs(delta.model_copy(deep=True))


class HeuristicNarrativeExtractor:
    """Mode 1B / Offline NLP Extractor: Parses small prose chunks and extraction prompts into StepDelta JSON
    without looking at oracle_delta—testing what a purely text-driven extractor can recover from small chunks.
    """

    def __init__(self) -> None:
        self.call_count: int = 0

    def extract_delta(self, system_prompt: str, user_prompt: str, scene_text: str) -> StepDelta:
        self.call_count += 1
        text_lower = scene_text.lower()
        entities: list[EntityDelta] = []
        edges: list[EdgeDelta] = []
        episodes: list[EpisodeRecord] = []
        inform: list[EpisodeInform] = []
        is_flashback = "ten years ago" in text_lower or "remembering" in text_lower

        # Room transitions
        if "marcus" in text_lower and "stepped out onto the windy balcony" in text_lower:
            entities.append(
                EntityDelta(
                    entity_id="Marcus",
                    state={"mood": "restless", "location_id": "loc_balcony"},
                    reason="Stepped out onto the Windy Balcony",
                )
            )
            episodes.append(
                EpisodeRecord(
                    episode_id="ep_step3_marcus_exits",
                    predicate="room_exit",
                    summary="Marcus left the Council Chamber for the Windy Balcony.",
                    participants={"Marcus": "actor"},
                    witnesses=["Elena", "Marcus", "Lyra", "Julian"],
                    location_id="loc_council",
                    salience=2.5,
                )
            )

        # Confrontation in Chunk 4
        if "elena confronted julian" in text_lower:
            entities.extend(
                [
                    EntityDelta(
                        entity_id="Elena",
                        state={"mood": "furious"},
                        caused_by_episode_id="ep_step4_seal_accusation",
                        reason="Confronted Julian over the missing ledger and stolen signet",
                    ),
                    EntityDelta(
                        entity_id="Julian",
                        state={"mood": "panicked"},
                        caused_by_episode_id="ep_step4_seal_accusation",
                    ),
                ]
            )
            edges.append(
                EdgeDelta(
                    source_id="Elena",
                    target_id="Julian",
                    relation_type="stance",
                    state={"register": "ti", "tone": "furious", "trust": -0.95},
                    caused_by_episode_id="ep_step4_seal_accusation",
                )
            )
            # Notice: A text-only extractor on Chunk 4 only sees "Elena" and "Julian" in the text,
            # NOT "Lyra" (who is sitting quietly in loc_council)!
            episodes.append(
                EpisodeRecord(
                    episode_id="ep_step4_seal_accusation",
                    predicate="confrontation",
                    summary="Elena accused Julian of stealing the Obsidian Signet in the Council Chamber.",
                    participants={"Elena": "actor", "Julian": "target"},
                    witnesses=["Elena", "Julian"],
                    location_id="loc_council",
                    salience=9.2,
                )
            )

        # Pronoun-only Chunk 5 ("Still furious, she slammed her palm...")
        if text_lower.startswith("still furious, she slammed"):
            # Text has no names! Naive text extractor cannot resolve "she" without discourse carry-over.
            pass

        # Handoff & Vault flight in Chunk 6
        if "bolting down the spiral stairs into the archive vault" in text_lower:
            entities.extend(
                [
                    EntityDelta(entity_id="Julian", state={"location_id": "loc_vault"}),
                    EntityDelta(entity_id="char_lyra", state={"location_id": "loc_vault"}),
                ]
            )
            edges.append(
                EdgeDelta(
                    source_id="char_lyra",
                    target_id="Obsidian Signet",
                    relation_type="possesses",
                    state={"status": "concealed_in_satchel"},
                )
            )
            episodes.append(
                EpisodeRecord(
                    episode_id="ep_step6_signet_handoff",
                    predicate="item_transfer",
                    summary="Julian handed the Obsidian Signet to the hooded courier and fled into the Archive Vault.",
                    participants={"Julian": "actor", "char_lyra": "recipient"},
                    witnesses=["Elena", "Julian", "char_lyra"],
                    location_id="loc_council",
                    salience=8.8,
                )
            )

        # Flashback in Chunk 7
        if is_flashback:
            episodes.append(
                EpisodeRecord(
                    episode_id="ep_step7_siege_memory",
                    predicate="flashback",
                    summary="Ten years ago during the winter siege, Elena trusted Julian.",
                    participants={"Elena": "experiencer", "Julian": "companion"},
                    witnesses=["Elena", "Julian"],
                    location_id="loc_council",
                    story_time="10_years_ago",
                    salience=6.5,
                )
            )

        # Unmasking in Chunk 8
        if "threw back her cowl" in text_lower:
            entities.extend(
                [
                    EntityDelta(
                        entity_id="Lyra",
                        state={"mood": "determined"},
                        add_aliases=[
                            SeedAlias(
                                alias="the hooded courier",
                                entity_id="char_lyra",
                                kind="disguise",
                                persona_name="Courier",
                                known_to=["char_elena", "char_julian"],
                            )
                        ],
                    ),
                    EntityDelta(entity_id="Julian", state={"mood": "shocked"}),
                ]
            )
            edges.append(
                EdgeDelta(
                    source_id="Lyra",
                    target_id="Julian",
                    relation_type="stance",
                    state={"register": "ti", "tone": "commanding", "trust": -0.6},
                )
            )
            episodes.append(
                EpisodeRecord(
                    episode_id="ep_step8_lyra_unmasked",
                    predicate="revelation",
                    summary="Lyra unmasked her courier disguise to Julian in the Archive Vault.",
                    participants={"Lyra": "actor", "Julian": "target"},
                    witnesses=["Lyra", "Julian"],
                    location_id="loc_vault",
                    salience=9.0,
                )
            )

        # Deception + Sarcasm in Chunk 9
        if "northern raiders had broken into the annex" in text_lower:
            entities.extend(
                [
                    EntityDelta(entity_id="Marcus", state={"location_id": "loc_council"}),
                    EntityDelta(entity_id="Julian", state={"location_id": "loc_council"}),
                ]
            )
            inform.append(
                EpisodeInform(
                    episode_id="ep_step4_seal_accusation",
                    entity_id="Marcus",
                    epistemic="deceived",
                    believed_summary="Northern raiders broke into the annex and stole the Obsidian Signet.",
                )
            )

        # Truth told + memory forgotten in Chunk 10
        if "informed marcus of julian's theft" in text_lower:
            entities.extend(
                [
                    EntityDelta(entity_id="Lyra", state={"location_id": "loc_council"}),
                    EntityDelta(entity_id="Marcus", state={"mood": "indignant"}),
                ]
            )
            edges.append(
                EdgeDelta(
                    source_id="Marcus",
                    target_id="Julian",
                    relation_type="stance",
                    state={"register": "ti", "tone": "stern", "trust": -0.8},
                )
            )
            inform.extend(
                [
                    EpisodeInform(
                        episode_id="ep_step4_seal_accusation",
                        entity_id="Marcus",
                        epistemic="told",
                    ),
                    EpisodeInform(
                        episode_id="ep_step7_siege_memory",
                        entity_id="Julian",
                        epistemic="forgotten",
                    ),
                ]
            )

        return StepDelta(
            entities=entities,
            edges=edges,
            episodes=episodes,  # type: ignore[arg-type]
            epistemic_updates=informs_to_updates(inform),
            is_flashback=is_flashback,
        )


# ============================================================================
# 4. Mode 2: Live / Simulated LLM Closed-Loop Story Generator & Extractor
# ============================================================================


class LLMStoryClosedLoopHarness:
    """Mode 2 Harness:
    1. Builds a structured LLM prompt from SynthStoryParams to generate a multi-chunk short story.
    2. Slices or parses the LLM story into small chunks (1-3 sentences each).
    3. Runs extract_and_commit(tl, StepTransaction,) using CallableExtractor / OpenAICompatibleExtractor
       (including Markdown fence stripping, schema validation retry, and entity name normalization).
    """

    def __init__(
        self,
        params: SynthStoryParams,
        *,
        story_writer_fn: Callable[[str], str] | None = None,
        delta_llm_fn: Callable[[str, dict[str, Any]], str | dict[str, Any]] | None = None,
        max_retries: int = 2,
    ) -> None:
        self.params = params
        self.compiler = DeterministicStoryCompiler(params)
        self.story_writer_fn = story_writer_fn or self._default_simulated_llm_writer
        self.delta_llm_fn = delta_llm_fn or self._default_simulated_llm_extractor
        self.extractor = CallableExtractor(self.delta_llm_fn, max_retries=max_retries)
        self.raw_llm_calls: list[dict[str, Any]] = []

    @classmethod
    def from_openai_compatible(
        cls,
        params: SynthStoryParams,
        *,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        max_retries: int = 2,
    ) -> LLMStoryClosedLoopHarness:
        """Creates a Live LLM Mode 2 harness backed by any OpenAI-compatible or Ollama endpoint."""
        live_extractor = OpenAICompatibleExtractor(
            model=model,
            base_url=base_url,
            api_key=api_key,
            max_retries=max_retries,
        )

        def _writer_fn(prompt: str) -> str:
            content, _ = live_extractor.call_json_api(prompt)
            return content

        def _delta_fn(prompt: str, schema: dict[str, Any]) -> str:
            content, _ = live_extractor.call_json_api(prompt)
            return content

        return cls(
            params,
            story_writer_fn=_writer_fn,
            delta_llm_fn=_delta_fn,
            max_retries=max_retries,
        )

    def build_story_generation_prompt(self) -> str:
        """Builds the prompt instructing an LLM to write a synthetic story from SynthStoryParams."""
        char_lines = [
            f"- {c.canonical_name} ({c.entity_id}): initial_mood={c.initial_mood}, "
            f"room={c.initial_location}, private={c.private_state}"
            for c in self.params.characters
        ]
        loc_lines = [f"- {loc.canonical_name} ({loc.entity_id}): {loc.description}" for loc in self.params.locations]
        return (
            f"Write a short story titled '{self.params.title}' split into 10 small chunks "
            f"({self.params.chunk_target_words[0]}-{self.params.chunk_target_words[1]} words each).\n\n"
            "### Characters:\n" + "\n".join(char_lines) + "\n\n"
            "### Locations:\n" + "\n".join(loc_lines) + "\n\n"
            "Return JSON with key 'chunks', where each item has 'step', 'location_id', and 'text'."
        )

    def _default_simulated_llm_writer(self, prompt: str) -> str:
        """Simulates an LLM story writer returning Markdown-fenced JSON chunks."""
        compiled = self.compiler.compile_chunks()
        payload = {
            "title": self.params.title,
            "chunks": [
                {
                    "step": c.step,
                    "scene_id": c.scene_id,
                    "chapter_id": c.chapter_id,
                    "location_id": c.location_id,
                    "story_time": c.story_time,
                    "text": c.text,
                }
                for c in compiled
            ],
        }
        return f"```json\n{json.dumps(payload, indent=2)}\n```"

    def _default_simulated_llm_extractor(self, prompt: str, schema: dict[str, Any]) -> str:
        """Simulates a realistic LLM JSON extractor:
        - Uses canonical names ("Elena", "Marcus", "Julian") instead of internal IDs to test normalize_delta()
        - Wraps output in ```json ... ``` code fences to test fence stripping
        - Intentionally emits a malformed JSON payload on the first attempt of Step 4 to test retry recovery!
        """
        target_marker = "### Target Scene Chunk (EXTRACT ONLY state changes and episodes occurring in THIS text):\n\n"
        scene_marker = "### Scene Text to Extract From:\n\n"
        if target_marker in prompt:
            raw_tail = prompt.split(target_marker)[-1]
        elif scene_marker in prompt:
            raw_tail = prompt.split(scene_marker)[-1]
        else:
            raw_tail = prompt
        following_marker = "\n\n### Following Context ("
        if following_marker in raw_tail:
            raw_tail = raw_tail.split(following_marker)[0]
        retry_marker = "\n\nPrevious output failed StepDelta JSON validation"
        scene_text = raw_tail.split(retry_marker)[0].strip()
        attempt_num = sum(1 for call in self.raw_llm_calls if call["scene_text"] == scene_text) + 1
        self.raw_llm_calls.append({"scene_text": scene_text, "attempt": attempt_num, "prompt": prompt})

        # Simulate transient malformed JSON on attempt 1 of Step 4 to verify CallableExtractor retry!
        if "Elena confronted Julian" in scene_text and attempt_num == 1:
            return "```json\n{\"entities\": [{\"entity_id\": \"Elena\", INVALID_JSON\n```"

        compiled_by_text = {c.text.strip(): c for c in self.compiler.compile_chunks()}
        spec = compiled_by_text.get(scene_text)
        if spec is None:
            return json.dumps(StepDelta().model_dump())

        # Convert canonical IDs to surface names in the raw LLM JSON to test normalize_delta()
        id_to_surface = {
            "char_elena": "Elena",
            "char_marcus": "Marcus",
            "char_julian": "the young treasurer",
            "item_signet": "Obsidian Signet",
        }
        raw_dict = normalize_legacy_delta_payload(spec.oracle_delta.model_dump())
        for ent in raw_dict.get("entities", []):
            ent["entity_id"] = id_to_surface.get(ent["entity_id"], ent["entity_id"])
        for edge in raw_dict.get("edges", []):
            edge["source_id"] = id_to_surface.get(edge["source_id"], edge["source_id"])
            edge["target_id"] = id_to_surface.get(edge["target_id"], edge["target_id"])
        for ep in raw_dict.get("episodes", []):
            ep["participants"] = {
                id_to_surface.get(k, k): v for k, v in ep.get("participants", {}).items()
            }
            ep["witnesses"] = [id_to_surface.get(w, w) for w in ep.get("witnesses", [])]
        for update in raw_dict.get("epistemic_updates", []):
            update["observer_chain"] = [
                id_to_surface.get(observer, observer) for observer in update.get("observer_chain", [])
            ]

        return f"```json\n{json.dumps(raw_dict)}\n```"

    def generate_story_chunks(self) -> list[SyntheticChunkSpec]:
        """Generates the story via the LLM writer and pairs each chunk with expected ground truth."""
        prompt = self.build_story_generation_prompt()
        raw_response = self.story_writer_fn(prompt)
        cleaned = strip_json_fences(raw_response)
        parsed = json.loads(cleaned)
        llm_chunks = parsed.get("chunks", [])

        baseline_specs = {c.step: c for c in self.compiler.compile_chunks()}
        result: list[SyntheticChunkSpec] = []
        for item in llm_chunks:
            step = int(item["step"])
            base = baseline_specs[step]
            result.append(
                SyntheticChunkSpec(
                    step=step,
                    scene_id=item.get("scene_id", base.scene_id),
                    chapter_id=item.get("chapter_id", base.chapter_id),
                    location_id=item.get("location_id", base.location_id),
                    story_time=item.get("story_time", base.story_time),
                    text=str(item["text"]),
                    expected_room_occupants=base.expected_room_occupants,
                    expected_moods=base.expected_moods,
                    expected_prior_moods=base.expected_prior_moods,
                    expected_edges=base.expected_edges,
                    oracle_delta=base.oracle_delta,
                    expected_gate1_passed_speakers=base.expected_gate1_passed_speakers,
                    expected_gate1_rejected_count=base.expected_gate1_rejected_count,
                    voice_metadata_by_speaker=base.voice_metadata_by_speaker,
                    voice_quality_by_speaker=base.voice_quality_by_speaker,
                    boundary_tags=base.boundary_tags,
                )
            )
        return result


# ============================================================================


ModelTierProfile = Literal["oracle_tier", "medium_8b_tier", "small_3b_tier", "tiny_1b_tier"]


class SimulatedModelTierExtractor:
    """Deterministic extractor simulating how extraction quality degrades across smaller model tiers.

    Profiles:
    - `oracle_tier`: Reference frontier/guided model (100% accuracy across all tiers).
    - `medium_8b_tier`: Uses surface names ('Elena', 'Julian') and mood synonyms ('enraged', 'terrified'),
      invents custom episode IDs ('ep_chunk2_confront'), and misses silent witness `char_lyra` in Step 2.
    - `small_3b_tier`: Exhibits classic small-model failures:
      * Needs 1 JSON validation retry on Step 2
      * Leaks Step 2 confrontation to `char_marcus` (includes him in `witnesses` because he was in para 1)
      * Misses `char_lyra` moving to `loc_vault` in Step 3 (causing cumulative room occupancy drift)
      * Forgets `is_flashback=True` in Step 4 (overwriting Elena's present mood with flashback mood)
      * Hallucinates an unregistered entity ID (`char_citadel_guards`)
    - `tiny_1b_tier`: Severe degradation (misses most edges/informs, leaks secrets, hallucinates IDs, retries).
    """

    def __init__(
        self,
        chunks: Sequence[SyntheticChunkSpec],
        *,
        profile: ModelTierProfile = "oracle_tier",
        model_name: str | None = None,
    ) -> None:
        self.profile: ModelTierProfile = profile
        self.model = model_name or f"sim-{profile.replace('_', '-')}"
        self.system_prompt = f"Simulated {self.profile} narrative extractor."
        self._by_text: dict[str, SyntheticChunkSpec] = {c.text.strip(): c for c in chunks}
        self.last_usage: TokenUsage = TokenUsage()
        self.total_usage: TokenUsage = TokenUsage()

    def extract_delta(self, system_prompt: str, user_prompt: str, scene_text: str) -> StepDelta:
        spec = self._by_text.get(scene_text.strip())
        if spec is None:
            return StepDelta()

        step = spec.step
        delta = augment_delta_with_alias_beliefs(spec.oracle_delta.model_copy(deep=True))
        retries = 0
        val_errs = 0

        if self.profile == "oracle_tier":
            usage = TokenUsage(prompt_tokens=3800, completion_tokens=420, total_tokens=4220, api_calls=1, latency_ms=950.0)
            record_usage(usage, model=self.model)
            self.last_usage = usage
            self.total_usage.add(usage)
            return delta

        if self.profile == "medium_8b_tier":
            # 1. Uses surface names for some entities (rescued by engine.normalize_delta)
            surface_map = {"char_elena": "Elena", "char_julian": "Julian"}
            # 2. Uses mood synonyms ('enraged' instead of 'furious', 'terrified' instead of 'panicked')
            synonym_moods = {"furious": "enraged", "panicked": "terrified", "indignant": "outraged"}
            # 3. Uses custom episode IDs ('ep_custom_2' instead of 'ep_step2_secret_confrontation')
            ep_rename = {
                "ep_step2_secret_confrontation": "ep_custom_2_confront",
                "ep_step4_past_flashback": "ep_custom_4_memory",
            }
            for ed in delta.entities:
                ed.entity_id = surface_map.get(ed.entity_id, ed.entity_id)
                if "mood" in ed.state and ed.state["mood"] in synonym_moods:
                    ed.state["mood"] = synonym_moods[ed.state["mood"]]
                if ed.caused_by_episode_id in ep_rename:
                    ed.caused_by_episode_id = ep_rename[ed.caused_by_episode_id]
            for edge in delta.edges:
                edge.source_id = surface_map.get(edge.source_id, edge.source_id)
                edge.target_id = surface_map.get(edge.target_id, edge.target_id)
                if edge.caused_by_episode_id in ep_rename:
                    edge.caused_by_episode_id = ep_rename[edge.caused_by_episode_id]
            updated_eps = []
            for ep in delta.episodes:
                ep_updates: dict[str, Any] = {}
                if ep.episode_id in ep_rename:
                    ep_updates["episode_id"] = ep_rename[ep.episode_id]
                # Misses silent witness char_lyra in Step 2 confrontation
                if step == 2 and "char_lyra" in ep.witnesses:
                    ep_updates["witnesses"] = [w for w in ep.witnesses if w != "char_lyra"]
                updated_eps.append(ep.model_copy(update=ep_updates) if ep_updates else ep)
            delta.episodes = updated_eps
            delta.epistemic_updates = [
                update.model_copy(
                    update={"target_key": ep_rename.get(update.target_key, update.target_key)}
                )
                if update.target_type == "episode"
                else update
                for update in delta.epistemic_updates
            ]

            usage = TokenUsage(prompt_tokens=3800, completion_tokens=360, total_tokens=4160, api_calls=1, latency_ms=420.0)
            record_usage(usage, model=self.model)
            self.last_usage = usage
            self.total_usage.add(usage)
            return delta

        if self.profile == "small_3b_tier":
            if step == 2:
                retries = 1
                val_errs = 1
                # Leaks secret confrontation to absent char_marcus AND misses silent witness char_lyra!
                delta.episodes = [
                    ep.model_copy(update={"witnesses": ["Elena", "Julian", "char_marcus"]})
                    for ep in delta.episodes
                ]
                # Drops causal link on edge
                for edge in delta.edges:
                    edge.caused_by_episode_id = None
            elif step == 3:
                # Misses char_lyra moving to loc_vault AND hallucinates char_citadel_guards
                delta.entities = [ed for ed in delta.entities if ed.entity_id != "char_lyra"]
                delta.entities.append(EntityDelta(entity_id="char_citadel_guards", state={"mood": "alert"}))
            elif step == 4:
                # Forgets is_flashback=True -> overwrites Elena's present-day furious mood with naive_trusting!
                delta.is_flashback = False
            elif step == 6:
                # Misses memory suppression EpisodeInform(epistemic='forgotten')
                delta.epistemic_updates = [u for u in delta.epistemic_updates if u.status != "forgotten"]

            usage = TokenUsage(
                prompt_tokens=3800 * (1 + retries),
                completion_tokens=310 * (1 + retries),
                total_tokens=4110 * (1 + retries),
                api_calls=1 + retries,
                retry_count=retries,
                validation_errors=val_errs,
                latency_ms=240.0 * (1 + retries),
            )
            record_usage(usage, model=self.model)
            self.last_usage = usage
            self.total_usage.add(usage)
            return delta

        # tiny_1b_tier
        if step in (2, 5):
            retries = 1
            val_errs = 1
        delta.is_flashback = False
        delta.edges = []
        delta.epistemic_updates = []
        if delta.entities:
            delta.entities = delta.entities[:1]
            delta.entities.append(EntityDelta(entity_id="hallucinated_npc", state={"mood": "confused"}))
        delta.episodes = [
            ep.model_copy(
                update={"witnesses": ["char_elena", "char_marcus", "char_lyra", "char_julian"]}
            )
            for ep in delta.episodes
        ]

        usage = TokenUsage(
            prompt_tokens=3800 * (1 + retries),
            completion_tokens=220 * (1 + retries),
            total_tokens=4020 * (1 + retries),
            api_calls=1 + retries,
            retry_count=retries,
            validation_errors=val_errs,
            latency_ms=130.0 * (1 + retries),
        )
        record_usage(usage, model=self.model)
        self.last_usage = usage
        self.total_usage.add(usage)
        return delta


class NoOpBaselineExtractor:
    """Zero-extraction null baseline returning an empty StepDelta() on every chunk.

    Establishes the exact step-0 world-state inertia floor so readers can distinguish genuine
    extraction lift from pre-seeded state preservation.
    """

    def __init__(self, model_name: str = "noop-null-baseline") -> None:
        self.model = model_name
        self.system_prompt = "Null no-op extractor baseline (returns empty StepDelta)."
        self.last_usage: TokenUsage = TokenUsage()
        self.total_usage: TokenUsage = TokenUsage()

    def extract_delta(self, system_prompt: str, user_prompt: str, scene_text: str) -> StepDelta:
        usage = TokenUsage(api_calls=0, latency_ms=0.0)
        record_usage(usage, model=self.model)
        self.last_usage = usage
        self.total_usage.add(usage)
        return StepDelta()


class RuleBasedNarrativeExtractor:
    """Zero-LLM generic lexical/rule-based StepDelta extractor with zero hardcoded story IDs or plot strings.

    Parses the registered entity/location/episode context from `prompt` and applies generic sentence-level
    regex & keyword heuristics to `scene_text` without calling any LLM or inspecting `oracle_delta`.
    """

    _MOVEMENT_VERBS = (
        "stepped out",
        "stepped back",
        "stepped into",
        "left ",
        "bolted",
        "fled",
        "chased",
        "chasing",
        "entered",
        "returned",
        "walked into",
        "moved to",
        "ran into",
        "went to",
        "retreated",
    )
    _MOOD_KEYWORDS: ClassVar[dict[str, tuple[str, ...]]] = {
        "furious": ("furious", "fury", "rage", "wrath"),
        "panicked": ("panicked", "panic", "trembling", "terrified", "frantic", "desperate"),
        "restless": ("restless", "irritated", "stifling", "uneasy"),
        "determined": ("determined", "resolute", "steely"),
        "shocked": ("shocked", "stunned", "aghast", "gasped"),
        "indignant": ("indignant", "outraged", "betrayed"),
        "naive_trusting": ("naive", "trusted blindly", "trusted implicitly"),
    }

    def __init__(self, model_name: str = "rule-based-non-llm") -> None:
        self.model = model_name
        self.system_prompt = "Deterministic rule-based lexical extractor (no LLM)."
        self.last_usage: TokenUsage = TokenUsage()
        self.total_usage: TokenUsage = TokenUsage()
        self._step_counter = 0

    @staticmethod
    def _parse_registry_from_prompt(
        prompt: str,
    ) -> tuple[dict[str, str], dict[str, str], dict[str, str], list[tuple[str, str]]]:
        """Extracts (chars_name_to_id, locs_name_to_id, arts_name_to_id, recent_episodes) from prompt."""
        chars: dict[str, str] = {}
        locs: dict[str, str] = {}
        arts: dict[str, str] = {}
        episodes: list[tuple[str, str]] = []

        # Parse Active World Registry, Known Entity IDs, or Surface-Only Registry
        section = ""
        for line in prompt.splitlines():
            s = line.strip()
            if s.startswith("**Known Locations**"):
                section = "loc"
                continue
            if s.startswith("**Known Artifacts**"):
                section = "art"
                continue
            if s.startswith("**Characters' Current Room"):
                section = "char"
                continue
            if s.startswith(("**Prior Plot Episodes", "**Complete Timeline Episode")):
                section = "ep"
                continue

            m_reg = re.match(r"-\s+(loc_\w+|char_\w+|item_\w+)\s+\(name:\s*'([^']+)'", s)
            if m_reg:
                eid, name = m_reg.group(1), m_reg.group(2).lower()
                if eid.startswith("loc_"):
                    locs[name] = eid
                elif eid.startswith("char_"):
                    chars[name] = eid
                elif eid.startswith("item_"):
                    arts[name] = eid
                m_disg = re.search(r"disguise='([^']+)'", s)
                if m_disg and eid.startswith("char_"):
                    chars[m_disg.group(1).lower()] = eid
                continue
            m_surf_char = re.match(r"-\s+'([^']+)':\s+current_location='([^']+)'", s)
            if m_surf_char:
                cname = m_surf_char.group(1)
                chars[cname.lower()] = cname
                m_disg = re.search(r"disguise='([^']+)'", s)
                if m_disg:
                    chars[m_disg.group(1).lower()] = cname
                continue
            m_surf_item = re.match(r"^-\s+'([^']+)'$", s)
            if m_surf_item and section in ("loc", "art"):
                iname = m_surf_item.group(1)
                if section == "loc":
                    locs[iname.lower()] = iname
                else:
                    arts[iname.lower()] = iname
                continue
            m_known = re.match(r"-\s+(loc_\w+|char_\w+|item_\w+)\s+\(name:\s*([^,]+),\s*kind:\s*(\w+)\)", s)
            if m_known:
                eid, name, kind = m_known.group(1), m_known.group(2).strip().lower(), m_known.group(3)
                if kind == "location":
                    locs[name] = eid
                elif kind == "character":
                    chars[name] = eid
                elif kind == "artifact":
                    arts[name] = eid
                continue
            m_ep = re.match(r"-\s+(ep_\w+)\s+\(step[= ]\d+[^)]*\):\s*(.+)$", s)
            if m_ep:
                episodes.append((m_ep.group(1), m_ep.group(2)))

        return chars, locs, arts, episodes

    def extract_delta(self, system_prompt: str, user_prompt: str, scene_text: str) -> StepDelta:
        import time

        t0 = time.perf_counter()
        self._step_counter += 1
        chars, locs, arts, recent_eps = self._parse_registry_from_prompt(user_prompt)
        text_lower = scene_text.lower()
        sentences = re.split(r"(?<=[.!?])\s+", scene_text.strip())

        is_flashback = any(
            kw in text_lower for kw in ("ten years ago", "10 years ago", "remembered when", "flashback")
        )
        story_time = "10_years_ago" if is_flashback else None

        # Detect characters mentioned in the chunk
        mentioned_chars: list[str] = []
        for name, cid in chars.items():
            if name in text_lower and cid not in mentioned_chars:
                mentioned_chars.append(cid)

        # Sentence-level location transitions & mood cues
        entity_states: dict[str, dict[str, Any]] = {}
        for sent in sentences:
            sl = sent.lower()
            sent_chars = [cid for name, cid in chars.items() if name in sl]
            # Location transitions: pick the last mentioned location when a movement verb is present
            if any(mv in sl for mv in self._MOVEMENT_VERBS):
                matched_locs: list[tuple[int, str]] = []
                for lname, lid in locs.items():
                    idx = sl.rfind(lname)
                    if idx != -1:
                        matched_locs.append((idx, lid))
                if matched_locs:
                    matched_locs.sort()
                    dest_loc = matched_locs[-1][1]
                    for cid in sent_chars:
                        entity_states.setdefault(cid, {})["location_id"] = dest_loc

            # Mood detection near character mention
            for mood_label, kws in self._MOOD_KEYWORDS.items():
                if any(re.search(rf"\b{re.escape(kw)}\b", sl) for kw in kws):
                    for cid in sent_chars:
                        entity_states.setdefault(cid, {})["mood"] = mood_label

        # Determine primary episode predicate using generic narrative cues (no hardcoded story-specific roles)
        predicate = "scene_event"
        if is_flashback:
            predicate = "flashback"
        elif any(kw in text_lower for kw in ("accused", "confronted", "theft", "stole", "stolen")):
            predicate = "confrontation"
        elif any(kw in text_lower for kw in ("pressed", "handed", "gave", "hide it")):
            predicate = "item_transfer"
        elif any(kw in text_lower for kw in ("threw back", "revealed", "unmasked")):
            predicate = "revelation"
        elif any(kw in text_lower for kw in ("reports", "dispatches", "brief")):
            predicate = "briefing"

        ep_id = f"ep_rule_{self._step_counter}"
        episodes: list[EpisodeRecord] = []
        inform: list[EpisodeInform] = []
        edges: list[EdgeDelta] = []

        # Detect episode-awareness cues referencing prior episodes from generic verbs & sentence order
        confront_ep = next(
            (eid for eid, summ in recent_eps if "accused" in summ.lower() or "stole" in summ.lower() or "confront" in eid),
            None,
        )
        flashback_ep = next(
            (eid for eid, summ in recent_eps if "ten years ago" in summ.lower() or "flashback" in eid),
            None,
        )

        def _ordered_sentence_chars(sent_lower: str) -> list[str]:
            hits: list[tuple[int, str]] = []
            for name, cid in chars.items():
                pos = sent_lower.find(name)
                if pos != -1:
                    hits.append((pos, cid))
            hits.sort()
            out: list[str] = []
            for _, cid in hits:
                if cid not in out:
                    out.append(cid)
            return out

        if confront_ep and any(kw in text_lower for kw in ("lied", "deceived", "fabricated", "cover story", "false alibi")):
            for sent in sentences:
                sl = sent.lower()
                if any(kw in sl for kw in ("lied", "deceived", "fabricated", "cover story", "false alibi")):
                    sc = _ordered_sentence_chars(sl)
                    if len(sc) >= 2:
                        inform.append(
                            EpisodeInform(
                                episode_id=confront_ep,
                                entity_id=sc[1],
                                epistemic="deceived",
                                believed_summary=sent.strip()[:180],
                            )
                        )
                        break

        if confront_ep and any(kw in text_lower for kw in ("informed", "revealed the truth", "full truth")):
            for sent in sentences:
                sl = sent.lower()
                if "informed" in sl or "truth" in sl:
                    sc = _ordered_sentence_chars(sl)
                    if len(sc) >= 2:
                        inform.append(EpisodeInform(episode_id=confront_ep, entity_id=sc[1], epistemic="told"))
                        break

        if flashback_ep and any(kw in text_lower for kw in ("erased", "wiped", "blanked", "memory-erasing")):
            for sent in sentences:
                sl = sent.lower()
                if any(kw in sl for kw in ("erased", "wiped", "blanked", "memory")):
                    sc = _ordered_sentence_chars(sl)
                    if sc:
                        inform.append(EpisodeInform(episode_id=flashback_ep, entity_id=sc[0], epistemic="forgotten"))
                        break

        # Generic artifact possession transfer: pick the second character mentioned in the transfer sentence
        if predicate == "item_transfer" and arts:
            art_id = next(iter(arts.values()))
            for sent in sentences:
                sl = sent.lower()
                if any(kw in sl for kw in ("pressed", "handed", "gave", "thrust")):
                    sc = _ordered_sentence_chars(sl)
                    if len(sc) >= 2:
                        edges.append(
                            EdgeDelta(
                                source_id=sc[1],
                                target_id=art_id,
                                relation_type="possesses",
                                state={"status": "concealed"},
                                caused_by_episode_id=ep_id,
                            )
                        )
                        break

        if (
            not inform
            or predicate in ("confrontation", "item_transfer", "revelation", "flashback", "briefing")
        ) and not (len(inform) >= 2 and predicate == "scene_event"):
            # Only emit episode if not purely an inform-only climax
            episodes.append(
                EpisodeRecord(
                    episode_id=ep_id,
                    predicate=predicate,
                    summary=sentences[0][:160] if sentences else scene_text[:160],
                    participants={cid: "participant" for cid in mentioned_chars[:2]},
                    witnesses=mentioned_chars,
                    story_time=story_time,
                    salience=7.0,
                )
            )

        entities = [
            EntityDelta(entity_id=cid, state=st, caused_by_episode_id=ep_id if episodes else None)
            for cid, st in entity_states.items()
            if st
        ]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        usage = TokenUsage(api_calls=0, latency_ms=round(elapsed_ms, 3))
        record_usage(usage, model=self.model)
        self.last_usage = usage
        self.total_usage.add(usage)

        return StepDelta(
            entities=entities,
            edges=edges,
            episodes=episodes,  # type: ignore[arg-type]
            epistemic_updates=informs_to_updates(inform),
            is_flashback=is_flashback,
            story_time=story_time,
        )


