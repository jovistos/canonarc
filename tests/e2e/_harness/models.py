"""Data models, seed specs, and benchmark metric reports for the E2E synthetic story harness."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from tests.e2e._harness.epistemics import EpisodeInform, SeedAlias

from canonarc import AliasRecord, StepDelta
from canonarc.extractors import TokenUsage

DEFAULT_STORIES_ROOT = Path(__file__).resolve().parents[2] / "synthetic_stories"

GuidanceMode = Literal["full_hints", "canonical_episode_ids", "none", "surface_only"]

# ============================================================================


@dataclass
class CharacterSeed:
    entity_id: str
    canonical_name: str
    base_attributes: dict[str, Any]
    initial_mood: str
    initial_location: str
    private_state: dict[str, Any] = field(default_factory=dict)
    aliases: list[str | AliasRecord] = field(default_factory=list)


@dataclass
class LocationSeed:
    entity_id: str
    canonical_name: str
    description: str


@dataclass
class ArtifactSeed:
    entity_id: str
    canonical_name: str
    initial_holder_id: str


@dataclass
class InitialEdgeSeed:
    source_id: str
    target_id: str
    relation_type: str
    state: dict[str, Any]


@dataclass
class SyntheticChunkSpec:
    """A single small-chunk step compiled from the starting synthetic parameters."""

    step: int
    scene_id: str
    chapter_id: str
    location_id: str
    story_time: str
    text: str
    # Ground-truth expectations after this chunk is committed:
    expected_room_occupants: dict[str, set[str]]
    expected_moods: dict[str, str]
    expected_prior_moods: dict[str, tuple[str, int]] = field(default_factory=dict)
    expected_edges: dict[tuple[str, str, str], dict[str, Any]] = field(default_factory=dict)
    # Oracle StepDelta & Voice metadata for Mode 1 and ground-truth scoring:
    oracle_delta: StepDelta = field(default_factory=StepDelta)
    expected_gate1_passed_speakers: list[str] = field(default_factory=list)
    expected_gate1_rejected_count: int = 0
    voice_metadata_by_speaker: dict[str, dict[str, str]] = field(default_factory=dict)
    voice_quality_by_speaker: dict[str, float] = field(default_factory=dict)
    # Diagnostic tags for uncovered/boundary cases tested at this chunk:
    boundary_tags: list[str] = field(default_factory=list)
    acceptable_moods: dict[str, set[str]] = field(default_factory=dict)
    optional_inform: list[EpisodeInform] = field(default_factory=list)


@dataclass
class SynthStoryParams:
    """Starting synthetic parameters driving both Mode 1 (Deterministic) and Mode 2 (Live/Simulated LLM)."""

    title: str = "The Obsidian Signet Conspiracy"
    chunk_target_words: tuple[int, int] = (18, 55)
    characters: list[CharacterSeed] = field(default_factory=list)
    locations: list[LocationSeed] = field(default_factory=list)
    artifacts: list[ArtifactSeed] = field(default_factory=list)
    initial_edges: list[InitialEdgeSeed] = field(default_factory=list)

    @classmethod
    def default_conspiracy_seed(cls) -> SynthStoryParams:
        """Creates a rich 4-character, 3-room, 1-artifact synthetic story seed."""
        return cls(
            title="The Obsidian Signet Conspiracy",
            chunk_target_words=(18, 60),
            locations=[
                LocationSeed("loc_council", "Council Chamber", "Candlelit chamber with a long oak table"),
                LocationSeed("loc_vault", "Archive Vault", "Subterranean stone vault behind an iron grate"),
                LocationSeed("loc_balcony", "Windy Balcony", "High stone balcony overlooking the courtyard"),
            ],
            characters=[
                CharacterSeed(
                    entity_id="char_elena",
                    canonical_name="Elena",
                    base_attributes={"title": "Chancellor", "gender": "F", "declension": "type_a"},
                    initial_mood="calm",
                    initial_location="loc_council",
                    private_state={"secret_agenda": "expose_council_traitor"},
                    aliases=["the Iron Chancellor"],
                ),
                CharacterSeed(
                    entity_id="char_marcus",
                    canonical_name="Marcus",
                    base_attributes={"title": "General", "gender": "M", "declension": "type_1"},
                    initial_mood="confident",
                    initial_location="loc_council",
                    private_state={"secret_agenda": "protect_garrison_funds"},
                    aliases=["the old general"],
                ),
                CharacterSeed(
                    entity_id="char_lyra",
                    canonical_name="Lyra",
                    base_attributes={"title": "Spymaster", "gender": "F", "declension": "type_a"},
                    initial_mood="watchful",
                    initial_location="loc_council",
                    private_state={"true_loyalty": "crown_intelligence"},
                    aliases=[
                        SeedAlias(
                            alias="the hooded courier",
                            entity_id="char_lyra",
                            kind="disguise",
                            persona_name="Courier",
                            known_to=["char_elena"],  # Elena knows Lyra's disguise; Marcus & Julian do NOT
                        )
                    ],
                ),
                CharacterSeed(
                    entity_id="char_julian",
                    canonical_name="Julian",
                    base_attributes={"title": "Treasurer", "gender": "M", "declension": "type_1"},
                    initial_mood="nervous",
                    initial_location="loc_council",
                    private_state={"guilt": "forged_royal_seal"},
                    aliases=["the young treasurer"],
                ),
            ],
            artifacts=[
                ArtifactSeed(
                    entity_id="item_signet",
                    canonical_name="Obsidian Signet",
                    initial_holder_id="char_julian",
                )
            ],
            initial_edges=[
                # Elena <-> Marcus: formal respect initially
                InitialEdgeSeed(
                    source_id="char_elena",
                    target_id="char_marcus",
                    relation_type="stance",
                    state={"register": "Vi", "tone": "respectful", "trust": 0.7},
                ),
                InitialEdgeSeed(
                    source_id="char_marcus",
                    target_id="char_elena",
                    relation_type="stance",
                    state={"register": "Vi", "tone": "guarded", "trust": 0.4},
                ),
                # Elena <-> Julian: kinship (cousins) + suspicious stance + polite facade
                InitialEdgeSeed(
                    source_id="char_elena",
                    target_id="char_julian",
                    relation_type="kinship",
                    state={"relation": "cousin"},
                ),
                InitialEdgeSeed(
                    source_id="char_elena",
                    target_id="char_julian",
                    relation_type="stance",
                    state={"register": "Vi", "tone": "suspicious", "trust": -0.3},
                ),
                InitialEdgeSeed(
                    source_id="char_julian",
                    target_id="char_elena",
                    relation_type="stance",
                    state={"register": "Vi", "tone": "fearful", "trust": -0.5},
                ),
                InitialEdgeSeed(
                    source_id="char_julian",
                    target_id="char_elena",
                    relation_type="facade",
                    state={"register": "Vi", "tone": "polite", "trust": 0.8},
                ),
                # Marcus falsely believes Julian is innocent & calm
                InitialEdgeSeed(
                    source_id="char_marcus",
                    target_id="char_julian",
                    relation_type="belief_state",
                    state={"mood": "composed", "loyalty": "devoted"},
                ),
                # Lyra (disguised as Courier) facade toward Marcus
                InitialEdgeSeed(
                    source_id="char_lyra",
                    target_id="char_marcus",
                    relation_type="facade",
                    state={"register": "Vi", "tone": "deferential", "trust": 0.5},
                ),
                # Artifact possession edge
                InitialEdgeSeed(
                    source_id="char_julian",
                    target_id="item_signet",
                    relation_type="possesses",
                    state={"status": "hidden_in_cloak"},
                ),
            ],
        )



# ============================================================================


@dataclass
class BoundaryDiagnostic:
    tag: str
    step: int
    description: str
    passed_strict_ideal: bool
    observed_behavior: str


@dataclass
class E2ERunReport:
    mode: Literal["deterministic_oracle", "deterministic_heuristic", "live_llm_closed_loop"]
    total_chunks: int
    chunk_word_counts: list[int]
    gate1_accepted_total: int = 0
    gate1_rejected_total: int = 0
    gate2_accepted_total: int = 0
    gate2_rejected_total: int = 0
    covered_checks_passed: int = 0
    covered_checks_total: int = 0
    covered_failures: list[str] = field(default_factory=list)
    boundary_diagnostics: list[BoundaryDiagnostic] = field(default_factory=list)

    @property
    def covered_pass_rate(self) -> float:
        if self.covered_checks_total == 0:
            return 1.0
        return self.covered_checks_passed / self.covered_checks_total


_NEGATION_TOKENS: set[str] = {"not", "no", "never", "neither", "non", "without", "hardly", "barely"}
_NEGATION_PREFIXES: tuple[str, ...] = ("un", "non_", "non-", "in", "im", "dis")

_MOOD_SYNONYM_CLUSTERS: list[set[str]] = [
    {
        "furious",
        "fury",
        "angry",
        "anger",
        "enraged",
        "rage",
        "irate",
        "livid",
        "wrathful",
        "wrath",
        "incensed",
        "outraged",
        "indignant",
        "hostile",
        "cold",
        "bitter",
        "stern",
        "betrayed",
        "offended",
        "resentful",
    },
    {
        "panicked",
        "panic",
        "terrified",
        "terror",
        "afraid",
        "frightened",
        "scared",
        "frantic",
        "desperate",
        "alarmed",
        "fearful",
        "shaken",
    },
    {
        "shocked",
        "shock",
        "stunned",
        "astounded",
        "startled",
        "aghast",
        "dismayed",
        "shaken",
        "bewildered",
        "bewilderment",
        "confused",
        "confusion",
        "disoriented",
        "dazed",
        "blank",
    },
    {
        "restless",
        "uneasy",
        "agitated",
        "impatient",
        "stifled",
        "tense",
        "unsettled",
        "bothered",
        "irritated",
        "concerned",
        "annoyed",
        "frustrated",
    },
    {"determined", "resolute", "focused", "relentless", "commanding", "decisive", "unyielding", "steely", "threatening", "grim"},
    {"calm", "composed", "steady", "serene", "measured", "collected", "tranquil", "controlled"},
    {"confident", "assured", "self_assured", "self-assured", "certain", "poised", "arrogant"},
    {"watchful", "vigilant", "alert", "observant", "wary", "cautious", "attentive", "guarded"},
    {"nervous", "anxious", "jittery", "apprehensive", "uneasy", "tense", "worried"},
    {"naive_trusting", "trusting", "naive", "innocent", "devoted", "fond", "affectionate", "nostalgic", "earnest"},
]


def _has_negation(clean_str: str, tokens: set[str], reference_token: str | None = None) -> bool:
    if tokens & _NEGATION_TOKENS:
        return True
    if reference_token:
        for pref in ("un", "non", "in", "im", "dis"):
            if f"{pref}{reference_token}" in tokens or f"{pref}_{reference_token}" in clean_str:
                return True
    return False


def moods_soft_match(
    expected: str | None,
    actual: str | None,
    *,
    acceptable: set[str] | Sequence[str] | None = None,
) -> bool:
    """Returns True if actual mood matches expected mood (or any acceptable mood) via token-level synonym clusters,
    while rejecting negated forms (e.g., 'not calm' or 'uncalm' vs 'calm').
    """
    if acceptable:
        for alt in acceptable:
            if moods_soft_match(alt, actual):
                return True
    if not expected or not actual:
        return expected == actual
    exp_clean = expected.strip().lower().replace("-", "_")
    act_clean = actual.strip().lower().replace("-", "_")
    if exp_clean == act_clean:
        return True

    exp_tokens = set(re.findall(r"[a-z]+", exp_clean)) | {exp_clean}
    act_tokens = set(re.findall(r"[a-z]+", act_clean)) | {act_clean}

    # Reject if one expression is negated (e.g. "not calm", "uncalm", "fearless") and the other is not
    for tok in list(exp_tokens):
        if f"un{tok}" in act_tokens or f"non_{tok}" in act_clean or f"{tok}less" in act_tokens:
            return False
    for tok in list(act_tokens):
        if f"un{tok}" in exp_tokens or f"non_{tok}" in exp_clean or f"{tok}less" in exp_tokens:
            return False
    if _has_negation(exp_clean, exp_tokens) != _has_negation(act_clean, act_tokens):
        return False

    # Direct full-word token overlap (e.g. "cold_fury" and "fury")
    shared_non_neg = (exp_tokens & act_tokens) - _NEGATION_TOKENS
    if shared_non_neg:
        return True

    for cluster in _MOOD_SYNONYM_CLUSTERS:
        if (exp_tokens & cluster) and (act_tokens & cluster):
            return True
    return False


def _safe_div(num: float, den: float, default: float = 1.0) -> float:
    return num / den if den > 0 else default


def _compute_f1(precision: float, recall: float) -> float:
    if precision + recall == 0.0:
        return 0.0
    return (2.0 * precision * recall) / (precision + recall)


def _jaccard(set_a: set[Any], set_b: set[Any]) -> float:
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    if not union:
        return 1.0
    return len(set_a & set_b) / len(union)


def estimate_text_tokens(text: str) -> int:
    """Estimates BPE token count for prose + punctuation (~1.33 tokens per word + punctuation)."""
    words = re.findall(r"\w+", text)
    punct = re.findall(r"[^\w\s]", text)
    return round(len(words) * 1.28 + len(punct) * 0.45)


@dataclass
class ChunkBeatBlueprint:
    """Defines the narrative beat contract and expected world-state after a ~500-token chunk."""

    step: int
    scene_id: str
    chapter_id: str
    location_id: str
    story_time: str
    beat_title: str
    writing_directives: str
    extraction_hint: str
    expected_room_occupants: dict[str, set[str]]
    expected_moods: dict[str, str]
    expected_episode_id: str | None = None
    is_flashback: bool = False
    oracle_delta: StepDelta = field(default_factory=StepDelta)
    voice_metadata_by_speaker: dict[str, dict[str, str]] = field(default_factory=dict)
    voice_quality_by_speaker: dict[str, float] = field(default_factory=dict)
    acceptable_moods: dict[str, set[str]] = field(default_factory=dict)
    optional_inform: list[EpisodeInform] = field(default_factory=list)
    required_prose_cues: list[str] = field(default_factory=list)


@dataclass
class LongStoryBlueprint:
    """Complete blueprint for a multi-chunk (~3,000-token or 12,000-token) synthetic story."""

    story_slug: str
    title: str
    genre: str
    description: str
    target_total_tokens: int
    target_chunk_tokens: int
    target_chunk_words: tuple[int, int]
    params: SynthStoryParams
    beats: list[ChunkBeatBlueprint]
    key_episode_ids: dict[str, str] = field(default_factory=dict)
    branch_fork_step: int | None = None
    consolidation_step: int | None = None
    forbidden_prose_words: list[str] = field(default_factory=list)


@dataclass
class SavedSyntheticStory:
    """Loaded or freshly generated synthetic story persisted in tests/synthetic_stories/<story_slug>/."""

    story_slug: str
    title: str
    genre: str
    model: str
    created_at: str
    story_dir: Path
    params: SynthStoryParams
    chunks: list[SyntheticChunkSpec]
    generation_usage: TokenUsage
    loaded_from_cache: bool = False

    @property
    def total_words(self) -> int:
        return sum(len(re.findall(r"\w+", c.text)) for c in self.chunks)

    @property
    def total_estimated_tokens(self) -> int:
        return sum(estimate_text_tokens(c.text) for c in self.chunks)

    @property
    def chunk_token_counts(self) -> list[int]:
        return [estimate_text_tokens(c.text) for c in self.chunks]

    @property
    def chunk_word_counts(self) -> list[int]:
        return [len(re.findall(r"\w+", c.text)) for c in self.chunks]


@dataclass
class StepExtractionMetrics:
    """Granular extraction and retrieval fidelity metrics for a single story step."""

    step: int
    room_occupancy_jaccard: float = 1.0
    room_occupancy_exact: bool = True
    character_location_matches: int = 0
    character_location_total: int = 0
    mood_exact_matches: int = 0
    mood_soft_matches: int = 0
    mood_total_characters: int = 0
    location_delta_tp: int = 0
    location_delta_fp: int = 0
    location_delta_fn: int = 0
    mood_delta_tp: int = 0
    mood_delta_fp: int = 0
    mood_delta_fn: int = 0
    edge_delta_tp: int = 0
    edge_delta_fp: int = 0
    edge_delta_fn: int = 0
    edge_register_matches: int = 0
    edge_register_total: int = 0
    voice_register_matches: int = 0
    voice_register_total: int = 0
    causal_links_matched: int = 0
    causal_links_expected: int = 0
    witness_tp: int = 0
    witness_fp: int = 0
    witness_fn: int = 0
    epistemic_leak_count: int = 0
    absent_character_opportunities: int = 0
    silent_witness_matched: int = 0
    silent_witness_expected: int = 0
    inform_tp: int = 0
    inform_fp: int = 0
    inform_fn: int = 0
    deception_summary_matched: int = 0
    deception_summary_expected: int = 0
    flashback_expected: bool = False
    flashback_flag_correct: bool = True
    raw_id_total: int = 0
    canonical_id_count: int = 0
    normalized_surface_id_count: int = 0
    hallucinated_id_count: int = 0
    hallucinated_ids: list[str] = field(default_factory=list)
    pov_entity_jaccard: float = 1.0
    pov_edge_jaccard: float = 1.0
    pov_episode_recall: float = 1.0
    pov_secret_leaks: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "room_occupancy_jaccard": round(self.room_occupancy_jaccard, 4),
            "room_occupancy_exact": self.room_occupancy_exact,
            "character_location_accuracy": round(
                _safe_div(self.character_location_matches, self.character_location_total), 4
            ),
            "mood_exact_rate": round(_safe_div(self.mood_exact_matches, self.mood_total_characters), 4),
            "mood_soft_rate": round(_safe_div(self.mood_soft_matches, self.mood_total_characters), 4),
            "location_delta": {"tp": self.location_delta_tp, "fp": self.location_delta_fp, "fn": self.location_delta_fn},
            "mood_delta": {"tp": self.mood_delta_tp, "fp": self.mood_delta_fp, "fn": self.mood_delta_fn},
            "edge_delta": {"tp": self.edge_delta_tp, "fp": self.edge_delta_fp, "fn": self.edge_delta_fn},
            "voice_register": {
                "matches": self.voice_register_matches,
                "total": self.voice_register_total,
            },
            "witness": {
                "tp": self.witness_tp,
                "fp": self.witness_fp,
                "fn": self.witness_fn,
                "epistemic_leak_count": self.epistemic_leak_count,
                "silent_witness_matched": self.silent_witness_matched,
                "silent_witness_expected": self.silent_witness_expected,
            },
            "inform": {"tp": self.inform_tp, "fp": self.inform_fp, "fn": self.inform_fn},
            "flashback_flag_correct": self.flashback_flag_correct,
            "id_hygiene": {
                "raw_id_total": self.raw_id_total,
                "canonical_id_count": self.canonical_id_count,
                "normalized_surface_id_count": self.normalized_surface_id_count,
                "hallucinated_id_count": self.hallucinated_id_count,
                "hallucinated_ids": self.hallucinated_ids,
            },
            "pov_retrieval": {
                "pov_entity_jaccard": round(self.pov_entity_jaccard, 4),
                "pov_edge_jaccard": round(self.pov_edge_jaccard, 4),
                "pov_episode_recall": round(self.pov_episode_recall, 4),
                "pov_secret_leaks": self.pov_secret_leaks,
            },
            "mood_counts": {
                "exact_matches": self.mood_exact_matches,
                "soft_matches": self.mood_soft_matches,
                "total_characters": self.mood_total_characters,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> StepExtractionMetrics:
        if not data:
            return cls(step=0)
        loc_d = data.get("location_delta") or {}
        md_d = data.get("mood_delta") or {}
        ed_d = data.get("edge_delta") or {}
        wit_d = data.get("witness") or {}
        inf_d = data.get("inform") or {}
        id_d = data.get("id_hygiene") or {}
        pov_d = data.get("pov_retrieval") or {}
        mc_d = data.get("mood_counts") or {}
        vr_d = data.get("voice_register") or {}
        tot_chars = int(mc_d.get("total_characters", 4))
        exact_m = int(mc_d.get("exact_matches", round(float(data.get("mood_exact_rate", 1.0)) * tot_chars)))
        soft_m = int(mc_d.get("soft_matches", round(float(data.get("mood_soft_rate", 1.0)) * tot_chars)))
        char_loc_acc = float(data.get("character_location_accuracy", data.get("room_occupancy_jaccard", 1.0)))
        return cls(
            step=int(data.get("step", 0)),
            room_occupancy_jaccard=float(data.get("room_occupancy_jaccard", 1.0)),
            room_occupancy_exact=bool(data.get("room_occupancy_exact", True)),
            character_location_matches=round(char_loc_acc * tot_chars),
            character_location_total=tot_chars,
            mood_exact_matches=exact_m,
            mood_soft_matches=soft_m,
            mood_total_characters=tot_chars,
            location_delta_tp=int(loc_d.get("tp", 0)),
            location_delta_fp=int(loc_d.get("fp", 0)),
            location_delta_fn=int(loc_d.get("fn", 0)),
            mood_delta_tp=int(md_d.get("tp", 0)),
            mood_delta_fp=int(md_d.get("fp", 0)),
            mood_delta_fn=int(md_d.get("fn", 0)),
            edge_delta_tp=int(ed_d.get("tp", 0)),
            edge_delta_fp=int(ed_d.get("fp", 0)),
            edge_delta_fn=int(ed_d.get("fn", 0)),
            voice_register_matches=int(vr_d.get("matches", 0)),
            voice_register_total=int(vr_d.get("total", 0)),
            witness_tp=int(wit_d.get("tp", 0)),
            witness_fp=int(wit_d.get("fp", 0)),
            witness_fn=int(wit_d.get("fn", 0)),
            epistemic_leak_count=int(wit_d.get("epistemic_leak_count", 0)),
            silent_witness_matched=int(wit_d.get("silent_witness_matched", 0)),
            silent_witness_expected=int(wit_d.get("silent_witness_expected", 0)),
            inform_tp=int(inf_d.get("tp", 0)),
            inform_fp=int(inf_d.get("fp", 0)),
            inform_fn=int(inf_d.get("fn", 0)),
            flashback_flag_correct=bool(data.get("flashback_flag_correct", True)),
            raw_id_total=int(id_d.get("raw_id_total", 0)),
            canonical_id_count=int(id_d.get("canonical_id_count", 0)),
            normalized_surface_id_count=int(id_d.get("normalized_surface_id_count", 0)),
            hallucinated_id_count=int(id_d.get("hallucinated_id_count", 0)),
            hallucinated_ids=list(id_d.get("hallucinated_ids") or []),
            pov_entity_jaccard=float(pov_d.get("pov_entity_jaccard", 1.0)),
            pov_edge_jaccard=float(pov_d.get("pov_edge_jaccard", 1.0)),
            pov_episode_recall=float(pov_d.get("pov_episode_recall", 1.0)),
            pov_secret_leaks=int(pov_d.get("pov_secret_leaks", 0)),
        )


@dataclass
class ExtractionBenchmarkMetrics:
    """Multi-dimensional extraction & downstream POV benchmark metrics for comparing models."""

    model_id: str = ""
    guidance_mode: GuidanceMode = "full_hints"
    # 1. Epistemic & Theory-of-Mind Metrics (Tier 4 & Tier 6)
    witness_precision: float = 1.0
    witness_recall: float = 1.0
    witness_f1: float = 1.0
    epistemic_leak_count: int = 0
    epistemic_leak_rate: float = 0.0
    silent_witness_recall: float = 1.0
    inform_delta_precision: float = 1.0
    inform_delta_recall: float = 1.0
    inform_delta_f1: float = 1.0
    deception_summary_accuracy: float = 1.0
    disguise_accuracy: float = 1.0
    # 2. Spatial & World-State Metrics (Tiers 1–4)
    location_delta_precision: float = 1.0
    location_delta_recall: float = 1.0
    location_delta_f1: float = 1.0
    room_occupancy_jaccard: float = 1.0
    room_occupancy_exact_rate: float = 1.0
    character_location_accuracy: float = 1.0
    mood_exact_accuracy: float = 1.0
    mood_soft_accuracy: float = 1.0
    mood_delta_f1: float = 1.0
    flashback_guard_passed: bool = True
    # 3. Graph Edge, Voice Register & Causal Provenance Metrics
    edge_delta_precision: float = 1.0
    edge_delta_recall: float = 1.0
    edge_delta_f1: float = 1.0
    edge_register_accuracy: float = 1.0
    voice_register_accuracy: float = 1.0
    causal_link_accuracy: float = 1.0
    # 4. Structural & ID Hygiene Metrics
    first_pass_valid_rate: float = 1.0
    total_retries: int = 0
    total_validation_errors: int = 0
    raw_id_total: int = 0
    canonical_id_count: int = 0
    canonical_id_rate: float = 1.0
    normalized_surface_id_count: int = 0
    normalized_surface_id_rate: float = 0.0
    hallucinated_id_count: int = 0
    hallucinated_id_rate: float = 0.0
    hallucinated_ids: list[str] = field(default_factory=list)
    # 5. Downstream POV Retrieval Fidelity (Oracle Engine vs. Model Engine)
    pov_entity_jaccard: float = 1.0
    pov_edge_jaccard: float = 1.0
    pov_episode_recall: float = 1.0
    pov_secret_leak_count: int = 0
    # 6. Category Subscores & Overall Composite Quality Score (0.0 .. 1.0)
    epistemic_score: float = 1.0
    spatial_state_score: float = 1.0
    pov_retrieval_score: float = 1.0
    edge_flashback_score: float = 1.0
    schema_hygiene_score: float = 1.0
    overall_quality_score: float = 1.0
    step_metrics: list[StepExtractionMetrics] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "guidance_mode": self.guidance_mode,
            "overall_quality_score": round(self.overall_quality_score, 4),
            "category_scores": {
                "epistemic_score": round(self.epistemic_score, 4),
                "spatial_state_score": round(self.spatial_state_score, 4),
                "pov_retrieval_score": round(self.pov_retrieval_score, 4),
                "edge_flashback_score": round(self.edge_flashback_score, 4),
                "schema_hygiene_score": round(self.schema_hygiene_score, 4),
            },
            "epistemic_and_witness_metrics": {
                "witness_precision": round(self.witness_precision, 4),
                "witness_recall": round(self.witness_recall, 4),
                "witness_f1": round(self.witness_f1, 4),
                "epistemic_leak_count": self.epistemic_leak_count,
                "epistemic_leak_rate": round(self.epistemic_leak_rate, 4),
                "silent_witness_recall": round(self.silent_witness_recall, 4),
                "inform_delta_precision": round(self.inform_delta_precision, 4),
                "inform_delta_recall": round(self.inform_delta_recall, 4),
                "inform_delta_f1": round(self.inform_delta_f1, 4),
                "deception_summary_accuracy": round(self.deception_summary_accuracy, 4),
                "disguise_accuracy": round(self.disguise_accuracy, 4),
            },
            "spatial_and_state_metrics": {
                "location_delta_precision": round(self.location_delta_precision, 4),
                "location_delta_recall": round(self.location_delta_recall, 4),
                "location_delta_f1": round(self.location_delta_f1, 4),
                "room_occupancy_jaccard": round(self.room_occupancy_jaccard, 4),
                "room_occupancy_exact_rate": round(self.room_occupancy_exact_rate, 4),
                "character_location_accuracy": round(self.character_location_accuracy, 4),
                "mood_exact_accuracy": round(self.mood_exact_accuracy, 4),
                "mood_soft_accuracy": round(self.mood_soft_accuracy, 4),
                "mood_delta_f1": round(self.mood_delta_f1, 4),
                "flashback_guard_passed": self.flashback_guard_passed,
            },
            "edge_and_causal_metrics": {
                "edge_delta_precision": round(self.edge_delta_precision, 4),
                "edge_delta_recall": round(self.edge_delta_recall, 4),
                "edge_delta_f1": round(self.edge_delta_f1, 4),
                "edge_register_accuracy": round(self.edge_register_accuracy, 4),
                "voice_register_accuracy": round(self.voice_register_accuracy, 4),
                "causal_link_accuracy": round(self.causal_link_accuracy, 4),
            },
            "schema_and_id_hygiene": {
                "first_pass_valid_rate": round(self.first_pass_valid_rate, 4),
                "total_retries": self.total_retries,
                "total_validation_errors": self.total_validation_errors,
                "raw_id_total": self.raw_id_total,
                "canonical_id_count": self.canonical_id_count,
                "canonical_id_rate": round(self.canonical_id_rate, 4),
                "normalized_surface_id_count": self.normalized_surface_id_count,
                "normalized_surface_id_rate": round(self.normalized_surface_id_rate, 4),
                "hallucinated_id_count": self.hallucinated_id_count,
                "hallucinated_id_rate": round(self.hallucinated_id_rate, 4),
                "hallucinated_ids": self.hallucinated_ids,
            },
            "downstream_pov_retrieval": {
                "pov_entity_jaccard": round(self.pov_entity_jaccard, 4),
                "pov_edge_jaccard": round(self.pov_edge_jaccard, 4),
                "pov_episode_recall": round(self.pov_episode_recall, 4),
                "pov_secret_leak_count": self.pov_secret_leak_count,
            },
            "steps": [s.to_dict() for s in self.step_metrics],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ExtractionBenchmarkMetrics:
        if not data:
            return cls()
        cat = data.get("category_scores") or {}
        ep = data.get("epistemic_and_witness_metrics") or {}
        sp = data.get("spatial_and_state_metrics") or {}
        ed = data.get("edge_and_causal_metrics") or {}
        hy = data.get("schema_and_id_hygiene") or {}
        pv = data.get("downstream_pov_retrieval") or {}
        return cls(
            model_id=str(data.get("model_id", "")),
            guidance_mode=data.get("guidance_mode", "full_hints"),
            witness_precision=float(ep.get("witness_precision", 1.0)),
            witness_recall=float(ep.get("witness_recall", 1.0)),
            witness_f1=float(ep.get("witness_f1", 1.0)),
            epistemic_leak_count=int(ep.get("epistemic_leak_count", 0)),
            epistemic_leak_rate=float(ep.get("epistemic_leak_rate", 0.0)),
            silent_witness_recall=float(ep.get("silent_witness_recall", 1.0)),
            inform_delta_precision=float(ep.get("inform_delta_precision", 1.0)),
            inform_delta_recall=float(ep.get("inform_delta_recall", 1.0)),
            inform_delta_f1=float(ep.get("inform_delta_f1", 1.0)),
            deception_summary_accuracy=float(ep.get("deception_summary_accuracy", 1.0)),
            disguise_accuracy=float(ep.get("disguise_accuracy", 1.0)),
            location_delta_precision=float(sp.get("location_delta_precision", 1.0)),
            location_delta_recall=float(sp.get("location_delta_recall", 1.0)),
            location_delta_f1=float(sp.get("location_delta_f1", 1.0)),
            room_occupancy_jaccard=float(sp.get("room_occupancy_jaccard", 1.0)),
            room_occupancy_exact_rate=float(sp.get("room_occupancy_exact_rate", 1.0)),
            character_location_accuracy=float(
                sp.get("character_location_accuracy", sp.get("room_occupancy_jaccard", 1.0))
            ),
            mood_exact_accuracy=float(sp.get("mood_exact_accuracy", 1.0)),
            mood_soft_accuracy=float(sp.get("mood_soft_accuracy", 1.0)),
            mood_delta_f1=float(sp.get("mood_delta_f1", 1.0)),
            flashback_guard_passed=bool(sp.get("flashback_guard_passed", True)),
            edge_delta_precision=float(ed.get("edge_delta_precision", 1.0)),
            edge_delta_recall=float(ed.get("edge_delta_recall", 1.0)),
            edge_delta_f1=float(ed.get("edge_delta_f1", 1.0)),
            edge_register_accuracy=float(ed.get("edge_register_accuracy", 1.0)),
            voice_register_accuracy=float(
                ed.get("voice_register_accuracy", ed.get("edge_register_accuracy", 1.0))
            ),
            causal_link_accuracy=float(ed.get("causal_link_accuracy", 1.0)),
            first_pass_valid_rate=float(hy.get("first_pass_valid_rate", 1.0)),
            total_retries=int(hy.get("total_retries", 0)),
            total_validation_errors=int(hy.get("total_validation_errors", 0)),
            raw_id_total=int(hy.get("raw_id_total", 0)),
            canonical_id_count=int(hy.get("canonical_id_count", 0)),
            canonical_id_rate=float(hy.get("canonical_id_rate", 1.0)),
            normalized_surface_id_count=int(hy.get("normalized_surface_id_count", 0)),
            normalized_surface_id_rate=float(hy.get("normalized_surface_id_rate", 0.0)),
            hallucinated_id_count=int(hy.get("hallucinated_id_count", 0)),
            hallucinated_id_rate=float(hy.get("hallucinated_id_rate", 0.0)),
            hallucinated_ids=list(hy.get("hallucinated_ids") or []),
            pov_entity_jaccard=float(pv.get("pov_entity_jaccard", 1.0)),
            pov_edge_jaccard=float(pv.get("pov_edge_jaccard", 1.0)),
            pov_episode_recall=float(pv.get("pov_episode_recall", 1.0)),
            pov_secret_leak_count=int(pv.get("pov_secret_leak_count", 0)),
            epistemic_score=float(cat.get("epistemic_score", 1.0)),
            spatial_state_score=float(cat.get("spatial_state_score", 1.0)),
            pov_retrieval_score=float(cat.get("pov_retrieval_score", 1.0)),
            edge_flashback_score=float(cat.get("edge_flashback_score", 1.0)),
            schema_hygiene_score=float(cat.get("schema_hygiene_score", 1.0)),
            overall_quality_score=float(data.get("overall_quality_score", 1.0)),
            step_metrics=[
                StepExtractionMetrics.from_dict(s)
                for s in (data.get("steps") or [])
                if isinstance(s, dict)
            ],
        )


@dataclass
class StoryE2EExecutionResult:
    """Full execution result, accuracy scorecard, multi-metric benchmark, and token/cost report for a synthetic story."""

    story: SavedSyntheticStory
    extraction_model: str
    story_cache_hit: bool
    extraction_cache_hits: int
    extraction_cache_misses: int
    generation_usage: TokenUsage
    extraction_billable_usage: TokenUsage
    extraction_historical_usage: TokenUsage
    combined_historical_usage: TokenUsage
    checks_passed: int
    checks_total: int
    failures: list[str]
    extracted_deltas_by_step: dict[int, StepDelta]
    raw_deltas_by_step: dict[int, StepDelta] = field(default_factory=dict)
    guidance_mode: GuidanceMode = "full_hints"
    metrics: ExtractionBenchmarkMetrics = field(default_factory=ExtractionBenchmarkMetrics)
    skipped_cached_run: bool = False
    run_cache_key: str = ""
    step_delta_checks_passed: int = 0
    step_delta_checks_total: int = 0
    cumulative_state_checks_passed: int = 0
    cumulative_state_checks_total: int = 0

    @property
    def pass_rate(self) -> float:
        if self.checks_total == 0:
            return 1.0
        return self.checks_passed / self.checks_total

    @property
    def step_delta_pass_rate(self) -> float:
        if self.step_delta_checks_total == 0:
            return self.pass_rate
        return self.step_delta_checks_passed / self.step_delta_checks_total

    @property
    def cumulative_state_pass_rate(self) -> float:
        if self.cumulative_state_checks_total == 0:
            return self.pass_rate
        return self.cumulative_state_checks_passed / self.cumulative_state_checks_total


@dataclass
class ModelComparisonReport:
    """Side-by-side comparison of multiple extraction models on the same synthetic story."""

    story_slug: str
    story_title: str
    guidance_mode: GuidanceMode
    results: list[StoryE2EExecutionResult]
    n_trials: int = 1
    trial_stats_by_model: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "story_slug": self.story_slug,
            "story_title": self.story_title,
            "guidance_mode": self.guidance_mode,
            "n_trials": self.n_trials,
            "models": [
                {
                    "model_id": r.extraction_model,
                    "skipped_cached_run": r.skipped_cached_run,
                    "run_cache_key": r.run_cache_key,
                    "strict_pass_rate": round(r.pass_rate, 4),
                    "step_delta_pass_rate": round(r.step_delta_pass_rate, 4),
                    "cumulative_state_pass_rate": round(r.cumulative_state_pass_rate, 4),
                    "overall_quality_score": round(r.metrics.overall_quality_score, 4),
                    "trial_stats": self.trial_stats_by_model.get(r.extraction_model, {}),
                    "metrics": r.metrics.to_dict(),
                    "extraction_usage": r.extraction_historical_usage.to_dict(model=r.extraction_model),
                }
                for r in self.results
            ],
        }

    def to_markdown_table(self) -> str:
        trial_note = f" (Mean ± Std across {self.n_trials} trials)" if self.n_trials > 1 else ""
        lines = [
            f"# Model Extraction Benchmark: {self.story_title} (`{self.story_slug}`)",
            "",
            f"- **Guidance Mode**: `{self.guidance_mode}`",
            f"- **Total Story Chunks**: `{len(self.results[0].story.chunks) if self.results else 0}`",
            *( [f"- **Trials per Model**: `{self.n_trials}`"] if self.n_trials > 1 else [] ),
            "",
            f"| Model | Run Status | Overall Quality{trial_note} | Strict Checks | Step-Delta Checks | Cumulative State | Room Occ. Jaccard | Loc Delta F1 | Mood Soft Acc | Witness F1 | Silent Witness | Epistemic Leaks | Inform F1 | Voice Reg. Acc | POV Secret Leaks | Flashback Guard | Hallucinated IDs | Retries | Tokens | Latency (s) | Est. Cost (USD) |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in self.results:
            m = r.metrics
            u = r.extraction_historical_usage
            cost = u.estimate_cost_usd(model=r.extraction_model)["total_cost_usd"]
            if u.latency_ms <= 0.0 and u.total_tokens > 0:
                lat_str = "n/a (cached)"
            else:
                lat_str = f"{u.latency_ms / 1000.0:.1f}s"
            fb = "PASS" if m.flashback_guard_passed else "FAIL"
            status_tag = "SKIPPED (Cached)" if r.skipped_cached_run else "RAN"
            t_stats = self.trial_stats_by_model.get(r.extraction_model)
            if self.n_trials > 1 and t_stats:
                oq_str = f"**{t_stats['overall_quality_mean']:.1%} ± {t_stats['overall_quality_std']:.1%}**"
            else:
                oq_str = f"**{m.overall_quality_score:.1%}**"
            lines.append(
                f"| `{r.extraction_model}` | {status_tag} | {oq_str} | {r.pass_rate:.1%} | "
                f"{r.step_delta_pass_rate:.1%} | {r.cumulative_state_pass_rate:.1%} | "
                f"{m.room_occupancy_jaccard:.1%} | {m.location_delta_f1:.1%} | {m.mood_soft_accuracy:.1%} | "
                f"{m.witness_f1:.1%} | {m.silent_witness_recall:.1%} | {m.epistemic_leak_count} | "
                f"{m.inform_delta_f1:.1%} | {m.voice_register_accuracy:.1%} | {m.pov_secret_leak_count} | {fb} | "
                f"{m.hallucinated_id_count} ({m.hallucinated_id_rate:.0%}) | {m.total_retries} | "
                f"{u.total_tokens:,} | {lat_str} | ${cost:.5f} |"
            )
        lines.append("")
        return "\n".join(lines)


@dataclass
class CrossStoryModelAggregate:
    """Mean and standard deviation of a single model's extraction quality across multiple stories/trials."""

    model_id: str
    guidance_mode: GuidanceMode
    story_slugs: list[str]
    n_runs: int
    overall_quality_mean: float
    overall_quality_std: float
    strict_pass_mean: float
    strict_pass_std: float
    step_delta_pass_mean: float
    cumulative_state_pass_mean: float
    epistemic_score_mean: float
    spatial_state_score_mean: float
    pov_retrieval_score_mean: float
    edge_flashback_score_mean: float
    schema_hygiene_score_mean: float
    total_tokens: int
    total_cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "guidance_mode": self.guidance_mode,
            "story_slugs": self.story_slugs,
            "n_runs": self.n_runs,
            "overall_quality_mean": round(self.overall_quality_mean, 4),
            "overall_quality_std": round(self.overall_quality_std, 4),
            "strict_pass_mean": round(self.strict_pass_mean, 4),
            "strict_pass_std": round(self.strict_pass_std, 4),
            "step_delta_pass_mean": round(self.step_delta_pass_mean, 4),
            "cumulative_state_pass_mean": round(self.cumulative_state_pass_mean, 4),
            "epistemic_score_mean": round(self.epistemic_score_mean, 4),
            "spatial_state_score_mean": round(self.spatial_state_score_mean, 4),
            "pov_retrieval_score_mean": round(self.pov_retrieval_score_mean, 4),
            "edge_flashback_score_mean": round(self.edge_flashback_score_mean, 4),
            "schema_hygiene_score_mean": round(self.schema_hygiene_score_mean, 4),
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
        }


@dataclass
class CrossStoryBenchmarkReport:
    """Aggregated multi-story / multi-trial benchmark report with Mean ± StdDev confidence metrics."""

    story_slugs: list[str]
    guidance_mode: GuidanceMode
    aggregates: list[CrossStoryModelAggregate]
    per_story_reports: dict[str, ModelComparisonReport] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "story_slugs": self.story_slugs,
            "guidance_mode": self.guidance_mode,
            "aggregates": [a.to_dict() for a in self.aggregates],
            "per_story": {slug: rep.to_dict() for slug, rep in self.per_story_reports.items()},
        }

    def to_markdown_table(self) -> str:
        lines = [
            f"# Cross-Story Multi-Topology Extraction Benchmark (`{self.guidance_mode}`)",
            "",
            f"- **Evaluated Stories ({len(self.story_slugs)})**: {', '.join(f'`{s}`' for s in self.story_slugs)}",
            "",
            "| Model | Runs | Overall Quality (Mean ± Std) | Strict Checks (Mean ± Std) | Step-Delta Checks | Cumulative State | Epistemic | Spatial/State | POV Retrieval | Edge/Flashback | Schema Hygiene | Total Tokens | Total Est. Cost (USD) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for a in self.aggregates:
            lines.append(
                f"| `{a.model_id}` | {a.n_runs} | **{a.overall_quality_mean:.1%} ± {a.overall_quality_std:.1%}** | "
                f"{a.strict_pass_mean:.1%} ± {a.strict_pass_std:.1%} | {a.step_delta_pass_mean:.1%} | "
                f"{a.cumulative_state_pass_mean:.1%} | {a.epistemic_score_mean:.1%} | "
                f"{a.spatial_state_score_mean:.1%} | {a.pov_retrieval_score_mean:.1%} | "
                f"{a.edge_flashback_score_mean:.1%} | {a.schema_hygiene_score_mean:.1%} | "
                f"{a.total_tokens:,} | ${a.total_cost_usd:.5f} |"
            )
        lines.append("")
        return "\n".join(lines)


# ============================================================================
# 1. Story Blueprints Catalog (Multiple 3K-Token Stories + Micro Baseline)
# ============================================================================
