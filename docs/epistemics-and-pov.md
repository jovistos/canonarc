# Epistemic State, Common Knowledge & POV Projection

Standard RAG and GraphRAG frameworks operate as an **omniscient narrator**: if a secret betrayal or object move occurs in Chapter 2, any semantic query in Chapter 3 surfaces that fact to every character in the story, causing **LLM metagaming** (characters acting on information they could not possibly know).

`canonarc` solves this with a **unified epistemic layer** (`epistemic_states` + `epistemic_group_members`) that models **who knows what, how they know it, higher-order beliefs (Order 1, 2, 3+), common knowledge, stale beliefs, deception, and disguise piercing** across Tiers 1–6.

---

## 1. Unified Epistemic Model (`EpistemicUpdate` & `ResolvedBelief`)

All epistemic beliefs — whether about an `entity`, `edge`, `alias`, or `episode` — are stored in a single append-only `epistemic_states` table alongside `epistemic_group_members` and resolved through recursive lineage CTEs.

### Scopes (`EpistemicScope`)

| Scope | Meaning | Storage & Resolution |
| :--- | :--- | :--- |
| `"chain"` | Private or asymmetric belief for an exact `observer_chain` (e.g., `["char_bob"]` at Order 1, `["char_bob", "char_alice"]` at Order 2, or `["char_bob", "char_alice", "char_bob"]` at Order 3). | Stored with canonical `observer_chain` (`"char_bob>char_alice"`) and `belief_order = len(chain)`. Matches only that exact chain. |
| `"group"` | **Common Knowledge** ($C_G(\varphi)$) shared among `group_members`. | Stored in $O(N)$ rows in `epistemic_group_members` instead of $O(N^k)$. Automatically matches **any** arbitrary-depth `observer_chain` where `set(observer_chain) ⊆ group_members`. |
| `"public"` | Universal common knowledge. | Single row matching any `observer_chain`. |

### Orthogonal Metadata & Deterministic `truth_status`

Every `EpistemicUpdate` records orthogonal epistemic attributes:
- **`status`**: `"active"` | `"forgotten"` | `"suppressed"` (later `"forgotten"` / `"suppressed"` rows retract prior beliefs for that chain without affecting other observers or higher-order beliefs about what others think they remember).
- **`source`**: `"perception"` | `"testimony"` | `"inference"` | `"memory"` | `"imagination"` | `"narration"`.
- **`representation`**: `"explicit"` | `"implicit"`.
- **`as_of_step`**: Temporal watermark referencing `graph_revisions` history — enables **zero-duplication stale beliefs** when ground truth mutates later while an observer is absent.
- **`believed_payload` & `is_deceptive`**: Optional JSON override for deception (`is_deceptive=True` with `source="testimony"`), false inference (`source="inference"`), or truthful partial/relayed testimony summaries (`believed_payload={"summary": "..."}` with default `is_deceptive=False`). For overridden episodes (`target_type="episode"` with `believed_payload={"summary": "..."}`, or `metadata={"relayed_summary": "..."}`), `canonarc` embeds the override summary into `believed_embedding` at write time for **0% ground-truth vector leakage**.

When resolved via `engine.resolve_pov(observer_chain, at_step=...) -> list[ResolvedBelief]`, `truth_status` is derived deterministically against ground truth:

| `truth_status` | Condition |
| :--- | :--- |
| `"aligned"` | `believed_value == ground_truth_value`, or a non-deceptive episode summary override (`is_deceptive=False` / `metadata["relayed_summary"]`) against an existing ground-truth episode |
| `"stale"` | Watermarked revision at `as_of_step` (with no payload override, or a non-deceptive graph override) diverges from current ground truth |
| `"deceived"` | `is_deceptive=True` override diverges from ground truth and `source == "testimony"` |
| `"false"` | Diverging override with `source != "testimony"` (e.g. `source == "inference"`), or a non-deceptive, non-watermarked graph override diverging from ground truth |
| `"unknown"` | Neither a ground-truth value nor a watermarked revision exists (or non-deceptive episode override with no ground-truth episode) |

---

## 2. Common Knowledge, Higher-Order Beliefs & Stale Watermarks

```python
from canonarc import (
    CanonArcEngine,
    EntityDelta,
    EntityRecord,
    EpistemicUpdate,
    StepDelta,
)

# Pass epistemic_default="closed" for strict partial observability (default is "open")
engine = CanonArcEngine(":memory:", epistemic_default="closed")
engine.register_entity(EntityRecord(entity_id="char_sally", canonical_name="Sally"), step=0)
engine.register_entity(EntityRecord(entity_id="char_anne", canonical_name="Anne"), step=0)
engine.register_entity(
    EntityRecord(
        entity_id="item_marble",
        kind="artifact",
        canonical_name="Marble",
        state={"location": "basket"},
    ),
    step=0,
)

# Step 1: Sally and Anne co-witness the marble in the basket (1 common-knowledge row)
engine.record_common_knowledge(
    step=1,
    group_members=["char_sally", "char_anne"],
    target_type="entity",
    target_key="item_marble",
    as_of_step=1,
)

# Step 2: Sally leaves; Anne secretly moves the marble to the box
engine.apply_delta(
    2,
    StepDelta(
        entities=[EntityDelta(entity_id="item_marble", state={"location": "box"})],
        epistemic_updates=[
            EpistemicUpdate(
                scope="chain",
                observer_chain=["char_anne"],
                target_type="entity",
                target_key="item_marble",
                as_of_step=2,
            )
        ],
    ),
)

# Order 1: Anne is aligned ("box"); Sally is stale ("basket")
anne = {b.target_key: b for b in engine.resolve_pov(["char_anne"], at_step=2)}
sally = {b.target_key: b for b in engine.resolve_pov(["char_sally"], at_step=2)}
assert anne["item_marble"].believed_value == {"location": "box"}
assert anne["item_marble"].truth_status == "aligned"
assert sally["item_marble"].believed_value == {"location": "basket"}
assert sally["item_marble"].truth_status == "stale"

# Order 2 & Order 3: Anne believes Sally believes (and believes Anne believes) "basket"
order2 = {b.target_key: b for b in engine.resolve_pov(["char_anne", "char_sally"], at_step=2)}
order3 = {b.target_key: b for b in engine.resolve_pov(["char_anne", "char_sally", "char_anne"], at_step=2)}
assert order2["item_marble"].believed_value == {"location": "basket"}
assert order3["item_marble"].believed_value == {"location": "basket"}

# Project directly into StepContext via pov_chain
ctx = engine.retrieve_context(
    step=3,
    mentions=["Marble"],
    pov_chain=["char_anne", "char_sally"],
    epistemic_default="closed",
)
assert ctx.entities[0].state == {"location": "basket"}
```

---

## 3. Episodic Witnessing, Deception & Selective Forgetting

Direct `participants` and `witnesses` on an `EpisodeRecord` are automatically compiled into a single `scope="group"` common-knowledge row (when `len >= 2`) or `scope="chain"` row (when `len == 1`).

```python
from canonarc import CanonArcEngine, EntityRecord, EpisodeRecord, StepDelta

engine = CanonArcEngine(":memory:")
for cid, name in [("char_arthur", "Arthur"), ("char_merlin", "Merlin"), ("char_mordred", "Mordred")]:
    engine.register_entity(EntityRecord(entity_id=cid, canonical_name=name), step=0)

# Step 10: Secret council meeting witnessed only by Arthur and Merlin
engine.commit_step(
    step=10,
    delta=StepDelta(
        episodes=[
            EpisodeRecord(
                episode_id="ep_dragon_egg",
                predicate="secret_vault",
                summary="Merlin sealed the dragon egg inside the beneath-altar vault.",
                participants={"char_merlin": "actor", "char_arthur": "witness"},
                witnesses=["char_merlin", "char_arthur"],
                salience=9.0,
            )
        ]
    ),
)

# Step 20: Mordred is deceived with a cover story (believed_embedding computed at write time)
engine.record_belief(
    step=20,
    observer_chain=["char_mordred"],
    target_type="episode",
    target_key="ep_dragon_egg",
    source="testimony",
    believed_payload={"summary": "Merlin destroyed the dragon egg in the northern furnace."},
    is_deceptive=True,
)

# Mordred's POV at Step 25 recalls the cover story, never the vault!
ctx_mordred = engine.retrieve_context(
    step=25,
    text="Mordred wondered about the northern furnace.",
    mentions=["Mordred"],
    pov_entity_ids=["char_mordred"],
)
assert ctx_mordred.episodes[0].summary == "Merlin destroyed the dragon egg in the northern furnace."

# Step 30: Mordred's memory of the event is magically suppressed
engine.record_belief(
    step=30,
    observer_chain=["char_mordred"],
    target_type="episode",
    target_key="ep_dragon_egg",
    status="suppressed",
)
ctx_after_wipe = engine.retrieve_context(
    step=35,
    text="Mordred thought about the dragon egg.",
    mentions=["Mordred"],
    pov_entity_ids=["char_mordred"],
)
assert ctx_after_wipe.episodes == []
```

---

## 4. Disguises & Persona Masking (`target_type="alias"`)

In espionage, mystery, and RPG narratives, a character can operate under a disguise (`AliasRecord(kind="disguise", persona_name=...)`). Disguise piercing is controlled by `target_type="alias"` beliefs in `epistemic_states` (keyed by `CausalStore.alias_subject_key(entity_id, alias)`):

- **Fooled Observers (no active piercing belief):**
  - The entity is masked to `entity_id="masked:<true_id>"` and `canonical_name=persona_name` (e.g., `"The Old Beggar"`).
  - All `base_attributes`, `private_state`, and hidden `stance` edges belonging to the true identity are stripped.
  - Only outward `facade` edges are used for voice exemplar selection.
- **Pierced Observers (active `target_type="alias"` belief without a deceptive override):**
  - The mention resolves to the true `entity_id` (`"char_odysseus"`), with `entity.disguised_as = "The Old Beggar"`.

```python
from canonarc import AliasRecord, CausalStore, EntityDelta, StepDelta

# Step 10: Odysseus adopts a beggar disguise
engine.commit_step(
    step=10,
    delta=StepDelta(
        entities=[
            EntityDelta(
                entity_id="char_odysseus",
                add_aliases=[
                    AliasRecord(
                        alias="the old beggar",
                        entity_id="char_odysseus",
                        kind="disguise",
                        persona_name="The Old Beggar",
                    )
                ],
            )
        ]
    ),
)

# Only Odysseus and Eurycleia pierce the disguise
alias_key = CausalStore.alias_subject_key("char_odysseus", "the old beggar")
engine.record_common_knowledge(
    step=10,
    group_members=["char_odysseus", "char_eurycleia"],
    target_type="alias",
    target_key=alias_key,
)

# Later at Step 40, Telemachus pierces the disguise too
engine.record_belief(
    step=40,
    observer_chain=["char_telemachus"],
    target_type="alias",
    target_key=alias_key,
)
```

---

## 5. Private State, Provenance Redaction, `facade` Edges & Open vs. Closed Defaults

When `pov_chain` or `pov_entity_ids` is active, `retrieve_context()` enforces four boundaries across Tiers 1–6:

1. **`epistemic_default="open"` vs. `"closed"`:**
   - `"open"` *(default on `CanonArcEngine`)*: Untracked entities, edges, and non-disguise aliases fall back to ground truth (episodes and disguises are **never** auto-exposed).
   - `"closed"`: Strict partial observability — only entities, edges, aliases, and episodes explicitly tracked in `epistemic_states` are visible.
2. **`private_state` Isolation:**
   - `EntityRecord.private_state` is preserved **only** for a 1st-order self-observer (`len(observer_chain) == 1` and `entity_id == observer_chain[0]`, excluding multi-POV `"all"` intersection). For all other observers and higher-order chains, `private_state` is emptied (`{}`).
3. **Causal Provenance Redaction (`caused_by_episode_id` & `reason`):**
   - If Arthur's mood is `"tense"` because of `caused_by_episode_id="ep_secret_poisoning"`, an observer who does **not** hold an active, truthful belief about `"ep_secret_poisoning"` sees `mood: tense`, while `caused_by_episode_id` and `reason` are redacted to `None`.
4. **Outward `facade` vs. Private `stance` Edges:**
   - If the source of an edge is not a 1st-order self-observer and a `facade` edge exists for `(source_id, target_id)`, the hidden `stance` edge is concealed so the observer only perceives the outward `[facade]` relationship.

---

## 6. Multi-POV Projection Modes (`pov_mode="any"` vs. `"all"`), Gap Markers & Common-Knowledge Metadata

- **Single Higher-Order Chain (`pov_chain=["char_bob", "char_alice"]`):**
  - Projects the world state through what `char_bob` believes `char_alice` knows (arbitrary depth).
- **Multiple 1st-Order Observers (`pov_entity_ids=["char_arthur", "char_lancelot"]`):**
  - **`pov_mode="any"` *(default — union)*:** An episode, pierced disguise, or provenance link is visible if **at least one** of the listed POV entities knows it. Direct witnessing (`source="perception"`) dominates secondhand testimony when combining observers.
  - **`pov_mode="all"` *(shared intersection / common ground)*:** Visible **only if every** listed POV entity knows it (and shares the same believed value). If one observer directly witnessed an episode while another only received a truthful relayed recap, conservative common ground projects only the relayed summary (never leaking unwitnessed details).
- **POV, Co-Witness & Direct vs. Secondhand Provenance Metadata on `StepContext`:**
  - `retrieve_context()` preserves `pov_chain`, `pov_entity_ids`, and `pov_mode` on the returned `StepContext`, resolves canonical names for POV entities in `entity_names` (even if off-screen), populates `common_knowledge_episode_ids` with the subset of returned episodes backed by active `scope in ("group", "public")` beliefs, and populates `episode_provenance: dict[str, EpisodeEpistemicMeta]` recording `source`, `formed_at_step`, `is_direct_witness`, `is_relayed_summary`, `is_deceived`, `is_common_knowledge`, and optional `informed_by`.
  - For testimony-only episodes (`is_direct_witness=False`), `DefaultEpisodeRanker` suppresses `location_bonus`, clears `location_id`, anchors recency decay to `formed_at_step`, and scores against `believed_embedding` when a relayed summary is present. When `source="testimony"` has no relayed summary (`believed_payload=None`), configure `EpisodicScoringPolicy.testimony_without_summary` (`"omit"` default, which drops the episode to avoid verbatim leakage; `"stub"` for a non-leaking placeholder; or `"verbatim"` to opt back into rendering the raw summary).
  - Presets such as `ConversationalPreset` use `episode_provenance` to render an explicit nested perspective header (e.g., `Perspective: What Alice knows about Bob's knowledge`), distinguish direct co-witnessing (`| co-present`) from group briefings (`| shared briefing`), and tag secondhand turns as `[Turn X | reported at Turn Y (secondhand...)]` without leaking witness lists or `"deceived"` flags.
- **Non-Leaking Epistemic Gap Markers (`include_epistemic_gaps=True`):**
  - Pass `include_epistemic_gaps=True` to `retrieve_context()` (available on `CanonArcEngine` and `TimelineSession`) to surface contiguous stretches of episodes unobserved by the active POV in `StepContext.episode_gaps` (`list[EpisodeGap(start_step, end_step, count)]`).
  - **Pre-truncation & direct-witness invariant:** Gaps are computed by comparing *all* lineage episode steps up to `cutoff_step` against *all* directly witnessed episode steps (`is_direct_witness=True`) prior to `top_k_episodes` ranking/truncation—so episodes dropped for prompt budget are never falsely labeled as absences, while turns only learned secondhand via testimony/recaps still remain in `episode_gaps` because the POV observer was not directly present.
  - **Zero-leakage invariant:** Each `EpisodeGap` carries only step bounds and a count (no summaries, speakers, locations, or predicates). When rendered chronologically in `ConversationalPreset(order_episodes_by="step")`, gap markers interleave cleanly into the conversation history (e.g., `- [Turns 1–12: 12 turns occurred while absent/unobserved]`).

---

## 7. Epistemic Diff & Introspection (`epistemic_diff`)

Use `engine.epistemic_diff(observer_a, observer_b, *, at_step=..., perspective=...) -> EpistemicDiffReport` (also available on `TimelineSession` and via CLI) to detect knowledge gaps and communication needs between two agents:

- **`perspective="subjective"` *(default — anti-metagaming)*:** Compares `resolve_pov([observer_a])` against `resolve_pov([observer_a, observer_b])`. Returns only the discrepancies `observer_a` *believes* exist between itself and `observer_b`, with `ground_truth_value=None`. If `observer_a` is unaware that `observer_b` secretly moved an object, `epistemic_diff(observer_a, observer_b, perspective="subjective")` reports **zero gaps**.
- **`perspective="omniscient"` *(evaluation / GM debugging)*:** Compares `resolve_pov([observer_a])` against `resolve_pov([observer_b])` and attaches `ground_truth_value` to every `BeliefGap`.

Each `BeliefGap` classifies the discrepancy as `"missing"`, `"stale"`, `"deceived"`, `"false"`, or `"divergent"`.

```python
# Anne knows the marble moved to the box (step 2), and knows Sally still thinks it is in the basket (step 1)
anne_diff = engine.epistemic_diff("char_anne", "char_sally", at_step=2, perspective="subjective")
assert anne_diff.gaps[0].target_key == "item_marble"
assert anne_diff.gaps[0].gap_kind == "stale"
assert anne_diff.gaps[0].ground_truth_value is None  # no ground-truth leakage

# Sally does NOT metagame Anne's secret move
sally_diff = engine.epistemic_diff("char_sally", "char_anne", at_step=2, perspective="subjective")
assert sally_diff.gaps == []

# Omniscient evaluation view exposes the ground truth gap
omni_diff = engine.epistemic_diff("char_sally", "char_anne", at_step=2, perspective="omniscient")
assert omni_diff.gaps[0].ground_truth_value == {"location": "box"}
```

**CLI Inspection & Diff:**

```bash
# Inspect higher-order POV world state (what char_anne believes char_sally knows)
canonarc inspect world.sqlite --pov-chain char_anne>char_sally --step 4 --epistemic-default closed

# Compare subjective (anti-metagaming) or omniscient belief gaps
canonarc epistemic-diff world.sqlite char_anne char_sally --step 2 --perspective subjective
canonarc epistemic-diff world.sqlite char_sally char_anne --step 2 --perspective omniscient --target-types entity --json
```

---

## 8. Pluggable Write-Side Observability (`ObservabilityPolicy`)

Domain physics (who sees what when a `StepDelta` mutates the world) stay decoupled from core storage via `ObservabilityPolicy` (`canonarc.observability`), injected into `CanonArcEngine(observability_policy=...)`:

- **`ExplicitWitnessPolicy` *(default)*:** Compiles `EpisodeRecord.participants` and `EpisodeRecord.witnesses` into a single `scope="group"` common-knowledge row (or `scope="chain"` for a single witness) and appends explicit `delta.epistemic_updates` afterward so manual overrides and suppressions take precedence at the same step.
- **`CoLocationObservabilityPolicy` *(opt-in for spatial / embodied simulations)*:** Parameterized by `restricted_rooms: dict[str, set[str]]` and `hidden_triggers: dict[str, set[str]]`. Whenever an entity, edge, or episode mutates at `step` in `location_id`, it automatically emits a single `scope="group"` common-knowledge watermark (`as_of_step=step`) for all co-located, unrestricted agents (covering Orders 1, 2, 3+ in $O(N)$ writes). Absent agents receive no update, so their prior `as_of_step` automatically resolves as `"stale"` on read.

```python
from canonarc import (
    CanonArcEngine,
    CoLocationObservabilityPolicy,
    EntityDelta,
    EntityRecord,
    StepDelta,
)

policy = CoLocationObservabilityPolicy(
    restricted_rooms={"loc_vault": {"char_charlie"}},
    hidden_triggers={"item_switch": {"secret_armed"}},
)
engine = CanonArcEngine(":memory:", epistemic_default="closed", observability_policy=policy)

engine.register_entity(EntityRecord(entity_id="char_sally", canonical_name="Sally", state={"location": "loc_kitchen"}), step=0)
engine.register_entity(EntityRecord(entity_id="char_anne", canonical_name="Anne", state={"location": "loc_kitchen"}), step=0)
engine.register_entity(EntityRecord(entity_id="item_marble", kind="artifact", canonical_name="Marble", state={"location": "loc_kitchen"}), step=0)

# Step 1: Co-located mutation in loc_kitchen -> automatic group common-knowledge watermark for Sally & Anne
engine.apply_delta(1, StepDelta(entities=[EntityDelta(entity_id="item_marble", state={"location": "loc_kitchen", "container": "basket"})]))

# Step 2: Sally leaves for loc_garden
engine.apply_delta(2, StepDelta(entities=[EntityDelta(entity_id="char_sally", state={"location": "loc_garden"})]))

# Step 3: Anne moves marble to box -> only Anne gets watermarked; Sally automatically resolves as "stale"
engine.apply_delta(3, StepDelta(entities=[EntityDelta(entity_id="item_marble", state={"location": "loc_kitchen", "container": "box"})]))
```

---

## 9. Testimony, Overhearing & Recap Propagation Helpers

When a previously absent participant learns about an earlier episode later in a conversation (via a recap/briefing or by overhearing), CanonArc provides two ergonomic layers on top of `record_epistemics()`:

1. **Direct Engine Helper (`engine.propagate_episode_awareness(...)` / `session.propagate_episode_awareness(...)`):**
   Avoids manually constructing `EpistemicUpdate` lists in custom ingestion loops:
   - `source="testimony"` for recaps/briefings; `source="perception"` for overhearing/eavesdropping.
   - `common_knowledge=True` emits `scope="group"` (combining `listeners` and `co_present` so both 1st- and 2nd-order POVs reflect shared awareness); `common_knowledge=False` emits private `scope="chain"` updates (e.g., secret overhearing where others remain unaware the listener heard).
   - `believed_payload={"summary": "..."}` with default `is_deceptive=False` (or `metadata={"relayed_summary": "..."}`) records a **truthful partial/paraphrased recap** with zero-leak believed embeddings and `truth_status="aligned"` (the listener is marked `aware`, not `deceived`).
   - `believed_payload={"summary": "..."}` with `is_deceptive=True` records a **deceptive/false recap** with zero-leak believed embeddings and `truth_status="deceived"`.

```python
# Truthful partial recap: Bob briefs Charlie on ep_vault in front of Alice (common knowledge)
engine.propagate_episode_awareness(
    step=3,
    episode_ids=["ep_vault"],
    listeners=["charlie"],
    co_present=["alice", "bob"],
    source="testimony",
    common_knowledge=True,
    believed_payload={
        "summary": "Bob told Charlie the vault code is 4815.",
    },
    metadata={"informed_by": "bob"},
)

# Secret overhearing: Charlie hears ep_distrust from outside (others do not know)
engine.propagate_episode_awareness(
    step=4,
    episode_ids=["ep_distrust"],
    listeners=["charlie"],
    source="perception",
    common_knowledge=False,
)
```

2. **Optional Join/Re-Entry Linker (`link_recap_or_overhearing(...)`):**
   For conversational pipelines that want automatic linking without brittle text regexes:
   - Uses `detect_joining_participants()` (pure graph `location_id` transition check) and `find_unobserved_episodes()` to trigger **only** when a previously absent participant joins or speaks (0 LLM calls on normal turns).
   - Prompts any `JsonCompletionClient` or callable with only the current turn and the joining participant's missed episodes, strictly validates returned `episode_id`s and listeners against the candidate set, and emits `EpistemicUpdate` items only for the specific episodes actually recapped or overheard.

```python
from canonarc import link_recap_or_overhearing

updates = link_recap_or_overhearing(
    engine,
    step=3,
    turn_text="Bob: Hey Charlie, quick catch-up—the vault code is 4815.",
    client=llm_client,
    apply=True,  # commits validated EpistemicUpdate rows via record_epistemics()
)
```

3. **Presence-Segment & Absence-Cohort Helpers (`get_presence_segments`, `get_absence_intervals`, `get_segment_cohort`):**
   Compute contiguous physical presence/absence spans and segment-level participant cohorts directly from committed `location_id` state and episode witnesses (zero LLM calls, zero external metadata):

```python
from canonarc import get_absence_intervals, get_segment_cohort

gaps = get_absence_intervals(engine, "charlie")
cohort = get_segment_cohort(engine, gaps[0])
# cohort.always_present, cohort.partially_present, cohort.always_absent
```

   Note that these helpers strictly report *physical presence and direct witness cohorts*—later testimony or recaps do not alter past `AbsenceInterval` spans. Use `engine.resolve_pov()` or `find_unobserved_episodes()` when querying *epistemic knowledge*.
