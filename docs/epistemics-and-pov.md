# Epistemic State, Common Knowledge & POV Projection

Standard RAG and GraphRAG frameworks operate as an **omniscient narrator**: if a secret betrayal or object move occurs in Chapter 2, any semantic query in Chapter 3 surfaces that fact to every character in the story, causing **LLM metagaming** (characters acting on information they could not possibly know).

`canonarc` solves this with a **unified epistemic layer** (`epistemic_states` + `epistemic_group_members`) that models **who knows what, how they know it, higher-order beliefs (Order 1, 2, 3+), common knowledge, stale beliefs, deception, and disguise piercing** across Tiers 1–6.

The examples below use the current layered API: an immutable **`World`** composition root, an immutable **`Timeline`** handle bound to one timeline, and per-domain services (`tl.entities`, `tl.epistemics`, `tl.episodes`, `tl.voice`, `tl.checkpoints`). There is no engine facade; every write goes through `tl.commit_step(...)`, and a handle obtained from `world.timeline("main")` is never mutated in place.

---

## 1. Unified Epistemic Model (`EpistemicUpdate` & `ResolvedBelief`)

All epistemic beliefs — whether about an `entity`, `edge`, `alias`, or `episode` — are stored in a single append-only `epistemic_states` table alongside `epistemic_group_members` and resolved through recursive lineage CTEs.

### Scopes (`EpistemicScope`)

| Scope | Meaning | Storage & Resolution |
| :--- | :--- | :--- |
| `"chain"` | Private or asymmetric belief for an exact `observer_chain` (e.g., `["char_bob"]` at Order 1, `["char_bob", "char_alice"]` at Order 2, or `["char_bob", "char_alice", "char_bob"]` at Order 3). | Stored with a canonical `observer_chain` (`"char_bob>char_alice"`) and `belief_order = len(chain)`. Matches only that exact chain. |
| `"group"` | **Common Knowledge** ($C_G(\varphi)$) shared among `group_members`. | Stored as one `epistemic_states` row plus $O(N)$ rows in `epistemic_group_members` instead of $O(N^k)$. Automatically matches **any** arbitrary-depth `observer_chain` where `set(observer_chain) ⊆ group_members`. |
| `"public"` | Universal common knowledge. | Single row matching any `observer_chain`. |

A `ResolvedBelief` always reports `belief_order = len(observer_chain)` for the chain that was queried, even when the underlying row is a group/public belief (whose stored `belief_order` is `0`).

### Orthogonal Metadata & Deterministic `truth_status`

Every `EpistemicUpdate` records orthogonal epistemic attributes:
- **`status`**: `"active"` | `"forgotten"` | `"suppressed"` (later `"forgotten"` / `"suppressed"` rows retract prior beliefs for that chain without affecting other observers or higher-order beliefs about what others think they remember).
- **`source`**: `"perception"` | `"testimony"` | `"inference"` | `"memory"` | `"imagination"` | `"narration"`.
- **`representation`**: `"explicit"` | `"implicit"`.
- **`as_of_step`**: Temporal watermark into `graph_revisions` history for `entity`/`edge`/`alias` targets — enables **zero-duplication stale beliefs** when ground truth mutates later while an observer is absent.
- **`believed_payload` & `is_deceptive`**: Optional JSON override for deception (`is_deceptive=True` with `source="testimony"`), false inference (`source="inference"`), or truthful partial/relayed testimony summaries (`believed_payload={"summary": "..."}` with default `is_deceptive=False`). For overridden episodes (`target_type="episode"` with `believed_payload={"summary": "..."}`, or `metadata={"relayed_summary": "..."}`), `canonarc` embeds the override summary into `believed_embedding` at write time for **0% ground-truth vector leakage**.

When resolved via `tl.epistemics.resolve_pov(observer_chain, at_step=...) -> list[ResolvedBelief]`, `truth_status` is derived deterministically against ground truth:

| `truth_status` | Condition | Story Example |
| :--- | :--- | :--- |
| `"aligned"` | `believed_value == ground_truth_value`, or a non-deceptive episode payload override (`is_deceptive=False`, including `metadata["relayed_summary"]`) against an existing ground-truth episode | Anne watches the marble move to the box, or Charlie receives a truthful partial recap of the council meeting. |
| `"stale"` | No payload override and the believed value diverges from current ground truth (or a watermarked revision exists when there is no current ground truth); or a non-deceptive, watermarked graph override that diverges | Sally saw the marble in the basket at Step 1 (`as_of_step=1`); Anne moved it to the box at Step 2 while Sally was away. |
| `"deceived"` | `is_deceptive=True` override that does not match an existing ground-truth value (or has no ground truth) and `source == "testimony"` | Mordred is told the cover story *"Merlin burned the egg"* (`is_deceptive=True`, `source="testimony"`). |
| `"false"` | `is_deceptive=True` override that does not match an existing ground-truth value (or has no ground truth) with `source != "testimony"` (e.g. `source == "inference"`), or a non-deceptive, non-watermarked graph override diverging from ground truth | A detective misinterprets a clue and infers the wrong suspect (`source="inference"`, `is_deceptive=True`). |
| `"unknown"` | Neither a ground-truth value nor a watermarked revision exists and there is no payload override, or a non-deceptive episode override with no ground-truth episode | A belief references a target that was never committed or has been tombstoned with no watermark. |

```mermaid
flowchart TD
    Start["Resolve belief vs. ground truth"] --> Match{"believed_value ==<br/>ground_truth?"}
    Match -- "Yes" --> Aligned["aligned"]
    Match -- "No" --> EpSafe{"Non-deceptive episode<br/>override with existing<br/>ground-truth episode?"}
    EpSafe -- "Yes" --> Aligned
    EpSafe -- "No" --> Dec{"is_deceptive=True<br/>override?"}
    Dec -- "Yes" --> Src{"source == 'testimony'?"}
    Src -- "Yes" --> Deceived["deceived"]
    Src -- "No" --> False["false"]
    Dec -- "No" --> WM{"Watermarked (as_of_step)<br/>or no override with<br/>ground truth?"}
    WM -- "Yes" --> Stale["stale"]
    WM -- "No" --> HasOv{"Non-watermarked<br/>graph override?"}
    HasOv -- "Yes" --> False
    HasOv -- "No" --> Unknown["unknown"]
```

---

## 2. Common Knowledge, Higher-Order Beliefs & Stale Watermarks

```python
from canonarc import (
    EpistemicUpdate,
    POVSpec,
    RetrievalQuery,
    StepDelta,
    World,
    WorldPolicy,
)
from canonarc.models import EntityDelta, EntityInput

# Pass policy=WorldPolicy(epistemic_default="closed") for strict partial
# observability (the WorldPolicy default is "open").
world = World(":memory:", policy=WorldPolicy(epistemic_default="closed"))
tl = world.timeline("main")

tl.entities.register(EntityInput(entity_id="char_sally", canonical_name="Sally"), step=0)
tl.entities.register(EntityInput(entity_id="char_anne", canonical_name="Anne"), step=0)
tl.entities.register(
    EntityInput(
        entity_id="item_marble",
        kind="artifact",
        canonical_name="Marble",
        state={"location": "basket"},
    ),
    step=0,
)

# Step 1: Sally and Anne co-witness the marble in the basket (1 common-knowledge row)
tl.epistemics.record_common_knowledge(
    step=1,
    group_members=["char_sally", "char_anne"],
    target_type="entity",
    target_key="item_marble",
    as_of_step=1,
)

# Step 2: Sally does not observe; Anne secretly moves the marble to the box
tl.commit_step(
    2,
    delta=StepDelta(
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
    record_checkpoint=False,
)

# Order 1: Anne is aligned ("box"); Sally is stale ("basket")
anne = {b.target_key: b for b in tl.epistemics.resolve_pov(["char_anne"], at_step=2)}
sally = {b.target_key: b for b in tl.epistemics.resolve_pov(["char_sally"], at_step=2)}
assert anne["item_marble"].believed_value == {"location": "box"}
assert anne["item_marble"].truth_status == "aligned"
assert sally["item_marble"].believed_value == {"location": "basket"}
assert sally["item_marble"].truth_status == "stale"

# Order 2 & Order 3: Anne believes Sally believes (and believes Anne believes) "basket"
order2 = {b.target_key: b for b in tl.epistemics.resolve_pov(["char_anne", "char_sally"], at_step=2)}
order3 = {b.target_key: b for b in tl.epistemics.resolve_pov(["char_anne", "char_sally", "char_anne"], at_step=2)}
assert order2["item_marble"].believed_value == {"location": "basket"}
assert order3["item_marble"].believed_value == {"location": "basket"}

# Project a higher-order POV directly into StepContext via POVSpec.nested(...)
ctx = tl.retrieve_context(
    3,
    RetrievalQuery(
        text="Marble",
        mentions=("Marble",),
        pov=POVSpec.nested("char_anne", "char_sally", epistemic_default="closed"),
        top_k_episodes=5,
    ),
)
assert ctx.is_pov and ctx.view.pov_mode == "all"
assert ctx.entities[0].state == {"location": "basket"}
```

---

## 3. Episodic Witnessing, Deception & Selective Forgetting

Under the default `ExplicitWitnessPolicy`, direct `participants` and `witnesses` on an episode are automatically compiled into a single `scope="group"` common-knowledge row (when the unique witness set has `len >= 2`) or a `scope="chain"` row (when it has `len == 1`).

```python
from canonarc import EpisodeInput, POVSpec, RetrievalQuery, StepDelta, World
from canonarc.models import EntityInput

world = World(":memory:")
tl = world.timeline("main")
for cid, name in [("char_arthur", "Arthur"), ("char_merlin", "Merlin"), ("char_mordred", "Mordred")]:
    tl.entities.register(EntityInput(entity_id=cid, canonical_name=name), step=0)

# Step 10: Secret council meeting witnessed only by Arthur and Merlin
tl.commit_step(
    step=10,
    delta=StepDelta(
        episodes=[
            EpisodeInput(
                episode_id="ep_dragon_egg",
                predicate="secret_vault",
                summary="Merlin sealed the dragon egg inside the beneath-altar vault.",
                participants={"char_merlin": "actor", "char_arthur": "witness"},
                witnesses=["char_merlin", "char_arthur"],
                salience=9.0,
            )
        ]
    ),
    record_checkpoint=False,
)

# Step 20: Mordred is deceived with a cover story (believed_embedding computed at write time)
tl.epistemics.record_belief(
    step=20,
    observer_chain=["char_mordred"],
    target_type="episode",
    target_key="ep_dragon_egg",
    source="testimony",
    believed_payload={"summary": "Merlin destroyed the dragon egg in the northern furnace."},
    is_deceptive=True,
)

# Mordred's POV at Step 25 recalls the cover story, never the vault!
ctx_mordred = tl.retrieve_context(
    25,
    RetrievalQuery(
        text="Mordred wondered about the northern furnace.",
        mentions=("Mordred",),
        pov=POVSpec.single("char_mordred"),
    ),
)
assert ctx_mordred.episodes[0].summary == "Merlin destroyed the dragon egg in the northern furnace."
assert ctx_mordred.view.episode_provenance["ep_dragon_egg"].is_deceived is True

# Step 30: Mordred's memory of the event is magically suppressed
tl.epistemics.record_belief(
    step=30,
    observer_chain=["char_mordred"],
    target_type="episode",
    target_key="ep_dragon_egg",
    status="suppressed",
)
ctx_after_wipe = tl.retrieve_context(
    35,
    RetrievalQuery(
        text="Mordred thought about the dragon egg.",
        mentions=("Mordred",),
        pov=POVSpec.single("char_mordred"),
    ),
)
assert ctx_after_wipe.episodes == []
```

---

## 4. Disguises & Persona Masking (`target_type="alias"`)

In espionage, mystery, and RPG narratives, a character can operate under a disguise (`AliasRecord(kind="disguise", persona_name=...)`). Disguise piercing is controlled by `target_type="alias"` beliefs in `epistemic_states` (keyed by `canonarc.keys.alias_subject_key(entity_id, alias)`):

- **Fooled Observers (no active piercing belief):**
  - The entity is masked to `entity_id="masked:<true_id>"` and `canonical_name=persona_name` (e.g., `"The Old Beggar"`).
  - All `base_attributes`, `private_state`, and hidden `stance` edges belonging to the true identity are stripped.
  - Only outward `facade` edges are used for voice exemplar selection.
- **Pierced Observers (active `target_type="alias"` belief whose resolved `truth_status` is neither `"deceived"` nor `"false"`, and which is not itself a masked override):**
  - The mention resolves to the true `entity_id` (`"char_odysseus"`), with `entity.disguised_as = "The Old Beggar"`.

```python
from canonarc import POVSpec, RetrievalQuery, StepDelta, World
from canonarc.keys import alias_subject_key
from canonarc.models import AliasRecord, EntityDelta, EntityInput

# World defaults to epistemic_default="open": untracked entities fall back to ground truth.
world = World(":memory:")
tl = world.timeline("main")
for cid, name in [("char_odysseus", "Odysseus"), ("char_eurycleia", "Eurycleia"), ("char_telemachus", "Telemachus")]:
    tl.entities.register(EntityInput(entity_id=cid, canonical_name=name), step=0)

# Step 10: Odysseus adopts a beggar disguise
tl.commit_step(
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
    record_checkpoint=False,
)

# Only Odysseus and Eurycleia pierce the disguise
alias_key = alias_subject_key("char_odysseus", "the old beggar")
tl.epistemics.record_common_knowledge(
    step=10,
    group_members=["char_odysseus", "char_eurycleia"],
    target_type="alias",
    target_key=alias_key,
)

# Telemachus is fooled: a synthetic masked entity, no true identity state
ctx_fooled = tl.retrieve_context(
    20,
    RetrievalQuery(
        text="The old beggar waited by the gate.",
        mentions=("the old beggar",),
        pov=POVSpec.single("char_telemachus"),
    ),
)
assert ctx_fooled.entities[0].entity_id == "masked:char_odysseus"
assert ctx_fooled.entities[0].canonical_name == "The Old Beggar"

# Odysseus pierces it: the true entity is exposed and annotated with the persona
ctx_pierced = tl.retrieve_context(
    20,
    RetrievalQuery(
        text="The old beggar waited by the gate.",
        mentions=("the old beggar",),
        pov=POVSpec.single("char_odysseus"),
    ),
)
assert ctx_pierced.entities[0].entity_id == "char_odysseus"
assert ctx_pierced.entities[0].disguised_as == "The Old Beggar"

# Later at Step 40, Telemachus pierces the disguise too
tl.epistemics.record_belief(
    step=40,
    observer_chain=["char_telemachus"],
    target_type="alias",
    target_key=alias_key,
)
ctx_later = tl.retrieve_context(
    45,
    RetrievalQuery(
        text="The old beggar waited by the gate.",
        mentions=("the old beggar",),
        pov=POVSpec.single("char_telemachus"),
    ),
)
assert ctx_later.entities[0].entity_id == "char_odysseus"
```

> Under `epistemic_default="closed"`, piercing the alias reveals the true identity but the entity itself must also be tracked by an `entity` belief; otherwise the closed-world filter still hides it.

---

## 5. Private State, Provenance Redaction, `facade` Edges & Open vs. Closed Defaults

When a POV (`POVSpec`/`POVView`) is active, `retrieve_context()` enforces four boundaries across Tiers 1–6:

1. **`epistemic_default="open"` vs. `"closed"`:**
   - `"open"` *(default on `WorldPolicy`)*: Untracked entities, edges, and non-disguise aliases fall back to ground truth (episodes and disguises are **never** auto-exposed).
   - `"closed"`: Strict partial observability — only entities, edges, and episodes explicitly tracked in `epistemic_states` are visible. Disguise aliases stay masked unless pierced by an active alias belief; non-disguise aliases still resolve lexically, but the entity they point at remains subject to closed-world entity visibility.
   - A `POVSpec` can override the world policy for one query via `epistemic_default=...`; otherwise `ResolvedPOV.from_spec(...)` inherits `WorldPolicy.epistemic_default`.
2. **`private_state` Isolation:**
   - `EntityRecord.private_state` is preserved **only** for a 1st-order self-observer (`len(observer_chain) == 1` and `entity_id == observer_chain[0]`, excluding multi-POV `"all"` intersection). For all other observers and higher-order chains, `private_state` is emptied (`{}`).
3. **Causal Provenance Redaction (`caused_by_episode_id` & `reason`):**
   - If Arthur's mood is `"tense"` because of `caused_by_episode_id="ep_secret_poisoning"`, an observer who does **not** hold an active, truthful belief about `"ep_secret_poisoning"` sees `mood: tense`, while `caused_by_episode_id` and `reason` are redacted to `None`. The same rule applies to edges.
4. **Outward `facade` vs. Private Layer Edges:**
   - If the source of an edge is not a 1st-order self-observer and a `facade` edge exists for `(source_id, target_id)`, any non-facade edge whose `relation_type` is in `GraphPolicy.edge_layer_order` (default `("stance", "facade")`) is concealed so the observer only perceives the outward `[facade]` relationship.

---

## 6. Multi-POV Projection Modes (`mode="any"` vs. `"all"`), Gap Markers & Common-Knowledge Metadata

`POVSpec` (defined in `canonarc.epistemics.pov`, re-exported from `canonarc` and `canonarc.engine`) is the single query-side description of orientation; `ResolvedPOV.from_spec(...)` normalizes it once per retrieval. All POV projection is owned by a single `EpistemicProjector` (`canonarc.epistemics`): `project_mentions()`, `project_graph()`, `project_episodes()`, `compute_episode_gaps()`, `build_pov_view()`, and `build_omniscient_view()`. Because episodes are substituted with believed summaries/embeddings **before** ranking, even custom `EpisodeRanker` plugins see only redacted candidates.

- **Single Higher-Order Chain (`POVSpec.nested("char_bob", "char_alice")`):**
  - Projects the world state through what `char_bob` believes `char_alice` knows (arbitrary depth). A nested spec always uses `mode="all"`.
- **Single 1st-Order Observer (`POVSpec.single("char_anne", epistemic_default="closed")`):**
  - Projects through one observer chain; use this for the common anti-metagaming case.
- **Multiple 1st-Order Observers (`POVSpec.multi(["char_arthur", "char_lancelot"], mode=...)`):**
  - **`mode="any"` *(default — union)*:** An episode, pierced disguise, or provenance link is visible if **at least one** of the listed POV entities knows it. Direct witnessing (`source="perception"` without an override) dominates secondhand testimony when combining observers.
  - **`mode="all"` *(shared intersection / common ground)*:** Visible **only if every** listed POV entity knows it (and shares the same believed value). If one observer directly witnessed an episode while another only received a truthful relayed recap, conservative common ground projects only the relayed summary (never leaking unwitnessed details).
- **Audience Scopes — `POVSpec.public()` and `POVSpec.reader()`:**
  - `POVSpec.public(*, epistemic_default="closed", include_epistemic_gaps=False)` matches **only** `scope == "public"` belief rows. It is a strictly restricted spectator view (`scope_mode="public"`, `is_pov=True`) that always redacts `private_state` and keeps unpierced `disguise` aliases masked unless a public belief pierces them.
  - `POVSpec.reader(*, reader_id="__reader__", epistemic_default="open", include_epistemic_gaps=False)` models audience/reader knowledge for localization and creative writing: `scope == "public"` rows plus beliefs whose observer chain is exactly `(reader_id,)`. The open default lets narrated scene events through, while `private_state` and unpierced disguises stay hidden until explicitly pierced for the reader chain or publicly.
  - Both scopes use `ResolvedPOV.is_pov == True`; the public scope has no entity chain and resolves through an internal sentinel so it can never fall through to the omniscient view.
- **Orientation Metadata on `StepContext`:**
  - Orientation-specific metadata lives behind the discriminated `ctx.view` union, with `ctx.is_pov` as the convenience flag. POV contexts carry a `POVView` with `pov_chain`, `pov_entity_ids`, `pov_mode`, `episode_gaps`, `common_knowledge_episode_ids`, and `episode_provenance`. Omniscient (no-POV) contexts carry an `OmniscientView` with `episode_awareness` and `epistemic_beliefs`; their `ctx.episodes` are ground-truth `EpisodeRecord`s. In a POV context, `ctx.episodes` are the projected records returned by the ranker, so a deceptive or relayed episode carries the believed summary rather than the stored one.
  - `retrieve_context()` preserves those fields on `ctx.view`, resolves canonical names for POV entities in `entity_names` (even if off-screen), populates `ctx.view.common_knowledge_episode_ids` with the subset of returned episodes backed by active `scope in ("group", "public")` beliefs, and populates `ctx.view.episode_provenance: dict[str, EpisodeEpistemicMeta]` recording `source`, `formed_at_step`, `is_direct_witness`, `is_relayed_summary`, `is_deceived`, `is_common_knowledge`, optional `informed_by`, and `recap_completeness`.
  - For testimony-only episodes (`is_direct_witness=False`), the projector substitutes the believed summary/embedding, clears `location_id`, and sets `suppress_location_bonus`; `DefaultEpisodeRanker` honors that flag, anchors recency decay to the report step, and scores against `believed_embedding` when a relayed summary is present. When `source="testimony"` has no relayed summary (`believed_payload=None`), configure `EpisodicScoringPolicy.testimony_without_summary` (`"omit"` default, which drops the episode to avoid verbatim leakage; `"stub"` for a non-leaking placeholder; or `"verbatim"` to opt back into rendering the raw summary).
  - Adapters such as `ConversationalAdapter` use `ctx.view.episode_provenance` to render an explicit nested perspective header (e.g., `Perspective: What Alice knows about Bob's knowledge`), distinguish direct co-witnessing (`| co-present`) from group briefings (`| shared briefing`), and tag secondhand turns as `[Turn X | reported at Turn Y (secondhand...)]` without leaking witness lists or `"deceived"` flags.
- **Non-Leaking Epistemic Gap Markers (`include_epistemic_gaps=True`):**
  - Request gaps on the POV spec itself: `POVSpec.single("char_anne", include_epistemic_gaps=True)` (also available on `POVSpec.multi(...)` and `POVSpec.nested(...)`). Contiguous stretches of episodes unobserved by the active POV appear in `ctx.view.episode_gaps` (`list[EpisodeGap(start_step, end_step, count, reported_episodes)]`).
  - **Pre-truncation & direct-witness invariant:** Gaps are computed by comparing *all* lineage episode steps up to `cutoff_step` against *all* directly witnessed episode steps (`is_direct_witness=True`) prior to `top_k_episodes` ranking/truncation—so episodes dropped for prompt budget are never falsely labeled as absences, while turns only learned secondhand via testimony/recaps still remain in `episode_gaps` because the POV observer was not directly present.
  - **Zero-prose-leakage invariant:** Each `EpisodeGap` carries step bounds, a count, and non-prose `reported_episodes` cross-references (`GapRecapRef` with `episode_id`, `episode_step`, `reported_at_step`, `source`, and `completeness`) — no summaries, speakers, locations, or predicates. When rendered chronologically in `ConversationalAdapter(order_episodes_by="step")`, gap markers interleave cleanly into the conversation history (e.g., `- [Turns 1–12: 12 turns occurred while absent/unobserved]`).
- **Lower-level Episode Queries:** For direct episode lookups without building a full `StepContext`, use `tl.episodes.query(cutoff_step=..., known_to=("char_anne",), ...)`. `known_to` applies the same observer filter (each ID becomes a 1st-order chain, combined with `mode="any"`).

---

## 7. Epistemic Diff & Introspection (`tl.epistemics.diff`)

Use `tl.epistemics.diff(observer_a, observer_b, *, at_step=..., perspective=...) -> EpistemicDiffReport` (also available via CLI) to detect knowledge gaps and communication needs between two agents. Each observer accepts an entity ID, an observer chain (`Sequence[str]`), a `POVSpec` (`single`, `nested`, `public`, `reader`), or the literal `"omniscient"` (`ObserverArg = str | Sequence[str] | POVSpec`);

- **`perspective="subjective"` *(default — anti-metagaming)*:** Compares `resolve_pov([observer_a])` against `resolve_pov([observer_a, observer_b])`. Returns only the discrepancies `observer_a` *believes* exist between itself and `observer_b`, with `ground_truth_value=None`. If `observer_a` is unaware that `observer_b` secretly moved an object, the diff reports **zero gaps**.
- **`perspective="omniscient"` *(evaluation / GM debugging)*:** Compares `resolve_pov([observer_a])` against `resolve_pov([observer_b])` and attaches `ground_truth_value` to every `BeliefGap` where truth is available.

Each `BeliefGap` classifies the discrepancy as `"missing"`, `"stale"`, `"deceived"`, `"false"`, or `"divergent"`.

For the inverse question — *who* knows, is deceived about, has forgotten, or is ignorant of a target — use `tl.epistemics.query_awareness(target_type, target_key, *, at_step=..., candidate_observers=..., epistemic_default=..., sources=...) -> TargetAwarenessReport`. The same reports populate `OmniscientView.episode_awareness`.

```python
# Continuing the Sally/Anne world from §2 (tl is bound to "main")
anne_diff = tl.epistemics.diff("char_anne", "char_sally", at_step=2, perspective="subjective")
assert anne_diff.gaps[0].target_key == "item_marble"
assert anne_diff.gaps[0].gap_kind == "stale"
assert anne_diff.gaps[0].ground_truth_value is None  # no ground-truth leakage

# Sally does NOT metagame Anne's secret move
sally_diff = tl.epistemics.diff("char_sally", "char_anne", at_step=2, perspective="subjective")
assert sally_diff.gaps == []

# Omniscient evaluation view exposes the ground truth gap
omni_diff = tl.epistemics.diff("char_sally", "char_anne", at_step=2, perspective="omniscient")
assert omni_diff.gaps[0].ground_truth_value == {"location": "box"}
```

### 7.1 Trajectory-Wide Gap Tracing (`trace_gaps`)

`tl.epistemics.trace_gaps(observer_a, observer_b, *, from_step=0, to_step=None, perspective="subjective", target_types=None, epistemic_default=None) -> EpistemicTrajectoryReport` samples the distinct mutation steps in the range, diffs the two observers' epistemic states after each active step, and emits turning points when a target's alignment, visibility, or deception state changes:

- `kind` is one of `"gap_opened"`, `"gap_closed"`, `"deception_started"`, `"deception_pierced"`, or `"stale_diverged"`.
- Each `EpistemicTurningPoint` carries the step, target (`target_type`, `target_key`), per-observer status/summary, and the causal `caused_by_episode_id` when available.
- The report includes `observer_a_label`, `observer_b_label`, `start_step`, `end_step`, `turning_points`, and the `final_diff`.

```python
from canonarc import POVSpec, StepDelta, World
from canonarc.models import EpisodeInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.commit_step(
        1,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_secret",
                    predicate="event",
                    summary="Alice hid the key.",
                    participants={"alice": "actor"},
                )
            ]
        ),
    )
    tl.epistemics.record_belief(
        1, observer_chain=["alice"], target_type="episode",
        target_key="ep_secret", source="perception",
    )
    tl.epistemics.record_common_knowledge(
        2, public=True, target_type="episode", target_key="ep_secret",
        source="testimony",
        believed_payload={"summary": "Alice was reading quietly."},
        is_deceptive=True,
    )
    report = tl.epistemics.trace_gaps("alice", POVSpec.public(), from_step=0, to_step=2)
    kinds = {(point.step, point.kind) for point in report.turning_points}
    assert (1, "gap_opened") in kinds
    assert (2, "deception_started") in kinds
```

**CLI Inspection & Diff:**

```bash
# Inspect higher-order POV world state (what char_anne believes char_sally knows)
canonarc inspect world.sqlite --pov-chain char_anne>char_sally --step 4 --epistemic-default closed

# Compare subjective (anti-metagaming) or omniscient belief gaps
canonarc epistemic-diff world.sqlite char_anne char_sally --step 2 --perspective subjective
canonarc epistemic-diff world.sqlite char_sally char_anne --step 2 --perspective omniscient --target-types entity --json

# Trace alignment/deception turning points across a step range (accepts "public", "reader", "omniscient")
canonarc trace-gaps world.sqlite char_anne public --from-step 0 --to-step 20 --perspective subjective --json
```

---

## 8. Pluggable Write-Side Observability (`ObservabilityPolicy`)

Domain physics (who sees what when a `StepDelta` mutates the world) stay decoupled from core storage via `ObservabilityPolicy` (`canonarc.observability`). The protocol exposes `requires_active_state: bool` and `derive_epistemics(...)`; policies are injected through the `World`'s runtime plugins, not through a constructor argument on a facade:

```python
from canonarc import World, WorldPlugins, WorldPolicy
from canonarc.observability import CoLocationObservabilityPolicy

world = World(
    ":memory:",
    policy=WorldPolicy(epistemic_default="closed"),
    plugins=WorldPlugins(
        observability=CoLocationObservabilityPolicy(
            restricted_rooms={"loc_vault": {"char_charlie"}},
            hidden_triggers={"item_switch": {"secret_armed"}},
        )
    ),
)
```

- **`ExplicitWitnessPolicy` *(default)*:** Compiles `EpisodeRecord.participants` and `EpisodeRecord.witnesses` into a single `scope="group"` common-knowledge row (or `scope="chain"` for a single witness) and appends explicit `delta.epistemic_updates` afterward so manual overrides and suppressions take precedence at the same step.
- **`CoLocationObservabilityPolicy` *(opt-in for spatial / embodied simulations)*:** Parameterized by `restricted_rooms: Mapping[str, Collection[str]]` and `hidden_triggers: Mapping[str, Collection[str]]`, plus `location_state_key` (default `"location"`, with a fallback to `"location_id"`), `location_relation` (default `"located_at"`), and `agent_kinds`. Whenever an entity, edge, or episode mutates at `step` in a location, it automatically emits a single `scope="group"` common-knowledge watermark (`as_of_step=step`) for all co-located, unrestricted agents (covering Orders 1, 2, 3+ in $O(N)$ writes; a lone observer gets a `scope="chain"` row). Absent agents receive no update, so their prior `as_of_step` automatically resolves as `"stale"` on read.

```python
from canonarc import StepDelta, World, WorldPlugins, WorldPolicy
from canonarc.models import EntityDelta, EntityInput
from canonarc.observability import CoLocationObservabilityPolicy

observability = CoLocationObservabilityPolicy(
    restricted_rooms={"loc_vault": {"char_charlie"}},
    hidden_triggers={"item_switch": {"secret_armed"}},
)
world = World(
    ":memory:",
    policy=WorldPolicy(epistemic_default="closed"),
    plugins=WorldPlugins(observability=observability),
)
tl = world.timeline("main")

tl.entities.register(EntityInput(entity_id="char_sally", canonical_name="Sally", state={"location_id": "loc_kitchen"}), step=0)
tl.entities.register(EntityInput(entity_id="char_anne", canonical_name="Anne", state={"location_id": "loc_kitchen"}), step=0)
tl.entities.register(EntityInput(entity_id="item_marble", kind="artifact", canonical_name="Marble", state={"location_id": "loc_kitchen"}), step=0)

# Step 1: Co-located mutation in loc_kitchen -> automatic group common-knowledge watermark for Sally & Anne
tl.commit_step(1, delta=StepDelta(entities=[EntityDelta(entity_id="item_marble", state={"location_id": "loc_kitchen", "container": "basket"})]), record_checkpoint=False)

# Step 2: Sally leaves for loc_garden
tl.commit_step(2, delta=StepDelta(entities=[EntityDelta(entity_id="char_sally", state={"location_id": "loc_garden"})]), record_checkpoint=False)

# Step 3: Anne moves marble to box -> only Anne gets watermarked; Sally automatically resolves as "stale"
tl.commit_step(3, delta=StepDelta(entities=[EntityDelta(entity_id="item_marble", state={"location_id": "loc_kitchen", "container": "box"})]), record_checkpoint=False)

anne = {b.target_key: b for b in tl.epistemics.resolve_pov(["char_anne"], at_step=3)}
sally = {b.target_key: b for b in tl.epistemics.resolve_pov(["char_sally"], at_step=3)}
assert anne["item_marble"].truth_status == "aligned"
assert sally["item_marble"].truth_status == "stale"
```

---

## 9. Testimony, Overhearing & Recap Propagation Helpers

When a previously absent participant learns about an earlier episode later in a conversation (via a recap/briefing or by overhearing), CanonArc provides ergonomic layers on top of `tl.epistemics.record(...)`:

1. **Direct Timeline Helper (`tl.epistemics.propagate_episode_awareness(...)`):**
   Avoids manually constructing `EpistemicUpdate` lists in custom ingestion loops:
   - `source="testimony"` for recaps/briefings; `source="perception"` for overhearing/eavesdropping.
   - `common_knowledge=True` emits `scope="group"` when `listeners ∪ co_present` has at least two members (combining both so 1st- and 2nd-order POVs reflect shared awareness; a lone listener gets `scope="chain"`); `common_knowledge=False` emits private per-listener `scope="chain"` updates (e.g., secret overhearing where others remain unaware the listener heard).
   - `believed_payload={"summary": "..."}` with default `is_deceptive=False` (or `metadata={"relayed_summary": "..."}`) records a **truthful partial/paraphrased recap** with zero-leak believed embeddings and `truth_status="aligned"` (the listener is marked `aware`, not `deceived`).
   - `believed_payload={"summary": "..."}` with `is_deceptive=True` and `source="testimony"` records a **deceptive/false recap** with zero-leak believed embeddings and `truth_status="deceived"`.

```python
from canonarc import EpisodeInput, StepDelta, World
from canonarc.models import EntityInput

world = World(":memory:")
tl = world.timeline("main")
for cid, name in [("char_alice", "Alice"), ("char_bob", "Bob"), ("char_charlie", "Charlie")]:
    tl.entities.register(EntityInput(entity_id=cid, canonical_name=name), step=0)

tl.commit_step(
    1,
    delta=StepDelta(
        episodes=[
            EpisodeInput(
                episode_id="ep_vault",
                predicate="revelation",
                summary="Bob revealed the vault code is 4815.",
                participants={"char_bob": "speaker"},
                witnesses=["char_alice", "char_bob"],
            ),
            EpisodeInput(
                episode_id="ep_distrust",
                predicate="disclosure",
                summary="Alice said she distrusts the steward.",
                participants={"char_alice": "speaker"},
                witnesses=["char_alice"],
            ),
        ]
    ),
    record_checkpoint=False,
)

# Truthful partial recap: Bob briefs Charlie on ep_vault in front of Alice (common knowledge)
tl.epistemics.propagate_episode_awareness(
    step=3,
    episode_ids=["ep_vault"],
    listeners=["char_charlie"],
    co_present=["char_alice", "char_bob"],
    source="testimony",
    common_knowledge=True,
    believed_payload={
        "summary": "Bob told Charlie the vault code is 4815.",
    },
    metadata={"informed_by": "char_bob"},
)

# Secret overhearing: Charlie hears ep_distrust from outside (others do not know)
tl.epistemics.propagate_episode_awareness(
    step=4,
    episode_ids=["ep_distrust"],
    listeners=["char_charlie"],
    source="perception",
    common_knowledge=False,
)

charlie = {b.target_key: b for b in tl.epistemics.resolve_pov(["char_charlie"], at_step=4)}
assert charlie["ep_vault"].truth_status == "aligned"
assert charlie["ep_vault"].believed_value == "Bob told Charlie the vault code is 4815."
assert charlie["ep_distrust"].truth_status == "aligned"
```

2. **Order-2 Witness/Informer Awareness & Prefix Support Tracing (`record_presumed_observation`, `trace_prefixes`):**
   - `propagate_episode_awareness(..., co_present=...)` automatically tracks Order-2 awareness between listeners, informers (`metadata["informed_by"]`), and co-present witnesses so a room witness knows that a listener was told, and an overhearing listener knows who in the room witnessed the event.
   - `timeline.epistemics.record_presumed_observation(step, observer_id=..., presumed_observers=..., target_type=..., target_key=...)` explicitly records Order-2 chains `[observer_id, other]` when one agent presumes others observed a fact.
   - `timeline.epistemics.trace_prefixes(observer_chain, *, at_step=None, target_type=None, target_key=None)` (or standalone `trace_prefixes(...)` from `canonarc.epistemics`) independently resolves every prefix of an observer chain (`[A]`, `[A, B]`, `[A, B, C]`), returning a `PrefixSupportTrace` with per-prefix `PrefixSupport` entries (`supported`, `is_shortcut`, `effective_order`) so callers can tell whether a 2nd/3rd-order belief is genuinely grounded or fell back to a lower-order shortcut.

3. **Optional Join/Re-Entry Linker (`link_recap_or_overhearing(...)`):**
   For conversational pipelines that want automatic linking without brittle text regexes:
   - Uses `detect_joining_participants()` (pure graph `location_id` transition check) and `find_unobserved_episodes()` to trigger **only** when a previously absent participant joins or speaks (0 LLM calls on normal turns).
   - Prompts any `JsonCompletionClient` or callable with the current turn, the joining/present participants, and the joining participant's missed episodes (plus optional `prior_turns`), strictly validates returned `episode_id`s and listeners against the candidate set, and emits `EpistemicUpdate` items only for the specific episodes actually recapped or overheard — pairing overhearing listeners with room witnesses for Order-2 awareness.
   - `ToMService(timeline)` wraps these helpers as methods, and `build_recap_overhearing_prompt(...)` builds the linker prompt directly if you manage completion calls yourself.

```python
# Alternative to the manual propagation above: link only on join/re-entry turns.
from canonarc.tom import link_recap_or_overhearing

# client: any JsonCompletionClient or callable returning strict JSON
updates = link_recap_or_overhearing(
    tl,
    step=3,
    turn_text="Bob: Hey Charlie, quick catch-up—the vault code is 4815.",
    client=llm_client,
    apply=True,  # commits validated EpistemicUpdate rows via tl.epistemics.record(...)
)
```

4. **Presence-Segment & Absence-Cohort Helpers (`get_presence_segments`, `get_absence_intervals`, `get_segment_cohort`):**
   Compute contiguous physical presence/absence spans and segment-level participant cohorts directly from committed `location_id` state and episode witnesses (zero LLM calls, zero external metadata):

```python
# Continuing the co-location world from §8
from canonarc.tom import get_absence_intervals, get_segment_cohort

gaps = get_absence_intervals(
    tl,
    "char_sally",
    start_step=0,
    end_step=3,
    location_id="loc_kitchen",
)
cohort = get_segment_cohort(tl, gaps[0])
assert cohort.always_present == ("char_anne",)
assert cohort.always_absent == ("char_sally",)
# cohort.always_present, cohort.partially_present, cohort.always_absent
```

   Note that these helpers strictly report *physical presence and direct witness cohorts*—later testimony or recaps do not alter past `AbsenceInterval` spans. Use `tl.epistemics.resolve_pov()` or `find_unobserved_episodes(tl, ...)` when querying *epistemic knowledge*.

---

## 10. Theory-of-Mind Toolkit (`canonarc.tom`)

Theory-of-Mind reasoning also needs to work *backward* from observed actions and
group constraints toward hidden goals, roles, and commitments. `0.4` keeps the
domain-general primitives in `canonarc.tom` (all built strictly on the public
`Timeline` API):

- physical presence/absence cohorts and recap/overhearing linking (section 9),
- exact finite `ConstraintSpace` inference and Bayesian edge-credence revision,
- POV-conditioned abductive `infer_actor_goals`,
- domain-general `ContradictionDetector` over commitments, observed behaviors,
  and Tier-2 facade edges.

Domain-specific game theory, speech-act parsing, and social-deduction tooling
have moved to the separate `counterarc` project; `canonarc` core contains no
hidden-role vocabulary or game-specific keys.

### 10.1 Timeline-Bound Facade (`ToMService`)

```python
from canonarc.tom import ToMService

tom = ToMService(tl)
segments = tom.get_presence_segments("char_sally", start_step=0, end_step=3)
missed = tom.find_unobserved_episodes("char_sally", before_step=3)
```

`ToMService` exposes `detect_joining_participants()`,
`detect_recently_joined_participants()`, `find_unobserved_episodes()`,
`get_presence_segments()`, `get_absence_intervals()`, `get_segment_cohort()`,
`link_recap_or_overhearing()`, `infer_actor_goals()`, `revise_edge_credence()`,
`record_constraint_edges()`, and `detect_contradictions()` (plus
`detect_commitment_breaches()` / `detect_facade_reversals()`). All helpers read
through `timeline.snapshot()` / `timeline.retrieve_context()` and never touch
`.store`.

### 10.2 Exact Finite Constraint Space & Credence Revision (`ConstraintSpace`)

`ConstraintSpace` (a clean rename of `JointAssignmentSpace`, which remains an
alias) maintains a vectorized NumPy log-weight distribution over finite
hidden-role or latent-trait assignment worlds:

- **Constructors:** `ConstraintSpace.from_label_counts(entities, label_counts, *, pinned_labels=None, world_predicate=None)` enumerates multiset permutations satisfying global counts, pins, and optional predicates; `from_assignments(entities, assignments, *, prior_weights=None)` accepts arbitrary world dicts.
- **Hard N-ary constraints (`SubsetCountConstraint`):** `space.add_constraint(SubsetCountConstraint(entities=..., target_labels=..., min_count=..., max_count=..., reason=...))` hard-eliminates violating worlds (`-inf` log-weight). With `allow_empty_fallback=True` (default), a conflicting constraint preserves the pre-conflict distribution and sets `space.conflict_detected = True` instead of collapsing to `NaN`.
- **Log-space Bayesian updates & conditioning:** `apply_evidence_log_odds(...)`, `apply_world_log_likelihoods(...)`, `apply_world_likelihoods(..., likelihood_floor=1e-3, temperature=1.0)`, `apply_entity_likelihoods(...)`, `conditioned_on_mask(valid_mask)`, and `partition_posteriors(partition_ids)`.
- **Exact queries:** `marginals()`, `group_marginals(...)`, `prob_subset_count(...)`, `subset_count_bounds(...)`, `prob_entity_label(...)`, `entity_label_mask(...)`, `entropy(normalized=True)`, `map_assignment()`, and `support_size()`.
- **Bayesian edge credence revision (`revise_edge_credence`):** updates an `observer_id -> target_id` edge's scalar credence in log-odds space given a `likelihood_ratio` (clamped to `[min_credence, max_credence]`), with `apply=True` writing back an `EdgeDelta` (also available on `ToMService.revise_edge_credence(...)`).
- **Edge-targeted write-back (`to_epistemic_updates`):** emits `EpistemicUpdate(scope="chain", observer_chain=[observer_id], target_type="edge", target_key=edge_subject_key(...), source="inference", ...)` (or use `ToMService.record_constraint_edges(space, observer_id, apply=True)`). Targeting an edge preserves later direct perceptions from clobbering the observer's inferred-role posterior.

```python
from canonarc.tom import ConstraintSpace, SubsetCountConstraint

space = ConstraintSpace.from_label_counts(
    entities=["char_investigator", "char_alice", "char_bob", "char_carol"],
    label_counts={"innocent": 3, "culprit": 1},
    pinned_labels={"char_investigator": ["innocent"]},
)
space.add_constraint(
    SubsetCountConstraint(
        entities=frozenset({"char_alice", "char_bob"}),
        target_labels=frozenset({"culprit"}),
        min_count=1,
        reason="Only Alice or Bob had vault access",
    )
)
space.apply_entity_likelihoods("char_alice", {"culprit": 0.85, "innocent": 0.25})
assert space.prob_entity_label("char_alice", {"culprit"}) > 0.0
updates = space.to_epistemic_updates("char_investigator")
```

### 10.3 POV-Conditioned Actor-Goal Inversion (`infer_actor_goals`)

`infer_actor_goals(timeline, *, observer_id, actor_id, client, ...)` (also
`ToMService(timeline).infer_actor_goals(...)`) performs AutoToM-inspired abductive
goal inference strictly from the observer's POV:

1. **Two POV queries (zero metagaming):** Collects (a) episodes involving `actor_id` visible to `POVSpec.single(observer_id, epistemic_default="closed", include_epistemic_gaps=True)` and (b) attributed actor beliefs via `POVSpec.nested(observer_id, actor_id, epistemic_default="closed", include_epistemic_gaps=True)` (both using `skip_semantic_scoring=True` and `top_k_voice=0`).
2. **Closed-set (1 LLM call) vs. open-set (2 LLM calls):** Pass `candidate_hypotheses=(...)` for a single likelihood-scoring JSON call, or omit it to first propose up to `num_generated_hypotheses=4` hypotheses (a `null_hypothesis="routine behavior / no hidden agenda"` baseline is appended automatically unless set to `None`).
3. **Exact NumPy Bayesian update & thresholded write-back:** Computes `posterior`, `entropy`, `normalized_entropy`, and `map_hypothesis` in log space. When `normalized_entropy <= commit_entropy_threshold` (default `0.5`) or `max(posterior) >= min_posterior` (default `0.65`), it builds an edge-targeted `EpistemicUpdate` (`relation_type="inferred_goal"`, `source="inference"`). Pass `apply=True` to commit it via `timeline.epistemics.record(...)` (`result.committed == True`).

```python
from canonarc.tom import ToMService

result = ToMService(tl).infer_actor_goals(
    observer_id="char_arthur",
    actor_id="char_mordred",
    client=llm_client,  # any JsonCompletionClient or callable returning strict JSON
    candidate_hypotheses=("sabotage the council", "protect the border"),
    apply=False,  # inspect result.posterior / result.updates before committing
)
```

### 10.4 Commitment Breaches & Facade Reversals (`ContradictionDetector`)

`ContradictionDetector` compares explicit `CommitmentRecord` rows against later
`ObservedBehavior` rows and abrupt Tier-2 `facade` edge polarity flips. It is
domain-general: no game-specific metadata keys or role names are interpreted.

- **Commitment breach:** A later behavior whose `actor_id` and `target_ids`
  overlap a commitment but whose polarity is opposite (`affirm`/`include`/
  `promise` vs. `deny`/`exclude`) yields a `ContradictionRecord` with
  `kind="commitment_breach"`, carrying the originating `commitment` and
  `behavior` records.
- **Facade reversal:** An abrupt high-magnitude polarity flip on a `facade` edge
  between active revisions yields `kind="facade_reversal"` with the reason and
  edge provenance attached.
- **POV-grounded intervening evidence check:** When bound to a timeline, each
  candidate breach is checked through the *actor's own* POV via
  `timeline.retrieve_context(step, RetrievalQuery(mentions=target_ids, pov=POVSpec.single(actor_id)))`.
  If the actor witnessed, or received testimony about, an intervening episode
  involving the targets between `prior_step` and `step`, the breach is suppressed
  (a stance change grounded in new information is not a contradiction). The
  returned `ContradictionRecord.intervening_episode_ids` records that evidence.

```python
from canonarc.models import CommitmentRecord, ObservedBehavior
from canonarc.tom import ContradictionDetector

commitment = CommitmentRecord(
    commitment_id="c1",
    actor_id="char_alice",
    predicate="support",
    polarity="affirm",
    target_ids=("char_bob",),
    step=1,
)
behavior = ObservedBehavior(
    actor_id="char_alice",
    predicate="support",
    polarity="deny",
    target_ids=("char_bob",),
    step=2,
)
records = ContradictionDetector().detect([commitment], [behavior])
assert records and records[0].kind == "commitment_breach"

# On a Timeline, the detector additionally checks the actor's POV for
# intervening evidence and returns facade reversals from committed edges.
records = ToMService(tl).detect_contradictions([commitment], [behavior])
```
