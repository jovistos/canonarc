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
- **`believed_payload`**: Optional JSON override for deception (`source="testimony"`) or false inference (`source="inference"`). For overridden episodes (`target_type="episode"` with `believed_payload={"summary": "..."}`), `canonarc` embeds `believed_payload["summary"]` into `believed_embedding` at write time for **0% ground-truth vector leakage**.

When resolved via `engine.resolve_pov(observer_chain, at_step=...) -> list[ResolvedBelief]`, `truth_status` is derived deterministically against ground truth:

| `truth_status` | Condition |
| :--- | :--- |
| `"aligned"` | `believed_value == ground_truth_value` |
| `"stale"` | `believed_payload is None` and the watermarked revision at `as_of_step` diverges from current ground truth |
| `"deceived"` | `believed_payload` diverges from ground truth and `source == "testimony"` |
| `"false"` | `believed_payload` diverges from ground truth and `source != "testimony"` (e.g. `source == "inference"`) |
| `"unknown"` | Neither a ground-truth value nor a watermarked revision exists |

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

## 6. Multi-POV Projection Modes (`pov_mode="any"` vs. `"all"`) & `pov_chain`

- **Single Higher-Order Chain (`pov_chain=["char_bob", "char_alice"]`):**
  - Projects the world state through what `char_bob` believes `char_alice` knows (arbitrary depth).
- **Multiple 1st-Order Observers (`pov_entity_ids=["char_arthur", "char_lancelot"]`):**
  - **`pov_mode="any"` *(default — union)*:** An episode, pierced disguise, or provenance link is visible if **at least one** of the listed POV entities knows it.
  - **`pov_mode="all"` *(shared intersection / common ground)*:** Visible **only if every** listed POV entity knows it (and shares the same believed value).
