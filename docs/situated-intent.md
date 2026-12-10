# Situated Intent Synthesis (Pre-Generation Mind Layer)

Declarative world state (`StepContext`) prevents factual contradictions and metagaming, yet a single-pass dialogue generator juggling raw entities, edges, episodes, and voice anchors can still suffer from two *Situated Memory Realization* failure modes:

1. **Passive neglect:** Answering the surface prompt politely while ignoring a recent trust rupture, hidden `private_state`, or active `facade` vs. `stance` split.
2. **Robotic exposition:** Blurting out stored facts literally (*"Because you concealed the prophecy at Step 5, I am furious"*)—or accidentally revealing a secret in front of an unaware bystander.

`canonarc` solves this with an **opt-in, two-stage Layer 3 workflow** that sits strictly *above* `timeline.retrieve_context()` (zero LLM dependencies in Layers 0–2, zero database writes prior to generation):

```mermaid
flowchart TB
    Q["timeline.retrieve_context(step, query)<br/>(Layer 2 — POV-projected StepContext)"]
    D["1. build_situated_digest(timeline, ctx)<br/>Deterministic (&lt;1 ms, 0 LLM calls)<br/>• causal prior_state shifts<br/>• self stance-vs-facade splits<br/>• subjective 2nd-order bystander diffs"]
    G{"mode='auto' &amp;&amp;<br/>digest.requires_synthesis?"}
    L["2. LLMIntentSynthesizer.synthesize(...)<br/>(Any JsonCompletionClient)<br/>Outputs grounded SituatedIntent"]
    P["3. apply_intent_to_context(...)<br/>• prunes noisy episodes (keeps causal pins)<br/>• re-ranks Tier 5 Voice Bank via rank_for_targets()"]
    R["4. SituatedPromptAdapter.render_turn(...)<br/>Appends compact behavioral directives"]

    Q --> D --> G
    G -- "No (or mode='deterministic')" --> R
    G -- "Yes (or mode='always')" --> L --> P --> R
```

---

## 1. Epistemic & Anti-Metagaming Guarantees

- **POV-only by default:** `build_situated_digest()` rejects unfiltered `OmniscientView` contexts unless `allow_omniscient=True` is passed explicitly alongside a `focal_entity_id`.
- **Subjective 2nd-order bystander secrecy:** Co-present bystander warnings are computed exclusively via `timeline.epistemics.diff(focal_id, bystander_id, at_step=cutoff_step, perspective="subjective")` (comparing `[focal]` against `[focal, bystander]`). Raw `EpisodeRecord.witnesses` and omniscient awareness reports are never read. If a bystander secretly eavesdropped without the focal character knowing, the focal character still treats the secret as unshared.
- **Disguise mask isolation:** Masked entities (`is_masked=True` / `masked:*`) remain in `digest.co_present_ids` for presence awareness but are never unmasked or diffed by `masked_real_entity_id`.
- **Anti-psychologizing fast-path:** On routine turns (`digest.requires_synthesis is False`), `mode="auto"` skips the LLM call completely, and `format_situated_block()` returns `""` (zero extra tokens). When the LLM does run, its prompt enforces an evidence requirement (`stance_mode="direct"`, `active_tensions=[]` when routine) and clamps `relevant_episode_ids` to actually retrieved IDs.
- **Zero pre-generation mutations:** `prepare_turn()` and `apply_intent_to_context()` only read from `Timeline` and return shallow copies of `StepContext`, making retries, rejected drafts, and counterfactual branching completely side-effect-free.

---

## 2. Synthesis Modes

| Mode | Deterministic Digest | LLM Call (`IntentSynthesizer`) | Best For |
| :--- | :--- | :--- | :--- |
| `"auto"` *(default)* | Always runs (`< 1 ms`) | Runs **only** when `digest.requires_synthesis` is `True` (active `private_state`, `prior_state` shift, `facade` divergence, or bystander epistemic gap) | Balanced latency/cost in games, companions, and multi-party simulations |
| `"deterministic"` | Always runs (`< 1 ms`) | Never called | Zero-extra-call pipelines, tight 60 FPS budgets, offline tests |
| `"always"` | Always runs (`< 1 ms`) | Always called (raises `ValueError` if no synthesizer is configured) | High-subtext scenes where pragmatic appraisal is desired every turn |

---

## 3. End-to-End Example (Arthur, Merlin & Mordred)

This self-contained example demonstrates subjective bystander secrecy, dyadic Tier 5 Voice Bank re-ranking (`ti/furious` → `Vi/cold` when Mordred is in the hall), `StepRunner.prepare_turn()`, `StepTrace` provenance, and counterfactual intent overrides:

```python
import json

from canonarc import (
    EntityRecord,
    EpisodeRecord,
    POVSpec,
    RetrievalQuery,
    StepDelta,
    VoiceExemplar,
    World,
)
from canonarc.extractors import CallableExtractor, TokenUsage
from canonarc.models import EdgeDelta, EntityDelta
from canonarc.presets import InteractiveFictionAdapter, SituatedPromptAdapter
from canonarc.workflows import LLMIntentSynthesizer, StepRunner


class StubJsonClient:
    """Offline JsonCompletionClient stub (swap with OpenAICompatibleExtractor in production)."""

    model = "stub-mind-model"

    def call_json_api(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> tuple[str, TokenUsage]:
        payload = {
            "focal_entity_id": "char_arthur",
            "stance_mode": "concealing",
            "appraisal": "Merlin is deflecting to routine harvest business while Mordred is listening.",
            "active_tensions": [
                "Furious at Merlin over the prophecy, but Mordred must not learn of it."
            ],
            "relevant_episode_ids": ["ep_prophecy"],
            "behavioral_goals": [
                "Give a clipped, formal dismissal of the harvest topic.",
                "Signal displeasure through cold formality and keep Merlin behind after Mordred exits.",
            ],
            "must_conceal_or_avoid": [
                "Do not mention the dragon prophecy while Mordred is present."
            ],
            "voice_overrides": [
                {
                    "addressee_id": "char_merlin",
                    "constraints": {"register": "Vi", "tone": "cold"},
                }
            ],
        }
        return json.dumps(payload), TokenUsage(prompt_tokens=120, completion_tokens=65)


with World(":memory:") as world:
    tl = world.timeline("main")
    for eid, name, loc in (
        ("char_arthur", "Arthur", "hall"),
        ("char_merlin", "Merlin", "hall"),
        ("char_mordred", "Mordred", "away"),
    ):
        tl.entities.register(
            EntityRecord(entity_id=eid, canonical_name=name, state={"location_id": loc}),
            step=0,
        )

    # Seed Tier 5 Voice Bank with both informal/furious and formal/cold anchors.
    tl.voice.index(
        step=1,
        exemplars=[
            VoiceExemplar(
                exemplar_id="ex_ti_furious",
                step=1,
                speaker_id="char_arthur",
                addressee_id="char_merlin",
                text="You dare hide omens from your king? Speak plainly, old man!",
                metadata={"register": "ti", "tone": "furious"},
                quality_score=9.5,
            ),
            VoiceExemplar(
                exemplar_id="ex_vi_cold",
                step=1,
                speaker_id="char_arthur",
                addressee_id="char_merlin",
                text="Your counsel is noted, advisor; we shall revisit the matter in private.",
                metadata={"register": "Vi", "tone": "cold"},
                quality_score=9.5,
            ),
        ],
        bypass_gate=True,
    )

    # Step 5: Arthur & Merlin argue over the prophecy while Mordred is away.
    tl.commit_step(
        5,
        delta=StepDelta(
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    relation_type="stance",
                    state={"register": "ti", "tone": "furious", "trust": 0.0},
                    caused_by_episode_id="ep_prophecy",
                )
            ],
            episodes=[
                EpisodeRecord(
                    episode_id="ep_prophecy",
                    predicate="argument",
                    summary="Arthur confronted Merlin for concealing the dragon prophecy.",
                    participants={"char_arthur": "actor", "char_merlin": "target"},
                    witnesses=["char_arthur", "char_merlin"],
                    location_id="hall",
                    salience=9.5,
                )
            ],
        ),
    )

    # Step 10: Mordred enters the hall.
    tl.commit_step(
        10,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="char_mordred", state={"location_id": "hall"})]
        ),
    )

    runner = StepRunner(
        tl,
        adapter=SituatedPromptAdapter(InteractiveFictionAdapter()),
        extractor=CallableExtractor(lambda prompt, schema: StepDelta()),
        intent_synthesizer=LLMIntentSynthesizer(StubJsonClient()),
    )

    stimulus = "Merlin: My liege, the eastern scouts report calm skies. Shall we discuss the harvest?"
    turn = runner.prepare_turn(
        step=11,
        stimulus=stimulus,
        query=RetrievalQuery(
            text=stimulus,
            mentions=("Arthur", "Merlin", "Mordred"),
            pov=POVSpec.single("char_arthur"),
        ),
        mode="auto",
    )

    # 1. Deterministic digest detected Mordred's subjective unawareness of ep_prophecy.
    assert turn.digest.requires_synthesis is True
    assert turn.digest.bystander_cues[0].bystander_id == "char_mordred"
    assert "ep_prophecy" in turn.digest.bystander_cues[0].unshared_episode_ids

    # 2. Voice Bank re-ranked Arthur's exemplars from ti/furious to Vi/cold without mutating DB.
    assert turn.raw_context.voice_exemplars[0].exemplar_id == "ex_ti_furious"
    assert turn.context.voice_exemplars[0].exemplar_id == "ex_vi_cold"
    assert "Do Not Reveal / Avoid:" in turn.rendered_prompt

    # 3. User calls their own dialogue generator LLM with `turn.rendered_prompt`, then commits.
    generated_reply = "Arthur: The harvest can wait, Merlin. Remain here once Mordred has taken his leave."
    result = runner.run_step(
        step=11,
        scene_text=f"{stimulus}\n{generated_reply}",
        prepared_turn=turn,
    )
    assert result.trace.situated_intent is not None
    assert "intent_synthesis" in result.trace.usage.stages
```

---

## 4. Counterfactual Intent Branching

Because `prepare_turn()` does not write to SQLite and `run_step()` lets explicit `intent=` / `digest=` arguments override `prepared_turn`, you can branch a timeline and explore how the same scene unfolds under a different tactical intention:

```python
# doctest: skip
alt_tl = tl.branch(at_step=10, name="confront_openly")
tweaked = turn.intent.model_copy(
    update={
        "stance_mode": "confrontational",
        "must_conceal_or_avoid": [],
        "behavioral_goals": ["Confront Merlin openly despite Mordred's presence."],
    }
)
alt_prompt = adapter.render_turn(turn.raw_context, digest=turn.digest, intent=tweaked)
alt_reply = my_generator_llm(alt_prompt)
alt_result = StepRunner(alt_tl, adapter=adapter, extractor=extractor).run_step(
    step=11,
    scene_text=alt_reply,
    prepared_turn=turn,
    intent=tweaked,  # Explicit override wins on StepTrace
)
```

---

## 5. Related References

- [Prompt Adapters & World Policies](presets.md#16-situatedpromptadapter-composable-subtext--intent-decorator) — composing `SituatedPromptAdapter` with any built-in or custom adapter.
- [Epistemic State, Common Knowledge & POV Projection](epistemics-and-pov.md) — how `timeline.epistemics.diff(..., perspective="subjective")` works under the hood.
- [Tier 5 Voice Bank & Anti-Drift](voice-bank.md) — how `timeline.voice.rank_for_targets(...)` synchronizes dyadic register overrides.
- [API Reference](api-reference.md#situated-intent-synthesis) — complete signatures for Layer 0 models, `StepRunner.prepare_turn()`, `LLMIntentSynthesizer`, and `SituatedPromptAdapter`.
