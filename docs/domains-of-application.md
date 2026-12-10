# Domains of Application

`canonarc` is designed for applications where **time moves in discrete causal steps** (turns, scenes, ticks, or chunks), **world state must be rewindable and branchable**, and **who knows what—and how characters speak to each other—matters**.

This guide outlines the primary domains with built-in support, adjacent domains enabled by `WorldPolicy` and custom prompt adapters, and scenarios where a different memory architecture is a better fit.

---

## 1. Primary Domains (Built-In Adapters)

These domains are directly supported by built-in [prompt adapters](presets.md) and core engine features.

### Interactive Fiction, Visual Novels & Narrative RPGs
- **Adapter:** `InteractiveFictionAdapter` (+ `interactive_fiction_config()`)
- **Typical targets:** Ren'Py, Ink, Twine, text adventures, LLM-driven RPGs, and persistent or live-service narrative games.
- **Why `canonarc` fits:**
  - **Zero-copy branching & `< 1ms` rollback:** `branch()` and `rollback_to()` support save-scumming, alternate story routes, and 60 FPS game loops (see [Causal Time Travel](time-travel.md)).
  - **Portable save slots out of the box:** With the default `SQLiteStore`, the entire multiverse of timelines, graph revisions, episodic events, and embeddings lives in a single `.sqlite` file (with standalone snapshots via `export_snapshot()`), while custom server backends can plug in via `StorageBackend`.
  - **Anti-metagaming:** Per-character POV projection (`POVSpec.single(...)` / `POVSpec.nested(...)`) ensures NPCs only act on events they witnessed or were told about.
  - **Organic NPC evolution:** Directed stance/affinity edges, `prior_state` trajectories, and episodic provenance let persistent NPCs shift loyalties, boundaries, and behavioral rules over long campaigns—proactively acting on relationship history rather than resetting to a static persona prompt.

### Literary & Video Game Localization / Translation Pipelines
- **Adapter:** `TranslationAdapter` (+ `translation_config()`)
- **Typical targets:** Sequential novel translation, JRPG/visual novel localization, and dubbing or subtitle pipelines.
- **Real-world example:** [blebel-ai-book-translator](https://github.com/jovistos/blebel-ai-book-translator) — book translation app powered by `canonarc`.
- **Why `canonarc` fits:**
  - **Grammar & exonym locking (Tier 1):** Stores immutable base attributes such as grammatical gender, declension class, and target-language exonyms.
  - **Asymmetric dyadic register (Tier 2):** Models directed relationships (`A -> B != B -> A`) for T–V distinctions (e.g., *ti* vs. *Vi*), Japanese/Korean honorifics, and politeness shifts across a story.
  - **Anti-drift voice anchoring (Tier 5):** The gated [Voice Bank](voice-bank.md) preserves each character's diction and syntax without compounding translation drift.

### Multi-Agent Autonomous Simulations & Social Dynamics
- **Adapter:** `SimulationAdapter` (+ `simulation_config()`)
- **Typical targets:** Generative agent towns, economic/diplomatic simulations, faction politics, and social-behavior research.
- **Why `canonarc` fits:**
  - **Per-tick state & directed affinity:** Tracks internal agent states, directed trust/affinity edges, and N-ary shared events (`item_transfer`, `alliance`, `betrayal`).
  - **Partial observability:** Models `direct`, `told`, `deceived`, `forgotten`, and `suppressed` knowledge per agent.
  - **Counterfactual experiments:** Fork a simulation at any tick with `branch()` to run "what-if" interventions and compare divergent outcomes with `diff_timelines()`.

### Creative Writing & Long-Form Narrative Co-Pilots
- **Adapter:** `InteractiveFictionAdapter` or `NarrativeToMAdapter` (or a custom `PromptAdapter`)
- **Typical targets:** Novel drafting assistants, TV writers' room continuity trackers, and serialized fiction tools.
- **Why `canonarc` fits:**
  - **Non-linear storytelling:** Supports `story_time`, `chapter_id`, `scene_id`, and flashback-safe ingestion (`StepDelta(is_flashback=True)`).
  - **Continuity & dramatic irony:** 1-hop alias coreference (`"the old wizard"` → `char_merlin`), windowed emotional trajectories (`prior_state`), causal provenance (`caused_by_episode_id`), and `| ignorant:` annotations keep long-running narratives coherent.

---

## 2. Adjacent & Emerging Domains

Because the 6-tier model is domain-agnostic and customizable via `WorldPolicy` and custom `PromptAdapter` implementations (see [Prompt Adapters & World Policies](presets.md)), it also fits well in:

### Long-Term AI Companions, IP Characters & Virtual Friends
- Builds multi-month rapport, inside jokes, and emotional adaptation without feeling transactional. Tiers 1–4 (entity/edge state & `prior_state` trajectories), Tier 5 ([Voice Bank](voice-bank.md)), and Tier 6 (episodes) maintain character continuity and voice, while `branch()` / `rollback_to()` enable "what if we took a different turn?" exploration and single-file `SQLiteStore` provides local-first privacy.
- **Built-in workflow:** Pair `StepRunner.prepare_turn()` with `SituatedPromptAdapter` and `LLMIntentSynthesizer` (see [Situated Intent Synthesis](situated-intent.md)) to convert retrieved state, trajectories, and bystander secrecy into latent response intentions before dialogue generation, plus optional wall-clock decay metadata when sessions span real-world weeks.

### Group Character Chat & Collaborative Storyworlds
- Fits multi-participant character rooms where agents track collective norms, shifting group dynamics, and evolving storyworld rules. `POVSpec` (partial observability, private testimony, disguises, and deception) handles group scenes where some characters share a secret or inside joke while others remain unaware.
- **Recommended modeling:** Represent collective norms and evolving storyworld rules as first-class faction, room, or world entities (or `WorldPolicy` conventions) so group-level state is retrieved alongside individual dyadic edges.

### Tabletop RPG (TTRPG) & AI Game Master Assistants
- Tracks campaign lore, faction intrigue, NPC disguises (alias-piercing epistemic beliefs), hidden agendas (`private_state` and `facade` edges), and strict separation between player knowledge and GM ground truth.

### Mystery, Espionage & Social Deduction Games
- Fits detective games, *Werewolf/Mafia*-style LLM benchmarks, and hidden-role scenarios where false beliefs (`deceived` epistemics with `believed_payload['summary']` vector isolation), information asymmetry, and unpierced disguises are core mechanics.

### Longitudinal Tutoring, Coaching & Behavioral Roleplay
- **Longitudinal tutoring, wellness & coaching:** Each session or turn maps to a discrete step, `prior_state` trajectories track emotional events, learning/coping patterns, and boundaries over time so the assistant applies history implicitly rather than robotically reciting past logs, and local `SQLiteStore` storage keeps sensitive user data on-device.
- **Branching roleplay & training simulators:** Supports clinical, legal, crisis-negotiation, or customer-support roleplay where trainees rewind (`rollback_to()`) or fork (`branch()`) a scenario to test different strategies and instructors inspect or diff (`diff_timelines()`) the resulting decision trees.

### Interactive Brand Mascots, VTubers & Fan-Community Agents
- Supports persistent digital personas that remember returning fans, community lore, and shared events across streams or campaigns at per-user or per-community scale. The Tier 5 [Voice Bank](voice-bank.md) prevents brand-voice drift over long runs. *(For massive multi-writer enterprise CRM logs, see [When to Choose a Different Tool](#4-when-to-choose-a-different-tool) below.)*

### Counterfactual Planning & Tree-of-Thought Agent Search
- Serves as a lightweight, isolated state substrate for agentic planners exploring multiple hypothetical action branches in discrete steps without cloning a database per branch.

---

## 3. Domain-to-Capability Matrix

| Domain | Recommended Adapter / Policy | Key `canonarc` Capabilities Used |
| :--- | :--- | :--- |
| Interactive Fiction / Visual Novels / Persistent RPGs | `InteractiveFictionAdapter` | `branch()`, `rollback_to()`, `export_snapshot()`, `POVSpec`, `prior_state`, Tier 5 Voice Bank |
| Literary & Game Localization | `TranslationAdapter` | Tier 1 base grammar/exonyms, Tier 2 asymmetric register, Tier 5 gated Voice Bank |
| Multi-Agent Simulations | `SimulationAdapter` | Per-tick deltas, directed affinity edges, Tier 6 epistemics, `diff_timelines()` |
| Creative Writing Co-Pilots | `InteractiveFictionAdapter` / `NarrativeToMAdapter` | Flashbacks (`is_flashback`), alias coreference, `prior_state`, `caused_by_episode_id` |
| Long-Term AI Companions & IP Characters | `ConversationalAdapter` / Custom | Tiers 1–4 state & trajectories, Tier 5 Voice Bank, Tier 6 episodes, `SQLiteStore` local privacy, `branch()` |
| Group Character Chat & Storyworlds | `ConversationalAdapter` / `SimulationAdapter` | `POVSpec` partial observability, group common knowledge, faction/world entities, dyadic edges |
| TTRPG / AI Game Master | `InteractiveFictionAdapter` | Disguise masking (alias beliefs), `private_state`, `facade` edges, POV projection |
| Mystery & Social Deduction | Custom / `SimulationAdapter` | `deceived` epistemics (`believed_payload`), dramatic irony tags, POV isolation |
| Longitudinal Tutoring, Coaching & Roleplay | Custom / `InteractiveFictionAdapter` | `prior_state` trajectories, local `SQLiteStore`, `rollback_to()`, `branch()`, `diff_timelines()`, CLI `tree`/`inspect` |
| Brand Mascots, VTubers & Community Agents | `ConversationalAdapter` / Custom | Tier 5 anti-drift Voice Bank, Tier 6 community episodes, per-user/per-community `SQLiteStore` |
| Counterfactual Agent Search | Custom / `SimulationAdapter` | Zero-copy lineage tree (`SQLiteStore` or custom `StorageBackend`), atomic `Timeline.commit_step()` / `StepRunner` |

---

## 4. When to Choose a Different Tool

`canonarc` is intentionally scoped to storyworlds, simulations, and discrete-step pipelines (see [Architecture & Storage Philosophy](architecture.md)). It is generally **not** the right fit for:

- **Continuous wall-clock enterprise chatbots or CRM logs:** Systems built around continuous real-world timestamps (`t_valid` / `t_invalid`) and linear conversation logs (such as Graphiti or Zep) are a better match.
- **Million-document static corpus RAG or deep multi-hop analytical QA:** `canonarc` uses in-memory NumPy scoring over storyworld-scale histories and 1-hop graph expansion; large static corpora or arbitrary multi-hop Cypher/PageRank queries are better served by dedicated vector databases or full graph databases (e.g., Neo4j / HippoRAG).
- **Out-of-the-box multi-writer distributed storage:** The built-in `SQLiteStore` targets local saves, pipelines, and per-session sandboxes; horizontally scaled multi-writer deployments require plugging a server `StorageBackend` (`World(custom_backend)`, with additional backends planned).
