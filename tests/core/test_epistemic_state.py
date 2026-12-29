from canonarc import AliasRecord, EntityRecord, EpisodeRecord, POVSpec, StepDelta, VoiceExemplar, World
from canonarc.engine import RetrievalQuery
from canonarc.keys import alias_subject_key
from canonarc.models import EdgeDelta, EntityDelta
from canonarc.presets import InteractiveFictionAdapter, TranslationAdapter, interactive_fiction_config


def test_disguise_alias_scoped_resolution():
    """Tests that a scoped disguise alias masks the entity for fooled observers
    while resolving to the true identity for observers who see through it."""
    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(
            entity_id="char_odysseus",
            canonical_name="Odysseus",
            base_attributes={"role": "King of Ithaca"},
            private_state={"intent": "reclaim_palace"},
        ),
        step=0,
    )
    tl.entities.register(EntityRecord(entity_id="char_suitor", canonical_name="Antinous"), step=0)
    tl.entities.register(EntityRecord(entity_id="char_eurycleia", canonical_name="Eurycleia"), step=0)

    # Step 10: Odysseus adopts beggar disguise; only Odysseus & Eurycleia know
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
            ],
            edges=[
                EdgeDelta(
                    source_id="char_suitor",
                    target_id="char_odysseus",
                    relation_type="stance",
                    state={"tone": "mortal_enemies", "trust": -1.0},
                )
            ],
        ),
    )

    # Only Odysseus and Eurycleia pierce the disguise (alias-scoped common knowledge)
    tl.epistemics.record_common_knowledge(
        step=10,
        group_members=["char_odysseus", "char_eurycleia"],
        target_type="alias",
        target_key=alias_subject_key("char_odysseus", "the old beggar"),
    )

    # Antinous (fooled) sees only the masked persona, NOT Odysseus's identity or edges
    ctx_suitor = tl.retrieve_context(
        step=20,
        query=RetrievalQuery(
            text="Antinous mocked the old beggar by the hearth.",
            mentions=("Antinous", "the old beggar"),
            pov=POVSpec.single("char_suitor"),
        ),
    )
    suitor_entity_ids = {e.entity_id for e in ctx_suitor.entities}
    assert "char_odysseus" not in suitor_entity_ids
    assert "masked:char_odysseus" in suitor_entity_ids
    masked = next(e for e in ctx_suitor.entities if e.entity_id == "masked:char_odysseus")
    assert masked.canonical_name == "The Old Beggar"
    assert masked.private_state == {}
    assert len(ctx_suitor.active_edges) == 0

    # Eurycleia (sees through disguise) resolves to Odysseus and sees pierced annotation
    ctx_eurycleia = tl.retrieve_context(
        step=20,
        query=RetrievalQuery(
            text="Eurycleia washed the feet of the old beggar.",
            mentions=("Eurycleia", "the old beggar"),
            pov=POVSpec.single("char_eurycleia"),
        ),
    )
    eury_ids = {e.entity_id for e in ctx_eurycleia.entities}
    assert "char_odysseus" in eury_ids
    odysseus_view = next(e for e in ctx_eurycleia.entities if e.entity_id == "char_odysseus")
    assert odysseus_view.disguised_as == "The Old Beggar"
    # Eurycleia still cannot read Odysseus's private_state
    assert odysseus_view.private_state == {}


def test_private_state_and_provenance_redaction():
    """Tests that private_state and unwitnessed causal provenance (reason / caused_by_episode_id)
    are redacted when querying from an ignorant character's POV."""
    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(EntityRecord(entity_id="char_arthur", canonical_name="Arthur"), step=0)
    tl.entities.register(EntityRecord(entity_id="char_lancelot", canonical_name="Lancelot"), step=0)

    tl.commit_step(
        step=42,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_poison_42",
                    predicate="sabotage",
                    summary="Arthur slipped nightshade into Lancelot's chalice.",
                    participants={"char_arthur": "actor"},
                    salience=9.5,
                )
            ],
            entities=[
                EntityDelta(
                    entity_id="char_arthur",
                    state={"mood": "tense"},
                    private_state={"secret_action": "poisoned_chalice", "guilt": "high"},
                    caused_by_episode_id="ep_poison_42",
                    reason="Secretly poisoned Lancelot's wine",
                )
            ],
        ),
    )

    # Lancelot's POV: sees observable mood='tense', but private_state and secret reason are redacted
    ctx_lancelot = tl.retrieve_context(
        step=50,
        query=RetrievalQuery(
            text="Lancelot observed Arthur across the table.",
            mentions=("Lancelot", "Arthur"),
            pov=POVSpec.single("char_lancelot"),
        ),
    )
    arthur_for_lancelot = next(e for e in ctx_lancelot.entities if e.entity_id == "char_arthur")
    assert arthur_for_lancelot.state == {"mood": "tense"}
    assert arthur_for_lancelot.private_state == {}
    assert arthur_for_lancelot.reason is None
    assert arthur_for_lancelot.caused_by_episode_id is None
    assert len(ctx_lancelot.episodes) == 0

    # Arthur's POV: retains his own private_state, reason, and causal episode
    ctx_arthur = tl.retrieve_context(
        step=50,
        query=RetrievalQuery(
            text="Arthur watched Lancelot lift the chalice.",
            mentions=("Arthur", "Lancelot"),
            pov=POVSpec.single("char_arthur"),
        ),
    )
    arthur_for_arthur = next(e for e in ctx_arthur.entities if e.entity_id == "char_arthur")
    assert arthur_for_arthur.private_state == {"secret_action": "poisoned_chalice", "guilt": "high"}
    assert arthur_for_arthur.reason == "Secretly poisoned Lancelot's wine"
    assert arthur_for_arthur.caused_by_episode_id == "ep_poison_42"
    assert len(ctx_arthur.episodes) == 1


def test_deception_and_believed_summary():
    """Tests that a deceived epistemic belief gives the observer a false summary while preserving ground truth for others."""
    world = World(":memory:")
    tl = world.timeline("main")
    for eid, name in [
        ("char_mordred", "Mordred"),
        ("char_gawain", "Gawain"),
        ("char_guinevere", "Guinevere"),
    ]:
        tl.entities.register(EntityRecord(entity_id=eid, canonical_name=name), step=0)

    tl.commit_step(
        step=30,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_crown_theft",
                    predicate="theft",
                    summary="Mordred stole the royal crown from the vault.",
                    participants={"char_mordred": "thief"},
                    salience=9.0,
                )
            ]
        ),
    )

    # Step 35: Mordred deceives Guinevere into believing Gawain stole it
    tl.epistemics.record_belief(
        step=35,
        observer_chain=["char_guinevere"],
        target_type="episode",
        target_key="ep_crown_theft",
        source="testimony",
        believed_payload={"summary": "Gawain stole the royal crown from the vault."},
        is_deceptive=True,
    )

    # Guinevere's POV recalls the false believed_summary
    ctx_guin = tl.retrieve_context(
        step=40,
        query=RetrievalQuery(
            text="Guinevere confronted the knights about the crown.",
            mentions=("Guinevere",),
            pov=POVSpec.single("char_guinevere"),
        ),
    )
    assert len(ctx_guin.episodes) == 1
    assert ctx_guin.episodes[0].summary == "Gawain stole the royal crown from the vault."
    assert ctx_guin.view.episode_provenance["ep_crown_theft"].is_deceived is True
    assert ctx_guin.view.episode_provenance["ep_crown_theft"].source == "testimony"

    # Mordred's POV recalls the true summary
    ctx_mordred = tl.retrieve_context(
        step=40,
        query=RetrievalQuery(
            text="Mordred smiled in the shadows.",
            mentions=("Mordred",),
            pov=POVSpec.single("char_mordred"),
        ),
    )
    assert len(ctx_mordred.episodes) == 1
    assert ctx_mordred.episodes[0].summary == "Mordred stole the royal crown from the vault."


def test_stale_epistemic_belief_override():
    """Tests that a watermarked stale belief overrides ground-truth entity state for a character
    who has not yet learned of a distant change (e.g. a battlefield death)."""
    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(entity_id="char_arthur", canonical_name="Arthur", state={"status": "alive"}),
        step=0,
    )
    tl.entities.register(EntityRecord(entity_id="char_guinevere", canonical_name="Guinevere"), step=0)

    # Step 90: Guinevere believes Arthur is alive on campaign
    # Step 100: Arthur dies in battle (ground truth)
    tl.epistemics.record_belief(
        step=90,
        observer_chain=["char_guinevere"],
        target_type="entity",
        target_key="char_arthur",
        as_of_step=90,
    )
    tl.commit_step(
        step=100,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="char_arthur", state={"status": "dead"})]
        ),
    )

    # Step 105: Guinevere's POV still projects Arthur as status='alive'
    ctx_guin = tl.retrieve_context(
        step=105,
        query=RetrievalQuery(
            text="Guinevere waited for Arthur's return.",
            mentions=("Guinevere", "Arthur"),
            pov=POVSpec.single("char_guinevere"),
        ),
    )
    arthur_for_guin = next(e for e in ctx_guin.entities if e.entity_id == "char_arthur")
    assert arthur_for_guin.state["status"] == "alive"

    # Omniscient POV sees ground truth status='dead'
    ctx_omni = tl.retrieve_context(
        step=105,
        query=RetrievalQuery(
            text="Arthur lay on the battlefield.",
            mentions=("Arthur",),
        ),
    )
    arthur_omni = next(e for e in ctx_omni.entities if e.entity_id == "char_arthur")
    assert arthur_omni.state["status"] == "dead"


def test_facade_vs_private_stance_voice_selection_and_irony_prompt():
    """Tests that facade edges drive outward voice exemplar selection and hide private
    stance edges from non-POV observers, while omniscient presets render dramatic irony tags."""
    world = World(":memory:", policy=interactive_fiction_config())
    tl = world.timeline("main")
    tl.entities.register(EntityRecord(entity_id="char_mordred", canonical_name="Mordred"), step=0)
    tl.entities.register(EntityRecord(entity_id="char_arthur", canonical_name="Arthur"), step=0)
    tl.entities.register(EntityRecord(entity_id="char_percival", canonical_name="Percival"), step=0)

    tl.commit_step(
        step=10,
        delta=StepDelta(
            edges=[
                EdgeDelta(
                    source_id="char_mordred",
                    target_id="char_arthur",
                    relation_type="stance",
                    state={"register": "formal", "tone": "hostile", "trust": -0.9},
                ),
                EdgeDelta(
                    source_id="char_mordred",
                    target_id="char_arthur",
                    relation_type="facade",
                    state={"register": "formal", "tone": "devoted", "trust": 0.8},
                ),
            ],
            episodes=[
                EpisodeRecord(
                    episode_id="ep_secret_plot",
                    predicate="conspiracy",
                    summary="Mordred forged a secret alliance against Arthur.",
                    participants={"char_mordred": "actor"},
                    salience=9.0,
                )
            ],
        ),
        exemplars=[
            VoiceExemplar(
                step=10,
                speaker_id="char_mordred",
                addressee_id="char_arthur",
                text="Your Majesty's wisdom guides us all in these dark hours.",
                metadata={"register": "formal", "tone": "devoted"},
                quality_score=9.5,
            ),
            VoiceExemplar(
                step=10,
                speaker_id="char_mordred",
                addressee_id="char_arthur",
                text="You are a weakling king who deserves to fall by my blade.",
                metadata={"register": "formal", "tone": "hostile"},
                quality_score=9.5,
            ),
        ],
    )

    # Voice selection for Mordred speaking to Arthur prioritizes facade ('devoted') over private stance ('hostile')
    ctx_arthur = tl.retrieve_context(
        step=20,
        query=RetrievalQuery(
            text="Mordred bowed before Arthur.",
            mentions=("Mordred", "Arthur"),
            pov=POVSpec.single("char_arthur"),
            top_k_voice=1,
        ),
    )
    assert len(ctx_arthur.voice_exemplars) == 1
    assert "Your Majesty's wisdom" in ctx_arthur.voice_exemplars[0].text
    # Arthur does NOT see Mordred's private hostile stance edge when facade exists
    assert all(e.relation_type == "facade" for e in ctx_arthur.active_edges)

    # Omniscient scene with Mordred & Percival shows dramatic irony ignorant tag only when opted in
    ctx_omni = tl.retrieve_context(
        step=20,
        query=RetrievalQuery(
            text="Mordred greeted Percival in the hall.",
            mentions=("Mordred", "Percival"),
        ),
    )
    assert "char_arthur" not in {e.entity_id for e in ctx_omni.entities}
    assert "char_arthur" in {e.entity_id for e in ctx_omni.related_entities}
    prompt_default = InteractiveFictionAdapter().render(ctx_omni)
    assert "ignorant:" not in prompt_default
    prompt_with_ignorant = InteractiveFictionAdapter(show_ignorant=True).render(ctx_omni)
    assert "ignorant: char_percival" in prompt_with_ignorant

    # TranslationAdapter also preserves epistemic boundaries (human names by default, IDs when enabled)
    trans_prompt = TranslationAdapter(show_ignorant=True).render(ctx_omni)
    assert "ignorant: Percival" in trans_prompt
    assert "char_percival" not in trans_prompt
    trans_prompt_with_ids = TranslationAdapter(show_entity_ids=True, show_ignorant=True).render(ctx_omni)
    assert "ignorant: char_percival" in trans_prompt_with_ids


def test_deceived_provenance_redaction_and_multipov_all_isolation():
    """Tests that deceived observers do not see ground-truth causal reasons or location_id,
    and that pov_mode='all' with mixed deceived + direct POVs leaks neither summary nor reason."""
    world = World(":memory:", policy=interactive_fiction_config())
    tl = world.timeline("main")
    for eid, name in [
        ("char_clara", "Clara"),
        ("char_mira", "Mira"),
        ("char_vance", "Lord Vance"),
        ("loc_vault", "Royal Vault"),
    ]:
        kind = "location" if eid.startswith("loc_") else "character"
        tl.entities.register(EntityRecord(entity_id=eid, kind=kind, canonical_name=name), step=0)

    tl.commit_step(
        step=10,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_vault_theft",
                    predicate="theft",
                    summary="Lord Vance picked the vault lock while Mira kept watch.",
                    participants={"char_vance": "thief", "char_mira": "lookout"},
                    witnesses=["char_vance", "char_mira"],
                    location_id="loc_vault",
                    salience=9.5,
                )
            ],
            entities=[
                EntityDelta(
                    entity_id="char_mira",
                    state={"mood": "tense"},
                    caused_by_episode_id="ep_vault_theft",
                    reason="Kept watch while Vance picked the vault lock",
                )
            ],
        ),
    )
    tl.epistemics.record_belief(
        step=12,
        observer_chain=["char_clara"],
        target_type="episode",
        target_key="ep_vault_theft",
        source="testimony",
        believed_payload={"summary": "The archivist misplaced the cipher in the library."},
        is_deceptive=True,
    )

    # Single deceived POV: sees believed_summary, location_id cleared, and Mira's ground-truth reason redacted
    ctx_clara = tl.retrieve_context(
        step=15,
        query=RetrievalQuery(
            text="Clara spoke with Mira about the misplaced cipher.",
            mentions=("Clara", "Mira"),
            pov=POVSpec.single("char_clara"),
        ),
    )
    mira_clara = next(e for e in ctx_clara.entities if e.entity_id == "char_mira")
    assert mira_clara.reason is None
    assert mira_clara.caused_by_episode_id is None
    assert len(ctx_clara.episodes) == 1
    assert ctx_clara.episodes[0].summary == "The archivist misplaced the cipher in the library."
    assert ctx_clara.episodes[0].location_id is None

    # Multi-POV 'all' (Clara deceived + Mira direct): neither ground-truth summary nor reason may leak
    ctx_all = tl.retrieve_context(
        step=15,
        query=RetrievalQuery(
            text="Clara and Mira spoke in the ballroom.",
            mentions=("Clara", "Mira"),
            pov=POVSpec.multi(["char_clara", "char_mira"], mode="all"),
        ),
    )
    mira_all = next(e for e in ctx_all.entities if e.entity_id == "char_mira")
    assert mira_all.reason is None
    assert mira_all.caused_by_episode_id is None
    assert ctx_all.episodes == []
    fmt_all = InteractiveFictionAdapter().render(ctx_all)
    assert "picked the vault lock" not in fmt_all
    assert "Lord Vance" not in fmt_all


def test_masked_speaker_voice_exemplar_speaker_id_and_status_rendering():
    """Tests that masked speakers have masked:<id> on returned VoiceExemplars and
    InteractiveFictionAdapter renders stale entity beliefs as overridden state."""
    world = World(":memory:", policy=interactive_fiction_config())
    tl = world.timeline("main")
    tl.entities.register(EntityRecord(entity_id="char_clara", canonical_name="Clara"), step=0)
    tl.entities.register(
        EntityRecord(
            entity_id="char_vance",
            canonical_name="Lord Vance",
            state={"mood": "poised", "disguise": "The Velvet Courier"},
        ),
        aliases=[
            AliasRecord(
                alias="The Velvet Courier",
                entity_id="char_vance",
                kind="disguise",
                persona_name="The Velvet Courier",
            )
        ],
        step=0,
    )
    tl.entities.register(
        EntityRecord(
            entity_id="char_henrik",
            canonical_name="Archivist Henrik",
            state={"mood": "focused", "status": "incapacitated"},
        ),
        step=0,
    )
    tl.epistemics.record_belief(
        step=5,
        observer_chain=["char_clara"],
        target_type="entity",
        target_key="char_henrik",
        believed_payload={"status": "alive"},
    )
    tl.commit_step(
        step=5,
        exemplars=[
            VoiceExemplar(
                step=5,
                speaker_id="char_vance",
                addressee_id="char_clara",
                text="A masquerade thrives on mystery, Detective.",
                metadata={"persona": "The Velvet Courier", "register": "formal", "tone": "charming"},
                quality_score=9.5,
            )
        ],
    )

    ctx_clara = tl.retrieve_context(
        step=10,
        query=RetrievalQuery(
            text="Clara greeted The Velvet Courier and asked about Archivist Henrik.",
            pov=POVSpec.single("char_clara"),
            top_k_voice=1,
        ),
    )
    assert len(ctx_clara.voice_exemplars) == 1
    assert ctx_clara.voice_exemplars[0].speaker_id == "masked:char_vance"
    fmt_clara = InteractiveFictionAdapter().render(ctx_clara)
    assert "char_vance" not in fmt_clara.replace("masked:char_vance", "")
    assert "status: alive" in fmt_clara

    ctx_gm = tl.retrieve_context(
        step=10,
        query=RetrievalQuery(
            text="Clara greeted The Velvet Courier and asked about Archivist Henrik.",
        ),
    )
    assert "status: incapacitated" in InteractiveFictionAdapter().render(ctx_gm)
