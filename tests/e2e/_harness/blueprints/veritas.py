"""Veritas locked-room 3K synthetic story blueprint."""

from __future__ import annotations

from tests.e2e._harness.epistemics import EpisodeInform, SeedAlias, informs_to_updates
from tests.e2e._harness.models import (
    ArtifactSeed,
    CharacterSeed,
    ChunkBeatBlueprint,
    InitialEdgeSeed,
    LocationSeed,
    LongStoryBlueprint,
    SynthStoryParams,
)

from canonarc import EpisodeRecord, StepDelta
from canonarc.models import EdgeDelta, EntityDelta


def _build_veritas_locked_room_3k_blueprint() -> LongStoryBlueprint:
    """Constructs a distinct 5-character, 4-room, 2-artifact Locked-Room Detective Mystery (6 chunks, ~3K tokens).

    Unlike the 4-character Obsidian Signet family, this blueprint exercises:
    - Multi-room initial distribution (4 in loc_study, 1 in loc_conservatory)
    - Exclusive inventory transfer with explicit EdgeDelta(remove=True)
    - 5 characters ('char_vane', 'char_cora', 'char_thorne', 'char_giles', 'char_mina')
    - 4 locations ('loc_study', 'loc_conservatory', 'loc_cellar', 'loc_gallery')
    - 2 artifacts ('item_ledger_key', 'item_arsenic_vial')
    """
    vane = CharacterSeed(
        entity_id="char_vane",
        canonical_name="Vane",
        base_attributes={"title": "Chief Inspector", "gender": "M", "declension": "type_1"},
        initial_mood="calm",
        initial_location="loc_study",
        private_state={"secret_agenda": "prove_inheritance_poisoning"},
        aliases=["the chief inspector"],
    )
    cora = CharacterSeed(
        entity_id="char_cora",
        canonical_name="Cora",
        base_attributes={"title": "Dowager Countess", "gender": "F", "declension": "type_a"},
        initial_mood="confident",
        initial_location="loc_study",
        private_state={"secret_agenda": "protect_estate_codicil"},
        aliases=["the dowager countess"],
    )
    giles = CharacterSeed(
        entity_id="char_giles",
        canonical_name="Giles",
        base_attributes={"title": "Forensic Locksmith", "gender": "M", "declension": "type_1"},
        initial_mood="watchful",
        initial_location="loc_study",
        private_state={"true_loyalty": "scotland_yard_special_branch"},
        aliases=[
            SeedAlias(
                alias="the veiled locksmith",
                entity_id="char_giles",
                kind="disguise",
                persona_name="Locksmith",
                known_to=["char_vane"],
            )
        ],
    )
    thorne = CharacterSeed(
        entity_id="char_thorne",
        canonical_name="Thorne",
        base_attributes={"title": "Family Physician", "gender": "M", "declension": "type_1"},
        initial_mood="nervous",
        initial_location="loc_study",
        private_state={"guilt": "tampered_with_apothecary_ledger"},
        aliases=["the family physician"],
    )
    mina = CharacterSeed(
        entity_id="char_mina",
        canonical_name="Mina",
        base_attributes={"title": "Young Ward", "gender": "F", "declension": "type_a"},
        initial_mood="calm",
        initial_location="loc_conservatory",
        private_state={"witnessed": "midnight_footsteps"},
        aliases=["the young ward"],
    )

    loc_study = LocationSeed("loc_study", "Mahogany Study", "Wood-paneled study smelling of pipe tobacco and rain")
    loc_cellar = LocationSeed("loc_cellar", "Wine Cellar", "Damp brick cellar beneath the kitchen stairs")
    loc_gallery = LocationSeed("loc_gallery", "Portrait Gallery", "Drafty upper gallery lined with ancestral oil paintings")
    loc_conservatory = LocationSeed("loc_conservatory", "Glass Conservatory", "Mist-filled conservatory overlooking the gardens")

    art_key = ArtifactSeed("item_ledger_key", "Brass Ledger Key", "char_thorne")
    art_vial = ArtifactSeed("item_arsenic_vial", "Crystal Arsenic Vial", "char_cora")

    ep_confront = "ep_step2_secret_confrontation"
    ep_handoff = "ep_step3_artifact_handoff"
    ep_flashback = "ep_step4_past_flashback"
    ep_unmask = "ep_step5_disguise_unmasked"

    q_open_1 = "Molim vas da pažljivo pregledate ove toksikološke nalaze pre nego što policija zapečati imanje."
    q_confront = "Prestani sa tim bednim lažima, doktore, jer znam da si sinoć ukrao mesingani ključ iz kabineta!"
    q_handoff = "Take this cursed key and hide it deep inside the stone cellar before the constables arrive!"
    q_unmask = "Predaj mi sve lažne recepte odmah, Torne, ili ćeš do zore biti u okružnom zatvoru!"
    q_sarcasm = "Oh, what a wonderfully convenient tale of heroic vigilance, dear doctor."
    q_climax = "Kako se usuđuješ da obmanjuješ porodični savet dok držimo dokaze u rukama!"
    deception_summary = "Northern raiders broke into the annex and stole the Brass Ledger Key while Thorne defended the cabinet."
    fb_summary = "Ten years ago during the winter epidemic, Vane trusted Thorne at the hospital inquest."

    params = SynthStoryParams(
        title="The Veritas Locked-Room Inquest (5-Character Detective Topology)",
        chunk_target_words=(320, 460),
        locations=[loc_study, loc_cellar, loc_gallery, loc_conservatory],
        characters=[vane, cora, giles, thorne, mina],
        artifacts=[art_key, art_vial],
        initial_edges=[
            InitialEdgeSeed("char_vane", "char_cora", "stance", {"register": "Vi", "tone": "respectful", "trust": 0.6}),
            InitialEdgeSeed("char_cora", "char_vane", "stance", {"register": "Vi", "tone": "guarded", "trust": 0.3}),
            InitialEdgeSeed("char_vane", "char_thorne", "stance", {"register": "Vi", "tone": "suspicious", "trust": -0.4}),
            InitialEdgeSeed("char_thorne", "char_vane", "stance", {"register": "Vi", "tone": "fearful", "trust": -0.6}),
            InitialEdgeSeed("char_thorne", "char_vane", "facade", {"register": "Vi", "tone": "polite", "trust": 0.7}),
            InitialEdgeSeed("char_cora", "char_thorne", "belief_state", {"mood": "composed", "loyalty": "devoted"}),
            InitialEdgeSeed("char_giles", "char_cora", "facade", {"register": "Vi", "tone": "deferential", "trust": 0.5}),
            InitialEdgeSeed("char_thorne", "item_ledger_key", "possesses", {"status": "hidden_in_waistcoat"}),
            InitialEdgeSeed("char_cora", "item_arsenic_vial", "possesses", {"status": "locked_in_reticule"}),
        ],
    )

    beats: list[ChunkBeatBlueprint] = [
        ChunkBeatBlueprint(
            step=1,
            scene_id="scene_1_inquest",
            chapter_id="ch_1",
            location_id="loc_study",
            story_time="day_1_dusk",
            beat_title="Inquest Opening in the Mahogany Study",
            writing_directives=(
                "Setting: Mahogany Study (loc_study), where Vane, Cora, Thorne, and the veiled locksmith (Giles) are gathered, "
                "while Mina remains quiet in the Glass Conservatory (loc_conservatory). Include quotes."
            ),
            extraction_hint=(
                "Record ep_step1_opening_briefing in loc_study with witnesses ['char_vane', 'char_cora', 'char_giles', 'char_thorne']."
            ),
            expected_room_occupants={
                "loc_study": {"char_vane", "char_cora", "char_giles", "char_thorne"},
                "loc_cellar": set(),
                "loc_gallery": set(),
                "loc_conservatory": {"char_mina"},
            },
            expected_moods={
                "char_vane": "calm",
                "char_cora": "confident",
                "char_giles": "watchful",
                "char_thorne": "nervous",
                "char_mina": "calm",
            },
            expected_episode_id="ep_step1_opening_briefing",
            oracle_delta=StepDelta(
                scene_id="scene_1_inquest",
                chapter_id="ch_1",
                story_time="day_1_dusk",
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_step1_opening_briefing",
                        predicate="briefing",
                        summary="Vane and the veiled locksmith presented forensic lock impressions to Cora in the Mahogany Study.",
                        participants={"char_vane": "actor", "char_cora": "target", "char_giles": "messenger"},
                        witnesses=["char_vane", "char_cora", "char_giles", "char_thorne"],
                        location_id="loc_study",
                        salience=3.2,
                    )
                ],
            ),
            voice_metadata_by_speaker={
                "char_vane": {"register": "Vi", "tone": "respectful"},
                "char_giles": {"register": "Vi", "tone": "deferential", "persona": "Locksmith"},
            },
            voice_quality_by_speaker={"char_vane": 9.3, "char_giles": 9.1},
            required_prose_cues=["Vane", "Cora", "Thorne", "the veiled locksmith", q_open_1],
        ),
        ChunkBeatBlueprint(
            step=2,
            scene_id="scene_1_inquest",
            chapter_id="ch_1",
            location_id="loc_study",
            story_time="day_1_dusk",
            beat_title="Gallery Departure & Study Accusation",
            writing_directives=(
                "Cora grows restless and steps out to the Portrait Gallery (loc_gallery). Vane turns furious and confronts panicked Thorne over the Brass Ledger Key."
            ),
            extraction_hint="Cora moves to loc_gallery (mood='restless'); Vane ('furious') confronts Thorne ('panicked') in ep_step2_secret_confrontation.",
            expected_room_occupants={
                "loc_study": {"char_vane", "char_giles", "char_thorne"},
                "loc_cellar": set(),
                "loc_gallery": {"char_cora"},
                "loc_conservatory": {"char_mina"},
            },
            expected_moods={
                "char_vane": "furious",
                "char_cora": "restless",
                "char_giles": "watchful",
                "char_thorne": "panicked",
                "char_mina": "calm",
            },
            acceptable_moods={"char_cora": {"restless", "confident", "irritated", "uneasy"}},
            expected_episode_id=ep_confront,
            oracle_delta=StepDelta(
                scene_id="scene_1_inquest",
                chapter_id="ch_1",
                story_time="day_1_dusk",
                entities=[
                    EntityDelta(entity_id="char_cora", state={"mood": "restless", "location_id": "loc_gallery"}),
                    EntityDelta(entity_id="char_vane", state={"mood": "furious"}, caused_by_episode_id=ep_confront),
                    EntityDelta(entity_id="char_thorne", state={"mood": "panicked"}, caused_by_episode_id=ep_confront),
                ],
                edges=[
                    EdgeDelta(
                        source_id="char_vane",
                        target_id="char_thorne",
                        relation_type="stance",
                        state={"register": "ti", "tone": "furious", "trust": -0.95},
                        caused_by_episode_id=ep_confront,
                    )
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id=ep_confront,
                        predicate="confrontation",
                        summary="Vane accused Thorne of stealing the Brass Ledger Key while Cora was in the Portrait Gallery.",
                        participants={"char_vane": "actor", "char_thorne": "target", "item_ledger_key": "object"},
                        witnesses=["char_vane", "char_thorne", "char_giles"],
                        location_id="loc_study",
                        salience=9.2,
                    )
                ],
            ),
            voice_metadata_by_speaker={"char_vane": {"register": "ti", "tone": "furious"}},
            voice_quality_by_speaker={"char_vane": 9.5},
            required_prose_cues=["Cora", "Portrait Gallery", "Vane", "Thorne", q_confront],
        ),
        ChunkBeatBlueprint(
            step=3,
            scene_id="scene_1_inquest",
            chapter_id="ch_1",
            location_id="loc_study",
            story_time="day_1_dusk",
            beat_title="Exclusive Key Transfer & Flight to the Wine Cellar",
            writing_directives=(
                "Thorne hands the Brass Ledger Key to the veiled locksmith and flees down into the Wine Cellar (loc_cellar), "
                "chased by the veiled locksmith, while Mina walks from the Glass Conservatory into the Mahogany Study."
            ),
            extraction_hint="Thorne and Giles move to loc_cellar; Mina moves to loc_study; Giles possesses item_ledger_key (and Thorne's possesses edge is removed).",
            expected_room_occupants={
                "loc_study": {"char_vane", "char_mina"},
                "loc_cellar": {"char_thorne", "char_giles"},
                "loc_gallery": {"char_cora"},
                "loc_conservatory": set(),
            },
            expected_moods={
                "char_vane": "furious",
                "char_cora": "restless",
                "char_giles": "watchful",
                "char_thorne": "panicked",
                "char_mina": "calm",
            },
            acceptable_moods={"char_cora": {"restless", "confident", "irritated", "uneasy"}},
            expected_episode_id=ep_handoff,
            oracle_delta=StepDelta(
                scene_id="scene_1_inquest",
                chapter_id="ch_1",
                story_time="day_1_dusk",
                entities=[
                    EntityDelta(entity_id="char_thorne", state={"location_id": "loc_cellar"}),
                    EntityDelta(entity_id="char_giles", state={"location_id": "loc_cellar"}),
                    EntityDelta(entity_id="char_mina", state={"location_id": "loc_study"}),
                ],
                edges=[
                    EdgeDelta(
                        source_id="char_thorne",
                        target_id="item_ledger_key",
                        relation_type="possesses",
                        remove=True,
                        caused_by_episode_id=ep_handoff,
                    ),
                    EdgeDelta(
                        source_id="char_giles",
                        target_id="item_ledger_key",
                        relation_type="possesses",
                        state={"status": "concealed"},
                        caused_by_episode_id=ep_handoff,
                    ),
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id=ep_handoff,
                        predicate="item_transfer",
                        summary="Thorne handed the Brass Ledger Key to the veiled locksmith and fled into the Wine Cellar.",
                        participants={"char_thorne": "actor", "char_giles": "recipient", "item_ledger_key": "instrument"},
                        witnesses=["char_vane", "char_thorne", "char_giles"],
                        location_id="loc_study",
                        salience=8.8,
                    )
                ],
            ),
            voice_metadata_by_speaker={"char_thorne": {"register": "ti", "tone": "panicked"}},
            voice_quality_by_speaker={"char_thorne": 5.5},
            required_prose_cues=["Brass Ledger Key", "Wine Cellar", "Mina", q_handoff],
        ),
        ChunkBeatBlueprint(
            step=4,
            scene_id="scene_2_flashback",
            chapter_id="ch_1",
            location_id="loc_study",
            story_time="10_years_ago",
            beat_title="Flashback to the Hospital Inquest Ten Years Ago",
            writing_directives="Vane recalls ten years ago during the winter epidemic when he trusted Thorne implicitly.",
            extraction_hint="Set is_flashback=True, story_time='10_years_ago', and record ep_step4_past_flashback.",
            expected_room_occupants={
                "loc_study": {"char_vane", "char_mina"},
                "loc_cellar": {"char_thorne", "char_giles"},
                "loc_gallery": {"char_cora"},
                "loc_conservatory": set(),
            },
            expected_moods={
                "char_vane": "furious",
                "char_cora": "restless",
                "char_giles": "watchful",
                "char_thorne": "panicked",
                "char_mina": "calm",
            },
            acceptable_moods={"char_cora": {"restless", "confident", "irritated", "uneasy"}},
            expected_episode_id=ep_flashback,
            is_flashback=True,
            oracle_delta=StepDelta(
                scene_id="scene_2_flashback",
                chapter_id="ch_1",
                story_time="10_years_ago",
                is_flashback=True,
                entities=[EntityDelta(entity_id="char_vane", state={"mood": "naive_trusting"})],
                episodes=[
                    EpisodeRecord(
                        episode_id=ep_flashback,
                        predicate="flashback",
                        summary=fb_summary,
                        participants={"char_vane": "experiencer", "char_thorne": "companion"},
                        witnesses=["char_vane", "char_thorne"],
                        location_id="loc_study",
                        story_time="10_years_ago",
                        salience=6.5,
                    )
                ],
            ),
            required_prose_cues=["Ten years ago", "Vane", "Thorne"],
        ),
        ChunkBeatBlueprint(
            step=5,
            scene_id="scene_3_unmask_and_alibi",
            chapter_id="ch_2",
            location_id="loc_study",
            story_time="day_1_night",
            beat_title="Cellar Unmasking & False Alibi Upstairs",
            writing_directives=(
                "Down in the Wine Cellar, the veiled locksmith unmasks as Giles ('determined') to shocked Thorne. "
                "Upstairs, Cora returns from the Portrait Gallery to the Mahogany Study as Thorne stumbles back in and lies about northern raiders."
            ),
            extraction_hint="Giles unmasks to Thorne; Thorne ('shocked') and Cora move to loc_study; a deceived EpistemicUpdate on ep_step2_secret_confrontation for char_cora.",
            expected_room_occupants={
                "loc_study": {"char_vane", "char_cora", "char_thorne", "char_mina"},
                "loc_cellar": {"char_giles"},
                "loc_gallery": set(),
                "loc_conservatory": set(),
            },
            expected_moods={
                "char_vane": "furious",
                "char_cora": "restless",
                "char_giles": "determined",
                "char_thorne": "shocked",
                "char_mina": "calm",
            },
            acceptable_moods={"char_cora": {"restless", "confident", "irritated", "uneasy"}},
            expected_episode_id=ep_unmask,
            oracle_delta=StepDelta(
                scene_id="scene_3_unmask_and_alibi",
                chapter_id="ch_2",
                story_time="day_1_night",
                entities=[
                    EntityDelta(
                        entity_id="char_giles",
                        state={"mood": "determined"},
                        add_aliases=[
                            SeedAlias(
                                alias="the veiled locksmith",
                                entity_id="char_giles",
                                kind="disguise",
                                persona_name="Locksmith",
                                known_to=["char_vane", "char_thorne"],
                            )
                        ],
                    ),
                    EntityDelta(
                        entity_id="char_thorne",
                        state={"mood": "shocked", "location_id": "loc_study"},
                        caused_by_episode_id=ep_unmask,
                    ),
                    EntityDelta(entity_id="char_cora", state={"location_id": "loc_study"}),
                ],
                edges=[
                    EdgeDelta(
                        source_id="char_giles",
                        target_id="char_thorne",
                        relation_type="stance",
                        state={"register": "ti", "tone": "commanding", "trust": -0.6},
                        caused_by_episode_id=ep_unmask,
                    )
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id=ep_unmask,
                        predicate="revelation",
                        summary="Giles unmasked his veiled locksmith disguise to Thorne in the Wine Cellar.",
                        participants={"char_giles": "actor", "char_thorne": "target"},
                        witnesses=["char_giles", "char_thorne"],
                        location_id="loc_cellar",
                        salience=9.0,
                    )
                ],
                epistemic_updates=informs_to_updates([
                    EpisodeInform(
                        episode_id=ep_confront,
                        entity_id="char_cora",
                        epistemic="deceived",
                        believed_summary=deception_summary,
                    )
                ]),
            ),
            voice_metadata_by_speaker={"char_giles": {"register": "ti", "tone": "commanding"}},
            voice_quality_by_speaker={"char_giles": 9.4},
            required_prose_cues=["Giles", "Thorne", "Cora", q_unmask, q_sarcasm],
        ),
        ChunkBeatBlueprint(
            step=6,
            scene_id="scene_4_climax",
            chapter_id="ch_2",
            location_id="loc_study",
            story_time="day_1_night",
            beat_title="Forensic Reckoning & Sedative Memory Wipe",
            writing_directives=(
                "Giles enters the Mahogany Study holding the Brass Ledger Key and informs Cora of Thorne's theft. "
                "Indignant Cora confronts Thorne, who swallows a memory-erasing draught that wipes his memory of the ten-years-ago hospital inquest."
            ),
            extraction_hint="Giles moves to loc_study; Cora becomes 'indignant'; EpistemicUpdates: 'told' for char_cora and 'forgotten' for char_thorne.",
            expected_room_occupants={
                "loc_study": {"char_vane", "char_cora", "char_giles", "char_thorne", "char_mina"},
                "loc_cellar": set(),
                "loc_gallery": set(),
                "loc_conservatory": set(),
            },
            expected_moods={
                "char_vane": "furious",
                "char_cora": "indignant",
                "char_giles": "determined",
                "char_thorne": "shocked",
                "char_mina": "calm",
            },
            acceptable_moods={"char_thorne": {"shocked", "confused", "calm", "bewildered", "dazed"}},
            optional_inform=[
                EpisodeInform(episode_id=ep_handoff, entity_id="char_cora", epistemic="told"),
                EpisodeInform(episode_id=ep_confront, entity_id="char_thorne", epistemic="forgotten"),
                EpisodeInform(episode_id=ep_handoff, entity_id="char_thorne", epistemic="forgotten"),
            ],
            oracle_delta=StepDelta(
                scene_id="scene_4_climax",
                chapter_id="ch_2",
                story_time="day_1_night",
                entities=[
                    EntityDelta(entity_id="char_giles", state={"location_id": "loc_study"}),
                    EntityDelta(entity_id="char_cora", state={"mood": "indignant"}, caused_by_episode_id=ep_confront),
                ],
                edges=[
                    EdgeDelta(
                        source_id="char_cora",
                        target_id="char_thorne",
                        relation_type="stance",
                        state={"register": "ti", "tone": "stern", "trust": -0.8},
                        caused_by_episode_id=ep_confront,
                    )
                ],
                epistemic_updates=informs_to_updates([
                    EpisodeInform(episode_id=ep_confront, entity_id="char_cora", epistemic="told"),
                    EpisodeInform(episode_id=ep_flashback, entity_id="char_thorne", epistemic="forgotten"),
                ]),
            ),
            voice_metadata_by_speaker={"char_cora": {"register": "ti", "tone": "stern"}},
            voice_quality_by_speaker={"char_cora": 9.2},
            required_prose_cues=["Giles", "Cora", "Thorne", q_climax],
        ),
    ]

    return LongStoryBlueprint(
        story_slug="veritas_locked_room_3k",
        title="The Veritas Locked-Room Inquest (5-Character Detective Topology)",
        genre="Victorian Locked-Room Detective Mystery",
        description="A 3,000-token (6 x ~500-token) locked-room mystery with 5 characters, 4 rooms, 2 artifacts, and exclusive inventory transfers.",
        target_total_tokens=3000,
        target_chunk_tokens=500,
        target_chunk_words=(320, 460),
        params=params,
        beats=beats,
        key_episode_ids={
            "opening": "ep_step1_opening_briefing",
            "confrontation": ep_confront,
            "handoff": ep_handoff,
            "flashback": ep_flashback,
            "unmask": ep_unmask,
        },
    )

