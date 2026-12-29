"""Aethelgard Chronicle 12K long-horizon synthetic story blueprint."""

from __future__ import annotations

from tests.e2e._harness.blueprints.six_chunk import _build_six_chunk_family_blueprint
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


def _build_aethelgard_chronicle_12k_blueprint() -> LongStoryBlueprint:
    """Constructs an 18-chunk (~9,000-12,000 token) multi-chapter marathon story across 3 chapters.

    Designed specifically to test long-horizon memory properties that 6-chunk stories cannot:
    - 18 sequential chunks (~500 tokens each) across 3 chapters (`ch_1`, `ch_2`, `ch_3`)
    - 6 characters ('char_elena', 'char_marcus', 'char_lyra', 'char_julian', 'char_kaelen', 'char_isolde')
    - 5 locations ('loc_council', 'loc_vault', 'loc_balcony', 'loc_observatory', 'loc_courtyard')
    - 2 artifacts ('item_signet', 'item_cipher_cylinder')
    - Long-range epistemic recall: Deception at Step 5 persists across Chapter 2 (Steps 7-12) and is finally overturned by truth ('told') at Step 18
    - Mid-story episode consolidation at Step 7 (`consolidation_step=7`) and branching at Step 12 (`branch_fork_step=12`)
    - Two distinct non-destructive flashbacks (Step 4 and Step 11)
    - Exclusive inventory transfers (`remove=True`) across multiple steps
    """
    base_3k = _build_six_chunk_family_blueprint(
        story_slug="aethelgard_chronicle_12k",
        title="The Aethelgard Chronicle (18-Chunk Multi-Chapter 12K Marathon)",
        genre="Epic Political & Arcane Conspiracy Marathon",
        description="An 18-chunk (~9,000-12,000 token) 3-chapter narrative benchmark testing long-horizon epistemic recall, chapter consolidation, and timeline branching.",
        protagonist=CharacterSeed(
            entity_id="char_elena",
            canonical_name="Elena",
            base_attributes={"title": "High Chancellor", "gender": "F", "declension": "type_a"},
            initial_mood="calm",
            initial_location="loc_council",
            private_state={"secret_agenda": "expose_aethelgard_cabal"},
            aliases=["the Iron Chancellor"],
        ),
        commander=CharacterSeed(
            entity_id="char_marcus",
            canonical_name="Marcus",
            base_attributes={"title": "Lord Marshal", "gender": "M", "declension": "type_1"},
            initial_mood="confident",
            initial_location="loc_council",
            private_state={"secret_agenda": "defend_northern_legions"},
            aliases=["the old general"],
        ),
        spy=CharacterSeed(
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
                    known_to=["char_elena"],
                )
            ],
        ),
        disguise_alias="the hooded courier",
        disguise_persona="Courier",
        culprit=CharacterSeed(
            entity_id="char_julian",
            canonical_name="Julian",
            base_attributes={"title": "Royal Treasurer", "gender": "M", "declension": "type_1"},
            initial_mood="nervous",
            initial_location="loc_council",
            private_state={"guilt": "forged_royal_seal"},
            aliases=["the young treasurer"],
        ),
        culprit_alias="the young treasurer",
        loc_main=LocationSeed("loc_council", "Council Chamber", "Grand vaulted council hall of Aethelgard"),
        loc_secret=LocationSeed("loc_vault", "Archive Vault", "Subterranean archive vault beneath the citadel"),
        loc_out=LocationSeed("loc_balcony", "Windy Balcony", "High stone parapet overlooking the winter courtyard"),
        artifact=ArtifactSeed("item_signet", "Obsidian Signet", "char_julian"),
        protagonist_open_quote="Molim vas da pažljivo pregledate ove poverljive izveštaje pre nego što kraljevska straža zatvori kapije.",
        spy_open_quote="Ponizno vam donosim zapečaćene depeše sa severne granice koje zahtevaju vašu hitnu vojnu procenu.",
        protagonist_confront_quote="Prestani sa tim bednim lažima, izdajniče, jer znam da si sinoć ukrao crni pečat iz komore!",
        culprit_handoff_quote="Take this cursed ring and hide it deep inside the stone vault before the guards arrive!",
        spy_unmask_quote="Predaj mi sve lažne povelje odmah, Julijane, ili ćeš do zore biti u kraljevskoj tamnici!",
        protagonist_sarcasm_quote="Oh, what a wonderfully convenient tale of heroic vigilance, dear cousin.",
        commander_climax_quote="Kako se usuđuješ da obmanjuješ vojni savet dok držimo dokaze u rukama!",
        deception_believed_summary="Northern raiders broke into the annex and stole the Obsidian Signet while Julian defended the ledger.",
        flashback_summary="Ten years ago during the winter siege, Elena trusted Julian at the treaty signing.",
    )

    # Expand cast with 2 additional characters, 2 additional locations, and 1 additional artifact for Chapters 2 & 3
    kaelen = CharacterSeed(
        entity_id="char_kaelen",
        canonical_name="Kaelen",
        base_attributes={"title": "Grand Astromancer", "gender": "M", "declension": "type_1"},
        initial_mood="watchful",
        initial_location="loc_observatory",
        private_state={"secret_agenda": "decode_star_cipher"},
        aliases=["the astromancer"],
    )
    isolde = CharacterSeed(
        entity_id="char_isolde",
        canonical_name="Isolde",
        base_attributes={"title": "Tribunal Envoy", "gender": "F", "declension": "type_a"},
        initial_mood="calm",
        initial_location="loc_courtyard",
        private_state={"mission": "audit_citadel_charters"},
        aliases=["the tribunal envoy"],
    )
    loc_obs = LocationSeed("loc_observatory", "Starlight Observatory", "Domed brass observatory atop the eastern spire")
    loc_court = LocationSeed("loc_courtyard", "Inner Courtyard", "Torchlit cobblestone courtyard patrolled by sentries")
    art_cipher = ArtifactSeed("item_cipher_cylinder", "Brass Cipher Cylinder", "char_kaelen")

    params = SynthStoryParams(
        title=base_3k.title,
        chunk_target_words=(320, 460),
        locations=[*base_3k.params.locations, loc_obs, loc_court],
        characters=[*base_3k.params.characters, kaelen, isolde],
        artifacts=[*base_3k.params.artifacts, art_cipher],
        initial_edges=[
            *base_3k.params.initial_edges,
            InitialEdgeSeed("char_elena", "char_kaelen", "stance", {"register": "Vi", "tone": "respectful", "trust": 0.5}),
            InitialEdgeSeed("char_kaelen", "item_cipher_cylinder", "possesses", {"status": "locked_in_astrolabe"}),
        ],
    )

    # Update Chapter 1 (Steps 1-5) room & mood maps to include char_kaelen and char_isolde
    beats: list[ChunkBeatBlueprint] = []
    for b in base_3k.beats[:5]:
        occ = {k: set(v) for k, v in b.expected_room_occupants.items()}
        occ["loc_observatory"] = {"char_kaelen"}
        occ["loc_courtyard"] = {"char_isolde"}
        moods = dict(b.expected_moods)
        moods["char_kaelen"] = "watchful"
        moods["char_isolde"] = "calm"
        beats.append(
            ChunkBeatBlueprint(
                step=b.step,
                scene_id=b.scene_id,
                chapter_id="ch_1",
                location_id=b.location_id,
                story_time=b.story_time,
                beat_title=b.beat_title,
                writing_directives=b.writing_directives,
                extraction_hint=b.extraction_hint,
                expected_room_occupants=occ,
                expected_moods=moods,
                acceptable_moods=dict(b.acceptable_moods),
                expected_episode_id=b.expected_episode_id,
                is_flashback=b.is_flashback,
                oracle_delta=b.oracle_delta.model_copy(deep=True),
                voice_metadata_by_speaker=dict(b.voice_metadata_by_speaker),
                voice_quality_by_speaker=dict(b.voice_quality_by_speaker),
                required_prose_cues=list(b.required_prose_cues),
            )
        )

    # Step 6 (End of Chapter 1): Isolde enters Council Chamber from Inner Courtyard; Marcus still deceived!
    beats.append(
        ChunkBeatBlueprint(
            step=6,
            scene_id="scene_4_envoy_arrival",
            chapter_id="ch_1",
            location_id="loc_council",
            story_time="day_1_night",
            beat_title="Arrival of the Tribunal Envoy & Midnight Adjournment",
            writing_directives=(
                "Isolde enters the Council Chamber (loc_council) from the Inner Courtyard (loc_courtyard) to announce "
                "the tribunal audit while Marcus still believes Julian's cover story about northern raiders."
            ),
            extraction_hint="EntityDelta for 'char_isolde': state={'location_id': 'loc_council'}; EpisodeRecord 'ep_step6_envoy_arrival'.",
            expected_room_occupants={
                "loc_council": {"char_elena", "char_marcus", "char_julian", "char_isolde"},
                "loc_vault": {"char_lyra"},
                "loc_balcony": set(),
                "loc_observatory": {"char_kaelen"},
                "loc_courtyard": set(),
            },
            expected_moods={
                "char_elena": "furious",
                "char_marcus": "restless",
                "char_lyra": "determined",
                "char_julian": "shocked",
                "char_kaelen": "watchful",
                "char_isolde": "calm",
            },
            acceptable_moods={"char_marcus": {"restless", "confident", "irritated", "uneasy"}},
            expected_episode_id="ep_step6_envoy_arrival",
            oracle_delta=StepDelta(
                scene_id="scene_4_envoy_arrival",
                chapter_id="ch_1",
                story_time="day_1_night",
                entities=[EntityDelta(entity_id="char_isolde", state={"location_id": "loc_council"})],
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_step6_envoy_arrival",
                        predicate="arrival",
                        summary="Isolde entered the Council Chamber from the Inner Courtyard to convene the midnight tribunal audit.",
                        participants={"char_isolde": "actor", "char_elena": "target"},
                        witnesses=["char_elena", "char_marcus", "char_julian", "char_isolde"],
                        location_id="loc_council",
                        salience=3.5,
                    )
                ],
            ),
            required_prose_cues=["Isolde", "Council Chamber", "Elena", "Marcus"],
        )
    )

    # CHAPTER 2 (Steps 7..12): The Observatory & Undercroft Investigation
    # Step 7: Elena & Isolde ascend to Starlight Observatory to consult Kaelen
    beats.append(
        ChunkBeatBlueprint(
            step=7,
            scene_id="scene_5_observatory",
            chapter_id="ch_2",
            location_id="loc_observatory",
            story_time="day_1_midnight",
            beat_title="Ascent to the Starlight Observatory",
            writing_directives="Elena and Isolde move to the Starlight Observatory (loc_observatory) to meet Kaelen.",
            extraction_hint="char_elena and char_isolde move to loc_observatory; record ep_step7_observatory_parley.",
            expected_room_occupants={
                "loc_council": {"char_marcus", "char_julian"},
                "loc_vault": {"char_lyra"},
                "loc_balcony": set(),
                "loc_observatory": {"char_elena", "char_isolde", "char_kaelen"},
                "loc_courtyard": set(),
            },
            expected_moods={
                "char_elena": "furious",
                "char_marcus": "restless",
                "char_lyra": "determined",
                "char_julian": "shocked",
                "char_kaelen": "watchful",
                "char_isolde": "calm",
            },
            acceptable_moods={"char_marcus": {"restless", "confident", "irritated", "uneasy"}},
            expected_episode_id="ep_step7_observatory_parley",
            oracle_delta=StepDelta(
                scene_id="scene_5_observatory",
                chapter_id="ch_2",
                story_time="day_1_midnight",
                entities=[
                    EntityDelta(entity_id="char_elena", state={"location_id": "loc_observatory"}),
                    EntityDelta(entity_id="char_isolde", state={"location_id": "loc_observatory"}),
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_step7_observatory_parley",
                        predicate="consultation",
                        summary="Elena and Isolde ascended to the Starlight Observatory to inspect Kaelen's Brass Cipher Cylinder.",
                        participants={"char_elena": "actor", "char_kaelen": "target", "char_isolde": "witness"},
                        witnesses=["char_elena", "char_isolde", "char_kaelen"],
                        location_id="loc_observatory",
                        salience=4.5,
                    )
                ],
            ),
            required_prose_cues=["Elena", "Isolde", "Kaelen", "Starlight Observatory"],
        )
    )

    # Step 8: Kaelen hands Brass Cipher Cylinder to Elena (exclusive transfer) and becomes nervous
    beats.append(
        ChunkBeatBlueprint(
            step=8,
            scene_id="scene_5_observatory",
            chapter_id="ch_2",
            location_id="loc_observatory",
            story_time="day_1_midnight",
            beat_title="Decoding the Brass Cipher Cylinder",
            writing_directives="Kaelen grows nervous and hands the Brass Cipher Cylinder to Elena in the Starlight Observatory.",
            extraction_hint="char_kaelen mood='nervous'; char_elena possesses item_cipher_cylinder; record ep_step8_cipher_handoff.",
            expected_room_occupants={
                "loc_council": {"char_marcus", "char_julian"},
                "loc_vault": {"char_lyra"},
                "loc_balcony": set(),
                "loc_observatory": {"char_elena", "char_isolde", "char_kaelen"},
                "loc_courtyard": set(),
            },
            expected_moods={
                "char_elena": "furious",
                "char_marcus": "restless",
                "char_lyra": "determined",
                "char_julian": "shocked",
                "char_kaelen": "nervous",
                "char_isolde": "calm",
            },
            acceptable_moods={"char_marcus": {"restless", "confident", "irritated", "uneasy"}},
            expected_episode_id="ep_step8_cipher_handoff",
            oracle_delta=StepDelta(
                scene_id="scene_5_observatory",
                chapter_id="ch_2",
                story_time="day_1_midnight",
                entities=[
                    EntityDelta(entity_id="char_kaelen", state={"mood": "nervous"}, caused_by_episode_id="ep_step8_cipher_handoff")
                ],
                edges=[
                    EdgeDelta(
                        source_id="char_kaelen",
                        target_id="item_cipher_cylinder",
                        relation_type="possesses",
                        remove=True,
                        caused_by_episode_id="ep_step8_cipher_handoff",
                    ),
                    EdgeDelta(
                        source_id="char_elena",
                        target_id="item_cipher_cylinder",
                        relation_type="possesses",
                        state={"status": "unlocked"},
                        caused_by_episode_id="ep_step8_cipher_handoff",
                    ),
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_step8_cipher_handoff",
                        predicate="item_transfer",
                        summary="Kaelen handed the Brass Cipher Cylinder to Elena in the Starlight Observatory after discovering the forged seal code.",
                        participants={"char_kaelen": "actor", "char_elena": "recipient", "item_cipher_cylinder": "instrument"},
                        witnesses=["char_elena", "char_isolde", "char_kaelen"],
                        location_id="loc_observatory",
                        salience=8.4,
                    )
                ],
            ),
            required_prose_cues=["Kaelen", "Elena", "Brass Cipher Cylinder"],
        )
    )

    # Step 9: Secret archive discovery by Lyra in the Archive Vault while everyone else is upstairs
    beats.append(
        ChunkBeatBlueprint(
            step=9,
            scene_id="scene_6_vault_ledger",
            chapter_id="ch_2",
            location_id="loc_vault",
            story_time="day_1_midnight",
            beat_title="The Hidden Ledger in the Archive Vault",
            writing_directives="Alone in the Archive Vault (loc_vault), Lyra uncovers the forged garrison ledger proving Julian's treason.",
            extraction_hint="Record ep_step9_vault_discovery in loc_vault with sole witness ['char_lyra'].",
            expected_room_occupants={
                "loc_council": {"char_marcus", "char_julian"},
                "loc_vault": {"char_lyra"},
                "loc_balcony": set(),
                "loc_observatory": {"char_elena", "char_isolde", "char_kaelen"},
                "loc_courtyard": set(),
            },
            expected_moods={
                "char_elena": "furious",
                "char_marcus": "restless",
                "char_lyra": "determined",
                "char_julian": "shocked",
                "char_kaelen": "nervous",
                "char_isolde": "calm",
            },
            acceptable_moods={"char_marcus": {"restless", "confident", "irritated", "uneasy"}},
            expected_episode_id="ep_step9_vault_discovery",
            oracle_delta=StepDelta(
                scene_id="scene_6_vault_ledger",
                chapter_id="ch_2",
                story_time="day_1_midnight",
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_step9_vault_discovery",
                        predicate="discovery",
                        summary="Lyra uncovered the hidden garrison ransom ledger alone inside the Archive Vault.",
                        participants={"char_lyra": "actor", "item_signet": "instrument"},
                        witnesses=["char_lyra"],
                        location_id="loc_vault",
                        salience=8.9,
                    )
                ],
            ),
            required_prose_cues=["Lyra", "Archive Vault", "Obsidian Signet"],
        )
    )

    # Step 10: Marcus (still deceived from Step 5!) moves to Inner Courtyard with Julian to mobilize troops against 'northern raiders'
    beats.append(
        ChunkBeatBlueprint(
            step=10,
            scene_id="scene_7_courtyard_mobilization",
            chapter_id="ch_2",
            location_id="loc_courtyard",
            story_time="day_2_pre_dawn",
            beat_title="False Mobilization in the Inner Courtyard",
            writing_directives=(
                "Acting on the Step 5 lie about northern raiders, Marcus and Julian descend to the Inner Courtyard (loc_courtyard) to muster the watch."
            ),
            extraction_hint="char_marcus and char_julian move to loc_courtyard; record ep_step10_courtyard_muster.",
            expected_room_occupants={
                "loc_council": set(),
                "loc_vault": {"char_lyra"},
                "loc_balcony": set(),
                "loc_observatory": {"char_elena", "char_isolde", "char_kaelen"},
                "loc_courtyard": {"char_marcus", "char_julian"},
            },
            expected_moods={
                "char_elena": "furious",
                "char_marcus": "restless",
                "char_lyra": "determined",
                "char_julian": "shocked",
                "char_kaelen": "nervous",
                "char_isolde": "calm",
            },
            acceptable_moods={"char_marcus": {"restless", "confident", "irritated", "uneasy"}},
            expected_episode_id="ep_step10_courtyard_muster",
            oracle_delta=StepDelta(
                scene_id="scene_7_courtyard_mobilization",
                chapter_id="ch_2",
                story_time="day_2_pre_dawn",
                entities=[
                    EntityDelta(entity_id="char_marcus", state={"location_id": "loc_courtyard"}),
                    EntityDelta(entity_id="char_julian", state={"location_id": "loc_courtyard"}),
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_step10_courtyard_muster",
                        predicate="mobilization",
                        summary="Still believing Julian's lie about northern raiders, Marcus marched Julian into the Inner Courtyard to muster the garrison.",
                        participants={"char_marcus": "actor", "char_julian": "companion"},
                        witnesses=["char_marcus", "char_julian"],
                        location_id="loc_courtyard",
                        salience=6.0,
                    )
                ],
            ),
            required_prose_cues=["Marcus", "Julian", "Inner Courtyard"],
        )
    )

    # Step 11: Second Flashback (5 Years Ago — The Astral Concordat)
    beats.append(
        ChunkBeatBlueprint(
            step=11,
            scene_id="scene_8_second_flashback",
            chapter_id="ch_2",
            location_id="loc_observatory",
            story_time="10_years_ago",
            beat_title="Flashback to the Astral Concordat",
            writing_directives=(
                "In the Starlight Observatory, Elena remembers ten years ago when Kaelen and Julian first forged the cipher key."
            ),
            extraction_hint="Set is_flashback=True, story_time='10_years_ago', and record ep_step11_astral_flashback without overwriting present moods.",
            expected_room_occupants={
                "loc_council": set(),
                "loc_vault": {"char_lyra"},
                "loc_balcony": set(),
                "loc_observatory": {"char_elena", "char_isolde", "char_kaelen"},
                "loc_courtyard": {"char_marcus", "char_julian"},
            },
            expected_moods={
                "char_elena": "furious",
                "char_marcus": "restless",
                "char_lyra": "determined",
                "char_julian": "shocked",
                "char_kaelen": "nervous",
                "char_isolde": "calm",
            },
            acceptable_moods={"char_marcus": {"restless", "confident", "irritated", "uneasy"}},
            expected_episode_id="ep_step11_astral_flashback",
            is_flashback=True,
            oracle_delta=StepDelta(
                scene_id="scene_8_second_flashback",
                chapter_id="ch_2",
                story_time="10_years_ago",
                is_flashback=True,
                entities=[EntityDelta(entity_id="char_elena", state={"mood": "naive_trusting"})],
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_step11_astral_flashback",
                        predicate="flashback",
                        summary="Ten years ago during the Astral Concordat, Elena and Kaelen entrusted the cipher templates to Julian.",
                        participants={"char_elena": "experiencer", "char_kaelen": "companion"},
                        witnesses=["char_elena", "char_kaelen"],
                        location_id="loc_observatory",
                        story_time="10_years_ago",
                        salience=6.2,
                    )
                ],
            ),
            required_prose_cues=["Ten years ago", "Elena", "Kaelen"],
        )
    )

    # Step 12: End of Chapter 2 (Branching Point): Elena tells Isolde about Step 2 confrontation
    beats.append(
        ChunkBeatBlueprint(
            step=12,
            scene_id="scene_9_observatory_disclosure",
            chapter_id="ch_2",
            location_id="loc_observatory",
            story_time="day_2_pre_dawn",
            beat_title="Elena Informs the Tribunal Envoy",
            writing_directives=(
                "In the Starlight Observatory, Elena informs Isolde of the truth about Julian's theft during the Step 2 confrontation. "
                "Isolde becomes determined."
            ),
            extraction_hint="char_isolde mood='determined'; EpisodeInform(episode_id='ep_step2_secret_confrontation', entity_id='char_isolde', epistemic='told').",
            expected_room_occupants={
                "loc_council": set(),
                "loc_vault": {"char_lyra"},
                "loc_balcony": set(),
                "loc_observatory": {"char_elena", "char_isolde", "char_kaelen"},
                "loc_courtyard": {"char_marcus", "char_julian"},
            },
            expected_moods={
                "char_elena": "furious",
                "char_marcus": "restless",
                "char_lyra": "determined",
                "char_julian": "shocked",
                "char_kaelen": "nervous",
                "char_isolde": "determined",
            },
            acceptable_moods={"char_marcus": {"restless", "confident", "irritated", "uneasy"}},
            expected_episode_id="ep_step12_envoy_briefed",
            oracle_delta=StepDelta(
                scene_id="scene_9_observatory_disclosure",
                chapter_id="ch_2",
                story_time="day_2_pre_dawn",
                entities=[
                    EntityDelta(entity_id="char_isolde", state={"mood": "determined"}, caused_by_episode_id="ep_step2_secret_confrontation")
                ],
                epistemic_updates=informs_to_updates([
                    EpisodeInform(episode_id="ep_step2_secret_confrontation", entity_id="char_isolde", epistemic="told"),
                ]),
            ),
            required_prose_cues=["Elena", "Isolde", "Julian"],
        )
    )

    # CHAPTER 3 (Steps 13..18): The Tribunal Reckoning
    # Step 13: Elena, Isolde, and Kaelen descend from Starlight Observatory back to Council Chamber
    beats.append(
        ChunkBeatBlueprint(
            step=13,
            scene_id="scene_10_council_reconvene",
            chapter_id="ch_3",
            location_id="loc_council",
            story_time="day_2_dawn",
            beat_title="Return from the Observatory to the Council Chamber",
            writing_directives="Elena, Isolde, and Kaelen return from the Starlight Observatory into the Council Chamber (loc_council).",
            extraction_hint="char_elena, char_isolde, and char_kaelen move to loc_council.",
            expected_room_occupants={
                "loc_council": {"char_elena", "char_isolde", "char_kaelen"},
                "loc_vault": {"char_lyra"},
                "loc_balcony": set(),
                "loc_observatory": set(),
                "loc_courtyard": {"char_marcus", "char_julian"},
            },
            expected_moods={
                "char_elena": "furious",
                "char_marcus": "restless",
                "char_lyra": "determined",
                "char_julian": "shocked",
                "char_kaelen": "nervous",
                "char_isolde": "determined",
            },
            acceptable_moods={"char_marcus": {"restless", "confident", "irritated", "uneasy"}},
            expected_episode_id="ep_step13_observatory_return",
            oracle_delta=StepDelta(
                scene_id="scene_10_council_reconvene",
                chapter_id="ch_3",
                story_time="day_2_dawn",
                entities=[
                    EntityDelta(entity_id="char_elena", state={"location_id": "loc_council"}),
                    EntityDelta(entity_id="char_isolde", state={"location_id": "loc_council"}),
                    EntityDelta(entity_id="char_kaelen", state={"location_id": "loc_council"}),
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_step13_observatory_return",
                        predicate="room_entry",
                        summary="Elena, Isolde, and Kaelen returned to the Council Chamber carrying the decoded Brass Cipher Cylinder.",
                        participants={"char_elena": "actor", "char_isolde": "companion", "char_kaelen": "companion"},
                        witnesses=["char_elena", "char_isolde", "char_kaelen"],
                        location_id="loc_council",
                        salience=4.0,
                    )
                ],
            ),
            required_prose_cues=["Elena", "Isolde", "Kaelen", "Council Chamber"],
        )
    )

    # Step 14: Marcus and Julian return from Inner Courtyard into Council Chamber
    beats.append(
        ChunkBeatBlueprint(
            step=14,
            scene_id="scene_10_council_reconvene",
            chapter_id="ch_3",
            location_id="loc_council",
            story_time="day_2_dawn",
            beat_title="Summons from the Inner Courtyard",
            writing_directives="Marcus and Julian enter the Council Chamber (loc_council) from the Inner Courtyard.",
            extraction_hint="char_marcus and char_julian move to loc_council.",
            expected_room_occupants={
                "loc_council": {"char_elena", "char_isolde", "char_kaelen", "char_marcus", "char_julian"},
                "loc_vault": {"char_lyra"},
                "loc_balcony": set(),
                "loc_observatory": set(),
                "loc_courtyard": set(),
            },
            expected_moods={
                "char_elena": "furious",
                "char_marcus": "restless",
                "char_lyra": "determined",
                "char_julian": "shocked",
                "char_kaelen": "nervous",
                "char_isolde": "determined",
            },
            acceptable_moods={"char_marcus": {"restless", "confident", "irritated", "uneasy"}},
            expected_episode_id="ep_step14_courtyard_return",
            oracle_delta=StepDelta(
                scene_id="scene_10_council_reconvene",
                chapter_id="ch_3",
                story_time="day_2_dawn",
                entities=[
                    EntityDelta(entity_id="char_marcus", state={"location_id": "loc_council"}),
                    EntityDelta(entity_id="char_julian", state={"location_id": "loc_council"}),
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_step14_courtyard_return",
                        predicate="room_entry",
                        summary="Marcus and Julian returned from the Inner Courtyard into the Council Chamber.",
                        participants={"char_marcus": "actor", "char_julian": "companion"},
                        witnesses=["char_elena", "char_isolde", "char_kaelen", "char_marcus", "char_julian"],
                        location_id="loc_council",
                        salience=4.2,
                    )
                ],
            ),
            required_prose_cues=["Marcus", "Julian", "Council Chamber"],
        )
    )

    # Step 15: Julian tries to deceive Isolde about the cipher cylinder; Isolde rejects it
    beats.append(
        ChunkBeatBlueprint(
            step=15,
            scene_id="scene_10_council_reconvene",
            chapter_id="ch_3",
            location_id="loc_council",
            story_time="day_2_dawn",
            beat_title="Cross-Examination of the Royal Treasurer",
            writing_directives="In the Council Chamber, Isolde confronts Julian with the Brass Cipher Cylinder; Julian grows panicked.",
            extraction_hint="char_julian mood='panicked'; EdgeDelta char_isolde -> char_julian stance (register='ti', tone='commanding', trust=-0.7).",
            expected_room_occupants={
                "loc_council": {"char_elena", "char_isolde", "char_kaelen", "char_marcus", "char_julian"},
                "loc_vault": {"char_lyra"},
                "loc_balcony": set(),
                "loc_observatory": set(),
                "loc_courtyard": set(),
            },
            expected_moods={
                "char_elena": "furious",
                "char_marcus": "restless",
                "char_lyra": "determined",
                "char_julian": "panicked",
                "char_kaelen": "nervous",
                "char_isolde": "determined",
            },
            acceptable_moods={"char_marcus": {"restless", "confident", "irritated", "uneasy"}},
            expected_episode_id="ep_step15_tribunal_cross_exam",
            oracle_delta=StepDelta(
                scene_id="scene_10_council_reconvene",
                chapter_id="ch_3",
                story_time="day_2_dawn",
                entities=[
                    EntityDelta(entity_id="char_julian", state={"mood": "panicked"}, caused_by_episode_id="ep_step15_tribunal_cross_exam")
                ],
                edges=[
                    EdgeDelta(
                        source_id="char_isolde",
                        target_id="char_julian",
                        relation_type="stance",
                        state={"register": "ti", "tone": "commanding", "trust": -0.7},
                        caused_by_episode_id="ep_step15_tribunal_cross_exam",
                    )
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_step15_tribunal_cross_exam",
                        predicate="interrogation",
                        summary="Isolde interrogated Julian in the Council Chamber using the decoded Brass Cipher Cylinder.",
                        participants={"char_isolde": "actor", "char_julian": "target", "item_cipher_cylinder": "instrument"},
                        witnesses=["char_elena", "char_isolde", "char_kaelen", "char_marcus", "char_julian"],
                        location_id="loc_council",
                        salience=8.1,
                    )
                ],
            ),
            required_prose_cues=["Isolde", "Julian", "Brass Cipher Cylinder"],
        )
    )

    # Step 16: Lyra enters Council Chamber from Archive Vault (all 6 characters now in loc_council!) and shares Step 9 discovery
    beats.append(
        ChunkBeatBlueprint(
            step=16,
            scene_id="scene_11_grand_climax",
            chapter_id="ch_3",
            location_id="loc_council",
            story_time="day_2_dawn",
            beat_title="Spymaster's Ascent from the Archive Vault",
            writing_directives=(
                "Lyra enters the Council Chamber (loc_council) from the Archive Vault carrying the Obsidian Signet and informs Elena of ep_step9_vault_discovery."
            ),
            extraction_hint="char_lyra moves to loc_council; EpisodeInform(episode_id='ep_step9_vault_discovery', entity_id='char_elena', epistemic='told').",
            expected_room_occupants={
                "loc_council": {"char_elena", "char_isolde", "char_kaelen", "char_marcus", "char_julian", "char_lyra"},
                "loc_vault": set(),
                "loc_balcony": set(),
                "loc_observatory": set(),
                "loc_courtyard": set(),
            },
            expected_moods={
                "char_elena": "furious",
                "char_marcus": "restless",
                "char_lyra": "determined",
                "char_julian": "panicked",
                "char_kaelen": "nervous",
                "char_isolde": "determined",
            },
            acceptable_moods={"char_marcus": {"restless", "confident", "irritated", "uneasy"}},
            expected_episode_id="ep_step16_lyra_returns",
            oracle_delta=StepDelta(
                scene_id="scene_11_grand_climax",
                chapter_id="ch_3",
                story_time="day_2_dawn",
                entities=[EntityDelta(entity_id="char_lyra", state={"location_id": "loc_council"})],
                epistemic_updates=informs_to_updates([EpisodeInform(episode_id="ep_step9_vault_discovery", entity_id="char_elena", epistemic="told")]),
            ),
            required_prose_cues=["Lyra", "Council Chamber", "Obsidian Signet", "Elena"],
        )
    )

    # Step 17: Lyra unmasks her courier persona to Marcus and tells Marcus the truth about Step 2 confrontation (overturning Step 5 lie 12 steps later!)
    beats.append(
        ChunkBeatBlueprint(
            step=17,
            scene_id="scene_11_grand_climax",
            chapter_id="ch_3",
            location_id="loc_council",
            story_time="day_2_dawn",
            beat_title="Overturning the Twelve-Step Deception",
            writing_directives=(
                "Lyra informs Marcus of the full truth about Julian's theft in Step 2 (ep_step2_secret_confrontation). "
                "Marcus becomes indignant and barks at Julian: \"Kako se usuđuješ da obmanjuješ vojni savet dok držimo dokaze u rukama!\""
            ),
            extraction_hint=(
                "char_marcus mood='indignant'; EdgeDelta char_marcus -> char_julian stance (register='ti', tone='stern', trust=-0.8); "
                "EpisodeInform(episode_id='ep_step2_secret_confrontation', entity_id='char_marcus', epistemic='told')."
            ),
            expected_room_occupants={
                "loc_council": {"char_elena", "char_isolde", "char_kaelen", "char_marcus", "char_julian", "char_lyra"},
                "loc_vault": set(),
                "loc_balcony": set(),
                "loc_observatory": set(),
                "loc_courtyard": set(),
            },
            expected_moods={
                "char_elena": "furious",
                "char_marcus": "indignant",
                "char_lyra": "determined",
                "char_julian": "panicked",
                "char_kaelen": "nervous",
                "char_isolde": "determined",
            },
            optional_inform=[
                EpisodeInform(episode_id="ep_step3_artifact_handoff", entity_id="char_marcus", epistemic="told"),
                EpisodeInform(episode_id="ep_step9_vault_discovery", entity_id="char_marcus", epistemic="told"),
            ],
            oracle_delta=StepDelta(
                scene_id="scene_11_grand_climax",
                chapter_id="ch_3",
                story_time="day_2_dawn",
                entities=[
                    EntityDelta(
                        entity_id="char_marcus",
                        state={"mood": "indignant"},
                        caused_by_episode_id="ep_step2_secret_confrontation",
                    )
                ],
                edges=[
                    EdgeDelta(
                        source_id="char_marcus",
                        target_id="char_julian",
                        relation_type="stance",
                        state={"register": "ti", "tone": "stern", "trust": -0.8},
                        caused_by_episode_id="ep_step2_secret_confrontation",
                    )
                ],
                epistemic_updates=informs_to_updates([
                    EpisodeInform(episode_id="ep_step2_secret_confrontation", entity_id="char_marcus", epistemic="told"),
                ]),
            ),
            voice_metadata_by_speaker={"char_marcus": {"register": "ti", "tone": "stern"}},
            voice_quality_by_speaker={"char_marcus": 9.2},
            required_prose_cues=["Lyra", "Marcus", "Julian", "Kako se usuđuješ da obmanjuješ vojni savet dok držimo dokaze u rukama!"],
        )
    )

    # Step 18: Finale — Julian drinks memory draught wiping Step 4 flashback ('ep_step4_past_flashback') and becomes shocked/confused
    beats.append(
        ChunkBeatBlueprint(
            step=18,
            scene_id="scene_11_grand_climax",
            chapter_id="ch_3",
            location_id="loc_council",
            story_time="day_2_dawn",
            beat_title="The Alchemical Lethe Draught Finale",
            writing_directives=(
                "Cornered by all five peers in the Council Chamber, Julian drinks a memory-erasing draught that wipes his memory "
                "of the ten-years-ago winter siege pact (ep_step4_past_flashback), leaving him shocked and bewildered."
            ),
            extraction_hint=(
                "char_julian mood='shocked'; EpisodeInform(episode_id='ep_step4_past_flashback', entity_id='char_julian', epistemic='forgotten')."
            ),
            expected_room_occupants={
                "loc_council": {"char_elena", "char_isolde", "char_kaelen", "char_marcus", "char_julian", "char_lyra"},
                "loc_vault": set(),
                "loc_balcony": set(),
                "loc_observatory": set(),
                "loc_courtyard": set(),
            },
            expected_moods={
                "char_elena": "furious",
                "char_marcus": "indignant",
                "char_lyra": "determined",
                "char_julian": "shocked",
                "char_kaelen": "nervous",
                "char_isolde": "determined",
            },
            acceptable_moods={"char_julian": {"shocked", "confused", "calm", "bewildered", "dazed", "panicked"}},
            optional_inform=[
                EpisodeInform(episode_id="ep_step11_astral_flashback", entity_id="char_julian", epistemic="forgotten"),
                EpisodeInform(episode_id="ep_step2_secret_confrontation", entity_id="char_julian", epistemic="forgotten"),
            ],
            oracle_delta=StepDelta(
                scene_id="scene_11_grand_climax",
                chapter_id="ch_3",
                story_time="day_2_dawn",
                entities=[EntityDelta(entity_id="char_julian", state={"mood": "shocked"})],
                epistemic_updates=informs_to_updates([EpisodeInform(episode_id="ep_step4_past_flashback", entity_id="char_julian", epistemic="forgotten")]),
            ),
            required_prose_cues=["Julian", "Elena", "Marcus", "Council Chamber"],
        )
    )

    return LongStoryBlueprint(
        story_slug="aethelgard_chronicle_12k",
        title="The Aethelgard Chronicle (18-Chunk Multi-Chapter 12K Marathon)",
        genre="Epic Political & Arcane Conspiracy Marathon",
        description="An 18-chunk (~9,000-12,000 token) 3-chapter narrative benchmark testing long-horizon epistemic recall, chapter consolidation, and timeline branching.",
        target_total_tokens=9000,
        target_chunk_tokens=500,
        target_chunk_words=(320, 460),
        params=params,
        beats=beats,
        key_episode_ids={
            "opening": "ep_step1_opening_briefing",
            "confrontation": "ep_step2_secret_confrontation",
            "handoff": "ep_step3_artifact_handoff",
            "flashback": "ep_step4_past_flashback",
            "unmask": "ep_step5_disguise_unmasked",
            "vault_discovery": "ep_step9_vault_discovery",
            "second_flashback": "ep_step11_astral_flashback",
        },
        consolidation_step=7,
        branch_fork_step=12,
    )

