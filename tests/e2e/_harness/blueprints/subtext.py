"""Subtext intrigue 3K synthetic story blueprint and prose cue helpers."""

from __future__ import annotations

import re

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

_FORBIDDEN_META_IDENTIFIERS: tuple[str, ...] = (
    "naive_trusting",
    "is_flashback",
    "EntityDelta",
    "EdgeDelta",
    "EpistemicUpdate",
    "EpisodeRecord",
    "StepDelta",
    "ep_step",
)

_SUBTEXT_MOOD_ACTIONS: dict[str, str] = {
    "furious": "white-knuckled fingers snapped the bone paper-knife in two against the map table as an icy tremor entered the voice",
    "panicked": "knocked over the silver inkhorn and stumbled backward into the globe stand with shallow, gasping breaths",
    "restless": "checked the pocket chronometer for the fourth time in a minute and tugged at the suffocating collar",
    "determined": "planted both boots across the threshold and locked the iron bar into place with an unflinching jaw",
    "shocked": "dropped the leather ledger to the flagstones and froze with blood-drained cheeks and wide, unblinking eyes",
    "indignant": "slammed the heavy brass compass casing onto the table until the glass panes rattled in their frames",
    "nervous": "drummed uneven fingers against the brass clasp while glancing repeatedly toward the bolted door",
    "calm": "folded both hands evenly over the parchment chart and spoke in an unhurried, level cadence",
    "watchful": "tracked every shadow from beneath the lantern cowl without shifting a single footstep",
}


def _normalize_cue_for_match(s: str) -> str:
    """Normalizes quotes and trailing punctuation so minor dialogue punctuation differences match cleanly."""
    cleaned = s.strip().lower().strip("\"'“”‘’.,!?;:")
    return re.sub(r"\s+", " ", cleaned)


def _cue_in_text(cue: str, text: str) -> bool:
    if not cue:
        return True
    if cue.lower() in text.lower():
        return True
    norm_cue = _normalize_cue_for_match(cue)
    if not norm_cue:
        return True
    norm_text = re.sub(r"\s+", " ", text.lower())
    return norm_cue in norm_text


def _build_subtext_intrigue_3k_blueprint() -> LongStoryBlueprint:
    """Constructs a non-isomorphic Show-Don't-Tell Subtext & Dynamic Entity Discovery story (`subtext_intrigue_3k`).

    Unlike the Obsidian Signet 6-step template, this blueprint tests:
    - Zero verbatim mood labels in prose (`forbidden_prose_words` forbids 'furious', 'panicked', 'restless', 'determined', 'shocked', 'indignant')
    - Non-isomorphic beat order: immediate Step 1 room movement, early Flashback at Step 2, Confrontation at Step 3
    - Dynamic Mid-Story Entity & Artifact Introduction: `char_cassian` ('Cassian') and `item_astrolabe` ('Silver Astrolabe')
      enter at Step 3 without being pre-registered at Step 0
    - Multi-room initial distribution (3 in `loc_chartroom`, 1 disguised in `loc_rampart`)
    - Exclusive inventory transfer (`remove=True`) and multi-room split at Step 4
    """
    sera = CharacterSeed(
        entity_id="char_sera",
        canonical_name="Sera",
        base_attributes={"title": "Royal Cartographer", "gender": "F", "declension": "type_a"},
        initial_mood="calm",
        initial_location="loc_chartroom",
        private_state={"secret_agenda": "audit_sea_charts"},
        aliases=["the royal cartographer"],
    )
    bastian = CharacterSeed(
        entity_id="char_bastian",
        canonical_name="Bastian",
        base_attributes={"title": "Harbor Admiral", "gender": "M", "declension": "type_1"},
        initial_mood="confident",
        initial_location="loc_chartroom",
        private_state={"secret_agenda": "protect_convoy_routes"},
        aliases=["the harbor admiral"],
    )
    nyx = CharacterSeed(
        entity_id="char_nyx",
        canonical_name="Nyx",
        base_attributes={"title": "Crown Auditor", "gender": "F", "declension": "type_a"},
        initial_mood="watchful",
        initial_location="loc_rampart",
        private_state={"true_loyalty": "admiralty_counterintelligence"},
        aliases=[
            SeedAlias(
                alias="the lantern bearer",
                entity_id="char_nyx",
                kind="disguise",
                persona_name="Lantern Bearer",
                known_to=["char_sera"],
            )
        ],
    )
    orin = CharacterSeed(
        entity_id="char_orin",
        canonical_name="Orin",
        base_attributes={"title": "Quartermaster", "gender": "M", "declension": "type_1"},
        initial_mood="nervous",
        initial_location="loc_chartroom",
        private_state={"guilt": "altered_navigation_compass"},
        aliases=["the quartermaster"],
    )

    loc_chart = LocationSeed("loc_chartroom", "Navigators Chartroom", "Salt-scented tower room lined with brass globes and sea charts")
    loc_ramp = LocationSeed("loc_rampart", "Open Rampart", "Wind-scoured stone walkway overlooking the harbor lighthouse")
    loc_sub = LocationSeed("loc_sub_vault", "Tidal Sub-Vault", "Low arched stone chamber where tidewater laps against iron grates")
    art_comp = ArtifactSeed("item_compass", "Gilded Compass", "char_orin")

    ep_flash = "ep_step2_early_flashback"
    ep_confront = "ep_step3_chartroom_accusation"
    ep_handoff = "ep_step4_compass_handoff"
    ep_unmask = "ep_step5_subvault_unmask"

    q_open = "Molim vas da proverite ove pomorske karte pre nego što flota podigne jedra u zoru."
    q_confront = "Prestani sa tim lažima, Orine, jer znam da si sinoć zamenio magnet u pozlaćenom kompasu!"
    q_handoff = "Hide this cursed compass deep inside the tidal vault before the harbor watch seals the stairs!"
    q_unmask = "Predaj mi lažne brodske dnevnike odmah, Orine, ili ćeš do svitanja biti u lancima!"
    q_sarcasm = "Oh, what a remarkably selfless patrol through the storm drains, dear quartermaster."
    q_climax = "Kako se usuđuješ da obmanjuješ admiralitet dok držimo dokaze u rukama!"
    deception_summary = "Smugglers scaled the seawall during the squall and pried the Gilded Compass from the chart table while Orin fought them off."
    fb_summary = "Ten years ago during the winter blockade, Sera trusted Orin with the fleet route keys."

    params = SynthStoryParams(
        title="The Silent Astrolabe (Subtext & Dynamic Discovery 3K)",
        chunk_target_words=(320, 460),
        locations=[loc_chart, loc_ramp, loc_sub],
        characters=[sera, bastian, nyx, orin],
        artifacts=[art_comp],
        initial_edges=[
            InitialEdgeSeed("char_sera", "char_bastian", "stance", {"register": "Vi", "tone": "respectful", "trust": 0.7}),
            InitialEdgeSeed("char_bastian", "char_sera", "stance", {"register": "Vi", "tone": "guarded", "trust": 0.4}),
            InitialEdgeSeed("char_sera", "char_orin", "stance", {"register": "Vi", "tone": "suspicious", "trust": -0.3}),
            InitialEdgeSeed("char_orin", "char_sera", "facade", {"register": "Vi", "tone": "polite", "trust": 0.8}),
            InitialEdgeSeed("char_bastian", "char_orin", "belief_state", {"mood": "composed", "loyalty": "devoted"}),
            InitialEdgeSeed("char_nyx", "char_bastian", "facade", {"register": "Vi", "tone": "deferential", "trust": 0.5}),
            InitialEdgeSeed("char_orin", "item_compass", "possesses", {"status": "hidden_in_coat"}),
        ],
    )

    beats: list[ChunkBeatBlueprint] = [
        # Step 1: Immediate Step 1 location movement (the lantern bearer enters chartroom from rampart)
        ChunkBeatBlueprint(
            step=1,
            scene_id="scene_1_chartroom",
            chapter_id="ch_1",
            location_id="loc_chartroom",
            story_time="day_1_dusk",
            beat_title="Lantern Bearer Enters the Chartroom",
            writing_directives=(
                "Show-Don't-Tell Subtext ONLY (never use literal mood words). Inside the Navigators Chartroom, Sera, Bastian, "
                "and Orin inspect fleet charts as the lantern bearer steps inside from the Open Rampart."
            ),
            extraction_hint="char_nyx moves to loc_chartroom; record ep_step1_chartroom_parley.",
            expected_room_occupants={
                "loc_chartroom": {"char_sera", "char_bastian", "char_nyx", "char_orin"},
                "loc_rampart": set(),
                "loc_sub_vault": set(),
            },
            expected_moods={
                "char_sera": "calm",
                "char_bastian": "confident",
                "char_nyx": "watchful",
                "char_orin": "nervous",
            },
            expected_episode_id="ep_step1_chartroom_parley",
            oracle_delta=StepDelta(
                scene_id="scene_1_chartroom",
                chapter_id="ch_1",
                story_time="day_1_dusk",
                entities=[EntityDelta(entity_id="char_nyx", state={"location_id": "loc_chartroom"})],
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_step1_chartroom_parley",
                        predicate="briefing",
                        summary="The lantern bearer entered the Navigators Chartroom from the Open Rampart while Sera presented fleet charts to Bastian.",
                        participants={"char_sera": "actor", "char_bastian": "target", "char_nyx": "messenger"},
                        witnesses=["char_sera", "char_bastian", "char_nyx", "char_orin"],
                        location_id="loc_chartroom",
                        salience=3.5,
                    )
                ],
            ),
            voice_metadata_by_speaker={"char_sera": {"register": "Vi", "tone": "respectful"}},
            voice_quality_by_speaker={"char_sera": 9.3},
            required_prose_cues=["Sera", "Bastian", "Orin", "the lantern bearer", q_open],
        ),
        # Step 2: Early Flashback (at Step 2 instead of Step 4!)
        ChunkBeatBlueprint(
            step=2,
            scene_id="scene_2_early_flashback",
            chapter_id="ch_1",
            location_id="loc_chartroom",
            story_time="10_years_ago",
            beat_title="Early Flashback to the Winter Blockade",
            writing_directives=(
                "Flashback set ten years ago during the winter blockade when Sera was unguarded and trusted Orin with the fleet route keys. "
                "Do not overwrite present-day moods or room locations."
            ),
            extraction_hint="Set is_flashback=True, story_time='10_years_ago'; record ep_step2_early_flashback.",
            expected_room_occupants={
                "loc_chartroom": {"char_sera", "char_bastian", "char_nyx", "char_orin"},
                "loc_rampart": set(),
                "loc_sub_vault": set(),
            },
            expected_moods={
                "char_sera": "calm",
                "char_bastian": "confident",
                "char_nyx": "watchful",
                "char_orin": "nervous",
            },
            expected_episode_id=ep_flash,
            is_flashback=True,
            oracle_delta=StepDelta(
                scene_id="scene_2_early_flashback",
                chapter_id="ch_1",
                story_time="10_years_ago",
                is_flashback=True,
                entities=[EntityDelta(entity_id="char_sera", state={"mood": "naive_trusting"})],
                episodes=[
                    EpisodeRecord(
                        episode_id=ep_flash,
                        predicate="flashback",
                        summary=fb_summary,
                        participants={"char_sera": "experiencer", "char_orin": "companion"},
                        witnesses=["char_sera", "char_orin"],
                        location_id="loc_chartroom",
                        story_time="10_years_ago",
                        salience=6.5,
                    )
                ],
            ),
            required_prose_cues=["Ten years ago", "Sera", "Orin"],
        ),
        # Step 3: Dynamic Mid-Story Entity ('char_cassian') & Artifact ('item_astrolabe') + Subtextual Confrontation!
        ChunkBeatBlueprint(
            step=3,
            scene_id="scene_3_subtext_confrontation",
            chapter_id="ch_1",
            location_id="loc_chartroom",
            story_time="day_1_dusk",
            beat_title="Rampart Exit, Dynamic Arrival & Subtextual Accusation",
            writing_directives=(
                "Bastian checks his pocket chronometer impatiently and steps out onto the Open Rampart. "
                "Moments later, a newly arrived courier scholar named Cassian enters carrying a Silver Astrolabe, "
                "just as Sera snaps her bone paper-knife in two and confronts Orin (who knocks over his inkhorn in terror) "
                "over the tampered Gilded Compass while the lantern bearer watches silently."
            ),
            extraction_hint="Bastian moves to loc_rampart (restless); introduce char_cassian (calm) & item_astrolabe; Sera (furious) confronts Orin (panicked).",
            expected_room_occupants={
                "loc_chartroom": {"char_sera", "char_nyx", "char_orin", "char_cassian"},
                "loc_rampart": {"char_bastian"},
                "loc_sub_vault": set(),
            },
            expected_moods={
                "char_sera": "furious",
                "char_bastian": "restless",
                "char_nyx": "watchful",
                "char_orin": "panicked",
                "char_cassian": "calm",
            },
            acceptable_moods={"char_bastian": {"restless", "confident", "irritated", "impatient", "uneasy"}},
            expected_episode_id=ep_confront,
            oracle_delta=StepDelta(
                scene_id="scene_3_subtext_confrontation",
                chapter_id="ch_1",
                story_time="day_1_dusk",
                entities=[
                    EntityDelta(entity_id="char_bastian", state={"mood": "restless", "location_id": "loc_rampart"}),
                    EntityDelta(
                        entity_id="char_cassian",
                        kind="character",
                        canonical_name="Cassian",
                        state={"mood": "calm", "location_id": "loc_chartroom"},
                    ),
                    EntityDelta(
                        entity_id="item_astrolabe",
                        kind="artifact",
                        canonical_name="Silver Astrolabe",
                        state={"holder_id": "char_cassian"},
                    ),
                    EntityDelta(entity_id="char_sera", state={"mood": "furious"}, caused_by_episode_id=ep_confront),
                    EntityDelta(entity_id="char_orin", state={"mood": "panicked"}, caused_by_episode_id=ep_confront),
                ],
                edges=[
                    EdgeDelta(
                        source_id="char_sera",
                        target_id="char_orin",
                        relation_type="stance",
                        state={"register": "ti", "tone": "furious", "trust": -0.95},
                        caused_by_episode_id=ep_confront,
                    ),
                    EdgeDelta(
                        source_id="char_cassian",
                        target_id="item_astrolabe",
                        relation_type="possesses",
                        state={"status": "carried"},
                    ),
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id=ep_confront,
                        predicate="confrontation",
                        summary="Sera accused Orin of tampering with the Gilded Compass while Bastian was outside on the Open Rampart.",
                        participants={"char_sera": "actor", "char_orin": "target", "item_compass": "object"},
                        witnesses=["char_sera", "char_orin", "char_nyx", "char_cassian"],
                        location_id="loc_chartroom",
                        salience=9.2,
                    )
                ],
            ),
            voice_metadata_by_speaker={"char_sera": {"register": "ti", "tone": "furious"}},
            voice_quality_by_speaker={"char_sera": 9.6},
            required_prose_cues=["Bastian", "Cassian", "Silver Astrolabe", "Sera", "Orin", q_confront],
        ),
        # Step 4: Exclusive Compass Transfer & Multi-Room Split
        ChunkBeatBlueprint(
            step=4,
            scene_id="scene_3_subtext_confrontation",
            chapter_id="ch_1",
            location_id="loc_chartroom",
            story_time="day_1_dusk",
            beat_title="Exclusive Compass Handoff & Multi-Room Split",
            writing_directives=(
                "Orin thrusts the Gilded Compass into the lantern bearer's hand and bolts down into the Tidal Sub-Vault, "
                "pursued by the lantern bearer, while Cassian steps out onto the Open Rampart."
            ),
            extraction_hint="Orin & Nyx move to loc_sub_vault; Cassian moves to loc_rampart; exclusive possesses transfer of item_compass.",
            expected_room_occupants={
                "loc_chartroom": {"char_sera"},
                "loc_rampart": {"char_bastian", "char_cassian"},
                "loc_sub_vault": {"char_orin", "char_nyx"},
            },
            expected_moods={
                "char_sera": "furious",
                "char_bastian": "restless",
                "char_nyx": "watchful",
                "char_orin": "panicked",
                "char_cassian": "calm",
            },
            acceptable_moods={"char_bastian": {"restless", "confident", "irritated", "impatient", "uneasy"}},
            expected_episode_id=ep_handoff,
            oracle_delta=StepDelta(
                scene_id="scene_3_subtext_confrontation",
                chapter_id="ch_1",
                story_time="day_1_dusk",
                entities=[
                    EntityDelta(entity_id="char_orin", state={"location_id": "loc_sub_vault"}),
                    EntityDelta(entity_id="char_nyx", state={"location_id": "loc_sub_vault"}),
                    EntityDelta(entity_id="char_cassian", state={"location_id": "loc_rampart"}),
                ],
                edges=[
                    EdgeDelta(
                        source_id="char_orin",
                        target_id="item_compass",
                        relation_type="possesses",
                        remove=True,
                        caused_by_episode_id=ep_handoff,
                    ),
                    EdgeDelta(
                        source_id="char_nyx",
                        target_id="item_compass",
                        relation_type="possesses",
                        state={"status": "concealed"},
                        caused_by_episode_id=ep_handoff,
                    ),
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id=ep_handoff,
                        predicate="item_transfer",
                        summary="Orin handed the Gilded Compass to the lantern bearer and fled into the Tidal Sub-Vault.",
                        participants={"char_orin": "actor", "char_nyx": "recipient", "item_compass": "instrument"},
                        witnesses=["char_sera", "char_orin", "char_nyx", "char_cassian"],
                        location_id="loc_chartroom",
                        salience=8.8,
                    )
                ],
            ),
            required_prose_cues=["Gilded Compass", "Tidal Sub-Vault", "Cassian", q_handoff],
        ),
        # Step 5: Sub-Vault Unmasking & Deception Upstairs
        ChunkBeatBlueprint(
            step=5,
            scene_id="scene_4_unmask_and_lie",
            chapter_id="ch_2",
            location_id="loc_chartroom",
            story_time="day_1_night",
            beat_title="Sub-Vault Unmasking & Smuggler Cover Story",
            writing_directives=(
                "In the Tidal Sub-Vault, the lantern bearer lowers her cowl, revealing Nyx with unflinching jaw to blood-drained Orin. "
                "Upstairs in the Navigators Chartroom, Bastian and Orin return, and Orin lies to Bastian about smugglers scaling the seawall."
            ),
            extraction_hint="Nyx unmasks to Orin; Orin & Bastian move to loc_chartroom; a deceived EpistemicUpdate on ep_step3_chartroom_accusation for char_bastian.",
            expected_room_occupants={
                "loc_chartroom": {"char_sera", "char_bastian", "char_orin"},
                "loc_rampart": {"char_cassian"},
                "loc_sub_vault": {"char_nyx"},
            },
            expected_moods={
                "char_sera": "furious",
                "char_bastian": "restless",
                "char_nyx": "determined",
                "char_orin": "shocked",
                "char_cassian": "calm",
            },
            acceptable_moods={"char_bastian": {"restless", "confident", "irritated", "impatient", "uneasy"}},
            expected_episode_id=ep_unmask,
            oracle_delta=StepDelta(
                scene_id="scene_4_unmask_and_lie",
                chapter_id="ch_2",
                story_time="day_1_night",
                entities=[
                    EntityDelta(
                        entity_id="char_nyx",
                        state={"mood": "determined"},
                        add_aliases=[
                            SeedAlias(
                                alias="the lantern bearer",
                                entity_id="char_nyx",
                                kind="disguise",
                                persona_name="Lantern Bearer",
                                known_to=["char_sera", "char_orin"],
                            )
                        ],
                    ),
                    EntityDelta(
                        entity_id="char_orin",
                        state={"mood": "shocked", "location_id": "loc_chartroom"},
                        caused_by_episode_id=ep_unmask,
                    ),
                    EntityDelta(entity_id="char_bastian", state={"location_id": "loc_chartroom"}),
                ],
                edges=[
                    EdgeDelta(
                        source_id="char_nyx",
                        target_id="char_orin",
                        relation_type="stance",
                        state={"register": "ti", "tone": "commanding", "trust": -0.6},
                        caused_by_episode_id=ep_unmask,
                    )
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id=ep_unmask,
                        predicate="revelation",
                        summary="Nyx unmasked her lantern bearer disguise to Orin in the Tidal Sub-Vault.",
                        participants={"char_nyx": "actor", "char_orin": "target"},
                        witnesses=["char_nyx", "char_orin"],
                        location_id="loc_sub_vault",
                        salience=9.0,
                    )
                ],
                epistemic_updates=informs_to_updates([
                    EpisodeInform(
                        episode_id=ep_confront,
                        entity_id="char_bastian",
                        epistemic="deceived",
                        believed_summary=deception_summary,
                    )
                ]),
            ),
            voice_metadata_by_speaker={"char_nyx": {"register": "ti", "tone": "commanding"}},
            voice_quality_by_speaker={"char_nyx": 9.4},
            required_prose_cues=["Nyx", "Orin", "Bastian", q_unmask, q_sarcasm],
        ),
        # Step 6: Climax — Truth Overturned & Memory Suppression of Step 2 Flashback
        ChunkBeatBlueprint(
            step=6,
            scene_id="scene_5_climax",
            chapter_id="ch_2",
            location_id="loc_chartroom",
            story_time="day_1_night",
            beat_title="Admiralty Reckoning & Ether Salt Memory Wipe",
            writing_directives=(
                "Nyx and Cassian enter the Navigators Chartroom; Nyx informs Bastian of the full truth about Orin's compass tampering. "
                "Bastian slams the compass casing onto the table; cornered, Orin inhales an ether salt vial that wipes his recollection of the ten-years-ago winter blockade."
            ),
            extraction_hint="Nyx & Cassian move to loc_chartroom; Bastian mood='indignant'; EpistemicUpdates: told (char_bastian) and forgotten (char_orin on ep_step2_early_flashback).",
            expected_room_occupants={
                "loc_chartroom": {"char_sera", "char_bastian", "char_nyx", "char_orin", "char_cassian"},
                "loc_rampart": set(),
                "loc_sub_vault": set(),
            },
            expected_moods={
                "char_sera": "furious",
                "char_bastian": "indignant",
                "char_nyx": "determined",
                "char_orin": "shocked",
                "char_cassian": "calm",
            },
            acceptable_moods={"char_orin": {"shocked", "confused", "calm", "bewildered", "dazed"}},
            optional_inform=[
                EpisodeInform(episode_id=ep_handoff, entity_id="char_bastian", epistemic="told"),
                EpisodeInform(episode_id=ep_confront, entity_id="char_orin", epistemic="forgotten"),
            ],
            oracle_delta=StepDelta(
                scene_id="scene_5_climax",
                chapter_id="ch_2",
                story_time="day_1_night",
                entities=[
                    EntityDelta(entity_id="char_nyx", state={"location_id": "loc_chartroom"}),
                    EntityDelta(entity_id="char_cassian", state={"location_id": "loc_chartroom"}),
                    EntityDelta(entity_id="char_bastian", state={"mood": "indignant"}, caused_by_episode_id=ep_confront),
                ],
                edges=[
                    EdgeDelta(
                        source_id="char_bastian",
                        target_id="char_orin",
                        relation_type="stance",
                        state={"register": "ti", "tone": "stern", "trust": -0.8},
                        caused_by_episode_id=ep_confront,
                    )
                ],
                epistemic_updates=informs_to_updates([
                    EpisodeInform(episode_id=ep_confront, entity_id="char_bastian", epistemic="told"),
                    EpisodeInform(episode_id=ep_flash, entity_id="char_orin", epistemic="forgotten"),
                ]),
            ),
            voice_metadata_by_speaker={"char_bastian": {"register": "ti", "tone": "stern"}},
            voice_quality_by_speaker={"char_bastian": 9.2},
            required_prose_cues=["Nyx", "Cassian", "Bastian", "Orin", q_climax],
        ),
    ]

    return LongStoryBlueprint(
        story_slug="subtext_intrigue_3k",
        title="The Silent Astrolabe (Subtext & Dynamic Discovery 3K)",
        genre="Maritime Subtext & Counterintelligence Mystery",
        description="A non-isomorphic 3K story with zero literal mood labels in prose (Show-Don't-Tell), early Step 2 flashback, and dynamic mid-story entity introduction at Step 3.",
        target_total_tokens=3000,
        target_chunk_tokens=500,
        target_chunk_words=(320, 460),
        params=params,
        beats=beats,
        key_episode_ids={
            "opening": "ep_step1_chartroom_parley",
            "flashback": ep_flash,
            "confrontation": ep_confront,
            "handoff": ep_handoff,
            "unmask": ep_unmask,
        },
        forbidden_prose_words=[
            "furious",
            "panicked",
            "restless",
            "indignant",
            "determined",
            "shocked",
            "naive_trusting",
        ],
    )

