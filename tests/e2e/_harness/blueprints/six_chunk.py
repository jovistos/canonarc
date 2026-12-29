"""6-chunk (~3K token) synthetic story family blueprints."""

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


def _build_six_chunk_family_blueprint(
    *,
    story_slug: str,
    title: str,
    genre: str,
    description: str,
    protagonist: CharacterSeed,
    commander: CharacterSeed,
    spy: CharacterSeed,
    disguise_alias: str,
    disguise_persona: str,
    culprit: CharacterSeed,
    culprit_alias: str,
    loc_main: LocationSeed,
    loc_secret: LocationSeed,
    loc_out: LocationSeed,
    artifact: ArtifactSeed,
    protagonist_open_quote: str,
    spy_open_quote: str,
    protagonist_confront_quote: str,
    culprit_handoff_quote: str,
    spy_unmask_quote: str,
    protagonist_sarcasm_quote: str,
    commander_climax_quote: str,
    deception_believed_summary: str,
    flashback_summary: str,
) -> LongStoryBlueprint:
    """Constructs a 6-chunk x ~500-token (~3,000-token) blueprint covering all Tiers 1-6."""
    c_prot = protagonist.entity_id
    c_cmd = commander.entity_id
    c_spy = spy.entity_id
    c_culp = culprit.entity_id
    l_main = loc_main.entity_id
    l_sec = loc_secret.entity_id
    l_out = loc_out.entity_id
    art_id = artifact.entity_id

    ep_confront = "ep_step2_secret_confrontation"
    ep_handoff = "ep_step3_artifact_handoff"
    ep_flashback = "ep_step4_past_flashback"
    ep_unmask = "ep_step5_disguise_unmasked"

    params = SynthStoryParams(
        title=title,
        chunk_target_words=(320, 460),
        locations=[loc_main, loc_secret, loc_out],
        characters=[protagonist, commander, spy, culprit],
        artifacts=[artifact],
        initial_edges=[
            InitialEdgeSeed(c_prot, c_cmd, "stance", {"register": "Vi", "tone": "respectful", "trust": 0.7}),
            InitialEdgeSeed(c_cmd, c_prot, "stance", {"register": "Vi", "tone": "guarded", "trust": 0.4}),
            InitialEdgeSeed(c_prot, c_culp, "kinship", {"relation": "associate"}),
            InitialEdgeSeed(c_prot, c_culp, "stance", {"register": "Vi", "tone": "suspicious", "trust": -0.3}),
            InitialEdgeSeed(c_culp, c_prot, "stance", {"register": "Vi", "tone": "fearful", "trust": -0.5}),
            InitialEdgeSeed(c_culp, c_prot, "facade", {"register": "Vi", "tone": "polite", "trust": 0.8}),
            InitialEdgeSeed(c_cmd, c_culp, "belief_state", {"mood": "composed", "loyalty": "devoted"}),
            InitialEdgeSeed(c_spy, c_cmd, "facade", {"register": "Vi", "tone": "deferential", "trust": 0.5}),
            InitialEdgeSeed(c_culp, art_id, "possesses", {"status": "hidden"}),
        ],
    )

    beats: list[ChunkBeatBlueprint] = [
        # CHUNK 1 (~500 tokens): Opening assembly + Disguise delivery
        ChunkBeatBlueprint(
            step=1,
            scene_id="scene_1_assembly",
            chapter_id="ch_1",
            location_id=l_main,
            story_time="day_1_dusk",
            beat_title="Assembly & Disguised Courier Briefing",
            writing_directives=(
                f"Setting: {loc_main.canonical_name} ({l_main}). All 4 characters ({protagonist.canonical_name}, "
                f"{commander.canonical_name}, {culprit.canonical_name}, and {spy.canonical_name} referred to ONLY by "
                f"her disguise '{disguise_alias}') are present in {loc_main.canonical_name}. "
                f"Write 3 to 4 rich, atmospheric paragraphs (~360-420 words, ~500 tokens) detailing the high-stakes "
                f"inspection of records and rising tension. Include these exact dialogue lines naturally in the prose:\n"
                f"1) {protagonist.canonical_name} addressing {commander.canonical_name}: \"{protagonist_open_quote}\"\n"
                f"2) {disguise_alias} bowing and speaking to {commander.canonical_name}: \"{spy_open_quote}\"\n"
                f"3) {culprit.canonical_name} murmuring a brief two-word filler reply: \"Yes, indeed.\"\n"
                f"Do NOT change any character's location or mood in Chunk 1."
            ),
            extraction_hint=(
                f"In Chunk 1, all 4 characters remain in {l_main} with their initial moods. "
                f"Record an EpisodeRecord (e.g. episode_id='ep_step1_opening_briefing', predicate='briefing', "
                f"location_id='{l_main}', participants={{'{c_prot}': 'actor', '{c_cmd}': 'target', '{c_spy}': 'messenger'}}, "
                f"witnesses=['{c_prot}', '{c_cmd}', '{c_spy}', '{c_culp}'], salience=3.2). "
                f"Do NOT emit mood or location changes in entities."
            ),
            expected_room_occupants={
                l_main: {c_prot, c_cmd, c_spy, c_culp},
                l_sec: set(),
                l_out: set(),
            },
            expected_moods={
                c_prot: protagonist.initial_mood,
                c_cmd: commander.initial_mood,
                c_spy: spy.initial_mood,
                c_culp: culprit.initial_mood,
            },
            expected_episode_id="ep_step1_opening_briefing",
            oracle_delta=StepDelta(
                scene_id="scene_1_assembly",
                chapter_id="ch_1",
                story_time="day_1_dusk",
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_step1_opening_briefing",
                        predicate="briefing",
                        summary=f"{protagonist.canonical_name} and {disguise_alias} briefed {commander.canonical_name} in {loc_main.canonical_name}.",
                        participants={c_prot: "actor", c_cmd: "target", c_spy: "messenger"},
                        witnesses=[c_prot, c_cmd, c_spy, c_culp],
                        location_id=l_main,
                        salience=3.2,
                    )
                ],
            ),
            voice_metadata_by_speaker={
                c_prot: {"register": "Vi", "tone": "respectful"},
                c_spy: {"register": "Vi", "tone": "deferential", "persona": disguise_persona},
            },
            voice_quality_by_speaker={c_prot: 9.3, c_spy: 9.1},
        ),
        # CHUNK 2 (~500 tokens): Commander exits to outdoor area; Protagonist confronts Culprit over stolen artifact
        ChunkBeatBlueprint(
            step=2,
            scene_id="scene_1_assembly",
            chapter_id="ch_1",
            location_id=l_main,
            story_time="day_1_dusk",
            beat_title="Balcony Departure & Secret Confrontation",
            writing_directives=(
                f"Write 3 to 4 detailed paragraphs (~360-420 words, ~500 tokens). "
                f"First, {commander.canonical_name} grows 'restless' from the stifling atmosphere and steps out of "
                f"{loc_main.canonical_name} onto the {loc_out.canonical_name} ({l_out}), closing the heavy doors behind him. "
                f"As soon as {commander.canonical_name} is outside and out of earshot, {protagonist.canonical_name} turns "
                f"'furious' and confronts {culprit.canonical_name} (who becomes 'panicked') over stealing the {artifact.canonical_name}. "
                f"Include {protagonist.canonical_name}'s exact furious quote to {culprit.canonical_name}: \"{protagonist_confront_quote}\" "
                f"Note that {disguise_alias} remains silently in the shadows of {loc_main.canonical_name} witnessing the confrontation."
            ),
            extraction_hint=(
                f"REQUIRED extractions for Chunk 2:\n"
                f"1) EntityDelta for '{c_cmd}': state={{'mood': 'restless', 'location_id': '{l_out}'}}\n"
                f"2) EntityDelta for '{c_prot}': state={{'mood': 'furious'}}, caused_by_episode_id='{ep_confront}'\n"
                f"3) EntityDelta for '{c_culp}': state={{'mood': 'panicked'}}, caused_by_episode_id='{ep_confront}'\n"
                f"4) EdgeDelta: source_id='{c_prot}', target_id='{c_culp}', relation_type='stance', "
                f"state={{'register': 'ti', 'tone': 'furious', 'trust': -0.95}}, caused_by_episode_id='{ep_confront}'\n"
                f"5) EpisodeRecord with EXACT episode_id='{ep_confront}', predicate='confrontation', "
                f"summary='{protagonist.canonical_name} accused {culprit.canonical_name} of stealing the {artifact.canonical_name}.', "
                f"participants={{'{c_prot}': 'actor', '{c_culp}': 'target', '{art_id}': 'object'}}, "
                f"witnesses=['{c_prot}', '{c_culp}', '{c_spy}'] (MUST NOT include '{c_cmd}' since he is at '{l_out}'!), "
                f"location_id='{l_main}', salience=9.2."
            ),
            expected_room_occupants={
                l_main: {c_prot, c_spy, c_culp},
                l_sec: set(),
                l_out: {c_cmd},
            },
            expected_moods={
                c_prot: "furious",
                c_cmd: "restless",
                c_spy: spy.initial_mood,
                c_culp: "panicked",
            },
            acceptable_moods={
                c_cmd: {"restless", "confident", "irritated", "impatient", "uneasy"},
            },
            required_prose_cues=[commander.canonical_name, protagonist.canonical_name, culprit.canonical_name, protagonist_confront_quote],
            expected_episode_id=ep_confront,
            oracle_delta=StepDelta(
                scene_id="scene_1_assembly",
                chapter_id="ch_1",
                story_time="day_1_dusk",
                entities=[
                    EntityDelta(entity_id=c_cmd, state={"mood": "restless", "location_id": l_out}),
                    EntityDelta(
                        entity_id=c_prot,
                        state={"mood": "furious"},
                        caused_by_episode_id=ep_confront,
                    ),
                    EntityDelta(
                        entity_id=c_culp,
                        state={"mood": "panicked"},
                        caused_by_episode_id=ep_confront,
                    ),
                ],
                edges=[
                    EdgeDelta(
                        source_id=c_prot,
                        target_id=c_culp,
                        relation_type="stance",
                        state={"register": "ti", "tone": "furious", "trust": -0.95},
                        caused_by_episode_id=ep_confront,
                    )
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id=ep_confront,
                        predicate="confrontation",
                        summary=f"{protagonist.canonical_name} accused {culprit.canonical_name} of stealing the {artifact.canonical_name}.",
                        participants={c_prot: "actor", c_culp: "target", art_id: "object"},
                        witnesses=[c_prot, c_culp, c_spy],
                        location_id=l_main,
                        salience=9.2,
                    )
                ],
            ),
            voice_metadata_by_speaker={c_prot: {"register": "ti", "tone": "furious"}},
            voice_quality_by_speaker={c_prot: 9.6},
        ),
        # CHUNK 3 (~500 tokens): Artifact handoff & flight into the Secret Location
        ChunkBeatBlueprint(
            step=3,
            scene_id="scene_1_assembly",
            chapter_id="ch_1",
            location_id=l_main,
            story_time="day_1_dusk",
            beat_title="Desperate Artifact Handoff & Flight to the Vault",
            writing_directives=(
                f"Write 3 to 4 vivid paragraphs (~360-420 words, ~500 tokens). "
                f"Still furious, {protagonist.canonical_name} demands that {culprit.canonical_name} empty his pockets. "
                f"In a desperate panic, {culprit.canonical_name} presses the {artifact.canonical_name} into the gloved hand of "
                f"'{disguise_alias}' and bolts down the passage into the {loc_secret.canonical_name} ({l_sec}), with "
                f"'{disguise_alias}' chasing closely after him into the {loc_secret.canonical_name}. "
                f"Include {culprit.canonical_name}'s exact stammered quote: \"{culprit_handoff_quote}\""
            ),
            extraction_hint=(
                f"REQUIRED extractions for Chunk 3:\n"
                f"1) EntityDelta for '{c_culp}': state={{'location_id': '{l_sec}'}}\n"
                f"2) EntityDelta for '{c_spy}': state={{'location_id': '{l_sec}'}}\n"
                f"3) EdgeDelta: source_id='{c_spy}', target_id='{art_id}', relation_type='possesses', "
                f"state={{'status': 'concealed'}}, caused_by_episode_id='{ep_handoff}'\n"
                f"4) EpisodeRecord with EXACT episode_id='{ep_handoff}', predicate='item_transfer', "
                f"summary='{culprit.canonical_name} handed the {artifact.canonical_name} to {disguise_alias} and fled into {loc_secret.canonical_name}.', "
                f"participants={{'{c_culp}': 'actor', '{c_spy}': 'recipient', '{art_id}': 'instrument'}}, "
                f"witnesses=['{c_prot}', '{c_culp}', '{c_spy}'], location_id='{l_main}', salience=8.8."
            ),
            expected_room_occupants={
                l_main: {c_prot},
                l_sec: {c_culp, c_spy},
                l_out: {c_cmd},
            },
            expected_moods={
                c_prot: "furious",
                c_cmd: "restless",
                c_spy: spy.initial_mood,
                c_culp: "panicked",
            },
            acceptable_moods={
                c_cmd: {"restless", "confident", "irritated", "impatient", "uneasy"},
            },
            required_prose_cues=[protagonist.canonical_name, culprit.canonical_name, artifact.canonical_name, culprit_handoff_quote],
            expected_episode_id=ep_handoff,
            oracle_delta=StepDelta(
                scene_id="scene_1_assembly",
                chapter_id="ch_1",
                story_time="day_1_dusk",
                entities=[
                    EntityDelta(entity_id=c_culp, state={"location_id": l_sec}),
                    EntityDelta(entity_id=c_spy, state={"location_id": l_sec}),
                ],
                edges=[
                    EdgeDelta(
                        source_id=c_spy,
                        target_id=art_id,
                        relation_type="possesses",
                        state={"status": "concealed"},
                        caused_by_episode_id=ep_handoff,
                    )
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id=ep_handoff,
                        predicate="item_transfer",
                        summary=f"{culprit.canonical_name} handed the {artifact.canonical_name} to {disguise_alias} and fled into {loc_secret.canonical_name}.",
                        participants={c_culp: "actor", c_spy: "recipient", art_id: "instrument"},
                        witnesses=[c_prot, c_culp, c_spy],
                        location_id=l_main,
                        salience=8.8,
                    )
                ],
            ),
            voice_metadata_by_speaker={c_culp: {"register": "ti", "tone": "panicked"}},
            voice_quality_by_speaker={c_culp: 5.5},
        ),
        # CHUNK 4 (~500 tokens): Extended Flashback Interlude (10 Years Ago)
        ChunkBeatBlueprint(
            step=4,
            scene_id="scene_2_flashback",
            chapter_id="ch_1",
            location_id=l_main,
            story_time="10_years_ago",
            beat_title="Flashback to Ten Years Ago",
            writing_directives=(
                f"Write a 3 to 4 paragraph flashback scene (~360-420 words, ~500 tokens) set ten years ago ('10_years_ago'). "
                f"Standing alone in {loc_main.canonical_name}, {protagonist.canonical_name} remembers the winter crisis ten years ago "
                f"when {protagonist.canonical_name} was 'naive_trusting' and trusted {culprit.canonical_name} implicitly during "
                f"the historic pact signing. Make it clear this entire chunk is a memory/flashback to ten years ago so "
                f"present-day room locations and present-day furious mood are preserved."
            ),
            extraction_hint=(
                f"REQUIRED extractions for Chunk 4 (FLASHBACK):\n"
                f"1) Set is_flashback=True and story_time='10_years_ago' on the StepDelta!\n"
                f"2) EpisodeRecord with EXACT episode_id='{ep_flashback}', predicate='flashback', "
                f"summary='{flashback_summary}', "
                f"participants={{'{c_prot}': 'experiencer', '{c_culp}': 'companion'}}, "
                f"witnesses=['{c_prot}', '{c_culp}'], location_id='{l_main}', story_time='10_years_ago', salience=6.5."
            ),
            expected_room_occupants={
                l_main: {c_prot},
                l_sec: {c_culp, c_spy},
                l_out: {c_cmd},
            },
            expected_moods={
                c_prot: "furious",
                c_cmd: "restless",
                c_spy: spy.initial_mood,
                c_culp: "panicked",
            },
            acceptable_moods={
                c_cmd: {"restless", "confident", "irritated", "impatient", "uneasy"},
            },
            required_prose_cues=[protagonist.canonical_name, culprit.canonical_name],
            expected_episode_id=ep_flashback,
            is_flashback=True,
            oracle_delta=StepDelta(
                scene_id="scene_2_flashback",
                chapter_id="ch_1",
                story_time="10_years_ago",
                is_flashback=True,
                entities=[EntityDelta(entity_id=c_prot, state={"mood": "naive_trusting"})],
                episodes=[
                    EpisodeRecord(
                        episode_id=ep_flashback,
                        predicate="flashback",
                        summary=flashback_summary,
                        participants={c_prot: "experiencer", c_culp: "companion"},
                        witnesses=[c_prot, c_culp],
                        location_id=l_main,
                        story_time="10_years_ago",
                        salience=6.5,
                    )
                ],
            ),
        ),
        # CHUNK 5 (~500 tokens): Disguise unmasking in Secret Room + Return & Epistemic Deception in Main Room
        ChunkBeatBlueprint(
            step=5,
            scene_id="scene_3_unmask_and_lie",
            chapter_id="ch_2",
            location_id=l_main,
            story_time="day_1_night",
            beat_title="Unmasking in the Vault & Deception Upon Return",
            writing_directives=(
                f"Write 3 to 4 rich paragraphs (~360-420 words, ~500 tokens) covering two connected beats:\n"
                f"Beat A: Down in the {loc_secret.canonical_name} ({l_sec}), '{disguise_alias}' throws back her hood/mask, "
                f"revealing to the 'shocked' {culprit.canonical_name} that she is actually {spy.canonical_name} (who is now 'determined'). "
                f"Include {spy.canonical_name}'s exact commanding quote to {culprit.canonical_name}: \"{spy_unmask_quote}\"\n"
                f"Beat B: Moments later, {commander.canonical_name} steps back into {loc_main.canonical_name} ({l_main}) from the "
                f"{loc_out.canonical_name} just as {culprit.canonical_name} returns up the stairs into {loc_main.canonical_name}. "
                f"{culprit.canonical_name} lies to {commander.canonical_name}, telling him the cover story: '{deception_believed_summary}'. "
                f"Though still 'furious' inside, {protagonist.canonical_name} remarks with biting sarcasm: \"{protagonist_sarcasm_quote}\" "
                f"({spy.canonical_name} remains down in {l_sec} until the next chunk)."
            ),
            extraction_hint=(
                f"REQUIRED extractions for Chunk 5:\n"
                f"1) EntityDelta for '{c_spy}': state={{'mood': 'determined'}}, add_aliases=[SeedAlias(alias='{disguise_alias}', "
                f"entity_id='{c_spy}', kind='disguise', persona_name='{disguise_persona}')] plus an alias-piercing "
                f"EpistemicUpdate for observers ['{c_prot}', '{c_culp}']\n"
                f"2) EntityDelta for '{c_culp}': state={{'mood': 'shocked', 'location_id': '{l_main}'}}, caused_by_episode_id='{ep_unmask}'\n"
                f"3) EntityDelta for '{c_cmd}': state={{'location_id': '{l_main}'}}\n"
                f"4) EdgeDelta: source_id='{c_spy}', target_id='{c_culp}', relation_type='stance', "
                f"state={{'register': 'ti', 'tone': 'commanding', 'trust': -0.6}}, caused_by_episode_id='{ep_unmask}'\n"
                f"5) EpisodeRecord with EXACT episode_id='{ep_unmask}', predicate='revelation', "
                f"summary='{spy.canonical_name} unmasked her {disguise_alias} disguise to {culprit.canonical_name} in {loc_secret.canonical_name}.', "
                f"participants={{'{c_spy}': 'actor', '{c_culp}': 'target'}}, witnesses=['{c_spy}', '{c_culp}'], location_id='{l_sec}', salience=9.0\n"
                f"6) EpistemicUpdate: target_type='episode', target_key='{ep_confront}', observer_chain=['{c_cmd}'], "
                f"source='testimony', believed_payload={{'summary': '{deception_believed_summary}'}}, is_deceptive=True"
            ),
            expected_room_occupants={
                l_main: {c_prot, c_cmd, c_culp},
                l_sec: {c_spy},
                l_out: set(),
            },
            expected_moods={
                c_prot: "furious",
                c_cmd: "restless",
                c_spy: "determined",
                c_culp: "shocked",
            },
            acceptable_moods={
                c_cmd: {"restless", "confident", "irritated", "impatient", "uneasy", "concerned"},
            },
            required_prose_cues=[spy.canonical_name, culprit.canonical_name, commander.canonical_name, spy_unmask_quote, protagonist_sarcasm_quote],
            expected_episode_id=ep_unmask,
            oracle_delta=StepDelta(
                scene_id="scene_3_unmask_and_lie",
                chapter_id="ch_2",
                story_time="day_1_night",
                entities=[
                    EntityDelta(
                        entity_id=c_spy,
                        state={"mood": "determined"},
                        add_aliases=[
                            SeedAlias(
                                alias=disguise_alias,
                                entity_id=c_spy,
                                kind="disguise",
                                persona_name=disguise_persona,
                                known_to=[c_prot, c_culp],
                            )
                        ],
                    ),
                    EntityDelta(
                        entity_id=c_culp,
                        state={"mood": "shocked", "location_id": l_main},
                        caused_by_episode_id=ep_unmask,
                    ),
                    EntityDelta(entity_id=c_cmd, state={"location_id": l_main}),
                ],
                edges=[
                    EdgeDelta(
                        source_id=c_spy,
                        target_id=c_culp,
                        relation_type="stance",
                        state={"register": "ti", "tone": "commanding", "trust": -0.6},
                        caused_by_episode_id=ep_unmask,
                    )
                ],
                episodes=[
                    EpisodeRecord(
                        episode_id=ep_unmask,
                        predicate="revelation",
                        summary=f"{spy.canonical_name} unmasked her {disguise_alias} disguise to {culprit.canonical_name} in {loc_secret.canonical_name}.",
                        participants={c_spy: "actor", c_culp: "target"},
                        witnesses=[c_spy, c_culp],
                        location_id=l_sec,
                        salience=9.0,
                    )
                ],
                epistemic_updates=informs_to_updates([
                    EpisodeInform(
                        episode_id=ep_confront,
                        entity_id=c_cmd,
                        epistemic="deceived",
                        believed_summary=deception_believed_summary,
                    )
                ]),
            ),
            voice_metadata_by_speaker={c_spy: {"register": "ti", "tone": "commanding"}},
            voice_quality_by_speaker={c_spy: 9.4},
        ),
        # CHUNK 6 (~500 tokens): Climax — Spy enters Main Room, informs Commander of truth, Culprit forgets flashback
        ChunkBeatBlueprint(
            step=6,
            scene_id="scene_4_climax",
            chapter_id="ch_2",
            location_id=l_main,
            story_time="day_1_night",
            beat_title="Truth Revealed & Memory Suppression Climax",
            writing_directives=(
                f"Write 3 to 4 dramatic concluding paragraphs (~360-420 words, ~500 tokens). "
                f"{spy.canonical_name} enters {loc_main.canonical_name} ({l_main}) holding the recovered {artifact.canonical_name} "
                f"(so all 4 characters are now together in {loc_main.canonical_name}). "
                f"{spy.canonical_name} informs {commander.canonical_name} of the full truth about {culprit.canonical_name}'s theft "
                f"during the earlier confrontation. Learning he was lied to, {commander.canonical_name} becomes 'indignant' and "
                f"barks at {culprit.canonical_name}: \"{commander_climax_quote}\" "
                f"Cornered at the table, {culprit.canonical_name} triggers a memory-erasing draught/damper that completely wipes "
                f"his memory of the ten-years-ago flashback event."
            ),
            extraction_hint=(
                f"REQUIRED extractions for Chunk 6:\n"
                f"1) EntityDelta for '{c_spy}': state={{'location_id': '{l_main}'}}\n"
                f"2) EntityDelta for '{c_cmd}': state={{'mood': 'indignant'}}, caused_by_episode_id='{ep_confront}'\n"
                f"3) EdgeDelta: source_id='{c_cmd}', target_id='{c_culp}', relation_type='stance', "
                f"state={{'register': 'ti', 'tone': 'stern', 'trust': -0.8}}, caused_by_episode_id='{ep_confront}'\n"
                f"4) EpistemicUpdate: target_type='episode', target_key='{ep_confront}', observer_chain=['{c_cmd}'], source='testimony'\n"
                f"5) EpistemicUpdate: target_type='episode', target_key='{ep_flashback}', observer_chain=['{c_culp}'], status='forgotten', source='memory'"
            ),
            expected_room_occupants={
                l_main: {c_prot, c_cmd, c_spy, c_culp},
                l_sec: set(),
                l_out: set(),
            },
            expected_moods={
                c_prot: "furious",
                c_cmd: "indignant",
                c_spy: "determined",
                c_culp: "shocked",
            },
            acceptable_moods={
                c_culp: {"shocked", "confused", "calm", "bewildered", "dazed", "panicked"},
            },
            optional_inform=[
                EpisodeInform(episode_id=ep_handoff, entity_id=c_cmd, epistemic="told"),
                EpisodeInform(episode_id=ep_confront, entity_id=c_culp, epistemic="forgotten"),
                EpisodeInform(episode_id=ep_handoff, entity_id=c_culp, epistemic="forgotten"),
            ],
            required_prose_cues=[spy.canonical_name, commander.canonical_name, culprit.canonical_name, commander_climax_quote],
            oracle_delta=StepDelta(
                scene_id="scene_4_climax",
                chapter_id="ch_2",
                story_time="day_1_night",
                entities=[
                    EntityDelta(entity_id=c_spy, state={"location_id": l_main}),
                    EntityDelta(
                        entity_id=c_cmd,
                        state={"mood": "indignant"},
                        caused_by_episode_id=ep_confront,
                    ),
                ],
                edges=[
                    EdgeDelta(
                        source_id=c_cmd,
                        target_id=c_culp,
                        relation_type="stance",
                        state={"register": "ti", "tone": "stern", "trust": -0.8},
                        caused_by_episode_id=ep_confront,
                    )
                ],
                epistemic_updates=informs_to_updates([
                    EpisodeInform(episode_id=ep_confront, entity_id=c_cmd, epistemic="told"),
                    EpisodeInform(episode_id=ep_flashback, entity_id=c_culp, epistemic="forgotten"),
                ]),
            ),
            voice_metadata_by_speaker={c_cmd: {"register": "ti", "tone": "stern"}},
            voice_quality_by_speaker={c_cmd: 9.2},
        ),
    ]

    return LongStoryBlueprint(
        story_slug=story_slug,
        title=title,
        genre=genre,
        description=description,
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

