"""Deterministic synthetic story prose and ground-truth delta compiler."""

from __future__ import annotations

from typing import Any

from tests.e2e._harness.epistemics import EpisodeInform, SeedAlias, informs_to_updates
from tests.e2e._harness.models import SyntheticChunkSpec, SynthStoryParams

from canonarc import EpisodeRecord, StepDelta
from canonarc.models import EdgeDelta, EntityDelta

# 2. Mode 1: Deterministic Story & Ground-Truth Compiler (Small Chunks)
# ============================================================================


class DeterministicStoryCompiler:
    """Compiles SynthStoryParams into 18 small prose chunks (1-3 sentences each)
    covering all Tiers 1-6 plus 5 uncovered boundary stress-test scenarios.
    """

    def __init__(self, params: SynthStoryParams) -> None:
        self.params = params

    def compile_chunks(self) -> list[SyntheticChunkSpec]:
        # Track rolling ground truth as we compile steps 1..18
        rooms: dict[str, set[str]] = {
            "loc_council": {"char_elena", "char_marcus", "char_lyra", "char_julian"},
            "loc_vault": set(),
            "loc_balcony": set(),
        }
        moods: dict[str, str] = {c.entity_id: c.initial_mood for c in self.params.characters}
        prior_moods: dict[str, tuple[str, int]] = {}
        edges: dict[tuple[str, str, str], dict[str, Any]] = {
            (e.source_id, e.target_id, e.relation_type): dict(e.state)
            for e in self.params.initial_edges
        }

        def _snap_rooms() -> dict[str, set[str]]:
            return {k: set(v) for k, v in rooms.items()}

        def _snap_moods() -> dict[str, str]:
            return dict(moods)

        def _snap_prior() -> dict[str, tuple[str, int]]:
            return dict(prior_moods)

        def _snap_edges() -> dict[tuple[str, str, str], dict[str, Any]]:
            return {k: dict(v) for k, v in edges.items()}

        def _set_mood(cid: str, new_mood: str, prev_step: int) -> None:
            old = moods[cid]
            if old != new_mood:
                prior_moods[cid] = (old, prev_step)
            moods[cid] = new_mood

        def _move_char(cid: str, target_room: str) -> None:
            for rset in rooms.values():
                rset.discard(cid)
            rooms[target_room].add(cid)

        chunks: list[SyntheticChunkSpec] = []

        # --- CHUNK 1: Opening in Council Chamber (4 characters in room; formal Vi voice + filler quote) ---
        chunks.append(
            SyntheticChunkSpec(
                step=1,
                scene_id="scene_1_council",
                chapter_id="ch_1",
                location_id="loc_council",
                story_time="day_1_dusk",
                text=(
                    'Inside the Council Chamber, Elena addressed the old general with measured solemnity. '
                    '"Molim vas da pažljivo pregledate ove poverljive izveštaje pre nego što kraljevska straža zatvori kapije." '
                    'Julian murmured, "Yes, cousin."'
                ),
                expected_room_occupants=_snap_rooms(),
                expected_moods=_snap_moods(),
                expected_prior_moods=_snap_prior(),
                expected_edges=_snap_edges(),
                oracle_delta=StepDelta(
                    scene_id="scene_1_council",
                    chapter_id="ch_1",
                    story_time="day_1_dusk",
                    episodes=[
                        EpisodeRecord(
                            episode_id="ep_step1_opening_brief",
                            predicate="briefing",
                            summary="Elena presented the confidential garrison reports to Marcus in the Council Chamber.",
                            participants={"char_elena": "actor", "char_marcus": "target"},
                            witnesses=["char_elena", "char_marcus", "char_lyra", "char_julian"],
                            location_id="loc_council",
                            salience=3.0,
                        )
                    ],
                ),
                expected_gate1_passed_speakers=["char_elena"],
                expected_gate1_rejected_count=1,  # "Yes, cousin." rejected by Gate 1 (too short)
                voice_metadata_by_speaker={"char_elena": {"register": "Vi", "tone": "respectful"}},
                voice_quality_by_speaker={"char_elena": 9.3},
            )
        )

        # --- CHUNK 2: Disguised character ("the hooded courier") speaks to Marcus ---
        chunks.append(
            SyntheticChunkSpec(
                step=2,
                scene_id="scene_1_council",
                chapter_id="ch_1",
                location_id="loc_council",
                story_time="day_1_dusk",
                text=(
                    'The hooded courier bowed low before Marcus near the council brazier. '
                    '"Ponizno vam donosim zapečaćene depeše sa severne granice koje zahtevaju vašu hitnu vojnu procenu."'
                ),
                expected_room_occupants=_snap_rooms(),
                expected_moods=_snap_moods(),
                expected_prior_moods=_snap_prior(),
                expected_edges=_snap_edges(),
                oracle_delta=StepDelta(
                    scene_id="scene_1_council",
                    chapter_id="ch_1",
                    story_time="day_1_dusk",
                    episodes=[
                        EpisodeRecord(
                            episode_id="ep_step2_courier_dispatch",
                            predicate="delivery",
                            summary="The hooded courier delivered northern border dispatches to Marcus.",
                            participants={"char_lyra": "actor", "char_marcus": "target"},
                            witnesses=["char_elena", "char_marcus", "char_lyra", "char_julian"],
                            location_id="loc_council",
                            salience=3.5,
                        )
                    ],
                ),
                expected_gate1_passed_speakers=["char_lyra"],
                voice_metadata_by_speaker={
                    "char_lyra": {"register": "Vi", "tone": "deferential", "persona": "Courier"}
                },
                voice_quality_by_speaker={"char_lyra": 9.1},
            )
        )

        # --- CHUNK 3: Room headcount changes (Marcus leaves Council Chamber for Windy Balcony: 4 -> 3) ---
        _move_char("char_marcus", "loc_balcony")
        _set_mood("char_marcus", "restless", 0)
        chunks.append(
            SyntheticChunkSpec(
                step=3,
                scene_id="scene_1_council",
                chapter_id="ch_1",
                location_id="loc_council",
                story_time="day_1_dusk",
                text=(
                    "Growing restless from the smoky air, Marcus excused himself from the Council Chamber "
                    "and stepped out onto the Windy Balcony, pulling the heavy terrace doors shut."
                ),
                expected_room_occupants=_snap_rooms(),
                expected_moods=_snap_moods(),
                expected_prior_moods=_snap_prior(),
                expected_edges=_snap_edges(),
                oracle_delta=StepDelta(
                    scene_id="scene_1_council",
                    chapter_id="ch_1",
                    story_time="day_1_dusk",
                    entities=[
                        EntityDelta(
                            entity_id="char_marcus",
                            state={"mood": "restless", "location_id": "loc_balcony"},
                            reason="Stepped out to the balcony for air",
                        )
                    ],
                    episodes=[
                        EpisodeRecord(
                            episode_id="ep_step3_marcus_exits",
                            predicate="room_exit",
                            summary="Marcus left the Council Chamber and went to the Windy Balcony.",
                            participants={"char_marcus": "actor"},
                            witnesses=["char_elena", "char_marcus", "char_lyra", "char_julian"],
                            location_id="loc_council",
                            salience=2.5,
                        )
                    ],
                ),
            )
        )

        # --- CHUNK 4: Secret event in Council Chamber while Marcus is on the Balcony! ---
        # Also tests UNCOVERED BOUNDARY 1 (implicit room occupant witnessing: Lyra is in loc_council
        # but her name/alias is NOT mentioned in Chunk 4's prose!).
        _set_mood("char_elena", "furious", 0)
        _set_mood("char_julian", "panicked", 0)
        edges[("char_elena", "char_julian", "stance")] = {
            "register": "ti",
            "tone": "furious",
            "trust": -0.95,
        }
        chunks.append(
            SyntheticChunkSpec(
                step=4,
                scene_id="scene_1_council",
                chapter_id="ch_1",
                location_id="loc_council",
                story_time="day_1_dusk",
                text=(
                    "As soon as the balcony doors latched, Elena confronted Julian over the missing treasury ledger. "
                    '"Prestani sa tim bednim lažima, izdajniče, jer znam da si sinoć ukrao crni pečat iz komore!" '
                    "Julian trembled in panic as the accusation echoed through the silent room."
                ),
                expected_room_occupants=_snap_rooms(),
                expected_moods=_snap_moods(),
                expected_prior_moods=_snap_prior(),
                expected_edges=_snap_edges(),
                oracle_delta=StepDelta(
                    scene_id="scene_1_council",
                    chapter_id="ch_1",
                    story_time="day_1_dusk",
                    entities=[
                        EntityDelta(
                            entity_id="char_elena",
                            state={"mood": "furious"},
                            caused_by_episode_id="ep_step4_seal_accusation",
                            reason="Confronted Julian over the stolen Obsidian Signet",
                        ),
                        EntityDelta(
                            entity_id="char_julian",
                            state={"mood": "panicked"},
                            caused_by_episode_id="ep_step4_seal_accusation",
                            reason="Exposed by Elena in the Council Chamber",
                        ),
                    ],
                    edges=[
                        EdgeDelta(
                            source_id="char_elena",
                            target_id="char_julian",
                            relation_type="stance",
                            state={"register": "ti", "tone": "furious", "trust": -0.95},
                            caused_by_episode_id="ep_step4_seal_accusation",
                            reason="Dropped formal register after catching Julian's theft",
                        )
                    ],
                    episodes=[
                        EpisodeRecord(
                            episode_id="ep_step4_seal_accusation",
                            predicate="confrontation",
                            summary="Elena accused Julian of stealing the Obsidian Signet while Marcus was outside on the balcony.",
                            participants={
                                "char_elena": "actor",
                                "char_julian": "target",
                                "item_signet": "object",
                            },
                            # Ground-truth witnesses: Elena, Julian, and Lyra (who is still in loc_council), NOT Marcus!
                            witnesses=["char_elena", "char_julian", "char_lyra"],
                            location_id="loc_council",
                            salience=9.2,
                        )
                    ],
                ),
                expected_gate1_passed_speakers=["char_elena"],
                voice_metadata_by_speaker={"char_elena": {"register": "ti", "tone": "furious"}},
                voice_quality_by_speaker={"char_elena": 9.6},
                boundary_tags=["implicit_room_witness_unmentioned_in_text"],
            )
        )

        # --- CHUNK 5: UNCOVERED BOUNDARY 2 (Cross-Chunk Pronoun Coreference) + UNCOVERED BOUNDARY 3 (Same-Mood Repeat) ---
        # Notice: Text only uses "She" and "him" with NO character names or aliases!
        chunks.append(
            SyntheticChunkSpec(
                step=5,
                scene_id="scene_1_council",
                chapter_id="ch_1",
                location_id="loc_council",
                story_time="day_1_dusk",
                text=(
                    "Still furious, she slammed her palm against the oak table and demanded that he empty his pockets immediately. "
                    "He backed against the tapestry, clutching his velvet cloak."
                ),
                expected_room_occupants=_snap_rooms(),
                expected_moods=_snap_moods(),
                expected_prior_moods=_snap_prior(),  # prior_mood for Elena MUST remain ("calm", 0), NOT ("furious", 4)!
                expected_edges=_snap_edges(),
                oracle_delta=StepDelta(
                    scene_id="scene_1_council",
                    chapter_id="ch_1",
                    story_time="day_1_dusk",
                    # Intentionally re-emitting mood="furious" to test whether repeated mood in small chunks clobbers prior_state!
                    entities=[
                        EntityDelta(
                            entity_id="char_elena",
                            state={"mood": "furious"},
                            reason="Continued pressing Julian in the Council Chamber",
                        )
                    ],
                ),
                boundary_tags=["cross_chunk_pronoun_coreference", "intra_scene_same_mood_repeat"],
            )
        )

        # --- CHUNK 6: UNCOVERED BOUNDARY 4 (Artifact Possession Transfer) + Low-Quality Gate 2 Rejection ---
        # Julian hands the Obsidian Signet to the hooded courier (Lyra) and flees to the Archive Vault (3 -> 2 in Council).
        _move_char("char_julian", "loc_vault")
        _move_char("char_lyra", "loc_vault")
        edges[("char_lyra", "item_signet", "possesses")] = {"status": "concealed_in_satchel"}
        chunks.append(
            SyntheticChunkSpec(
                step=6,
                scene_id="scene_1_council",
                chapter_id="ch_1",
                location_id="loc_council",
                story_time="day_1_dusk",
                text=(
                    "In a desperate move, Julian pressed the Obsidian Signet into the hooded courier's gloved hand "
                    "before bolting down the spiral stairs into the Archive Vault, with the hooded courier chasing after him. "
                    'Julian stammered, "Take this cursed ring and hide it deep inside the stone vault before the guards arrive!"'
                ),
                expected_room_occupants=_snap_rooms(),
                expected_moods=_snap_moods(),
                expected_prior_moods=_snap_prior(),
                expected_edges=_snap_edges(),
                oracle_delta=StepDelta(
                    scene_id="scene_1_council",
                    chapter_id="ch_1",
                    story_time="day_1_dusk",
                    entities=[
                        EntityDelta(
                            entity_id="char_julian",
                            state={"location_id": "loc_vault"},
                        ),
                        EntityDelta(
                            entity_id="char_lyra",
                            state={"location_id": "loc_vault"},
                        ),
                    ],
                    edges=[
                        # Note: Without explicit remove=True on (char_julian, item_signet, possesses),
                        # both Julian and Lyra would have active 'possesses' edges!
                        EdgeDelta(
                            source_id="char_lyra",
                            target_id="item_signet",
                            relation_type="possesses",
                            state={"status": "concealed_in_satchel"},
                            caused_by_episode_id="ep_step6_signet_handoff",
                        )
                    ],
                    episodes=[
                        EpisodeRecord(
                            episode_id="ep_step6_signet_handoff",
                            predicate="item_transfer",
                            summary="Julian handed the Obsidian Signet to the hooded courier and fled into the Archive Vault.",
                            participants={
                                "char_julian": "actor",
                                "char_lyra": "recipient",
                                "item_signet": "instrument",
                            },
                            witnesses=["char_elena", "char_julian", "char_lyra"],
                            location_id="loc_council",
                            salience=8.8,
                        )
                    ],
                ),
                expected_gate1_passed_speakers=["char_julian"],
                voice_metadata_by_speaker={"char_julian": {"register": "ti", "tone": "panicked"}},
                voice_quality_by_speaker={"char_julian": 5.5},  # Must be REJECTED by Gate 2 (< 8.0)!
                boundary_tags=["exclusive_inventory_transfer"],
            )
        )

        # --- CHUNK 7: Flashback Chunk (10 Years Ago) ---
        # Must record the flashback episode WITHOUT overwriting Elena's or Marcus's present-day mood/edges!
        chunks.append(
            SyntheticChunkSpec(
                step=7,
                scene_id="scene_2_flashback",
                chapter_id="ch_1",
                location_id="loc_council",
                story_time="10_years_ago",
                text=(
                    "Elena stared at the empty doorway, remembering the winter siege ten years ago when she was a naive apprentice "
                    "and trusted Julian blindly during the treaty signing."
                ),
                expected_room_occupants=_snap_rooms(),
                expected_moods=_snap_moods(),
                expected_prior_moods=_snap_prior(),
                expected_edges=_snap_edges(),
                oracle_delta=StepDelta(
                    scene_id="scene_2_flashback",
                    chapter_id="ch_1",
                    story_time="10_years_ago",
                    is_flashback=True,
                    # Even if an extractor emits past mood/edges here, is_flashback=True must block overwriting present state!
                    entities=[
                        EntityDelta(
                            entity_id="char_elena",
                            state={"mood": "naive_trusting"},
                        )
                    ],
                    edges=[
                        EdgeDelta(
                            source_id="char_elena",
                            target_id="char_julian",
                            relation_type="stance",
                            state={"register": "ti", "tone": "affectionate", "trust": 0.9},
                        )
                    ],
                    episodes=[
                        EpisodeRecord(
                            episode_id="ep_step7_siege_memory",
                            predicate="flashback",
                            summary="Ten years ago during the winter siege, Elena trusted Julian at the treaty signing.",
                            participants={"char_elena": "experiencer", "char_julian": "companion"},
                            witnesses=["char_elena", "char_julian"],
                            location_id="loc_council",
                            story_time="10_years_ago",
                            salience=6.5,
                        )
                    ],
                ),
            )
        )

        # --- CHUNK 8: Archive Vault Scene (2 characters in Vault: Lyra pierces disguise to Julian!) ---
        _set_mood("char_lyra", "determined", 0)
        _set_mood("char_julian", "shocked", 4)
        edges[("char_lyra", "char_julian", "stance")] = {
            "register": "ti",
            "tone": "commanding",
            "trust": -0.6,
        }
        chunks.append(
            SyntheticChunkSpec(
                step=8,
                scene_id="scene_3_vault",
                chapter_id="ch_2",
                location_id="loc_vault",
                story_time="day_1_night",
                text=(
                    "Down in the Archive Vault, the hooded courier threw back her cowl, revealing to the shocked young treasurer "
                    "that she was Lyra, the Crown Spymaster. "
                    '"Predaj mi sve lažne povelje odmah, Julijane, ili ćeš do zore biti u kraljevskoj tamnici!"'
                ),
                expected_room_occupants=_snap_rooms(),
                expected_moods=_snap_moods(),
                expected_prior_moods=_snap_prior(),
                expected_edges=_snap_edges(),
                oracle_delta=StepDelta(
                    scene_id="scene_3_vault",
                    chapter_id="ch_2",
                    story_time="day_1_night",
                    entities=[
                        EntityDelta(
                            entity_id="char_lyra",
                            state={"mood": "determined"},
                            add_aliases=[
                                SeedAlias(
                                    alias="the hooded courier",
                                    entity_id="char_lyra",
                                    kind="disguise",
                                    persona_name="Courier",
                                    # Now BOTH Elena and Julian know the disguise; Marcus still does NOT!
                                    known_to=["char_elena", "char_julian"],
                                )
                            ],
                        ),
                        EntityDelta(
                            entity_id="char_julian",
                            state={"mood": "shocked"},
                            caused_by_episode_id="ep_step8_lyra_unmasked",
                            reason="Discovered the hooded courier is Spymaster Lyra",
                        ),
                    ],
                    edges=[
                        EdgeDelta(
                            source_id="char_lyra",
                            target_id="char_julian",
                            relation_type="stance",
                            state={"register": "ti", "tone": "commanding", "trust": -0.6},
                            caused_by_episode_id="ep_step8_lyra_unmasked",
                        )
                    ],
                    episodes=[
                        EpisodeRecord(
                            episode_id="ep_step8_lyra_unmasked",
                            predicate="revelation",
                            summary="Lyra unmasked her courier disguise in the Archive Vault and seized the Obsidian Signet from Julian.",
                            participants={"char_lyra": "actor", "char_julian": "target"},
                            witnesses=["char_lyra", "char_julian"],
                            location_id="loc_vault",
                            salience=9.0,
                        )
                    ],
                ),
                expected_gate1_passed_speakers=["char_lyra"],
                voice_metadata_by_speaker={"char_lyra": {"register": "ti", "tone": "commanding"}},
                voice_quality_by_speaker={"char_lyra": 9.4},
            )
        )

        # --- CHUNK 9: Epistemic Deception + Sarcastic Surface Dialogue (UNCOVERED BOUNDARY 5) ---
        # Marcus returns from the balcony to the Council Chamber (now Elena + Marcus = 2 in Council).
        # Julian also returns and LIES to Marcus about ep_step4_seal_accusation!
        _move_char("char_marcus", "loc_council")
        _move_char("char_julian", "loc_council")
        chunks.append(
            SyntheticChunkSpec(
                step=9,
                scene_id="scene_4_return",
                chapter_id="ch_2",
                location_id="loc_council",
                story_time="day_1_night",
                text=(
                    "Marcus stepped back into the Council Chamber just as Julian returned from the stairs wearing a polite smile. "
                    "Julian told the old general that northern raiders had broken into the annex and stolen the Obsidian Signet. "
                    'Though still furious inside, Elena said with icy sarcasm, "Oh, what a wonderfully convenient tale of heroic vigilance, dear cousin."'
                ),
                expected_room_occupants=_snap_rooms(),
                expected_moods=_snap_moods(),
                expected_prior_moods=_snap_prior(),
                expected_edges=_snap_edges(),
                oracle_delta=StepDelta(
                    scene_id="scene_4_return",
                    chapter_id="ch_2",
                    story_time="day_1_night",
                    entities=[
                        EntityDelta(
                            entity_id="char_marcus",
                            state={"location_id": "loc_council"},
                        ),
                        EntityDelta(
                            entity_id="char_julian",
                            state={"location_id": "loc_council"},
                        ),
                    ],
                    epistemic_updates=informs_to_updates(
                        [
                            EpisodeInform(
                                episode_id="ep_step4_seal_accusation",
                                entity_id="char_marcus",
                                epistemic="deceived",
                                believed_summary="Northern raiders broke into the annex and stole the Obsidian Signet while Julian defended the ledger.",
                            )
                        ]
                    ),
                ),
                boundary_tags=["sarcastic_surface_dialogue_vs_true_mood"],
            )
        )

        # --- CHUNK 10: Secondhand Truth ("told") + Memory Suppression ("forgotten") ---
        # Lyra returns to the Council Chamber (all 4 back in loc_council!), informs Marcus of the truth,
        # and Julian drinks a draught of Lethe to wipe his memory of the siege flashback!
        _move_char("char_lyra", "loc_council")
        _set_mood("char_marcus", "indignant", 3)
        edges[("char_marcus", "char_julian", "stance")] = {
            "register": "ti",
            "tone": "stern",
            "trust": -0.8,
        }
        chunks.append(
            SyntheticChunkSpec(
                step=10,
                scene_id="scene_4_return",
                chapter_id="ch_2",
                location_id="loc_council",
                story_time="day_1_night",
                text=(
                    "Lyra entered the Council Chamber holding the recovered Obsidian Signet and informed Marcus of Julian's theft. "
                    "Cornered at the table, Julian swallowed a bitter alchemical draught that blanked his memory of the old winter siege. "
                    'Marcus barked at Julian, "Kako se usuđuješ da obmanjuješ vojni savet dok držimo dokaze u rukama!"'
                ),
                expected_room_occupants=_snap_rooms(),
                expected_moods=_snap_moods(),
                expected_prior_moods=_snap_prior(),
                expected_edges=_snap_edges(),
                oracle_delta=StepDelta(
                    scene_id="scene_4_return",
                    chapter_id="ch_2",
                    story_time="day_1_night",
                    entities=[
                        EntityDelta(
                            entity_id="char_lyra",
                            state={"location_id": "loc_council"},
                        ),
                        EntityDelta(
                            entity_id="char_marcus",
                            state={"mood": "indignant"},
                            caused_by_episode_id="ep_step4_seal_accusation",
                            reason="Learned from Lyra that Julian stole the signet and lied",
                        ),
                    ],
                    edges=[
                        EdgeDelta(
                            source_id="char_marcus",
                            target_id="char_julian",
                            relation_type="stance",
                            state={"register": "ti", "tone": "stern", "trust": -0.8},
                            caused_by_episode_id="ep_step4_seal_accusation",
                        )
                    ],
                    epistemic_updates=informs_to_updates(
                        [
                            # Marcus transitions from 'deceived' -> 'told' on ep_step4_seal_accusation
                            EpisodeInform(
                                episode_id="ep_step4_seal_accusation",
                                entity_id="char_marcus",
                                epistemic="told",
                                believed_summary="Elena accused Julian of stealing the Obsidian Signet while Marcus was outside on the balcony.",
                            ),
                            # Julian forgets ep_step7_siege_memory
                            EpisodeInform(
                                episode_id="ep_step7_siege_memory",
                                entity_id="char_julian",
                                epistemic="forgotten",
                            ),
                        ]
                    ),
                ),
                expected_gate1_passed_speakers=["char_marcus"],
                voice_metadata_by_speaker={"char_marcus": {"register": "ti", "tone": "stern"}},
                voice_quality_by_speaker={"char_marcus": 9.2},
            )
        )

        return chunks


