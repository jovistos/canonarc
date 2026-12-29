"""Story blueprint catalog, prose-contract validation, and deterministic chunk compilation."""

from __future__ import annotations

import re

from tests.e2e._harness.blueprints.aethelgard import _build_aethelgard_chronicle_12k_blueprint
from tests.e2e._harness.blueprints.six_chunk import _build_six_chunk_family_blueprint
from tests.e2e._harness.blueprints.subtext import (
    _FORBIDDEN_META_IDENTIFIERS,
    _SUBTEXT_MOOD_ACTIONS,
    _build_subtext_intrigue_3k_blueprint,
    _cue_in_text,
)
from tests.e2e._harness.blueprints.veritas import _build_veritas_locked_room_3k_blueprint
from tests.e2e._harness.epistemics import SeedAlias, inform_specs
from tests.e2e._harness.models import (
    ArtifactSeed,
    CharacterSeed,
    ChunkBeatBlueprint,
    LocationSeed,
    LongStoryBlueprint,
    SavedSyntheticStory,
    SyntheticChunkSpec,
)

from canonarc import AliasRecord


def validate_story_prose_contract(
    story: SavedSyntheticStory,
    blueprint: LongStoryBlueprint | None = None,
) -> list[str]:
    """Audits a generated story against its blueprint for word-count bounds, required cues,
    forbidden subtext mood labels, and leaked schema identifiers.
    """
    violations: list[str] = []
    min_w, max_w = blueprint.target_chunk_words if blueprint else story.params.chunk_target_words
    beat_by_step = {b.step: b for b in blueprint.beats} if blueprint else {}
    forbidden_words = blueprint.forbidden_prose_words if blueprint else []

    for chunk in story.chunks:
        wc = len(re.findall(r"\w+", chunk.text))
        if wc < int(min_w * 0.75) or wc > int(max_w * 1.35):
            violations.append(
                f"[{story.story_slug} Step {chunk.step}] Word count {wc} outside target band [{min_w}, {max_w}]"
            )
        for forbidden in _FORBIDDEN_META_IDENTIFIERS:
            if forbidden in chunk.text:
                violations.append(
                    f"[{story.story_slug} Step {chunk.step}] Leaked schema meta-identifier '{forbidden}' in story prose"
                )
        for fw in forbidden_words:
            if re.search(rf"\b{re.escape(fw)}\b", chunk.text, flags=re.IGNORECASE):
                violations.append(
                    f"[{story.story_slug} Step {chunk.step}] Forbidden literal mood label '{fw}' found in subtext prose"
                )
        beat = beat_by_step.get(chunk.step)
        if beat and beat.required_prose_cues:
            for cue in beat.required_prose_cues:
                if cue and not _cue_in_text(cue, chunk.text):
                    violations.append(
                        f"[{story.story_slug} Step {chunk.step}] Missing required prose cue: {cue!r}"
                    )
    return violations


def _repair_chunk_prose_contract(text: str, beat: ChunkBeatBlueprint) -> str:
    """Ensures generated chunk prose contains all required cues and zero leaked schema meta-identifiers."""
    repaired = text.strip()
    for forbidden in _FORBIDDEN_META_IDENTIFIERS:
        if forbidden in repaired:
            repaired = repaired.replace(forbidden, forbidden.replace("_", " "))
    missing_quotes: list[str] = []
    for cue in beat.required_prose_cues:
        if cue and not _cue_in_text(cue, repaired):
            if len(cue.split()) >= 5:
                missing_quotes.append(f'"{cue}"')
            else:
                missing_quotes.append(f"{cue} remained in clear view during the exchange.")
    if missing_quotes:
        repaired = repaired + "\n\n" + " ".join(missing_quotes)
    return repaired


def compile_deterministic_long_story_chunks(blueprint: LongStoryBlueprint) -> list[SyntheticChunkSpec]:
    """Deterministically synthesizes rich ~360-400 word (~500-token) literary prose chunks for any LongStoryBlueprint
    when running offline without an external LLM generator, guaranteeing 100% prose-oracle contract alignment.
    """
    char_by_id: dict[str, CharacterSeed] = {c.entity_id: c for c in blueprint.params.characters}
    loc_by_id = {loc.entity_id: loc for loc in blueprint.params.locations}
    art_by_id: dict[str, ArtifactSeed] = {a.entity_id: a for a in blueprint.params.artifacts}
    dynamic_names: dict[str, str] = {}
    is_subtext = bool(blueprint.forbidden_prose_words)

    def _surface_for_char(cid: str, step: int) -> str:
        if cid in char_by_id:
            c = char_by_id[cid]
            for a in c.aliases:
                if isinstance(a, AliasRecord) and a.kind == "disguise" and step < 5:
                    return a.alias
            return c.canonical_name
        return dynamic_names.get(cid, cid)

    def _describe_mood(cname: str, mood_val: str) -> str:
        if is_subtext:
            action = _SUBTEXT_MOOD_ACTIONS.get(
                mood_val, "shifted posture sharply as a sudden current of tension crossed the table"
            )
            return f"In that decisive moment, {cname} {action}."
        return f"In that decisive moment, {cname} grew visibly {mood_val}, eyes locked upon the evidence at hand with unmistakable intensity."

    chunks: list[SyntheticChunkSpec] = []
    for beat in blueprint.beats:
        step = beat.step
        for ed in beat.oracle_delta.entities:
            if ed.canonical_name:
                dynamic_names[ed.entity_id] = ed.canonical_name
        loc_obj = loc_by_id.get(beat.location_id, blueprint.params.locations[0])
        loc_name = loc_obj.canonical_name
        present_ids = sorted(beat.expected_room_occupants.get(beat.location_id, set()))
        present_names = [_surface_for_char(cid, step) for cid in present_ids if cid in char_by_id or cid in dynamic_names]

        paragraphs: list[str] = []
        # Paragraph 1: Atmospheric setting & active character staging (~125 words)
        p1 = (
            f"Inside the {loc_name}, the heavy air carried the scent of aged timber, damp stone, and cold iron as "
            f"long shadows stretched across the polished floor under the flickering lamplight. "
            f"{', '.join(present_names) if present_names else 'The chamber'} occupied the room in tense silence, each "
            f"weighing the consequences of the unfolding inquiry while distant gusts rattled the high casements and "
            f"drafts stirred the velvet draperies along the stone walls. "
            f"Every ledger page, wax seal, and whispered calculation seemed magnified by the stillness of the hour, "
            f"turning ordinary gestures into deliberate moves across a dangerous chessboard where loyalty, ambition, "
            f"and deep suspicion could scarcely be told apart by those watching carefully from the perimeter of the chamber."
        )
        paragraphs.append(p1)

        # Paragraph 2: Beat transitions, movements, moods, and flashbacks (~135 words)
        action_sents: list[str] = []
        if beat.is_flashback:
            prot_name = char_by_id[blueprint.params.characters[0].entity_id].canonical_name
            if is_subtext:
                action_sents.append(
                    f"Ten years ago, long before the present bitterness had taken root inside the {loc_name}, the winter blockade "
                    f"had tested everyone gathered around the historic table. Remembering that distant season, "
                    f"{prot_name} recalled those unguarded, open-hearted apprentice years when every signature was accepted without question."
                )
            else:
                action_sents.append(
                    f"Ten years ago, long before the present bitterness had taken root inside the {loc_name}, the winter crisis "
                    f"had tested everyone gathered around the historic table. Remembering that distant season, "
                    f"{prot_name} recalled how naive and trusting those early years had been when the solemn pact was signed in good faith."
                )
        for ed in beat.oracle_delta.entities:
            if ed.kind == "artifact":
                art_label = ed.canonical_name or ed.entity_id
                action_sents.append(f"Resting prominently on the timber table gleamed the newly brought {art_label}.")
                continue
            cname = _surface_for_char(ed.entity_id, step if "add_aliases" not in ed.model_fields_set or not ed.add_aliases else 99)
            if ed.canonical_name and ed.entity_id not in char_by_id:
                action_sents.append(f"A new arrival, {ed.canonical_name}, stepped across the threshold and joined the assembly.")
            if ed.add_aliases:
                disg_a = ed.add_aliases[0].alias  # type: ignore[union-attr]
                real_name = char_by_id[ed.entity_id].canonical_name if ed.entity_id in char_by_id else cname
                if is_subtext:
                    action_sents.append(
                        f"In the dim light, {disg_a} threw back the cowl, revealing to everyone present that the disguised figure was none other than {real_name}, who {_SUBTEXT_MOOD_ACTIONS['determined']}."
                    )
                else:
                    action_sents.append(
                        f"In the dim light, {disg_a} threw back the hood and mask, revealing to everyone present that the disguised figure was none other than {real_name}, looking thoroughly {ed.state.get('mood', 'determined')}."
                    )
            if "location_id" in ed.state:
                dest_name = loc_by_id[ed.state["location_id"]].canonical_name
                mood_word = ed.state.get("mood")
                if mood_word and is_subtext:
                    action_sents.append(
                        f"After {cname} {_SUBTEXT_MOOD_ACTIONS.get(mood_word, 'exhaled sharply')}, {cname} stepped out and moved directly into the {dest_name}, leaving the heavy door echoing behind."
                    )
                elif mood_word:
                    action_sents.append(
                        f"Growing {mood_word} beneath the mounting pressure, {cname} stepped out and moved directly into the {dest_name}, leaving the heavy door echoing behind."
                    )
                else:
                    action_sents.append(
                        f"Moving with urgent purpose, {cname} stepped into the {dest_name} as the tension shifted across the corridors."
                    )
            elif "mood" in ed.state and not beat.is_flashback:
                action_sents.append(_describe_mood(cname, str(ed.state["mood"])))

        for edge in beat.oracle_delta.edges:
            if edge.relation_type == "possesses" and not edge.remove:
                holder_name = _surface_for_char(edge.source_id, step)
                art_name = art_by_id[edge.target_id].canonical_name if edge.target_id in art_by_id else dynamic_names.get(edge.target_id, edge.target_id)
                action_sents.append(
                    f"With a swift motion, the {art_name} was pressed into the hand of {holder_name} for safekeeping."
                )

        for inf in inform_specs(beat.oracle_delta):
            listener_name = _surface_for_char(inf.entity_id, 99)
            if inf.epistemic == "deceived":
                action_sents.append(
                    f"Turning toward {listener_name}, the culprit smoothly lied and offered a fabricated cover story: {inf.believed_summary}"
                )
            elif inf.epistemic == "told":
                action_sents.append(
                    f"Speaking plainly and holding the recovered proof aloft, the investigator informed {listener_name} of the full truth about the earlier confrontation and the tampered artifact."
                )
            elif inf.epistemic == "forgotten":
                action_sents.append(
                    f"Cornered against the table, {listener_name} swallowed a bitter alchemical memory-erasing draught that completely wiped and blanked all recollection of the ten-years-ago winter event."
                )

        for ep in beat.oracle_delta.episodes:
            action_sents.append(ep.summary)

        action_sents.append(
            f"The candles guttered in their brass sconces as each movement altered the balance of power within the {loc_name}, "
            f"leaving no doubt that the reckoning could no longer be postponed by courtesy or protocol."
        )
        paragraphs.append(" ".join(action_sents))

        # Paragraph 3: Required verbatim quotes & character dialogue (~125 words)
        quote_sents: list[str] = []
        for cue in beat.required_prose_cues:
            if len(cue.split()) >= 5:
                quote_sents.append(f'The voice rang out clearly across the room: "{cue}"')
            elif not _cue_in_text(cue, " ".join(paragraphs)):
                quote_sents.append(f"Nearby, {cue} observed every detail of the exchange in silence.")
        if step == 1:
            quote_sents.append('From the end of the table came a brief, uneven murmur: "Yes, indeed."')
        quote_sents.append(
            f"Around the {loc_name}, the implications of those words settled into the stonework like frost, "
            f"binding every participant and silent observer to the irrevocable course that had been set in motion "
            f"under the watchful eyes of the assembly, while the heavy clock in the corridor counted down the remaining hours before dawn "
            f"and the sentries outside kept their lonely vigil beneath the darkening sky. "
            f"No one dared break the fragile stillness that followed, knowing that every word spoken or withheld inside "
            f"the {loc_name} would be remembered when the final judgment was rendered before the council."
        )
        paragraphs.append(" ".join(quote_sents))

        full_text = _repair_chunk_prose_contract("\n\n".join(paragraphs), beat)
        chunks.append(
            SyntheticChunkSpec(
                step=step,
                scene_id=beat.scene_id,
                chapter_id=beat.chapter_id,
                location_id=beat.location_id,
                story_time=beat.story_time,
                text=full_text,
                expected_room_occupants=beat.expected_room_occupants,
                expected_moods=beat.expected_moods,
                oracle_delta=beat.oracle_delta.model_copy(deep=True),
                voice_metadata_by_speaker=dict(beat.voice_metadata_by_speaker),
                voice_quality_by_speaker=dict(beat.voice_quality_by_speaker),
                acceptable_moods=dict(beat.acceptable_moods),
                optional_inform=list(beat.optional_inform),
            )
        )
    return chunks


def get_story_blueprint_catalog() -> dict[str, LongStoryBlueprint]:
    """Returns the catalog of 3,000-token (~6 x 500-token) synthetic story blueprints."""
    # 1. Political Intrigue: The Obsidian Signet Conspiracy (3K Edition)
    obsidian_3k = _build_six_chunk_family_blueprint(
        story_slug="obsidian_signet_3k",
        title="The Obsidian Signet Conspiracy (Extended 3K Edition)",
        genre="Political Fantasy Intrigue",
        description="A 3,000-token (6 x ~500-token) political conspiracy in a candlelit citadel testing all 6 Tiers.",
        protagonist=CharacterSeed(
            entity_id="char_elena",
            canonical_name="Elena",
            base_attributes={"title": "Chancellor", "gender": "F", "declension": "type_a"},
            initial_mood="calm",
            initial_location="loc_council",
            private_state={"secret_agenda": "expose_council_traitor"},
            aliases=["the Iron Chancellor"],
        ),
        commander=CharacterSeed(
            entity_id="char_marcus",
            canonical_name="Marcus",
            base_attributes={"title": "General", "gender": "M", "declension": "type_1"},
            initial_mood="confident",
            initial_location="loc_council",
            private_state={"secret_agenda": "protect_garrison_funds"},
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
            base_attributes={"title": "Treasurer", "gender": "M", "declension": "type_1"},
            initial_mood="nervous",
            initial_location="loc_council",
            private_state={"guilt": "forged_royal_seal"},
            aliases=["the young treasurer"],
        ),
        culprit_alias="the young treasurer",
        loc_main=LocationSeed("loc_council", "Council Chamber", "Candlelit chamber with a long oak table"),
        loc_secret=LocationSeed("loc_vault", "Archive Vault", "Subterranean stone vault behind an iron grate"),
        loc_out=LocationSeed("loc_balcony", "Windy Balcony", "High stone balcony overlooking the courtyard"),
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

    # 2. Hard Sci-Fi: Echoes of Chronos Station (3K Edition)
    chronos_3k = _build_six_chunk_family_blueprint(
        story_slug="chronos_station_3k",
        title="Echoes of Chronos Station (Extended 3K Edition)",
        genre="Hard Sci-Fi Orbital Thriller",
        description="A 3,000-token (6 x ~500-token) orbital reactor sabotage and neural-wipe mystery.",
        protagonist=CharacterSeed(
            entity_id="char_elena",
            canonical_name="Elena",
            base_attributes={"title": "Chief Science Officer", "gender": "F", "clearance": "omega"},
            initial_mood="calm",
            initial_location="loc_council",
            private_state={"secret_agenda": "trace_quantum_saboteur"},
            aliases=["the science director"],
        ),
        commander=CharacterSeed(
            entity_id="char_marcus",
            canonical_name="Marcus",
            base_attributes={"title": "Station Commander", "gender": "M", "clearance": "alpha"},
            initial_mood="confident",
            initial_location="loc_council",
            private_state={"secret_agenda": "prevent_orbital_quarantine"},
            aliases=["the veteran commander"],
        ),
        spy=CharacterSeed(
            entity_id="char_lyra",
            canonical_name="Lyra",
            base_attributes={"title": "Internal Security Operative", "gender": "F", "clearance": "shadow"},
            initial_mood="watchful",
            initial_location="loc_council",
            private_state={"true_loyalty": "orbital_intelligence"},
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
            base_attributes={"title": "Telemetry Specialist", "gender": "M", "clearance": "beta"},
            initial_mood="nervous",
            initial_location="loc_council",
            private_state={"guilt": "stole_chronometer_core"},
            aliases=["the young treasurer"],
        ),
        culprit_alias="the young treasurer",
        loc_main=LocationSeed("loc_council", "Council Chamber", "Orbital command deck overlooking the gas giant"),
        loc_secret=LocationSeed("loc_vault", "Archive Vault", "Sub-deck cryogenic data vault behind blast doors"),
        loc_out=LocationSeed("loc_balcony", "Windy Balcony", "Shielded observation gantry above the docking ring"),
        artifact=ArtifactSeed("item_signet", "Obsidian Signet", "char_julian"),
        protagonist_open_quote="Molim vas da pažljivo pregledate ove poverljive izveštaje pre nego što orbitalna straža zatvori kapije.",
        spy_open_quote="Ponizno vam donosim zapečaćene depeše sa severne granice koje zahtevaju vašu hitnu vojnu procenu.",
        protagonist_confront_quote="Prestani sa tim bednim lažima, izdajniče, jer znam da si sinoć ukrao crni pečat iz komore!",
        culprit_handoff_quote="Take this cursed ring and hide it deep inside the stone vault before the guards arrive!",
        spy_unmask_quote="Predaj mi sve lažne povelje odmah, Julijane, ili ćeš do zore biti u kraljevskoj tamnici!",
        protagonist_sarcasm_quote="Oh, what a wonderfully convenient tale of heroic vigilance, dear cousin.",
        commander_climax_quote="Kako se usuđuješ da obmanjuješ vojni savet dok držimo dokaze u rukama!",
        deception_believed_summary="Northern raiders broke into the annex and stole the Obsidian Signet while Julian defended the ledger.",
        flashback_summary="Ten years ago during the winter siege, Elena trusted Julian at the treaty signing.",
    )

    # 3. Gothic Mystery: The Crimson Masquerade (3K Edition)
    masquerade_3k = _build_six_chunk_family_blueprint(
        story_slug="crimson_masquerade_3k",
        title="The Crimson Masquerade (Extended 3K Edition)",
        genre="Gothic Venetian Mystery",
        description="A 3,000-token (6 x ~500-token) Venetian lagoon conspiracy during a midnight carnival storm.",
        protagonist=CharacterSeed(
            entity_id="char_elena",
            canonical_name="Elena",
            base_attributes={"title": "High Magistrate", "gender": "F", "house": "Valieri"},
            initial_mood="calm",
            initial_location="loc_council",
            private_state={"secret_agenda": "unmask_syndicate_forger"},
            aliases=["the Iron Chancellor"],
        ),
        commander=CharacterSeed(
            entity_id="char_marcus",
            canonical_name="Marcus",
            base_attributes={"title": "Fleet Admiral", "gender": "M", "house": "Contarini"},
            initial_mood="confident",
            initial_location="loc_council",
            private_state={"secret_agenda": "shield_armada_treasury"},
            aliases=["the old general"],
        ),
        spy=CharacterSeed(
            entity_id="char_lyra",
            canonical_name="Lyra",
            base_attributes={"title": "Cipher Inquisitor", "gender": "F", "house": "Tribunal"},
            initial_mood="watchful",
            initial_location="loc_council",
            private_state={"true_loyalty": "secret_tribunal"},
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
            base_attributes={"title": "Guild Bursar", "gender": "M", "house": "Valieri"},
            initial_mood="nervous",
            initial_location="loc_council",
            private_state={"guilt": "forged_doge_signet"},
            aliases=["the young treasurer"],
        ),
        culprit_alias="the young treasurer",
        loc_main=LocationSeed("loc_council", "Council Chamber", "Velvet-draped palazzo council hall above the grand canal"),
        loc_secret=LocationSeed("loc_vault", "Archive Vault", "Flooded stone reliquary vault beneath the palazzo"),
        loc_out=LocationSeed("loc_balcony", "Windy Balcony", "Rain-swept marble loggia overlooking the lagoon"),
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

    # 4. Locked-Room Detective Mystery (Distinct 5-Character, 4-Room, 2-Artifact Topology):
    veritas_3k = _build_veritas_locked_room_3k_blueprint()

    # 5. Subtext (Show-Don't-Tell) & Dynamic Entity Discovery Topology:
    subtext_3k = _build_subtext_intrigue_3k_blueprint()

    # 6. Long-Horizon Multi-Chapter Marathon (18 Chunks across 3 Chapters, ~9K-12K Tokens, 6 Characters, 5 Rooms, 2 Artifacts):
    aethelgard_12k = _build_aethelgard_chronicle_12k_blueprint()

    return {
        "obsidian_signet_3k": obsidian_3k,
        "chronos_station_3k": chronos_3k,
        "crimson_masquerade_3k": masquerade_3k,
        "veritas_locked_room_3k": veritas_3k,
        "subtext_intrigue_3k": subtext_3k,
        "aethelgard_chronicle_12k": aethelgard_12k,
    }

