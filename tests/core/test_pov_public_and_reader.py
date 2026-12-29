from __future__ import annotations

from canonarc import POVSpec, RetrievalQuery, World
from canonarc.engine import Timeline
from canonarc.epistemics import ResolvedPOV
from canonarc.keys import alias_subject_key
from canonarc.models import AliasRecord, EntityRecord, POVView


def _world() -> tuple[World, Timeline]:
    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(
            entity_id="alice",
            canonical_name="Alice",
            private_state={"secret": "plans to betray the crown"},
        ),
        step=0,
    )
    tl.entities.register(
        EntityRecord(entity_id="bob", canonical_name="Bob"),
        step=0,
    )
    tl.entities.register(
        EntityRecord(
            entity_id="mordred",
            canonical_name="Mordred",
            private_state={"true_name": "Mordred"},
        ),
        aliases=[
            AliasRecord(
                alias="the bard",
                entity_id="mordred",
                kind="disguise",
                persona_name="The Bard",
            )
        ],
        step=0,
    )
    tl.entities.register(
        EntityRecord(entity_id="hidden_room", canonical_name="Hidden Room"),
        step=0,
    )
    tl.entities.register(
        EntityRecord(entity_id="market", canonical_name="Market"),
        step=0,
    )
    # Public fact about Alice, group-only secret about the hidden room.
    tl.epistemics.record_common_knowledge(
        step=1, public=True, target_type="entity", target_key="alice"
    )
    tl.epistemics.record_common_knowledge(
        step=1,
        group_members=["alice", "bob"],
        target_type="entity",
        target_key="hidden_room",
    )
    return world, tl


def test_public_and_reader_resolved_pov_stay_strictly_restricted() -> None:
    public = ResolvedPOV.from_spec(POVSpec.public(), default_visibility="open")
    assert public.scope_mode == "public"
    assert public.observer_chains == ()
    assert public.is_pov is True

    reader = ResolvedPOV.from_spec(POVSpec.reader(), default_visibility="closed")
    assert reader.scope_mode == "reader"
    assert reader.is_pov is True
    assert reader.observer_chains == (("__reader__",),)
    # The reader factory defaults to open visibility even if the world default is closed.
    assert reader.epistemic_default == "open"


def test_public_pov_matches_only_public_beliefs_and_redacts_secrets() -> None:
    world, tl = _world()
    ctx = tl.retrieve_context(
        2,
        RetrievalQuery(
            text="Alice met the bard at the market near the hidden room.",
            pov=POVSpec.public(),
            top_k_episodes=0,
        ),
    )
    assert isinstance(ctx.view, POVView)
    entity_ids = {entity.entity_id for entity in ctx.entities}
    by_id = {entity.entity_id: entity for entity in ctx.entities}
    assert "alice" in entity_ids
    assert "mordred" not in entity_ids
    assert "masked:mordred" in entity_ids
    assert "hidden_room" not in entity_ids
    # Closed public scope must not reveal untracked background facts either.
    assert "market" not in entity_ids
    assert by_id["alice"].private_state == {}
    assert by_id["masked:mordred"].private_state == {}

    # An open public view reveals untracked scenery but still hides explicit secrets.
    ctx_open = tl.retrieve_context(
        2,
        RetrievalQuery(
            text="Alice met the bard at the market near the hidden room.",
            pov=POVSpec.public(epistemic_default="open"),
            top_k_episodes=0,
        ),
    )
    open_ids = {entity.entity_id for entity in ctx_open.entities}
    assert "market" in open_ids
    assert "hidden_room" not in open_ids
    assert "masked:mordred" in open_ids
    assert "mordred" not in open_ids

    # Public revelation of the alias pierces the disguise for the public view.
    tl.epistemics.record_common_knowledge(
        step=2,
        public=True,
        target_type="alias",
        target_key=alias_subject_key("mordred", "the bard"),
    )
    ctx_revealed = tl.retrieve_context(
        3,
        RetrievalQuery(
            text="Alice met the bard at the market.",
            pov=POVSpec.public(),
            top_k_episodes=0,
        ),
    )
    revealed_by_id = {entity.entity_id: entity for entity in ctx_revealed.entities}
    assert "mordred" in revealed_by_id
    assert "masked:mordred" not in revealed_by_id
    assert revealed_by_id["mordred"].disguised_as == "The Bard"
    assert revealed_by_id["mordred"].private_state == {}
    world.close()


def test_reader_pov_preserves_dramatic_irony_until_revealed() -> None:
    world, tl = _world()
    ctx = tl.retrieve_context(
        2,
        RetrievalQuery(
            text="Alice met the bard at the market near the hidden room.",
            pov=POVSpec.reader(),
            top_k_episodes=0,
        ),
    )
    assert isinstance(ctx.view, POVView)
    entity_ids = {entity.entity_id for entity in ctx.entities}
    by_id = {entity.entity_id: entity for entity in ctx.entities}
    # Open reader scope sees narrated scenery but never the group secret.
    assert "market" in entity_ids
    assert "hidden_room" not in entity_ids
    assert "mordred" not in entity_ids
    assert "masked:mordred" in entity_ids
    assert by_id["masked:mordred"].canonical_name == "The Bard"
    assert by_id["alice"].private_state == {}
    assert by_id["masked:mordred"].private_state == {}

    # Only an explicit reader-chain alias belief pierces the disguise.
    tl.epistemics.record_belief(
        2,
        observer_chain=["__reader__"],
        target_type="alias",
        target_key=alias_subject_key("mordred", "the bard"),
    )
    ctx_revealed = tl.retrieve_context(
        3,
        RetrievalQuery(
            text="Alice met the bard at the market.",
            pov=POVSpec.reader(),
            top_k_episodes=0,
        ),
    )
    revealed_by_id = {entity.entity_id: entity for entity in ctx_revealed.entities}
    assert "mordred" in revealed_by_id
    assert "masked:mordred" not in revealed_by_id
    assert revealed_by_id["mordred"].disguised_as == "The Bard"
    assert revealed_by_id["mordred"].private_state == {}
    world.close()
