"""Trigger batches resolve only their own effects, then deaths are processed (svwb-ai).

Found by svwb-ai's random-deck acceptance (2026-12-28). An amulet's Engage destroyed the amulet and
then asked for a target. Destroying it stabilized the board, which resolved the "whenever you
Engage" crest; the crest's batch then drained the whole effect stack, including the amulet's
target step. So the choice was requested before the crest's damage was checked for deaths. The
follower it killed stayed on the board at 0 defense, was offered as a target, and failed the
invariant check.

Card listener, crest trigger and crest expiration batches now stop at the effect-stack depth they
started from, as Last Words batches already did. The outer effect continues after the stabilization
that removes the dead.
"""

from __future__ import annotations

import unittest

from swb.db.repository import CardDefinition
from swb.engine.card_rules import ActivationDefinition, CardRule, RuleBook, Trigger
from swb.engine.commands import ActivateAmulet
from swb.engine.effects import EffectKind, EffectOperation, TargetKind
from swb.engine.emblem import EmblemDefinition, EmblemTriggerRule
from swb.engine.origin import CardOrigin
from swb.engine.resolution import GameConfig, GameEngine
from swb.engine.state import Amulet, Unit

LENS = 701  # Engage: destroy this card; select an enemy follower and remove its Ward
CREST = EmblemDefinition(
    emblem_id="engage_shock",
    source_card_id=900,
    triggers=(
        EmblemTriggerRule(
            trigger="amulet_activated",
            operations=(EffectOperation(EffectKind.DAMAGE_UNIT, TargetKind.RANDOM_ENEMY_UNIT, 3),),
        ),
    ),
)


def _card(card_id: int, **overrides) -> CardDefinition:
    values = {
        "card_id": card_id,
        "card_set_id": 10000,
        "class_id": 3,
        "class_name": "巫师",
        "name": f"card-{card_id}",
        "cost": 1,
        "card_type": "随从",
        "attack": 1,
        "life": 3,
        "keywords": frozenset(),
        "support_level": "basic",
        "is_collectible": True,
    }
    values.update(overrides)
    return CardDefinition(**values)


def _engine() -> GameEngine:
    engage = (
        EffectOperation(EffectKind.DESTROY, TargetKind.SELF),
        EffectOperation(EffectKind.REMOVE_KEYWORD, TargetKind.ENEMY_UNIT, keyword="守护"),
    )
    engine = GameEngine(
        [_card(1000 + i) for i in range(40)],
        [_card(2000 + i) for i in range(40)],
        class_a=3,
        class_b=3,
        seed=3,
        rulebook=RuleBook(
            rules=(CardRule(LENS, Trigger.ACTIVATE, engage),),
            activation_defs={LENS: ActivationDefinition(LENS, 0)},
            emblem_defs={CREST.emblem_id: CREST},
        ),
        config=GameConfig(validate_invariants=True),
    )
    engine.reset(seed=3)
    for player in engine.players:
        player.max_mana = player.mana = 10
    return engine


class TriggerBatchDepthTests(unittest.TestCase):
    def test_follower_killed_by_a_crest_during_an_engage_is_gone_before_its_target_choice(self):
        engine = _engine()
        engine._add_emblem_to_player(0, CREST, source_card_id=900)
        lens = Amulet(
            definition=_card(LENS, card_type="护符", attack=None, life=None, keywords=frozenset({"启动"})),
            entity_id=engine.state.allocate_entity_id(),
            entered_turn=engine.turn,
            origin=CardOrigin.DECK,
        )
        engine.players[0].board.append(lens)
        foes = []
        for card_id in (3001, 3002):
            unit = Unit.summon(_card(card_id), entity_id=engine.state.allocate_entity_id())
            engine.players[1].board.append(unit)
            foes.append(unit)

        engine.apply(ActivateAmulet(0, lens.entity_id))  # invariants are checked after the command

        alive = [unit for unit in foes if unit in engine.players[1].board]
        self.assertEqual(len(alive), 1)  # the crest's 3 damage killed one 1/3 follower
        self.assertNotIn(lens, engine.players[0].board)
        choice = engine.state.pending_choice
        if choice is not None:  # the dead follower is not a legal target
            self.assertEqual([option.option_id for option in choice.options], [f"entity:{alive[0].entity_id}"])


if __name__ == "__main__":
    unittest.main()
