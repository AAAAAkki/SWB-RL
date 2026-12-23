"""Engage bookkeeping for any amulet, and crests that step through ability sequences (pack 10).

- "If you've Engaged an amulet this turn" counts every amulet, not only Clue amulets.
- Crest triggers see their own activation count, so "activate an ability that hasn't been
  activated yet in sequence" crests (e.g. Noeinhowell's Interrogation) can branch on it.
"""

from __future__ import annotations

import unittest

from swb.db.repository import CardDefinition
from swb.engine.card_rules import ActivationDefinition, CardRule, RuleBook, Trigger
from swb.engine.commands import ActivateAmulet, EndTurn
from swb.engine.conditions import EvalContext, evaluate_condition
from swb.engine.effects import Condition, ConditionType, EffectKind, EffectOperation, TargetKind
from swb.engine.emblem import EmblemDefinition, EmblemTriggerRule
from swb.engine.origin import CardOrigin
from swb.engine.resolution import GameConfig, GameEngine
from swb.engine.state import Amulet

AMULETS = (601, 602, 603)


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


def _engine(emblem_defs: dict[str, EmblemDefinition] | None = None) -> GameEngine:
    draw = (EffectOperation(EffectKind.DRAW, TargetKind.OWN_LEADER, 1),)
    engine = GameEngine(
        [_card(1000 + i) for i in range(40)],
        [_card(2000 + i) for i in range(40)],
        class_a=3,
        class_b=3,
        seed=3,
        rulebook=RuleBook(
            rules=tuple(CardRule(cid, Trigger.ACTIVATE, draw) for cid in AMULETS),
            activation_defs={cid: ActivationDefinition(cid, 0) for cid in AMULETS},
            emblem_defs=emblem_defs,
        ),
        config=GameConfig(validate_invariants=True),
    )
    engine.reset(seed=3)
    for player in engine.players:
        player.max_mana = player.mana = 10
    return engine


def _place(engine: GameEngine, card_id: int) -> Amulet:
    amulet = Amulet(
        definition=_card(card_id, card_type="护符", attack=None, life=None, keywords=frozenset({"启动"})),
        entity_id=engine.state.allocate_entity_id(),
        entered_turn=engine.turn,
        origin=CardOrigin.DECK,
    )
    engine.players[0].board.append(amulet)
    return amulet


class AnyAmuletEngageTests(unittest.TestCase):
    def test_counter_counts_every_amulet_and_resets_each_turn(self):
        engine = _engine()
        for card_id in AMULETS[:2]:
            engine.apply(ActivateAmulet(0, _place(engine, card_id).entity_id))
        player = engine.players[0]
        self.assertEqual((player.amulets_engaged_this_turn, player.clues_engaged_this_turn), (2, 0))
        condition = Condition(ConditionType.CONTROLLER_AMULETS_ENGAGED_THIS_TURN_AT_LEAST, value=2)
        self.assertTrue(evaluate_condition(condition, EvalContext(controller=0, players=engine.players)))

        engine.apply(EndTurn(0))
        engine.apply(EndTurn(1))

        self.assertEqual(player.amulets_engaged_this_turn, 0)
        self.assertFalse(evaluate_condition(condition, EvalContext(controller=0, players=engine.players)))


class CrestSequenceTests(unittest.TestCase):
    def test_crest_trigger_steps_through_its_abilities_then_removes_itself(self):
        def step(count: int, *extra: EffectOperation) -> EffectOperation:
            return EffectOperation(
                EffectKind.CONDITIONAL,
                TargetKind.OWN_LEADER,
                conditions=(Condition(ConditionType.LISTENER_ACTIVATION_COUNT_EQUALS, value=count),),
                then_operations=(EffectOperation(EffectKind.HEAL_LEADER, TargetKind.OWN_LEADER, count), *extra),
            )

        crest = EmblemDefinition(
            emblem_id="sequence",
            source_card_id=900,
            triggers=(
                EmblemTriggerRule(
                    trigger="amulet_activated",
                    max_activations=3,
                    operations=(
                        step(1),
                        step(2),
                        step(3, EffectOperation(EffectKind.REMOVE_EMBLEM, TargetKind.OWN_LEADER, emblem_id="sequence")),
                    ),
                ),
            ),
        )
        engine = _engine({crest.emblem_id: crest})
        engine._add_emblem_to_player(0, crest, source_card_id=900)
        engine.players[0].health = 10

        healths = []
        for card_id in AMULETS:
            engine.apply(ActivateAmulet(0, _place(engine, card_id).entity_id))
            healths.append(engine.players[0].health)

        self.assertEqual(healths, [11, 13, 16])  # heal 1, then 2, then 3
        self.assertFalse(any(e.emblem_id == "sequence" for e in engine.players[0].emblems))


if __name__ == "__main__":
    unittest.main()
