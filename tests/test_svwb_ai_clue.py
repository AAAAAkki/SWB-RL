"""Clue (証拠) mechanic, banish trigger, stat swap, and attack/defense conditions (pack 10).

Official rules (Battle Tips; GameWith 「証拠」とは):
- Only one Clue amulet per field. A new one starts with 1 clue, banishes (消滅) your other
  Clue amulets and adds their clues to its own.
- At 0 clues the amulet is destroyed (破壊), so banish abilities do not trigger then.
- Engage works once per turn.
"""

from __future__ import annotations

import unittest

from swb.db.repository import CardDefinition
from swb.engine.card_rules import ActivationDefinition, CardRule, RuleBook, Trigger, _parse_operation
from swb.engine.commands import ActivateAmulet, EndTurn, PlayCard
from swb.engine.conditions import EvalContext, evaluate_condition, evaluate_expression
from swb.engine.effects import (
    Condition,
    ConditionType,
    EffectKind,
    EffectOperation,
    ExprType,
    TargetKind,
    ValueExpression,
)
from swb.engine.emblem import EventScope
from swb.engine.events import EventType
from swb.engine.listeners import CardListenerDefinition, EventCardFilter, ListenerZone
from swb.engine.origin import CardOrigin
from swb.engine.resolution import GameConfig, GameEngine
from swb.engine.state import Amulet, HandCard, Unit

CLUE = "证据"
CLUE_A, CLUE_B, PLAIN_AMULET, WATCHER = 501, 502, 503, 504


def _card(card_id: int, **overrides) -> CardDefinition:
    values = {
        "card_id": card_id,
        "card_set_id": 10000,
        "class_id": 2,
        "class_name": "皇家护卫",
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


def _amulet(card_id: int, *, clue: bool) -> CardDefinition:
    return _card(
        card_id,
        card_type="护符",
        attack=None,
        life=None,
        keywords=frozenset({"启动"}),
        tribe_id=21 if clue else 0,
        tribe_name=CLUE if clue else "",
    )


ENGAGE = (  # "Engage (1): Draw a card. Consume a clue."
    EffectOperation(EffectKind.DRAW, TargetKind.OWN_LEADER, 1),
    EffectOperation(EffectKind.CONSUME_CLUE, TargetKind.SELF, 1),
)
HEAL_ON_BANISH = (EffectOperation(EffectKind.HEAL_LEADER, TargetKind.OWN_LEADER, 2),)
SWAP_ON_CLUE_ENGAGE = CardListenerDefinition(  # "Activates in hand. Whenever you Engage a Clue amulet ..."
    card_id=WATCHER,
    zone=ListenerZone.HAND,
    event=EventType.AMULET_ACTIVATED,
    event_scope=EventScope.OWNER_EVENT,
    event_filter=EventCardFilter(tribe_name=CLUE),
    operations=(
        EffectOperation(EffectKind.SWAP_STATS, TargetKind.SELF),
        EffectOperation(EffectKind.BUFF_HAND_CARD, TargetKind.SELF, 1, 0),
    ),
)


def _engine() -> GameEngine:
    rulebook = RuleBook(
        rules=(
            CardRule(CLUE_A, Trigger.ACTIVATE, ENGAGE),
            CardRule(CLUE_A, Trigger.BANISHED, HEAL_ON_BANISH),
            CardRule(CLUE_B, Trigger.ACTIVATE, ENGAGE),
            CardRule(PLAIN_AMULET, Trigger.ACTIVATE, (EffectOperation(EffectKind.DRAW, TargetKind.OWN_LEADER, 1),)),
        ),
        activation_defs={cid: ActivationDefinition(cid, 1) for cid in (CLUE_A, CLUE_B, PLAIN_AMULET)},
        listener_defs={WATCHER: (SWAP_ON_CLUE_ENGAGE,)},
    )
    engine = GameEngine(
        [_card(1000 + i) for i in range(40)],
        [_card(2000 + i) for i in range(40)],
        class_a=2,
        class_b=2,
        seed=7,
        rulebook=rulebook,
        config=GameConfig(validate_invariants=True),
    )
    engine.reset(seed=7)
    for player in engine.players:
        player.max_mana = player.mana = 10
    return engine


def _to_hand(engine: GameEngine, definition: CardDefinition, player: int = 0) -> HandCard:
    card = HandCard(definition=definition, entity_id=engine.state.allocate_entity_id(), origin=CardOrigin.DECK)
    engine.players[player].hand.append(card)
    engine.players[player].hand_entity_ids.append(card.entity_id)
    return card


def _play(engine: GameEngine, definition: CardDefinition) -> Amulet:
    _to_hand(engine, definition)
    engine.apply(PlayCard(0, len(engine.players[0].hand) - 1))
    return next(e for e in engine.players[0].board if isinstance(e, Amulet) and e.definition.card_id == definition.card_id)


class ClueMechanicTests(unittest.TestCase):
    def test_new_clue_amulet_banishes_old_one_and_absorbs_its_clues(self):
        engine = _engine()
        first = _play(engine, _amulet(CLUE_A, clue=True))
        self.assertEqual(first.clue_count, 1)
        engine.players[0].health = 15

        second = _play(engine, _amulet(CLUE_B, clue=True))

        self.assertNotIn(first, engine.players[0].board)
        self.assertIn(first.definition, engine.players[0].banished)
        self.assertEqual(second.clue_count, 2)
        self.assertEqual(engine.players[0].health, 17)  # CLUE_A's banish ability fired
        ctx = EvalContext(controller=0, players=engine.players)
        self.assertEqual(evaluate_expression(ValueExpression(ExprType.CONTROLLER_CLUES), ctx), 2)

    def test_non_clue_amulets_do_not_get_clues_or_merge(self):
        engine = _engine()
        clue = _play(engine, _amulet(CLUE_A, clue=True))
        plain = _play(engine, _amulet(PLAIN_AMULET, clue=False))
        self.assertIsNone(plain.clue_count)
        self.assertIn(clue, engine.players[0].board)

    def test_engage_consumes_a_clue_and_destroys_at_zero_without_banish_ability(self):
        engine = _engine()
        amulet = _play(engine, _amulet(CLUE_A, clue=True))
        engine.players[0].health = 15
        hand_before = len(engine.players[0].hand)

        engine.apply(ActivateAmulet(0, amulet.entity_id))

        self.assertNotIn(amulet, engine.players[0].board)
        self.assertNotIn(amulet.definition, engine.players[0].banished)
        self.assertEqual(engine.players[0].health, 15)  # destroyed, not banished: no heal
        self.assertEqual(len(engine.players[0].hand), hand_before + 1)
        self.assertEqual(engine.players[0].clues_engaged_this_turn, 1)

    def test_engaged_clue_counter_is_per_turn(self):
        engine = _engine()
        amulet = _play(engine, _amulet(CLUE_A, clue=True))
        _play(engine, _amulet(CLUE_B, clue=True))  # merged: 2 clues, survives one Engage
        merged = next(e for e in engine.players[0].board if isinstance(e, Amulet) and e.clue_count)
        engine.apply(ActivateAmulet(0, merged.entity_id))
        condition = Condition(ConditionType.CONTROLLER_CLUES_ENGAGED_THIS_TURN_AT_LEAST, value=1)
        self.assertTrue(evaluate_condition(condition, EvalContext(controller=0, players=engine.players)))
        self.assertNotIn(ActivateAmulet(0, merged.entity_id), engine.legal_commands())  # once per turn

        engine.apply(EndTurn(0))
        engine.apply(EndTurn(1))

        self.assertEqual(engine.players[0].clues_engaged_this_turn, 0)
        self.assertFalse(evaluate_condition(condition, EvalContext(controller=0, players=engine.players)))
        self.assertEqual(merged.clue_count, 1)
        self.assertIsNot(amulet, merged)

    def test_hand_follower_swaps_stats_only_when_a_clue_amulet_is_engaged(self):
        engine = _engine()
        watcher = _to_hand(engine, _card(WATCHER, attack=2, life=1))
        plain = _play(engine, _amulet(PLAIN_AMULET, clue=False))
        engine.apply(ActivateAmulet(0, plain.entity_id))
        self.assertEqual((watcher.attack, watcher.life), (2, 1))

        clue = _play(engine, _amulet(CLUE_A, clue=True))
        engine.apply(ActivateAmulet(0, clue.entity_id))

        self.assertEqual((watcher.attack, watcher.life), (2, 2))  # swap to 1/2, then +1/+0


class ClueTargetingTests(unittest.TestCase):
    def test_opponent_effects_cannot_select_clue_amulets(self):
        from swb.engine.targeting import _is_unselectable_by_enemy_effects

        engine = _engine()
        clue = _play(engine, _amulet(CLUE_A, clue=True))
        plain = _play(engine, _amulet(PLAIN_AMULET, clue=False))
        self.assertTrue(_is_unselectable_by_enemy_effects(clue, 1, engine.players))
        self.assertFalse(_is_unselectable_by_enemy_effects(clue, 0, engine.players))
        self.assertFalse(_is_unselectable_by_enemy_effects(plain, 1, engine.players))


class AttackDefenseConditionTests(unittest.TestCase):
    def test_source_attack_compared_with_defense(self):
        engine = _engine()
        unit = Unit.summon(_card(700, attack=2, life=5), entity_id=engine.state.allocate_entity_id())
        engine.players[0].board.append(unit)
        ctx = EvalContext(controller=0, players=engine.players, source_entity_id=unit.entity_id)
        self.assertTrue(evaluate_condition(Condition(ConditionType.SOURCE_ATTACK_LESS_THAN_HEALTH), ctx))
        self.assertFalse(evaluate_condition(Condition(ConditionType.SOURCE_ATTACK_GREATER_THAN_HEALTH), ctx))


class RuleParserTests(unittest.TestCase):
    def test_new_operations_require_self_target(self):
        parsed = _parse_operation({"kind": "consume_clue", "target": "self", "amount": 1}, "test", 123)
        self.assertEqual((parsed.kind, parsed.amount), (EffectKind.CONSUME_CLUE, 1))
        for raw in (
            {"kind": "consume_clue", "target": "own_unit", "amount": 1},
            {"kind": "consume_clue", "target": "self", "amount": 0},
            {"kind": "swap_stats", "target": "own_unit"},
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                _parse_operation(raw, "test", 123)


if __name__ == "__main__":
    unittest.main()
