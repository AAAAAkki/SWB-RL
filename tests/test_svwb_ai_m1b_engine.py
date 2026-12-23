"""Engine fixes needed by pack 9 cards (svwb-ai M1b).

- "At the end of your turn, Combo (X)" in-hand listeners see the Combo of the turn that is
  ending: the counter is reset right after TURN_ENDED is emitted, before queued listeners run.
- copy_random_enemy_deck_to_hand binds the cards it adds (Wolfraud: "Reduce their costs by 1").
- spend_mana: "Spend X play points to ..." (Sephie, Maven Convict); with fewer than X PP nothing happens.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from swb.db.repository import CardDefinition
from swb.engine.card_rules import CardRule, RuleBook, Trigger
from swb.engine.commands import EndTurn, PlayCard
from swb.engine.effects import Condition, ConditionType, CostChangeMode, EffectKind, EffectOperation, TargetKind
from swb.engine.events import EventType
from swb.engine.listeners import CardListenerDefinition, ListenerZone
from swb.engine.emblem import EventScope
from swb.engine.origin import CardOrigin
from swb.engine.resolution import GameConfig, GameEngine
from swb.engine.state import HandCard

WATCHER, CHEAP, COPIER, SPENDER = 701, 702, 703, 704


def _card(card_id: int, **overrides) -> CardDefinition:
    values = {
        "card_id": card_id,
        "card_set_id": 10000,
        "class_id": 1,
        "class_name": "精灵",
        "name": f"card-{card_id}",
        "cost": 1,
        "card_type": "随从",
        "attack": 1,
        "life": 1,
        "keywords": frozenset(),
        "support_level": "basic",
        "is_collectible": True,
    }
    values.update(overrides)
    return CardDefinition(**values)


def _engine() -> GameEngine:
    cheapen_at_turn_end = CardListenerDefinition(
        card_id=WATCHER,
        zone=ListenerZone.HAND,
        event=EventType.TURN_ENDED,
        event_scope=EventScope.OWNER_EVENT,
        conditions=(Condition(ConditionType.CONTROLLER_COMBO_AT_LEAST, value=2),),
        operations=(EffectOperation(EffectKind.CHANGE_COST, TargetKind.SELF, 1, mode=CostChangeMode.SUBTRACT),),
    )
    copy_and_discount = (
        EffectOperation(EffectKind.COPY_RANDOM_ENEMY_DECK_TO_HAND, TargetKind.OWN_LEADER, 3, target_key="copies"),
        EffectOperation(EffectKind.CHANGE_COST, TargetKind.PREVIOUS_TARGET, 1, target_key="copies", mode=CostChangeMode.SUBTRACT),
    )
    engine = GameEngine(
        [_card(1000 + i) for i in range(40)],
        [_card(2000 + i, cost=4) for i in range(40)],
        class_a=1,
        class_b=1,
        seed=5,
        rulebook=RuleBook(
            rules=(CardRule(COPIER, Trigger.PLAY, copy_and_discount),),
            listener_defs={WATCHER: (cheapen_at_turn_end,)},
        ),
        config=GameConfig(validate_invariants=True, starting_player=0),
    )
    engine.reset(seed=5)
    for player in engine.players:
        player.max_mana = player.mana = 10
        player.hand.clear()
        player.hand_entity_ids.clear()
    return engine


def _to_hand(engine: GameEngine, definition: CardDefinition) -> HandCard:
    card = HandCard(definition=definition, entity_id=engine.state.allocate_entity_id(), origin=CardOrigin.DECK)
    engine.players[0].hand.append(card)
    engine.players[0].hand_entity_ids.append(card.entity_id)
    return card


class TurnEndComboTests(unittest.TestCase):
    def _watch_turn(self, cards_played: int) -> int:
        engine = _engine()
        watcher = _to_hand(engine, _card(WATCHER, cost=4))
        for _ in range(cards_played):
            card = _to_hand(engine, _card(CHEAP))
            engine.apply(PlayCard(0, engine.players[0].hand.index(card)))
        engine.apply(EndTurn(0))
        return watcher.current_cost

    def test_in_hand_turn_end_listener_reads_combo_of_the_ending_turn(self):
        self.assertEqual(self._watch_turn(2), 3)

    def test_below_the_combo_threshold_nothing_happens(self):
        self.assertEqual(self._watch_turn(1), 4)


class CopyBindingTests(unittest.TestCase):
    def test_copied_enemy_deck_cards_can_be_bound_and_discounted(self):
        engine = _engine()
        spell = _to_hand(engine, _card(COPIER, card_type="法术", attack=None, life=None))
        engine.apply(PlayCard(0, engine.players[0].hand.index(spell)))
        copies = engine.players[0].hand
        self.assertEqual(len(copies), 3)
        self.assertTrue(all(card.current_cost == 3 for card in copies))  # enemy deck cards cost 4


class SpendManaTests(unittest.TestCase):
    def _cast_with(self, mana: int, *, extra_pp: bool = False) -> GameEngine:
        spend_then_draw = (
            EffectOperation(
                EffectKind.SPEND_MANA,
                TargetKind.OWN_LEADER,
                2,
                necromancy_operations=(EffectOperation(EffectKind.DRAW, TargetKind.OWN_LEADER, 1),),
            ),
        )
        engine = _engine()
        engine.rulebook = RuleBook(rules=(CardRule(SPENDER, Trigger.PLAY, spend_then_draw),))
        player = engine.players[0]
        player.mana = mana
        if extra_pp:  # Extra PP belongs to the second player: make player 0 second
            engine.state.first_player = 1
            first = engine.players[1]
            first.extra_pp_available = first.extra_pp_refresh_done = False
            first.extra_pp_uses = 0
            player.extra_pp_available = False
            player.extra_pp_active_turn = engine.turn
            player.extra_pp_pending = True
        spell = _to_hand(engine, _card(SPENDER, card_type="法术", attack=None, life=None))
        engine.apply(PlayCard(0, engine.players[0].hand.index(spell)))
        return engine

    def test_enough_play_points_are_spent_and_the_effect_happens(self):
        engine = self._cast_with(4)  # 1 for the spell, 2 spent
        self.assertEqual((engine.players[0].mana, len(engine.players[0].hand)), (1, 1))

    def test_too_few_play_points_mean_nothing_happens(self):
        engine = self._cast_with(2)
        self.assertEqual((engine.players[0].mana, len(engine.players[0].hand)), (1, 0))

    def test_spending_commits_a_pending_extra_pp_like_any_payment(self):
        engine = self._cast_with(3, extra_pp=True)  # 2 base PP + 1 provisional Extra PP
        player = engine.players[0]
        self.assertEqual((player.mana, len(player.hand)), (0, 1))
        self.assertEqual((player.extra_pp_pending, player.extra_pp_uses), (False, 1))

    def _load(self, operation: dict) -> RuleBook:
        with tempfile.TemporaryDirectory() as directory:
            rules = {"rules": [{"card_id": SPENDER, "trigger": "play", "operations": [operation]}]}
            Path(directory, "rules.json").write_text(json.dumps(rules), encoding="utf-8")
            return RuleBook.from_directory(directory)

    def test_json_needs_follow_ups_and_the_own_leader_target(self):
        follow_up = [{"kind": "draw", "target": "own_leader", "amount": 1}]
        (operation,) = self._load({"kind": "spend_mana", "target": "own_leader", "amount": 2, "operations": follow_up}).operations_for(SPENDER, Trigger.PLAY)
        self.assertEqual((operation.kind, operation.amount, len(operation.necromancy_operations)), (EffectKind.SPEND_MANA, 2, 1))
        with self.assertRaisesRegex(ValueError, "SPEND_MANA requires non-empty"):
            self._load({"kind": "spend_mana", "target": "own_leader", "amount": 2})
        with self.assertRaisesRegex(ValueError, "spend_mana requires the own_leader target"):
            self._load({"kind": "spend_mana", "target": "enemy_leader", "amount": 2, "operations": follow_up})


if __name__ == "__main__":
    unittest.main()
