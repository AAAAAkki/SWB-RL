"""Filters needed by pack 9-10 Abyss cards (svwb-ai M1b).

- ``has_last_words`` board filter: "an allied card with Last Words" (Istyndet vs. Mitilykket's
  crest). Printed Last Words count unless removed; granted Last Words count; amulets keep theirs.
- ``leave_causes`` listener event filter: "whenever an allied card is banished from the field"
  (Nocturne) listens to entity_left_play and checks the event's cause.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from swb.db.repository import CardDefinition
from swb.engine.card_rules import CardRule, RuleBook, Trigger
from swb.engine.commands import PlayCard
from swb.engine.effects import BoardFilter, EffectKind, EffectOperation, TargetKind, entity_has_last_words
from swb.engine.emblem import EventScope
from swb.engine.events import EventType
from swb.engine.listeners import CardListenerDefinition, EventCardFilter, ListenerZone
from swb.engine.origin import CardOrigin
from swb.engine.resolution import GameConfig, GameEngine
from swb.engine.state import Amulet, HandCard, Unit

LAST_WORDS_UNIT, PLAIN_UNIT, LAST_WORDS_AMULET, PLAIN_AMULET = 801, 802, 803, 804
WATCHER, VICTIM, BANISH_SPELL, DESTROY_SPELL, PURGE_SPELL = 811, 812, 813, 814, 815


def _card(card_id: int, **overrides) -> CardDefinition:
    values = {
        "card_id": card_id,
        "card_set_id": 10000,
        "class_id": 5,
        "class_name": "死灵法师",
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


def _amulet_card(card_id: int, keywords: frozenset[str] = frozenset()) -> CardDefinition:
    return _card(card_id, card_type="护符", attack=None, life=None, keywords=keywords)


def _spell_card(card_id: int) -> CardDefinition:
    return _card(card_id, card_type="法术", attack=None, life=None)


def _engine(rulebook: RuleBook) -> GameEngine:
    engine = GameEngine(
        [_card(1000 + i) for i in range(40)],
        [_card(2000 + i) for i in range(40)],
        class_a=5,
        class_b=5,
        seed=7,
        rulebook=rulebook,
        config=GameConfig(validate_invariants=True, starting_player=0),
    )
    engine.reset(seed=7)
    for player in engine.players:
        player.max_mana = player.mana = 10
        player.hand.clear()
        player.hand_entity_ids.clear()
    return engine


def _unit(engine: GameEngine, definition: CardDefinition) -> Unit:
    unit = Unit.summon(definition, entity_id=engine.state.allocate_entity_id())
    engine.players[0].board.append(unit)
    return unit


def _amulet(engine: GameEngine, definition: CardDefinition) -> Amulet:
    amulet = Amulet(
        definition=definition,
        entity_id=engine.state.allocate_entity_id(),
        entered_turn=engine.turn,
        origin=CardOrigin.DECK,
    )
    engine.players[0].board.append(amulet)
    return amulet


def _cast(engine: GameEngine, definition: CardDefinition) -> None:
    card = HandCard(definition=definition, entity_id=engine.state.allocate_entity_id(), origin=CardOrigin.DECK)
    engine.players[0].hand.append(card)
    engine.players[0].hand_entity_ids.append(card.entity_id)
    engine.apply(PlayCard(0, engine.players[0].hand.index(card)))


class HasLastWordsFilterTests(unittest.TestCase):
    def setUp(self):
        self.engine = _engine(RuleBook())

    def test_printed_last_words_count_until_removed(self):
        unit = _unit(self.engine, _card(LAST_WORDS_UNIT, keywords=frozenset({"谢幕曲"})))
        self.assertTrue(entity_has_last_words(unit))
        unit.remove_last_words()
        self.assertFalse(entity_has_last_words(unit))

    def test_ability_removal_clears_last_words(self):
        unit = _unit(self.engine, _card(LAST_WORDS_UNIT, keywords=frozenset({"谢幕曲"})))
        unit.remove_all_abilities()
        self.assertFalse(entity_has_last_words(unit))

    def test_granted_last_words_count(self):
        unit = _unit(self.engine, _card(PLAIN_UNIT))
        self.assertFalse(entity_has_last_words(unit))
        unit.granted_last_words.append((EffectOperation(EffectKind.DRAW, TargetKind.OWN_LEADER, 1),))
        self.assertTrue(entity_has_last_words(unit))

    def test_amulets_use_their_printed_keywords(self):
        with_last_words = _amulet(self.engine, _amulet_card(LAST_WORDS_AMULET, frozenset({"谢幕曲"})))
        plain = _amulet(self.engine, _amulet_card(PLAIN_AMULET))
        board_filter = BoardFilter(has_last_words=True)
        self.assertTrue(board_filter.matches_entity(with_last_words))
        self.assertFalse(board_filter.matches_entity(plain))
        self.assertTrue(BoardFilter(has_last_words=False).matches_entity(plain))

    def test_random_destroy_only_picks_cards_with_last_words(self):
        destroy_one = (
            EffectOperation(
                EffectKind.DESTROY,
                TargetKind.RANDOM_OWN_BOARD,
                0,
                board_filter=BoardFilter(has_last_words=True),
            ),
        )
        engine = _engine(RuleBook(rules=(CardRule(DESTROY_SPELL, Trigger.PLAY, destroy_one),)))
        plain = _unit(engine, _card(PLAIN_UNIT))
        removed = _unit(engine, _card(LAST_WORDS_UNIT, keywords=frozenset({"谢幕曲"})))
        removed.remove_last_words()
        amulet = _amulet(engine, _amulet_card(LAST_WORDS_AMULET, frozenset({"谢幕曲"})))
        _cast(engine, _spell_card(DESTROY_SPELL))
        self.assertEqual(
            [entity.entity_id for entity in engine.players[0].board],
            [plain.entity_id, removed.entity_id],
        )
        self.assertNotIn(amulet, engine.players[0].board)


class LeaveCauseListenerTests(unittest.TestCase):
    def _engine(self) -> GameEngine:
        draw_on_banish = CardListenerDefinition(
            card_id=WATCHER,
            zone=ListenerZone.BOARD,
            event=EventType.ENTITY_LEFT_PLAY,
            event_scope=EventScope.OWNER_EVENT,
            event_filter=EventCardFilter(leave_causes=("banish",)),
            operations=(EffectOperation(EffectKind.DRAW, TargetKind.OWN_LEADER, 1),),
        )
        victims = BoardFilter(card_id=VICTIM)
        return _engine(
            RuleBook(
                rules=(
                    CardRule(BANISH_SPELL, Trigger.PLAY, (EffectOperation(EffectKind.BANISH, TargetKind.ALL_OWN_UNITS, 0, board_filter=victims),)),
                    CardRule(DESTROY_SPELL, Trigger.PLAY, (EffectOperation(EffectKind.DESTROY, TargetKind.ALL_OWN_UNITS, 0, board_filter=victims),)),
                ),
                listener_defs={WATCHER: (draw_on_banish,)},
            )
        )

    def _hand_after(self, spell: int) -> int:
        engine = self._engine()
        _unit(engine, _card(WATCHER))
        _unit(engine, _card(VICTIM))
        _cast(engine, _spell_card(spell))
        self.assertEqual([unit.definition.card_id for unit in engine.players[0].board], [WATCHER])
        return len(engine.players[0].hand)

    def test_banish_from_the_field_triggers(self):
        self.assertEqual(self._hand_after(BANISH_SPELL), 1)

    def test_destroy_does_not_trigger(self):
        self.assertEqual(self._hand_after(DESTROY_SPELL), 0)


class LeaveFilterParsingTests(unittest.TestCase):
    def _load(self, payload: dict) -> RuleBook:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "rules.json").write_text(json.dumps(payload), encoding="utf-8")
            return RuleBook.from_directory(directory)

    @staticmethod
    def _listener(event: str, event_filter: dict) -> dict:
        return {
            "listeners": [
                {
                    "card_id": WATCHER,
                    "zone": "board",
                    "event": event,
                    "event_scope": "owner_event",
                    "event_filter": event_filter,
                    "operations": [{"kind": "draw", "target": "own_leader", "amount": 1}],
                }
            ]
        }

    def test_json_rules_parse_both_filters(self):
        rulebook = self._load(
            {
                **self._listener("entity_left_play", {"leave_causes": ["banish", "earth_sigil_merge"]}),
                "rules": [
                    {
                        "card_id": PURGE_SPELL,
                        "trigger": "play",
                        "operations": [
                            {
                                "kind": "conditional",
                                "conditions": [{"type": "controller_board_has", "has_last_words_filter": True}],
                                "then": [{"kind": "destroy", "target": "random_own_board", "target_has_last_words_filter": True}],
                            }
                        ],
                    }
                ],
            }
        )
        (listener,) = rulebook.listeners_for(WATCHER)
        self.assertEqual(listener.event_filter.leave_causes, ("banish", "earth_sigil_merge"))
        (conditional,) = rulebook.operations_for(PURGE_SPELL, Trigger.PLAY)
        self.assertTrue(conditional.conditions[0].board_filter.has_last_words)
        self.assertTrue(conditional.then_operations[0].board_filter.has_last_words)

    def test_leave_causes_need_an_entity_left_play_listener(self):
        with self.assertRaisesRegex(ValueError, "leave_causes"):
            self._load(self._listener("follower_destroyed", {"leave_causes": ["banish"]}))

    def test_unknown_leave_cause_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "leave_causes"):
            self._load(self._listener("entity_left_play", {"leave_causes": ["vanished"]}))


if __name__ == "__main__":
    unittest.main()
