"""Damage to both leaders hits the effect owner's leader first; the first lethal hit decides (svwb-ai).

The official Balt Q&A (data/audits/combat_endgame_random_evidence.json, SWB-COMBAT-OFFICIAL-004):
with both leaders at 1, Balt's "deal 1 damage to both leaders" makes the crest holder's opponent
win. The holder's own leader takes the damage first, and that lethal hit ends the game before the
other leader is hit. Effects that target all_leaders used to hit both and call it a draw.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from swb.db.repository import CardDefinition
from swb.engine.card_rules import RuleBook
from swb.engine.commands import EndTurn, PlayCard
from swb.engine.origin import CardOrigin
from swb.engine.resolution import GameConfig, GameEngine
from swb.engine.state import HandCard

BOTH_LEADERS, FILLER = 821, 922


def _card(card_id: int, **overrides) -> CardDefinition:
    values = {
        "card_id": card_id,
        "card_set_id": 10000,
        "class_id": 5,
        "class_name": "梦魇",
        "name": f"card-{card_id}",
        "cost": 0,
        "card_type": "法术",
        "attack": None,
        "life": None,
        "keywords": frozenset(),
        "support_level": "basic",
        "is_collectible": True,
    }
    values.update(overrides)
    return CardDefinition(**values)


CARDS = {
    BOTH_LEADERS: _card(BOTH_LEADERS),
    FILLER: _card(FILLER, card_type="随从", attack=1, life=1),
}
RULES = {"rules": [
    {"card_id": BOTH_LEADERS, "trigger": "play", "operations": [
        {"kind": "damage_leader", "target": "all_leaders", "amount": 1}]},
]}


def _engine() -> GameEngine:
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "rules.json").write_text(json.dumps(RULES), encoding="utf-8")
        rulebook = RuleBook.from_directory(directory)
    engine = GameEngine(
        [CARDS[FILLER]] * 40,
        [CARDS[FILLER]] * 40,
        class_a=5,
        class_b=5,
        seed=3,
        rulebook=rulebook,
        card_resolver=CARDS.get,
        config=GameConfig(validate_invariants=True, starting_player=0),
    )
    engine.reset(seed=3)
    return engine


def _cast(engine: GameEngine, player: int) -> None:
    card = HandCard(definition=CARDS[BOTH_LEADERS], entity_id=engine.state.allocate_entity_id(), origin=CardOrigin.DECK)
    engine.players[player].hand.append(card)
    engine.players[player].hand_entity_ids.append(card.entity_id)
    engine.apply(PlayCard(player, engine.players[player].hand.index(card), "normal"))


class BothLeadersDamageTests(unittest.TestCase):
    def test_owner_leader_is_hit_first_and_its_death_ends_the_game(self):
        engine = _engine()
        engine.players[0].health = engine.players[1].health = 1
        _cast(engine, 0)
        self.assertEqual(engine.winner, 1)
        self.assertEqual((engine.players[0].health, engine.players[1].health), (0, 1))  # never hit

    def test_the_second_player_as_owner_also_takes_the_first_hit(self):
        engine = _engine()
        engine.apply(EndTurn(0))
        engine.players[0].health = engine.players[1].health = 1
        _cast(engine, 1)
        self.assertEqual(engine.winner, 0)
        self.assertEqual((engine.players[0].health, engine.players[1].health), (1, 0))

    def test_owner_survives_and_the_opponent_dies(self):
        engine = _engine()
        engine.players[0].health, engine.players[1].health = 5, 1
        _cast(engine, 0)
        self.assertEqual(engine.winner, 0)
        self.assertEqual((engine.players[0].health, engine.players[1].health), (4, 0))

    def test_without_lethal_both_leaders_are_hit(self):
        engine = _engine()
        engine.players[0].health = engine.players[1].health = 5
        _cast(engine, 0)
        self.assertIsNone(engine.winner)
        self.assertEqual((engine.players[0].health, engine.players[1].health), (4, 4))


if __name__ == "__main__":
    unittest.main()
