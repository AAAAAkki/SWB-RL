"""Engine primitives for Set 11 and the cards its current-meta decks use (svwb-ai).

- summon with "play_mode": summon a card in a crystallize mode's form (Filene, Whitefrost Cheer:
  "Summon a crystallized Filene").
- Condition controller_leader_damaged_this_turn (Hellhound's Snow Day), with the per-turn counter
  PlayerState.leader_damage_taken_this_turn.
- Condition controller_neutral_cards_in_hand_and_deck_at_least (Alice, Wonderland Festival).
- Condition controller_clues_at_least (Calamity in Custody: "Consume 2 clues to ...").
- Expression emblem_countdown: the count of the crest whose trigger resolves (Lecia & Nano).
- Crest trigger leader_damaged: the crest owner's leader (owner_event) took damage (Vania).
- Effect grant_attack_ability: give a follower a Strike ability (Albert, Frosted Lightning).
- consume_clue on all_own_amulets: "Consume 2 clues to ..." from a card other than the Clue
  (Calamity in Custody); non-Clue amulets are skipped.
- change_deck_cost honours cost_min/cost_max: "cards in your deck that cost 6 or more"
  (Fennie, Legendary Phoenix).
- summon_copy self after the source left play: a granted "Last Words: Summon a copy of this card"
  (Reaper's Due) copies the card the follower was.
- card_played listeners match the type a card was played as: Crystallize plays an amulet and
  Accelerate a spell, so "whenever you play a follower" ignores them (Gabriel, Charitable Angel).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from swb.db.repository import CardDefinition
from swb.engine.card_rules import RuleBook
from swb.engine.commands import ActivateAmulet, Attack, Choose, EndTurn, PlayCard
from swb.engine.origin import CardOrigin
from swb.engine.resolution import GameConfig, GameEngine
from swb.engine.state import CLUE_TRIBE_NAME, Amulet, HandCard, Unit

CRYSTAL, SUMMONER, IF_HURT, SELF_HIT, IF_NEUTRAL, IF_CLUES, COUNT_CREST, HURT_CREST, STRIKER, ENEMY_HIT = range(801, 811)
CONSUMER, DECK_SETTER, REAPER, FOLLOWER_WATCH, AMULET_WATCH = range(811, 816)
NEUTRAL, RUNE, TARGET, BIG = 901, 902, 903, 904


def _card(card_id: int, **overrides) -> CardDefinition:
    values = {
        "card_id": card_id,
        "card_set_id": 10000,
        "class_id": 3,
        "class_name": "巫师",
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
    CRYSTAL: _card(CRYSTAL, card_type="随从", cost=4, attack=4, life=4),
    NEUTRAL: _card(NEUTRAL, class_id=0, class_name="中立", card_type="随从", attack=1, life=1),
    RUNE: _card(RUNE, card_type="随从", attack=1, life=1),
    TARGET: _card(TARGET, card_type="随从", attack=1, life=9),
    BIG: _card(BIG, card_type="随从", cost=8, attack=1, life=1),
    **{cid: _card(cid) for cid in (SUMMONER, IF_HURT, SELF_HIT, IF_NEUTRAL, IF_CLUES, COUNT_CREST, HURT_CREST, STRIKER, ENEMY_HIT)},
    **{cid: _card(cid) for cid in (CONSUMER, DECK_SETTER, REAPER)},
    **{cid: _card(cid, card_type="随从", attack=1, life=1) for cid in (FOLLOWER_WATCH, AMULET_WATCH)},
}
DRAW = {"kind": "draw", "target": "own_leader", "amount": 1}
RULES = {
    "rules": [
        {"card_id": CRYSTAL, "trigger": "fanfare", "operations": [],
         "play_modes": [{"id": "crystallize_2", "type": "crystallize", "cost": 2, "resulting_card_type": "护符", "operations": []}]},
        {"card_id": CRYSTAL, "trigger": "activate", "operations": [{"kind": "destroy", "target": "self"}, DRAW]},
        {"card_id": SUMMONER, "trigger": "play", "operations": [{"kind": "summon", "target": "own_leader", "card_id": CRYSTAL, "play_mode": "crystallize_2"}]},
        {"card_id": IF_HURT, "trigger": "play", "operations": [{**DRAW, "conditions": [{"type": "controller_leader_damaged_this_turn"}]}]},
        {"card_id": SELF_HIT, "trigger": "play", "operations": [{"kind": "damage_leader", "target": "own_leader", "amount": 1}]},
        {"card_id": ENEMY_HIT, "trigger": "play", "operations": [{"kind": "damage_leader", "target": "enemy_leader", "amount": 1}]},
        {"card_id": IF_NEUTRAL, "trigger": "play", "operations": [{**DRAW, "conditions": [{"type": "controller_neutral_cards_in_hand_and_deck_at_least", "value": 3}]}]},
        {"card_id": IF_CLUES, "trigger": "play", "operations": [{**DRAW, "conditions": [{"type": "controller_clues_at_least", "value": 2}]}]},
        {"card_id": COUNT_CREST, "trigger": "play", "operations": [{"kind": "gain_emblem", "target": "own_leader", "emblem_id": "count_shock"}]},
        {"card_id": HURT_CREST, "trigger": "play", "operations": [{"kind": "gain_emblem", "target": "own_leader", "emblem_id": "hurt_watch"}]},
        {"card_id": STRIKER, "trigger": "play", "operations": [{"kind": "grant_attack_ability", "target": "own_unit", "operations": [
            {"kind": "damage_unit", "target": "all_enemy_units", "amount": {"type": "source_attack"}}]}]},
        {"card_id": CONSUMER, "trigger": "play", "operations": [{"kind": "consume_clue", "target": "all_own_amulets", "amount": 2}]},
        {"card_id": DECK_SETTER, "trigger": "play", "operations": [
            {"kind": "change_deck_cost", "target": "own_leader", "amount": 5, "mode": "set", "cost_min": 6}]},
        {"card_id": REAPER, "trigger": "play", "operations": [{"kind": "grant_last_words", "target": "own_unit", "requires_target": True,
                                                               "operations": [{"kind": "summon_copy", "target": "self"}]}]},
    ],
    "activations": [{"card_id": CRYSTAL, "cost": 0}],
    "listeners": [
        {"card_id": FOLLOWER_WATCH, "zone": "board", "event": "card_played", "event_scope": "owner_event", "source_relation": "other",
         "event_filter": {"card_type": "随从"}, "operations": [{"kind": "add_keyword", "target": "event_source", "keyword": "突进"}]},
        {"card_id": AMULET_WATCH, "zone": "board", "event": "card_played", "event_scope": "owner_event", "source_relation": "other",
         "event_filter": {"card_type": "护符"}, "operations": [DRAW]},
    ],
    "emblems": [
        {"id": "count_shock", "source_card_id": COUNT_CREST, "stacking": "allow", "countdown": 3, "triggers": [
            {"trigger": "turn_end", "turn_scope": "owner_turn", "operations": [
                {"kind": "damage_leader", "target": "enemy_leader", "amount": {"type": "emblem_countdown"}}]}]},
        {"id": "hurt_watch", "source_card_id": HURT_CREST, "stacking": "allow", "triggers": [
            {"trigger": "leader_damaged", "event_scope": "owner_event", "turn_scope": "owner_turn", "operations": [DRAW]}]},
    ],
}


def _engine(deck_card: int = RUNE) -> GameEngine:
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "rules.json").write_text(json.dumps(RULES), encoding="utf-8")
        rulebook = RuleBook.from_directory(directory)
    engine = GameEngine(
        [CARDS[deck_card]] * 40,
        [CARDS[RUNE]] * 40,
        class_a=3,
        class_b=3,
        seed=5,
        rulebook=rulebook,
        card_resolver=CARDS.get,
        config=GameConfig(validate_invariants=True, starting_player=0),
    )
    engine.reset(seed=5)
    for player in engine.players:
        player.max_mana = player.mana = 10
        player.hand.clear()
        player.hand_entity_ids.clear()
    return engine


def _play(engine: GameEngine, card_id: int) -> None:
    card = HandCard(definition=CARDS[card_id], entity_id=engine.state.allocate_entity_id(), origin=CardOrigin.DECK)
    engine.players[0].hand.append(card)
    engine.players[0].hand_entity_ids.append(card.entity_id)
    engine.apply(PlayCard(0, engine.players[0].hand.index(card), "normal"))


def _unit(engine: GameEngine, player: int, card_id: int) -> Unit:
    unit = Unit.summon(CARDS[card_id], entity_id=engine.state.allocate_entity_id())
    engine.players[player].board.append(unit)
    return unit


class SummonCrystallizedTests(unittest.TestCase):
    def test_summon_in_a_crystallize_mode_makes_the_amulet_form(self):
        engine = _engine()
        _play(engine, SUMMONER)
        (amulet,) = engine.players[0].board
        self.assertIsInstance(amulet, Amulet)
        self.assertEqual((amulet.definition.card_id, amulet.play_mode_id, amulet.countdown), (CRYSTAL, "crystallize_2", None))
        engine.apply(ActivateAmulet(0, amulet.entity_id))  # its Engage destroys it and draws
        self.assertEqual((len(engine.players[0].board), len(engine.players[0].hand)), (0, 1))

    def test_play_mode_must_name_a_crystallize_mode_of_the_card(self):
        bad = {"rules": [{"card_id": SUMMONER, "trigger": "play", "operations": [{"kind": "draw", "target": "own_leader", "amount": 1, "play_mode": "x"}]}]}
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "rules.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "play_mode"):
                RuleBook.from_directory(directory)


class ConditionTests(unittest.TestCase):
    def test_leader_damaged_this_turn_counts_only_this_turn(self):
        engine = _engine()
        _play(engine, IF_HURT)
        self.assertEqual(len(engine.players[0].hand), 0)
        _play(engine, SELF_HIT)
        _play(engine, IF_HURT)
        self.assertEqual(len(engine.players[0].hand), 1)
        engine.apply(EndTurn(0))
        engine.apply(EndTurn(1))
        hand_before = len(engine.players[0].hand)
        _play(engine, IF_HURT)  # a new turn: no damage yet
        self.assertEqual(len(engine.players[0].hand), hand_before)

    def test_neutral_cards_in_hand_and_deck(self):
        rune_deck, neutral_deck = _engine(RUNE), _engine(NEUTRAL)
        _play(rune_deck, IF_NEUTRAL)
        _play(neutral_deck, IF_NEUTRAL)
        self.assertEqual((len(rune_deck.players[0].hand), len(neutral_deck.players[0].hand)), (0, 1))

    def test_clues_at_least(self):
        for clues, drawn in ((1, 0), (2, 1)):
            engine = _engine()
            clue = Amulet(
                definition=_card(990, card_type="护符", tribe_name=CLUE_TRIBE_NAME),
                entity_id=engine.state.allocate_entity_id(),
                entered_turn=engine.turn,
                origin=CardOrigin.DECK,
                clue_count=clues,
            )
            engine.players[0].board.append(clue)
            _play(engine, IF_CLUES)
            self.assertEqual(len(engine.players[0].hand), drawn, clues)


class CrestTests(unittest.TestCase):
    def test_emblem_countdown_is_the_resolving_crests_count(self):
        engine = _engine()
        _play(engine, COUNT_CREST)
        enemy = engine.players[1]
        before = enemy.health
        engine.apply(EndTurn(0))  # turn end: X = 3
        self.assertEqual(before - enemy.health, 3)

    def test_leader_damaged_triggers_only_for_the_owners_leader(self):
        engine = _engine()
        _play(engine, HURT_CREST)
        _play(engine, ENEMY_HIT)
        self.assertEqual(len(engine.players[0].hand), 0)
        _play(engine, SELF_HIT)
        self.assertEqual(len(engine.players[0].hand), 1)


class GrantedStrikeTests(unittest.TestCase):
    def test_granted_strike_runs_when_the_follower_attacks(self):
        engine = _engine()
        striker = _unit(engine, 0, TARGET)
        striker.set_stats(attack=3, health=9)
        striker.can_attack = True
        striker.attacks_remaining = 1
        foes = [_unit(engine, 1, TARGET), _unit(engine, 1, TARGET)]
        _play(engine, STRIKER)
        if engine.state.pending_choice is not None:  # the only allied follower may be chosen automatically
            engine.apply(Choose(0, f"entity:{striker.entity_id}"))
        self.assertEqual(len(striker.granted_attack_abilities), 1)
        engine.apply(Attack(0, striker.entity_id, None))  # attacking the leader: the Strike still hits followers
        self.assertEqual([foe.health for foe in foes], [6, 6])


class ClueDeckAndCopyTests(unittest.TestCase):
    def test_consume_clue_from_another_card_uses_only_the_clue_amulet(self):
        engine = _engine()
        board = engine.players[0].board
        other = Amulet(definition=_card(991, card_type="护符"), entity_id=engine.state.allocate_entity_id(),
                       entered_turn=engine.turn, origin=CardOrigin.DECK)
        clue = Amulet(definition=_card(990, card_type="护符", tribe_name=CLUE_TRIBE_NAME), entity_id=engine.state.allocate_entity_id(),
                      entered_turn=engine.turn, origin=CardOrigin.DECK, clue_count=3)
        board.extend([other, clue])
        _play(engine, CONSUMER)
        self.assertEqual(clue.clue_count, 1)
        _play(engine, CONSUMER)  # 1 - 2: no clues left, so the Clue is destroyed
        self.assertEqual(board, [other])

    def test_change_deck_cost_only_touches_cards_within_the_cost_bounds(self):
        engine = _engine()
        engine.players[0].deck[:] = [CARDS[RUNE], CARDS[BIG]]
        _play(engine, DECK_SETTER)
        self.assertEqual([getattr(card, "current_cost", card.cost) for card in engine.players[0].deck], [0, 5])

    def test_granted_last_words_summon_a_copy_of_the_card_that_left_play(self):
        engine = _engine()
        unit = _unit(engine, 0, TARGET)
        unit.set_stats(attack=5, health=5)  # the copy is the plain card, not this body
        _play(engine, REAPER)
        if engine.state.pending_choice is not None:
            engine.apply(Choose(0, f"entity:{unit.entity_id}"))
        engine._attempt_effect_destroy_unit(unit, controller=1, source_entity_id=None, source_card_id=None)
        engine._stabilize()
        (copy,) = engine.players[0].board
        self.assertIsNot(copy, unit)
        self.assertEqual((copy.definition.card_id, copy.attack, copy.health), (TARGET, 1, 9))


class PlayedAsTypeTests(unittest.TestCase):
    def test_a_crystallized_follower_is_an_amulet_for_play_listeners(self):
        engine = _engine()
        follower_watch, amulet_watch = _unit(engine, 0, FOLLOWER_WATCH), _unit(engine, 0, AMULET_WATCH)
        engine.players[0].mana = 2  # Crystallize is offered when the normal cost (4) is unaffordable
        card = HandCard(definition=CARDS[CRYSTAL], entity_id=engine.state.allocate_entity_id(), origin=CardOrigin.DECK)
        engine.players[0].hand.append(card)
        engine.players[0].hand_entity_ids.append(card.entity_id)
        engine.apply(PlayCard(0, 0, "crystallize_2"))  # used to raise: Rush aimed at the amulet
        crystal = engine.players[0].board[-1]
        self.assertIsInstance(crystal, Amulet)
        self.assertEqual([c.definition.card_id for c in engine.players[0].hand], [RUNE])  # the amulet listener drew
        self.assertFalse(follower_watch.has_keyword("突进") or amulet_watch.has_keyword("突进"))


if __name__ == "__main__":
    unittest.main()
