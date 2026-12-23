"""Snapshots must not capture methods bound to the engine (svwb-ai, found while replaying records).

The engine stores two of its own bound methods as attributes (the ability host's trigger hooks).
Pickling them pickled the whole engine, and restore() rebound them to that unpickled copy, so after
any restore or clone, structured Attack/Clash triggers ran on the copy instead of the engine. The
copy shares the game state (pickle memo), so the damage still landed, but the copy's per-command
bookkeeping was used: the trigger's events were missing from the transition and the super-evolution
attack bonus was lost. Snapshots also shrank (1.2 MB to 16 KB on turn 1): they no longer carry the
engine's static data, and clone() is about 16x faster.
"""

from __future__ import annotations

import pickle
import unittest

from swb.db.repository import CardDefinition
from swb.engine.card_rules import CardRule, RuleBook, Trigger
from swb.engine.commands import Attack
from swb.engine.effects import EffectKind, EffectOperation, TargetKind
from swb.engine.resolution import GameConfig, GameEngine
from swb.engine.state import Unit

ATTACKER = 901
HOOKS = ("_execute_trigger_rules", "_is_ability_covered")


def _card(card_id: int, **overrides) -> CardDefinition:
    values = {
        "card_id": card_id,
        "card_set_id": 10000,
        "class_id": 1,
        "class_name": "精灵",
        "name": f"card-{card_id}",
        "cost": 1,
        "card_type": "随从",
        "attack": 2,
        "life": 2,
        "keywords": frozenset(),
        "support_level": "basic",
        "is_collectible": True,
    }
    values.update(overrides)
    return CardDefinition(**values)


def _engine() -> tuple[GameEngine, Unit]:
    ping = (EffectOperation(EffectKind.DAMAGE_LEADER, TargetKind.ENEMY_LEADER, 1),)
    engine = GameEngine(
        [_card(1000 + i) for i in range(40)],
        [_card(2000 + i) for i in range(40)],
        class_a=1,
        class_b=1,
        seed=1,
        rulebook=RuleBook(rules=(CardRule(ATTACKER, Trigger.ATTACK, ping),)),
        config=GameConfig(validate_invariants=True, starting_player=0),
    )
    engine.reset(seed=1)
    unit = Unit.summon(_card(ATTACKER), entity_id=engine.state.allocate_entity_id())
    unit.can_attack = True
    unit.summoned_this_turn = False
    engine.players[0].board.append(unit)
    return engine, unit


def _damage_events(transition) -> int:
    return sum(event.type.value == "damage_applied" for event in transition.events)


class SnapshotBindingTests(unittest.TestCase):
    def test_snapshot_payload_has_no_methods_bound_to_the_engine(self):
        engine, _ = _engine()
        payload = pickle.loads(engine.snapshot().payload)
        self.assertFalse(set(HOOKS) & set(payload))

    def test_restored_engine_runs_attack_triggers_on_itself(self):
        engine, unit = _engine()
        engine.restore(engine.snapshot())
        for name in HOOKS:
            self.assertIs(engine.__dict__[name].__self__, engine)
        transition = engine.apply(Attack(0, unit.entity_id, None))
        self.assertEqual(engine.players[1].health, 20 - 2 - 1)
        self.assertEqual(_damage_events(transition), 2)  # the trigger's damage is part of this transition

    def test_clone_runs_attack_triggers_on_itself(self):
        engine, unit = _engine()
        clone = engine.clone()
        transition = clone.apply(Attack(0, unit.entity_id, None))
        self.assertEqual(clone.players[1].health, 17)
        self.assertEqual(_damage_events(transition), 2)
        self.assertEqual(engine.players[1].health, 20)


if __name__ == "__main__":
    unittest.main()
