"""swb.rl.search_support: a checkpoint as a position evaluator for svwb-ai's search."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from swb.db.repository import CardRepository
from swb.engine import ShadowverseEnv
from swb.rl.action_guard import FusionCancelActionGuard
from swb.rl.catalog import DEFAULT_COVERAGE_REPORT
from swb.rl.checkpoint import save_checkpoint_atomic
from swb.rl.policy import ENTITY_ACTION_POLICY_ARCHITECTURE
from swb.rl.ppo import PPOConfig, PPOTrainer
from swb.rl.runtime import WorkerAssetsSnapshot
from swb.rl.search_support import NetworkEvaluator, action_kind

DATABASE = Path(__file__).resolve().parents[1] / "data" / "cards.sqlite3"
CONFIG = PPOConfig(
    observation_version="v4.1",
    policy_architecture=ENTITY_ACTION_POLICY_ARCHITECTURE,
    card_embedding_dim=16,
    model_dim=32,
    transformer_layers=1,
    attention_heads=2,
    feedforward_dim=64,
    hidden_size=32,
)


class NetworkEvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshot = snapshot = WorkerAssetsSnapshot.build(CardRepository(DATABASE))
        cls.checkpoint = checkpoint = Path(tempfile.mkdtemp()) / "net.pt"
        save_checkpoint_atomic(checkpoint, PPOTrainer(snapshot, master_seed=5, config=CONFIG))
        cls.network = NetworkEvaluator(checkpoint, snapshot)
        rng = random.Random(2)
        cls.decks = [snapshot.catalog.sample_deck(class_id, rng) for class_id in (2, 4)]

    def _env(self) -> ShadowverseEnv:
        return self.network.new_env(*self.decks, class_a=2, class_b=4, seed=9, starting_player=1)

    def test_the_same_cards_built_elsewhere_load_only_when_allowed(self) -> None:
        # The coverage report records the paths it was built from, so another machine's build of the
        # same cards has other card-pool hashes.
        report = json.loads(DEFAULT_COVERAGE_REPORT.read_text(encoding="utf-8"))
        report.setdefault("generated_from", {})["database"] = "/elsewhere/data/cards.sqlite3"
        moved = Path(tempfile.mkdtemp()) / "rule_coverage.json"
        moved.write_text(json.dumps(report), encoding="utf-8")
        elsewhere = WorkerAssetsSnapshot.build(CardRepository(DATABASE), coverage_report=moved)
        with self.assertRaisesRegex(ValueError, "Incompatible experiment versions"):
            NetworkEvaluator(self.checkpoint, elsewhere)
        loaded = NetworkEvaluator(self.checkpoint, elsewhere, allow_card_pool_change=True)
        self.assertEqual(sorted(loaded.card_pool_changes), ["catalog_sha256", "coverage_report_sha256"])
        self.assertEqual(self.network.card_pool_changes, [])
        env = self._env()
        player = env.decision_player
        mask = FusionCancelActionGuard().policy_mask(env, player, env.action_mask())
        strict = self.network.evaluate(env, player, self.network.initial_hidden(), mask)
        tolerant = loaded.evaluate(env, player, loaded.initial_hidden(), mask)
        self.assertTrue(np.array_equal(strict[0], tolerant[0]))
        self.assertEqual(strict[1], tolerant[1])

    def test_a_reordered_vocabulary_is_refused_even_when_card_pools_may_differ(self) -> None:
        reordered = tuple(reversed(self.snapshot.catalog.card_vocabulary))
        snapshot = WorkerAssetsSnapshot.build(CardRepository(DATABASE), card_vocabulary=reordered)
        with self.assertRaisesRegex(ValueError, "prefix"):
            NetworkEvaluator(self.checkpoint, snapshot, allow_card_pool_change=True)

    def test_evaluate_gives_probabilities_on_legal_actions_and_a_bounded_value(self) -> None:
        env = self._env()
        player = env.decision_player
        mask = FusionCancelActionGuard().policy_mask(env, player, env.action_mask())
        probabilities, value, hidden = self.network.evaluate(env, player, self.network.initial_hidden(), mask)
        self.assertEqual(probabilities.shape, (ShadowverseEnv.ACTION_SIZE,))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=5)
        self.assertTrue(np.all(probabilities[~mask] == 0.0))
        self.assertTrue(-1.0 <= value <= 1.0)
        self.assertEqual(tuple(hidden.shape), (1, CONFIG.hidden_size))
        again = self.network.evaluate(env, player, self.network.initial_hidden(), mask)
        self.assertTrue(np.array_equal(probabilities, again[0]) and value == again[1])

    def test_new_env_fixes_the_first_player(self) -> None:
        env = self._env()
        self.assertEqual(env.core.state.first_player, 1)

    def test_action_kinds_cover_the_layout(self) -> None:
        env = ShadowverseEnv
        self.assertEqual(action_kind(env.END_TURN), "end_turn")
        self.assertEqual(action_kind(env.PLAY_OFFSET), "play")
        self.assertEqual(action_kind(env.ATTACK_OFFSET), "attack_leader")
        self.assertEqual(action_kind(env.ATTACK_OFFSET + 1), "attack_follower")
        self.assertEqual(action_kind(env.USE_EXTRA_PP), "extra_pp")
        kinds = {action_kind(action) for action in range(env.ACTION_SIZE)}
        self.assertEqual(kinds, {"end_turn", "play", "attack_leader", "attack_follower", "evolve", "choice",
                                 "mode_play", "super_evolve", "extra_pp"})
        with self.assertRaises(ValueError):
            action_kind(env.ACTION_SIZE)


if __name__ == "__main__":
    unittest.main()
