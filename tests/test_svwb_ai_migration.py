"""Checkpoints migrate to a grown card pool, so training continues as cards are added (svwb-ai)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from swb.db.repository import CardRepository
from swb.rl.checkpoint import load_checkpoint, save_checkpoint_atomic
from swb.rl.migration import EMBEDDING_KEY, migrate_checkpoint
from swb.rl.policy import ENTITY_ACTION_POLICY_ARCHITECTURE
from swb.rl.ppo import PPOConfig, PPOTrainer
from swb.rl.runtime import WorkerAssetsSnapshot

DATABASE = Path(__file__).resolve().parents[1] / "data" / "cards.sqlite3"
NEW_CARDS = (99_000_001, 99_000_002)  # appended vocabulary entries, as an append-only order does
# A small v4.1 entity-action network: v4.1 is the only observation that can migrate (see swb.rl.migration).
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


class CheckpointMigrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        repository = CardRepository(DATABASE)
        cls.old = WorkerAssetsSnapshot.build(repository)
        order = tuple(sorted(cls.old.catalog.cards_by_id))
        cls.grown = WorkerAssetsSnapshot.build(repository, card_vocabulary=order + NEW_CARDS)
        cls.shuffled = WorkerAssetsSnapshot.build(repository, card_vocabulary=order[::-1])
        cls.directory = Path(tempfile.mkdtemp())
        trainer = PPOTrainer(cls.old, master_seed=5, config=CONFIG)
        with torch.no_grad():
            trainer.model.state_dict()[EMBEDDING_KEY][1:].normal_()
        for parameter in trainer.model.parameters():  # give Adam some moments to carry over
            parameter.grad = torch.ones_like(parameter)
        trainer.optimizer.step()
        trainer.agent_steps, trainer.update_count = 1234, 7
        cls.trainer = trainer
        cls.source = cls.directory / "old.pt"
        save_checkpoint_atomic(cls.source, trainer)

    def test_vocabulary_growth_pads_embeddings_and_adam_and_keeps_counters(self) -> None:
        target = self.directory / "migrated.pt"
        info = migrate_checkpoint(self.source, target, self.grown)
        old_rows = len(self.old.catalog.card_vocabulary) + 1
        self.assertEqual(info["vocabulary_size"], {"checkpoint": old_rows - 1, "runtime": old_rows - 1 + len(NEW_CARDS)})
        migrated = load_checkpoint(target, self.grown, restore_rng_state=False)  # the strict loader accepts it
        before = self.trainer.model.state_dict()[EMBEDDING_KEY]
        after = migrated.model.state_dict()[EMBEDDING_KEY]
        self.assertEqual(after.shape[0], old_rows + len(NEW_CARDS))
        self.assertTrue(torch.equal(after[:old_rows], before))
        self.assertTrue(torch.count_nonzero(after[old_rows:]) == 0)
        index = [name for name, _ in migrated.model.named_parameters()].index(EMBEDDING_KEY)
        moments = migrated.optimizer.state_dict()["state"][index]
        self.assertEqual(moments["exp_avg"].shape[0], old_rows + len(NEW_CARDS))
        self.assertTrue(torch.count_nonzero(moments["exp_avg"][old_rows:]) == 0)
        self.assertEqual((migrated.agent_steps, migrated.update_count), (1234, 7))

    def test_reordered_vocabulary_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "card_vocabulary"):
            migrate_checkpoint(self.source, self.directory / "bad.pt", self.shuffled)

    def test_legacy_observations_cannot_migrate(self) -> None:
        legacy = PPOTrainer(self.old, master_seed=5, config=PPOConfig())
        save_checkpoint_atomic(self.directory / "legacy.pt", legacy)
        with self.assertRaisesRegex(ValueError, "v4.1"):
            migrate_checkpoint(self.directory / "legacy.pt", self.directory / "legacy_migrated.pt", self.grown)

    def test_strict_loading_still_rejects_a_changed_vocabulary(self) -> None:
        with self.assertRaises(ValueError):
            load_checkpoint(self.source, self.grown, restore_rng_state=False)


if __name__ == "__main__":
    unittest.main()
