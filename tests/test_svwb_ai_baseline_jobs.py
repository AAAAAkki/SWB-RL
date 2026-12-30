"""scripts.run_baseline_jobs: a checkpoint against scripted baselines on explicit decks (svwb-ai)."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_baseline_jobs
from swb.db.repository import CardRepository
from swb.rl.checkpoint import load_checkpoint, save_checkpoint_atomic
from swb.rl.deck_population import MatchJob, PopulationDeck, composition_id
from swb.rl.policy import ENTITY_ACTION_POLICY_ARCHITECTURE
from swb.rl.ppo import PPOConfig, PPOTrainer
from swb.rl.runtime import WorkerAssetsSnapshot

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


class BaselineJobsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        snapshot = WorkerAssetsSnapshot.build(CardRepository(DATABASE))
        cls.directory = Path(tempfile.mkdtemp())
        cls.checkpoint = cls.directory / "net.pt"
        save_checkpoint_atomic(cls.checkpoint, PPOTrainer(snapshot, master_seed=5, config=CONFIG))
        cls.trainer = load_checkpoint(cls.checkpoint, snapshot, restore_rng_state=False)
        rng = random.Random(3)
        decks = []
        for class_id in (2, 4):
            card_ids = tuple(card.card_id for card in snapshot.catalog.sample_deck(class_id, rng))
            decks.append(PopulationDeck(composition_id(card_ids), class_id, card_ids))
        cls.job = MatchJob("j0", decks[0], decks[1], engine_seed=11, starting_player=1)

    def test_every_baseline_and_seat_finishes_a_legal_game(self) -> None:
        for baseline in run_baseline_jobs.BASELINES:
            for seat in (0, 1):
                row = run_baseline_jobs.play(self.trainer, self.job, seat, baseline, 1000)
                self.assertEqual((row["job_id"], row["network_seat"]), ("j0", seat))
                self.assertIn(row["score"], (0.0, 0.5, 1.0))
                self.assertIn(row["boundary"], ("terminated", "truncated"))
                if row["winner"] is not None:
                    self.assertEqual(row["score"], float(row["winner"] == seat))

    def test_games_are_reproducible_from_the_job_seed(self) -> None:
        first = run_baseline_jobs.play(self.trainer, self.job, 0, "random_legal", 1000)
        second = run_baseline_jobs.play(self.trainer, self.job, 0, "random_legal", 1000)
        self.assertEqual(first, second)

    def test_main_plays_each_job_in_both_seats(self) -> None:
        jobs, results = self.directory / "jobs.jsonl", self.directory / "results.jsonl"
        job = self.job
        jobs.write_text(json.dumps({
            "job_id": job.job_id,
            "deck_a": {"deck_id": job.deck_a.deck_id, "class_id": job.deck_a.class_id, "card_ids": list(job.deck_a.card_ids)},
            "deck_b": {"deck_id": job.deck_b.deck_id, "class_id": job.deck_b.class_id, "card_ids": list(job.deck_b.card_ids)},
            "seed": job.engine_seed,
            "first_player": job.starting_player,
        }) + "\n", encoding="utf-8")
        argv = ["run_baseline_jobs", "--database", str(DATABASE), "--checkpoint", str(self.checkpoint),
                "--baseline", "rule_based", "--jobs", str(jobs), "--results", str(results)]
        with patch.object(sys, "argv", argv):
            run_baseline_jobs.main()
        rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(row["job_id"], row["network_seat"]) for row in rows], [("j0", 0), ("j0", 1)])


if __name__ == "__main__":
    unittest.main()
