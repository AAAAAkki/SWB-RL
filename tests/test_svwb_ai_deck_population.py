"""Training decks drawn from a weighted population (svwb-ai deck discovery; swb.rl.deck_population)."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from swb.db.repository import CardRepository
from swb.rl.deck_population import (
    PopulationDeck,
    assignment_for_episode,
    composition_id,
    load_deck_population,
    population_sha256,
)
from swb.rl.fixed_decks import get_fixed_training_deck
from swb.rl.runtime import WorkerAssetsSnapshot
from swb.rl.seeding import episode_seeds
from swb.rl.vector_rollout import RolloutConfig, _episode_classes, _episode_decks

DATABASE = Path(__file__).resolve().parents[1] / "data" / "cards.sqlite3"
DECKS = ("international_qr_sword_20260728", "international_qr_dragon_20260728")


def _entry(name: str, weight: float) -> dict:
    deck = get_fixed_training_deck(name)
    return {"deck_id": composition_id(deck.card_ids), "class_id": deck.class_id, "card_ids": list(deck.card_ids), "weight": weight}


def _write(payload: dict) -> Path:
    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
    json.dump(payload, handle)
    handle.close()
    return Path(handle.name)


class DeckPopulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshot = WorkerAssetsSnapshot.build(CardRepository(DATABASE))
        cls.catalog = cls.snapshot.catalog
        path = _write({"schema_version": 1, "decks": [_entry(DECKS[0], 3.0), _entry(DECKS[1], 1.0)]})
        cls.population = load_deck_population(path, cls.catalog)

    def test_draws_are_deterministic_and_follow_the_weights(self) -> None:
        draws = [assignment_for_episode(self.population, 7, episode) for episode in range(4000)]
        self.assertEqual(draws[:50], [assignment_for_episode(self.population, 7, episode) for episode in range(50)])
        self.assertNotEqual(draws[:50], [assignment_for_episode(self.population, 8, episode) for episode in range(50)])
        share = Counter(deck.deck_id for pair in draws for deck in pair)[self.population[0].deck_id] / 8000
        self.assertAlmostEqual(share, 0.75, delta=0.03)

    def test_rollout_episodes_play_the_drawn_decks(self) -> None:
        config = RolloutConfig(master_seed=7, worker_count=2, deck_population=self.population)
        assets = self.snapshot.load()
        for episode in range(6):
            expected = assignment_for_episode(self.population, 7, episode)
            classes = _episode_classes(config, episode)
            self.assertEqual(classes, tuple(deck.class_id for deck in expected))
            # The draw ignores the worker: each worker index gives the same decks.
            for worker in (0, 1):
                decks = _episode_decks(assets, config, episode_seeds(7, worker, episode), *classes, episode)
                self.assertEqual([tuple(card.card_id for card in deck) for deck in decks], [d.card_ids for d in expected])

    def test_invalid_populations_are_rejected(self) -> None:
        good = _entry(DECKS[0], 1.0)
        bad = [
            {**good, "deck_id": "0" * 64},  # id does not match the cards
            {**good, "card_ids": good["card_ids"][:39], "deck_id": composition_id(good["card_ids"][:39])},
            {**good, "weight": 0},
            {**good, "class_id": 4},  # off-class cards for a Dragon deck
        ]
        for entry in bad:
            with self.assertRaises(ValueError):
                load_deck_population(_write({"schema_version": 1, "decks": [entry]}), self.catalog)
        with self.assertRaises(ValueError):
            load_deck_population(_write({"schema_version": 1, "decks": []}))

    def test_population_hash_covers_ids_classes_and_weights(self) -> None:
        heavier = (PopulationDeck(self.population[0].deck_id, self.population[0].class_id, self.population[0].card_ids, 9.0),) + self.population[1:]
        self.assertNotEqual(population_sha256(self.population), population_sha256(heavier))


if __name__ == "__main__":
    unittest.main()
