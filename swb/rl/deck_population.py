"""Training from a weighted deck population (svwb-ai deck discovery).

A population is a JSON file of decks with weights, written by svwb_ai's deck-discovery loop::

    {"schema_version": 1,
     "decks": [{"deck_id": "<sha>", "class_id": 2, "card_ids": [... 40 ids ...], "weight": 0.5}]}

Each episode draws both seats' decks independently by weight. The draw is a pure function of the
master seed, the episode ID and the population, so it does not depend on the worker count, and the
trainer can recompute which decks a finished episode used. ``deck_id`` is the composition hash
svwb_ai uses everywhere: ``stable_json_sha256`` of the sorted card IDs (``composition_sha256`` in
evaluation reports).
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from swb.engine.deck import DECK_SIZE
from swb.rl.seeding import derive_seed
from swb.rl.versioning import stable_json_sha256

DECK_POPULATION_SCHEMA_VERSION = 1
MAX_COPIES = 3


@dataclass(frozen=True)
class PopulationDeck:
    deck_id: str
    class_id: int
    card_ids: tuple[int, ...]
    weight: float = 1.0

    def build(self, catalog) -> list:
        return [catalog.resolve(card_id) for card_id in self.card_ids]


def composition_id(card_ids) -> str:
    return stable_json_sha256(tuple(sorted(card_ids)))


def _validated(entry: dict, index: int, catalog) -> PopulationDeck:
    card_ids = tuple(int(card_id) for card_id in entry["card_ids"])
    deck = PopulationDeck(
        deck_id=str(entry.get("deck_id") or composition_id(card_ids)),
        class_id=int(entry["class_id"]),
        card_ids=card_ids,
        weight=float(entry.get("weight", 1.0)),
    )
    where = f"deck population entry {index} ({deck.deck_id[:12]})"
    if len(card_ids) != DECK_SIZE:
        raise ValueError(f"{where}: {len(card_ids)} cards, expected {DECK_SIZE}")
    if deck.class_id not in range(1, 8):
        raise ValueError(f"{where}: class {deck.class_id} is not 1..7")
    if not deck.weight > 0:
        raise ValueError(f"{where}: weight must be positive")
    if deck.deck_id != composition_id(card_ids):
        raise ValueError(f"{where}: deck_id does not match its cards")
    excessive = {card_id: count for card_id, count in Counter(card_ids).items() if count > MAX_COPIES}
    if excessive:
        raise ValueError(f"{where}: more than {MAX_COPIES} copies of {excessive}")
    if catalog is not None:
        exact = set(catalog.exact_collectible_ids)
        for card_id in sorted(set(card_ids)):
            if card_id not in exact:
                raise ValueError(f"{where}: card {card_id} is not an exact collectible card")
            if catalog.cards_by_id[card_id].class_id not in (0, deck.class_id):
                raise ValueError(f"{where}: card {card_id} is off-class")
    return deck


def load_deck_population(path: str | Path, catalog=None) -> tuple[PopulationDeck, ...]:
    """Decks of a population file; with ``catalog``, every card must be exact and on-class."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != DECK_POPULATION_SCHEMA_VERSION:
        raise ValueError(f"deck population schema must be {DECK_POPULATION_SCHEMA_VERSION}")
    decks = tuple(_validated(entry, index, catalog) for index, entry in enumerate(payload.get("decks", ())))
    if not decks:
        raise ValueError("deck population is empty")
    return decks


def population_sha256(population: tuple[PopulationDeck, ...]) -> str:
    return stable_json_sha256([[deck.deck_id, deck.class_id, deck.weight] for deck in population])


def assignment_for_episode(
    population: tuple[PopulationDeck, ...],
    master_seed: int,
    episode_id: int,
) -> tuple[PopulationDeck, PopulationDeck]:
    """Seat 0 and seat 1 decks of an episode, drawn independently by weight."""
    rng = random.Random(derive_seed(master_seed, "deck_population", episode_id))
    first, second = rng.choices(population, weights=[deck.weight for deck in population], k=2)
    return first, second


@dataclass(frozen=True)
class MatchJob:
    """One evaluation game: seat 0 plays ``deck_a``, seat 1 plays ``deck_b``."""

    job_id: str
    deck_a: PopulationDeck
    deck_b: PopulationDeck
    engine_seed: int
    starting_player: int  # 0: deck_a's seat goes first


def load_match_jobs(path: str | Path, catalog=None) -> tuple[MatchJob, ...]:
    """Jobs from a JSON-lines file: {"job_id", "deck_a": {...}, "deck_b": {...}, "seed", "first_player"}.

    Decks use the population entry format (without weights).
    """
    jobs = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        entry = json.loads(line)
        decks = [_validated({**entry[side], "weight": 1.0}, line_number, catalog) for side in ("deck_a", "deck_b")]
        if entry["first_player"] not in (0, 1):
            raise ValueError(f"match job line {line_number}: first_player must be 0 or 1")
        jobs.append(MatchJob(str(entry["job_id"]), decks[0], decks[1], int(entry["seed"]), int(entry["first_player"])))
    if not jobs:
        raise ValueError("no match jobs")
    return tuple(jobs)
