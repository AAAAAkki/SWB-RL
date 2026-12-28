"""train_ppo can train on a card pool other than the fork's own (svwb-ai).

The svwb-ai overlay builds its own database, rule directory and coverage report. Without
--rules-dir/--coverage-report, train_ppo paired an overlay database with the fork's July rules and
coverage report, and the catalog rejected the card-count mismatch. Both flags default to the
fork's paths, so existing commands behave exactly as before.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.train_ppo import _worker_assets_snapshot


def _args(**overrides) -> SimpleNamespace:
    values = {"database": Path("db.sqlite3"), "rules_dir": None, "coverage_report": None}
    values.update(overrides)
    return SimpleNamespace(**values)


class TrainAssetPathTests(unittest.TestCase):
    def test_defaults_keep_the_fork_paths(self) -> None:
        with patch("scripts.train_ppo.CardRepository") as repository, patch(
            "scripts.train_ppo.WorkerAssetsSnapshot.build"
        ) as build:
            _worker_assets_snapshot(_args())
        repository.assert_called_once_with(Path("db.sqlite3"))
        build.assert_called_once_with(repository.return_value)

    def test_overrides_reach_the_snapshot(self) -> None:
        with patch("scripts.train_ppo.CardRepository") as repository, patch(
            "scripts.train_ppo.WorkerAssetsSnapshot.build"
        ) as build:
            _worker_assets_snapshot(
                _args(rules_dir=Path("rules"), coverage_report=Path("coverage.json"))
            )
        build.assert_called_once_with(
            repository.return_value,
            rule_directory=Path("rules"),
            coverage_report=Path("coverage.json"),
        )

    def test_card_vocabulary_file_reaches_the_snapshot(self) -> None:
        with patch("scripts.train_ppo.CardRepository") as repository, patch(
            "scripts.train_ppo.WorkerAssetsSnapshot.build"
        ) as build, patch("scripts.train_ppo.load_card_vocabulary", return_value=(3, 1, 2)) as load:
            _worker_assets_snapshot(_args(card_vocabulary=Path("vocab.json")))
        load.assert_called_once_with(Path("vocab.json"))
        build.assert_called_once_with(repository.return_value, card_vocabulary=(3, 1, 2))


if __name__ == "__main__":
    unittest.main()
