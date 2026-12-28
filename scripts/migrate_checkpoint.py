"""Migrate a checkpoint to the current card pool, so training continues after cards change (svwb-ai).

See ``swb.rl.migration``: the network and optimizer carry over, new cards' embeddings start at
zero, and league history is dropped. Resume training from the output with ``train_ppo --resume``.

    cd third_party/SWB-RL && uv run --project ../.. python -m scripts.migrate_checkpoint \\
        --database ../../data/engine/cards.sqlite3 --rules-dir ../../data/engine/rules \\
        --coverage-report ../../data/engine/rule_coverage.json \\
        --card-vocabulary ../../configs/card_vocab.json --checkpoint old.pt --output migrated.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from swb.db.repository import CardRepository
from swb.rl.migration import load_card_vocabulary, migrate_checkpoint
from swb.rl.runtime import WorkerAssetsSnapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=Path("data/cards.sqlite3"))
    parser.add_argument("--rules-dir", type=Path, default=None)
    parser.add_argument("--coverage-report", type=Path, default=None)
    parser.add_argument("--card-vocabulary", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    overrides = {}
    if args.rules_dir is not None:
        overrides["rule_directory"] = args.rules_dir
    if args.coverage_report is not None:
        overrides["coverage_report"] = args.coverage_report
    if args.card_vocabulary is not None:
        overrides["card_vocabulary"] = load_card_vocabulary(args.card_vocabulary)
    snapshot = WorkerAssetsSnapshot.build(CardRepository(args.database), **overrides)
    print(json.dumps(migrate_checkpoint(args.checkpoint, args.output, snapshot, device=args.device), indent=2))


if __name__ == "__main__":
    main()
