"""Play explicit deck-vs-deck games with trained checkpoints (svwb-ai deck discovery).

Each job (JSON lines, read by ``swb.rl.deck_population.load_match_jobs``) gives seat 0's deck,
seat 1's deck, an engine seed and the first player. ``--checkpoint`` plays seat 0, and
``--opponent-checkpoint`` (default: the same checkpoint) plays seat 1. Both play their most likely
action (greedy). Games run on the central-inference path that training uses. Each result line
holds the job ID, the winner (0, 1 or null), the boundary (terminated or truncated) and the steps.
Outcomes depend on inference batching only through floating-point ties, so treat results as
statistical and keep the seeds.

    cd third_party/SWB-RL && uv run --project ../.. python -m scripts.run_matchup_jobs \\
        --database ../../data/engine/cards.sqlite3 --rules-dir ../../data/engine/rules \\
        --coverage-report ../../data/engine/rule_coverage.json \\
        --checkpoint run/ppo.pt --jobs jobs.jsonl --results results.jsonl --workers 4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from swb.db.repository import CardRepository
from swb.rl.checkpoint import load_checkpoint
from swb.rl.deck_population import load_match_jobs
from swb.rl.migration import load_card_vocabulary
from swb.rl.runtime import WorkerAssetsSnapshot
from swb.rl.vector_rollout import CENTRAL_TRANSPORTS, PolicyOpponentAssignment, PolicyVectorRollout, RolloutConfig

OPPONENT_ID = "opponent_checkpoint"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=Path("data/cards.sqlite3"))
    parser.add_argument("--rules-dir", type=Path, default=None)
    parser.add_argument("--coverage-report", type=Path, default=None)
    parser.add_argument("--card-vocabulary", type=Path, default=None, help="append-only card vocabulary order (JSON)")
    parser.add_argument("--checkpoint", type=Path, required=True, help="plays seat 0")
    parser.add_argument("--opponent-checkpoint", type=Path, help="plays seat 1 (default: --checkpoint)")
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--worker-threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-episode-steps", type=int, default=1000)
    parser.add_argument("--central-transport", choices=CENTRAL_TRANSPORTS, default="queue",
                        help="shared_memory passes observations through per-worker shared buffers")
    args = parser.parse_args()

    overrides = {}
    if args.rules_dir is not None:
        overrides["rule_directory"] = args.rules_dir
    if args.coverage_report is not None:
        overrides["coverage_report"] = args.coverage_report
    if args.card_vocabulary is not None:
        overrides["card_vocabulary"] = load_card_vocabulary(args.card_vocabulary)
    snapshot = WorkerAssetsSnapshot.build(CardRepository(args.database), **overrides)
    trainer = load_checkpoint(args.checkpoint, snapshot, device=args.device, restore_rng_state=False)
    historical = {}
    if args.opponent_checkpoint is not None:
        opponent = load_checkpoint(args.opponent_checkpoint, snapshot, device=args.device, restore_rng_state=False)
        historical[OPPONENT_ID] = opponent.model
    jobs = load_match_jobs(args.jobs, snapshot.catalog)
    config = RolloutConfig(
        master_seed=0,
        worker_count=args.workers,
        max_agent_steps=args.max_episode_steps,
        match_setup=trainer.config.match_setup,
        observation_version=trainer.config.observation_version,
        worker_torch_threads=args.worker_threads,
        episode_jobs=jobs,
        greedy_actions=True,
        central_transport=args.central_transport,
    )
    assignment = (
        PolicyOpponentAssignment(OPPONENT_ID, "historical", learner_player=0)
        if historical
        else PolicyOpponentAssignment("current", "current", learner_player=None)
    )
    started = time.perf_counter()
    rollout = PolicyVectorRollout(snapshot, config)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.results.open("w", encoding="utf-8") as out:
            for start in range(0, len(jobs), args.workers):
                episode_ids = tuple(range(start, min(start + args.workers, len(jobs))))
                episodes = rollout.collect(
                    trainer.model,
                    episode_ids,
                    episode_opponents={episode_id: assignment for episode_id in episode_ids},
                    historical_models=historical,
                )
                for episode in sorted(episodes, key=lambda item: item.episode_id):
                    job = jobs[episode.episode_id]
                    out.write(json.dumps({
                        "job_id": job.job_id,
                        "winner": episode.winner,
                        "boundary": episode.boundary,
                        "steps": len(episode.records),
                        "first_player": job.starting_player,
                    }) + "\n")
    finally:
        rollout.close()
    elapsed = time.perf_counter() - started
    print(json.dumps({"jobs": len(jobs), "seconds": round(elapsed, 1), "games_per_hour": round(len(jobs) / elapsed * 3600)}))


if __name__ == "__main__":
    main()
