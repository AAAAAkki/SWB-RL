"""A trained checkpoint against a scripted baseline on explicit decks (svwb-ai): the network's floor.

Jobs are the matchup runner's (``swb.rl.deck_population.load_match_jobs``): two decks, an engine
seed and the first player. The network plays every job twice, once in each seat, against
``--baseline``:

- ``random_legal``: a uniformly random legal action;
- ``rule_based``: the priorities of ``scripts.demo_match.choose_action``. It answers choices with
  the first option, uses Extra PP, plays the most expensive playable card, then a mode play,
  evolves or super-evolves, attacks (the leader first) and ends the turn.

The network plays its most likely action (greedy, ``swb.rl.evaluation``'s recurrent policy). Games
are built the way the rollout builds matchup jobs: official setup, the job's engine seed and first
player. Each result line holds the job ID, the network's seat, the winner, the network's score
(draws count 1/2), turns, steps and boundary (terminated or truncated).

    cd third_party/SWB-RL && uv run --project ../.. python -m scripts.run_baseline_jobs \\
        --database ../../data/engine/cards.sqlite3 --rules-dir ../../data/engine/rules \\
        --coverage-report ../../data/engine/rule_coverage.json \\
        --checkpoint run/ppo.pt --baseline random_legal --jobs jobs.jsonl --results results.jsonl
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
import torch

from swb.db.repository import CardRepository
from swb.engine import ShadowverseEnv
from swb.rl.checkpoint import load_checkpoint
from swb.rl.deck_population import MatchJob, load_match_jobs
from swb.rl.evaluation import _Policy, _RandomLegalPolicy, _RecurrentPolicy
from swb.rl.migration import load_card_vocabulary
from swb.rl.runtime import WorkerAssetsSnapshot
from swb.rl.seeding import derive_seed

BASELINES = ("random_legal", "rule_based")
MAX_GAME_TURNS = 200  # the rollout's default (RolloutConfig.max_game_turns)


def rule_based_action(env: ShadowverseEnv, mask: np.ndarray) -> int:
    """scripts.demo_match's priorities, without its board lookups (amulets share the board)."""
    legal = [int(action) for action in np.flatnonzero(mask)]

    def within(start: int, stop: int) -> list[int]:
        return [action for action in legal if start <= action < stop]

    if env.core.state.pending_choice is not None and legal:
        return legal[0]
    if mask[env.USE_EXTRA_PP]:
        return env.USE_EXTRA_PP
    plays = within(env.PLAY_OFFSET, env.ATTACK_OFFSET)
    if plays:
        hand = env.players[env.current_player].hand
        return max(plays, key=lambda action: getattr(hand[action - env.PLAY_OFFSET], "current_cost", 0))
    for start, stop in (
        (env.MODE_PLAY_OFFSET, env.SUPER_EVOLVE_OFFSET),
        (env.EVOLVE_OFFSET, env.CHOICE_OFFSET),
        (env.SUPER_EVOLVE_OFFSET, env.USE_EXTRA_PP),
    ):
        actions = within(start, stop)
        if actions:
            return actions[0]
    attacks = within(env.ATTACK_OFFSET, env.EVOLVE_OFFSET)
    if attacks:
        leader = [action for action in attacks if (action - env.ATTACK_OFFSET) % env.TARGETS_PER_ATTACKER == 0]
        return (leader or attacks)[0]
    return env.END_TURN if mask[env.END_TURN] else legal[0]


class RuleBasedPolicy(_Policy):
    """``rule_based_action``, kept inside the fusion-cancel guard's mask."""

    def action(self, env, player_id, action_mask) -> int:
        policy_mask = self.fusion_cancel_guard.policy_mask(env, player_id, action_mask)
        action = rule_based_action(env, policy_mask)
        self.fusion_cancel_guard.record_selected_action(env, player_id, action)
        return action


def baseline_policy(name: str, seed: int) -> _Policy:
    if name == "random_legal":
        return _RandomLegalPolicy(seed)
    if name == "rule_based":
        return RuleBasedPolicy()
    raise ValueError(f"unknown baseline {name!r}; expected one of {BASELINES}")


def play(trainer, job: MatchJob, network_seat: int, baseline: str, max_agent_steps: int) -> dict:
    """One game: the network in ``network_seat``, the baseline in the other seat."""
    env = ShadowverseEnv(
        job.deck_a.build(trainer.assets.catalog),
        job.deck_b.build(trainer.assets.catalog),
        class_a=job.deck_a.class_id,
        class_b=job.deck_b.class_id,
        seed=job.engine_seed,
        rulebook=trainer.assets.rulebook,
        card_resolver=trainer.assets.catalog.resolve,
        observation_version=trainer.config.observation_version,
        card_vocabulary=trainer.assets.catalog.card_vocabulary,
        max_game_turns=MAX_GAME_TURNS,
        max_agent_steps=max_agent_steps,
        training_mode=True,
        match_setup=trainer.config.match_setup,
        starting_player=job.starting_player,
    )
    _, info = env.reset(seed=job.engine_seed)
    network = _RecurrentPolicy(trainer.model, trainer.flattener, trainer.device, trainer.config.observation_version)
    opponent = baseline_policy(baseline, derive_seed(job.engine_seed, "baseline", network_seat))
    network.reset()
    opponent.reset()
    steps = 0
    while not env.terminated and not env.truncated:
        player = env.decision_player
        mask = np.asarray(info["action_mask"], dtype=np.int8)
        action = (network if player == network_seat else opponent).action(env, player, mask)
        if not mask[action]:
            raise RuntimeError(f"job {job.job_id}: illegal action {action} for player {player}")
        info = env.step(action).info
        steps += 1
    return {
        "job_id": job.job_id,
        "network_seat": network_seat,
        "winner": env.winner,
        "score": 0.5 if env.winner is None else float(env.winner == network_seat),
        "turns": env.turn,
        "steps": steps,
        "boundary": "truncated" if env.truncated else "terminated",
    }


_WORKER: dict = {}


def _init_worker(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.worker_threads)
    overrides = {}
    if args.rules_dir is not None:
        overrides["rule_directory"] = args.rules_dir
    if args.coverage_report is not None:
        overrides["coverage_report"] = args.coverage_report
    if args.card_vocabulary is not None:
        overrides["card_vocabulary"] = load_card_vocabulary(args.card_vocabulary)
    snapshot = WorkerAssetsSnapshot.build(CardRepository(args.database), **overrides)
    trainer = load_checkpoint(args.checkpoint, snapshot, device=args.device, restore_rng_state=False)
    trainer.model.eval()
    _WORKER.update(trainer=trainer, jobs={job.job_id: job for job in load_match_jobs(args.jobs, snapshot.catalog)}, args=args)


def _play_task(task: tuple[str, int]) -> dict:
    job_id, seat = task
    args = _WORKER["args"]
    return play(_WORKER["trainer"], _WORKER["jobs"][job_id], seat, args.baseline, args.max_episode_steps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=Path("data/cards.sqlite3"))
    parser.add_argument("--rules-dir", type=Path, default=None)
    parser.add_argument("--coverage-report", type=Path, default=None)
    parser.add_argument("--card-vocabulary", type=Path, default=None, help="append-only card vocabulary order (JSON)")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline", choices=BASELINES, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker-threads", type=int, default=1)
    parser.add_argument("--device", default="cpu", help="per worker; the CPU suits single-game inference")
    parser.add_argument("--max-episode-steps", type=int, default=1000)
    args = parser.parse_args()

    started = time.perf_counter()
    job_ids = [job.job_id for job in load_match_jobs(args.jobs)]
    tasks = [(job_id, seat) for job_id in job_ids for seat in (0, 1)]
    args.results.parent.mkdir(parents=True, exist_ok=True)
    if args.workers <= 1:
        _init_worker(args)
        rows = [_play_task(task) for task in tasks]
    else:
        context = multiprocessing.get_context("spawn")
        with context.Pool(args.workers, initializer=_init_worker, initargs=(args,)) as pool:
            rows = pool.map(_play_task, tasks, chunksize=max(1, len(tasks) // (args.workers * 4)))
    with args.results.open("w", encoding="utf-8") as out:
        out.writelines(json.dumps(row) + "\n" for row in rows)
    elapsed = time.perf_counter() - started
    score = sum(row["score"] for row in rows)
    print(json.dumps({"games": len(rows), "network_score": score, "seconds": round(elapsed, 1)}))


if __name__ == "__main__":
    main()
