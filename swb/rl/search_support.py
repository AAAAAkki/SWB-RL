"""Trained checkpoints as position evaluators, for svwb-ai's search.

``NetworkEvaluator`` wraps a checkpoint. For a player at a decision point it returns:

- the policy's probabilities over the 112-action layout. Actions outside the given mask get 0;
  callers pass the legal mask with the fusion-cancel guard applied, as the rollout does.
- the value head's estimate for that player. Training rewards a win +1, a loss -1 and a draw 0,
  discounted by gamma per decision, so values lie in [-1, 1].
- the next recurrent state. Recurrent networks carry one state per player through a game; a search
  threads it along the lines it explores.

``new_env`` builds a game the way the rollout builds matchup jobs: official setup, the given engine
seed and first player. ``action_kind`` names an action index of the layout.

Checkpoints load strictly by default. ``allow_card_pool_change`` also loads one whose card-pool
hashes (catalog, rulebook, coverage report, training pool) differ from the snapshot's, with the
checks of ``swb.rl.migration``: layout and configuration stay strict, the checkpoint's vocabulary
must be a prefix of the snapshot's, and new cards' embedding rows start at zero. The same cards
built on two machines differ this way, because the coverage report records the paths it was
built from and the test files that name each card.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from swb.db.repository import CardRepository
from swb.engine import ShadowverseEnv
from swb.rl.checkpoint import _load_payload, load_checkpoint
from swb.rl.evaluation import _policy_observation
from swb.rl.migration import EMBEDDING_KEY, _pad_rows, check_migration, load_card_vocabulary
from swb.rl.ppo import PPOConfig, PPOTrainer
from swb.rl.runtime import WorkerAssetsSnapshot
from swb.rl.versioning import ExperimentVersions

MAX_GAME_TURNS = 200  # the rollout's default (RolloutConfig.max_game_turns)


def action_kind(action: int) -> str:
    """end_turn, play, attack_leader, attack_follower, evolve, choice, mode_play, super_evolve or extra_pp."""
    env = ShadowverseEnv
    if action == env.END_TURN:
        return "end_turn"
    if env.PLAY_OFFSET <= action < env.ATTACK_OFFSET:
        return "play"
    if env.ATTACK_OFFSET <= action < env.EVOLVE_OFFSET:
        leader = (action - env.ATTACK_OFFSET) % env.TARGETS_PER_ATTACKER == 0
        return "attack_leader" if leader else "attack_follower"
    if env.EVOLVE_OFFSET <= action < env.CHOICE_OFFSET:
        return "evolve"
    if env.CHOICE_OFFSET <= action < env.MODE_PLAY_OFFSET:
        return "choice"
    if env.MODE_PLAY_OFFSET <= action < env.SUPER_EVOLVE_OFFSET:
        return "mode_play"
    if env.SUPER_EVOLVE_OFFSET <= action < env.USE_EXTRA_PP:
        return "super_evolve"
    if action == env.USE_EXTRA_PP:
        return "extra_pp"
    raise ValueError(f"action {action} is outside the {env.ACTION_SIZE}-action layout")


class NetworkEvaluator:
    """A loaded checkpoint answering "what would you play here, and who is winning?"."""

    def __init__(
        self,
        checkpoint: Path,
        snapshot: WorkerAssetsSnapshot,
        *,
        device: str = "cpu",
        allow_card_pool_change: bool = False,
    ) -> None:
        if allow_card_pool_change:
            self.trainer, self.card_pool_changes = _load_across_card_pools(Path(checkpoint), snapshot, device)
        else:
            self.trainer = load_checkpoint(Path(checkpoint), snapshot, device=device, restore_rng_state=False)
            self.card_pool_changes = []  # the card-pool hashes that differ from the checkpoint's
        self.trainer.model.eval()
        self.model = self.trainer.model
        self.flattener = self.trainer.flattener
        self.device = self.trainer.device
        self.observation_version = self.trainer.config.observation_version
        self.match_setup = self.trainer.config.match_setup
        self.catalog = self.trainer.assets.catalog
        self.rulebook = self.trainer.assets.rulebook

    @classmethod
    def load(
        cls,
        checkpoint: Path,
        *,
        database: Path,
        rules_dir: Path | None = None,
        coverage_report: Path | None = None,
        card_vocabulary: Path | None = None,
        device: str = "cpu",
        allow_card_pool_change: bool = False,
    ) -> NetworkEvaluator:
        overrides = {}
        if rules_dir is not None:
            overrides["rule_directory"] = rules_dir
        if coverage_report is not None:
            overrides["coverage_report"] = coverage_report
        if card_vocabulary is not None:
            overrides["card_vocabulary"] = load_card_vocabulary(card_vocabulary)
        snapshot = WorkerAssetsSnapshot.build(CardRepository(database), **overrides)
        return cls(checkpoint, snapshot, device=device, allow_card_pool_change=allow_card_pool_change)

    def initial_hidden(self) -> torch.Tensor:
        return self.model.initial_state(1, device=self.device)

    def evaluate(
        self,
        env: ShadowverseEnv,
        player: int,
        hidden: torch.Tensor,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, float, torch.Tensor]:
        """(action probabilities, value for ``player``, next recurrent state) at ``player``'s decision."""
        mask = np.asarray(mask, dtype=np.bool_)
        observation = _policy_observation(
            env, observation_version=self.observation_version, perspective=player, action_mask=mask
        )
        vector = torch.from_numpy(self.flattener.encode(observation)).to(self.device).unsqueeze(0)
        cards = torch.from_numpy(self.flattener.encode_cards(observation)).to(self.device).unsqueeze(0)
        with torch.no_grad():
            logits, value, next_hidden = self.model.forward_step(vector, hidden, cards)
            masked = self.model.masked_logits(logits, torch.from_numpy(mask).to(self.device).unsqueeze(0))
            probabilities = torch.softmax(masked, dim=-1)[0].cpu().numpy()
        probabilities[~mask] = 0.0
        return probabilities, float(value.reshape(-1)[0]), next_hidden

    def new_env(
        self,
        deck_a: list,
        deck_b: list,
        *,
        class_a: int,
        class_b: int,
        seed: int,
        starting_player: int,
        max_agent_steps: int = 1000,
    ) -> ShadowverseEnv:
        env = ShadowverseEnv(
            deck_a,
            deck_b,
            class_a=class_a,
            class_b=class_b,
            seed=seed,
            rulebook=self.rulebook,
            card_resolver=self.catalog.resolve,
            observation_version=self.observation_version,
            card_vocabulary=self.catalog.card_vocabulary,
            max_game_turns=MAX_GAME_TURNS,
            max_agent_steps=max_agent_steps,
            training_mode=True,
            match_setup=self.match_setup,
            starting_player=starting_player,
        )
        env.reset(seed=seed)
        return env


def _load_across_card_pools(
    checkpoint: Path, snapshot: WorkerAssetsSnapshot, device: str
) -> tuple[PPOTrainer, list[str]]:
    """The checkpoint's network for ``snapshot``'s card pool, as ``migrate_checkpoint`` would write
    it, without the optimizer and without writing a file."""
    payload = _load_payload(checkpoint)
    state = payload["trainer"]
    config = PPOConfig(**state["config"])
    if config.observation_version != "v4.1":
        raise ValueError(f"only observation v4.1 checkpoints load across card pools, not {config.observation_version}")
    trainer = PPOTrainer(snapshot, master_seed=int(state["master_seed"]), config=config, device=device)
    model_state = dict(payload["model_state"])
    saved_rows = int(model_state[EMBEDDING_KEY].shape[0])
    info = check_migration(ExperimentVersions(**payload["versions"]), trainer, saved_rows - 1)
    rows = int(trainer.model.state_dict()[EMBEDDING_KEY].shape[0])
    model_state[EMBEDDING_KEY] = _pad_rows(model_state[EMBEDDING_KEY], rows)
    trainer.model.load_state_dict(model_state)
    trainer.agent_steps = int(state["agent_steps"])
    trainer.update_count = int(state["update_count"])
    return trainer, list(info["changed"])
