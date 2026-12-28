"""Continue training across card-pool changes (svwb-ai).

SWB-RL refuses a checkpoint whose catalog, rulebook, coverage report, training pool or card
vocabulary differ from the runtime's, so every card batch would restart training from scratch.
``migrate_checkpoint`` turns a checkpoint of an earlier card pool into one for the current pool:

- Must match:
  - observation version and schema (compared at the checkpoint's vocabulary size, because the
    schema records the size);
  - action layout;
  - seed-derivation and class-schedule versions;
  - match setup;
  - the training configuration.
- Card vocabulary: the checkpoint's vocabulary must be a prefix of the runtime's. An append-only
  order (``--card-vocabulary``; svwb-ai keeps it in ``configs/card_vocab.json``) guarantees that.
  The default sorted order shifts indices whenever cards are added.
- May differ: catalog, rulebook, coverage-report and training-pool hashes. The result lists the
  ones that changed.

Only observation v4.1 can migrate. It names cards by vocabulary index, so its layout does not
depend on the vocabulary size. v3 and v4 hold per-card vectors as wide as the vocabulary, so their
input layer would change.

New cards' embedding rows, and their Adam moments, start at zero (row 0, padding, is zero too).
League history (frozen past checkpoints) was trained on the old card pool and is dropped. Training
counters carry over.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from swb.rl.checkpoint import _load_payload, _versions, save_checkpoint_atomic
from swb.rl.ppo import PPOConfig, PPOTrainer
from swb.rl.versioning import ExperimentVersions, observation_schema_manifest, stable_json_sha256

STRICT_FIELDS = (
    "observation_version",
    "action_layout_version",
    "action_layout_sha256",
    "seed_derivation_version",
    "class_schedule_version",
    "match_setup",
)
CARD_POOL_FIELDS = ("catalog_sha256", "rulebook_sha256", "coverage_report_sha256", "training_pool_sha256")
EMBEDDING_KEY = "card_embedding.weight"
COUNTERS = ("agent_steps", "update_count", "next_episode_id", "completed_episodes")


def load_card_vocabulary(path: str | Path) -> tuple[int, ...]:
    """A vocabulary order from JSON: a list of card IDs, or {"card_ids": [...]}."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    card_ids = payload["card_ids"] if isinstance(payload, dict) else payload
    return tuple(int(card_id) for card_id in card_ids)


def vocabulary_sha256(card_ids) -> str:
    return hashlib.sha256(json.dumps(list(card_ids), separators=(",", ":")).encode("ascii")).hexdigest()


def _schema_sha256_at_size(env, size: int) -> str:
    manifest = observation_schema_manifest(env)
    manifest["card_vocabulary_size"] = size
    return stable_json_sha256(manifest)


def check_migration(saved: ExperimentVersions, trainer: PPOTrainer, saved_vocabulary_size: int) -> dict:
    """Raise unless ``saved`` can migrate to ``trainer``'s card pool; report what changes."""
    runtime = _versions(trainer)
    problems = [field for field in STRICT_FIELDS if getattr(saved, field) != getattr(runtime, field)]
    if _schema_sha256_at_size(trainer.env, saved_vocabulary_size) != saved.observation_schema_sha256:
        problems.append("observation_schema_sha256")
    vocabulary = trainer.assets.catalog.card_vocabulary
    if (
        len(vocabulary) < saved_vocabulary_size
        or vocabulary_sha256(vocabulary[:saved_vocabulary_size]) != saved.card_vocabulary_sha256
    ):
        problems.append("card_vocabulary (the checkpoint's is not a prefix of the runtime's)")
    if problems:
        raise ValueError("checkpoint cannot migrate to this card pool: " + ", ".join(problems))
    return {
        "changed": [field for field in CARD_POOL_FIELDS if getattr(saved, field) != getattr(runtime, field)],
        "vocabulary_size": {"checkpoint": saved_vocabulary_size, "runtime": len(vocabulary)},
    }


def _pad_rows(tensor: torch.Tensor, rows: int) -> torch.Tensor:
    if tensor.shape[0] > rows:
        raise ValueError(f"cannot shrink {tuple(tensor.shape)} to {rows} rows")
    if tensor.shape[0] == rows:
        return tensor
    padding = torch.zeros((rows - tensor.shape[0], *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)
    return torch.cat([tensor, padding], dim=0)


def migrate_checkpoint(source: str | Path, destination: str | Path, snapshot, *, device: str = "cpu") -> dict:
    """Write ``destination``: ``source``'s network and optimizer for ``snapshot``'s card pool."""
    payload = _load_payload(source)
    trainer_state = payload["trainer"]
    config = PPOConfig(**trainer_state["config"])
    if config.observation_version != "v4.1":
        raise ValueError(f"only observation v4.1 checkpoints can migrate, not {config.observation_version}")
    if config.opponent_external_manifest is not None:
        raise ValueError("external opponent manifests cannot migrate across card pools")
    trainer = PPOTrainer(snapshot, master_seed=int(trainer_state["master_seed"]), config=config, device=device)
    model_state = dict(payload["model_state"])
    saved_rows = int(model_state[EMBEDDING_KEY].shape[0])
    info = check_migration(ExperimentVersions(**payload["versions"]), trainer, saved_rows - 1)
    rows = int(trainer.model.state_dict()[EMBEDDING_KEY].shape[0])
    model_state[EMBEDDING_KEY] = _pad_rows(model_state[EMBEDDING_KEY], rows)
    trainer.model.load_state_dict(model_state)
    optimizer_state = payload["optimizer_state"]
    index = [name for name, _ in trainer.model.named_parameters()].index(EMBEDDING_KEY)
    moments = optimizer_state["state"].get(index, {})
    for key in ("exp_avg", "exp_avg_sq"):
        if key in moments:
            moments[key] = _pad_rows(moments[key], rows)
    trainer.optimizer.load_state_dict(optimizer_state)
    for counter in COUNTERS:
        setattr(trainer, counter, int(trainer_state[counter]))
    save_checkpoint_atomic(destination, trainer)
    return {**info, "source": str(source), "destination": str(destination), "league_history": "dropped"}
