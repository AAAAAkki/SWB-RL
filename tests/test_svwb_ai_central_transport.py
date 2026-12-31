"""svwb-ai: the shared-memory central transport (RolloutConfig.central_transport)."""

from __future__ import annotations

import math
import multiprocessing as mp
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.train_ppo import _resume_runtime_config
from swb.db.repository import CardRepository
from swb.rl import vector_rollout
from swb.rl.checkpoint import load_checkpoint, save_checkpoint_atomic
from swb.rl.policy import ENTITY_ACTION_POLICY_ARCHITECTURE
from swb.rl.ppo import PPOConfig, PPOTrainer
from swb.rl.runtime import WorkerAssetsSnapshot
from swb.rl.vector_rollout import (
    RolloutConfig,
    SharedRequestArrays,
    _read_shared_request,
    _receive_response,
    _write_shared_request,
)

DATABASE = Path(__file__).resolve().parents[1] / "data" / "cards.sqlite3"
# A tiny network on the observations svwb-ai trains (v4.1, entity_action_v1); one wave of two
# episodes, each cut at 8 decisions.
SMALL = dict(
    observation_version="v4.1",
    policy_architecture=ENTITY_ACTION_POLICY_ARCHITECTURE,
    card_embedding_dim=16,
    model_dim=32,
    transformer_layers=1,
    attention_heads=2,
    feedforward_dim=64,
    hidden_size=32,
    rollout_steps=16,
    rollout_workers=2,
    sequence_length=4,
    minibatch_sequences=2,
    update_epochs=1,
    max_agent_steps_per_episode=8,
    training_class_ids=(1, 2),
    opponent_current_weight=1.0,
    opponent_historical_weight=0.0,
)


def _request_arrays(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)  # the shapes and dtypes of a v4.1 request
    return (
        rng.random(15757, dtype=np.float32),
        rng.integers(0, 900, size=1290, dtype=np.int64),
        rng.random(112) < 0.3,
    )


class SharedBufferTests(unittest.TestCase):
    def test_arrays_round_trip_as_copies(self) -> None:
        buffer = np.zeros(vector_rollout.SHARED_REQUEST_BUFFER_BYTES, dtype=np.uint8)
        arrays = _request_arrays(1)
        shared = _write_shared_request(buffer, arrays)
        self.assertIsInstance(shared, SharedRequestArrays)
        self.assertTrue(all(offset % 8 == 0 for _, _, offset in shared.layout))
        read = _read_shared_request(buffer, shared)
        for original, copy in zip(arrays, read, strict=True):
            self.assertEqual(copy.dtype, original.dtype)
            self.assertTrue(np.array_equal(copy, original))
        buffer[:] = 0  # the worker reuses its buffer for its next request
        self.assertTrue(np.array_equal(read[0], arrays[0]))

    def test_a_request_too_large_for_the_buffer_is_not_written(self) -> None:
        buffer = np.zeros(1024, dtype=np.uint8)
        self.assertIsNone(_write_shared_request(buffer, _request_arrays(2)))
        self.assertTrue(np.all(buffer == 0))

    def test_a_closed_answer_pipe_reads_as_interrupted(self) -> None:
        answers, sender = mp.get_context("spawn").Pipe(duplex=False)
        sender.send(("policy_action", 1, 2, 3, 4))
        sender.close()
        self.assertEqual(_receive_response(answers), ("policy_action", 1, 2, 3, 4))
        self.assertIsNone(_receive_response(answers))

    def test_unknown_transports_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "central_transport"):
            RolloutConfig(master_seed=1, central_transport="socket")
        with self.assertRaisesRegex(ValueError, "central_transport"):
            PPOConfig(central_transport="socket")


class SharedMemoryRolloutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshot = WorkerAssetsSnapshot.build(CardRepository(DATABASE))

    def _collect(self, transport: str):
        """One collected wave and one update; also counts the requests read from shared buffers."""
        reads = []

        def counting_read(buffer, shared):
            reads.append(shared)
            return _read_shared_request(buffer, shared)

        trainer = PPOTrainer(self.snapshot, master_seed=917, config=PPOConfig(**SMALL, central_transport=transport))
        try:
            with mock.patch.object(vector_rollout, "_read_shared_request", counting_read):
                records, bootstrap, boundaries = trainer.collect_rollout()
            metrics = trainer.update(records, bootstrap)
        finally:
            trainer.close()
        return records, bootstrap, boundaries, metrics, len(reads)

    def test_shared_memory_collects_what_the_queue_collects(self) -> None:
        expected, expected_bootstrap, expected_boundaries, _, queue_reads = self._collect("queue")
        actual, bootstrap, boundaries, metrics, shared_reads = self._collect("shared_memory")
        self.assertEqual(queue_reads, 0)
        self.assertEqual(shared_reads, len(actual))  # every request crossed through a shared buffer
        self.assertTrue(all(math.isfinite(value) for value in metrics.values()))
        self.assertEqual(boundaries, expected_boundaries)
        self.assertEqual(set(bootstrap), set(expected_bootstrap))
        self.assertEqual(len(actual), len(expected))
        # Records come per episode in decision order; batching may differ, so values are compared
        # to floating-point tolerance and everything else exactly.
        for want, got in zip(expected, actual, strict=True):
            self.assertEqual((got.episode_id, got.player_id, got.action), (want.episode_id, want.player_id, want.action))
            self.assertTrue(np.array_equal(got.observation, want.observation))
            self.assertTrue(np.array_equal(got.card_indices, want.card_indices))
            self.assertTrue(np.array_equal(got.action_mask, want.action_mask))
            self.assertAlmostEqual(got.old_log_prob, want.old_log_prob, places=5)
            self.assertAlmostEqual(got.value, want.value, places=5)
            self.assertEqual(got.reward, want.reward)

    def test_requests_that_outgrow_the_buffer_travel_in_the_message(self) -> None:
        with mock.patch.object(vector_rollout, "SHARED_REQUEST_BUFFER_BYTES", 1024):
            records, _, _, metrics, shared_reads = self._collect("shared_memory")
        self.assertEqual(shared_reads, 0)
        self.assertEqual(len(records), 16)
        self.assertTrue(all(math.isfinite(value) for value in metrics.values()))


class TransportConfigTests(unittest.TestCase):
    def test_resume_can_switch_the_transport_alone(self) -> None:
        before = PPOConfig(rollout_workers=4)
        after = _resume_runtime_config(before, rollout_workers=4, rollout_worker_threads=2,
                                       central_inference_batch_wait_ms=0.5, central_transport="shared_memory")
        self.assertEqual(after, replace(before, central_transport="shared_memory"))
        self.assertEqual(_resume_runtime_config(after, rollout_workers=4, rollout_worker_threads=2,
                                                central_inference_batch_wait_ms=0.5), after)

    def test_checkpoints_keep_the_transport_and_resume_may_override_it(self) -> None:
        snapshot = WorkerAssetsSnapshot.build(CardRepository(DATABASE))
        config = PPOConfig(**{**SMALL, "rollout_workers": 1}, central_transport="shared_memory")
        with tempfile.TemporaryDirectory() as scratch:
            checkpoint = Path(scratch) / "net.pt"
            save_checkpoint_atomic(checkpoint, PPOTrainer(snapshot, master_seed=5, config=config))
            self.assertEqual(load_checkpoint(checkpoint, snapshot).config.central_transport, "shared_memory")
            resumed = load_checkpoint(checkpoint, snapshot, config_overrides={"central_transport": "queue"})
            self.assertEqual(resumed.config.central_transport, "queue")


if __name__ == "__main__":
    unittest.main()
