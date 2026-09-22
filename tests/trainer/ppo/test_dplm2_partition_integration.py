"""Real manager assembly with synthetic Ray workers: preserves token rewards and metadata."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from verl import DataProto
from verl.experimental.reward_loop import reward_loop as rl
from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager


class IntegrationTest(unittest.TestCase):
    def score(self, n, cost_power, uneven=False, reward_model=None):
        obj = lambda xs: np.array(xs + [None], dtype=object)[:-1]
        lengths = [1000, 900, 700, 600, 150, 100, 80, 50]
        prompts = torch.zeros(n, 2, dtype=torch.long)
        responses = torch.zeros(n, 3, dtype=torch.long)
        data = DataProto.from_dict(
            tensors={
                "prompts": prompts,
                "responses": responses,
                "attention_mask": torch.ones(n, 5, dtype=torch.long),
                "identity": torch.arange(n),
            },
            non_tensors={
                "uid": obj([str(i // 8) for i in range(n)]),
                "extra_info": obj([{"seq": "A" * lengths[(i // 8) % 8]} for i in range(n)]),
            },
        )
        if uneven:
            data.non_tensor_batch["uid"][7] = "1"  # 7,9,8,... rows; total still divisible by 4
        sent = []

        def fake_worker(chunk):
            indices = chunk.batch["identity"].tolist()
            sent.append(indices)
            return [
                {
                    "reward_score": float(i),
                    "token_level_scores": [i / 10, i / 20, 0.0],
                    "reward_extra_info": {"identity": i},
                }
                for i in indices
            ]

        manager = rl.RewardLoopManager.__new__(rl.RewardLoopManager)
        manager.reward_model_manager = reward_model
        manager.reward_manager_cls = NaiveRewardManager
        manager.reward_loop_workers = [
            SimpleNamespace(compute_score_batch=SimpleNamespace(remote=fake_worker)) for _ in range(4)
        ]
        with (
            patch.dict(os.environ, {"VERL_REWARD_STRUCTURE_COST_POWER": str(cost_power)}),
            patch.object(rl.ray, "get", lambda x: x),
        ):
            out = manager.compute_rm_score(data)
        self.assertTrue(torch.equal(data.batch["identity"], torch.arange(n)), "input was mutated")
        self.assertEqual(out.non_tensor_batch["identity"].tolist(), list(range(n)))
        return out, sent

    def test_balanced_matches_unbalanced_scalar_vector_and_metadata(self):
        before, plain = self.score(64, 0)
        for power in (2, 3):
            after, balanced = self.score(64, power)
            self.assertNotEqual(plain, balanced)
            self.assertTrue(torch.equal(before.batch["rm_scores"], after.batch["rm_scores"]))

    def test_unequal_groups_and_padding_retain_original_semantics(self):
        before, plain = self.score(63, 0)
        after, fallback = self.score(63, 3)
        self.assertEqual(plain, fallback)
        self.assertTrue(torch.equal(before.batch["rm_scores"], after.batch["rm_scores"]))
        before, plain = self.score(64, 0, uneven=True)
        after, fallback = self.score(64, 3, uneven=True)
        self.assertEqual(plain, fallback)
        self.assertTrue(torch.equal(before.batch["rm_scores"], after.batch["rm_scores"]))

    def test_invalid_setting_fails_closed(self):
        model = SimpleNamespace(wake_up=Mock(), sleep=Mock())
        with self.assertRaisesRegex(ValueError, "must be 0, 2, or 3"):
            self.score(64, 4, reward_model=model)
        model.wake_up.assert_not_called()
        model.sleep.assert_not_called()
        self.score(64, 2, reward_model=model)
        model.wake_up.assert_called_once()
        model.sleep.assert_called_once()


if __name__ == "__main__":
    unittest.main()
