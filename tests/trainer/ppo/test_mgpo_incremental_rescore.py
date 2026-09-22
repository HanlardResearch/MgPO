import copy
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.ppo.mupo import _format_canonical_structure
from verl.trainer.ppo.ray_trainer import RayPPOTrainer

Base = RayPPOTrainer
Candidate = RayPPOTrainer


def data():
    return DataProto.from_dict(
        tensors={"responses": torch.arange(24).reshape(4, 6), "lengths": torch.tensor([6, 5, 4, 6])},
        non_tensors={"uid": np.array(["a", "b", "c", "d"], dtype=object)},
        meta_info={"context": "unchanged"},
    )


class Score:
    def __init__(self, schema="normal"):
        self.calls = []
        self.schema = schema

    def __call__(self, batch):
        self.calls.append(batch.non_tensor_batch["uid"].tolist())
        reward = torch.zeros_like(batch.batch["responses"], dtype=torch.float)
        values = batch.batch["responses"].sum(-1).float()
        for i, length in enumerate(batch.batch["lengths"].tolist()):
            # Include token contributions so copying only terminal scores fails.
            reward[i, :length] = 0.25
            reward[i, length - 1] += values[i]
        extras = {"score": values.numpy(), "tag": np.array([f"v{x}" for x in values.tolist()], dtype=object)}
        if self.schema == "new":
            extras["new"] = np.ones(len(batch))
        return DataProto.from_dict(
            tensors={"rm_scores": reward}, non_tensors=extras, meta_info={"reward_extra_keys": list(extras)}
        )


def trainer(cls, scorer):
    obj = object.__new__(cls)
    obj.reward_loop_manager = SimpleNamespace()
    obj._compute_reward_colocate = scorer
    return obj


class IncrementalTest(unittest.TestCase):
    def test_changed_rows_match_full_including_moved_terminal_and_metadata(self):
        scorer = Score()
        candidate = trainer(Candidate, scorer)
        batch = candidate._score_mgpo_batch(data())
        batch.batch["lengths"][[3, 1]] = torch.tensor([2, 3])
        batch.batch["responses"][[3, 1]] += 100
        expected = trainer(Base, Score())._score_mgpo_batch(copy.deepcopy(batch))
        untouched = batch.batch["rm_scores"][[0, 2]].clone()
        actual = candidate._score_mgpo_batch(batch, rows=[3, 1])
        self.assertEqual(scorer.calls, [["a", "b", "c", "d"], ["d", "b"]])
        self.assertTrue(torch.equal(actual.batch["rm_scores"], expected.batch["rm_scores"]))
        self.assertTrue(torch.equal(untouched, actual.batch["rm_scores"][[0, 2]]))
        for key in expected.non_tensor_batch:
            np.testing.assert_array_equal(actual.non_tensor_batch[key], expected.non_tensor_batch[key])
        self.assertEqual(actual.meta_info, expected.meta_info)

    def test_empty_all_rows_and_missing_initial_score(self):
        scorer = Score()
        candidate = trainer(Candidate, scorer)
        batch = data()
        self.assertIs(candidate._score_mgpo_batch(batch, rows=[]), batch)
        self.assertEqual(scorer.calls, [])
        candidate._score_mgpo_batch(batch, rows=[1])
        self.assertEqual(scorer.calls, [["a", "b", "c", "d"]])
        candidate._score_mgpo_batch(batch, rows=[3, 2, 1, 0])
        self.assertEqual(scorer.calls[-1], ["a", "b", "c", "d"])

    def test_schema_change_falls_back_to_full(self):
        scorer = Score()
        candidate = trainer(Candidate, scorer)
        batch = candidate._score_mgpo_batch(data())
        scorer.schema = "new"
        out = candidate._score_mgpo_batch(batch, rows=[2])
        self.assertEqual(scorer.calls[-2:], [["c"], ["a", "b", "c", "d"]])
        np.testing.assert_array_equal(out.non_tensor_batch["new"], np.ones(4))

    def test_invalid_rows_fail_before_scoring(self):
        scorer = Score()
        candidate = trainer(Candidate, scorer)
        for indices in ([1, 1], [-1], [4], [[1]], [1.5], ["1"], [True]):
            with self.assertRaises(ValueError):
                candidate._score_mgpo_batch(data(), rows=indices)
        self.assertEqual(scorer.calls, [])

    def test_scoring_error_does_not_overwrite_old_rewards(self):
        candidate = trainer(Candidate, Score())
        batch = candidate._score_mgpo_batch(data())
        saved = batch.batch["rm_scores"].clone()

        def fail(_):
            raise RuntimeError("score failed")

        candidate._compute_reward_colocate = fail
        with self.assertRaisesRegex(RuntimeError, "score failed"):
            candidate._score_mgpo_batch(batch, rows=[1])
        self.assertTrue(torch.equal(saved, batch.batch["rm_scores"]))

    def test_canonicalization_reports_only_repaired_rows_and_keeps_other_inputs(self):
        class Tokenizer:
            pad_token_id = 0

            def encode(self, text, add_special_tokens=False):
                return list(map(ord, text))

            def decode(self, ids, skip_special_tokens=False):
                return "".join(chr(i) for i in ids if i)

        seq, path = "ACDEF", [1, 2, 3, 4, 5]
        canonical = "".join(_format_canonical_structure(seq[::s], path[::s]) for s in (4, 2, 1))
        broken = _format_canonical_structure(seq, path)
        texts = [canonical, broken, "invalid"]
        cap, prompt_len = 512, 4
        responses = torch.zeros(3, cap, dtype=torch.long)
        mask = torch.zeros(3, cap + prompt_len, dtype=torch.long)
        mask[:, :prompt_len] = 1
        for i, value in enumerate(texts):
            responses[i, : len(value)] = torch.tensor(list(map(ord, value)))
            mask[i, prompt_len : prompt_len + len(value)] = 1
        prompts = torch.ones(3, prompt_len, dtype=torch.long)
        batch = DataProto.from_dict(
            tensors={
                "responses": responses,
                "prompts": prompts,
                "input_ids": torch.cat([prompts, responses], -1),
                "attention_mask": mask,
                "response_mask": mask[:, prompt_len:].clone(),
                "position_ids": (mask.cumsum(-1) - 1).clamp_min(0)[:, None, :].repeat(1, 3, 1),
            },
            non_tensors={"uid": np.array(["x"] * 3, dtype=object)},
        )
        original = copy.deepcopy(batch)
        obj = object.__new__(Candidate)
        obj.tokenizer = Tokenizer()
        obj.config = OmegaConf.create({"trainer": {}, "algorithm": {"mupo": {"objective": "mgpo"}}})
        changed = []
        out, repaired, invalid = obj._canonicalize_anchor_batch(
            batch, {"x": [0, 1, 2]}, {"x": seq}, repaired_rows=changed
        )
        self.assertEqual((repaired, invalid, changed), (1, 1, [1]))
        self.assertEqual(obj.tokenizer.decode(out.batch["responses"][1]), canonical)
        self.assertEqual(out.batch["position_ids"].shape, (3, 3, 516))
        for key in original.batch.keys():
            self.assertTrue(torch.equal(out.batch[key][[0, 2]], original.batch[key][[0, 2]]), key)
        changed = []
        _, repaired, invalid = obj._canonicalize_anchor_batch(out, {"x": [0, 1, 2]}, {"x": seq}, repaired_rows=changed)
        self.assertEqual((repaired, invalid, changed), (0, 1, []))


if __name__ == "__main__":
    unittest.main()
