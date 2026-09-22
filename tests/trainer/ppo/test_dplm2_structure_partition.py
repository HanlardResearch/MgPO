"""Row identity, group integrity and real DataProto round-trip checks."""

import unittest

import numpy as np
import torch

from verl import DataProto
from verl.experimental.reward_loop.structure_partition import structure_partition_order


def sample(lengths, size=8):
    n = len(lengths) * size
    obj = lambda xs: np.array(xs + [None], dtype=object)[:-1]
    return DataProto.from_dict(
        tensors={"identity": torch.arange(n).reshape(n, 1), "scores": torch.arange(n * 3).reshape(n, 3)},
        non_tensors={
            "uid": obj([str(i) for i in range(len(lengths)) for _ in range(size)]),
            "extra_info": obj([{"seq": "A" * length} for length in lengths for _ in range(size)]),
        },
    )


class PartitionTest(unittest.TestCase):
    def test_group_integrity_and_restore(self):
        data = sample([1000, 900, 700, 600, 150, 100, 80, 50])
        for power in (2, 3):
            order = structure_partition_order(data, 4, power)
            self.assertEqual(sorted(order), list(range(len(data))))
            moved = data.select_idxs(order)
            destinations = {}
            for worker, chunk in enumerate(moved.chunk(4)):
                self.assertEqual(len(chunk), 16)
                for uid in chunk.non_tensor_batch["uid"]:
                    destinations.setdefault(uid, set()).add(worker)
            self.assertTrue(all(len(slots) == 1 for slots in destinations.values()))
            moved.reorder(torch.argsort(torch.tensor(order)))
            self.assertTrue(torch.equal(moved.batch["scores"], data.batch["scores"]))
            self.assertEqual(moved.non_tensor_batch["uid"].tolist(), data.non_tensor_batch["uid"].tolist())
            self.assertEqual(
                moved.non_tensor_batch["extra_info"].tolist(), data.non_tensor_batch["extra_info"].tolist()
            )

    def test_balances_cost(self):
        data = sample([1000, 900, 700, 600, 150, 100, 80, 50])
        cost = lambda part: sum(len(e["seq"]) ** 2 for e in part.non_tensor_batch["extra_info"])
        before = [cost(c) for c in data.chunk(4)]
        after = [cost(c) for c in data.select_idxs(structure_partition_order(data, 4)).chunk(4)]
        self.assertLess(max(after) - min(after), max(before) - min(before))

    def test_fallback_for_unsupported_shapes(self):
        data = sample([100, 200, 300])
        self.assertIsNone(structure_partition_order(data, 2))  # 3 groups cannot split equally
        self.assertIsNone(structure_partition_order(data, 1))
        data = sample([100, 200, 300, 400])
        data.non_tensor_batch["extra_info"][0] = {}
        self.assertIsNone(structure_partition_order(data, 2))
        data = sample([100, 200, 300, 400])
        data.non_tensor_batch["uid"][0] = "a-new-group"
        self.assertIsNone(structure_partition_order(data, 2))
        self.assertIsNone(structure_partition_order(data.select_idxs([]), 2))


if __name__ == "__main__":
    unittest.main()
