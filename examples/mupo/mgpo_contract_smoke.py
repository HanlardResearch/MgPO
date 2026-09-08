#!/usr/bin/env python3
"""CUDA-free MGPO contract smoke for the pinned verl runtime image."""

import numpy as np
import torch

from verl.trainer.ppo.core_algos import compute_mgpo_outcome_advantage
from verl.trainer.ppo.mupo import select_mgpo_mutant_groups


def main() -> None:
    anchors = [[index, 0, 0] for index in range(8)]
    paths, rewards, parents = [], [], []
    for group, center in enumerate((0, 4095, 8191)):
        for offset in range((20, 18, 18)[group]):
            paths.append([center ^ (1 << (offset % 12)), offset, group * 4095])
            rewards.append(group + offset / 100.0)
            parents.append(offset % 8)
    selection = select_mgpo_mutant_groups(paths, rewards, parents, anchors, [0.1] * 8)
    assert len(selection.selected_indices) == 24
    assert sum(selection.cluster_sizes) == 56
    assert min(selection.cluster_sizes) >= 8
    assert abs(sum(selection.group_weights) - 4.0) < 1e-8

    token_rewards = torch.zeros(32, 2)
    token_rewards[:8, -1] = torch.arange(8, dtype=torch.float32)
    is_mutant = np.asarray([False] * 8 + [True] * 24)
    mutant_advantages = np.asarray([0.0] * 8 + [1.0, -1.0] + [0.5] * 22)
    group_weights = np.asarray([2.0] * 8 + [1.5] * 24)
    offpolicy = np.asarray([1.0] * 8 + [0.8, 0.25] + [0.5] * 22)
    advantages, _ = compute_mgpo_outcome_advantage(
        token_rewards,
        torch.ones_like(token_rewards),
        np.asarray(["prompt"] * 32, dtype=object),
        is_mutant,
        mutant_advantages,
        group_weights,
        offpolicy,
    )
    assert torch.allclose(advantages[8], torch.full((2,), 1.5))
    assert torch.allclose(advantages[9], torch.full((2,), -0.375))
    print("MGPO_CONTRACT_OK", selection.cluster_sizes)


if __name__ == "__main__":
    main()
