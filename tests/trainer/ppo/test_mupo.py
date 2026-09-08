from verl.trainer.ppo.mupo import (
    _format_canonical_structure,
    apply_mupo_token_mutations,
    anchor_only_advantages,
    build_batch_cluster_mutant_completions,
    build_mutant_completions,
    build_standard_ga_groups,
    canonicalize_c5_completion,
    final_dplm2_path,
    normalize_mutation_type,
    select_mgpo_mutant_groups,
    standard_ga_mutate,
)
import re
import torch
import numpy as np
import pytest

from verl.trainer.ppo.core_algos import (
    compute_mgpo_outcome_advantage,
    compute_mupo_grpo_outcome_advantage,
    compute_policy_loss_mupo_sft,
)


def test_standard_ga_is_deterministic_and_keeps_budget():
    first = standard_ga_mutate([1, 2, 3], num_children=5, mutation_rate=0.01, seed=7)
    second = standard_ga_mutate([1, 2, 3], num_children=5, mutation_rate=0.01, seed=7)
    assert first == second
    assert len(first) == 5
    assert all(child != [1, 2, 3] for child in first)


def test_anchor_only_advantage_does_not_use_mutants():
    values = anchor_only_advantages([1.0, 3.0, 100.0], [0, 0, 0], [False, False, True])
    assert values[2] == 0.0
    assert values[0] < 0 < values[1]


def test_group_builder_records_parent_provenance():
    groups = build_standard_ga_groups([[1, 2], [3, 4]], children_per_group=3, seed=11)
    assert [len(group) for group in groups] == [3, 3]
    assert all(item.parent_index in (0, 1) for item in groups[0])


def test_strategy_aliases():
    assert normalize_mutation_type("GA") == "standard_ga"
    assert normalize_mutation_type("batch-cluster-qd") == "BatchCluster-QD"


def test_raw_response_adapter_is_disabled():
    responses = torch.tensor([[10, 11, 12], [20, 21, 22], [30, 31, 32], [40, 41, 42]])
    with pytest.raises(RuntimeError, match="prompt-aligned C5P"):
        apply_mupo_token_mutations(
            responses, np.array(["a", "a", "a", "a"], dtype=object),
            strategy="MAPX", children_per_group=2, seed=3,
        )


def test_mgpo_selects_24_representatives_and_preserves_invariants():
    anchors = [[index, 0, 0] for index in range(8)]
    paths, rewards, parents = [], [], []
    for group, center in enumerate((0, 4095, 8191)):
        count = (20, 18, 18)[group]
        for offset in range(count):
            paths.append([center ^ (1 << (offset % 12)), offset, group * 4095])
            rewards.append(group + offset / 100.0)
            parents.append(offset % 8)

    first = select_mgpo_mutant_groups(paths, rewards, parents, anchors, [0.1] * 8)
    second = select_mgpo_mutant_groups(paths, rewards, parents, anchors, [0.1] * 8)

    assert first == second
    assert len(first.selected_indices) == 24
    assert sum(first.cluster_sizes) == 56
    assert all(size >= 8 for size in first.cluster_sizes)
    assert all(weight >= 0.2 for weight in first.group_weights)
    assert abs(sum(first.group_weights) - 4.0) < 1e-8
    assert all(0 < ratio <= 1 for ratio in first.pseudo_importance_ratios)


def test_mgpo_accepts_length_changing_archive():
    anchors = [[100 + index, 200 + index, 300 + index] for index in range(8)]
    paths = [[1000 + index * 7 + position for position in range(3 + index % 4)] for index in range(56)]
    result = select_mgpo_mutant_groups(
        paths,
        [index / 100.0 for index in range(56)],
        [index % 8 for index in range(56)],
        anchors,
        [0.1] * 8,
    )
    assert len(result.selected_indices) == 24


def test_mgpo_advantage_uses_anchor_only_baseline_and_mutant_proxy():
    rewards = torch.zeros(32, 2)
    rewards[:8, -1] = torch.arange(8, dtype=torch.float32)
    mask = torch.ones_like(rewards)
    is_mutant = np.asarray([False] * 8 + [True] * 24)
    mutant_advantages = np.asarray([0.0] * 8 + [1.0, -1.0] + [0.5] * 22)
    group_weights = np.asarray([2.0] * 8 + [1.5] * 24)
    offpolicy = np.asarray([1.0] * 8 + [0.8, 0.25] + [0.5] * 22)
    advantages, _ = compute_mgpo_outcome_advantage(
        rewards,
        mask,
        np.asarray(["prompt"] * 32, dtype=object),
        is_mutant,
        mutant_advantages,
        group_weights,
        offpolicy,
    )
    assert advantages[0, 0] < 0 < advantages[7, 0]
    assert torch.allclose(advantages[8], torch.full((2,), 1.5))
    assert torch.allclose(advantages[9], torch.full((2,), -0.375))


def test_mupo_policy_loss_caps_extreme_anchor_ratio():
    class Config(dict):
        clip_ratio = 0.2
        clip_ratio_low = 0.2
        clip_ratio_high = 0.2
        global_batch_info = {}

        def __getattr__(self, key):
            return self[key]

    config = Config(
        policy_loss={"mupo_mutant_loss_weight": 0.003, "mupo_ratio_log_cap": 4.0},
        clip_ratio_c=3.0,
    )
    old = torch.zeros(2, 2)
    current = torch.tensor([[100.0, -100.0], [0.0, 0.0]])
    advantages = torch.tensor([[-1.0, 1.0], [0.0, 0.0]])
    mask = torch.ones_like(old, dtype=torch.bool)
    loss, metrics = compute_policy_loss_mupo_sft(
        old, current, advantages, mask, config=config,
        is_mutant=torch.tensor([False, True]),
        mutant_sft_weight=torch.zeros(2),
    )
    assert torch.isfinite(loss)
    assert metrics["actor/mupo_ratio_max"] <= float(torch.exp(torch.tensor(4.0))) + 1e-5
    assert metrics["actor/mupo_ratio_max_raw"] > metrics["actor/mupo_ratio_max"]
    assert metrics["actor/mupo_ratio_cap_fraction"] == 1.0


def test_fixed_shape_noop_padding_is_gradient_neutral():
    """Padding keeps one dataloader step intact without becoming training data."""
    # Ordinary MuPO: 8 immutable PPO anchors + 8 zero-weight mutant slots.
    rewards = torch.zeros(16, 2)
    rewards[:8, -1] = torch.arange(8, dtype=torch.float32)
    mask = torch.ones_like(rewards)
    is_mutant = np.asarray([False] * 8 + [True] * 8)
    advantages, _ = compute_mupo_grpo_outcome_advantage(
        rewards,
        mask,
        np.asarray(["prompt"] * 16, dtype=object),
        is_mutant,
    )
    assert torch.count_nonzero(advantages[8:]) == 0
    assert advantages[0, 0] < 0 < advantages[7, 0]

    # Malformed anchors are also fixed-shape rows, but must be excluded from
    # the anchor baseline.  Keeping their response mask zero prevents a bad
    # C5 rollout from poisoning the next MGPO update.
    rewards = torch.zeros(32, 2)
    rewards[:8, -1] = torch.arange(8, dtype=torch.float32)
    mask = torch.ones_like(rewards)
    mask[2:5] = 0
    is_mutant = np.asarray([False] * 8 + [True] * 24)
    advantages, _ = compute_mgpo_outcome_advantage(
        rewards,
        mask,
        np.asarray(["prompt"] * 32, dtype=object),
        is_mutant,
        np.zeros(32, dtype=np.float32),
        np.asarray([1.0] * 8 + [0.0] * 24, dtype=np.float32),
        np.ones(32, dtype=np.float32),
    )
    assert torch.count_nonzero(advantages[2:5]) == 0
    assert torch.isfinite(advantages).all()

    # MGPO: 8 anchors + 24 padding slots.  Zero proxy advantage and zero group
    # weight make every padding token neutral while retaining exactly 32 rows.
    rewards = torch.zeros(32, 2)
    rewards[:8, -1] = torch.arange(8, dtype=torch.float32)
    mask = torch.ones_like(rewards)
    is_mutant = np.asarray([False] * 8 + [True] * 24)
    advantages, _ = compute_mgpo_outcome_advantage(
        rewards,
        mask,
        np.asarray(["prompt"] * 32, dtype=object),
        is_mutant,
        np.zeros(32, dtype=np.float32),
        np.asarray([1.0] * 8 + [0.0] * 24, dtype=np.float32),
        np.ones(32, dtype=np.float32),
    )
    assert torch.count_nonzero(advantages[8:]) == 0
    assert advantages[0, 0] < 0 < advantages[7, 0]


def test_mgpo_scores_with_custom_reward_loop_without_standalone_rm():
    """A custom reward function must work when no neural RM worker is configured."""
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    class FakeRewardLoopManager:
        def compute_rm_score(self, batch):
            return FakeRewardResult()

    class FakeRewardResult:
        def __init__(self):
            self.non_tensor_batch = {"score": np.asarray([2.0])}
            self.meta_info = {"reward_extra_keys": ["score"]}

    class FakeBatch:
        def __init__(self):
            self.batch = {"responses": torch.ones(1, 1)}
            self.non_tensor_batch = {"score": np.asarray([1.0]), "uid": np.asarray(["x"])}
            self.meta_info = {"reward_extra_keys": ["score"]}

        def union(self, reward_result):
            # The stale score must have been removed before strict union.
            assert "score" not in self.non_tensor_batch
            assert "reward_extra_keys" not in self.meta_info
            self.non_tensor_batch.update(reward_result.non_tensor_batch)
            self.meta_info.update(reward_result.meta_info)
            return self

    trainer = object.__new__(RayPPOTrainer)
    trainer.use_rm = False
    trainer.reward_loop_manager = FakeRewardLoopManager()

    result = trainer._score_mgpo_batch(FakeBatch())
    assert result.non_tensor_batch["score"].tolist() == [2.0]
    assert result.non_tensor_batch["uid"].tolist() == ["x"]
    assert result.meta_info["reward_extra_keys"] == ["score"]


def test_batchcluster_text_mutation_preserves_the_prompt_sequence():
    completions = []
    sequence = "ACDEFGHIKLMNPQRSTVWY"
    for anchor in range(8):
        path = [(position * 97 + anchor * 13) % 8192 for position in range(len(sequence))]
        blocks = "".join(
            _format_canonical_structure(sequence[::stride], path[::stride])
            for stride in (4, 2, 1)
        )
        completions.append(f"reasoning-{anchor}{blocks}done")

    mutants = build_batch_cluster_mutant_completions(
        completions,
        max_mutants=8,
        candidate_pool_size=64,
        require_novel=True,
        seed=17,
        mut_type="BatchCluster-QD",
        expected_sequence=sequence,
    )
    mutant_paths = [tuple(final_dplm2_path(item.completion)) for item in mutants]
    anchor_paths = {tuple(final_dplm2_path(item)) for item in completions}

    assert len(mutants) == 8
    assert len(set(mutant_paths)) == 8
    assert set(mutant_paths).isdisjoint(anchor_paths)


@pytest.mark.parametrize(
    "strategy",
    ["standard_ga", "seqQD", "BatchCluster-QD", "CAMP", "QDPP", "ISLE", "AOPS", "ELEX", "MAPX"],
)
def test_every_strategy_mutates_only_the_prompt_aligned_c5p_path(strategy):
    sequence = "ACDEFGHIKLMNPQRSTVWY"
    completions = []
    for anchor in range(8):
        path = [(position * 211 + anchor * 37) % 8192 for position in range(len(sequence))]
        blocks = "".join(
            _format_canonical_structure(sequence[::stride], path[::stride])
            for stride in (4, 2, 1)
        )
        completions.append(f"reasoning-{anchor}{blocks}suffix-{anchor}")
    kwargs = dict(
        max_mutants=8,
        require_novel=True,
        seed=29,
        mut_type=strategy,
        expected_sequence=sequence,
    )
    if strategy in {"BatchCluster-QD", "QDPP"}:
        mutants = build_batch_cluster_mutant_completions(
            completions, candidate_pool_size=64, parent_fitness=[float(index) for index in range(8)], **kwargs
        )
    else:
        mutants = build_mutant_completions(completions, operator="evolution", **kwargs)

    assert len(mutants) == 8
    assert len({tuple(final_dplm2_path(item.completion)) for item in mutants}) == 8
    for mutant in mutants:
        canonical, path = canonicalize_c5_completion(mutant.completion, sequence)
        assert canonical == mutant.completion
        assert len(path) == len(sequence)
        assert mutant.completion.startswith(f"reasoning-{mutant.parent_index}")
        assert mutant.completion.endswith(f"suffix-{mutant.parent_index}")
        parent_blocks = re.findall(
            r"<protein_structure>.*?</protein_structure>", completions[mutant.parent_index], re.S
        )
        mutant_blocks = re.findall(r"<protein_structure>.*?</protein_structure>", mutant.completion, re.S)
        assert mutant_blocks[:-1] == parent_blocks[:-1]


def test_canonical_c5_accepts_refinement_trajectory_and_mutates_only_final_block():
    sequence = "ACDEFGHI"
    paths = [
        [100 + index for index in range(len(sequence))],
        [200 + index for index in range(len(sequence))],
    ]
    completion = (
        _format_canonical_structure(sequence[::4], paths[0][::4])
        + _format_canonical_structure(sequence[::2], paths[0][::2])
        + _format_canonical_structure(sequence, paths[0])
        + _format_canonical_structure(sequence, paths[1])
    )
    canonical, parsed = canonicalize_c5_completion(completion, sequence)
    # A valid refinement trajectory is an immutable model output.  Parsing it
    # must not silently turn it into a shorter or otherwise different SFT
    # target; mutation below changes only the final structure path.
    assert canonical == completion
    assert canonical.count("<protein_structure>") == 4
    assert canonical.count("</protein_structure>") == 4
    assert parsed == paths[1]

    mutant_path = [value ^ 1 for value in paths[1]]
    from verl.trainer.ppo.mupo import replace_final_dplm2_path

    mutant = replace_final_dplm2_path(completion, mutant_path)
    before = re.findall(r"<protein_structure>.*?</protein_structure>", completion, re.S)
    after = re.findall(r"<protein_structure>.*?</protein_structure>", mutant, re.S)
    assert before[:-1] == after[:-1]
    assert final_dplm2_path(mutant) == mutant_path


def test_canonical_c5_recovers_latest_complete_refinement_before_truncated_tail():
    sequence = "ACDEFGHI"
    first = [100 + index for index in range(len(sequence))]
    latest = [200 + index for index in range(len(sequence))]
    completion = (
        "reasoning"
        + _format_canonical_structure(sequence[::4], first[::4])
        + _format_canonical_structure(sequence[::2], first[::2])
        + _format_canonical_structure(sequence, first)
        + _format_canonical_structure(sequence, latest)
        + "<protein_structure>A<dplm2_0001>C<dplm2_0002>"
    )

    canonical, parsed = canonicalize_c5_completion(completion, sequence)

    assert parsed == latest
    assert canonical.startswith("reasoning")
    assert canonical.count("<protein_structure>") == 3
    assert canonical.count("</protein_structure>") == 3
    assert final_dplm2_path(canonical) == latest
    assert "<dplm2_0001>" not in canonical


def test_canonical_c5_ignores_closed_partial_refinement_after_complete_block():
    sequence = "ACDEFGHI"
    path = [300 + index for index in range(len(sequence))]
    partial_sequence = sequence[:-1]
    partial_path = [700 + index for index in range(len(partial_sequence))]
    completion = (
        _format_canonical_structure(sequence[::4], path[::4])
        + _format_canonical_structure(sequence[::2], path[::2])
        + _format_canonical_structure(sequence, path)
        + _format_canonical_structure(partial_sequence, partial_path)
    )

    canonical, parsed = canonicalize_c5_completion(completion, sequence)

    assert parsed == path
    assert canonical.count("<protein_structure>") == 3
    assert final_dplm2_path(canonical) == path


def test_canonical_c5_repairs_residue_labels_changed_by_rollout():
    expected_sequence = "ACDE"
    emitted_sequence = "ACFE"
    path = [100, 200, 300, 400]
    completion = "".join(
        _format_canonical_structure(emitted_sequence[::stride], path[::stride])
        for stride in (4, 2, 1)
    )

    canonical, parsed = canonicalize_c5_completion(completion, expected_sequence)

    assert parsed == path
    assert canonical != completion
    assert canonical.count("<protein_structure>") == 3
    assert canonical.endswith(_format_canonical_structure(expected_sequence, path))
