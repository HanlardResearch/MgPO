"""Under the MGPO policy loss, a mutant row's old log prob cannot change anything the trainer emits.

``compute_policy_loss_mgpo`` forms its per-sequence weight as ``where(row_is_mutant, 1, anchor_topr)``.
A mutant row is therefore weighted by one whatever its old log prob is, which is what lets the trainer
run the old-log-prob forward pass over the anchor rows alone.  That claim is worth pinning down with a
test rather than a reading of the code, because it is the whole justification for skipping three
quarters of that pass.

The tests below replace the mutant rows' old log prob with values that have nothing to do with the
policy and check that the loss and its metrics come back bit-identical, and then check the converse on
an anchor row so that the first test cannot pass vacuously.

What these tests establish is that the loss never reads a skipped row.  They say nothing about whether
an *anchor* row's log prob comes back bit-identical from a forward pass over fewer rows - that depends
on how the backend packs micro-batches, and the trainer guards it by narrowing the pass only under the
dynamic token-budget path, whose micro-batch cap of one sequence leaves each row's shape alone.  The
trainer can check that on a real batch with ``MGPO_VERIFY_OLD_LOG_PROB_ROWS=1``.

Narrowing is opt-in through ``MGPO_NARROW_OLD_LOG_PROB=1``; the guard tests switch it on.
"""

import numpy as np
import pytest
import torch

from verl.trainer.ppo.core_algos import compute_policy_loss_mgpo
from verl.trainer.ppo.mupo import mgpo_rows_whose_old_log_prob_reaches_the_loss

ROWS = 32
RESPONSE_LENGTH = 16
MUTANTS_PER_PROMPT = 3  # 8 anchors and 24 mutants per prompt in production, the same 1:3 ratio


class LossConfig:
    """The only thing ``compute_policy_loss_mgpo`` reads off its config."""

    global_batch_info = {"dp_size": 1, "batch_num_tokens": None, "global_batch_size": None}


def make_batch(seed: int = 7):
    generator = torch.Generator().manual_seed(seed)
    log_prob = -torch.rand(ROWS, RESPONSE_LENGTH, generator=generator)
    old_log_prob = log_prob + 0.01 * torch.randn(ROWS, RESPONSE_LENGTH, generator=generator)
    advantages = torch.randn(ROWS, 1, generator=generator).expand(ROWS, RESPONSE_LENGTH).contiguous()
    response_mask = torch.ones(ROWS, RESPONSE_LENGTH, dtype=torch.bool)
    response_mask[:, -3:] = False  # a ragged tail, as real responses have
    is_mutant = torch.zeros(ROWS, dtype=torch.bool)
    is_mutant[ROWS // (MUTANTS_PER_PROMPT + 1) :] = True
    return log_prob, old_log_prob, advantages, response_mask, is_mutant


def run_loss(log_prob, old_log_prob, advantages, response_mask, is_mutant):
    return compute_policy_loss_mgpo(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=response_mask,
        config=LossConfig(),
        is_mutant=is_mutant,
    )


def test_replacing_every_mutant_row_old_log_prob_changes_nothing():
    log_prob, old_log_prob, advantages, response_mask, is_mutant = make_batch()
    baseline_loss, baseline_metrics = run_loss(log_prob, old_log_prob, advantages, response_mask, is_mutant)

    generator = torch.Generator().manual_seed(11)
    for replacement in (
        torch.zeros(ROWS, RESPONSE_LENGTH),  # what the trainer leaves skipped rows at
        100.0 * torch.randn(ROWS, RESPONSE_LENGTH, generator=generator),
        torch.full((ROWS, RESPONSE_LENGTH), -1e4),
    ):
        mangled = torch.where(is_mutant.unsqueeze(-1), replacement, old_log_prob)
        loss, metrics = run_loss(log_prob, mangled, advantages, response_mask, is_mutant)
        assert torch.equal(loss, baseline_loss)
        assert metrics == baseline_metrics
        assert torch.isfinite(loss)


def test_changing_an_anchor_row_old_log_prob_does_change_the_loss():
    """Without this the test above would also pass on a loss that ignores old log probs entirely."""
    log_prob, old_log_prob, advantages, response_mask, is_mutant = make_batch()
    baseline_loss, _ = run_loss(log_prob, old_log_prob, advantages, response_mask, is_mutant)

    anchors = (~is_mutant).nonzero().flatten()
    # The weight only bites on an anchor whose advantage is negative; pick one and raise its old log
    # prob, which drives the sequence log ratio negative and the weight below one.
    negative = [row for row in anchors.tolist() if advantages[row, 0] < 0]
    assert negative, "the fixture needs at least one negative-advantage anchor"
    moved = old_log_prob.clone()
    moved[negative[0]] += 1.0
    loss, metrics = run_loss(log_prob, moved, advantages, response_mask, is_mutant)
    assert not torch.equal(loss, baseline_loss)
    assert metrics["actor/mgpo_anchor_topr_weight"] < 1.0


def test_mutant_rows_stay_weighted_by_one_even_where_anchors_do_not():
    """The mutants' weight is one, not 'one because the ratio happened to come out at one'."""
    log_prob, old_log_prob, advantages, response_mask, is_mutant = make_batch()
    far_off = old_log_prob + 5.0  # every row's ratio now far below one
    loss_all_moved, _ = run_loss(log_prob, far_off, advantages, response_mask, is_mutant)
    anchors_only_moved = torch.where(is_mutant.unsqueeze(-1), old_log_prob, far_off)
    loss_anchors_moved, _ = run_loss(log_prob, anchors_only_moved, advantages, response_mask, is_mutant)
    assert torch.equal(loss_all_moved, loss_anchors_moved)


def test_rows_returned_are_the_anchor_positions():
    is_mutant = np.array([False, True, True, False, True, False])
    rows = mgpo_rows_whose_old_log_prob_reaches_the_loss(is_mutant)
    assert rows.tolist() == [0, 3, 5]
    assert mgpo_rows_whose_old_log_prob_reaches_the_loss(np.zeros(4, dtype=bool)).tolist() == [0, 1, 2, 3]
    assert mgpo_rows_whose_old_log_prob_reaches_the_loss(np.ones(4, dtype=bool)).tolist() == []


def test_scattering_the_narrowed_pass_back_lines_the_rows_up():
    """The trainer writes the computed rows back by position and leaves the rest at zero."""
    _, old_log_prob, _, _, is_mutant = make_batch()
    rows = mgpo_rows_whose_old_log_prob_reaches_the_loss(is_mutant.numpy())
    computed = old_log_prob[torch.as_tensor(rows)]

    scattered = computed.new_zeros((ROWS, RESPONSE_LENGTH))
    scattered[torch.as_tensor(rows)] = computed

    assert torch.equal(scattered[~is_mutant], old_log_prob[~is_mutant])
    assert torch.equal(scattered[is_mutant], torch.zeros_like(old_log_prob[is_mutant]))


class FakeBatch:
    """Just enough of a DataProto for the guard, which only looks at one flag column and the length."""

    def __init__(self, is_mutant):
        self.batch = {"mgpo_is_mutant": torch.as_tensor(is_mutant, dtype=torch.bool)}

    def __len__(self):
        return len(self.batch["mgpo_is_mutant"])


def guard_config(**overrides):
    from omegaconf import OmegaConf

    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {
                    "policy_loss": {"loss_mode": "mgpo"},
                    "calculate_sum_pi_squared": False,
                    "enable_rollout_routing_replay": False,
                    "use_dynamic_bsz": True,
                    "strategy": "megatron",
                    "megatron": {"router_replay": {"mode": "disabled"}},
                    "veomni": {"router_replay": {"mode": "disabled"}},
                },
                "rollout": {"log_prob_micro_batch_size_per_gpu": 1},
            },
            "algorithm": {"use_kl_in_reward": False, "adv_estimator": "mupo_grpo"},
            "distillation": {"enabled": False},
        }
    )
    config.actor_rollout_ref.model = {"use_remove_padding": True}
    for path, value in overrides.items():
        OmegaConf.update(config, path, value, merge=True)
    return config


@pytest.fixture(autouse=True)
def narrowing_switched_on(monkeypatch):
    monkeypatch.setenv("MGPO_NARROW_OLD_LOG_PROB", "1")


def run_guard(config, is_mutant=None, dp_size=16):
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    if is_mutant is None:
        is_mutant = [False] * 8 + [True] * 24  # the MGPO shape: 8 anchors, 24 mutants
    trainer = type(
        "FakeTrainer",
        (),
        {
            "_old_log_prob_rows": RayPPOTrainer._old_log_prob_rows,
            "_get_dp_size": lambda self, worker_group, role: dp_size,
            "config": config,
            "actor_rollout_wg": None,
        },
    )()
    return trainer._old_log_prob_rows(FakeBatch(is_mutant))


def test_the_guard_narrows_the_pass_for_the_production_configuration():
    rows = run_guard(guard_config(), dp_size=8)
    assert rows is not None and rows.tolist() == list(range(8))


@pytest.mark.parametrize(
    "override",
    [
        {"actor_rollout_ref.actor.policy_loss.loss_mode": "vanilla"},
        {"algorithm.use_kl_in_reward": True},
        {"algorithm.adv_estimator": "optimal_token_baseline"},
        {"actor_rollout_ref.actor.calculate_sum_pi_squared": True},
        {"actor_rollout_ref.actor.enable_rollout_routing_replay": True},
        # The one the review caught: router replay R2 is switched on per engine, not by the R3 flag.
        {"actor_rollout_ref.actor.megatron.router_replay.mode": "R2"},
        {"actor_rollout_ref.actor.use_dynamic_bsz": False},
        # Without remove-padding the engine pads each micro-batch to the longest sequence in the pass,
        # so narrowing the pass would change the kept rows' shapes too.
        {"actor_rollout_ref.model.use_remove_padding": False},
        # Distillation's policy-gradient term runs its own policy loss over every row's old log prob.
        {"distillation.enabled": True},
        # A micro-batch cap above one lets the packer regroup the kept rows once the mutants are gone.
        {"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 2},
        {"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": None},
    ],
)
def test_each_reader_of_old_log_probs_sends_the_pass_back_over_the_whole_batch(override):
    assert run_guard(guard_config(**override), dp_size=8) is None


def test_padding_to_the_pass_maximum_only_blocks_it_while_that_padding_is_switched_on():
    blocked = guard_config(**{"actor_rollout_ref.model.use_remove_padding": False})
    assert run_guard(blocked, dp_size=8) is None
    allowed = guard_config(
        **{
            "actor_rollout_ref.model.use_remove_padding": False,
            "actor_rollout_ref.actor.megatron.pad_bshd_to_minibatch_max": False,
        }
    )
    assert run_guard(allowed, dp_size=8) is not None


def test_router_replay_on_the_engine_that_is_not_in_use_does_not_block_the_pass():
    config = guard_config(**{"actor_rollout_ref.actor.veomni.router_replay.mode": "R2"})
    assert run_guard(config, dp_size=8) is not None  # strategy is megatron, so veomni's mode is inert


def test_a_row_count_the_data_parallel_ranks_cannot_divide_keeps_the_whole_batch():
    assert run_guard(guard_config(), dp_size=3) is None


@pytest.mark.parametrize("value", [None, "0", "true"])
def test_narrowing_stays_off_unless_the_switch_is_exactly_one(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("MGPO_NARROW_OLD_LOG_PROB", raising=False)
    else:
        monkeypatch.setenv("MGPO_NARROW_OLD_LOG_PROB", value)
    assert run_guard(guard_config(), dp_size=8) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
