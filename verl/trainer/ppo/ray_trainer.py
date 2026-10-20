# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import logging
import math
import multiprocessing
import os
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pprint import pprint
from typing import Any, Optional

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup, ResourcePoolManager
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.config import AlgoConfig
from verl.trainer.distillation.losses import is_distillation_enabled
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.mupo import (
    bit_density,
    build_batch_cluster_mutant_completions,
    build_mutant_completions,
    canonicalize_c5_completion,
    epsilon_lexicase_indices,
    final_dplm2_path,
    MutantCompletion,
    mapx_cell,
    mgpo_rows_whose_old_log_prob_reaches_the_loss,
    normalized_lfq_distance,
    path_novelty,
    select_isle_population,
    select_batch_cluster_qd_population,
    select_mgpo_mutant_groups,
    select_qdpp_population,
    search_novel_batch_cluster_mutants,
    select_sequential_qd_population,
)
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    compute_variance_proxy_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.padding_utils import build_padding_position_ids
from verl.trainer.ppo.reward import extract_reward
from verl.utils.rollout_text import clean_persisted_rollout_text
# Detailed phase timing was an optional throughput-tuning aid.  Keep the
# trainer call sites backward-compatible without making this module depend on
# the removed ``time_detail`` helper or emitting ``time_detail/*`` metrics.
class DetailTimeRecorder:
    def __init__(self, enabled: bool = False, timings: Optional[dict[str, float]] = None):
        self.enabled = False
        self.timings = timings if timings is not None else {}

    @contextmanager
    def timer(self, *_args, **_kwargs):
        yield

    def as_metrics(self) -> dict[str, float]:
        return {}

    def record_rollout_timing(self, _timing: Any) -> None:
        """Compatibility no-op for the removed detailed timing collector."""
        return None


def is_detail_time_enabled(_config: Any) -> bool:
    return False
from verl.trainer.ppo.utils import (
    Role,
    WorkerType,
    create_rl_dataset,
    create_rl_sampler,
    need_critic,
    need_reference_policy,
    need_reward_model,
    need_teacher_policy,
)
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.import_utils import deprecated, load_class_from_fqn
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.skip.skip_manager import SkipManager
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.config import DistillationConfig, EngineConfig
from verl.workers.rollout.llm_server import LLMServerManager
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl"):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    response_mask = data.batch["response_mask"]
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty
    )  # (batch_size, response_length)
    kl_mask = response_mask
    if "mgpo_is_mutant" in data.batch:
        kl_mask = response_mask * (~data.batch["mgpo_is_mutant"].to(torch.bool)).unsqueeze(-1)
    elif "mupo_is_mutant" in data.batch:
        kl_mask = response_mask * (~data.batch["mupo_is_mutant"].to(torch.bool)).unsqueeze(-1)
    kld = kld * kl_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=kl_mask, axis=-1)
    valid_kl_rows = kl_mask.sum(dim=-1) > 0
    current_kl = torch.mean(current_kl[valid_kl_rows], dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_spec_decode_metrics(
    spec_drafts,
    spec_accepts,
    spec_verifies,
    non_padding_mask=None,
) -> dict:
    """Aggregate per-request speculative decoding stats.

    Ratios are computed per request and then averaged, so long and short
    responses have equal metric weight.

    The three inputs come from the rollout engine (vLLM request spec-decode
    stats or sglang ``meta_info["spec_*"]`` keys). Either all three are ``None``
    (caller didn't fetch them, e.g. spec rollout disabled) and the function
    is a no-op, or all three are populated; mixed state is a programmer error.

    ``non_padding_mask`` is a numpy bool array used by sync PPO to drop padded
    placeholder samples; pass ``None`` for async PPO.
    """
    if spec_drafts is None and spec_accepts is None and spec_verifies is None:
        return {}
    assert spec_drafts is not None and spec_accepts is not None and spec_verifies is not None, (
        "spec_decode metrics require all three of spec_num_draft_tokens / "
        "spec_num_accepted_tokens / spec_num_verify_steps; got partial inputs"
    )

    drafts = spec_drafts.tolist() if hasattr(spec_drafts, "tolist") else list(spec_drafts)
    accepts = spec_accepts.tolist() if hasattr(spec_accepts, "tolist") else list(spec_accepts)
    verifies = spec_verifies.tolist() if hasattr(spec_verifies, "tolist") else list(spec_verifies)

    if non_padding_mask is not None:
        drafts = [d for d, keep in zip(drafts, non_padding_mask, strict=True) if keep]
        accepts = [a for a, keep in zip(accepts, non_padding_mask, strict=True) if keep]
        verifies = [v for v, keep in zip(verifies, non_padding_mask, strict=True) if keep]

    if len(drafts) == 0:
        return {}

    # Treat zero-denominator samples as 0.0 and keep them in the mean.
    per_sample_accept_rate = [(a / d) if d > 0 else 0.0 for a, d in zip(accepts, drafts, strict=True)]
    per_sample_accept_length = [(1.0 + a / v) if v > 0 else 0.0 for a, v in zip(accepts, verifies, strict=True)]

    n = len(drafts)
    return {
        "rollout/spec_accept_rate": float(sum(per_sample_accept_rate) / n),
        "rollout/spec_accept_length": float(sum(per_sample_accept_length) / n),
    }


def compute_advantage(
    data: DataProto,
    adv_estimator: AdvantageEstimator,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[AlgoConfig] = None,
) -> DataProto:
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator (AdvantageEstimator): The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in
            GRPO. Defaults to True.
        config (dict, optional): Configuration dictionary for algorithm settings. Defaults to None.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    if adv_estimator == AdvantageEstimator.GAE:
        # Compute advantages and returns using Generalized Advantage Estimation (GAE)
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if config.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                config.pf_ppo.get("reweight_method"),
                config.pf_ppo.get("weight_pow"),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # Initialize the mask for GRPO calculation
        grpo_calculation_mask = data.batch["response_mask"]

        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == "mupo_grpo":
        # MuPO metadata lives in non_tensor_batch because it is provenance, not
        # model input.  Missing metadata safely defaults to all anchors.
        mupo_config = config.get("mupo", {}) if config is not None else {}
        if mupo_config.get("objective", "anchor_only") == "mgpo":
            advantages, returns = core_algos.compute_mgpo_outcome_advantage(
                token_level_rewards=data.batch["token_level_rewards"],
                response_mask=data.batch["response_mask"],
                index=data.non_tensor_batch["uid"],
                is_mutant=data.non_tensor_batch["is_mutant"],
                mutant_advantages=data.non_tensor_batch["mgpo_advantage"],
                group_weights=data.non_tensor_batch["mgpo_group_weight"],
                negative_offpolicy_weights=data.non_tensor_batch["mgpo_offpolicy_weight"],
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            )
        else:
            advantages, returns = core_algos.compute_mupo_grpo_outcome_advantage(
                token_level_rewards=data.batch["token_level_rewards"],
                response_mask=data.batch["response_mask"],
                index=data.non_tensor_batch["uid"],
                is_mutant=data.non_tensor_batch.get("is_mutant"),
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        # handle all other adv estimator type other than GAE and GRPO
        adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
        adv_kwargs = {
            "token_level_rewards": data.batch["token_level_rewards"],
            "response_mask": data.batch["response_mask"],
            "config": config,
        }
        if "uid" in data.non_tensor_batch:  # optional
            adv_kwargs["index"] = data.non_tensor_batch["uid"]
        if "reward_baselines" in data.batch:  # optional
            adv_kwargs["reward_baselines"] = data.batch["reward_baselines"]
        # GDPO: pass raw data for per-dimension reward extraction
        if adv_estimator in (AdvantageEstimator.GDPO, "gdpo"):
            adv_kwargs["non_tensor_batch"] = data.non_tensor_batch
            adv_kwargs["batch"] = data.batch
        # Add sum_pi_squared for Optimal Token Baseline
        if adv_estimator in (AdvantageEstimator.OPTIMAL_TOKEN_BASELINE, AdvantageEstimator.TIR_OPTIMAL_TOKEN_BASELINE):
            # Check if sum_pi_squared is available
            assert "sum_pi_squared" in data.batch, (
                "Step-dependent optimal baseline requires sum_pi_squared from actor. "
                "Please set actor.calculate_sum_pi_squared=True in config."
            )
            adv_kwargs["sum_pi_squared"] = data.batch["sum_pi_squared"]
            # old_log_probs needed for path-variance proxy: w_t = 1 - 2*exp(old_log_probs) + sum_pi_squared
            adv_kwargs["old_log_probs"] = data.batch["old_log_probs"]
            # Get pre-computed rollout IS weights if available
            rollout_is_weights = data.batch.get("rollout_is_weights", None)
            adv_kwargs["rollout_is_weights"] = rollout_is_weights

        # calculate advantage estimator
        advantages, returns = adv_estimator_fn(**adv_kwargs)
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    return data


@deprecated("Legacy trainer is deprecated, and wil be removed in v0.9.0. Please use `trainer.use_v1=True` instead.")
class RayPPOTrainer:
    """Distributed PPO trainer using Ray for scalable reinforcement learning.

    This trainer orchestrates distributed PPO training across multiple nodes and GPUs,
    managing actor rollouts, critic training, and reward computation with Ray backend.
    Supports various model architectures including FSDP, Megatron, vLLM, and SGLang integration.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: type[RayWorkerGroup] = RayWorkerGroup,
        processor=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name=None,
    ):
        """
        Initialize distributed PPO trainer with Ray backend.
        Note that this trainer runs on the driver process on a single CPU/GPU node.

        Args:
            config: Configuration object containing training parameters.
            tokenizer: Tokenizer used for encoding and decoding text.
            role_worker_mapping (dict[Role, WorkerType]): Mapping from roles to worker classes.
            resource_pool_manager (ResourcePoolManager): Manager for Ray resource pools.
            ray_worker_group_cls (RayWorkerGroup, optional): Class for Ray worker groups. Defaults to RayWorkerGroup.
            processor: Optional data processor, used for multimodal data
            train_dataset (Optional[Dataset], optional): Training dataset. Defaults to None.
            val_dataset (Optional[Dataset], optional): Validation dataset. Defaults to None.
            collate_fn: Function to collate data samples into batches.
            train_sampler (Optional[Sampler], optional): Sampler for the training dataset. Defaults to None.
            device_name (str, optional): Device name for training (e.g., "cuda", "cpu"). Defaults to None.
        """

        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        # A recorder is created afresh for every training step.  Keeping the
        # reference on the trainer lets helper methods (and subclasses such as
        # SeparateRayPPOTrainer) contribute detail timings without changing the
        # long-standing method signatures.
        self._detail_time_recorder: DetailTimeRecorder | None = None

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping or Role.ActorRolloutRef in role_worker_mapping, (
                f"{role_worker_mapping.keys()=}"
            )

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = need_reference_policy(self.config)
        self.use_teacher_policy = need_teacher_policy(self.config)

        self.use_rm = need_reward_model(self.config)

        self.use_critic = need_critic(self.config)
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
        self.ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        self.use_prefix_grouper = self.config.actor_rollout_ref.actor.get("use_prefix_grouper", False)

        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

        self.checkpoint_manager = None
        self._init_dump_executor()

    def _begin_detail_timing(self) -> DetailTimeRecorder:
        """Create the per-step detailed timing recorder.

        Detailed timing is deliberately opt-in.  When disabled the recorder's
        context manager is a no-op, so the normal ``timing_raw`` values and
        throughput calculations remain byte-for-byte compatible with the
        legacy path.
        """

        recorder = DetailTimeRecorder(enabled=is_detail_time_enabled(getattr(self, "config", None)))
        self._detail_time_recorder = recorder
        return recorder

    def _get_detail_time_recorder(self) -> DetailTimeRecorder:
        """Return the active recorder, lazily creating one for direct calls."""

        recorder = getattr(self, "_detail_time_recorder", None)
        if recorder is None:
            recorder = self._begin_detail_timing()
        return recorder

    def _detail_time_metrics(self) -> dict[str, float]:
        """Return the active recorder's W&B metrics."""

        recorder = getattr(self, "_detail_time_recorder", None)
        return recorder.as_metrics() if recorder is not None else {}

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler: Optional[Sampler]):
        """
        Creates the train and validation dataloaders.
        """
        if train_dataset is None:
            train_dataset = create_rl_dataset(
                self.config.data.train_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                max_samples=self.config.data.get("train_max_samples", -1),
            )
        if val_dataset is None:
            val_dataset = create_rl_dataset(
                self.config.data.val_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                max_samples=self.config.data.get("val_max_samples", -1),
            )
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        num_workers = self.config.data["dataloader_num_workers"]

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", None) or self.config.data.train_batch_size,
            num_workers=num_workers,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=num_workers,
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(
            f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: "
            f"{len(self.val_dataloader)}"
        )

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    @staticmethod
    def _write_generations(inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path, global_steps):
        """Write generation samples as JSONL (runs in background thread)."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{global_steps}.jsonl")

        n = len(inputs)
        # Keep registered C5/C5P grammar tokens in persisted text while
        # removing the repeated tokenizer EOS padding emitted by vLLM.
        outputs = [clean_persisted_rollout_text(output) for output in outputs]
        base_data = {
            "input": inputs,
            "output": outputs,
            "gts": gts,
            "score": scores,
            "step": [global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        with open(filename, "w") as f:
            for i in range(n):
                entry = {k: v[i] for k, v in base_data.items()}
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

        print(f"Dumped generations to {filename}")

    @staticmethod
    def _write_mgpo_raw_anchors(inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path, global_steps):
        """Persist MGPO anchors before C5 canonicalization.

        This is deliberately a separate artifact: the normal rollout dump must
        continue to contain the post-processed batch for GRPO/PPO and for the
        existing MGPO training contract.
        """
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"raw_anchor_{global_steps}.jsonl")
        n = len(inputs)
        base_data = {"input": inputs, "output": outputs, "gts": gts, "score": scores,
                     "step": [global_steps] * n}
        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v
        with open(filename, "w") as f:
            for i in range(n):
                f.write(json.dumps({k: v[i] for k, v in base_data.items()},
                                   ensure_ascii=False, default=str) + "\n")
        print(f"Dumped MGPO raw anchors to {filename}")

    def _dump_mgpo_raw_anchors(self, batch: DataProto, dump_path: str):
        """Dump only MGPO's pre-canonicalization anchor population."""
        inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
        outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=False)
        # Raw anchors are dumped before MGPO's reward pass materializes
        # ``token_level_scores``. Rollout batches commonly carry the same
        # per-token values under ``rm_scores`` at this point.
        score_tensor = batch.batch.get("token_level_scores")
        if score_tensor is None:
            score_tensor = batch.batch.get("rm_scores")
        scores = score_tensor.sum(-1).cpu().tolist() if score_tensor is not None else [None] * len(batch)
        gts = [item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in batch]
        extras = {}
        for key, value in batch.non_tensor_batch.items():
            if key in {"reward_model", "extra_info"}:
                continue
            extras[key] = value.tolist() if hasattr(value, "tolist") else value
        future = self._dump_executor.submit(
            self._write_mgpo_raw_anchors, inputs, outputs, gts, scores, extras,
            dump_path, self.global_steps
        )
        self._dump_futures.append(future)

    def _dump_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL asynchronously."""
        global_steps = self.global_steps
        future = self._dump_executor.submit(
            self._write_generations,
            inputs,
            outputs,
            gts,
            scores,
            reward_extra_infos_dict,
            dump_path,
            global_steps,
        )
        self._dump_futures.append(future)
        # Clean up completed futures and surface any exceptions early
        still_pending = []
        for f in self._dump_futures:
            if f.done():
                f.result()  # re-raises if the write failed
            else:
                still_pending.append(f)
        self._dump_futures = still_pending

    def _init_dump_executor(self):
        """Create or recreate the dump executor and futures list."""
        self._dump_executor = ThreadPoolExecutor(max_workers=1)
        self._dump_futures = []

    def _shutdown_dump_executor(self):
        """Drain pending dump futures and shut down the executor."""
        for f in self._dump_futures:
            f.result()
        self._dump_futures.clear()
        self._dump_executor.shutdown(wait=True)

    def _log_rollout_data(
        self, batch: DataProto, reward_extra_infos_dict: dict, timing_raw: dict, rollout_data_dir: str
    ):
        """Log rollout data to disk.
        Args:
            batch (DataProto): The batch containing rollout data
            reward_extra_infos_dict (dict): Additional reward information to log
            timing_raw (dict): Timing information for profiling
            rollout_data_dir (str): Directory path to save the rollout data
        """
        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
            # C5/C5P uses registered special tokens (<protein_structure>,
            # <dplm2_####>, and <plddt_N>) as part of the output grammar.
            # Keep them in the persisted rollout so the artifact reflects the
            # text that the reward parser actually scored.
            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=False)
            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
            sample_gts = [item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in batch]

            reward_extra_infos_to_dump = {
                k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in reward_extra_infos_dict.items()
            }
            if "request_id" in batch.non_tensor_batch:
                reward_extra_infos_to_dump.setdefault(
                    "request_id",
                    batch.non_tensor_batch["request_id"].tolist(),
                )

            self._dump_generations(
                inputs=inputs,
                outputs=outputs,
                gts=sample_gts,
                scores=scores,
                reward_extra_infos_dict=reward_extra_infos_to_dump,
                dump_path=rollout_data_dir,
            )

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores, strict=True))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _get_gen_batch(self, batch: DataProto) -> DataProto:
        reward_keys = set({"data_source", "reward_model", "extra_info", "uid"}) & batch.non_tensor_batch.keys()

        # pop those keys for generation
        batch_keys_to_pop = []
        non_tensor_batch_keys_to_pop = set(batch.non_tensor_batch.keys()) - reward_keys
        gen_batch = batch.pop(
            batch_keys=batch_keys_to_pop,
            non_tensor_batch_keys=list(non_tensor_batch_keys_to_pop),
        )

        # For agent loop, we need reward model keys to compute score.
        gen_batch.non_tensor_batch.update(batch.non_tensor_batch)

        return gen_batch

    def _compute_reward_colocate(self, batch: DataProto) -> tuple[torch.Tensor, dict[str, Any]] | torch.Tensor:
        """
        compute reward use colocate reward model
        """
        assert self.reward_loop_manager is not None, "RewardLoopManager is None"
        batch_reward = self.reward_loop_manager.compute_rm_score(batch)
        return batch_reward

    @staticmethod
    def _log_reward_component_snapshot(batch: DataProto, metrics: dict[str, Any], prefix: str) -> None:
        """Log reward components for the raw rollout population.

        MuPO/MGPO replace or augment the eight sampled anchors before the main
        training reward is computed.  The generic ``reward/*`` metrics are
        therefore final mixed-batch values, while Swift's corresponding GRPO
        metrics are anchor values.  Keep both populations auditable and expose
        valid-structure means separately from the zero-filled all-row means.
        """
        values_by_key = batch.non_tensor_batch
        component_keys = (
            "score", "weighted_total", "token_acc", "token_match_count", "token_overlap",
            "lddt_ca", "tm_align", "format", "token_acc_zero_structural_positive",
            "fullres_length_match", "structural_score_attempted", "tm_align_zero",
            "response_structure_block_count", "response_has_complete_structure",
        )
        arrays: dict[str, np.ndarray] = {}
        response_mask = batch.batch.get("response_mask")
        responses = batch.batch.get("responses")
        if response_mask is not None and responses is not None:
            try:
                lengths = response_mask.detach().sum(dim=-1).cpu().numpy().astype(np.float64)
                cap = float(responses.shape[-1])
                if lengths.size and cap > 0:
                    metrics[f"reward/{prefix}/response_length_mean"] = float(lengths.mean())
                    metrics[f"reward/{prefix}/response_length_median"] = float(np.median(lengths))
                    metrics[f"reward/{prefix}/response_length_cap_fraction"] = float(
                        np.mean(lengths >= cap)
                    )
            except (AttributeError, TypeError, ValueError):
                pass
        for key in component_keys:
            if key not in values_by_key:
                continue
            try:
                values = np.asarray(values_by_key[key], dtype=np.float64).reshape(-1)
            except (TypeError, ValueError):
                continue
            finite = np.isfinite(values)
            if not finite.any():
                continue
            arrays[key] = values
            metrics[f"reward/{prefix}/{key}"] = float(values[finite].mean())

        # Structural scorers return zero for malformed or length-mismatched
        # C5 outputs.  Report the conditional mean as well, otherwise a change
        # in C5 completion rate is indistinguishable from a change in structure
        # quality and cannot be compared with Swift's rollout metrics.
        match = arrays.get("fullres_length_match")
        if match is None:
            return
        valid = np.isfinite(match) & (match > 0.5)
        if not valid.any():
            return
        for key in (
            "token_acc",
            "token_match_count",
            "token_overlap",
            "token_acc_zero_structural_positive",
            "lddt_ca",
            "tm_align",
            "weighted_total",
            "score",
        ):
            values = arrays.get(key)
            if values is None:
                continue
            n = min(values.size, valid.size)
            valid_values = values[:n][valid[:n] & np.isfinite(values[:n])]
            if valid_values.size:
                metrics[f"reward/{prefix}_valid/{key}"] = float(valid_values.mean())

    def _replace_mgpo_completion(self, row: DataProto, completion: str) -> DataProto:
        """Replace one response while keeping all padded model inputs aligned."""
        if len(row) != 1:
            raise ValueError("MGPO completion replacement expects exactly one row")
        row.meta_info = dict(row.meta_info)
        encoded = self.tokenizer.encode(completion, add_special_tokens=False)
        max_response_length = row.batch["responses"].shape[-1]
        if not encoded or len(encoded) > max_response_length:
            raise ValueError(
                f"MGPO mutant token length {len(encoded)} does not fit response length {max_response_length}"
            )
        device = row.batch["responses"].device
        token_ids = torch.as_tensor(encoded, dtype=row.batch["responses"].dtype, device=device)
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            raise ValueError("MGPO requires a tokenizer pad_token_id")

        row.batch["responses"].fill_(pad_token_id)
        row.batch["responses"][0, : len(encoded)] = token_ids
        row.batch["input_ids"][0, -max_response_length:] = row.batch["responses"][0]
        row.batch["attention_mask"][0, -max_response_length:] = 0
        row.batch["attention_mask"][0, -max_response_length : -max_response_length + len(encoded)] = 1
        row.batch["response_mask"] = row.batch["attention_mask"][:, -max_response_length:].clone()

        if "position_ids" in row.batch:
            position_ids = row.batch["position_ids"]
            if position_ids.shape[-1] != row.batch["attention_mask"].shape[-1]:
                raise ValueError(
                    "MuPO completion replacement requires position_ids and attention_mask "
                    f"to share sequence length, got {tuple(position_ids.shape)} and "
                    f"{tuple(row.batch['attention_mask'].shape)}"
                )
            # Qwen3.5 exposes text-only M-RoPE position ids with extra rope
            # dimensions (for example [batch, 3, seq_len]).  Rebuild the
            # one-dimensional text positions from the updated mask, then
            # broadcast them back to the exact rank/prefix shape supplied by
            # the model.  This is the same representation used by verl's
            # padding path and keeps every rope axis identical for text-only
            # samples.
            row.batch["position_ids"] = build_padding_position_ids(
                position_ids,
                row.batch["attention_mask"][0],
            )
        if "rm_scores" in row.batch:
            del row.batch["rm_scores"]
        for key in row.meta_info.get("reward_extra_keys", []):
            row.non_tensor_batch.pop(key, None)
        row.meta_info.pop("reward_extra_keys", None)
        return row

    def _canonicalize_anchor_batch(
        self,
        batch: DataProto,
        grouped_rows: dict[Any, list[int]],
        expected_sequences: dict[Any, str],
        repaired_rows: Optional[list[int]] = None,
    ) -> tuple[DataProto, int, int]:
        """Normalize sampled anchors to the Swift three-block C5 contract.

        Rollout responses are padded tensors, so simply canonicalizing a copy
        for mutation parents is not enough: the original malformed anchor was
        still entering the final PPO batch.  That produced the characteristic
        MuPO/MGPO bimodal lengths (canonical mutant rows plus repeated,
        max-length anchor rows).  Rewrite every recoverable anchor in-place,
        preserving the prompt and all batch metadata, then let the caller
        rescore the changed population.
        """
        repaired = 0
        invalid = 0
        raw_dump_dir = self.config.trainer.get("mgpo_raw_anchor_data_dir", None)
        mupo_objective = str(self.config.algorithm.get("mupo", {}).get("objective", "")).lower()
        if raw_dump_dir and mupo_objective == "mgpo":
            self._dump_mgpo_raw_anchors(batch, raw_dump_dir)
        for group_id, rows in grouped_rows.items():
            expected_sequence = expected_sequences[group_id]
            for row_index in rows:
                row = batch.select_idxs([row_index])
                valid_length = int(row.batch["response_mask"][0].sum().item())
                decoded = self.tokenizer.decode(
                    row.batch["responses"][0, :valid_length].tolist(), skip_special_tokens=False
                )
                try:
                    canonical, _ = canonicalize_c5_completion(decoded, expected_sequence)
                except ValueError:
                    invalid += 1
                    continue
                if canonical == decoded:
                    continue
                updated = self._replace_mgpo_completion(row, canonical)
                for key in batch.batch.keys():
                    if key in updated.batch:
                        batch.batch[key][row_index] = updated.batch[key][0]
                repaired += 1
                if repaired_rows is not None:
                    repaired_rows.append(row_index)
        if repaired:
            print(
                f"[C5] canonicalized sampled anchors repaired={repaired} invalid={invalid} "
                f"total={len(batch)}; rescoring canonical anchors before evolution",
                flush=True,
            )
        return batch, repaired, invalid

    def _score_mgpo_batch(
        self, batch: DataProto, rows: Optional[list[int]] = None, skip_tmalign: bool = False
    ) -> DataProto:
        # ``use_rm`` only means that a standalone neural reward-model worker is
        # configured.  MGPO also supports the colocated reward loop backed by a
        # custom reward function, which is the DPLM2 setup used by our jobs.
        # RewardLoopManager is initialized for both modes.
        if self.reward_loop_manager is None:
            raise ValueError("MGPO evolution requires the colocated reward loop to score every generation")
        # Evolution selection uses a cheap lddt+token_acc surrogate (skip the external
        # TMalign subprocess); the survivor batch is re-scored with the full reward.
        # The flag rides on each row's extra_info, which the reward loop forwards verbatim.
        extra_infos = batch.non_tensor_batch.get("extra_info")
        if extra_infos is not None:
            for _i in range(len(extra_infos)):
                _ei = dict(extra_infos[_i])
                _ei["_skip_tmalign"] = skip_tmalign
                extra_infos[_i] = _ei
        if rows is not None:
            indices = np.asarray(rows)
            if indices.ndim != 1:
                raise ValueError("MGPO rescore rows must be unique row indices")
            if len(indices) == 0:
                return batch
            if indices.dtype.kind not in "iu" or len(set(indices.tolist())) != len(indices):
                raise ValueError("MGPO rescore rows must be unique integer row indices")
            if indices.min() < 0 or indices.max() >= len(batch):
                raise ValueError("MGPO rescore row index out of range")
            # Reuse only this batch's immediately preceding full scoring pass.
            # Missing/schema-changing rewards fall back to the original full pass.
            old_keys = batch.meta_info.get("reward_extra_keys")
            if "rm_scores" not in batch.batch or old_keys is None or len(indices) == len(batch):
                return self._score_mgpo_batch(batch, skip_tmalign=skip_tmalign)
            subset = batch.select_idxs(indices)
            subset.meta_info = dict(batch.meta_info)
            del subset.batch["rm_scores"]
            reward_output = self._compute_reward_colocate(subset)
            new_keys = reward_output.meta_info.get("reward_extra_keys", [])
            if (set(reward_output.batch.keys()) != {"rm_scores"}
                    or set(new_keys) != set(old_keys)
                    or set(reward_output.non_tensor_batch) != set(old_keys)
                    or any(key not in batch.non_tensor_batch for key in old_keys)
                    or reward_output.batch["rm_scores"].shape != (len(indices), *batch.batch["rm_scores"].shape[1:])
                    or reward_output.batch["rm_scores"].dtype != batch.batch["rm_scores"].dtype
                    or any(
                        reward_output.non_tensor_batch[key].shape
                        != (len(indices), *batch.non_tensor_batch[key].shape[1:])
                        or reward_output.non_tensor_batch[key].dtype != batch.non_tensor_batch[key].dtype
                        for key in new_keys
                    )):
                return self._score_mgpo_batch(batch, skip_tmalign=skip_tmalign)
            # Replace the entire reward row: canonicalization may move EOS,
            # and leaving the old terminal reward would count it twice.
            batch.batch["rm_scores"][indices] = reward_output.batch["rm_scores"].to(
                batch.batch["rm_scores"].device
            )
            for key in new_keys:
                batch.non_tensor_batch[key][indices] = reward_output.non_tensor_batch[key]
            batch.meta_info = dict(batch.meta_info, reward_extra_keys=list(new_keys))
            return batch
        if "rm_scores" in batch.batch:
            del batch.batch["rm_scores"]
        reward_output = self._compute_reward_colocate(batch)

        # Agent-loop rollouts may already carry reward extras (including the
        # conventional ``score`` field).  MGPO deliberately re-scores anchors
        # and every mutant generation, so those values are stale.  DataProto's
        # union is intentionally strict and rejects unequal duplicate keys;
        # replace exactly the keys produced by this scoring pass instead of
        # attempting to union old and new rewards.
        for key in reward_output.non_tensor_batch:
            batch.non_tensor_batch.pop(key, None)
        batch.meta_info.pop("reward_extra_keys", None)
        return batch.union(reward_output)

    def _evolve_mupo_sft_batch(self, anchor_batch: DataProto, mupo_config, metrics: dict[str, Any]) -> DataProto:
        """Run the nine Swift MuPO searches using prompt-aligned C5P mutations.

        Every strategy operates on the decoded full-resolution DPLM2 LFQ path.
        The prompt amino-acid sequence and non-structure response text are
        immutable; only the final full-resolution C5P path is replaced before
        retokenization.  Mutants are scored during evolution and only
        reward-improving final survivors receive positive-only SFT loss.
        """
        strategy = str(mupo_config.get("strategy", "standard_ga"))
        generations = int(mupo_config.get("evolution_generations", 8))
        children = int(mupo_config.get("children_per_group", 8))
        if generations < 1 or children != 8:
            raise ValueError("production MuPO requires >=1 generations and exactly 8 children per prompt")

        group_ids = list(anchor_batch.non_tensor_batch["uid"])
        grouped_rows: dict[Any, list[int]] = defaultdict(list)
        for row_index, group_id in enumerate(group_ids):
            grouped_rows[group_id].append(row_index)
        if any(len(rows) != 8 for rows in grouped_rows.values()):
            sizes = sorted({len(rows) for rows in grouped_rows.values()})
            raise ValueError(f"MuPO requires exactly 8 rollout anchors per prompt; observed {sizes}")

        extra_infos = anchor_batch.non_tensor_batch.get("extra_info")
        if extra_infos is None or len(extra_infos) != len(anchor_batch):
            raise ValueError("MuPO requires extra_info.seq for every rollout anchor")
        expected_sequences = {}
        for group_id, rows in grouped_rows.items():
            sequences = {
                str(extra_infos[row]["seq"])
                for row in rows
                if isinstance(extra_infos[row], dict) and extra_infos[row].get("seq")
            }
            if len(sequences) != 1:
                raise ValueError(f"MuPO prompt {group_id!r} does not have one fixed amino-acid sequence")
            expected_sequences[group_id] = sequences.pop()

        if "response_mask" not in anchor_batch.batch:
            anchor_batch.batch["response_mask"] = compute_response_mask(anchor_batch)
        anchor_batch = self._score_mgpo_batch(anchor_batch)
        self._log_reward_component_snapshot(anchor_batch, metrics, "raw_anchor")
        anchor_batch, pre_repaired_anchor_count, pre_invalid_anchor_count = self._canonicalize_anchor_batch(
            anchor_batch, grouped_rows, expected_sequences
        )
        if pre_repaired_anchor_count:
            anchor_batch = self._score_mgpo_batch(anchor_batch)
        self._log_reward_component_snapshot(anchor_batch, metrics, "anchor")
        populations = {}
        archives = {group_id: [] for group_id in grouped_rows}
        seen_paths = {}
        qd_archives = {}
        initial_means = {}
        initial_mins = {}
        method_states = {}
        invalid_groups = set()
        skipped_groups: dict[Any, str] = {}
        mutation_failed_groups = set()
        order = 0
        invalid_anchor_count = pre_invalid_anchor_count
        repaired_anchor_count = pre_repaired_anchor_count
        valid_anchor_indices_by_group: dict[Any, set[int]] = {}
        for group_id, rows in grouped_rows.items():
            valid_population = []
            valid_local_indices: set[int] = set()
            for local_index, row_index in enumerate(rows):
                row = anchor_batch.select_idxs([row_index])
                valid_length = int(row.batch["response_mask"][0].sum().item())
                decoded = self.tokenizer.decode(
                    row.batch["responses"][0, :valid_length].tolist(), skip_special_tokens=False
                )
                try:
                    completion, path = canonicalize_c5_completion(decoded, expected_sequences[group_id])
                except ValueError as exc:
                    invalid_anchor_count += 1
                    print(
                        f"[MuPO] quarantined invalid anchor prompt={group_id!r} index={local_index} "
                        f"blocks={decoded.count('<protein_structure>')}/"
                        f"{decoded.count('</protein_structure>')} error={exc!r} "
                        f"completion_prefix={decoded[:512]!r}",
                        flush=True,
                    )
                    continue
                if completion != decoded:
                    repaired_anchor_count += 1
                valid_population.append({
                    "batch": row,
                    "completion": completion,
                    "path": tuple(path),
                    "fitness": float(row.batch["rm_scores"].sum().item()),
                    "root": local_index,
                    "operator": "anchor",
                    "generation": 0,
                    "selection_reason": "anchor",
                    "cluster_id": -1,
                    "is_anchor": True,
                    "order": order,
                })
                valid_local_indices.add(local_index)
                order += 1
            valid_anchor_indices_by_group[group_id] = valid_local_indices
            if not valid_population:
                # One malformed/overlong prompt must not kill the whole
                # distributed step.  Keep its immutable eight PPO anchors in
                # the final batch and fill the eight mutant slots with
                # zero-weight no-op rows below.  The malformed responses are
                # never admitted as evolutionary parents.
                invalid_groups.add(group_id)
                skipped_groups[group_id] = "all_anchors_invalid"
                print(
                    f"[MuPO] mutation_skipped prompt={group_id!r} "
                    "reason=all_anchors_invalid valid_anchors=0/8 "
                    "actor_rows_preserved=16 next_batch_rows_consumed=0",
                    flush=True,
                )
                continue

            # Sampling can occasionally emit one malformed C5 trajectory.  It
            # remains an immutable PPO anchor, but must never become a mutant
            # parent.  Refill the fixed eight-member evolutionary population
            # with deterministic aliases of valid parents so every strategy
            # retains its configured shape and reward budget.
            population = list(valid_population)
            refill_index = 0
            while len(population) < 8:
                source = valid_population[refill_index % len(valid_population)]
                alias = dict(source)
                alias["order"] = order
                alias["operator"] = "valid_anchor_refill"
                population.append(alias)
                order += 1
                refill_index += 1
            populations[group_id] = population
            paths = [record["path"] for record in population]
            rewards = [record["fitness"] for record in population]
            seen_paths[group_id] = set(paths)
            qd_archives[group_id] = list(dict.fromkeys(paths))
            initial_means[group_id] = float(np.mean(rewards))
            initial_mins[group_id] = min(rewards)
            best_index = max(range(8), key=lambda index: (rewards[index], -index))
            density = float(np.mean([bit_density(path) for path in paths]))
            method_states[group_id] = {
                "aops_trials": {arm: 0 for arm in ("crossover", "lfq", "crf", "wide", "targeted")},
                "aops_utility": {arm: 0.0 for arm in ("crossover", "lfq", "crf", "wide", "targeted")},
                "mapx_initial_best": paths[best_index],
                "mapx_initial_density": density,
                "mapx_elites": {},
            }
            if strategy == "MAPX":
                for record in population:
                    cell = mapx_cell(record["path"], paths[best_index], density)
                    incumbent = method_states[group_id]["mapx_elites"].get(cell)
                    if incumbent is None or record["fitness"] > incumbent["fitness"]:
                        method_states[group_id]["mapx_elites"][cell] = record

        print(
            f"[MuPO] anchor_parse total={len(anchor_batch)} "
            f"repaired={repaired_anchor_count} invalid={invalid_anchor_count} "
            f"all_invalid_prompts={len(invalid_groups)}",
            flush=True,
        )

        evaluated_count = 0
        accepted_count = 0
        for generation in range(1, generations + 1):
            if not populations:
                break
            pending = []
            failed_this_generation = set()
            for group_number, (group_id, population) in enumerate(populations.items()):
                completions = [record["completion"] for record in population]
                base_seed = int(
                    mupo_config.get("seed", 0) + self.global_steps * 1_000_003
                    + group_number * 10_007 + generation
                )
                state = method_states[group_id]
                aops_arms = None
                if strategy == "AOPS":
                    arms = tuple(state["aops_trials"])
                    shadow = dict(state["aops_trials"])
                    total = sum(shadow.values())
                    schedule = []
                    for _ in range(children):
                        untried = [arm for arm in arms if shadow[arm] == 0]
                        if untried:
                            arm = untried[0]
                        else:
                            arm = max(
                                arms,
                                key=lambda value: (
                                    state["aops_utility"][value] / shadow[value]
                                    + 0.20 * math.sqrt(math.log(max(total, 2)) / shadow[value]),
                                    -arms.index(value),
                                ),
                            )
                        schedule.append(arm)
                        shadow[arm] += 1
                        total += 1
                    aops_arms = schedule

                candidates = []
                candidate_paths = set()
                for attempt in range(16):
                    kwargs = dict(
                        operator="evolution",
                        max_mutants=children,
                        require_novel=True,
                        seed=base_seed + attempt * 104_729,
                        mut_type=strategy,
                        expected_sequence=expected_sequences[group_id],
                        aops_arms=aops_arms,
                    )
                    if strategy in {"BatchCluster-QD", "QDPP"}:
                        batch_candidates = build_batch_cluster_mutant_completions(
                            completions,
                            candidate_pool_size=int(mupo_config.get("candidate_pool_size", 64)),
                            parent_fitness=[record["fitness"] for record in population],
                            **kwargs,
                        )
                    else:
                        batch_candidates = build_mutant_completions(completions, **kwargs)
                    for candidate in batch_candidates:
                        path = tuple(final_dplm2_path(candidate.completion))
                        if not path or path in seen_paths[group_id] or path in candidate_paths:
                            continue
                        candidates.append(candidate)
                        candidate_paths.add(path)
                        if len(candidates) == children:
                            break
                    if len(candidates) == children:
                        break
                if len(candidates) != children:
                    reason = f"mutation_generation_failed_g{generation}_{len(candidates)}of{children}"
                    skipped_groups[group_id] = reason
                    mutation_failed_groups.add(group_id)
                    failed_this_generation.add(group_id)
                    print(
                        f"[MuPO] mutation_skipped prompt={group_id!r} reason={reason} "
                        f"strategy={strategy} actor_rows_preserved=16 next_batch_rows_consumed=0",
                        flush=True,
                    )
                    continue
                for candidate in candidates:
                    source = population[candidate.parent_index]
                    row = self._replace_mgpo_completion(source["batch"].select_idxs([0]), candidate.completion)
                    pending.append({
                        "batch": row,
                        "completion": candidate.completion,
                        "path": tuple(final_dplm2_path(candidate.completion)),
                        "fitness": float("nan"),
                        "root": source["root"],
                        "operator": candidate.operator,
                        "generation": generation,
                        "selection_reason": candidate.selection_reason,
                        "cluster_id": candidate.cluster_id,
                        "is_anchor": False,
                        "order": order,
                        "group_id": group_id,
                    })
                    order += 1

            for group_id in failed_this_generation:
                populations.pop(group_id, None)
            if not pending:
                if not populations:
                    break
                continue

            proposal_batch = DataProto.concat([record["batch"] for record in pending])
            proposal_batch = self._score_mgpo_batch(proposal_batch)
            for index, record in enumerate(pending):
                record["batch"] = proposal_batch.select_idxs([index])
                record["fitness"] = float(record["batch"].batch["rm_scores"].sum().item())
                archives[record["group_id"]].append(record)
                seen_paths[record["group_id"]].add(record["path"])
            evaluated_count += len(pending)

            for group_number, (group_id, population) in enumerate(list(populations.items())):
                proposals = [record for record in pending if record["group_id"] == group_id]
                combined = population + proposals
                paths = [record["path"] for record in combined]
                fitness = [record["fitness"] for record in combined]
                parent_paths, proposal_paths = paths[:8], paths[8:]
                parent_fitness, proposal_fitness = fitness[:8], fitness[8:]
                selected_indices = None
                if strategy == "seqQD":
                    selection = select_sequential_qd_population(
                        parent_paths, parent_fitness, proposal_paths, proposal_fitness,
                        archive_paths=qd_archives[group_id],
                        quality_floor=initial_mins[group_id],
                        quality_slack=float(mupo_config.get("sequential_quality_slack", 0.03)),
                        novelty_margin=float(mupo_config.get("sequential_novelty_margin", 0.002)),
                        archive_add_margin=float(mupo_config.get("sequential_archive_add_margin", 0.01)),
                        max_archive_size=int(mupo_config.get("sequential_max_archive_size", 64)),
                    )
                    selected_indices = selection.selected_indices
                    qd_archives[group_id] = list(selection.archive_paths)
                    for record, admission in zip(proposals, selection.proposal_admissions):
                        record["selection_reason"] = admission or "qd_rejected"
                elif strategy in {"BatchCluster-QD", "CAMP", "AOPS"}:
                    progress = (generation - 1) / max(generations - 1, 1)
                    slack = (
                        float(mupo_config.get("quality_slack_start", 0.09))
                        + progress * (
                            float(mupo_config.get("quality_slack_end", 0.02))
                            - float(mupo_config.get("quality_slack_start", 0.09))
                        )
                    )
                    selection = select_batch_cluster_qd_population(
                        parent_paths, parent_fitness, proposal_paths, proposal_fitness,
                        quality_slots=int(mupo_config.get("quality_slots", 6)),
                        quality_slack=slack,
                        initial_mean=initial_means[group_id],
                        initial_mean_slack=float(mupo_config.get("initial_mean_slack", 0.02)),
                    )
                    selected_indices = selection.selected_indices
                elif strategy == "QDPP":
                    selected_indices = select_qdpp_population(
                        paths, fitness, 8, initial_mean=initial_means[group_id], generation=generation
                    ).selected_indices
                elif strategy == "ISLE":
                    island_ids = [int(record["root"]) % 4 for record in combined]
                    selected_indices = select_isle_population(paths, fitness, island_ids, 8).selected_indices
                    for record, island in zip(combined, island_ids):
                        record["cluster_id"] = island
                elif strategy == "ELEX":
                    novelty = [path_novelty(path, qd_archives[group_id]) for path in paths]
                    selected_indices = epsilon_lexicase_indices(
                        [fitness, novelty], 8,
                        int(mupo_config.get("seed", 0) + self.global_steps * 1_000_003
                            + group_number * 10_007 + generation),
                    )
                elif strategy == "MAPX":
                    state = method_states[group_id]
                    for record in combined:
                        cell = mapx_cell(
                            record["path"], state["mapx_initial_best"], state["mapx_initial_density"]
                        )
                        incumbent = state["mapx_elites"].get(cell)
                        if incumbent is None or record["fitness"] > incumbent["fitness"]:
                            state["mapx_elites"][cell] = record
                        record["cluster_id"] = cell[0] * 4 + cell[1]
                    chosen = sorted(
                        state["mapx_elites"].values(), key=lambda record: (-record["fitness"], record["order"])
                    )
                    chosen_orders = {record["order"] for record in chosen}
                    for record in sorted(combined, key=lambda value: (-value["fitness"], value["order"])):
                        # Records contain DataProto/TensorDict values, whose
                        # equality is tensor-valued and cannot be coerced to
                        # bool by list membership.  ``order`` is the unique
                        # identity assigned to every evolutionary record.
                        if record["order"] not in chosen_orders:
                            chosen.append(record)
                            chosen_orders.add(record["order"])
                        if len(chosen) == 8:
                            break
                    populations[group_id] = chosen[:8]
                else:
                    selected_indices = tuple(
                        sorted(range(len(combined)), key=lambda index: (-fitness[index], combined[index]["order"]))[:8]
                    )

                if selected_indices is not None:
                    populations[group_id] = [combined[index] for index in selected_indices]
                selected_orders = {record["order"] for record in populations[group_id]}
                accepted_count += sum(record["order"] in selected_orders for record in proposals)
                if strategy == "AOPS":
                    state = method_states[group_id]
                    for record in proposals:
                        label = record["operator"].split("aops_", 1)[-1]
                        arm = label if label in state["aops_trials"] else "targeted"
                        nearest = min(
                            range(8),
                            key=lambda index: normalized_lfq_distance(record["path"], parent_paths[index]),
                        )
                        utility = (
                            record["fitness"] - parent_fitness[nearest]
                            + 0.10 * normalized_lfq_distance(record["path"], parent_paths[nearest])
                        )
                        state["aops_trials"][arm] += 1
                        state["aops_utility"][arm] += utility
            print(
                f"[MuPO] strategy={strategy} generation={generation}/{generations} "
                f"evaluated={len(pending)} accepted_total={accepted_count}",
                flush=True,
            )

        final_records = []
        mutant_rewards = []
        baseline_values = []
        for group_id, rows in grouped_rows.items():
            anchors = [anchor_batch.select_idxs([row_index]) for row_index in rows]
            anchor_rewards = [float(row.batch["rm_scores"].sum().item()) for row in anchors]
            top_count = max(1, (len(anchor_rewards) + 3) // 4)
            baseline = sorted(anchor_rewards, reverse=True)[top_count - 1]
            baseline_values.append(baseline)
            for local_index, row in enumerate(anchors):
                final_records.append({
                    "batch": row, "is_mutant": False, "root": local_index,
                    "operator": "anchor", "generation": 0, "selection_reason": "anchor",
                    "cluster_id": -1, "fitness": anchor_rewards[local_index], "sft_weight": 0.0,
                    "is_padding": local_index not in valid_anchor_indices_by_group.get(group_id, set()),
                })

            if group_id in skipped_groups:
                # Preserve the fixed 16 rows/prompt actor batch without
                # training on malformed completions or borrowing examples from
                # the next dataloader batch.  These are padding slots, not
                # mutations: their contents remain byte-identical to the
                # corresponding sampled anchor and their SFT weight is zero.
                for local_index, row in enumerate(anchors):
                    final_records.append({
                        "batch": row.select_idxs([0]), "is_mutant": True, "root": local_index,
                        "operator": "skipped_prompt_padding", "generation": 0,
                        "selection_reason": skipped_groups[group_id], "cluster_id": -1,
                        "fitness": anchor_rewards[local_index], "sft_weight": 0.0,
                        "is_padding": True,
                    })
                continue

            survivors = [record for record in populations[group_id] if not record["is_anchor"]]
            survivor_paths = {record["path"] for record in survivors}
            for record in sorted(archives[group_id], key=lambda value: (-value["fitness"], value["order"])):
                if record["path"] not in survivor_paths:
                    survivors.append(record)
                    survivor_paths.add(record["path"])
                if len(survivors) == children:
                    break
            if len(survivors) < children:
                raise RuntimeError(f"MuPO {strategy} has only {len(survivors)}/8 final unique mutants")
            survivors = survivors[:children]
            for record in survivors:
                record = dict(record)
                # Population/archive records use ``is_anchor`` internally;
                # the final actor batch uses the public ``is_mutant`` flag.
                # This must be set explicitly for every strategy, including
                # seqQD paths selected directly from the population.
                record["is_mutant"] = True
                record["sft_weight"] = float(record["fitness"] > baseline)
                record["is_padding"] = False
                final_records.append(record)
                mutant_rewards.append(record["fitness"])

        expected_actor_rows = len(grouped_rows) * 16
        if len(final_records) != expected_actor_rows:
            raise ValueError(
                f"MuPO fixed-step contract requires {expected_actor_rows} actor rows, got {len(final_records)}"
            )
        final_batch = DataProto.concat([record["batch"] for record in final_records])
        output_group_sizes: dict[Any, int] = defaultdict(int)
        for group_id in final_batch.non_tensor_batch["uid"]:
            output_group_sizes[group_id] += 1
        bad_group_sizes = {
            group_id: output_group_sizes.get(group_id, 0)
            for group_id in grouped_rows
            if output_group_sizes.get(group_id, 0) != 16
        }
        unexpected_groups = set(output_group_sizes) - set(grouped_rows)
        if bad_group_sizes or unexpected_groups:
            raise ValueError(
                "MuPO fixed-step contract changed prompt boundaries: "
                f"bad_group_sizes={bad_group_sizes}, unexpected_groups={unexpected_groups}"
            )
        flags = np.asarray([record["is_mutant"] for record in final_records], dtype=bool)
        padding_flags = np.asarray([record.get("is_padding", False) for record in final_records], dtype=bool)
        effective_flags = flags & ~padding_flags
        # Preserve the 16-row distributed batch contract without learning
        # malformed or truncated sampled anchors. They remain bookkeeping rows
        # but are masked from PPO, mutant SFT, KL and entropy.
        if padding_flags.any():
            final_batch.batch["response_mask"][
                torch.as_tensor(padding_flags, device=final_batch.batch.device)
            ] = False
        weights = np.asarray([record["sft_weight"] for record in final_records], dtype=np.float32)
        final_batch.non_tensor_batch.update({
            "is_mutant": flags,
            "parent_index": np.asarray([record["root"] for record in final_records], dtype=np.int64),
            "mutation_operator": np.asarray([record["operator"] for record in final_records], dtype=object),
            "mutation_generation": np.asarray([record["generation"] for record in final_records], dtype=np.int64),
            "mutation_selection_reason": np.asarray(
                [record.get("selection_reason", "") for record in final_records], dtype=object
            ),
            "mutation_cluster_id": np.asarray(
                [record.get("cluster_id", -1) for record in final_records], dtype=np.int64
            ),
        })
        final_batch.batch["mupo_is_mutant"] = torch.as_tensor(flags, device=final_batch.batch.device)
        final_batch.batch["mupo_is_padding"] = torch.as_tensor(padding_flags, device=final_batch.batch.device)
        final_batch.batch["mupo_sft_weight"] = torch.as_tensor(weights, device=final_batch.batch.device)
        if "rollout_log_probs" in final_batch.batch:
            del final_batch.batch["rollout_log_probs"]
        metrics.update({
            "mupo/mutant_count": float(effective_flags.sum()),
            "mupo/mutant_fraction": float(effective_flags.mean()),
            "mupo/positive_rate": float(weights[effective_flags].mean()) if effective_flags.any() else 0.0,
            "mupo/skipped_prompt_count": float(len(skipped_groups)),
            "mupo/skipped_prompt_fraction": float(len(skipped_groups) / max(len(grouped_rows), 1)),
            "mupo/noop_padding_count": float(padding_flags.sum()),
            "mupo/mutation_failed_prompt_fraction": float(
                len(mutation_failed_groups) / max(len(grouped_rows), 1)
            ),
            "mupo/actor_rows": float(len(final_batch)),
            "mupo/rows_per_prompt": 16.0,
            "mupo/next_batch_rows_consumed": 0.0,
            "mupo/anchor_baseline_mean": float(np.mean(baseline_values)),
            "mupo/mutant_reward_mean": float(np.mean(mutant_rewards)) if mutant_rewards else 0.0,
            "mupo/ga_generations": float(generations),
            "mupo/ga_evaluated_count": float(evaluated_count),
            "mupo/proposal_acceptance_rate": float(accepted_count / max(evaluated_count, 1)),
            "mupo/repaired_anchor_fraction": float(repaired_anchor_count / max(len(anchor_batch), 1)),
            "mupo/invalid_anchor_fraction": float(invalid_anchor_count / max(len(anchor_batch), 1)),
            "mupo/invalid_prompt_fraction": float(len(invalid_groups) / max(len(grouped_rows), 1)),
        })
        print(
            f"[MuPO] fixed_step_contract prompts={len(grouped_rows)} actor_rows={len(final_batch)} "
            f"rows_per_prompt=16 effective_mutants={int(effective_flags.sum())} "
            f"noop_padding={int(padding_flags.sum())} skipped_prompts={len(skipped_groups)} "
            "next_batch_rows_consumed=0",
            flush=True,
        )
        return final_batch

    def _mgpo_mutation_executor(self, workers: int) -> Optional[ProcessPoolExecutor]:
        """Persistent process pool for MGPO mutant search, or ``None`` to search in-process."""
        if workers <= 1 or getattr(self, "_mgpo_mutation_pool_disabled", False):
            return None
        executor = getattr(self, "_mgpo_mutation_pool", None)
        if executor is not None and getattr(self, "_mgpo_mutation_pool_workers", 0) == workers:
            return executor
        self._shutdown_mgpo_mutation_executor()
        # The trainer runs inside a multithreaded Ray actor, where fork() can deadlock; spawn instead.
        # Workers only import verl.trainer.ppo.mupo and never touch CUDA.
        self._mgpo_mutation_pool = ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        )
        self._mgpo_mutation_pool_workers = workers
        return self._mgpo_mutation_pool

    def _shutdown_mgpo_mutation_executor(self) -> None:
        executor = getattr(self, "_mgpo_mutation_pool", None)
        self._mgpo_mutation_pool = None
        self._mgpo_mutation_pool_workers = 0
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def _search_mgpo_mutants(self, searches: list[dict[str, Any]], workers: int) -> list[list[MutantCompletion]]:
        """Run ``search_novel_batch_cluster_mutants`` once per prompt and return results in prompt order.

        Each search is pure and carries its own seed, so worker processes return exactly the
        candidates of the in-process loop.  Threads would not help: the search is GIL-bound Python.
        """
        executor = self._mgpo_mutation_executor(workers)
        if executor is None:
            return [search_novel_batch_cluster_mutants(**search) for search in searches]
        try:
            futures = [executor.submit(search_novel_batch_cluster_mutants, **search) for search in searches]
            return [future.result() for future in futures]
        except BrokenProcessPool as exc:
            # A worker process died (for example OOM-killed).  The search is deterministic, so redoing
            # it in-process yields identical candidates; stop using the pool for the rest of the run.
            print(
                f"[MGPO] mutation process pool broke ({exc!r}); searching in-process from now on",
                flush=True,
            )
            self._shutdown_mgpo_mutation_executor()
            self._mgpo_mutation_pool_disabled = True
            return [search_novel_batch_cluster_mutants(**search) for search in searches]

    def _evolve_mgpo_batch(self, anchor_batch: DataProto, mupo_config, metrics: dict[str, Any]) -> DataProto:
        """Run the Swift MGPO 8-anchor, 7x8-evaluation, 56-to-24 pipeline."""
        mutation_build_seconds = 0.0
        evolution_reward_seconds = 0.0
        generations = int(mupo_config.get("mgpo_generations", 7))
        mutants_per_generation = int(mupo_config.get("mgpo_mutants_per_generation", 8))
        if generations != 7 or mutants_per_generation != 8:
            raise ValueError("MGPO requires exactly 7 generations and 8 evaluated mutants per generation")
        mutation_workers = int(mupo_config.get("mgpo_mutation_workers", 0))
        if mutation_workers < 0:
            raise ValueError(f"mgpo_mutation_workers must be >= 0, got {mutation_workers}")
        group_ids = list(anchor_batch.non_tensor_batch["uid"])
        grouped_rows: dict[Any, list[int]] = defaultdict(list)
        for row_index, group_id in enumerate(group_ids):
            grouped_rows[group_id].append(row_index)
        if any(len(rows) != 8 for rows in grouped_rows.values()):
            sizes = sorted({len(rows) for rows in grouped_rows.values()})
            raise ValueError(f"MGPO requires exactly 8 rollout anchors per prompt; observed group sizes {sizes}")

        extra_infos = anchor_batch.non_tensor_batch.get("extra_info")
        if extra_infos is None or len(extra_infos) != len(anchor_batch):
            raise ValueError("MGPO requires extra_info.seq for every rollout anchor")
        expected_sequences = {}
        for group_id, rows in grouped_rows.items():
            sequences = set()
            for row_index in rows:
                extra_info = extra_infos[row_index]
                if not isinstance(extra_info, dict) or not extra_info.get("seq"):
                    raise ValueError(f"MGPO prompt {group_id!r} is missing extra_info.seq")
                sequences.add(str(extra_info["seq"]))
            if len(sequences) != 1:
                raise ValueError(f"MGPO prompt {group_id!r} has inconsistent prompt sequences")
            expected_sequences[group_id] = sequences.pop()

        if "response_mask" not in anchor_batch.batch:
            anchor_batch.batch["response_mask"] = compute_response_mask(anchor_batch)
        score_started = time.perf_counter()
        # Evolution selection uses a cheap lddt+token_acc surrogate (tm_align skipped);
        # the survivor batch is re-scored with the full reward further below.
        anchor_batch = self._score_mgpo_batch(anchor_batch, skip_tmalign=True)
        self._log_reward_component_snapshot(anchor_batch, metrics, "raw_anchor")
        repaired_rows: list[int] = []
        anchor_batch, pre_repaired_anchor_count, pre_invalid_anchor_count = self._canonicalize_anchor_batch(
            anchor_batch, grouped_rows, expected_sequences, repaired_rows=repaired_rows
        )
        if pre_repaired_anchor_count:
            # Subset scoring requires a row-local, deterministic reward function.
            # Keep arbitrary/custom MGPO reward functions on the full-batch path.
            # Evolution selection keeps the cheap lddt+token_acc surrogate here too;
            # survivors are re-scored with the full reward at the end of evolution.
            rescore_rows = repaired_rows if mupo_config.get("mgpo_incremental_anchor_rescore", False) else None
            anchor_batch = self._score_mgpo_batch(anchor_batch, rows=rescore_rows, skip_tmalign=True)
        self._log_reward_component_snapshot(anchor_batch, metrics, "anchor")
        evolution_reward_seconds += time.perf_counter() - score_started
        records_by_group = {}
        archives_by_group = {group_id: [] for group_id in grouped_rows}
        seen_paths_by_group = {}
        initial_means = {}
        anchor_paths_by_group = {}
        invalid_groups = set()
        skipped_groups: dict[Any, str] = {}
        mutation_failed_groups = set()
        invalid_anchor_count = pre_invalid_anchor_count
        repaired_anchor_count = pre_repaired_anchor_count
        valid_anchor_indices_by_group: dict[Any, set[int]] = {}
        order = 0
        for group_id, rows in grouped_rows.items():
            valid_population = []
            valid_local_indices: set[int] = set()
            valid_by_local_index = {}
            for local_index, row_index in enumerate(rows):
                row = anchor_batch.select_idxs([row_index])
                valid_length = int(row.batch["response_mask"][0].sum().item())
                completion = self.tokenizer.decode(
                    row.batch["responses"][0, :valid_length].tolist(), skip_special_tokens=False
                )
                raw_completion = completion
                try:
                    completion, parsed_path = canonicalize_c5_completion(
                        completion, expected_sequences[group_id]
                    )
                except ValueError as exc:
                    invalid_anchor_count += 1
                    print(
                        f"[MGPO] quarantined invalid anchor prompt={group_id!r} index={local_index} "
                        f"blocks={completion.count('<protein_structure>')}/"
                        f"{completion.count('</protein_structure>')} error={exc!r} "
                        f"completion_prefix={completion[:512]!r}",
                        flush=True,
                    )
                    continue
                if completion != raw_completion:
                    repaired_anchor_count += 1
                path = tuple(parsed_path)
                fitness = float(row.batch["rm_scores"].sum().item())
                record = {
                    "batch": row,
                    "completion": completion,
                    "path": path,
                    "fitness": fitness,
                    "root": local_index,
                    "operator": "anchor",
                    "generation": 0,
                    "order": order,
                }
                valid_population.append(record)
                valid_by_local_index[local_index] = record
                valid_local_indices.add(local_index)
                order += 1
            valid_anchor_indices_by_group[group_id] = valid_local_indices
            if not valid_population:
                invalid_groups.add(group_id)
                skipped_groups[group_id] = "all_anchors_invalid"
                print(
                    f"[MGPO] mutation_skipped prompt={group_id!r} "
                    "reason=all_anchors_invalid valid_anchors=0/8 "
                    "actor_rows_preserved=32 next_batch_rows_consumed=0",
                    flush=True,
                )
                continue

            fallback_path = valid_population[0]["path"]
            anchor_paths_by_group[group_id] = [
                valid_by_local_index.get(local_index, {"path": fallback_path})["path"]
                for local_index in range(8)
            ]
            population = list(valid_population)
            refill_index = 0
            while len(population) < 8:
                source = valid_population[refill_index % len(valid_population)]
                alias = dict(source)
                alias["order"] = order
                alias["operator"] = "valid_anchor_refill"
                population.append(alias)
                order += 1
                refill_index += 1
            records_by_group[group_id] = population
            seen_paths_by_group[group_id] = {record["path"] for record in population}
            initial_means[group_id] = sum(record["fitness"] for record in population) / len(population)

        print(
            f"[MGPO] anchor_parse total={len(anchor_batch)} "
            f"repaired={repaired_anchor_count} invalid={invalid_anchor_count} "
            f"all_invalid_prompts={len(invalid_groups)}",
            flush=True,
        )

        for generation in range(1, generations + 1):
            if not records_by_group:
                break
            mutation_started = time.perf_counter()
            pending = []
            failed_this_generation = set()
            # Prompts are independent within a generation: search them all (optionally in worker
            # processes), then consume the results in prompt order exactly as the serial loop did.
            searches = [
                {
                    "population_completions": [record["completion"] for record in population],
                    "seen_paths": seen_paths_by_group[group_id],
                    "seed": int(mupo_config.get("seed", 0) + self.global_steps * 1_000_003
                                + group_number * 10_007 + generation),
                    "expected_sequence": expected_sequences[group_id],
                    "max_mutants": mutants_per_generation,
                    "candidate_pool_size": int(mupo_config.get("mgpo_candidate_pool_size", 64)),
                }
                for group_number, (group_id, population) in enumerate(records_by_group.items())
            ]
            searched = self._search_mgpo_mutants(searches, mutation_workers)
            for (group_id, population), candidates in zip(records_by_group.items(), searched, strict=True):
                if len(candidates) != mutants_per_generation:
                    reason = (
                        f"mutation_generation_failed_g{generation}_"
                        f"{len(candidates)}of{mutants_per_generation}"
                    )
                    skipped_groups[group_id] = reason
                    mutation_failed_groups.add(group_id)
                    failed_this_generation.add(group_id)
                    print(
                        f"[MGPO] mutation_skipped prompt={group_id!r} reason={reason} "
                        "strategy=BatchCluster-QD actor_rows_preserved=32 "
                        "next_batch_rows_consumed=0",
                        flush=True,
                    )
                    continue
                for candidate in candidates:
                    source = population[candidate.parent_index]
                    row = self._replace_mgpo_completion(
                        source["batch"].select_idxs([0]), candidate.completion
                    )
                    pending.append({
                        "batch": row,
                        "completion": candidate.completion,
                        "path": tuple(final_dplm2_path(candidate.completion)),
                        "root": source["root"],
                        "operator": f"ga:{candidate.operator}",
                        "generation": generation,
                        "order": order,
                        "group_id": group_id,
                    })
                    order += 1

            mutation_build_seconds += time.perf_counter() - mutation_started

            for group_id in failed_this_generation:
                records_by_group.pop(group_id, None)
            if not pending:
                if not records_by_group:
                    break
                continue

            proposal_batch = DataProto.concat([record["batch"] for record in pending])
            score_started = time.perf_counter()
            proposal_batch = self._score_mgpo_batch(proposal_batch, skip_tmalign=True)
            evolution_reward_seconds += time.perf_counter() - score_started
            for index, record in enumerate(pending):
                record["batch"] = proposal_batch.select_idxs([index])
                record["fitness"] = float(record["batch"].batch["rm_scores"].sum().item())
                archives_by_group[record["group_id"]].append(record)
                seen_paths_by_group[record["group_id"]].add(record["path"])

            for group_id, population in records_by_group.items():
                proposals = [record for record in pending if record["group_id"] == group_id]
                combined = population + proposals
                progress = (generation - 1) / max(generations - 1, 1)
                quality_slack = (
                    float(mupo_config.get("mgpo_quality_slack_start", 0.09))
                    + progress * (
                        float(mupo_config.get("mgpo_quality_slack_end", 0.02))
                        - float(mupo_config.get("mgpo_quality_slack_start", 0.09))
                    )
                )
                selection = select_batch_cluster_qd_population(
                    [record["path"] for record in population],
                    [record["fitness"] for record in population],
                    [record["path"] for record in proposals],
                    [record["fitness"] for record in proposals],
                    quality_slots=int(mupo_config.get("mgpo_quality_slots", 6)),
                    quality_slack=quality_slack,
                    initial_mean=initial_means[group_id],
                    initial_mean_slack=float(mupo_config.get("mgpo_initial_mean_slack", 0.02)),
                )
                records_by_group[group_id] = [combined[index] for index in selection.selected_indices]

            print(
                f"[MGPO] generation={generation}/{generations} "
                f"evaluated={len(pending)} cumulative_per_prompt={generation * mutants_per_generation}",
                flush=True,
            )

        final_records = []
        mutant_pool_sizes = []
        pseudo_ratios = []
        group_weight_sums = []
        for group_id, anchor_rows in grouped_rows.items():
            # Survival may remove anchors; recover the immutable eight anchor rows from the scored batch.
            anchors = []
            for local_index, row_index in enumerate(anchor_rows):
                row = anchor_batch.select_idxs([row_index])
                valid_length = int(row.batch["response_mask"][0].sum().item())
                completion = self.tokenizer.decode(
                    row.batch["responses"][0, :valid_length].tolist(), skip_special_tokens=False
                )
                anchors.append({
                    "batch": row,
                    "completion": completion,
                    # Invalid sampled anchors stay in PPO, but never become
                    # mutation parents.  This fallback is used only for MGPO
                    # distance bookkeeping against the 56 valid mutants.
                    "path": anchor_paths_by_group.get(group_id, [()] * 8)[local_index],
                    "fitness": float(row.batch["rm_scores"].sum().item()),
                    "root": local_index,
                    "operator": "anchor",
                    "generation": 0,
                    # A malformed rollout must never be trained back into the
                    # actor.  It remains in the fixed 8-anchor slot, but its
                    # response is masked as padding; otherwise MGPO learns
                    # from the very truncated/misaligned C5 text that caused
                    # the parser failure and the invalid fraction compounds.
                    "is_padding": local_index not in valid_anchor_indices_by_group.get(group_id, set()),
                })
            if group_id in skipped_groups:
                # MGPO normally emits 8 anchors + 24 selected mutants.  Keep
                # that exact shape for distributed batching, but make the 24
                # padding slots mathematically neutral, exclude every malformed
                # response from mutation, and never borrow rows from the next
                # dataloader batch.  Padding contents are byte-identical to the
                # sampled anchors and are not treated as mutation results.
                for record in anchors:
                    record.update({
                        "is_mutant": False,
                        # All eight anchors are invalid in this branch.  Keep
                        # their rows for the fixed-step contract, but make
                        # them gradient-neutral along with the 24 mutant
                        # padding rows.
                        "is_padding": True,
                        "mgpo_advantage": 0.0,
                        "mgpo_group_weight": 0.0,
                        "mgpo_offpolicy_weight": 1.0,
                        "mgpo_pseudo_ratio": 1.0,
                        "mgpo_cluster": -1,
                    })
                    final_records.append(record)
                for position in range(24):
                    record = dict(anchors[position % len(anchors)])
                    record["batch"] = record["batch"].select_idxs([0])
                    record.update({
                        "is_mutant": True,
                        "is_padding": True,
                        "operator": "skipped_prompt_padding",
                        "selection_reason": skipped_groups[group_id],
                        "mgpo_advantage": 0.0,
                        "mgpo_group_weight": 0.0,
                        "mgpo_offpolicy_weight": 1.0,
                        "mgpo_pseudo_ratio": 1.0,
                        "mgpo_cluster": -1,
                    })
                    final_records.append(record)
                continue

            archive = archives_by_group[group_id]
            expected_pool = generations * mutants_per_generation
            if len(archive) != expected_pool or len({record["path"] for record in archive}) != expected_pool:
                raise ValueError(f"MGPO prompt {group_id!r} does not have 56 unique evaluated mutants")
            selection = select_mgpo_mutant_groups(
                [record["path"] for record in archive],
                [record["fitness"] for record in archive],
                [record["root"] for record in archive],
                [record["path"] for record in anchors],
                [record["fitness"] for record in anchors],
                num_groups=int(mupo_config.get("mgpo_num_groups", 3)),
                samples_per_group=int(mupo_config.get("mgpo_samples_per_group", 8)),
                group_weight_floor=float(mupo_config.get("mgpo_group_weight_floor", 0.2)),
                median_pseudo_ratio=float(mupo_config.get("mgpo_median_pseudo_ratio", 0.5)),
                epsilon=float(mupo_config.get("mgpo_advantage_epsilon", 1e-4)),
            )
            use_pseudo_importance = bool(mupo_config.get("mgpo_use_pseudo_importance", False))
            for record in anchors:
                record.update({
                    "is_mutant": False,
                    "is_padding": False,
                    "mgpo_advantage": 0.0,
                    "mgpo_group_weight": selection.group_weights[0],
                    "mgpo_offpolicy_weight": 1.0,
                    "mgpo_pseudo_ratio": 1.0,
                    "mgpo_cluster": -1,
                })
                if record["root"] not in valid_anchor_indices_by_group.get(group_id, set()):
                    record["is_padding"] = True
                    record["mgpo_group_weight"] = 0.0
                final_records.append(record)
            for position, archive_index in enumerate(selection.selected_indices):
                record = dict(archive[archive_index])
                cluster = selection.assignments[archive_index]
                record.update({
                    "is_mutant": True,
                    "is_padding": False,
                    "mgpo_advantage": selection.advantages[position],
                    "mgpo_group_weight": selection.group_weights[cluster + 1],
                    # Mutants are synthesized after rollout and therefore have
                    # no observed behavior-policy probability. A distance-based
                    # pseudo importance ratio is diagnostic only by default;
                    # multiplying it into negative advantages systematically
                    # attenuated MGPO learning in earlier runs.
                    "mgpo_offpolicy_weight": (
                        selection.negative_offpolicy_weights[position]
                        if use_pseudo_importance else 1.0
                    ),
                    "mgpo_pseudo_ratio": selection.pseudo_importance_ratios[position],
                    "mgpo_cluster": cluster,
                })
                final_records.append(record)
            mutant_pool_sizes.append(len(archive))
            pseudo_ratios.extend(selection.pseudo_importance_ratios)
            group_weight_sums.append(sum(selection.group_weights))

        expected_actor_rows = len(grouped_rows) * 32
        if len(final_records) != expected_actor_rows:
            raise ValueError(
                f"MGPO fixed-step contract requires {expected_actor_rows} actor rows, got {len(final_records)}"
            )
        final_batch = DataProto.concat([record["batch"] for record in final_records])
        # The survivors (8 anchors + 24 mutants) are re-scored with the full reward
        # (decode + lddt + tm_align); the evolution passes above used a cheap
        # lddt+token_acc surrogate only to decide which mutants survive.
        score_started = time.perf_counter()
        final_batch = self._score_mgpo_batch(final_batch, skip_tmalign=False)
        evolution_reward_seconds += time.perf_counter() - score_started
        # Log the FULL anchor reward (tm_align included) from the re-scored survivor
        # batch; the ``raw_anchor``/``anchor`` snapshots above reflect the cheap
        # lddt+token_acc evolution fitness.
        anchor_idx = [i for i, rec in enumerate(final_records) if not rec["is_mutant"]]
        if anchor_idx:
            self._log_reward_component_snapshot(final_batch.select_idxs(anchor_idx), metrics, "anchor_full")
        output_group_sizes: dict[Any, int] = defaultdict(int)
        for group_id in final_batch.non_tensor_batch["uid"]:
            output_group_sizes[group_id] += 1
        bad_group_sizes = {
            group_id: output_group_sizes.get(group_id, 0)
            for group_id in grouped_rows
            if output_group_sizes.get(group_id, 0) != 32
        }
        unexpected_groups = set(output_group_sizes) - set(grouped_rows)
        if bad_group_sizes or unexpected_groups:
            raise ValueError(
                "MGPO fixed-step contract changed prompt boundaries: "
                f"bad_group_sizes={bad_group_sizes}, unexpected_groups={unexpected_groups}"
            )
        flags = np.asarray([record["is_mutant"] for record in final_records], dtype=bool)
        padding_flags = np.asarray([record.get("is_padding", False) for record in final_records], dtype=bool)
        effective_flags = flags & ~padding_flags
        # Make the same mask visible to advantage computation.  The policy
        # loss also consumes mgpo_is_padding, but zeroing response_mask here
        # prevents malformed anchors from entering the anchor mean/std before
        # the loss mask is applied.
        if padding_flags.any():
            final_batch.batch["response_mask"][torch.as_tensor(padding_flags, device=final_batch.batch.device)] = False
        final_batch.non_tensor_batch.update({
            "is_mutant": flags,
            "parent_index": np.asarray([record.get("root", -1) for record in final_records], dtype=np.int64),
            "mutation_operator": np.asarray([record["operator"] for record in final_records], dtype=object),
            "mutation_generation": np.asarray([record["generation"] for record in final_records], dtype=np.int64),
            "mgpo_advantage": np.asarray([record["mgpo_advantage"] for record in final_records], dtype=np.float32),
            "mgpo_group_weight": np.asarray(
                [record["mgpo_group_weight"] for record in final_records], dtype=np.float32
            ),
            "mgpo_offpolicy_weight": np.asarray(
                [record["mgpo_offpolicy_weight"] for record in final_records], dtype=np.float32
            ),
            "mgpo_pseudo_ratio": np.asarray(
                [record["mgpo_pseudo_ratio"] for record in final_records], dtype=np.float32
            ),
            "mgpo_cluster": np.asarray([record["mgpo_cluster"] for record in final_records], dtype=np.int64),
        })
        final_batch.batch["mgpo_is_mutant"] = torch.as_tensor(flags, device=final_batch.batch.device)
        final_batch.batch["mgpo_is_padding"] = torch.as_tensor(padding_flags, device=final_batch.batch.device)
        if "rollout_log_probs" in final_batch.batch:
            del final_batch.batch["rollout_log_probs"]
        print(
            f"[MGPO] final_actor_rows={len(final_batch)} prompts={len(grouped_rows)} "
            f"rows_per_prompt={len(final_batch) // max(len(grouped_rows), 1)} "
            f"effective_mutants={int(effective_flags.sum())} noop_padding={int(padding_flags.sum())} "
            f"skipped_prompts={len(skipped_groups)} next_batch_rows_consumed=0 "
            f"forward_micro_batch_cap={self.config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu}",
            flush=True,
        )
        metrics.update({
            "mgpo/pool_size": float(np.mean(mutant_pool_sizes)) if mutant_pool_sizes else 0.0,
            "mgpo/selected_size": 24.0,
            "mgpo/effective_selected_count": float(effective_flags.sum()),
            "mgpo/pseudo_ratio_mean": float(np.mean(pseudo_ratios)) if pseudo_ratios else 0.0,
            "mgpo/group_weight_sum": float(np.mean(group_weight_sums)) if group_weight_sums else 0.0,
            "mgpo/mutation_build_seconds": mutation_build_seconds,
            "mgpo/mutation_workers": float(mutation_workers),
            "mgpo/evolution_reward_seconds": evolution_reward_seconds,
            "mupo/mutant_fraction": float(effective_flags.mean()),
            "mupo/mutant_count": float(effective_flags.sum()),
            "mupo/skipped_prompt_count": float(len(skipped_groups)),
            "mupo/skipped_prompt_fraction": float(len(skipped_groups) / max(len(grouped_rows), 1)),
            "mupo/noop_padding_count": float(padding_flags.sum()),
            "mupo/invalid_anchor_padding_count": float(
                sum(
                    record.get("is_padding", False)
                    and not record.get("is_mutant", False)
                    for record in final_records
                )
            ),
            "mupo/mutation_failed_prompt_fraction": float(
                len(mutation_failed_groups) / max(len(grouped_rows), 1)
            ),
            "mupo/actor_rows": float(len(final_batch)),
            "mupo/rows_per_prompt": 32.0,
            "mupo/next_batch_rows_consumed": 0.0,
            "mupo/repaired_anchor_fraction": float(repaired_anchor_count / max(len(anchor_batch), 1)),
            "mupo/invalid_anchor_fraction": float(invalid_anchor_count / max(len(anchor_batch), 1)),
            "mupo/invalid_prompt_fraction": float(len(invalid_groups) / max(len(grouped_rows), 1)),
        })
        return final_batch

    def _validate(self, merged: bool = False):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_gts = []
        sample_scores = []
        sample_turns = []
        sample_uids = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            if "uid" not in test_batch.non_tensor_batch:
                test_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object
                )

            # repeat test batch
            test_batch = test_batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True
            )

            ground_truths = [
                item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in test_batch
            ]
            sample_gts.extend(ground_truths)

            test_gen_batch = self._get_gen_batch(test_batch)
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
                "global_steps": self.global_steps,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            size_divisor = self.config.actor_rollout_ref.rollout.agent.num_workers
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)

            if self.use_rm and "rm_scores" not in test_output_gen_batch_padded.batch.keys():
                # for colocate reward models, we need to sleep rollout model
                # to spare GPU memory for reward model
                self.checkpoint_manager.sleep_replicas()
                batch_reward = self._compute_reward_colocate(test_output_gen_batch_padded)
                test_output_gen_batch_padded = test_output_gen_batch_padded.union(batch_reward)
                # wake up rollout model
                # replace with wake_up method once supported
                self.checkpoint_manager.update_weights(self.global_steps)

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            print("validation generation end")

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            # Preserve C5P structural/confidence tokens in validation samples.
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=False) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.meta_info["validate"] = True

            # Store original inputs
            input_ids = test_batch.batch["prompts"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)
            sample_uids.extend(test_batch.non_tensor_batch["uid"])

            # evaluate using reward_function
            reward_tensor, reward_extra_info = extract_reward(test_batch)

            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            for key, values in reward_extra_info.items():
                if key not in reward_extra_infos_dict:
                    reward_extra_infos_dict[key] = []
                if isinstance(values, np.ndarray):
                    reward_extra_infos_dict[key].extend(values.tolist())
                else:
                    reward_extra_infos_dict[key].extend(values if isinstance(values, list) else [values])

            # collect num_turns of each prompt
            if "__num_turns__" in test_batch.non_tensor_batch:
                sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                gts=sample_gts,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        if merged:
            print("_merge_validation_results validate result will be merged")
            return {
                "data_sources": data_source_lst,
                "sample_uids": sample_uids,
                "sample_turns": sample_turns,
                "reward_extra_infos_dict": reward_extra_infos_dict,
            }
        data_sources = np.concatenate(data_source_lst, axis=0)
        return self._val_metrics_update(data_sources, sample_uids, reward_extra_infos_dict, sample_turns)

    def _val_metrics_update(self, data_sources, sample_uids, reward_extra_infos_dict, sample_turns):
        data_src2var2metric2val = process_validation_metrics(data_sources, sample_uids, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        if len(sample_turns) > 0:
            sample_turns = np.concatenate(sample_turns)
            metric_dict["val-aux/num_turns/min"] = sample_turns.min()
            metric_dict["val-aux/num_turns/max"] = sample_turns.max()
            metric_dict["val-aux/num_turns/mean"] = sample_turns.mean()

        return metric_dict

    def _merge_validation_results(self, result_a, result_b):
        if result_a is None and result_b is None:
            return {}
        if result_a is None:
            result_a = {"data_sources": [], "sample_uids": [], "sample_turns": [], "reward_extra_infos_dict": {}}
        if result_b is None:
            result_b = {"data_sources": [], "sample_uids": [], "sample_turns": [], "reward_extra_infos_dict": {}}

        if not result_a.get("data_sources") and not result_b.get("data_sources"):
            return {}

        data_sources = np.concatenate(result_a["data_sources"] + result_b["data_sources"], axis=0)
        sample_uids = result_a["sample_uids"] + result_b["sample_uids"]
        sample_turns = result_a["sample_turns"] + result_b["sample_turns"]

        reward_extra_infos_dict = {}
        all_keys = set(result_a["reward_extra_infos_dict"].keys()) | set(result_b["reward_extra_infos_dict"].keys())
        for key in all_keys:
            list_a = result_a["reward_extra_infos_dict"].get(key, [])
            list_b = result_b["reward_extra_infos_dict"].get(key, [])
            reward_extra_infos_dict[key] = list_a + list_b

        return self._val_metrics_update(data_sources, sample_uids, reward_extra_infos_dict, sample_turns)

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        actor_role = Role.ActorRolloutRef if Role.ActorRolloutRef in self.role_worker_mapping else Role.ActorRollout
        if self.hybrid_engine:
            actor_rollout_resource_pool = self.resource_pool_manager.get_resource_pool(actor_role)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[actor_role],
                config=self.config.actor_rollout_ref,
                distillation_config=self.config.get("distillation"),
                role=str(actor_role),
            )
            self.resource_pool_to_cls[actor_rollout_resource_pool][str(actor_role)] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)

            from verl.workers.config import CriticConfig

            critic_cfg: CriticConfig = omega_conf_to_dataclass(self.config.critic)

            # convert critic_cfg into TrainingWorkerConfig for the unified model engine worker
            from verl.workers.engine_workers import TrainingWorkerConfig

            orig_critic_cfg = critic_cfg
            engine_config: EngineConfig = orig_critic_cfg.engine
            engine_config.infer_max_token_len_per_gpu = critic_cfg.ppo_infer_max_token_len_per_gpu
            engine_config.max_token_len_per_gpu = critic_cfg.ppo_max_token_len_per_gpu

            # Build the critic profiler config via the hydra path (same as the actor / ref / SFT),
            # so its tool_config entries are real dataclass instances the torch/nsys/npu backends can
            # read. The critic is a standalone TrainingWorker (no outer ActorRolloutRefWorker wrapper),
            # and the trainer drives start_profile()/stop_profile() and train_batch annotation directly
            # on it; without a profiler_config its DistProfiler silently degrades to a no-op, so the
            # critic (update_critic / compute_values) was never profiled by any backend.
            critic_omega_profiler_config = self.config.critic.get("profiler", {})
            critic_profiler_config = (
                omega_conf_to_dataclass(critic_omega_profiler_config) if critic_omega_profiler_config else None
            )

            critic_cfg = TrainingWorkerConfig(
                model_type="value_model",
                model_config=orig_critic_cfg.model,
                engine_config=engine_config,
                optimizer_config=orig_critic_cfg.optim,
                checkpoint_config=orig_critic_cfg.checkpoint,
                profiler_config=critic_profiler_config,
                extra_context=getattr(self, "_critic_extra_context", {}),
            )

            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=critic_cfg)
            self.resource_pool_to_cls[resource_pool][str(Role.Critic)] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy and Role.RefPolicy in self.role_worker_mapping:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role=str(Role.RefPolicy),
            )
            self.resource_pool_to_cls[resource_pool][str(Role.RefPolicy)] = ref_policy_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/verl-project/verl/blob/master/examples/tutorial/ray/tutorial.ipynb
        # for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        if OmegaConf.select(self.config.global_profiler, "steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            # Only require nsight worker options when tool is nsys
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                assert (
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                    is not None
                ), "worker_nsight_options must be set when using nsys with profile_steps"
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                )
        wg_kwargs["device_name"] = self.device_name

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            if not class_dict:
                continue
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg[str(Role.Critic)]
            self.critic_wg.reset()
            # assign critic loss
            from functools import partial

            from verl.workers.utils.losses import value_loss

            value_loss_ = partial(value_loss, config=orig_critic_cfg)
            self.critic_wg.set_loss_fn(value_loss_)

        if self.use_reference_policy and not self.ref_in_actor:
            if str(Role.RefPolicy) in all_wg:
                self.ref_policy_wg = all_wg[str(Role.RefPolicy)]
                self.ref_policy_wg.init_model()
            else:
                # Model engine: ActorRolloutRefWorker
                assert str(Role.ActorRolloutRef) in all_wg, f"{all_wg.keys()=}"
                self.ref_policy_wg = all_wg[str(Role.ActorRolloutRef)]

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg[str(actor_role)]
        self.actor_rollout_wg.init_model()

        if self.ref_in_actor:
            self.ref_policy_wg = self.actor_rollout_wg

        # create reward loop manager
        from verl.experimental.reward_loop import RewardLoopManager

        # initalize reward loop manager
        # reward model (colocate or standalone): get resource_pool
        # no reward model: resource_pool = None
        resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel) if self.use_rm else None
        self.reward_loop_manager = RewardLoopManager(
            config=self.config,
            rm_resource_pool=resource_pool,
        )

        # create async rollout manager and request scheduler
        # Note: mode is always "async" since sync mode is deprecated
        self.async_rollout_mode = True

        # initialize teacher loop manager
        if self.use_teacher_policy:
            from verl.experimental.teacher_loop import MultiTeacherModelManager

            teacher_resource_pool = self.resource_pool_manager.get_resource_pool(Role.TeacherModel)
            self.teacher_model_manager = MultiTeacherModelManager(
                config=self.config,
                resource_pool=teacher_resource_pool,
            )
            self.distillation_config: DistillationConfig = omega_conf_to_dataclass(self.config.distillation)
        else:
            self.teacher_model_manager = None
            self.distillation_config = None

        # Support custom AgentLoopManager via config
        manager_class_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        if manager_class_fqn:
            AgentLoopManager = load_class_from_fqn(manager_class_fqn, "AgentLoopManager")
        else:
            from verl.experimental.agent_loop import AgentLoopManager

        # infrastructure overview: https://verl.readthedocs.io/en/latest/advance/reward_loop.html#architecture-design
        # agent_reward_loop: streaming reward computation with actor rollout
        # two conditions satisfied: (1) no reward model, or (2) reward model with extra resource pool
        enable_agent_reward_loop = not self.use_rm or self.config.reward.reward_model.enable_resource_pool

        self.llm_server_manager = LLMServerManager.create(
            config=self.config, worker_group=self.actor_rollout_wg, rollout_resource_pool=actor_rollout_resource_pool
        )

        # if enable_agent_reward_loop, we directly pass reward_loop_workers to agent loop manager
        # to stream reward computation with actor rollout
        # To stream teacher computation with actor rollout, we instead pass the full manager so that the
        # teacher loop workers can sleep/wake together with rollout workers
        reward_loop_worker_handles = self.reward_loop_manager.reward_loop_workers if enable_agent_reward_loop else None
        self.async_rollout_manager = AgentLoopManager.create(
            config=self.config,
            llm_client=self.llm_server_manager.get_client(),
            teacher_client=self.teacher_model_manager.get_client() if self.use_teacher_policy else None,
            reward_loop_worker_handles=reward_loop_worker_handles,
        )

        checkpoint_engine_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
        # Support custom CheckpointEngineManager via config
        checkpoint_manager_class_fqn = self.config.actor_rollout_ref.rollout.get("checkpoint_manager_class")
        if checkpoint_manager_class_fqn:
            CheckpointEngineManager = load_class_from_fqn(checkpoint_manager_class_fqn, "CheckpointEngineManager")
        else:
            from verl.checkpoint_engine import CheckpointEngineManager
        self.checkpoint_manager = CheckpointEngineManager(
            config=checkpoint_engine_config,
            actor_wg=self.actor_rollout_wg,
            replicas=self.llm_server_manager.get_replicas(),
        )

        # sleep all replicas to load checkpoint
        self.checkpoint_manager.sleep_replicas()

    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "Warning: remove_previous_ckpt_in_save is deprecated,"
                + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, str(Role.Critic))
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(
                    self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", str(Role.Critic)
                )
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        # save dataloader
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        if (
            hasattr(self.config.actor_rollout_ref.actor.checkpoint, "async_save")
            and self.config.actor_rollout_ref.actor.checkpoint.async_save
        ) or (
            "async_save" in self.config.actor_rollout_ref.actor.checkpoint
            and self.config.actor_rollout_ref.actor.checkpoint["async_save"]
        ):
            print("skip write latest_checkpointed_iteration.txt when async_save is True")
            return
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, str(Role.Critic))
        # load actor
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            steps_per_epoch = len(self.train_dataloader)
            at_epoch_boundary = steps_per_epoch > 0 and self.global_steps % steps_per_epoch == 0
            if at_epoch_boundary:
                print(
                    f"Skipping dataloader state restore: global_steps={self.global_steps} "
                    f"is at an epoch boundary (steps_per_epoch={steps_per_epoch}). "
                    f"The saved state marks the dataloader as exhausted. "
                    f"Next epoch will iterate from scratch."
                )
            else:
                dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
                self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _start_profiling(self, do_profile: bool) -> None:
        """Start profiling for all worker groups if profiling is enabled."""
        if do_profile:
            with self._get_detail_time_recorder().timer("profile/worker_start", color="red"):
                self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
                if self.use_reference_policy:
                    self.ref_policy_wg.start_profile(profile_step=self.global_steps)
                if self.use_critic:
                    self.critic_wg.start_profile(profile_step=self.global_steps)

    def _stop_profiling(self, do_profile: bool) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        if do_profile:
            with self._get_detail_time_recorder().timer("profile/worker_stop", color="red"):
                self.actor_rollout_wg.stop_profile()
                if self.use_reference_policy:
                    self.ref_policy_wg.stop_profile()
                if self.use_critic:
                    self.critic_wg.stop_profile()

    def _get_dp_size(self, worker_group, role: str) -> int:
        """Get data parallel size from worker group dispatch info.

        This method retrieves the data parallel size by querying the dispatch info
        for the specified role. The dispatch info is cached for subsequent calls.

        Args:
            worker_group: The worker group to query dispatch info from.
            role: The role name (e.g., "actor", "critic") to get DP size for.

        Returns:
            The data parallel size (number of DP ranks).
        """
        if role not in worker_group._dispatch_info:
            dp_rank_mapping = worker_group._query_dispatch_info(role)
            worker_group._dispatch_info[role] = dp_rank_mapping
        else:
            dp_rank_mapping = worker_group._dispatch_info[role]
        return max(dp_rank_mapping) + 1

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        """Reorder the data on single controller such that each dp rank gets similar total tokens.

        When use_prefix_grouper is enabled, uses group-level balancing to keep samples with
        the same uid together on the same rank for prefix sharing optimization.
        """
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1)  # (train_batch_size,)
        workload_lst = calculate_workload(global_seqlen_lst)
        # Get dp_size from dispatch info to correctly balance across data parallel ranks
        # Note: world_size may include tensor/pipeline parallel dimensions, but we only want DP
        dp_size = self._get_dp_size(self.actor_rollout_wg, "actor")

        # Use group-level balancing for PrefixGrouper to keep same-uid samples together
        if getattr(self, "use_prefix_grouper", False) and "uid" in batch.non_tensor_batch:
            from verl.utils.seqlen_balancing import get_group_balanced_partitions

            uid_list = list(batch.non_tensor_batch["uid"])
            seqlen_list = global_seqlen_lst.tolist()

            # Count number of uid groups
            num_groups = len(set(uid_list))

            if num_groups % dp_size != 0:
                raise ValueError(
                    f"PrefixGrouper with balance_batch requires num_uid_groups ({num_groups}) "
                    f"% dp_size ({dp_size}) == 0. "
                    f"This ensures each rank gets equal number of groups. "
                    f"Current batch_size={batch_size}, adjust batch_size to be a multiple of "
                    f"dp_size * rollout.n."
                )

            global_partition_lst = get_group_balanced_partitions(
                seqlen_list=seqlen_list,
                uid_list=uid_list,
                k_partitions=dp_size,
            )

        elif keep_minibatch:
            # Decouple the DP balancing and mini-batching.
            minibatch_size = self.config.actor_rollout_ref.actor.get("ppo_mini_batch_size")
            minibatch_num = len(workload_lst) // minibatch_size
            global_partition_lst = [[] for _ in range(dp_size)]
            for i in range(minibatch_num):
                rearrange_minibatch_lst = get_seqlen_balanced_partitions(
                    workload_lst[i * minibatch_size : (i + 1) * minibatch_size],
                    k_partitions=dp_size,
                    equal_size=True,
                )
                for j, part in enumerate(rearrange_minibatch_lst):
                    global_partition_lst[j].extend([x + minibatch_size * i for x in part])
        else:
            global_partition_lst = get_seqlen_balanced_partitions(workload_lst, k_partitions=dp_size, equal_size=True)
        # Place smaller micro-batches at both ends to reduce the bubbles in pipeline parallel.
        # Skip reordering within partitions for PrefixGrouper to maintain uid grouping
        if not getattr(self, "use_prefix_grouper", False):
            for idx, partition in enumerate(global_partition_lst):
                partition.sort(key=lambda x: (workload_lst[x], x))
                ordered_partition = partition[::2] + partition[1::2][::-1]
                global_partition_lst[idx] = ordered_partition

        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst.tolist(), partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    def _compute_values(self, batch: DataProto) -> DataProto:
        batch_td = batch.to_tensordict()
        # step 2: convert from padding to nopadding
        batch_td = left_right_2_no_padding(batch_td)
        # step 3: add meta info
        tu.assign_non_tensor(batch_td, compute_loss=False)
        output = self.critic_wg.infer_batch(batch_td)
        output = output.get()
        values = tu.get(output, "values")
        values = no_padding_2_padding(values, batch_td)
        values = tu.get_tensordict({"values": values.float()})
        values = DataProto.from_tensordict(values)
        return values

    def _compute_ref_log_prob(self, batch: DataProto) -> DataProto:
        # step 1: convert dataproto to tensordict.
        batch_td = batch.to_tensordict()
        # step 2: convert from padding to nopadding
        batch_td = left_right_2_no_padding(batch_td)
        # step 3: add meta info
        metadata = {"calculate_entropy": False, "compute_loss": False}
        if self.ref_in_actor:
            metadata["no_lora_adapter"] = True
        tu.assign_non_tensor(batch_td, **metadata)
        if self.ref_in_actor:
            output = self.actor_rollout_wg.compute_log_prob(batch_td)
        else:
            output = self.ref_policy_wg.compute_ref_log_prob(batch_td)
        # gather output
        log_probs = tu.get(output, "log_probs")
        # step 4. No padding to padding
        log_probs = no_padding_2_padding(log_probs, batch_td)
        # step 5: rebuild a tensordict and convert to dataproto
        ref_log_prob = tu.get_tensordict({"ref_log_prob": log_probs.float()})
        ref_log_prob = DataProto.from_tensordict(ref_log_prob)

        return ref_log_prob

    def _old_log_prob_rows(self, batch: DataProto):
        """Rows the old-log-prob pass must cover; ``None`` means every row.

        Narrowing is opt-in (``MGPO_NARROW_OLD_LOG_PROB=1``) and only taken when nothing else in the
        step reads a mutant row's old log prob and the kept rows' numbers cannot change shape.
        """
        if os.environ.get("MGPO_NARROW_OLD_LOG_PROB", "0") != "1":
            return None
        actor_config = self.config.actor_rollout_ref.actor
        if actor_config.get("policy_loss", {}).get("loss_mode", "vanilla") != "mgpo":
            return None
        if "mgpo_is_mutant" not in batch.batch:
            return None
        if self.config.algorithm.get("use_kl_in_reward", False):
            return None
        # The distillation loss can run its own policy loss (default vanilla) over every row's old log prob.
        if is_distillation_enabled(self.config.get("distillation")):
            return None
        if self.config.algorithm.adv_estimator in (
            AdvantageEstimator.OPTIMAL_TOKEN_BASELINE,
            AdvantageEstimator.TIR_OPTIMAL_TOKEN_BASELINE,
        ):
            return None
        if "rollout_log_probs" in batch.batch:
            return None
        if actor_config.get("calculate_sum_pi_squared", False):
            return None
        strategy = actor_config.get("strategy", "")
        if strategy in ("megatron", "veomni"):
            if str(actor_config.get(strategy, {}).get("router_replay", {}).get("mode", "disabled")) != "disabled":
                return None
        if actor_config.get("enable_rollout_routing_replay", False):
            return None
        if "routed_experts" in batch.batch:
            return None
        if not actor_config.get("use_dynamic_bsz", False):
            return None
        # The token-budget packer caps each micro-batch at this many rows.  Only a cap of one keeps every kept
        # row in a micro-batch of its own, so dropping the mutants cannot regroup (or re-pad) an anchor.
        if self.config.actor_rollout_ref.rollout.get("log_prob_micro_batch_size_per_gpu", None) != 1:
            return None
        # BSHD padded to the pass maximum would change the kept rows' shapes when the pass shrinks.
        if not self.config.actor_rollout_ref.model.get("use_remove_padding", False):
            if strategy in ("megatron", "veomni"):
                if actor_config.get(strategy, {}).get("pad_bshd_to_minibatch_max", True):
                    return None
        rows = mgpo_rows_whose_old_log_prob_reaches_the_loss(
            batch.batch["mgpo_is_mutant"].detach().cpu().numpy()
        )
        if rows.shape[0] == 0 or rows.shape[0] == len(batch):
            return None
        dp_size = self._get_dp_size(self.actor_rollout_wg, "actor")
        if dp_size > 0 and rows.shape[0] % dp_size != 0:
            return None
        return rows

    def _compute_old_log_prob(self, batch: DataProto, rows=None):
        """Old-log-prob forward pass; with ``rows`` only those rows are run and the rest stay zero."""
        full_batch = batch
        if rows is not None:
            batch = batch.select_idxs(rows)
            # select_idxs shares meta_info; copy it and recount the per-row token numbers so the MFU
            # report and the actor update's own counts stay correct.
            batch.meta_info = dict(batch.meta_info)
            if "global_token_num" in batch.meta_info:
                batch.meta_info["global_token_num"] = torch.sum(
                    batch.batch["attention_mask"], dim=-1
                ).tolist()
        # TODO: remove step 1, 2, 4 after we make the whole training tensordict and padding free
        # step 1: convert dataproto to tensordict.
        batch_td = batch.to_tensordict()
        # step 2: convert from padding to nopadding
        batch_td = left_right_2_no_padding(batch_td)
        # step 3: add meta info
        calculate_sum_pi_squared = self.config.actor_rollout_ref.actor.get("calculate_sum_pi_squared", False)
        tu.assign_non_tensor(
            batch_td,
            calculate_entropy=True,
            calculate_sum_pi_squared=calculate_sum_pi_squared,
            compute_loss=False,
        )
        output = self.actor_rollout_wg.compute_log_prob(batch_td)
        # gather output
        entropy = tu.get(output, "entropy")
        log_probs = tu.get(output, "log_probs")
        routed_experts = tu.get(output, "routed_experts")
        sum_pi_squared = tu.get(output, "sum_pi_squared") if calculate_sum_pi_squared else None

        old_log_prob_mfu = tu.get(output, "metrics")["mfu"]
        # step 4. No padding to padding
        entropy = no_padding_2_padding(entropy, batch_td)
        log_probs = no_padding_2_padding(log_probs, batch_td)
        if sum_pi_squared is not None:
            sum_pi_squared = no_padding_2_padding(sum_pi_squared, batch_td)
        # step 5: rebuild a tensordict and convert to dataproto
        result = {"old_log_probs": log_probs.float(), "entropys": entropy.float()}
        if routed_experts is not None:
            result["routed_experts"] = routed_experts
        if sum_pi_squared is not None:
            result["sum_pi_squared"] = sum_pi_squared.float()
        if rows is not None:
            row_index = torch.as_tensor(rows, dtype=torch.long)
            scattered = {}
            for key, value in result.items():
                full = value.new_zeros((len(full_batch),) + tuple(value.shape[1:]))
                full[row_index.to(value.device)] = value
                scattered[key] = full
            result = scattered
        old_log_prob = tu.get_tensordict(result)
        old_log_prob = DataProto.from_tensordict(old_log_prob)
        return old_log_prob, old_log_prob_mfu

    def _update_actor(
        self,
        batch: DataProto,
        detail_timing_raw: Optional[dict[str, float]] = None,
    ) -> DataProto:
        """Run one actor update and optionally time its major driver-side phases.

        ``detail_timing_raw`` is optional for backwards compatibility with
        callers that invoke this method directly.  The regular training loop
        installs a :class:`DetailTimeRecorder` on the trainer for the current
        step; supplying a dictionary is useful for lightweight integrations
        and tests.
        """

        if detail_timing_raw is not None:
            self._detail_time_recorder = DetailTimeRecorder(
                # Passing an explicit dictionary is itself an opt-in for
                # programmatic callers; the regular loop relies on the config
                # switch and does not pass this argument.
                enabled=True,
                timings=detail_timing_raw,
            )
        detail = self._get_detail_time_recorder()

        # Metadata is consumed by the actor worker while constructing the
        # training batch.  Keep this separate from tensor conversion so a
        # scheduling/configuration bottleneck is visible in W&B.
        with detail.timer("update_actor/set_metadata", color="red"):
            rollout_config = self.config.actor_rollout_ref.rollout
            batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable
            # TODO: Make "temperature" single source of truth from generation.
            batch.meta_info["temperature"] = rollout_config.temperature

        # DataProto -> TensorDict and removal of padding are distinct CPU
        # operations and can dominate short actor updates.
        with detail.timer("update_actor/batch_to_tensordict", color="red"):
            batch_td = batch.to_tensordict()
        with detail.timer("update_actor/left_right_2_no_padding", color="red"):
            batch_td = left_right_2_no_padding(batch_td)

        # Resolve PPO/distillation options and attach them to the TensorDict.
        # This includes the dataloader setup inputs used by all supported actor
        # backends, but not the remote worker call itself.
        with detail.timer("update_actor/configure", color="red"):
            calculate_entropy = self.config.actor_rollout_ref.actor.calculate_entropy or (
                self.config.actor_rollout_ref.actor.entropy_coeff != 0.0
            )
            distillation_use_topk = (
                self.distillation_config.distillation_loss.loss_settings.use_topk
                if is_distillation_enabled(self.config.get("distillation"))
                else False
            )
            distillation_only = False  # distillation_only flag means we can skip policy loss and reduce mem footprint
            if is_distillation_enabled(self.config.get("distillation")):
                distillation_loss_cfg = self.distillation_config.distillation_loss
                distillation_only = (
                    distillation_use_topk
                    and not distillation_loss_cfg.use_task_rewards
                    and not distillation_loss_cfg.use_policy_gradient
                )
            ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
            ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
            ppo_epochs = self.config.actor_rollout_ref.actor.ppo_epochs
            seed = self.config.actor_rollout_ref.actor.data_loader_seed
            shuffle = self.config.actor_rollout_ref.actor.shuffle
            tu.assign_non_tensor(
                batch_td,
                calculate_entropy=calculate_entropy,
                distillation_use_topk=distillation_use_topk,
                distillation_only=distillation_only,
                global_batch_size=ppo_mini_batch_size,
                mini_batch_size=ppo_mini_batch_size,
                epochs=ppo_epochs,
                seed=seed,
                dataloader_kwargs={"shuffle": shuffle},
                compute_loss=True,
            )

        # This wall-clock interval includes the distributed PPO epochs,
        # forward/backward passes, gradient synchronization, clipping and
        # optimizer steps performed by the actor worker.
        with detail.timer("update_actor/worker_update_actor", color="red"):
            actor_output = self.actor_rollout_wg.update_actor(batch_td)

        # Gather/reduce the worker metrics and rebuild the DataProto returned
        # to the outer training loop.
        with detail.timer("update_actor/collect_metrics", color="red"):
            actor_output = tu.get(actor_output, "metrics")
            actor_output = rename_dict(actor_output, "actor/")
            # modify key name
            actor_output["perf/mfu/actor"] = actor_output.pop("actor/mfu")
            actor_output = DataProto.from_single_dict(data={}, meta_info={"metrics": actor_output})

        return actor_output

    def _update_critic(self, batch: DataProto) -> DataProto:
        batch_td = batch.to_tensordict()
        # step 2: convert from padding to no-padding
        batch_td = left_right_2_no_padding(batch_td)
        ppo_mini_batch_size = self.config.critic.ppo_mini_batch_size
        ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        ppo_epochs = self.config.critic.ppo_epochs
        seed = self.config.critic.data_loader_seed
        shuffle = self.config.critic.shuffle
        tu.assign_non_tensor(
            batch_td,
            global_batch_size=ppo_mini_batch_size,
            mini_batch_size=ppo_mini_batch_size,
            epochs=ppo_epochs,
            seed=seed,
            dataloader_kwargs={"shuffle": shuffle},
        )

        output = self.critic_wg.train_mini_batch(batch_td)
        output = output.get()
        output = tu.get(output, "metrics")
        output = rename_dict(output, "critic/")
        # modify key name
        output["perf/mfu/critic"] = output.pop("critic/mfu")
        critic_output = DataProto.from_single_dict(data={}, meta_info={"metrics": output})
        return critic_output

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        if self._dump_executor._shutdown:
            self._init_dump_executor()

        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        def finish_logger() -> None:
            """Flush tracking backends before the Ray task process exits.

            Ray may tear down the task worker immediately after ``fit`` returns,
            which can otherwise terminate the W&B service before its final
            asynchronous history record (including ``time_detail/*``) is
            written.  ``Tracking.finish`` is idempotent, so the destructor can
            still safely run afterwards.
            """

            try:
                logger.finish()
            except Exception:  # pragma: no cover - backend-specific shutdown
                logging.getLogger(__name__).exception("Failed to flush tracking backends during PPO shutdown")

        self.global_steps = 0

        # load checkpoint and update weights before doing anything
        self._load_checkpoint()
        self.checkpoint_manager.update_weights(self.global_steps)

        current_epoch = self.global_steps // len(self.train_dataloader)

        SkipManager.init(self.config)

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                self._shutdown_dump_executor()
                finish_logger()
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        SkipManager.set_step(self.global_steps)

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=False)
                metrics = {}
                timing_raw = {}
                self._begin_detail_timing()

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature

                # add uid to batch
                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )

                gen_batch = self._get_gen_batch(batch)

                # pass global_steps to trace
                gen_batch.meta_info["global_steps"] = self.global_steps
                rollout_n = self.config.actor_rollout_ref.rollout.n
                gen_batch_output = gen_batch.repeat(repeat_times=rollout_n, interleave=True)

                if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                    # NOTE: REMAX needs one sampled rollout plus one greedy baseline per prompt.
                    # Keep them in a single agent-loop/vLLM request to avoid sending a second
                    # rollout after replicas have been put to sleep, which can leave async vLLM
                    # engines in an invalid state for multi-turn agent workloads.
                    gen_batch_output.non_tensor_batch["__do_sample__"] = np.ones(len(gen_batch_output), dtype=bool)
                    gen_baseline_batch = gen_batch.slice(0, None)
                    gen_baseline_batch.non_tensor_batch["__do_sample__"] = np.zeros(len(gen_baseline_batch), dtype=bool)
                    combined_gen_batch = DataProto.concat([gen_batch_output, gen_baseline_batch])
                    num_sampled_prompts = len(gen_batch_output)
                else:
                    combined_gen_batch = gen_batch_output
                    num_sampled_prompts = len(gen_batch_output)

                is_last_step = self.global_steps >= self.total_training_steps
                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw, color="red"):
                        # Keep the four operations separate: ``gen`` remains
                        # the end-to-end timer, while these opt-in timers show
                        # where its wall time is spent.
                        detail = self._get_detail_time_recorder()
                        with detail.timer("gen/start_profile", color="red"):
                            if curr_step_profile:
                                self.llm_server_manager.start_profile()
                        with detail.timer("gen/generate_sequences", color="red"):
                            combined_gen_output = self.async_rollout_manager.generate_sequences(combined_gen_batch)
                        with detail.timer("gen/sleep_replicas", color="red"):
                            self.checkpoint_manager.sleep_replicas()
                        with detail.timer("gen/stop_profile", color="red"):
                            if curr_step_profile:
                                self.llm_server_manager.stop_profile()

                        # Agent loops provide additional queue, generation,
                        # tool-call and reward timings in ``meta_info``.  Keep
                        # the legacy keys untouched, but expose those values in
                        # the dedicated namespace when requested.
                        with detail.timer("gen/collect_rollout_timing", color="red"):
                            generation_timing = combined_gen_output.meta_info.get("timing", {}) or {}
                            if hasattr(generation_timing, "items"):
                                detail.record_rollout_timing(generation_timing)
                                # Preserve the upstream mixed fields for the
                                # legacy ``timing_s/*`` contract only.  The
                                # strict ``time_detail/*`` namespace comes
                                # exclusively from ``record_rollout_timing``.
                                timing_raw.update(generation_timing)
                            combined_gen_output.meta_info.pop("timing", None)

                    gen_batch_output = combined_gen_output.slice(0, num_sampled_prompts)
                    if "__do_sample__" in gen_batch_output.non_tensor_batch:
                        gen_batch_output.pop(non_tensor_batch_keys=["__do_sample__"])

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        gen_baseline_output = combined_gen_output.slice(num_sampled_prompts, None)
                        if "__do_sample__" in gen_baseline_output.non_tensor_batch:
                            gen_baseline_output.pop(non_tensor_batch_keys=["__do_sample__"])

                        if self.use_rm and "rm_scores" not in gen_baseline_output.batch.keys():
                            baseline_reward = self._compute_reward_colocate(gen_baseline_output)
                            gen_baseline_output = gen_baseline_output.union(baseline_reward)

                        reward_baseline_tensor = gen_baseline_output.batch["rm_scores"].sum(dim=-1)
                        batch.batch["reward_baselines"] = reward_baseline_tensor

                        del gen_baseline_output
                    del combined_gen_batch, combined_gen_output
                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    mupo_config = self.config.algorithm.get("mupo", None)
                    mgpo_enabled = bool(
                        mupo_config
                        and mupo_config.get("enabled", False)
                        and mupo_config.get("objective", "anchor_only") == "mgpo"
                    )
                    if mgpo_enabled:
                        if self.config.algorithm.adv_estimator != "mupo_grpo":
                            raise ValueError("MGPO requires algorithm.adv_estimator=mupo_grpo")
                        if self.config.actor_rollout_ref.actor.policy_loss.get("loss_mode") != "mgpo":
                            raise ValueError("MGPO requires actor_rollout_ref.actor.policy_loss.loss_mode=mgpo")
                        if rollout_n != 8:
                            raise ValueError("MGPO requires actor_rollout_ref.rollout.n=8")
                        batch = self._evolve_mgpo_batch(batch, mupo_config, metrics)

                    # Non-MGPO MuPO performs reward-guided evolution on decoded
                    # prompt-aligned C5P paths.  Raw tokenizer-id mutation is
                    # intentionally forbidden: it can corrupt reasoning text,
                    # tags, or residue scaffolding instead of structure tokens.
                    if not mgpo_enabled and mupo_config and mupo_config.get("enabled", False) and mupo_config.get(
                        "response_mutation_enabled", True
                    ):
                        if self.config.actor_rollout_ref.actor.policy_loss.get("loss_mode") != "mupo_sft":
                            raise ValueError("non-MGPO MuPO requires policy_loss.loss_mode=mupo_sft")
                        if rollout_n != 8:
                            raise ValueError("non-MGPO MuPO requires actor_rollout_ref.rollout.n=8")
                        batch = self._evolve_mupo_sft_batch(batch, mupo_config, metrics)

                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    # get images_seqlens
                    images_seqlens_all = []
                    for multi_modal_input in batch.non_tensor_batch["multi_modal_inputs"]:
                        if "image_grid_thw" not in multi_modal_input.keys():
                            continue
                        images_seqlens_all.extend(multi_modal_input["images_seqlens"].tolist())
                    batch.meta_info["images_seqlens"] = images_seqlens_all
                    with marked_timer("reward", timing_raw, color="yellow"):
                        # compute reward model score
                        if self.use_rm and "rm_scores" not in batch.batch.keys():
                            batch_reward = self._compute_reward_colocate(batch)
                            batch = batch.union(batch_reward)

                        # extract reward_tensor and reward_extra_infos_dict for training
                        reward_tensor, reward_extra_infos_dict = extract_reward(batch)
                        # Reward functions may return auditable component values
                        # (e.g. token_acc, lddt_ca, tm_align and their weights).
                        # Keep their per-sample arrays in the batch for rollout
                        # dumps and also expose means in the step metrics/W&B;
                        # otherwise only the combined scalar reward is visible.
                        for reward_key, reward_values in reward_extra_infos_dict.items():
                            try:
                                numeric_values = np.asarray(reward_values, dtype=np.float32)
                                if numeric_values.size:
                                    metrics[f"reward/{reward_key}"] = float(numeric_values.mean())
                            except (TypeError, ValueError):
                                # Non-numeric metadata remains available in the
                                # rollout JSONL but is not a scalar W&B metric.
                                continue

                    # Operating Mode Selection:
                    # - Bypass mode: Sets old_log_probs = rollout_log_probs (2 policies: π_rollout, π_θ)
                    # - Decoupled mode: Recomputes old_log_probs as proximal anchor (3 policies: π_rollout, π_old, π_θ)
                    #   Note: π_old computed once per data batch, serves as stable reference during mini-batch updates
                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                    if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
                        from verl.trainer.ppo.rollout_corr_helper import apply_bypass_mode

                        apply_bypass_mode(
                            batch=batch,
                            rollout_corr_config=rollout_corr_config,
                            policy_loss_config=self.config.actor_rollout_ref.actor.policy_loss,
                        )
                    else:  # Recompute old_log_probs
                        with marked_timer("old_log_prob", timing_raw, color="blue"):
                            old_log_prob_rows = self._old_log_prob_rows(batch)
                            old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(
                                batch, rows=old_log_prob_rows
                            )
                            if (old_log_prob_rows is not None and self.global_steps == 1
                                    and os.environ.get("MGPO_VERIFY_OLD_LOG_PROB_ROWS", "0") == "1"):
                                verify_started = time.perf_counter()
                                reference, _ = self._compute_old_log_prob(batch)
                                kept = torch.as_tensor(old_log_prob_rows, dtype=torch.long)
                                got = old_log_prob.batch["old_log_probs"][kept]
                                want = reference.batch["old_log_probs"][kept.to(reference.batch.device)]
                                mask = batch.batch["response_mask"][kept].to(torch.bool)
                                diff = (got.to(want.device) - want).abs()[mask.to(want.device)]
                                verify = {
                                    "debug/old_log_prob_narrow_rows": float(len(old_log_prob_rows)),
                                    "debug/old_log_prob_narrow_max_abs_diff": (
                                        float(diff.max().item()) if diff.numel() else 0.0
                                    ),
                                    "debug/old_log_prob_narrow_bitwise_equal": float(torch.equal(
                                        got.to(want.device)[mask.to(want.device)], want[mask.to(want.device)]
                                    )),
                                    "debug/old_log_prob_verify_seconds": time.perf_counter() - verify_started,
                                }
                                metrics.update(verify)
                                print("[old_log_prob_verify] " + json.dumps(verify), flush=True)
                                del reference
                            entropys = old_log_prob.batch["entropys"]
                            response_masks = batch.batch["response_mask"]
                            entropy_row_fraction = 1.0
                            if old_log_prob_rows is not None:
                                # Skipped rows hold an unmeasured zero entropy; report the anchors only.
                                kept = torch.as_tensor(old_log_prob_rows, dtype=torch.long)
                                entropys = entropys[kept.to(entropys.device)]
                                response_masks = response_masks[kept.to(response_masks.device)]
                                entropy_row_fraction = len(old_log_prob_rows) / max(len(batch), 1)
                            metrics["actor/entropy_measured_row_fraction"] = entropy_row_fraction
                            actor_config = self.config.actor_rollout_ref.actor
                            entropy_agg = agg_loss(
                                loss_mat=entropys,
                                loss_mask=response_masks,
                                loss_agg_mode=actor_config.loss_agg_mode,
                                loss_scale_factor=actor_config.loss_scale_factor,
                            )
                            old_log_prob_metrics = {
                                "actor/entropy": entropy_agg.detach().item(),
                                "perf/mfu/actor_infer": old_log_prob_mfu,
                            }
                            metrics.update(old_log_prob_metrics)
                            old_log_prob.batch.pop("entropys")
                            if "routed_experts" in batch.batch and "routed_experts" in old_log_prob.batch:
                                raise ValueError(
                                    "Detected conflicting router replay configuration: "
                                    "router_replay.mode='R2' and enable_rollout_routing_replay=True "
                                    "cannot be enabled simultaneously. "
                                    "The enable_rollout_routing_replay option is only used in R3 mode; "
                                    "it should not be set when using R2 mode."
                                )
                            batch = batch.union(old_log_prob)
                            if "rollout_log_probs" in batch.batch.keys():
                                # TODO: we may want to add diff of probs too.
                                from verl.utils.debug.metrics import calculate_debug_metrics

                                metrics.update(calculate_debug_metrics(batch))

                    assert "old_log_probs" in batch.batch, f'"old_log_prob" not in {batch.batch.keys()=}'
                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                            ref_log_prob = self._compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self._compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # Compute rollout correction: IS weights, rejection sampling, and metrics
                        # Only runs in decoupled mode (computes once per batch using stable π_old)
                        # In bypass mode, this is skipped - actor computes metrics from evolving π_θ vs π_rollout
                        if (
                            rollout_corr_config is not None
                            and "rollout_log_probs" in batch.batch
                            and not bypass_recomputing_logprobs  # Only in decoupled mode
                        ):
                            from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

                            # Compute IS weights, apply rejection sampling, compute metrics
                            batch, is_metrics = compute_rollout_correction_and_add_to_batch(batch, rollout_corr_config)
                            # IS and off-policy metrics already have rollout_corr/ prefix
                            metrics.update(is_metrics)

                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get(
                            "norm_adv_by_std_in_grpo", True
                        )  # GRPO adv normalization factor

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )
                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self._update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup > self.global_steps:
                        # Still in critic warmup, only update weights to wake up rollout replicas.
                        self.checkpoint_manager.update_weights(self.global_steps)
                    else:
                        # update actor
                        with marked_timer("update_actor", timing_raw, color="red"):
                            actor_output = self._update_actor(batch)

                        # Check if the ESI (Elastic Server Instance)/training plan is close to expiration.
                        esi_close_to_expiration = should_save_ckpt_esi(
                            max_steps_duration=self.max_steps_duration,
                            redundant_time=self.config.trainer.esi_redundant_time,
                        )
                        # Check if the conditions for saving a checkpoint are met.
                        # The conditions include a mandatory condition (1) and
                        # one of the following optional conditions (2/3/4):
                        # 1. The save frequency is set to a positive value.
                        # 2. It's the last training step.
                        # 3. The current step number is a multiple of the save frequency.
                        # 4. The ESI(Elastic Server Instance)/training plan is close to expiration.
                        if self.config.trainer.save_freq > 0 and (
                            is_last_step
                            or self.global_steps % self.config.trainer.save_freq == 0
                            or esi_close_to_expiration
                        ):
                            if esi_close_to_expiration:
                                print("Force saving checkpoint: ESI instance expiration approaching.")
                            with marked_timer("save_checkpoint", timing_raw, color="green"):
                                self._save_checkpoint()

                        # update weights from trainer to rollout
                        with marked_timer("update_weights", timing_raw, color="red"):
                            self.checkpoint_manager.update_weights(self.global_steps)

                        with self._get_detail_time_recorder().timer("update_actor/reduce_metrics", color="red"):
                            actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                            metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                # validate
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # Detailed timings are emitted only when trainer.detail_time
                # (or its documented CLI alias) is enabled.  They are kept out
                # of timing_raw so existing timing_s/* and throughput metrics
                # retain their original meaning.
                metrics.update(self._detail_time_metrics())
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                # GDPO per-component reward metrics
                gdpo_reward_keys = self.config.algorithm.get("gdpo_reward_keys", None)
                if gdpo_reward_keys and self.config.algorithm.adv_estimator in ("gdpo", AdvantageEstimator.GDPO):
                    for key in gdpo_reward_keys:
                        if key in batch.non_tensor_batch:
                            vals = np.asarray(batch.non_tensor_batch[key], dtype=np.float32)
                            metrics[f"gdpo/{key}/mean"] = float(np.mean(vals))
                            metrics[f"gdpo/{key}/std"] = float(np.std(vals))
                            metrics[f"gdpo/{key}/max"] = float(np.max(vals))
                            metrics[f"gdpo/{key}/min"] = float(np.min(vals))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                # compute variance proxy metrics
                gradient_norm = metrics.get("actor/grad_norm", None)
                metrics.update(compute_variance_proxy_metrics(batch=batch, gradient_norm=gradient_norm))
                # Note: mismatch metrics (KL, PPL, etc.) are collected at line 1179 after advantage computation

                # Per-request spec decode metrics.
                metrics.update(
                    compute_spec_decode_metrics(
                        batch.non_tensor_batch.get("spec_num_draft_tokens", None),
                        batch.non_tensor_batch.get("spec_num_accepted_tokens", None),
                        batch.non_tensor_batch.get("spec_num_verify_steps", None),
                    )
                )

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                SkipManager.set_step(self.global_steps)

                if is_last_step:
                    if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=True)
                    self._shutdown_dump_executor()
                    self._shutdown_mgpo_mutation_executor()
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    finish_logger()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)

        # Ensure dump executor is shut down when training loop ends without reaching is_last_step
        self._shutdown_dump_executor()
        self._shutdown_mgpo_mutation_executor()
        finish_logger()
