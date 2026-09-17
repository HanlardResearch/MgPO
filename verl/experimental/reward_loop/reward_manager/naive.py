# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import asyncio
import inspect

from verl import DataProto
from verl.experimental.reward_loop.reward_manager import register
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase, align_ordered_token_rewards
from verl.utils.reward_score import default_compute_score


@register("naive")
class NaiveRewardManager(RewardManagerBase):
    """The reward manager."""

    def __init__(self, config, tokenizer, compute_score, reward_router_address=None, reward_model_tokenizer=None):
        super().__init__(config, tokenizer, compute_score)
        self.compute_score = compute_score or default_compute_score
        self.is_async_reward_score = inspect.iscoroutinefunction(self.compute_score)
        self.compute_score_batch = getattr(self.compute_score, "compute_batch", None)
        self.is_async_batch_reward_score = inspect.iscoroutinefunction(self.compute_score_batch)
        self.reward_router_address = reward_router_address
        self.reward_model_tokenizer = reward_model_tokenizer
        self.skip_special_tokens = config.reward.reward_manager.skip_special_tokens

    async def run_single(self, data: DataProto) -> dict:
        data = data[-1:]  # for multi-sequence outputs, we only compute reward based on the last sequence
        data_item = data[0]
        response_ids = data_item.batch["responses"]
        response_length = response_ids.shape[-1]
        valid_response_length = data_item.batch["attention_mask"][-response_length:].sum()
        valid_response_ids = response_ids[:valid_response_length]

        data_source = data_item.non_tensor_batch["data_source"]
        ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
        extra_info = data_item.non_tensor_batch.get("extra_info", {})
        tool_extra_fields = data_item.non_tensor_batch.get("tool_extra_fields", None)
        if tool_extra_fields is not None:
            extra_info.update(tool_extra_fields.items())

        num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
        rollout_reward_scores = data_item.non_tensor_batch.get("reward_scores", {})
        extra_info["num_turns"] = num_turns
        extra_info["rollout_reward_scores"] = rollout_reward_scores

        response_str = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.decode(
                valid_response_ids,
                skip_special_tokens=self.skip_special_tokens,
            ),
        )

        extra_reward_kwargs = (
            {
                "reward_router_address": self.reward_router_address,
                "reward_model_tokenizer": self.reward_model_tokenizer,
            }
            if self.reward_router_address is not None
            else {}
        )
        if self.is_async_reward_score:
            result = await self.compute_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
                **extra_reward_kwargs,
            )
        else:
            result = await self.loop.run_in_executor(
                None,
                lambda: self.compute_score(
                    data_source=data_source,
                    solution_str=response_str,
                    ground_truth=ground_truth,
                    extra_info=extra_info,
                    **extra_reward_kwargs,
                ),
            )

        reward_extra_info = {}
        token_level_scores = None

        score: float
        if isinstance(result, dict):
            score = result["score"]
            ordered_token_rewards = result.pop("plddt_token_rewards", None)
            token_level_scores = align_ordered_token_rewards(self.tokenizer, valid_response_ids, ordered_token_rewards)
            for key, value in result.items():
                reward_extra_info[key] = value
        else:
            score = result
            reward_extra_info["acc"] = score

        reward = score

        output = {"reward_score": reward, "reward_extra_info": reward_extra_info}
        if token_level_scores is not None:
            output["token_level_scores"] = token_level_scores
        return output

    async def run_batch(self, data: DataProto) -> list[dict]:
        """Score a chunk with an optional vectorized custom reward function."""
        if self.compute_score_batch is None:
            return await asyncio.gather(*(self.run_single(data[i : i + 1]) for i in range(len(data))))

        data_sources = []
        ground_truths = []
        extra_infos = []
        decode_tasks = []
        for i in range(len(data)):
            data_item = data[i]
            response_ids = data_item.batch["responses"]
            response_length = response_ids.shape[-1]
            valid_response_length = int(data_item.batch["attention_mask"][-response_length:].sum().item())
            valid_response_ids = response_ids[:valid_response_length]
            decode_tasks.append(
                self.loop.run_in_executor(
                    None,
                    lambda ids=valid_response_ids: self.tokenizer.decode(
                        ids, skip_special_tokens=self.skip_special_tokens
                    ),
                )
            )
            data_sources.append(data_item.non_tensor_batch["data_source"])
            ground_truths.append(data_item.non_tensor_batch["reward_model"]["ground_truth"])
            extra_info = dict(data_item.non_tensor_batch.get("extra_info", {}))
            tool_extra_fields = data_item.non_tensor_batch.get("tool_extra_fields", None)
            if tool_extra_fields is not None:
                extra_info.update(tool_extra_fields.items())
            extra_info["num_turns"] = data_item.non_tensor_batch.get("__num_turns__", None)
            extra_info["rollout_reward_scores"] = data_item.non_tensor_batch.get("reward_scores", {})
            extra_infos.append(extra_info)

        response_strs = await asyncio.gather(*decode_tasks)
        valid_response_ids_list = []
        for i in range(len(data)):
            response_ids = data[i].batch["responses"]
            response_length = response_ids.shape[-1]
            valid_response_length = int(data[i].batch["attention_mask"][-response_length:].sum().item())
            valid_response_ids_list.append(response_ids[:valid_response_length])
        kwargs = {
            "data_source": data_sources,
            "solution_str": response_strs,
            "ground_truth": ground_truths,
            "extra_info": extra_infos,
        }
        if self.is_async_batch_reward_score:
            results = await self.compute_score_batch(**kwargs)
        else:
            results = await self.loop.run_in_executor(None, lambda: self.compute_score_batch(**kwargs))

        if len(results) != len(data):
            raise ValueError(f"batched reward returned {len(results)} results for {len(data)} samples")
        outputs = []
        for result, response_ids in zip(results, valid_response_ids_list):
            token_level_scores = None
            if isinstance(result, dict):
                score = result["score"]
                result = dict(result)
                ordered_token_rewards = result.pop("plddt_token_rewards", None)
                token_level_scores = align_ordered_token_rewards(self.tokenizer, response_ids, ordered_token_rewards)
                reward_extra_info = result
            else:
                score = result
                reward_extra_info = {"acc": score}
            output = {"reward_score": score, "reward_extra_info": reward_extra_info}
            if token_level_scores is not None:
                output["token_level_scores"] = token_level_scores
            outputs.append(output)
        return outputs
