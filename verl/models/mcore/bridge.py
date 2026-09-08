# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

from verl.models.mcore.megatron_bridge_patch import apply_megatron_bridge_memory_patches


def _patch_megatron_core_compat() -> None:
    """Patch symbols expected by NVIDIA Megatron-Bridge on older MCore builds.

    The worker image used by the native GRPO jobs currently ships a
    ModelScope Megatron-Core build that predates two small compatibility APIs
    imported by megatron-bridge 0.4.x.  Keep the patch local to the Bridge
    adapter so newer MCore releases are left untouched.  This is deliberately
    done before importing ``megatron.bridge`` because the missing symbols are
    imported at module import time.
    """
    import os
    from dataclasses import dataclass

    import torch

    try:
        import megatron.core._rank_utils as rank_utils

        if not hasattr(rank_utils, "safe_get_world_size"):

            def safe_get_world_size(group=None):
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    return torch.distributed.get_world_size(group)
                return int(os.environ.get("WORLD_SIZE", "1"))

            rank_utils.safe_get_world_size = safe_get_world_size
    except ImportError:
        # The import below will provide the useful original error if MCore is
        # not installed at all.
        pass

    # MCore moved this module from ``ssm`` to ``models.hybrid``.  Bridge 0.4.x
    # still imports the former path, so patch whichever one is present.
    for module_name in (
        "megatron.core.ssm.mamba_hybrid_layer_allocation",
        "megatron.core.models.hybrid.hybrid_layer_allocation",
    ):
        try:
            allocation = __import__(module_name, fromlist=["*"])
        except ImportError:
            continue

        symbols = getattr(allocation, "Symbols", None)
        if symbols is not None and not hasattr(symbols, "MTP_SEPARATOR"):
            symbols.MTP_SEPARATOR = "/"

        if hasattr(allocation, "parse_hybrid_pattern"):
            continue

        valid_layers = set()
        if symbols is not None:
            valid_layers.update(getattr(symbols, "VALID_LAYERS", set()))
            valid_layers.update(getattr(symbols, "VALID", set()))
            for name in ("MAMBA", "GDN", "ATTENTION", "DS_ATTENTION", "MLA", "MLP", "MOE"):
                value = getattr(symbols, name, None)
                if value is not None:
                    valid_layers.add(value)
        if not valid_layers:
            valid_layers = {"M", "G", "*", "D", "+", "-", "E"}

        @dataclass
        class ParsedHybridPattern:
            main_pattern: str | None
            mtp_pattern: str | None
            mtp_num_depths: int

        def parse_hybrid_pattern(pattern):
            if pattern is None:
                return ParsedHybridPattern(None, None, 0)
            parts = str(pattern).split("/")
            main_pattern = parts[0]
            for char in main_pattern.replace("|", ""):
                if char not in valid_layers:
                    raise ValueError(f"Invalid hybrid layer symbol {char!r} in main pattern")
            if len(parts) == 1 or not any(parts[1:]):
                return ParsedHybridPattern(main_pattern or None, None, 0)
            mtp_pattern = parts[1]
            if any(part != mtp_pattern for part in parts[2:]):
                raise ValueError("All MTP patterns must be identical")
            if "|" in mtp_pattern or any(char not in valid_layers for char in mtp_pattern):
                raise ValueError(f"Invalid MTP hybrid layer pattern: {mtp_pattern!r}")
            return ParsedHybridPattern(main_pattern or None, mtp_pattern, len(parts) - 1)

        allocation.parse_hybrid_pattern = parse_hybrid_pattern


_patch_megatron_core_compat()

try:
    from megatron.bridge import AutoBridge
except ImportError:
    print("Megatron-Bridge package not found. Please install Megatron-Bridge with `pip install megatron-bridge`")
    raise

# Megatron-Bridge 0.4.x rejects valid Qwen3.5 layouts where TP is larger than
# the GQA query-group count (for example, num_query_groups=4 with TP=8).
# Apply the repository-side compatibility patch after Bridge is importable and
# before any provider is finalized.  This is persistent across fresh rjob
# replicas because it lives in the mounted verl source tree, not site-packages.
apply_megatron_bridge_memory_patches()

# Megatron-Bridge >= v0.5.0 exposes these symbols in train_utils.
# Megatron-Bridge <  v0.5.0 does not, so we fall back to local implementations.
try:
    from megatron.bridge.training.utils.train_utils import LinearForLastLayer, freeze_moe_router, make_value_model
except ImportError:
    import torch
    from megatron.core import tensor_parallel

    def _ensure_model_list(model):
        return model if isinstance(model, list) else [model]

    class LinearForLastLayer(torch.nn.Linear):
        def __init__(self, input_size, output_size, *, sequence_parallel: bool):
            super().__init__(in_features=input_size, out_features=output_size, bias=False)
            self.sequence_parallel = sequence_parallel
            if self.sequence_parallel:
                self.weight.sequence_parallel = True

        def forward(self, input_, weight=None, runtime_gather_output=None):
            logits = super().forward(input_)
            logits = logits.float()
            if self.sequence_parallel:
                logits = tensor_parallel.gather_from_sequence_parallel_region(logits, tensor_parallel_output_grad=False)
            return logits, None

    from megatron.bridge.models.conversion.param_mapping import AutoMapping

    AutoMapping.register_module_type("LinearForLastLayer", "replicated")

    def make_value_model(hidden_size, sequence_parallel):
        from megatron.core import parallel_state

        def hook(model):
            model_post_process = []
            if (
                parallel_state.get_pipeline_model_parallel_world_size() > 1
                and parallel_state.get_virtual_pipeline_model_parallel_world_size() is not None
            ):
                for i in range(parallel_state.get_virtual_pipeline_model_parallel_world_size()):
                    model_post_process.append(parallel_state.is_pipeline_last_stage(ignore_virtual=False, vp_stage=i))
            else:
                model_post_process.append(parallel_state.is_pipeline_last_stage())

            model_list = _ensure_model_list(model)
            assert len(model_post_process) == len(model_list), (
                "Model list length and post process list length must match."
            )

            for index, model_chunk in enumerate(model_list):
                if not model_post_process[index]:
                    continue
                model_chunk.output_layer = LinearForLastLayer(
                    input_size=hidden_size,
                    output_size=1,
                    sequence_parallel=sequence_parallel,
                )

        return hook

    def freeze_moe_router(model):
        for model_chunk in _ensure_model_list(model):
            if hasattr(model_chunk, "decoder") and hasattr(model_chunk.decoder, "layers"):
                for layer in model_chunk.decoder.layers:
                    if hasattr(layer.mlp, "router"):
                        if hasattr(layer.mlp.router, "weight"):
                            layer.mlp.router.weight.requires_grad = False
                        if hasattr(layer.mlp.router, "bias"):
                            layer.mlp.router.bias.requires_grad = False
                    if hasattr(layer.mlp, "shared_experts"):
                        if (
                            hasattr(layer.mlp.shared_experts, "gate_weight")
                            and layer.mlp.shared_experts.gate_weight is not None
                        ):
                            layer.mlp.shared_experts.gate_weight.requires_grad = False
                        if (
                            hasattr(layer.mlp.shared_experts, "gate_bias")
                            and layer.mlp.shared_experts.gate_bias is not None
                        ):
                            layer.mlp.shared_experts.gate_bias.requires_grad = False
        return model


__all__ = [
    "AutoBridge",
    "LinearForLastLayer",
    "freeze_moe_router",
    "make_value_model",
]
