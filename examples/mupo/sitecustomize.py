"""Optional Qwen3.5 eager-kernel compatibility shim for the rjob smoke image.

Transformers 5.3 binds the optional causal-conv/FLA functions to every
``Qwen3_5GatedDeltaNet`` while the model is constructed.  The image's binary
kernels currently fault on the H200 actor-logprob path, so disable those
optional implementations *before* model construction.  Transformers then
binds its PyTorch fallbacks, while verl's Qwen3.5 forward handles packed
sequences by splitting them into individual examples.
"""

import os


if os.getenv("VERL_QWEN35_EAGER_KERNELS", "0") == "1":
    _patched = []
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as _qwen35

        for _name in (
            "causal_conv1d_fn",
            "causal_conv1d_update",
            "chunk_gated_delta_rule",
            "fused_recurrent_gated_delta_rule",
            "FusedRMSNormGated",
        ):
            if hasattr(_qwen35, _name):
                setattr(_qwen35, _name, None)
                _patched.append(f"qwen3_5.{_name}")

        # Keep the MoE variant on the same deterministic fallback path.  This
        # import is optional so dense-only images remain supported.
        try:
            from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as _qwen35_moe

            for _name in (
                "causal_conv1d_fn",
                "causal_conv1d_update",
                "chunk_gated_delta_rule",
                "fused_recurrent_gated_delta_rule",
                "FusedRMSNormGated",
            ):
                if hasattr(_qwen35_moe, _name):
                    setattr(_qwen35_moe, _name, None)
                    _patched.append(f"qwen3_5_moe.{_name}")
        except ImportError:
            pass

        print("VERL_QWEN35_EAGER_KERNELS active: " + ", ".join(_patched), flush=True)
    except Exception as _exc:
        # Make a requested compatibility shim failure explicit; silently
        # falling back to the faulty binary path wastes a full rjob allocation.
        print(f"VERL_QWEN35_EAGER_KERNELS failed: {_exc!r}", flush=True)
