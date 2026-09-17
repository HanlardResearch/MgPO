"""Text-only cleanup for persisted rollout artifacts.

This module must never be used for training tensors or reward computation.
"""
from __future__ import annotations

import re
from typing import Any


# vLLM can append the tokenizer's EOS (``<|endoftext|>``) repeatedly when
# ``skip_special_tokens=False`` is required to preserve the C5/C5P grammar.
# Remove only a terminal run, leaving all registered grammar tokens intact.
_TRAILING_ENDOF_TEXT = re.compile(r"(?:<\|endoftext\|>\s*)+$")


def clean_persisted_rollout_text(value: Any) -> Any:
    """Remove only trailing repeated endoftext markers from saved text.

    ``<protein_structure>``, ``<dplm2_####>``, ``<plddt_N>``, and
    ``<|im_end|>`` are deliberately untouched. Non-string values pass through
    unchanged so this helper is safe at the JSONL serialization boundary.
    """
    if not isinstance(value, str):
        return value
    return _TRAILING_ENDOF_TEXT.sub("", value)
