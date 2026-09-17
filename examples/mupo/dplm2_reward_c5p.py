"""C5P reward adapter for the Swift-compatible DPLM2 reward.

C5P adds one confidence token (``<plddt_N>``) after each DPLM2 token.  The
underlying C5 scorer does not understand those tokens, so valid confidence
tokens are removed before delegating to :mod:`examples.mupo.dplm2_reward`.

Unlike the C5 adapter, a C5P sample is rejected when its complete C5P
structure is not well-formed.  This format gate is always active, even when
the pLDDT reward weight is zero.  In that case the final scalar reward and
all token-level rewards are exactly zero while the ordinary C5 diagnostic
components are retained for observability.

The pLDDT reward is optional and remains disabled when its configured weight is zero.
When enabled, it compares each confidence token with local lDDT-CA.
"""
from __future__ import annotations

import re
import os
import math
from typing import Any, Sequence

from examples.mupo import dplm2_reward as _c5


# Canonical C5P confidence tokens.  Values are integer confidence bins in
# [0, 100]; leading-zero spellings are rejected as malformed vocabulary.
PLDDT_RE = re.compile(r"<plddt_(?:0|[1-9][0-9]?|100)>")
PLDDT_ANY_RE = re.compile(r"<plddt_[^>]*>")
PLDDT_VALUE_RE = re.compile(r"<plddt_(0|[1-9][0-9]?|100)>")
_DPLM2_TOKEN_RE = re.compile(r"<dplm2_[0-9]{4}>")


def _text(value: Any) -> str:
    """Use the same message-to-text conversion as the C5 scorer."""
    return _c5._text(value)


def strip_plddt_tokens(value: Any) -> Any:
    """Remove valid C5P confidence tokens without changing other content."""
    if isinstance(value, str):
        return PLDDT_RE.sub("", value)
    if isinstance(value, list):
        cleaned = []
        for item in value:
            if isinstance(item, dict):
                copy = dict(item)
                copy["content"] = PLDDT_RE.sub("", str(copy.get("content", "")))
                cleaned.append(copy)
            else:
                cleaned.append(item)
        return cleaned
    return value


def _plddt_format_valid(value: Any) -> bool:
    """Return whether every pLDDT token forms a valid DPLM2/pLDDT pair.

    A valid pair has exactly one canonical pLDDT token after each DPLM2 token
    within a complete ``<protein_structure>`` block.  Confidence tokens
    outside complete blocks, malformed/out-of-range tags, duplicate tags, and
    missing tags all invalidate the sample.  The check is applied to every
    block, not only the final block consumed by the C5 scorer, so a malformed
    earlier rollout cannot be hidden by a later valid block.
    """
    text = _text(value)
    block_matches = list(_c5.STRUCT_RE.finditer(text))
    any_plddt = list(PLDDT_ANY_RE.finditer(text))

    # Catch truncated tags such as ``<plddt_98`` that have no closing ``>``.
    if text.count("<plddt_") != len(any_plddt):
        return False

    # C5P requires at least one confidence token.  This also rejects an
    # otherwise C5-looking response passed to the C5P reward by mistake.
    if not any_plddt or not block_matches:
        return False

    # Every confidence tag must be inside one complete structure block.
    for plddt_match in any_plddt:
        if not any(block.start() <= plddt_match.start() and plddt_match.end() <= block.end()
                   for block in block_matches):
            return False
        if PLDDT_RE.fullmatch(plddt_match.group(0)) is None:
            return False

    # Validate each complete block.  Blocks without DPLM2 tokens are not
    # useful C5P structures and are considered malformed when present.
    for block_match in block_matches:
        block = block_match.group(1)
        dplm2 = list(_DPLM2_TOKEN_RE.finditer(block))
        plddt = list(PLDDT_ANY_RE.finditer(block))
        if not dplm2 or len(plddt) != len(dplm2):
            return False

        # Between two consecutive DPLM2 tokens there must be exactly one
        # pLDDT token, and it must occur after the DPLM2 token.  This catches
        # pLDDT-only loops and duplicated confidence tags.
        for index, dplm2_match in enumerate(dplm2):
            end = dplm2[index + 1].start() if index + 1 < len(dplm2) else len(block)
            plddt_in_pair = [m for m in plddt if dplm2_match.end() <= m.start() < end]
            if len(plddt_in_pair) != 1:
                return False
            if PLDDT_RE.fullmatch(plddt_in_pair[0].group(0)) is None:
                return False

    return True


def _c5p_format_valid(value: Any) -> bool:
    """Validate the complete C5P envelope, independent of reward weights.

    The pLDDT pair checker validates the token-level protocol.  This wrapper
    additionally rejects unmatched protein-structure tags, which the C5
    regex would otherwise silently ignore when extracting complete blocks.
    """
    text = _text(value)
    blocks = list(_c5.STRUCT_RE.finditer(text))
    if not blocks:
        return False
    if text.count("<protein_structure>") != len(blocks):
        return False
    if text.count("</protein_structure>") != len(blocks):
        return False
    return _plddt_format_valid(value)


def plddt_format_valid(value: Any) -> bool:
    """Public alias for the pLDDT pair validator."""
    return _plddt_format_valid(value)


def c5p_format_valid(value: Any) -> bool:
    """Public validator for the strict C5P envelope."""
    return _c5p_format_valid(value)


def _count(value: Any) -> int:
    return len(PLDDT_RE.findall(_text(value)))


def _plddt_values(value: Any) -> list[int]:
    text = _text(value)
    blocks = _c5.STRUCT_RE.findall(text)
    block = blocks[-1] if blocks else ""
    return [int(match.group(1)) for match in PLDDT_VALUE_RE.finditer(block)]

def compute_plddt_token_rewards_batch(solution_str, ground_truth=None, extra_info=None):
    if ground_truth is None:
        ground_truth = [None] * len(solution_str)
    if extra_info is None:
        extra_info = [{} for _ in solution_str]
    if len(ground_truth) != len(solution_str) or len(extra_info) != len(solution_str):
        raise ValueError("pLDDT reward batch inputs must have equal lengths")
    valid_format = [_c5p_format_valid(value) for value in solution_str]
    clean_solutions = [strip_plddt_tokens(value) for value in solution_str]
    clean_targets = [strip_plddt_tokens(value) for value in ground_truth]
    local_scores = _c5.compute_local_lddt_ca_batch(clean_solutions, clean_targets, extra_info)
    outputs = []
    for value, is_valid, local in zip(solution_str, valid_format, local_scores):
        values = _plddt_values(value)
        if not is_valid or local is None or len(values) != len(local):
            outputs.append(None)
            continue
        rewards = [1.0 - abs(confidence / 100.0 - float(local_value))
                   for confidence, local_value in zip(values, local)
                   if math.isfinite(float(local_value))]
        outputs.append(rewards if len(rewards) == len(values) else None)
    return outputs

def compute_plddt_reward_batch(solution_str, ground_truth=None, lddt_ca=None, extra_info=None):
    del lddt_ca
    token_rewards = compute_plddt_token_rewards_batch(solution_str, ground_truth, extra_info)
    return [0.0 if not rewards else float(sum(rewards) / len(rewards)) for rewards in token_rewards]
def compute_plddt_reward(
    solution_str: Any,
    ground_truth: Any | None = None,
    lddt_ca: float | None = None,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """Scalar wrapper around :func:`compute_plddt_reward_batch`."""
    return compute_plddt_reward_batch(
        [solution_str], [ground_truth], [lddt_ca], [extra_info or {}]
    )[0]


def _plddt_weight() -> float:
    try:
        return float(os.environ.get("DPLM2_REWARD_WEIGHT_PLDDT", "0.0"))
    except (TypeError, ValueError):
        return 0.0


def compute_score_batch(data_source, solution_str, ground_truth, extra_info=None):
    """Compute C5 reward with a hard C5P pLDDT-format gate."""
    if len(solution_str) != len(ground_truth):
        raise ValueError(
            f"batched reward length mismatch: {len(solution_str)} completions vs "
            f"{len(ground_truth)} targets"
        )
    if extra_info is not None and len(extra_info) != len(solution_str):
        raise ValueError(
            f"batched reward length mismatch: {len(extra_info)} metadata rows vs "
            f"{len(solution_str)} completions"
        )

    plddt_counts = [_count(value) for value in solution_str]
    plddt_valid = [_plddt_format_valid(value) for value in solution_str]
    c5p_valid = [_c5p_format_valid(value) for value in solution_str]
    clean_solutions = [strip_plddt_tokens(value) for value in solution_str]
    clean_targets = [strip_plddt_tokens(value) for value in ground_truth]
    results = _c5.compute_score_batch(data_source, clean_solutions, clean_targets, extra_info)

    plddt_weight = _plddt_weight()
    plddt_token_rewards = (
        compute_plddt_token_rewards_batch(solution_str, ground_truth, extra_info)
        if plddt_weight != 0.0 else [None] * len(solution_str)
    )
    # A malformed C5P sample must not leak any pLDDT component either.
    # This gate is independent of DPLM2_REWARD_WEIGHT_PLDDT.
    plddt_rewards = [
        0.0 if (not valid or not rewards) else float(sum(rewards) / len(rewards))
        for valid, rewards in zip(c5p_valid, plddt_token_rewards)
    ]
    for result, count, plddt_ok, c5p_ok, plddt_reward, token_rewards in zip(
        results, plddt_counts, plddt_valid, c5p_valid, plddt_rewards, plddt_token_rewards
    ):
        c5_total = float(result.get("weighted_total", result.get("score", 0.0)))
        combined_total = c5_total + plddt_weight * float(plddt_reward)
        # The format gate is applied after all C5 components are computed, so
        # diagnostics remain available while the actual training reward is 0.
        result["score"] = float(combined_total if c5p_ok else 0.0)
        result["weighted_total"] = float(combined_total if c5p_ok else 0.0)
        result["plddt_reward"] = float(plddt_reward)
        result["reward_weight_plddt"] = float(plddt_weight)
        result["plddt_token_count"] = float(count)
        result["plddt_token_stripped"] = float(count > 0)
        raw_token_rewards = token_rewards if (c5p_ok and token_rewards is not None) else []
        result["plddt_token_rewards"] = [float(plddt_weight * value / len(raw_token_rewards)) for value in raw_token_rewards] if raw_token_rewards else []
        result["plddt_mae"] = float(0.0 if not raw_token_rewards else 1.0 - sum(raw_token_rewards) / len(raw_token_rewards))
        result["plddt_format_valid"] = float(plddt_ok)
        result["c5p_format_valid"] = float(c5p_ok)
        result["c5p_format_gate_applied"] = 1.0
    return results


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    return compute_score_batch(
        [data_source], [solution_str], [ground_truth], [extra_info or {}]
    )[0]


compute_score.compute_batch = compute_score_batch
