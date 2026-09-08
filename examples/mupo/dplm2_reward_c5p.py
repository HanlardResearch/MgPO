"""C5P adapter for the Swift-compatible DPLM2 reward.

C5P inserts one ``<plddt_N>`` confidence token into a generated structure
block.  DPLM2 structure decoders expect the original C5 stream, so remove
only those confidence tokens before token-accuracy/lDDT/TM-align scoring.
"""
from __future__ import annotations

import re
from typing import Any

from examples.mupo import dplm2_reward as _c5

PLDDT_RE = re.compile(r"<plddt_(?:100|[0-9]{1,2})>")


def strip_plddt_tokens(value: Any) -> Any:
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


def _count(value: Any) -> int:
    return len(PLDDT_RE.findall(_c5._text(value)))


def compute_score_batch(data_source, solution_str, ground_truth, extra_info=None):
    counts = [_count(value) for value in solution_str]
    clean_solutions = [strip_plddt_tokens(value) for value in solution_str]
    clean_targets = [strip_plddt_tokens(value) for value in ground_truth]
    results = _c5.compute_score_batch(data_source, clean_solutions, clean_targets, extra_info)
    for result, count in zip(results, counts):
        result["plddt_token_count"] = float(count)
        result["plddt_token_stripped"] = float(count > 0)
    return results


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    return compute_score_batch([data_source], [solution_str], [ground_truth], [extra_info or {}])[0]


compute_score.compute_batch = compute_score_batch
