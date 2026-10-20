# Copyright (c) ModelScope Contributors. All rights reserved.
"""Reward-blind mutation helpers for MuPO.

This module intentionally has no torch/transformers dependency so the mutation
contract can be tested without constructing a trainer.  Built-in DPLM2
operators reuse the frozen evaluation implementations in ``eval_tts``.
"""

from __future__ import annotations

import importlib
import math
import os
import random
import re
import statistics
import sys
from dataclasses import dataclass
from typing import Callable, Container, Dict, List, Optional, Sequence, Tuple

import numpy as np


_STRUCTURE_RE = re.compile(r'<protein_structure>(.*?)</protein_structure>', re.S)
_TOKEN_RE = re.compile(r'<dplm2_([0-9]{4})>')
_RESIDUE_TOKEN_RE = re.compile(r'([A-Z])<dplm2_([0-9]{4})>')
_N_LFQ_BITS = 13
_C5_STRIDES = (4, 2, 1)
_UINT16_BIT_COUNTS = np.fromiter((value.bit_count() for value in range(1 << 16)), dtype=np.uint8)

# Public names accepted by the unified training-time mutation adapter.  The
# spelling is intentionally permissive because shell scripts in the wild use
# both the paper names and snake_case variants.
MUTATION_TYPES = (
    'standard_ga', 'seqQD', 'BatchCluster-QD', 'CAMP', 'QDPP', 'ISLE', 'AOPS', 'ELEX', 'MAPX',
)


def normalize_mut_type(value: Optional[str]) -> Optional[str]:
    """Return the canonical mutation strategy name used by the trainer."""
    if value is None:
        return None
    key = str(value).strip().lower().replace('-', '_')
    aliases = {
        'ga': 'standard_ga', 'standard': 'standard_ga', 'standard_ga': 'standard_ga',
        'sequential_qd': 'seqQD', 'seqqd': 'seqQD', 'seq_qd': 'seqQD',
        'batch_cluster_qd': 'BatchCluster-QD', 'batchcluster_qd': 'BatchCluster-QD',
        'batchclusterqd': 'BatchCluster-QD',
        'camp': 'CAMP', 'qdpp': 'QDPP', 'isle': 'ISLE', 'aops': 'AOPS',
        'elex': 'ELEX', 'mapx': 'MAPX',
    }
    if key not in aliases:
        raise ValueError(f'Unsupported mut-type {value!r}; expected one of {", ".join(MUTATION_TYPES)}')
    return aliases[key]


@dataclass(frozen=True)
class MutantCompletion:
    completion: str
    operator: str
    parent_index: int
    selection_reason: str = ''
    cluster_id: int = -1
    cluster_size: int = 0


@dataclass(frozen=True)
class QDSelectionResult:
    """Indices and diagnostics returned by a QD survivor selector.

    ``selected_indices`` index the concatenation ``parents + proposals``.
    Keeping the selector independent of trainer record types makes its
    quality/diversity contract cheap to test and deterministic on every rank.
    """

    selected_indices: tuple[int, ...]
    proposal_admissions: tuple[Optional[str], ...] = ()
    archive_paths: tuple[tuple[int, ...], ...] = ()
    quality_floor: float = -math.inf


@dataclass(frozen=True)
class MGPOSelectionResult:
    """Distance groups and representatives used by the MGPO objective.

    ``assignments`` covers the complete evaluated mutant pool.  Fields after
    ``group_weights`` follow ``selected_indices`` and therefore describe the
    24 representatives that enter the policy loss.
    """

    selected_indices: tuple[int, ...]
    assignments: tuple[int, ...]
    medoid_indices: tuple[int, ...]
    cluster_sizes: tuple[int, ...]
    cluster_means: tuple[float, ...]
    group_weights: tuple[float, ...]
    advantages: tuple[float, ...]
    pseudo_importance_ratios: tuple[float, ...]
    negative_offpolicy_weights: tuple[float, ...]
    reward_scale: float


@dataclass(frozen=True)
class _CanonicalParent:
    completion: str
    path: tuple[int, ...]
    sequence: str
    original_index: int


@dataclass(frozen=True)
class _PathCandidate:
    path: tuple[int, ...]
    operator: str
    parent_index: int


def compute_mupo_rl_advantages(
    rewards: Sequence[float],
    group_indices: Sequence[int],
    sample_types: Sequence[str],
    valid_mask: Optional[Sequence[bool]] = None,
    mupo_type: str = 'group1',
    scale_rewards: Optional[str] = 'group',
) -> List[float]:
    """Compute scalar GRPO advantages for mutation-aware groups.

    ``group1`` uses one population per anchor prompt; ``group2`` uses two
    populations per prompt (anchor and mutant).  This deliberately stays
    torch-free so the grouping contract can be unit-tested independently of a
    distributed trainer.  Invalid/padded rows receive zero and do not affect
    population statistics.
    """
    if mupo_type not in {'group1', 'group2'}:
        raise ValueError("mupo_type must be 'group1' or 'group2'")
    if len(rewards) != len(group_indices) or len(rewards) != len(sample_types):
        raise ValueError('rewards, group_indices and sample_types must have equal length')
    valid = list(valid_mask) if valid_mask is not None else [True] * len(rewards)
    if len(valid) != len(rewards):
        raise ValueError('valid_mask must have the same length as rewards')
    if scale_rewards not in {None, 'none', 'group', 'batch'}:
        raise ValueError("mutation RL supports scale_rewards=None/'none'/'group'/'batch'")
    keys = [(int(group), sample if mupo_type == 'group2' else 'all')
            for group, sample in zip(group_indices, sample_types)]
    members = {}
    for i, key in enumerate(keys):
        if valid[i] and math.isfinite(float(rewards[i])):
            members.setdefault(key, []).append(i)
    advantages = [0.0] * len(rewards)
    raw = [0.0] * len(rewards)
    for indices in members.values():
        mean = sum(float(rewards[i]) for i in indices) / len(indices)
        for i in indices:
            raw[i] = float(rewards[i]) - mean
    if scale_rewards == 'group':
        for indices in members.values():
            if len(indices) > 1:
                mean = sum(float(rewards[i]) for i in indices) / len(indices)
                variance = sum((float(rewards[i]) - mean) ** 2 for i in indices) / (len(indices) - 1)
                scale = math.sqrt(variance) + 1e-4
            else:
                scale = 1e-4
            for i in indices:
                advantages[i] = raw[i] / scale
    elif scale_rewards == 'batch':
        all_indices = [i for indices in members.values() for i in indices]
        if len(all_indices) > 1:
            mean = sum(float(rewards[i]) for i in all_indices) / len(all_indices)
            scale = math.sqrt(sum((float(rewards[i]) - mean) ** 2 for i in all_indices)
                              / (len(all_indices) - 1)) + 1e-4
        else:
            scale = 1e-4
        advantages = [raw[i] / scale if valid[i] else 0.0 for i in range(len(rewards))]
    else:
        advantages = raw
    return advantages


def final_dplm2_path(completion: str) -> List[int]:
    """Extract the final closed DPLM2 structure path from a completion."""
    blocks = _STRUCTURE_RE.findall(completion or '')
    if not blocks:
        return []
    return [int(value) for value in _TOKEN_RE.findall(blocks[-1])]


def _parse_canonical_structure_body(body: str) -> tuple[str, List[int]]:
    """Parse one canonical ``AA<dplm2_xxxx>`` structure body.

    Whitespace between residue-token pairs is tolerated, but any other text,
    missing residue, or unpaired token is rejected.  MuPO must never turn a
    token-only mutation into an SFT target.
    """
    residues: List[str] = []
    token_ids: List[int] = []
    cursor = 0
    for match in _RESIDUE_TOKEN_RE.finditer(body or ''):
        if (body or '')[cursor:match.start()].strip():
            raise ValueError('protein structure contains non-canonical residue/token text')
        residues.append(match.group(1))
        token_ids.append(int(match.group(2)))
        cursor = match.end()
    if (body or '')[cursor:].strip():
        raise ValueError('protein structure contains an unpaired residue or DPLM2 token')
    if not residues:
        raise ValueError('protein structure has no canonical residue/token pairs')
    return ''.join(residues), token_ids


def _format_canonical_structure(sequence: str, token_ids: Sequence[int]) -> str:
    if not sequence or len(sequence) != len(token_ids):
        raise ValueError('canonical structure requires one residue for every DPLM2 token')
    body = ''.join(f'{residue}<dplm2_{token:04d}>' for residue, token in zip(sequence, token_ids))
    return f'<protein_structure>{body}</protein_structure>'


def _strict_c5_parent(completion: str, original_index: int) -> _CanonicalParent:
    """Parse the canonical three-block C5 completion used by Swift."""
    matches = list(_STRUCTURE_RE.finditer(completion or ''))
    if (len(matches) != len(_C5_STRIDES)
            or completion.count('<protein_structure>') != len(_C5_STRIDES)
            or completion.count('</protein_structure>') != len(_C5_STRIDES)):
        raise ValueError('MuPO C5 mutation requires exactly three balanced structure blocks')
    sequence, path = _parse_canonical_structure_body(matches[-1].group(1))
    parent = _CanonicalParent(completion, tuple(path), sequence, original_index)
    _validate_compiled_c5(completion, path)
    return parent


def _recover_c5_from_final_block(completion: str, expected_sequence: Optional[str]) -> str:
    """Rebuild a canonical C5 trajectory from the latest trustworthy full block.

    Some text-only Qwen3.5 rollout paths can drop an early opening tag or emit
    a truncated refinement block at the end while an earlier, closed
    full-resolution block is complete.  MuPO may safely use the *latest closed
    block whose residues exactly equal the prompt sequence* as a parent: the
    amino-acid labels and every LFQ id remain explicit.  We never infer missing
    residues/tokens and never recover a token-only or prompt-misaligned block.
    """
    text = completion or ''
    if not expected_sequence:
        raise ValueError('C5 recovery requires the complete prompt amino-acid sequence')
    matches = list(_STRUCTURE_RE.finditer(text))
    if not matches:
        raise ValueError('recoverable MuPO C5 completion has no closed structure block')
    selected = None
    length_aligned_fallback = None
    saw_canonical_block = False
    for match in reversed(matches):
        try:
            sequence, path = _parse_canonical_structure_body(match.group(1))
        except ValueError:
            continue
        saw_canonical_block = True
        if sequence == expected_sequence and len(path) == len(expected_sequence):
            selected = (match, sequence, path)
            break
        # Residue letters in the C5 response are immutable formatting
        # scaffolding copied from the prompt, not an object of evolution.
        # Text-only rollout can corrupt a letter while still emitting a
        # complete full-resolution LFQ path. Preserve that path as a fallback
        # and restore its labels from the prompt ground truth.
        if len(path) == len(expected_sequence) and length_aligned_fallback is None:
            length_aligned_fallback = (match, expected_sequence, path)
    if selected is None:
        selected = length_aligned_fallback
    if selected is None:
        if saw_canonical_block:
            raise ValueError('recoverable C5 has no complete block matching the prompt sequence')
        raise ValueError('recoverable C5 has no canonical residue/token structure block')
    _, sequence, path = selected

    # Discard the malformed structural trajectory only.  Preserve reasoning
    # before the first structural token and suffix text after the final block.
    starts = [matches[0].start()]
    first_open = text.find('<protein_structure>')
    if first_open >= 0:
        starts.append(first_open)
    first_pair = _RESIDUE_TOKEN_RE.search(text)
    first_token = _TOKEN_RE.search(text)
    if first_pair:
        starts.append(first_pair.start())
    if first_token:
        starts.append(first_token.start())
    structural_start = min(starts)
    blocks = ''.join(
        _format_canonical_structure(sequence[::stride], path[::stride])
        for stride in _C5_STRIDES
    )
    # Keep a plain-text suffix only when it follows the final closed block and
    # contains no remnant of a truncated structural trajectory.  Otherwise the
    # entire malformed tail is discarded rather than silently mixing it into
    # the mutation target.
    suffix = text[matches[-1].end():]
    if ('<protein_structure>' in suffix or '</protein_structure>' in suffix
            or _TOKEN_RE.search(suffix)):
        suffix = ''
    recovered = text[:structural_start] + blocks + suffix
    _validate_compiled_c5(recovered, path)
    return recovered


def c5_completion_status(completion: str, expected_sequence: Optional[str] = None) -> str:
    """Return ``strict``, ``recovered`` or ``invalid`` for MuPO diagnostics."""
    try:
        _strict_c5_parent(completion, 0)
        return 'strict'
    except ValueError:
        try:
            _strict_c5_parent(_recover_c5_from_final_block(completion, expected_sequence), 0)
            return 'recovered'
        except ValueError:
            return 'invalid'


def _canonical_parent(completion: str, original_index: int,
                      expected_sequence: Optional[str] = None) -> _CanonicalParent:
    try:
        parent = _strict_c5_parent(completion, original_index)
    except ValueError:
        parent = _strict_c5_parent(
            _recover_c5_from_final_block(completion, expected_sequence), original_index)
    if expected_sequence and parent.sequence != expected_sequence:
        # A balanced trajectory can still contain corrupted residue labels.
        # Re-enter recovery to restore those labels without changing its
        # explicitly generated LFQ structure path.
        parent = _strict_c5_parent(
            _recover_c5_from_final_block(completion, expected_sequence), original_index)
    return parent


def canonicalize_c5_completion(completion: str, expected_sequence: str) -> tuple[str, List[int]]:
    """Return the prompt-aligned, exactly-three-block C5 completion.

    Swift's reference MuPO path trains on the canonical 1/4, 1/2 and
    full-resolution blocks.  A model can emit repeated refinement blocks or a
    truncated tail; those are generation artifacts, not additional training
    targets.  Recovery therefore selects the latest complete full-resolution
    block and rebuilds exactly three blocks before mutation or PPO training.
    """
    if not expected_sequence:
        raise ValueError('MGPO requires a nonempty prompt amino-acid sequence')
    parent = _canonical_parent(completion, 0, expected_sequence)
    return parent.completion, list(parent.path)


def _replace_structure_blocks(completion: str, replacements: dict[int, str]) -> str:
    matches = list(_STRUCTURE_RE.finditer(completion or ''))
    result = completion
    for index in sorted(replacements, key=lambda value: matches[value].start(), reverse=True):
        match = matches[index]
        result = result[:match.start()] + replacements[index] + result[match.end():]
    return result


def _validate_compiled_c5(completion: str, expected_path: Sequence[int]) -> None:
    matches = list(_STRUCTURE_RE.finditer(completion or ''))
    if (len(matches) != len(_C5_STRIDES)
            or completion.count('<protein_structure>') != len(_C5_STRIDES)
            or completion.count('</protein_structure>') != len(_C5_STRIDES)):
        raise ValueError('compiled MuPO completion must contain exactly three balanced C5 structure blocks')
    full_sequence, full_path = _parse_canonical_structure_body(matches[-1].group(1))
    if full_path != list(expected_path):
        raise ValueError('compiled MuPO completion does not contain the requested final path')
    for block_index, stride in ((0, 4), (1, 2)):
        sequence, path = _parse_canonical_structure_body(matches[block_index].group(1))
        if sequence != full_sequence[::stride] or path != full_path[::stride]:
            raise ValueError(f'compiled MuPO completion has an inconsistent 1/{stride} structure block')


def replace_final_dplm2_path(completion: str, token_ids: Sequence[int]) -> str:
    """Compile a full-resolution mutation into a canonical C5 completion.

    The compiled target is always exactly the three C5 blocks.  This is
    intentional: Swift's reference implementation does not train on a
    variable-length refinement trajectory.  Any extra model-emitted blocks
    must be removed before a mutant or repaired anchor enters the PPO batch.
    """
    matches = list(_STRUCTURE_RE.finditer(completion or ''))
    if (len(matches) != len(_C5_STRIDES)
            or completion.count('<protein_structure>') != len(_C5_STRIDES)
            or completion.count('</protein_structure>') != len(_C5_STRIDES)):
        raise ValueError('MuPO C5 mutation requires exactly three balanced structure blocks')
    if not token_ids:
        raise ValueError('mutant structure path is empty')
    if any(token < 0 or token >= 1 << _N_LFQ_BITS for token in token_ids):
        raise ValueError('DPLM2 LFQ token outside [0, 8191]')
    full_sequence, _ = _parse_canonical_structure_body(matches[-1].group(1))
    if len(full_sequence) != len(token_ids):
        raise ValueError(
            'mutant full-resolution path length does not match its source parent residue sequence')

    replacements = {
        0: _format_canonical_structure(full_sequence[::4], token_ids[::4]),
        1: _format_canonical_structure(full_sequence[::2], token_ids[::2]),
        2: _format_canonical_structure(full_sequence, token_ids),
    }
    result = _replace_structure_blocks(completion, replacements)
    _validate_compiled_c5(result, token_ids)
    return result


def _ensure_eval_tts_importable() -> None:
    try:
        import eval_tts  # noqa: F401
        return
    except ImportError:
        pass
    # Source-tree layout: <repo>/ms-swift/swift/rlhf_trainers/mupo.py.
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def _load_builtin_operators():
    _ensure_eval_tts_importable()
    from eval_tts.aggregate_lfq8_predictions import aggregate_group
    from eval_tts.crf_group_consensus_eval import reward_blind_crf
    return reward_blind_crf, aggregate_group


def _load_mutation_plugin(spec: str) -> Callable:
    if ':' not in spec:
        raise ValueError("mupo_mutation_plugin must use the form 'module.path:function_name'")
    module_name, function_name = spec.rsplit(':', 1)
    function = getattr(importlib.import_module(module_name), function_name)
    if not callable(function):
        raise TypeError(f'MuPO mutation plugin {spec!r} is not callable')
    return function


def _weighted_choice_index(rng: random.Random, weights: Sequence[float]) -> int:
    total = sum(weights)
    if total <= 0:
        return rng.randrange(len(weights))
    target = rng.random() * total
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if cumulative >= target:
            return index
    return len(weights) - 1


def _lfq_guided_one_bit_mutant(paths: Sequence[Sequence[int]], rng: random.Random) -> List[int]:
    """Apply the disagreement/bit-entropy mutation used by the eval search."""
    complete_paths = [list(path) for path in paths]
    if not complete_paths or len({len(path) for path in complete_paths}) != 1:
        raise ValueError('LFQ one-bit mutation requires nonempty equal-length paths')
    length = len(complete_paths[0])
    if length == 0:
        raise ValueError('LFQ one-bit mutation requires nonempty paths')

    # Choose a central parent without consulting rewards.
    centrality = []
    for left in complete_paths:
        distance = 0.0
        for right in complete_paths:
            if left is right:
                continue
            distance += sum((a ^ b).bit_count() for a, b in zip(left, right)) / (_N_LFQ_BITS * length)
        centrality.append(distance / max(len(complete_paths) - 1, 1))
    parent_index = min(range(len(complete_paths)), key=lambda i: (centrality[i], i))
    child = list(complete_paths[parent_index])

    position_weights = []
    bit_weights = []
    for position in range(length):
        values = [path[position] for path in complete_paths]
        mode_count = max(values.count(value) for value in set(values))
        position_weights.append(1.0 - mode_count / len(values) + 1e-3)
        entropies = []
        for bit in range(_N_LFQ_BITS):
            probability = sum((value >> bit) & 1 for value in values) / len(values)
            entropy = 0.0 if probability in (0.0, 1.0) else (
                -probability * math.log(probability) - (1.0 - probability) * math.log(1.0 - probability))
            entropies.append(entropy + 1e-3)
        bit_weights.append(entropies)

    position = _weighted_choice_index(rng, position_weights)
    bit = _weighted_choice_index(rng, bit_weights[position])
    child[position] ^= 1 << bit
    return child


def _random_binary_jump_mutant(path: Sequence[int], rng: random.Random) -> List[int]:
    """Randomly jump one 13-bit LFQ vector while preserving sequence length.

    Each DPLM2 token is represented by a 13-dimensional binary vector.  The
    caller chooses and records the source parent; this helper only chooses a
    residue position and bit uniformly, then flips that bit.
    """
    child = list(path)
    length = len(child)
    if length == 0:
        raise ValueError('random binary mutation requires a nonempty parent path')
    position = rng.randrange(length)
    bit = rng.randrange(_N_LFQ_BITS)
    child[position] ^= 1 << bit
    return child


def normalized_lfq_distance(left: Sequence[int], right: Sequence[int]) -> float:
    """Normalized Hamming distance between equal-length 13-bit LFQ paths."""
    if len(left) != len(right) or not left:
        raise ValueError('LFQ distance requires nonempty equal-length paths')
    return sum((a ^ b).bit_count() for a, b in zip(left, right)) / (_N_LFQ_BITS * len(left))


def normalized_lfq_distance_variable_length(left: Sequence[int], right: Sequence[int]) -> float:
    """Normalized LFQ distance that also supports length-changing mutants."""
    if not left or not right:
        raise ValueError('MGPO LFQ distance requires nonempty paths')
    common = sum((a ^ b).bit_count() for a, b in zip(left, right))
    length_gap = abs(len(left) - len(right)) * _N_LFQ_BITS
    return (common + length_gap) / (_N_LFQ_BITS * max(len(left), len(right)))


def path_novelty(path: Sequence[int], references: Sequence[Sequence[int]], *, k: int = 3,
                 exclude_one_equal: bool = False) -> float:
    """Mean distance to the k nearest compatible archive paths.

    A long-running archive can contain paths from older decoded outputs whose
    length differs from the current child (or an empty malformed path).  Such
    paths are not valid Hamming-distance references, so skip them rather than
    allowing one bad archive entry to abort the distributed update.
    """
    distances = []
    skipped_equal = False
    key = tuple(path)
    for reference in references:
        if not path or not reference or len(path) != len(reference):
            continue
        if exclude_one_equal and not skipped_equal and tuple(reference) == key:
            skipped_equal = True
            continue
        distances.append(normalized_lfq_distance(path, reference))
    if not distances:
        return 0.0
    distances.sort()
    return sum(distances[:min(k, len(distances))]) / min(k, len(distances))


def _add_qd_archive(path: Sequence[int], archive: List[tuple[int, ...]], *, margin: float,
                    max_size: int) -> bool:
    key = tuple(path)
    if key in archive:
        return False
    if archive and path_novelty(key, archive) < margin:
        return False
    archive.append(key)
    if len(archive) > max_size:
        crowded = min(
            range(len(archive)),
            key=lambda index: (path_novelty(archive[index], archive, exclude_one_equal=True), index),
        )
        archive.pop(crowded)
    return True


def select_sequential_qd_population(
    parent_paths: Sequence[Sequence[int]],
    parent_fitness: Sequence[float],
    proposal_paths: Sequence[Sequence[int]],
    proposal_fitness: Sequence[float],
    *,
    archive_paths: Optional[Sequence[Sequence[int]]] = None,
    quality_floor: Optional[float] = None,
    quality_slack: float = 0.03,
    novelty_margin: float = 0.002,
    archive_add_margin: float = 0.01,
    max_archive_size: int = 64,
) -> QDSelectionResult:
    """MuPOv3 local competition with a bounded historical novelty archive.

    Proposals are processed in their deterministic generation order.  Each
    child competes with its nearest current resident rather than the global
    worst.  A sole population best is protected.  A child is admitted either
    for better local fitness or for sufficient novelty while staying inside a
    best-relative quality band.
    """
    if not parent_paths or len(parent_paths) != len(parent_fitness):
        raise ValueError('sequential QD requires one fitness for every parent')
    if len(proposal_paths) != len(proposal_fitness):
        raise ValueError('sequential QD requires one fitness for every proposal')
    if quality_slack < 0 or novelty_margin < 0 or archive_add_margin < 0:
        raise ValueError('QD margins must be non-negative')
    if max_archive_size < len(parent_paths):
        raise ValueError('max_archive_size must fit the parent population')

    all_paths = [tuple(path) for path in parent_paths] + [tuple(path) for path in proposal_paths]
    all_fitness = [float(value) for value in parent_fitness] + [float(value) for value in proposal_fitness]
    expected_length = len(all_paths[0])
    if expected_length == 0 or any(len(path) != expected_length for path in all_paths):
        raise ValueError('sequential QD paths must be nonempty and equal length')

    archive = [tuple(path) for path in (archive_paths or parent_paths)]
    # Preserve first occurrence ordering while removing exact duplicates.
    archive = list(dict.fromkeys(archive))
    current = list(range(len(parent_paths)))
    admissions: List[Optional[str]] = []
    fixed_floor = min(float(value) for value in parent_fitness) if quality_floor is None else float(quality_floor)

    for offset in range(len(proposal_paths)):
        child_index = len(parent_paths) + offset
        child_path = all_paths[child_index]
        distances = sorted(
            ((normalized_lfq_distance(child_path, all_paths[index]), index) for index in current),
            key=lambda item: (item[0], item[1]),
        )
        replacement = distances[0][1]
        best = max(current, key=lambda index: (all_fitness[index], -index))
        if replacement == best and sum(all_fitness[index] == all_fitness[best] for index in current) == 1:
            if len(distances) > 1:
                replacement = distances[1][1]

        child_novelty = path_novelty(child_path, archive)
        incumbent_novelty = path_novelty(all_paths[replacement], archive, exclude_one_equal=True)
        current_best = max(all_fitness[index] for index in current)
        quality_accept = all_fitness[child_index] > all_fitness[replacement]
        novelty_accept = (
            child_novelty >= incumbent_novelty + novelty_margin
            and all_fitness[child_index] >= max(fixed_floor, current_best - quality_slack)
        )
        admission = None
        if child_path not in {all_paths[index] for index in current} and (quality_accept or novelty_accept):
            admission = 'quality' if quality_accept else 'novelty'
            current[current.index(replacement)] = child_index
        admissions.append(admission)
        # Rejected probes still document explored niches when they are not
        # trivial archive neighbours.
        _add_qd_archive(
            child_path, archive, margin=archive_add_margin, max_size=max_archive_size)

    return QDSelectionResult(
        selected_indices=tuple(current),
        proposal_admissions=tuple(admissions),
        archive_paths=tuple(archive),
        quality_floor=fixed_floor,
    )


def select_batch_cluster_qd_population(
    parent_paths: Sequence[Sequence[int]],
    parent_fitness: Sequence[float],
    medoid_paths: Sequence[Sequence[int]],
    medoid_fitness: Sequence[float],
    *,
    quality_slots: int = 6,
    quality_slack: float = 0.09,
    initial_mean: Optional[float] = None,
    initial_mean_slack: float = 0.02,
) -> QDSelectionResult:
    """MuPOv4 quality-plus-exploration survivor selection.

    The first slots are the highest-fitness unique members.  Remaining slots
    greedily maximize minimum distance to the selected set, subject to an
    annealed quality floor.  Returned indices address ``parents + medoids``.
    """
    if not parent_paths or len(parent_paths) != len(parent_fitness):
        raise ValueError('batch-cluster QD requires one fitness for every parent')
    if len(medoid_paths) != len(medoid_fitness):
        raise ValueError('batch-cluster QD requires one fitness for every medoid')
    population_size = len(parent_paths)
    if quality_slots < 1 or quality_slots > population_size:
        raise ValueError('quality_slots must be within the population size')
    if quality_slack < 0 or initial_mean_slack < 0:
        raise ValueError('quality slacks must be non-negative')

    paths = [tuple(path) for path in parent_paths] + [tuple(path) for path in medoid_paths]
    fitness = [float(value) for value in parent_fitness] + [float(value) for value in medoid_fitness]
    expected_length = len(paths[0])
    if expected_length == 0 or any(len(path) != expected_length for path in paths):
        raise ValueError('batch-cluster QD paths must be nonempty and equal length')

    order = sorted(range(len(paths)), key=lambda index: (-fitness[index], index))
    selected: List[int] = []
    selected_paths = set()
    for index in order:
        if paths[index] in selected_paths:
            continue
        selected.append(index)
        selected_paths.add(paths[index])
        if len(selected) == quality_slots:
            break
    if not selected:
        raise ValueError('batch-cluster QD received an empty candidate pool')

    # Diversity slots are filled from the top half (by fitness) of the still-unselected
    # candidates.  A rank-based gate (instead of the old absolute ``best - quality_slack``
    # floor) is scale-invariant, so the selection behaves identically whether the evolution
    # fitness is the full reward (~1.0) or a cheap lddt+token_acc surrogate (~0.15).
    while len(selected) < population_size:
        remaining = [
            index for index in range(len(paths))
            if index not in selected and paths[index] not in selected_paths
        ]
        if remaining:
            remaining.sort(key=lambda index: (-fitness[index], index))
            keep = max(1, len(remaining) // 2)  # top 50%, never empty
            eligible = remaining[:keep]
        else:
            eligible = []
        if eligible:
            choice = max(
                eligible,
                key=lambda index: (
                    min(normalized_lfq_distance(paths[index], paths[chosen]) for chosen in selected),
                    fitness[index],
                    -index,
                ),
            )
            selected_paths.add(paths[choice])
        else:
            # Only exact duplicates remain.  Keep shape stable for GRPO while
            # making duplicates the last-resort choice.
            remaining = [index for index in order if index not in selected]
            choice = remaining[0] if remaining else selected[len(selected) % len(selected)]
        selected.append(choice)

    return QDSelectionResult(selected_indices=tuple(selected), quality_floor=fitness[selected[0]])


def bit_density(path: Sequence[int]) -> float:
    if not path:
        return 0.0
    return sum(token.bit_count() / _N_LFQ_BITS for token in path) / len(path)


def _log_determinant(matrix: Sequence[Sequence[float]]) -> float:
    """Stable-enough pure-Python log determinant for tiny DPP kernels."""
    work = [list(map(float, row)) for row in matrix]
    total = 0.0
    for column in range(len(work)):
        pivot = max(range(column, len(work)), key=lambda row: abs(work[row][column]))
        value = abs(work[pivot][column])
        if value <= 1e-14:
            return -math.inf
        if pivot != column:
            work[column], work[pivot] = work[pivot], work[column]
        diagonal = work[column][column]
        total += math.log(abs(diagonal))
        for row in range(column + 1, len(work)):
            factor = work[row][column] / diagonal
            for inner in range(column + 1, len(work)):
                work[row][inner] -= factor * work[column][inner]
    return total


def greedy_dpp_indices(paths: Sequence[Sequence[int]], scores: Sequence[float], k: int,
                       *, force_best: bool = True) -> tuple[int, ...]:
    """Deterministic greedy MAP for a quality-weighted LFQ-space DPP."""
    if len(paths) != len(scores) or not paths or k < 1:
        raise ValueError('DPP selection requires aligned nonempty paths/scores and k >= 1')
    if len(paths) <= k:
        return tuple(range(len(paths)))
    distances = [
        normalized_lfq_distance(paths[left], paths[right])
        for left in range(len(paths)) for right in range(left + 1, len(paths))
    ]
    positive = sorted(value for value in distances if value > 1e-12)
    sigma = positive[len(positive) // 2] if positive else 1.0
    low, high = min(scores), max(scores)
    spread = max(float(high - low), 1e-8)
    quality = [math.exp(min(20.0, 2.0 * (float(score) - low) / spread)) for score in scores]
    kernel = []
    for left, left_path in enumerate(paths):
        row = []
        for right, right_path in enumerate(paths):
            distance = 0.0 if left == right else normalized_lfq_distance(left_path, right_path)
            similarity = math.exp(-0.5 * (distance / max(sigma, 1e-8)) ** 2)
            row.append(quality[left] * similarity * quality[right] + (1e-8 if left == right else 0.0))
        kernel.append(row)
    selected = [max(range(len(scores)), key=lambda index: (scores[index], -index))] if force_best else []
    candidates = [index for index in range(len(paths)) if index not in selected]
    while len(selected) < min(k, len(paths)):
        choice = max(
            candidates,
            key=lambda index: (
                _log_determinant([[kernel[row][column] for column in selected + [index]]
                                  for row in selected + [index]]),
                scores[index], -index,
            ),
        )
        selected.append(choice)
        candidates.remove(choice)
    return tuple(selected)


def select_qdpp_population(paths: Sequence[Sequence[int]], fitness: Sequence[float], population_size: int,
                           *, initial_mean: float, generation: int) -> QDSelectionResult:
    """Reward-aware DPP survivor selection with an annealed quality floor."""
    if len(paths) != len(fitness) or population_size < 1:
        raise ValueError('QDPP requires aligned paths/fitness and positive population size')
    best = max(fitness)
    slack = max(0.02, 0.10 - 0.01 * generation)
    floor = max(float(initial_mean) - 0.02, float(best) - slack)
    eligible = [index for index, value in enumerate(fitness) if value >= floor]
    if len(eligible) < population_size:
        eligible = list(range(len(paths)))
    local = greedy_dpp_indices(
        [paths[index] for index in eligible], [fitness[index] for index in eligible], population_size)
    return QDSelectionResult(
        selected_indices=tuple(eligible[index] for index in local), quality_floor=floor)


def select_isle_population(paths: Sequence[Sequence[int]], fitness: Sequence[float],
                           island_ids: Sequence[int], population_size: int) -> QDSelectionResult:
    """Keep island-local best plus its most distant viable specialist."""
    if not (len(paths) == len(fitness) == len(island_ids)):
        raise ValueError('ISLE requires aligned paths, fitness and island ids')
    selected: List[int] = []
    islands = sorted(set(island_ids))
    quota = max(1, population_size // max(len(islands), 1))
    for island in islands:
        members = [index for index, value in enumerate(island_ids) if value == island]
        if not members:
            continue
        best = max(members, key=lambda index: (fitness[index], -index))
        selected.append(best)
        while len([index for index in selected if island_ids[index] == island]) < quota:
            remaining = [index for index in members if index not in selected]
            if not remaining:
                break
            selected.append(max(
                remaining,
                key=lambda index: (normalized_lfq_distance(paths[index], paths[best]), fitness[index], -index),
            ))
    for index in sorted(range(len(paths)), key=lambda value: (-fitness[value], value)):
        if index not in selected:
            selected.append(index)
        if len(selected) == population_size:
            break
    return QDSelectionResult(selected_indices=tuple(selected[:population_size]))


def mgpo_rows_whose_old_log_prob_reaches_the_loss(is_mutant) -> np.ndarray:
    """Positions of the anchor rows: the only rows whose old log prob the MGPO loss reads.

    ``compute_policy_loss_mgpo`` weights a row by ``where(row_is_mutant, 1, anchor_topr)``, so a
    mutant row's old log prob never reaches the gradient.
    """
    flags = np.asarray(is_mutant, dtype=bool).reshape(-1)
    return np.flatnonzero(~flags)


def epsilon_lexicase_indices(cases: Sequence[Sequence[float]], k: int, seed: int) -> tuple[int, ...]:
    """Online epsilon-lexicase using only trainer-supplied, non-GT cases."""
    if not cases or not cases[0] or any(len(case) != len(cases[0]) for case in cases):
        raise ValueError('epsilon lexicase requires aligned nonempty cases')
    rng = random.Random(seed)
    available = set(range(len(cases[0])))
    selected: List[int] = []
    while available and len(selected) < k:
        survivors = sorted(available)
        order = list(range(len(cases)))
        rng.shuffle(order)
        for case_index in order:
            values = [float(cases[case_index][index]) for index in survivors]
            best = max(values)
            median = statistics.median(values)
            epsilon = max(1e-6, statistics.median(abs(value - median) for value in values))
            survivors = [index for index in survivors if cases[case_index][index] >= best - epsilon]
            if len(survivors) <= 1:
                break
        choice = rng.choice(survivors)
        selected.append(choice)
        available.remove(choice)
    return tuple(selected)


def mapx_cell(path: Sequence[int], initial_best: Sequence[int], initial_density: float) -> tuple[int, int]:
    # Real rollouts can occasionally contain a malformed/partially decoded
    # C5 response or a length-changing edit.  MAP-Elites must quarantine such
    # candidates in a deterministic overflow cell instead of aborting the
    # whole distributed update.
    if not path or not initial_best or len(path) != len(initial_best):
        return 3, 3
    distance = normalized_lfq_distance(path, initial_best)
    density_delta = bit_density(path) - initial_density
    distance_bin = sum(distance >= edge for edge in (0.005, 0.02, 0.06))
    density_bin = sum(density_delta >= edge for edge in (-0.015, 0.0, 0.015))
    return distance_bin, density_bin


# The disagreement profile depends only on the population, which is fixed while BatchCluster-QD
# draws a whole `candidate_pool_size` pool (and up to 16 re-seeded pools) from it.  Recomputing the
# L position weights and L x 13 bit entropies for every child repeated identical work ~64 times per
# pool; profiling put 76% of MGPO `mutation_build` time here, almost all of it interpreter overhead
# (tens of millions of generator steps) rather than arithmetic.  The cached profile is built by the
# very same expressions and the RNG is consumed in the same order, so the candidate stream is
# bit-identical - `tests/trainer/ppo/test_mgpo_mutation_search.py` compares it with the uncached
# implementation.  Only the population currently being mutated can be hit, hence the small bound.
_POPULATION_PROFILE_CACHE: dict = {}
_POPULATION_PROFILE_CACHE_LIMIT = 8


def _population_disagreement_profile(
        population: Sequence[Sequence[int]]) -> tuple[Tuple[float, ...], Tuple[Tuple[float, ...], ...]]:
    """Per-position disagreement weights and per-bit entropies for a fixed population.

    Tuples, because the result is shared between callers through the cache.
    """
    key = tuple(map(tuple, population))
    cached = _POPULATION_PROFILE_CACHE.get(key)
    if cached is not None:
        return cached
    position_weights = []
    bit_weights = []
    for position in range(len(population[0])):
        values = [member[position] for member in population]
        mode_count = max(values.count(value) for value in set(values))
        position_weights.append(1.0 - mode_count / len(values) + 1e-3)
        weights = []
        for bit in range(_N_LFQ_BITS):
            probability = sum((value >> bit) & 1 for value in values) / len(values)
            entropy = 0.0 if probability in (0.0, 1.0) else (
                -probability * math.log(probability) - (1.0 - probability) * math.log(1.0 - probability))
            weights.append(entropy + 1e-3)
        bit_weights.append(tuple(weights))
    profile = (tuple(position_weights), tuple(bit_weights))
    if len(_POPULATION_PROFILE_CACHE) >= _POPULATION_PROFILE_CACHE_LIMIT:
        _POPULATION_PROFILE_CACHE.clear()
    _POPULATION_PROFILE_CACHE[key] = profile
    return profile


def _population_guided_mutation(path: Sequence[int], population: Sequence[Sequence[int]],
                                rng: random.Random, extra_flips: int = 0) -> List[int]:
    """Mutate an arbitrary path at a population-disagreement location."""
    child = list(path)
    # An empty population used to fail inside max(); fail with the same ValueError type up front.
    if not child or not population or any(len(member) != len(child) for member in population):
        raise ValueError('population-guided mutation requires nonempty equal-length paths')
    position_weights, bit_weights = _population_disagreement_profile(population)
    position = _weighted_choice_index(rng, position_weights)
    bit = _weighted_choice_index(rng, bit_weights[position])
    child[position] ^= 1 << bit
    for _ in range(extra_flips):
        child[rng.randrange(len(child))] ^= 1 << rng.randrange(_N_LFQ_BITS)
    return child


def _mutation_centers(population: Sequence[Sequence[int]], count: int = 4) -> List[int]:
    """Separated high-disagreement residue centers used by CAMP/targeted AOPS."""
    if not population or not population[0]:
        return []
    length = len(population[0])
    profile = []
    for position in range(length):
        values = [path[position] for path in population]
        mode_count = max(values.count(value) for value in set(values))
        profile.append(1.0 - mode_count / len(values))
    order = sorted(range(length), key=lambda position: (-profile[position], position))
    centers: List[int] = []
    separation = max(1, length // 10)
    for position in order:
        if all(abs(position - previous) >= separation for previous in centers):
            centers.append(position)
        if len(centers) == min(count, length):
            break
    for position in order:
        if position not in centers:
            centers.append(position)
        if len(centers) == min(count, length):
            break
    return centers


def _targeted_mutation(population: Sequence[Sequence[int]], rng: random.Random, center: int,
                       *, broad: bool = False) -> List[int]:
    """Reward-blind local/broad mutation around a disagreement center."""
    if broad and len(population) > 1:
        child = _uniform_lfq_crossover(
            population[rng.randrange(len(population))], population[rng.randrange(len(population))], rng)
    else:
        child = list(population[rng.randrange(len(population))])
    radius = max(1, len(child) // (10 if broad else 32))
    positions = list(range(max(0, center - radius), min(len(child), center + radius + 1)))
    disagreement = []
    bit_weights = []
    for position in positions:
        values = [path[position] for path in population]
        mode_count = max(values.count(value) for value in set(values))
        disagreement.append(1.0 - mode_count / len(values) + 1e-3)
        local = []
        for bit in range(_N_LFQ_BITS):
            probability = sum((value >> bit) & 1 for value in values) / len(values)
            local.append(probability * (1.0 - probability) + 1e-3)
        bit_weights.append(local)
    flips = rng.randint(3, 5) if broad else rng.randint(1, 2)
    for _ in range(flips):
        local_index = _weighted_choice_index(rng, disagreement)
        child[positions[local_index]] ^= 1 << _weighted_choice_index(rng, bit_weights[local_index])
    return child


def _uniform_lfq_crossover(left: Sequence[int], right: Sequence[int], rng: random.Random) -> List[int]:
    if len(left) != len(right) or not left:
        raise ValueError('LFQ crossover requires nonempty equal-length paths')
    return [
        sum((((a >> bit) & 1) if rng.random() < 0.5 else ((b >> bit) & 1)) << bit
            for bit in range(_N_LFQ_BITS))
        for a, b in zip(left, right)
    ]


def _lfq_distance_matrix(paths: Sequence[Sequence[int]], *, allow_length_mismatch: bool = False) -> List[List[float]]:
    # BatchCluster-QD calls this for every prompt and generation.  The former
    # Python triple loop left all GPUs idle while evaluating millions of
    # 13-bit XORs.  Equal-length LFQ paths can be evaluated exactly with one
    # vectorized uint16 lookup; keep the scalar path for variable-length
    # algorithms.  The result and deterministic tie-breaking are unchanged.
    if paths and not allow_length_mismatch:
        length = len(paths[0])
        if length and all(len(path) == length for path in paths):
            values = np.asarray(paths)
            if values.ndim == 2 and values.min() >= 0 and values.max() < (1 << 16):
                values = values.astype(np.uint16, copy=False)
                xor_values = np.bitwise_xor(values[:, None, :], values[None, :, :])
                distances = _UINT16_BIT_COUNTS[xor_values].sum(axis=-1, dtype=np.uint64)
                return (distances / float(_N_LFQ_BITS * length)).tolist()
    matrix = [[0.0] * len(paths) for _ in paths]
    for left in range(len(paths)):
        for right in range(left + 1, len(paths)):
            distance_fn = (normalized_lfq_distance_variable_length
                           if allow_length_mismatch else normalized_lfq_distance)
            distance = distance_fn(paths[left], paths[right])
            matrix[left][right] = distance
            matrix[right][left] = distance
    return matrix


def kmedoids_farthest_first(paths: Sequence[Sequence[int]], parent_paths: Sequence[Sequence[int]],
                            k: int, refinements: int = 2) -> tuple[List[int], List[int]]:
    """Return actual-sample medoids and cluster assignments."""
    if k < 1 or k > len(paths):
        raise ValueError('k must be between one and the number of paths')
    if not parent_paths:
        raise ValueError('k-medoids requires at least one parent path')
    matrix = _lfq_distance_matrix(paths)
    medoids = [min(
        range(len(paths)),
        key=lambda index: (min(normalized_lfq_distance(paths[index], parent) for parent in parent_paths), index),
    )]
    while len(medoids) < k:
        choice = max(
            (index for index in range(len(paths)) if index not in medoids),
            key=lambda index: (min(matrix[index][medoid] for medoid in medoids), -index),
        )
        medoids.append(choice)

    assignments = [0] * len(paths)
    for _ in range(max(0, refinements)):
        assignments = [
            min(range(len(medoids)), key=lambda cluster: (matrix[index][medoids[cluster]], cluster))
            for index in range(len(paths))
        ]
        updated = []
        for cluster, old_medoid in enumerate(medoids):
            members = [index for index, assignment in enumerate(assignments) if assignment == cluster]
            if not members:
                updated.append(old_medoid)
                continue
            updated.append(min(
                members,
                key=lambda candidate: (sum(matrix[candidate][other] for other in members), candidate),
            ))
        medoids = updated
    assignments = [
        min(range(len(medoids)), key=lambda cluster: (matrix[index][medoids[cluster]], cluster))
        for index in range(len(paths))
    ]
    return medoids, assignments


def _balanced_kmedoids(paths: Sequence[Sequence[int]], k: int, min_cluster_size: int,
                       refinements: int = 4, *, allow_length_mismatch: bool = False
                       ) -> tuple[List[int], List[int], List[List[float]]]:
    """Deterministic k-medoids with a hard lower bound on cluster occupancy."""
    if k < 1 or len(paths) < k * min_cluster_size:
        raise ValueError('balanced k-medoids requires at least k * min_cluster_size paths')
    matrix = _lfq_distance_matrix(paths, allow_length_mismatch=allow_length_mismatch)
    medoids = [min(range(len(paths)), key=lambda index: (sum(matrix[index]), index))]
    while len(medoids) < k:
        medoids.append(max(
            (index for index in range(len(paths)) if index not in medoids),
            key=lambda index: (min(matrix[index][medoid] for medoid in medoids), -index),
        ))

    def assign_and_rebalance(current_medoids: Sequence[int]) -> List[int]:
        assigned = [
            min(range(k), key=lambda group: (matrix[index][current_medoids[group]], group))
            for index in range(len(paths))
        ]
        sizes = [assigned.count(group) for group in range(k)]
        while min(sizes) < min_cluster_size:
            receiver = min(
                (group for group in range(k) if sizes[group] < min_cluster_size),
                key=lambda group: (sizes[group], group),
            )
            candidates = []
            for index, donor in enumerate(assigned):
                if sizes[donor] <= min_cluster_size or index == current_medoids[donor]:
                    continue
                penalty = matrix[index][current_medoids[receiver]] - matrix[index][current_medoids[donor]]
                candidates.append((penalty, index, donor))
            if not candidates:
                raise ValueError('unable to satisfy the MGPO minimum cluster size')
            _, index, donor = min(candidates)
            assigned[index] = receiver
            sizes[donor] -= 1
            sizes[receiver] += 1
        return assigned

    assignments = assign_and_rebalance(medoids)
    for _ in range(max(0, refinements)):
        updated = []
        for group in range(k):
            members = [index for index, assignment in enumerate(assignments) if assignment == group]
            updated.append(min(
                members,
                key=lambda candidate: (sum(matrix[candidate][other] for other in members), candidate),
            ))
        if updated == medoids:
            break
        medoids = updated
        assignments = assign_and_rebalance(medoids)
    return medoids, assignments, matrix


def _mgpo_cluster_representatives(members: Sequence[int], medoid: int, rewards: Sequence[float],
                                  matrix: Sequence[Sequence[float]], count: int) -> List[int]:
    """Select reward-quartile representatives with coverage and diversity."""
    if len(members) < count or count % 4:
        raise ValueError('MGPO representative count must be a multiple of four and fit the cluster')
    ordered = sorted(members, key=lambda index: (float(rewards[index]), index))
    strata = {index: min(3, rank * 4 // len(ordered)) for rank, index in enumerate(ordered)}
    quota = count // 4
    elite = max(members, key=lambda index: (float(rewards[index]), -index))
    selected = []
    for seed in (medoid, elite):
        if seed not in selected:
            selected.append(seed)
    counts = [sum(strata[index] == group for index in selected) for group in range(4)]
    reward_min = min(float(rewards[index]) for index in members)
    reward_max = max(float(rewards[index]) for index in members)
    reward_span = max(reward_max - reward_min, 1e-12)
    cover = [min(matrix[member][chosen] for chosen in selected) for member in members]
    while len(selected) < count:
        candidates = [
            index for index in members
            if index not in selected and counts[strata[index]] < quota
            and all(matrix[index][chosen] > 0 for chosen in selected)
        ]
        if not candidates:
            raise ValueError(
                'MGPO reward strata could not fill the requested representatives with unique structures')

        def score(index: int) -> tuple[float, float, float, int]:
            coverage_gain = sum(
                current - min(current, matrix[member][index])
                for member, current in zip(members, cover)
            ) / len(members)
            diversity = min(matrix[index][chosen] for chosen in selected)
            quality = (float(rewards[index]) - reward_min) / reward_span
            return 0.55 * coverage_gain + 0.30 * diversity + 0.15 * quality, coverage_gain, diversity, -index

        choice = max(candidates, key=score)
        selected.append(choice)
        counts[strata[choice]] += 1
        cover = [min(current, matrix[member][choice]) for member, current in zip(members, cover)]
    return selected


def select_mgpo_mutant_groups(
    paths: Sequence[Sequence[int]],
    rewards: Sequence[float],
    root_parent_indices: Sequence[int],
    anchor_paths: Sequence[Sequence[int]],
    anchor_rewards: Sequence[float],
    *,
    num_groups: int = 3,
    samples_per_group: int = 8,
    group_weight_floor: float = 0.2,
    median_pseudo_ratio: float = 0.5,
    epsilon: float = 1e-4,
) -> MGPOSelectionResult:
    """Compress 56 evaluated mutants into the 24 samples used by MGPO."""
    size = len(paths)
    if not (size == len(rewards) == len(root_parent_indices)):
        raise ValueError('MGPO paths, rewards and root-parent indices must have equal length')
    if len(anchor_paths) != len(anchor_rewards) or not anchor_paths:
        raise ValueError('MGPO requires matching nonempty anchor paths and rewards')
    if not 0 <= group_weight_floor < 1:
        raise ValueError('MGPO group_weight_floor must be in [0, 1)')
    if not 0 < median_pseudo_ratio <= 1:
        raise ValueError('MGPO median_pseudo_ratio must be in (0, 1]')
    if any(not path for path in paths) or any(not path for path in anchor_paths):
        raise ValueError('MGPO paths must be nonempty')
    if any(not math.isfinite(float(reward)) for reward in list(rewards) + list(anchor_rewards)):
        raise ValueError('MGPO rewards must be finite')

    medoids, assignments, matrix = _balanced_kmedoids(
        paths, num_groups, samples_per_group, allow_length_mismatch=True)
    members_by_group = [
        [index for index, assignment in enumerate(assignments) if assignment == group]
        for group in range(num_groups)
    ]
    cluster_means = [
        sum(float(rewards[index]) for index in members) / len(members)
        for members in members_by_group
    ]
    selected = []
    for group, members in enumerate(members_by_group):
        selected.extend(_mgpo_cluster_representatives(
            members, medoids[group], rewards, matrix, samples_per_group))

    mutant_mean = sum(float(value) for value in rewards) / max(size, 1)
    reward_scale = (math.sqrt(sum((float(value) - mutant_mean) ** 2 for value in rewards) / (size - 1))
                    if size > 1 else 0.0) + epsilon
    advantages = [
        (float(rewards[index]) - cluster_means[assignments[index]]) / reward_scale
        for index in selected
    ]

    anchor_mean = sum(float(value) for value in anchor_rewards) / len(anchor_rewards)
    means = [anchor_mean] + cluster_means
    mean_of_means = sum(means) / len(means)
    temperature = math.sqrt(sum((value - mean_of_means) ** 2 for value in means) / len(means))
    if temperature <= epsilon:
        softmax = [1.0 / len(means)] * len(means)
    else:
        logits = [(value - max(means)) / temperature for value in means]
        exponentials = [math.exp(value) for value in logits]
        denominator = sum(exponentials)
        softmax = [value / denominator for value in exponentials]
    group_weights = [
        group_weight_floor + (1.0 - group_weight_floor) * len(means) * probability
        for probability in softmax
    ]

    distances = []
    for index, path in enumerate(paths):
        root = int(root_parent_indices[index])
        if root < 0 or root >= len(anchor_paths):
            root = min(
                range(len(anchor_paths)),
                key=lambda anchor: (normalized_lfq_distance_variable_length(path, anchor_paths[anchor]), anchor),
            )
        root_distance = normalized_lfq_distance_variable_length(path, anchor_paths[root])
        nearest_distance = min(normalized_lfq_distance_variable_length(path, anchor)
                               for anchor in anchor_paths)
        distances.append(0.75 * root_distance + 0.25 * nearest_distance)
    positive_distances = sorted(value for value in distances if value > 0)
    median_distance = statistics.median(positive_distances) if positive_distances else 0.0
    kappa = (-math.log(median_pseudo_ratio) / median_distance) if median_distance > 0 else 0.0
    pseudo_ratios = [math.exp(-kappa * distances[index]) for index in selected]
    negative_weights = [ratio ** 3 * math.exp(2.0 * (1.0 - ratio)) for ratio in pseudo_ratios]

    return MGPOSelectionResult(
        selected_indices=tuple(selected),
        assignments=tuple(assignments),
        medoid_indices=tuple(medoids),
        cluster_sizes=tuple(len(members) for members in members_by_group),
        cluster_means=tuple(cluster_means),
        group_weights=tuple(group_weights),
        advantages=tuple(advantages),
        pseudo_importance_ratios=tuple(pseudo_ratios),
        negative_offpolicy_weights=tuple(negative_weights),
        reward_scale=reward_scale,
    )


def _nearest_parent_index(path: Sequence[int], parents: Sequence[_CanonicalParent]) -> int:
    same_length = [parent for parent in parents if len(parent.path) == len(path)]
    if not same_length:
        raise ValueError('mutation path has no same-length canonical source parent')

    def distance(parent: _CanonicalParent) -> tuple[int, int]:
        bit_distance = sum((left ^ right).bit_count() for left, right in zip(path, parent.path))
        return bit_distance, parent.original_index

    return min(same_length, key=distance).original_index


def _built_in_candidates(parents: Sequence[_CanonicalParent], operator: str, max_mutants: int, seed: int,
                         transition_smoothing: float, transition_weight: float,
                         require_novel: bool, mut_type: Optional[str] = None,
                         aops_arms: Optional[Sequence[str]] = None) -> List[_PathCandidate]:
    paths = [list(parent.path) for parent in parents]
    if not paths or any(not path for path in paths):
        return []

    candidates: List[_PathCandidate] = []
    strategy = normalize_mut_type(mut_type) if mut_type else None
    # The nine-method adapter shares the same safe C5 compiler and reward-blind
    # primitives.  These schedules are deliberately deterministic and cheap;
    # survivor selection in the trainer supplies the quality/archive pressure.
    if strategy:
        rng = random.Random(seed)
        population = [list(parent.path) for parent in parents]
        camp_centers = _mutation_centers(population) if strategy == 'CAMP' else []
        for index in range(max_mutants):
            if strategy == 'standard_ga':
                child = _random_binary_jump_mutant(population[index % len(population)], rng)
                label = 'standard_ga_binary_jump'
            elif strategy == 'seqQD':
                child = _population_guided_mutation(
                    population[index % len(population)], population, rng, extra_flips=index % 2
                )
                label = 'seqqd_sequential_proposal'
            elif strategy == 'BatchCluster-QD':
                base = population[index % len(population)]
                if len(population) > 1:
                    mate = population[(index + 1) % len(population)]
                    base = _uniform_lfq_crossover(base, mate, rng)
                child = _population_guided_mutation(
                    base, population, rng, extra_flips=1 + index % 3
                )
                label = 'batchcluster_qd_proposal'
            elif strategy == 'CAMP':
                broad = bool(index % 2)
                center = camp_centers[(index // 2) % len(camp_centers)]
                child = _targeted_mutation(population, rng, center, broad=broad)
                label = f'camp_{"broad" if broad else "local"}_c{center}'
            elif strategy == 'QDPP':
                base = population[rng.randrange(len(population))]
                child = _population_guided_mutation(base, population, rng, extra_flips=1 + index % 3)
                label = 'qdpp_dpp_proposal'
            elif strategy == 'ISLE':
                island = index % max(1, min(4, len(population)))
                base = population[island]
                mate = population[(island + 1) % len(population)]
                child = _uniform_lfq_crossover(base, mate, rng)
                child = _population_guided_mutation(child, population, rng, extra_flips=index % 2)
                label = f'isle_{island}'
            elif strategy == 'AOPS':
                arm = ((aops_arms[index % len(aops_arms)] if aops_arms else None)
                       or ('crossover', 'lfq', 'crf', 'wide', 'targeted')[index % 5])
                if arm == 'crossover' and len(population) > 1:
                    child = _uniform_lfq_crossover(population[0], population[index % len(population)], rng)
                    # Crossover can reproduce an existing parent when loci
                    # agree.  Always add one LFQ bit mutation so an expensive
                    # reward slot is never spent on an anchor clone.
                    child = _population_guided_mutation(child, population, rng)
                elif arm == 'crf':
                    child = _population_guided_mutation(population[0], population, rng, extra_flips=1)
                elif arm == 'targeted':
                    child = _targeted_mutation(
                        population, rng, rng.choice(_mutation_centers(population)), broad=bool(index % 2))
                else:
                    child = _population_guided_mutation(population[index % len(population)], population, rng,
                                                        extra_flips=2 if arm == 'wide' else 0)
                label = f'aops_{arm}'
            elif strategy == 'ELEX':
                child = _population_guided_mutation(population[index % len(population)], population, rng,
                                                    extra_flips=2 + index % 2)
                label = 'elex_lexicase_case'
            else:  # MAPX
                child = _population_guided_mutation(population[index % len(population)], population, rng,
                                                    extra_flips=1 + (index // max(len(population), 1)) % 3)
                label = 'mapx_archive_exploration'
            parent_index = _nearest_parent_index(child, parents)
            candidates.append(_PathCandidate(tuple(child), label, parent_index))
        return candidates
    reward_blind_crf, aggregate_group = _load_builtin_operators()
    valid_operators = {'crf', 'lfq', 'crf_lfq', 'evolution', 'all', 'crf_lfq_random'}
    if operator not in valid_operators:
        raise ValueError(f'Unknown MuPO mutation operator: {operator!r}')

    use_crf = operator in {'crf', 'crf_lfq', 'evolution', 'all', 'crf_lfq_random'}
    use_lfq = operator in {'lfq', 'crf_lfq', 'evolution', 'all', 'crf_lfq_random'}
    use_random = operator in {'evolution', 'all', 'crf_lfq_random'}

    if use_crf:
        target_length = max(len(path) for path in paths)
        crf_path, _, _, _, _ = reward_blind_crf(
            [tuple(path) for path in paths],
            target_length=target_length,
            tau=transition_smoothing,
            transition_weight=transition_weight,
            require_novel=True,
        )
        crf_path = list(crf_path)
        candidates.append(_PathCandidate(tuple(crf_path), 'crf', _nearest_parent_index(crf_path, parents)))

    if use_lfq:
        result = aggregate_group([list(path) for path in paths])
        lfq_path = list(result['prediction'])
        medoid_index = result.get('medoid_index')
        if isinstance(medoid_index, int) and 0 <= medoid_index < len(parents):
            parent_index = parents[medoid_index].original_index
        else:
            parent_index = _nearest_parent_index(lfq_path, parents)
        candidates.append(_PathCandidate(tuple(lfq_path), 'lfq_frechet', parent_index))

    if use_random:
        rng = random.Random(seed)
        # Evolution reserves two slots for CRF/LFQ, then samples N-2 distinct
        # source parents without replacement for random one-bit mutations.
        # ``max_mutants`` remains a hard cap for explicit smaller ablations.
        remaining_capacity = max(0, max_mutants - len(candidates))
        random_count = min(max(0, len(parents) - 2), remaining_capacity)
        selected_parents = rng.sample(list(parents), random_count)
        forbidden_paths = {parent.path for parent in parents} if require_novel else set()
        forbidden_paths.update(candidate.path for candidate in candidates)
        for parent in selected_parents:
            # Retry the bit flip for this same recorded parent if it collides
            # with an anchor or an already-built proposal.
            for _ in range(max(32, len(parent.path) * 2)):
                candidate_path = tuple(_random_binary_jump_mutant(parent.path, rng))
                if candidate_path in forbidden_paths:
                    continue
                candidates.append(_PathCandidate(candidate_path, 'random_binary_jump', parent.original_index))
                forbidden_paths.add(candidate_path)
                break
    return candidates[:max_mutants]


def _batch_candidate_paths(parents: Sequence[_CanonicalParent], operator: str, candidate_pool_size: int,
                           seed: int, transition_smoothing: float, transition_weight: float,
                           require_novel: bool, mut_type: Optional[str] = None,
                           aops_arms: Optional[Sequence[str]] = None) -> List[_PathCandidate]:
    """Generate a large reward-blind token-path pool for MuPOv4."""
    if candidate_pool_size < 1:
        return []
    population = [list(parent.path) for parent in parents]
    if not population or len({len(path) for path in population}) != 1:
        return []
    initial = _built_in_candidates(
        parents, operator, min(candidate_pool_size, max(len(parents), 2)), seed,
        transition_smoothing, transition_weight, require_novel, mut_type=mut_type,
        aops_arms=aops_arms)
    candidates: List[_PathCandidate] = []
    # Exact anchor copies consume a cluster/reward slot without adding either
    # exploration or a new training target, so MuPOv4 always excludes them.
    forbidden = {parent.path for parent in parents}
    seen = set(forbidden)

    def add(path: Sequence[int], source: str) -> bool:
        key = tuple(path)
        if not key or key in seen:
            return False
        seen.add(key)
        candidates.append(_PathCandidate(key, source, _nearest_parent_index(key, parents)))
        return True

    for candidate in initial:
        add(candidate.path, candidate.operator)

    rng = random.Random(seed)
    consensus_bases = [list(candidate.path) for candidate in initial[:2]]
    attempts = 0
    max_attempts = max(candidate_pool_size * 64, 256)
    while len(candidates) < candidate_pool_size and attempts < max_attempts:
        attempts += 1
        # Periodic wider jumps keep a collapsed parent group capable of
        # populating remote niches.  Repeated collisions also increase radius.
        extra_flips = (3 if attempts % 8 == 0 else 0) + min(2, attempts // max(candidate_pool_size, 1))
        draw = rng.random()
        if draw < 0.50 and len(population) > 1:
            left, right = rng.sample(population, 2)
            base = _uniform_lfq_crossover(left, right, rng)
            child = _population_guided_mutation(base, population, rng, extra_flips)
            source = 'crossover_lfq'
        elif draw < 0.80:
            base = population[rng.randrange(len(population))]
            child = _population_guided_mutation(base, population, rng, extra_flips)
            source = 'lfq_mutation'
        elif consensus_bases:
            base = consensus_bases[rng.randrange(len(consensus_bases))]
            child = _population_guided_mutation(base, population, rng, extra_flips)
            source = 'consensus_lfq'
        else:
            base = population[rng.randrange(len(population))]
            child = list(base)
            for _ in range(1 + extra_flips):
                child[rng.randrange(len(child))] ^= 1 << rng.randrange(_N_LFQ_BITS)
            source = 'random_binary_jump'
        add(child, source)

    # Deterministic one-bit enumeration is a guaranteed fallback for very
    # short or highly duplicated paths; it avoids changing the reward budget.
    if len(candidates) < candidate_pool_size:
        for parent in parents:
            for position in range(len(parent.path)):
                for bit in range(_N_LFQ_BITS):
                    child = list(parent.path)
                    child[position] ^= 1 << bit
                    add(child, 'enumerated_binary_jump')
                    if len(candidates) >= candidate_pool_size:
                        return candidates
    return candidates


def _canonical_parents(completions: Sequence[str],
                       expected_sequence: Optional[str] = None) -> List[_CanonicalParent]:
    parents = []
    for index, completion in enumerate(completions):
        try:
            parents.append(_canonical_parent(completion, index, expected_sequence))
        except ValueError:
            continue
    if not parents:
        return []

    # A rollout group must describe one amino-acid sequence.  If a malformed
    # completion invents a different sequence, keep the largest deterministic
    # canonical subset rather than compiling a cross-sequence pseudo target.
    by_sequence: dict[str, List[_CanonicalParent]] = {}
    for parent in parents:
        by_sequence.setdefault(parent.sequence, []).append(parent)
    return min(by_sequence.values(), key=lambda group: (-len(group), group[0].original_index))


def build_mutant_completions(completions: Sequence[str], *, operator: str = 'crf', max_mutants: int = 1,
                             require_novel: bool = True, seed: int = 0, transition_smoothing: float = 0.2,
                             transition_weight: float = 1.0,
                             mutation_plugin: Optional[str] = None,
                             mut_type: Optional[str] = None,
                             expected_sequence: Optional[str] = None,
                             aops_arms: Optional[Sequence[str]] = None) -> List[MutantCompletion]:
    """Build deterministic, reward-blind mutant completions for one anchor group.

    A custom plugin receives keyword arguments ``completions``, ``max_mutants``
    and ``seed`` and must return one completion string or a sequence of strings.
    The plugin must be deterministic across distributed ranks.
    """
    if max_mutants < 1:
        return []
    if not completions or any(not isinstance(completion, str) for completion in completions):
        return []

    parents = _canonical_parents(completions, expected_sequence)
    if not parents:
        return []
    parents_by_index = {parent.original_index: parent for parent in parents}
    original_paths = {parent.path for parent in parents}
    results: List[MutantCompletion] = []
    seen_completions = set(completions)

    if mutation_plugin:
        plugin = _load_mutation_plugin(mutation_plugin)
        output = plugin(completions=list(completions), max_mutants=max_mutants, seed=seed)
        plugin_completions = [output] if isinstance(output, str) else list(output or [])
        raw_candidates = []
        for completion in plugin_completions:
            path = final_dplm2_path(completion) if isinstance(completion, str) else []
            if not path:
                continue
            try:
                parent_index = _nearest_parent_index(path, parents)
                _validate_compiled_c5(completion, path)
            except ValueError:
                continue
            raw_candidates.append((completion, f'plugin:{mutation_plugin}', parent_index))
    else:
        candidates = _built_in_candidates(
            parents,
            operator,
            max_mutants,
            seed,
            transition_smoothing,
            transition_weight,
            require_novel,
            mut_type=mut_type,
            aops_arms=aops_arms,
        )
        raw_candidates = []
        for candidate in candidates:
            if require_novel and candidate.path in original_paths:
                continue
            parent = parents_by_index[candidate.parent_index]
            try:
                completion = replace_final_dplm2_path(parent.completion, candidate.path)
            except ValueError:
                continue
            raw_candidates.append((completion, candidate.operator, candidate.parent_index))

    for completion, source, parent_index in raw_candidates:
        if not isinstance(completion, str) or completion in seen_completions:
            continue
        path = final_dplm2_path(completion)
        if not path or (require_novel and tuple(path) in original_paths):
            continue
        try:
            _validate_compiled_c5(completion, path)
        except ValueError:
            continue
        seen_completions.add(completion)
        results.append(MutantCompletion(completion=completion, operator=source, parent_index=parent_index))
        if len(results) >= max_mutants:
            break
    # Consensus operators can legitimately collapse onto a current parent or
    # onto each other in later generations.  Keep the configured reward budget
    # exact with deterministic one-bit children, instead of silently scoring
    # fewer proposals and making strategy comparisons unequal.
    if not mutation_plugin and not require_novel and len(results) < max_mutants:
        for parent in parents:
            for position in range(len(parent.path)):
                for bit in range(_N_LFQ_BITS):
                    path = list(parent.path)
                    path[position] ^= 1 << bit
                    try:
                        completion = replace_final_dplm2_path(parent.completion, path)
                    except ValueError:
                        continue
                    if completion in seen_completions:
                        continue
                    seen_completions.add(completion)
                    results.append(MutantCompletion(
                        completion=completion,
                        operator='enumerated_binary_jump',
                        parent_index=parent.original_index,
                    ))
                    if len(results) >= max_mutants:
                        return results
    return results


def build_batch_cluster_mutant_completions(
    completions: Sequence[str],
    *,
    operator: str = 'evolution',
    max_mutants: int = 8,
    candidate_pool_size: int = 64,
    require_novel: bool = True,
    seed: int = 0,
    transition_smoothing: float = 0.2,
    transition_weight: float = 1.0,
    mutation_plugin: Optional[str] = None,
    mut_type: Optional[str] = None,
    expected_sequence: Optional[str] = None,
    aops_arms: Optional[Sequence[str]] = None,
    parent_fitness: Optional[Sequence[float]] = None,
) -> List[MutantCompletion]:
    """MuPOv4: generate many paths, cluster, and return only real medoids.

    Candidate generation and clustering never inspect reward.  Consequently
    only ``max_mutants`` medoids enter the expensive reward functions.  A
    custom mutation plugin remains supported, although it must emit enough
    unique candidates to realize all requested clusters.
    """
    if max_mutants < 1 or candidate_pool_size < max_mutants:
        raise ValueError('candidate_pool_size must be at least max_mutants')
    parents = _canonical_parents(completions, expected_sequence)
    if not parents:
        return []
    parents_by_index = {parent.original_index: parent for parent in parents}

    if mutation_plugin:
        plugin_candidates = build_mutant_completions(
            completions,
            operator=operator,
            max_mutants=candidate_pool_size,
            require_novel=require_novel,
            seed=seed,
            transition_smoothing=transition_smoothing,
            transition_weight=transition_weight,
            mutation_plugin=mutation_plugin,
            mut_type=mut_type,
            expected_sequence=expected_sequence,
            aops_arms=aops_arms,
        )
        path_candidates = [
            _PathCandidate(tuple(final_dplm2_path(candidate.completion)), candidate.operator,
                           candidate.parent_index)
            for candidate in plugin_candidates if final_dplm2_path(candidate.completion)
        ]
    else:
        path_candidates = _batch_candidate_paths(
            parents, operator, candidate_pool_size, seed, transition_smoothing,
            transition_weight, require_novel, mut_type=mut_type, aops_arms=aops_arms)
    if len(path_candidates) < max_mutants:
        return []

    paths = [candidate.path for candidate in path_candidates]
    parent_paths = [parent.path for parent in parents]
    if normalize_mut_type(mut_type) == 'QDPP':
        fitness_by_parent = {
            parent.original_index: float(parent_fitness[parent.original_index])
            for parent in parents
            if parent_fitness is not None and parent.original_index < len(parent_fitness)
        }
        proxies = []
        for candidate in path_candidates:
            nearest = min(
                parents,
                key=lambda parent: normalized_lfq_distance(candidate.path, parent.path),
            )
            base = fitness_by_parent.get(nearest.original_index, 0.0)
            proxies.append(base + 0.03 * normalized_lfq_distance(candidate.path, nearest.path))
        medoid_indices = list(greedy_dpp_indices(paths, proxies, max_mutants))
        assignments = [
            min(range(len(medoid_indices)),
                key=lambda cluster: normalized_lfq_distance(path, paths[medoid_indices[cluster]]))
            for path in paths
        ]
    else:
        medoid_indices, assignments = kmedoids_farthest_first(paths, parent_paths, max_mutants)
    cluster_sizes = [assignments.count(cluster) for cluster in range(len(medoid_indices))]
    results = []
    seen_completions = set(completions)
    for cluster, candidate_index in enumerate(medoid_indices):
        candidate = path_candidates[candidate_index]
        parent_index = candidate.parent_index
        if parent_index not in parents_by_index:
            parent_index = _nearest_parent_index(candidate.path, parents)
        try:
            compiled = replace_final_dplm2_path(parents_by_index[parent_index].completion, candidate.path)
        except ValueError:
            continue
        if compiled in seen_completions:
            continue
        seen_completions.add(compiled)
        results.append(MutantCompletion(
            completion=compiled,
            operator=f'batch_cluster:{candidate.operator}',
            parent_index=parent_index,
            selection_reason='cluster_medoid',
            cluster_id=cluster,
            cluster_size=cluster_sizes[cluster],
        ))
    return results


# MGPO re-seeds BatchCluster-QD with `seed + attempt * stride` until a prompt has enough new mutants.
_MGPO_ATTEMPT_SEED_STRIDE = 104_729


def search_novel_batch_cluster_mutants(
    population_completions: Sequence[str],
    seen_paths: Container[Tuple[int, ...]],
    *,
    seed: int,
    expected_sequence: str,
    max_mutants: int,
    candidate_pool_size: int,
    max_attempts: int = 16,
) -> List[MutantCompletion]:
    """Collect up to ``max_mutants`` BatchCluster-QD mutants whose final paths are new to one prompt.

    Attempt ``a`` builds a pool with seed ``seed + a * 104_729``.  Candidates are taken in emission
    order, skipping empty paths, paths in ``seen_paths`` and duplicates found earlier in this search.
    A result shorter than ``max_mutants`` means all attempts were exhausted.

    The function only reads its arguments and depends on nothing but them, so MGPO can run one call
    per prompt in separate worker processes and still obtain exactly the in-process candidates.
    """
    candidates: List[MutantCompletion] = []
    candidate_paths: set = set()
    for attempt in range(max_attempts):
        batch_candidates = build_batch_cluster_mutant_completions(
            population_completions,
            max_mutants=max_mutants,
            candidate_pool_size=candidate_pool_size,
            require_novel=True,
            seed=seed + attempt * _MGPO_ATTEMPT_SEED_STRIDE,
            mut_type='BatchCluster-QD',
            expected_sequence=expected_sequence,
        )
        for candidate in batch_candidates:
            path = tuple(final_dplm2_path(candidate.completion))
            if not path or path in seen_paths or path in candidate_paths:
                continue
            candidates.append(candidate)
            candidate_paths.add(path)
            if len(candidates) == max_mutants:
                return candidates
    return candidates


def _proposal_positions(length: int, child_index: int, strategy: str, rng: random.Random) -> list[int]:
    name = normalize_mut_type(strategy) or 'standard_ga'
    if length <= 0:
        return []
    if name == 'standard_ga':
        return [rng.randrange(length)]
    if name == 'seqQD':
        return [child_index % length]
    if name == 'BatchCluster-QD':
        return sorted({child_index % length, (length - 1 - child_index) % length})
    if name == 'CAMP':
        center = length // 2
        return sorted({max(0, center - child_index % max(1, length // 4)), min(length - 1, center + child_index % max(1, length // 4))})
    if name == 'QDPP':
        return [int((child_index + 1) * length / 3) % length]
    if name == 'ISLE':
        radius = 1 + child_index % 3
        return [(child_index * radius + offset) % length for offset in range(radius)]
    if name == 'AOPS':
        arm = child_index % 5
        return [((arm + 1) * (child_index + 1)) % length][:1 + (arm == 3)]
    if name == 'ELEX':
        return [int((length - 1) * ((child_index * 0.61803398875) % 1.0))]
    return [int((child_index + 0.5) * length / 4) % length]


def apply_mupo_token_mutations(
    responses,
    group_ids: Sequence[object],
    *,
    strategy: str = 'standard_ga',
    children_per_group: int = 0,
    vocabulary_size: int = 8192,
    seed: int = 0,
    response_mask=None,
):
    """Reject the obsolete raw-token adapter.

    Tokenizer ids cover reasoning text, C5 tags, residue labels and DPLM2
    structure tokens.  Mutating them modulo 8192 cannot enforce the MuPO
    contract.  Production callers must decode, validate against prompt
    ``extra_info.seq``, mutate the full LFQ path, rebuild all C5 scales and
    retokenize; that path lives in ``RayPPOTrainer._evolve_mupo_sft_batch``.
    """
    raise RuntimeError(
        'raw tokenizer-id MuPO mutation is disabled; use prompt-aligned C5P evolution'
    )
