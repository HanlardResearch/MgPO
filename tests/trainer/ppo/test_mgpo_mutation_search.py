"""Equivalence tests for the MGPO mutation-build speedups.

The population disagreement profile is cached instead of recomputed for every child; this must
leave training numerically untouched.

`_weighted_choice_index` compares a running float sum against ``rng.random() * total``, so a
one-ULP change in any weight could silently fork the candidate stream.  Every comparison below is
therefore exact equality against a verbatim copy of the pre-optimisation code.
"""

import math
import random

import pytest

from verl.trainer.ppo import mupo
from verl.trainer.ppo.mupo import (
    _N_LFQ_BITS,
    _format_canonical_structure,
    _weighted_choice_index,
    build_batch_cluster_mutant_completions,
    final_dplm2_path,
)

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


# --------------------------------------------------------------------------- verbatim references
def _reference_population_guided_mutation(path, population, rng, extra_flips=0):
    """`_population_guided_mutation` exactly as it was before the profile cache."""
    child = list(path)
    if not child or any(len(member) != len(child) for member in population):
        raise ValueError('population-guided mutation requires nonempty equal-length paths')
    position_weights = []
    bit_weights = []
    for position in range(len(child)):
        values = [member[position] for member in population]
        mode_count = max(values.count(value) for value in set(values))
        position_weights.append(1.0 - mode_count / len(values) + 1e-3)
        weights = []
        for bit in range(_N_LFQ_BITS):
            probability = sum((value >> bit) & 1 for value in values) / len(values)
            entropy = 0.0 if probability in (0.0, 1.0) else (
                -probability * math.log(probability) - (1.0 - probability) * math.log(1.0 - probability))
            weights.append(entropy + 1e-3)
        bit_weights.append(weights)
    position = _weighted_choice_index(rng, position_weights)
    bit = _weighted_choice_index(rng, bit_weights[position])
    child[position] ^= 1 << bit
    for _ in range(extra_flips):
        child[rng.randrange(len(child))] ^= 1 << rng.randrange(_N_LFQ_BITS)
    return child


def _reference_inline_search(population_completions, seen_paths, *, seed, expected_sequence,
                             max_mutants, candidate_pool_size, max_attempts=16):
    """The per-prompt loop that used to live inline in `RayPPOTrainer._evolve_mgpo_batch`."""
    candidates = []
    candidate_paths = set()
    for attempt in range(max_attempts):
        batch_candidates = build_batch_cluster_mutant_completions(
            list(population_completions),
            max_mutants=max_mutants,
            candidate_pool_size=candidate_pool_size,
            require_novel=True,
            seed=seed + attempt * 104_729,
            mut_type="BatchCluster-QD",
            expected_sequence=expected_sequence,
        )
        for candidate in batch_candidates:
            path = tuple(final_dplm2_path(candidate.completion))
            if not path or path in seen_paths or path in candidate_paths:
                continue
            candidates.append(candidate)
            candidate_paths.add(path)
            if len(candidates) == max_mutants:
                break
        if len(candidates) == max_mutants:
            break
    return candidates


# --------------------------------------------------------------------------- fixtures
def _c5_completion(sequence, path, prefix):
    blocks = "".join(_format_canonical_structure(sequence[::stride], path[::stride]) for stride in (4, 2, 1))
    return f"{prefix}{blocks}"


def _prompt(prompt_index, length):
    """One prompt: an amino-acid sequence and eight C5 anchors that disagree at ~25% of positions."""
    rng = random.Random(1_000 + prompt_index)
    sequence = "".join(rng.choice(AMINO_ACIDS) for _ in range(length))
    base = [rng.randrange(1 << _N_LFQ_BITS) for _ in range(length)]
    anchors = []
    for anchor in range(8):
        path = [value ^ (1 << rng.randrange(_N_LFQ_BITS)) if rng.random() < 0.25 else value for value in base]
        anchors.append(_c5_completion(sequence, path, f"think-{prompt_index}-{anchor}"))
    return sequence, anchors


def _search_kwargs(prompt_index, generation, population, seen_paths, sequence):
    return {
        "population_completions": list(population),
        "seen_paths": seen_paths,
        "seed": 7 * 1_000_003 + prompt_index * 10_007 + generation,
        "expected_sequence": sequence,
        "max_mutants": 8,
        "candidate_pool_size": 64,
    }


def _replay(search, prompts=3, generations=3, length=40):
    """Evolve like MGPO (population := accepted mutants) and record every emitted candidate."""
    stream = []
    for prompt_index in range(prompts):
        sequence, population = _prompt(prompt_index, length)
        seen = {tuple(final_dplm2_path(completion)) for completion in population}
        for generation in range(1, generations + 1):
            found = search(**_search_kwargs(prompt_index, generation, population, seen, sequence))
            stream.extend(found)
            seen.update(tuple(final_dplm2_path(candidate.completion)) for candidate in found)
            if len(found) == 8:
                population = [candidate.completion for candidate in found]
    return stream


# --------------------------------------------------------------------------- profile cache
def test_population_profile_is_bit_identical_to_the_per_child_computation():
    mupo._POPULATION_PROFILE_CACHE.clear()
    for prompt_index in range(4):
        _, anchors = _prompt(prompt_index, length=33)
        population = [final_dplm2_path(anchor) for anchor in anchors]
        profile = mupo._population_disagreement_profile(population)
        position_weights, bit_weights = profile

        for position in range(len(population[0])):
            values = [member[position] for member in population]
            mode_count = max(values.count(value) for value in set(values))
            assert position_weights[position].hex() == (1.0 - mode_count / len(values) + 1e-3).hex()
            for bit in range(_N_LFQ_BITS):
                probability = sum((value >> bit) & 1 for value in values) / len(values)
                entropy = 0.0 if probability in (0.0, 1.0) else (
                    -probability * math.log(probability) - (1.0 - probability) * math.log(1.0 - probability))
                assert bit_weights[position][bit].hex() == (entropy + 1e-3).hex()

        # Equal values hit the cache even when the population is a fresh list of lists.
        assert mupo._population_disagreement_profile([list(member) for member in population]) is profile
        assert len(mupo._POPULATION_PROFILE_CACHE) <= mupo._POPULATION_PROFILE_CACHE_LIMIT


def test_population_profile_cache_is_bounded_and_immutable():
    mupo._POPULATION_PROFILE_CACHE.clear()
    for seed in range(3 * mupo._POPULATION_PROFILE_CACHE_LIMIT):
        rng = random.Random(seed)
        population = [[rng.randrange(8192) for _ in range(5)] for _ in range(8)]
        position_weights, bit_weights = mupo._population_disagreement_profile(population)
        assert len(mupo._POPULATION_PROFILE_CACHE) <= mupo._POPULATION_PROFILE_CACHE_LIMIT
    assert isinstance(position_weights, tuple) and all(isinstance(row, tuple) for row in bit_weights)


def test_cached_candidate_stream_matches_the_uncached_mutation(monkeypatch):
    mupo._POPULATION_PROFILE_CACHE.clear()
    cached = _replay(_reference_inline_search)
    monkeypatch.setattr(mupo, "_population_guided_mutation", _reference_population_guided_mutation)
    reference = _replay(_reference_inline_search)
    assert len(cached) == 3 * 3 * 8
    assert cached == reference


@pytest.mark.parametrize("strategy", ["seqQD", "BatchCluster-QD", "QDPP", "ISLE", "AOPS", "ELEX", "MAPX"])
def test_cached_mutation_matches_reference_for_every_strategy_that_uses_it(monkeypatch, strategy):
    sequence, anchors = _prompt(9, length=36)

    def build():
        mupo._POPULATION_PROFILE_CACHE.clear()
        return build_batch_cluster_mutant_completions(
            anchors, max_mutants=8, candidate_pool_size=64, require_novel=True, seed=123,
            mut_type=strategy, expected_sequence=sequence, parent_fitness=[0.1 * i for i in range(8)],
        )

    cached = build()
    monkeypatch.setattr(mupo, "_population_guided_mutation", _reference_population_guided_mutation)
    assert cached == build()
