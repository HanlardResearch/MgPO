"""Equivalence tests for the MGPO mutation-build speedups.

Both speedups must leave training numerically untouched:

* the population disagreement profile is cached instead of recomputed for every child, and
* the per-prompt mutant search can run in worker processes.

`_weighted_choice_index` compares a running float sum against ``rng.random() * total``, so a
one-ULP change in any weight could silently fork the candidate stream.  Every comparison below is
therefore exact equality against a verbatim copy of the pre-optimisation code.
"""

import hashlib
import math
import random

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.ppo import mupo
from verl.trainer.ppo.mupo import (
    _N_LFQ_BITS,
    _format_canonical_structure,
    _weighted_choice_index,
    build_batch_cluster_mutant_completions,
    final_dplm2_path,
    search_novel_batch_cluster_mutants,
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


# --------------------------------------------------------------------------- per-prompt search
def test_search_matches_the_original_inline_trainer_loop():
    assert _replay(search_novel_batch_cluster_mutants) == _replay(_reference_inline_search)


def test_search_skips_seen_paths_and_reports_exhaustion_like_the_inline_loop():
    sequence, population = _prompt(5, length=32)
    kwargs = _search_kwargs(5, 1, population, set(), sequence)
    first_attempt = [tuple(final_dplm2_path(c.completion)) for c in _reference_inline_search(**kwargs, max_attempts=1)]
    blocked = dict(kwargs, seen_paths=set(first_attempt[:5]))

    assert search_novel_batch_cluster_mutants(**blocked) == _reference_inline_search(**blocked)
    exhausted = search_novel_batch_cluster_mutants(**blocked, max_attempts=1)
    assert exhausted == _reference_inline_search(**blocked, max_attempts=1)
    assert len(exhausted) == 3


# --------------------------------------------------------------------------- trainer
def _bare_trainer():
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    return object.__new__(RayPPOTrainer)


def _first_generation_searches(prompts, **overrides):
    searches = []
    for prompt_index in range(prompts):
        sequence, population = _prompt(prompt_index, length=40)
        seen = {tuple(final_dplm2_path(completion)) for completion in population}
        searches.append(dict(_search_kwargs(prompt_index, 1, population, seen, sequence), **overrides))
    return searches


def test_trainer_worker_processes_return_the_serial_candidates_in_prompt_order():
    searches = _first_generation_searches(6)
    trainer = _bare_trainer()
    try:
        serial = trainer._search_mgpo_mutants(searches, workers=0)
        pooled = trainer._search_mgpo_mutants(searches, workers=3)
        pooled_again = trainer._search_mgpo_mutants(searches, workers=3)
    finally:
        trainer._shutdown_mgpo_mutation_executor()
    assert [len(found) for found in serial] == [8] * 6
    assert pooled == serial
    assert pooled_again == serial


def test_worker_processes_keep_prompt_pairing_when_some_prompts_run_out():
    searches = _first_generation_searches(6, max_attempts=1)
    for search in searches[1::2]:
        # Block most of what the only attempt can produce, so these prompts come back short.
        produced = _reference_inline_search(**search)
        search["seen_paths"] = set(search["seen_paths"]) | {
            tuple(final_dplm2_path(candidate.completion)) for candidate in produced[:5]
        }

    trainer = _bare_trainer()
    try:
        serial = trainer._search_mgpo_mutants(searches, workers=0)
        pooled = trainer._search_mgpo_mutants(searches, workers=3)
    finally:
        trainer._shutdown_mgpo_mutation_executor()
    assert [len(found) for found in serial] == [8, 3, 8, 3, 8, 3]
    assert pooled == serial


def test_dead_worker_process_falls_back_to_identical_in_process_results():
    import os
    import signal

    searches = _first_generation_searches(4)
    trainer = _bare_trainer()
    try:
        serial = trainer._search_mgpo_mutants(searches, workers=0)
        assert trainer._search_mgpo_mutants(searches, workers=2) == serial   # starts the pool
        for pid in list(trainer._mgpo_mutation_pool._processes):
            os.kill(pid, signal.SIGKILL)

        assert trainer._search_mgpo_mutants(searches, workers=2) == serial
        assert trainer._mgpo_mutation_pool is None
        assert trainer._mgpo_mutation_pool_disabled
        assert trainer._mgpo_mutation_executor(2) is None                   # stays in-process
        assert trainer._search_mgpo_mutants(searches, workers=2) == serial
    finally:
        trainer._shutdown_mgpo_mutation_executor()


class _CharTokenizer:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]

    def decode(self, token_ids, skip_special_tokens=False):
        return "".join(chr(token) for token in token_ids if token)


def _anchor_batch(prompts=3, length=24, response_length=1024, prompt_length=4):
    rows = []
    for prompt_index in range(prompts):
        sequence, anchors = _prompt(prompt_index, length)
        rows.extend((f"uid-{prompt_index}", sequence, anchor) for anchor in anchors)
    count = len(rows)
    responses = torch.zeros(count, response_length, dtype=torch.long)
    attention_mask = torch.zeros(count, prompt_length + response_length, dtype=torch.long)
    attention_mask[:, :prompt_length] = 1
    for row, (_, _, completion) in enumerate(rows):
        encoded = _CharTokenizer().encode(completion)
        responses[row, : len(encoded)] = torch.tensor(encoded)
        attention_mask[row, prompt_length : prompt_length + len(encoded)] = 1
    prompts_tensor = torch.full((count, prompt_length), 7, dtype=torch.long)
    extra_info = np.empty(count, dtype=object)
    extra_info[:] = [{"seq": sequence} for _, sequence, _ in rows]
    return DataProto.from_dict(
        tensors={
            "prompts": prompts_tensor,
            "responses": responses,
            "input_ids": torch.cat([prompts_tensor, responses], dim=1),
            "attention_mask": attention_mask,
            "position_ids": torch.clamp(torch.cumsum(attention_mask, dim=1) - 1, min=0),
        },
        non_tensors={"uid": np.asarray([uid for uid, _, _ in rows], dtype=object), "extra_info": extra_info},
    )


def _fake_score(batch):
    """Deterministic pseudo reward of the decoded completion, placed on the last response token."""
    rm_scores = torch.zeros(batch.batch["responses"].shape, dtype=torch.float32)
    for row in range(len(batch)):
        length = int(batch.batch["attention_mask"][row, -rm_scores.shape[1]:].sum())
        text = _CharTokenizer().decode(batch.batch["responses"][row, :length].tolist())
        rm_scores[row, length - 1] = int(hashlib.sha256(text.encode()).hexdigest()[:6], 16) / float(1 << 24)
    batch.batch["rm_scores"] = rm_scores
    return batch


def _evolve(workers):
    trainer = _bare_trainer()
    trainer.tokenizer = _CharTokenizer()
    trainer.global_steps = 3
    trainer.config = OmegaConf.create({
        "trainer": {},
        "algorithm": {"mupo": {"objective": "mgpo"}},
        "actor_rollout_ref": {"actor": {"ppo_micro_batch_size_per_gpu": 1}},
    })
    trainer._score_mgpo_batch = _fake_score
    mupo_config = {"seed": 0, "mgpo_generations": 7, "mgpo_mutants_per_generation": 8,
                   "mgpo_candidate_pool_size": 64, "mgpo_mutation_workers": workers}
    metrics = {}
    try:
        batch = trainer._evolve_mgpo_batch(_anchor_batch(), mupo_config, metrics)
    finally:
        trainer._shutdown_mgpo_mutation_executor()
    return batch, metrics


def test_evolve_mgpo_batch_is_identical_with_worker_processes():
    serial_batch, serial_metrics = _evolve(workers=0)
    pooled_batch, pooled_metrics = _evolve(workers=2)

    assert len(serial_batch) == 3 * 32
    assert set(serial_batch.batch.keys()) == set(pooled_batch.batch.keys())
    for key in serial_batch.batch.keys():
        assert torch.equal(serial_batch.batch[key], pooled_batch.batch[key]), key
    assert set(serial_batch.non_tensor_batch) == set(pooled_batch.non_tensor_batch)
    for key, values in serial_batch.non_tensor_batch.items():
        assert values.tolist() == pooled_batch.non_tensor_batch[key].tolist(), key

    timing = {"mgpo/mutation_build_seconds", "mgpo/evolution_reward_seconds", "mgpo/mutation_workers"}
    assert {k: v for k, v in serial_metrics.items() if k not in timing} == \
        {k: v for k, v in pooled_metrics.items() if k not in timing}
    assert serial_metrics["mupo/skipped_prompt_count"] == 0.0
    assert pooled_metrics["mgpo/mutation_workers"] == 2.0


def test_negative_mutation_workers_are_rejected():
    trainer = _bare_trainer()
    with pytest.raises(ValueError, match="mgpo_mutation_workers"):
        trainer._evolve_mgpo_batch(_anchor_batch(prompts=1), {"mgpo_mutation_workers": -1}, {})
