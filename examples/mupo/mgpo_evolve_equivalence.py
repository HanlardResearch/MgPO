#!/usr/bin/env python3
"""Run RayPPOTrainer._evolve_mgpo_batch end to end and print an output digest plus mutation_build time.

A char-level tokenizer and a hash-based reward stand in for the model tokenizer and the DPLM2 reward,
so the script needs no GPU, checkpoint or reward plugin.  The digest covers every output tensor,
every non-tensor column, every non-timing metric and the [MGPO] log lines.

The script imports only names that exist before and after the MGPO mutation-build speedups, so the
same file compares two trees; the digests must match:

    # tree without mgpo_mutation_workers
    PYTHONPATH=<old tree> python examples/mupo/mgpo_evolve_equivalence.py
    # this tree, in-process and with 8 worker processes
    PYTHONPATH=<new tree> python examples/mupo/mgpo_evolve_equivalence.py --workers 0
    PYTHONPATH=<new tree> python examples/mupo/mgpo_evolve_equivalence.py --workers 8

Defaults mirror the 4B MGPO run: 64 prompts x 8 anchors, 269 residues, 2048 prompt and 6784 response
tokens, 7 generations.  Each run evolves the batch ``--repeat`` times; the first pass also pays the
one-off worker-process start-up.
"""
import argparse
import contextlib
import hashlib
import io
import json
import random

import numpy as np
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.ppo.mupo import _N_LFQ_BITS, _format_canonical_structure
from verl.trainer.ppo.ray_trainer import RayPPOTrainer

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


class CharTokenizer:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids if i)


def prompt(index, length):
    rng = random.Random(1_000 + index)
    sequence = "".join(rng.choice(AMINO_ACIDS) for _ in range(length))
    base = [rng.randrange(1 << _N_LFQ_BITS) for _ in range(length)]
    anchors = []
    for anchor in range(8):
        path = [v ^ (1 << rng.randrange(_N_LFQ_BITS)) if rng.random() < 0.25 else v for v in base]
        blocks = "".join(_format_canonical_structure(sequence[::s], path[::s]) for s in (4, 2, 1))
        anchors.append(f"think-{index}-{anchor}{blocks}")
    return sequence, anchors


def anchor_batch(prompts, length, prompt_length, response_length):
    rows = [(f"uid-{p}", seq, a) for p in range(prompts) for seq, anchors in [prompt(p, length)] for a in anchors]
    n = len(rows)
    responses = torch.zeros(n, response_length, dtype=torch.long)
    mask = torch.zeros(n, prompt_length + response_length, dtype=torch.long)
    mask[:, :prompt_length] = 1
    for r, (_, _, text) in enumerate(rows):
        ids = CharTokenizer().encode(text)
        assert len(ids) <= response_length, (len(ids), response_length)
        responses[r, : len(ids)] = torch.tensor(ids)
        mask[r, prompt_length : prompt_length + len(ids)] = 1
    prompts_t = torch.full((n, prompt_length), 7, dtype=torch.long)
    extra = np.empty(n, dtype=object)
    extra[:] = [{"seq": seq} for _, seq, _ in rows]
    return DataProto.from_dict(
        tensors={"prompts": prompts_t, "responses": responses, "input_ids": torch.cat([prompts_t, responses], 1),
                 "attention_mask": mask, "position_ids": torch.clamp(torch.cumsum(mask, 1) - 1, min=0)},
        non_tensors={"uid": np.asarray([u for u, _, _ in rows], dtype=object), "extra_info": extra},
    )


def fake_score(batch):
    scores = torch.zeros(batch.batch["responses"].shape, dtype=torch.float32)
    for r in range(len(batch)):
        n = int(batch.batch["attention_mask"][r, -scores.shape[1]:].sum())
        text = CharTokenizer().decode(batch.batch["responses"][r, :n].tolist())
        scores[r, n - 1] = int(hashlib.sha256(text.encode()).hexdigest()[:6], 16) / float(1 << 24)
    batch.batch["rm_scores"] = scores
    return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--length", type=int, default=269)
    ap.add_argument("--prompt-length", type=int, default=2048)
    ap.add_argument("--response-length", type=int, default=6784)
    ap.add_argument("--workers", type=int, default=None, help="omit on trees without mgpo_mutation_workers")
    ap.add_argument("--label", default="")
    ap.add_argument("--repeat", type=int, default=2)
    args = ap.parse_args()

    trainer = object.__new__(RayPPOTrainer)
    trainer.tokenizer = CharTokenizer()
    trainer.global_steps = 69
    trainer.config = OmegaConf.create({"trainer": {}, "algorithm": {"mupo": {"objective": "mgpo"}},
                                       "actor_rollout_ref": {"actor": {"ppo_micro_batch_size_per_gpu": 1}}})
    trainer._score_mgpo_batch = fake_score
    config = {"seed": 0, "mgpo_generations": 7, "mgpo_mutants_per_generation": 8, "mgpo_candidate_pool_size": 64}
    if args.workers is not None:
        config["mgpo_mutation_workers"] = args.workers
    timing = {"mgpo/mutation_build_seconds", "mgpo/evolution_reward_seconds", "mgpo/mutation_workers"}
    builds, digests = [], []
    for _ in range(args.repeat):   # the first pass also pays the one-off worker-process start-up
        batch = anchor_batch(args.prompts, args.length, args.prompt_length, args.response_length)
        metrics = {}
        with contextlib.redirect_stdout(io.StringIO()) as log:
            out = trainer._evolve_mgpo_batch(batch, config, metrics)
        digest = hashlib.sha256()
        for key in sorted(out.batch.keys()):
            digest.update(key.encode()); digest.update(out.batch[key].contiguous().numpy().tobytes())
        for key in sorted(out.non_tensor_batch):
            digest.update(key.encode()); digest.update(repr(out.non_tensor_batch[key].tolist()).encode())
        digest.update(repr(sorted((k, v) for k, v in metrics.items() if k not in timing)).encode())
        digest.update(log.getvalue().encode())   # the [MGPO] log lines must match too
        builds.append(round(metrics["mgpo/mutation_build_seconds"], 2))
        digests.append(digest.hexdigest()[:24])
    if hasattr(trainer, "_shutdown_mgpo_mutation_executor"):
        trainer._shutdown_mgpo_mutation_executor()
    assert len(set(digests)) == 1, digests
    print(json.dumps({"label": args.label, "rows": len(out), "digest": digests[0],
                      "mutation_build_s_per_pass": builds}), flush=True)


if __name__ == "__main__":
    main()
