# Changelog

## [Unreleased] - 2026-10-14

### Features

- `RayPPOTrainer._old_log_prob_rows`: with `MGPO_NARROW_OLD_LOG_PROB=1` the old-log-prob pass runs over the anchor rows only and scatters back with zeros for the mutant rows, whose old log prob the MGPO loss never reads. `MGPO_VERIFY_OLD_LOG_PROB_ROWS=1` also runs the full pass on step 1 and reports `debug/old_log_prob_narrow_*`. `actor/entropy` is then averaged over the anchors, with `actor/entropy_measured_row_fraction` beside it.
- DPLM2 structural reward: `DPLM2_FUSED_STRUCT=1` selects `score_lddt_tm`, which decodes chunk by chunk in the unchanged chunk order and submits each chunk's TM-align rows immediately; `DPLM2_LDDT_DEVICE=gpu` computes lDDT-CA with `lddt_ca_torch_batch` (float64, numpy summation order). With `DPLM2_FAIL_ON_STRUCTURAL_ERROR=0` a fused failure falls back to the two-pass path. `DPLM2_STAGE_TIMING=1` logs per-call stage times as `[dplm2_timing]`.
- `examples/grpo_trainer/mgpo/run_mgpo_narrow_fused_megatron.sh` enables both plus `pad_bshd_to_minibatch_max=false` on top of the batch-incremental launcher; `run_mgpo_megatron_c5p-align.sh` forwards the new switches (defaults unchanged).

### Design Rationale

- With one sequence per micro-batch and the flash attention backend, `pad_bshd_to_minibatch_max=true` pads every row to the longest row of the whole pass (~4k tokens vs ~1.2k mean) without the cuDNN plan-cache benefit it was added for.
- Narrowing refuses (falls back to the full pass) whenever anything else reads mutant-row old log probs or the kept rows' shapes could change: KL in reward, distillation, OTB estimators, rollout log probs, sum_pi_squared, router replay, static batching, an old-log-prob micro-batch cap other than one, BSHD padded to the pass maximum, or a row count the DP size does not divide.
- The fused reward changes scheduling only: decoder inputs, chunk composition, cache contents and per-row arithmetic are those of the two-pass path.

### Notes & Caveats

- 8×H200, same node, steps 2/3 (10-13): pad off −80/−97 s per step versus baseline 793/756 s; narrowing then cut old_log_prob 144/126 → 26/25 s (that arm inherited a compile cache warmed by earlier arms; cold-cache steps 2/3 were 83/56 s) with the step-1 check bitwise equal (max_abs_diff 0 over 2048 anchors); the fused reward cut evolution scoring 148/142 → 96/101 s with scores bitwise equal to the production plugin in a 3 × 2048-row replay.
- 15-step run of all three (10-13, h200-0789): steady steps 6–15 average 586 s (old_log_prob 41 s, update_actor 230 s, evolution scoring 94 s); training metrics in line with the baseline's first steps. Steps 1–5 are slower (1398 s on step 1) while variable-length shapes compile.
- These numbers come from the frozen 2026-09-20 pipeline runtime with the same patches applied, not from this commit on a GPU.
- GPU lDDT bitwise equality is tested on the CPU device and was observed on H200 by replay; it is not proven for other GPUs.
- With pad off, kept rows' log probs are not claimed bitwise equal to the pad-on configuration; only narrowed vs full pass under the same configuration was checked.

## [Unreleased] - 2026-09-22

### Features

- Add an explicit serial MGPO launcher for bounded DPLM2 batch decode and incremental rescoring of canonicalization-repaired anchors.
- Include the evaluated decoder/reward plugins, request-scoped allocator release, and optional whole-group structure-cost balancing with restored output order.
- Add focused regression tests and measured performance/provenance documentation in `examples/mupo/BATCH_INCREMENTAL.md`.

### Design Rationale

- Keep generation/evolution serial: the measured two-optimization configuration was faster than the tested asynchronous combination.
- Bound decode batches by B×L² and preserve the scalar path for singletons; reuse only the current batch's rewards and replace entire repaired reward rows.
- Use an explicit launcher so enabling these DPLM2-specific settings does not require changing generic algorithm defaults.

### Notes & Caveats

- Warm two-step full-RL time fell 897.11→827.15 seconds in the recorded 8-H200 experiment; this is a short comparison in a shared replacement environment, not a new GPU benchmark of this publication commit.
- Scalar/batch strict numerical equivalence remains unproven: 2/256 final winners changed in fixed-input evolution replay. Same-mode incremental rescoring passed its recorded gates. See the experiment document for scope and limitations.
- Async overlap, paused old-log-prob/seed changes, model weights and external training dependencies are not included.
