# verl-MuPO migration status

## Current milestone: MGPO objective integration

Upstream verl is pinned to commit `535c47799b537a0e3602b9839344ee53d2a47128`
in `UPSTREAM_VERL_COMMIT`.  The development machine now mounts shared storage,
and the working copy is synchronized to
`/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo`.

Implemented:

- inert `algorithm.mupo` configuration in the standard PPO config;
- `mupo_grpo` advantage estimator, registered alongside the built-in verl
  estimators;
- legacy anchor-only semantics and all nine mutation backends;
- the Swift MGPO 8-anchor + 7x8 evaluated-mutant schedule;
- BatchCluster-QD population survival after every evaluated generation;
- deterministic balanced k-medoids and reward-stratified 56-to-24 selection;
- full-cluster mutant baselines, adaptive four-group weights, and the
  root/nearest-anchor distance proxy for negative mutant updates;
- an MGPO policy loss with anchor-only TOPR and anchor-only KL;
- MGPO provenance and diagnostics in `DataProto`;
- a hard per-GPU response cap for dynamic token batching, so
  `ppo_micro_batch_size_per_gpu=1` also limits the expanded MGPO actor forward
  instead of constraining only the anchor rollout batch;
- a CUDA-free unit-test target and a development Docker overlay.

Runtime acceptance completed:

- the pinned-image forward-cap regression passed (`2 passed, 6 deselected`),
  including the cap-one case and forced-group compatibility;
- `verl-mgpo-final-contract-smoke-0817-1448-46077251` succeeded with
  `MGPO_CONTRACT_OK (19, 20, 17)` and `MGPO_FINAL_IMPORT_OK`.

Still pending runtime acceptance:

- run a one-prompt, one-step 4B MGPO training smoke and inspect the 56 reward
  evaluations, 32-row actor batch, loss, and metrics;
- scale only after the one-step path is stable.

The production entrypoint is `examples/mupo/rjob_train_mgpo.sh`.  It fixes the
4B model, eight rollouts, BatchCluster-QD backend, MGPO loss, offline W&B, and
the `verl-mupo` project while retaining all high-power launcher knobs.
