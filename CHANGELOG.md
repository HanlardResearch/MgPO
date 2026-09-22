# Changelog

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
