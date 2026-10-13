#!/usr/bin/env bash
# Batch decode + repaired-row rescore (run_mgpo_batch_incremental_megatron.sh), plus:
#   * BSHD micro-batches padded to their own length instead of the pass maximum;
#   * the old-log-prob pass over the anchor rows only (mutant rows are not read by the MGPO loss);
#   * structural reward with TM-align overlapped with chunked decoding and lDDT on the GPU.
# Every switch can still be overridden from the environment.
set -euo pipefail
MGPO_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PAD_BSHD_TO_MINIBATCH_MAX="${PAD_BSHD_TO_MINIBATCH_MAX:-false}"
export MGPO_NARROW_OLD_LOG_PROB="${MGPO_NARROW_OLD_LOG_PROB:-1}"
export DPLM2_FUSED_STRUCT="${DPLM2_FUSED_STRUCT:-1}"
export DPLM2_LDDT_DEVICE="${DPLM2_LDDT_DEVICE:-gpu}"
exec bash "${MGPO_SCRIPT_DIR}/run_mgpo_batch_incremental_megatron.sh" "$@"
