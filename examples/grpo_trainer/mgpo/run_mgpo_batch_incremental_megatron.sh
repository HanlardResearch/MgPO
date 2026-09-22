#!/usr/bin/env bash
# Opt-in batch decode + repaired-row rescore; trainer evolution remains serial.
set -euo pipefail
MGPO_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ROOT="${ROOT:-$(cd -- "${MGPO_SCRIPT_DIR}/../../.." && pwd)}"
export DPLM2_REWARD_PLUGIN_DIR="${ROOT}/examples/mupo/dplm2_plugins"
export DPLM2_DECODE_BATCH_SIZE="${DPLM2_DECODE_BATCH_SIZE:-8}"
export DPLM2_DECODE_MAX_PAIR_TOKENS="${DPLM2_DECODE_MAX_PAIR_TOKENS:-1000000}"
export DPLM2_DECODE_CACHE_SIZE="${DPLM2_DECODE_CACHE_SIZE:-1024}"
export DPLM2_DECODE_COMPILE="${DPLM2_DECODE_COMPILE:-1}"
export DPLM2_TMALIGN_WORKERS="${DPLM2_TMALIGN_WORKERS:-16}"
export VERL_REWARD_STRUCTURE_COST_POWER="${VERL_REWARD_STRUCTURE_COST_POWER:-2}"
export MGPO_INCREMENTAL_ANCHOR_RESCORE="${MGPO_INCREMENTAL_ANCHOR_RESCORE:-true}"
exec bash "${MGPO_SCRIPT_DIR}/run_mgpo_megatron_c5p-align.sh" "$@"
