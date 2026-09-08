#!/usr/bin/env bash
set -euo pipefail

# Stable native GRPO entrypoint.  Keep the exact container/mount/Ray/CUDA
# runtime used by the working MGPO reference, but delegate to the dedicated
# native GRPO launcher.  That launcher does not pass mutation, MuPO, TOPR, or
# MuPO policy-loss settings at all; it only selects the native GRPO estimator.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Match the last GRPO run that reached validation, while removing the
# asynchronous vLLM scheduler from the first stability run.
export GPU="${GPU:-8}"
export MODEL_TAG="${MODEL_TAG:-4b}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-3}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-32}"
export ROLLOUT_N="${ROLLOUT_N:-8}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-9216}"
export PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-2}"
export LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-2}"
export USE_DYNAMIC_BSZ="${USE_DYNAMIC_BSZ:-true}"
export PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-24576}"
export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.80}"
export ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-49152}"
export ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-48}"
export VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING:-true}"
export LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-100}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-true}"
export TEST_FREQ="${TEST_FREQ:-40}"
export SAVE_FREQ="${SAVE_FREQ:--1}"

# A fresh directory is mandatory because the shared launcher writes a
# submission marker and refuses to reuse a submitted output directory.
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d-%H%M%S)}"
export OUTPUT_DIR="${OUTPUT_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/native-grpo-c5-4b-stable-${RUN_STAMP}}"

echo "Submitting stable native GRPO: output=${OUTPUT_DIR} trainer_use_v1=false async_scheduling=${VLLM_ASYNC_SCHEDULING}"
NATIVE_LAUNCHER_ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
exec bash "${NATIVE_LAUNCHER_ROOT}/examples/grpo_trainer/rjob_train_c5_native.sh"
