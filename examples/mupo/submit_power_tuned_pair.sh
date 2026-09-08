#!/usr/bin/env bash
set -euo pipefail

# Reproducible 4B high-power comparison pair.  Keep the prompt batch and
# algorithm semantics unchanged; increase useful per-forward work instead.
ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
RUN_ROOT="${RUN_ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs}"
STAMP="${STAMP:-$(date +%Y%m%d-%H%M%S)}"
COMMON_OUTPUT="${RUN_ROOT}/mupo-4b-power-v2-${STAMP}"
VAL_SOURCE="${VAL_SOURCE:-${RUN_ROOT}/mupo-4b-3ep-eval80-recordfix-20260817-1905/qdpp/eval/cameo22_gMpo_val.jsonl}"

if [[ -e "${COMMON_OUTPUT}" ]]; then
  echo "refusing to reuse experiment root: ${COMMON_OUTPUT}" >&2
  exit 2
fi
if [[ ! -f "${VAL_SOURCE}" ]]; then
  echo "validation source does not exist: ${VAL_SOURCE}" >&2
  exit 2
fi
for algo in seqqd mgpo-batchcluster-qd; do
  mkdir -p "${COMMON_OUTPUT}/${algo}/eval"
  cp "${VAL_SOURCE}" "${COMMON_OUTPUT}/${algo}/eval/cameo22_gMpo_val.jsonl"
done

common_env=(
  ROOT="${ROOT}"
  GPU=8
  RJOB_PRIORITY=5
  MODEL_TAG=4b-power-v2
  TOTAL_EPOCHS=3
  TOTAL_TRAINING_STEPS=null
  TRAIN_BATCH_SIZE=64
  VAL_BATCH_SIZE=32
  ROLLOUT_N=8
  MAX_RESPONSE_LENGTH=9216
  TRAIN_TEMPERATURE=1.0
  TRAIN_TOP_P=0.95
  VAL_TEMPERATURE=1.0
  VAL_TOP_P=0.95
  VAL_TOP_K=-1
  VAL_N=8
  TEST_FREQ=40
  SAVE_FREQ=-1
  VAL_BEFORE_TRAIN=true
  USE_DYNAMIC_BSZ=true
  # Use the validated stable C5P point; the former high-power values caused
  # vLLM shm-broadcast timeouts and MGPO wake_up allocator OOMs.
  PPO_MAX_TOKEN_LEN_PER_GPU=16384
  ROLLOUT_GPU_MEMORY_UTILIZATION=0.45
  ROLLOUT_MAX_NUM_BATCHED_TOKENS=8192
  ROLLOUT_MAX_NUM_SEQS=8
  VLLM_ASYNC_SCHEDULING=true
  WANDB_MODE=offline
  WANDB_ENTITY=hanlard2022
  WANDB_PROJECT=verl-mupo
)

# Ordinary MuPO had ~86 GiB reserved at 24,576 tokens/GPU, so 32,768 plus
# three samples/forward is the first safe step toward the H200 headroom.
env "${common_env[@]}" \
  OUTPUT_DIR="${COMMON_OUTPUT}/seqqd" \
  PPO_MICRO_BATCH_SIZE_PER_GPU=3 \
  LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=3 \
  bash "${ROOT}/examples/mupo/rjob_train_batchcluster_qd.sh" seqQD

# MGPO cap=1 used only ~57 GiB reserved and ~41 GiB allocated.  Cap=2 is a
# controlled increase; cap=4 remains forbidden because that path previously
# OOMed.  The dynamic token ceiling still protects long C5P responses.
env "${common_env[@]}" \
  OUTPUT_DIR="${COMMON_OUTPUT}/mgpo-batchcluster-qd" \
  PPO_MICRO_BATCH_SIZE_PER_GPU=2 \
  LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=2 \
  bash "${ROOT}/examples/mupo/rjob_train_mgpo.sh"

echo "submitted high-power pair under ${COMMON_OUTPUT}"
