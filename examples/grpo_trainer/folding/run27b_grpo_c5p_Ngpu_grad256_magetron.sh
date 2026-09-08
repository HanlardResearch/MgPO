#!/usr/bin/env bash
set -euo pipefail

# Four-node (4 x 8 GPU) native GRPO launcher for the 27B C5P model with exactly
# 256 sampled responses per gradient step.  This is a dedicated entry point:
# existing 8-GPU/16-GPU scripts are intentionally not modified here.
. /etc/profile.d/ssh-init.sh 2>/dev/null || true

[[ "${1:-}" == "--submit-rjob" && "$#" -eq 1 ]] || {
  echo "usage: $0 --submit-rjob" >&2
  exit 2
}

ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
MODEL="${MODEL:-/mnt/shared-storage-user/ai4sreason/wangaoran/ckpts/scireasoner2/qwen3.5-27B-dplm2-formatC5P-task1-first25pct-128gpu-3ep-20260814/hf-exports/checkpoint-5440}"
TRAIN="${TRAIN:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1.jsonl}"
VAL="${VAL:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/data/val.jsonl}"
REWARD="${REWARD:-${ROOT}/examples/mupo/dplm2_reward_c5p.py}"
PLUGIN="${PLUGIN:-/mnt/shared-storage-user/ai4sreason/zhanghan2/test_esm/dplm/rest}"
WHEELS="${WHEELS:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-deps/wheels-py311-cu128}"
IMAGE="${IMAGE:-registry.h.pjlab.org.cn/ailab-ai4sdata/modelscope-swift:ubuntu22.04-cuda12.8.1-py311-torch2.10.0-vllm0.17.1-modelscope1.34.0-swift4.1.0_esm_dplm}"
TOKPRO_ROOT="${TOKPRO_ROOT:-/mnt/shared-storage-user/ai4sreason/wangaoran/Tok-PRO}"
DPLM_ROOT="${DPLM_ROOT:-${TOKPRO_ROOT}/external/dplm}"
STRUCT_TOKENIZER="${STRUCT_TOKENIZER:-/mnt/shared-storage-user/ai4sreason/wangaoran/airkingbd_struct_tokenizer_local_path_20260510}"
TMALIGN_BIN="${TMALIGN_BIN:-/mnt/shared-storage-user/ai4sreason/scireason_2/data/evals/scireasoner2/qwen35_dplm2_oracleaa_matched_20260716/cameo22/structure_metrics/checkpoint_roots/clean_maskaa_lr4e4_c1985_oracleaa/bin/TMalign}"

# 32 prompts x 8 rollouts = 256 responses per gradient step.  Keep the
# per-GPU limits conservative to reduce OOM risk (response length is 8192).
# Training length is controlled by trainer.total_epochs=3 in the rjob
# launcher; trainer.total_training_steps is intentionally left unset so the
# trainer derives the step count from the dataloader and three epochs.
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-16}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-6784}"
ROLLOUT_N="${ROLLOUT_N:-8}"
MICRO_BATCH="${MICRO_BATCH:-1}"
# 16 prompts x 8 rollouts = 128 responses per PPO mini-batch; with a
# 32-prompt train batch this reduces actor updates from 4 to 2 per step.
# Dynamic token batching and micro_batch=1 keep the per-GPU peak bounded.
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-16}"
BALANCE_BATCH="${BALANCE_BATCH:-true}"
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-8192}"
LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-8192}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-0.95}"
# The previous 0.30 setting left only ~3.6 GiB free during FSDP backward.
# 0.20 leaves room for the actor's gradient-allocation spike.
VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.25}"
VLLM_MAX_BATCHED_TOKENS="${VLLM_MAX_BATCHED_TOKENS:-8192}"
VLLM_MAX_SEQS="${VLLM_MAX_SEQS:-8}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-8192}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-true}"
VLLM_FREE_CACHE_ENGINE="${VLLM_FREE_CACHE_ENGINE:-true}"
VLLM_ENABLE_PREFIX_CACHING="${VLLM_ENABLE_PREFIX_CACHING:-false}"
VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING:-true}"
# Fixed H-platform communication path: Ray/Gloo/NCCL bootstrap use bond0;
# NCCL data traffic uses the eight exact mlx5 HCAs and RoCE GID 3.
RAY_IFACE="${RAY_IFACE:-bond0}"
NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-bond0}"
GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-bond0}"
NCCL_IB_HCA="${NCCL_IB_HCA:-=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7}"
NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
NCCL_IB_TC="${NCCL_IB_TC:-186}"
NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET}"
RJOB_PRIORITY="${RJOB_PRIORITY:-5}"
DPLM2_DECODE_CACHE_SIZE="${DPLM2_DECODE_CACHE_SIZE:-16}"
DPLM2_TMALIGN_WORKERS="${DPLM2_TMALIGN_WORKERS:-4}"
# Explicitly pin this launcher to NNODES replicas x 8 GPUs.  FSDP8 keeps each
# communication group within one node while retaining multi-node data parallelism.
FSDP_SIZE="${FSDP_SIZE:-8}"
GPU_PER_NODE="${GPU_PER_NODE:-8}"
NNODES="${NNODES:-8}"
REPLICAS="${REPLICAS:-${NNODES}}"
TOTAL_GPUS="$((GPU_PER_NODE * NNODES))"
TEST_FREQ="${TEST_FREQ:-20}"
SAVE_FREQ="${SAVE_FREQ:-10}"
MAX_CKPT="${MAX_CKPT:-1}"
LR_MAX="${LR_MAX:-2e-6}"
# Reward scoring is not the bottleneck (compute_score is sub-second); use
# 16 actors instead of 32 to reduce decoder/GPU contention and CPU pressure.
REWARD_WORKERS="${REWARD_WORKERS:-16}"
GRADIENT_RESPONSES="$((TRAIN_BATCH_SIZE * ROLLOUT_N))"
[[ "${GRADIENT_RESPONSES}" -eq 256 ]] || {
  echo "expected exactly 256 responses/gradient step, got ${GRADIENT_RESPONSES} (= ${TRAIN_BATCH_SIZE} x ${ROLLOUT_N})" >&2
  exit 2
}
STAMP="$(date +%Y%m%d-%H%M%S)"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/RL-${TOTAL_GPUS}GPU/grpo-27b-c5p-${TOTAL_GPUS}gpu-grad256-stable-${STAMP}}"
JOB_NAME="${JOB_NAME:-stable-grpo-c5p-27b-tp8-fsdp${FSDP_SIZE}-${REPLICAS}x${GPU_PER_NODE}gpu-${STAMP}}"
LAUNCHER="${ROOT}/examples/grpo_trainer/rjob_train_c5p_27b_native_Megatron.sh"

for path in "${ROOT}" "${MODEL}" "${TRAIN}" "${VAL}" "${REWARD}" \
  "${PLUGIN}/dplm2_lddt_reward.py" "${WHEELS}" "${STRUCT_TOKENIZER}" "${TMALIGN_BIN}" "${LAUNCHER}"; do
  [[ -e "${path}" ]] || { echo "required path does not exist: ${path}" >&2; exit 2; }
done
[[ ! -e "${OUTPUT_DIR}/submission.started" ]] || {
  echo "refusing reused output directory: ${OUTPUT_DIR}" >&2
  exit 2
}
mkdir -p "${OUTPUT_DIR}"

export ROOT IMAGE MODEL_PATH="${MODEL}" TRAIN_DATASET="${TRAIN}" VAL_DATASET="${VAL}"
export REWARD_FILE="${REWARD}" DPLM2_REWARD_PLUGIN_DIR="${PLUGIN}" DEPS_WHEEL_DIR="${WHEELS}"
export TOKPRO_ROOT DPLM_ROOT STRUCT_TOKENIZER TMALIGN_BIN OUTPUT_DIR JOB_NAME
export MAX_RESPONSE_LENGTH TRAIN_BATCH_SIZE VAL_BATCH_SIZE ROLLOUT_N MICRO_BATCH PPO_MINI_BATCH_SIZE BALANCE_BATCH
export FSDP_SIZE GPU_PER_NODE NNODES REPLICAS REWARD_WORKERS
export PPO_MAX_TOKEN_LEN_PER_GPU LOG_PROB_MAX_TOKEN_LEN_PER_GPU ROLLOUT_TEMPERATURE ROLLOUT_TOP_P
export ROLLOUT_GPU_MEMORY_UTILIZATION="${VLLM_GPU_UTIL}" ROLLOUT_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_BATCHED_TOKENS}"
export ROLLOUT_MAX_NUM_SEQS="${VLLM_MAX_SEQS}" ROLLOUT_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN}"
export VLLM_ENFORCE_EAGER VLLM_FREE_CACHE_ENGINE VLLM_ENABLE_PREFIX_CACHING VLLM_ASYNC_SCHEDULING
export RAY_IFACE NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_GID_INDEX NCCL_IB_TC NCCL_IB_DISABLE NCCL_DEBUG NCCL_DEBUG_SUBSYS
export DPLM2_DECODE_ONLY_STUB_ESM="${DPLM2_DECODE_ONLY_STUB_ESM:-1}" DPLM2_REWARD_EAGER_INIT="${DPLM2_REWARD_EAGER_INIT:-1}"
export REF_MODE="${REF_MODE:-gt_decode}" DPLM2_DECODE_CACHE_SIZE DPLM2_TMALIGN_WORKERS
export LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-100}" VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-false}" RJOB_PRIORITY
export PYTHONPATH="${ROOT}:${ROOT}/examples/mupo:${TOKPRO_ROOT}/dplm2:${DPLM_ROOT}/src:${DPLM_ROOT}/vendor/openfold"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/usr/local/nvidia/lib64}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1 VERL_CUSTOM_REWARD_TORCH_THREADS=1
export TEST_FREQ SAVE_FREQ MAX_CKPT LR_MAX

echo "submitting 27B C5P ${TOTAL_GPUS}-GPU GRPO (${REPLICAS} replicas x ${GPU_PER_NODE} GPUs, reward_workers=${REWARD_WORKERS}): job_name=${JOB_NAME} output=${OUTPUT_DIR} priority=${RJOB_PRIORITY}"
echo "gradient_responses=${GRADIENT_RESPONSES} (${TRAIN_BATCH_SIZE} prompts x rollout_n=${ROLLOUT_N}); ppo_mini_batch=${PPO_MINI_BATCH_SIZE}"
echo "trainer.total_epochs=3 ; TEST_FREQ=${TEST_FREQ} ; SAVE_FREQ=${SAVE_FREQ} ; MAX_CKPT=${MAX_CKPT} ; LR_MAX=${LR_MAX}"
exec bash "${LAUNCHER}"
