#!/usr/bin/env bash
set -euo pipefail

# Native GRPO launcher for the 4B C5P model with exactly
# 256 sampled responses per gradient step.  This is a dedicated entry point:
# existing 8-GPU/16-GPU scripts are intentionally not modified here.
. /etc/profile.d/ssh-init.sh 2>/dev/null || true

[[ "${1:-}" == "--submit-rjob" || "${1:-}" == "" ]] || {
  echo "usage: $0 [--submit-rjob]" >&2
  exit 2
}
LOCAL_MODE=0; [[ "${1:-}" == "" ]] && LOCAL_MODE=1

ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
#MODEL="${MODEL:-/mnt/shared-storage-user/ai4sreason/wangaoran/ckpts/scireasoner2/qwen3.5-27B-dplm2-formatC5P-task1-first25pct-128gpu-3ep-20260814/hf-exports/checkpoint-5440}"
MODEL="${MODEL:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/ckpts/checkpoint-33960}"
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
# TOTAL_TRAINING_STEPS, when set, takes precedence over total_epochs.  The
# validation controls make it possible to evaluate a deterministic prefix of
# the cameo22 validation file before training starts.
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-16}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-false}"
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
# Keep local smoke tests on an explicitly chosen Ray port.  The native
# launcher receives these values through the exported environment; rjob users
# can override them when several jobs share a worker.
RAY_PORT="${RAY_PORT:-6379}"
RAY_TEMP_DIR="${RAY_TEMP_DIR:-}"
# Select a usable interface on both pod workers (usually eth0) and bare-metal
# hosts (often bond0).  Leave HCA/GID/TC unset by default so NCCL can choose
# the topology; callers can still override these knobs explicitly.
# Interface names belong to the worker, not the development host.  Resolve a
# name only for direct local execution; for --submit-rjob leave it empty so the
# native worker wrapper can select bond0/eth0/default-route correctly inside
# the image.  Otherwise a Mac submit host would forward its guessed ``eth0``
# to a worker that only has ``bond0``.
if [[ -z "${RAY_IFACE:-}" && "${LOCAL_MODE}" == "1" ]] && command -v ip >/dev/null 2>&1; then
  if ip link show dev bond0 >/dev/null 2>&1; then
    RAY_IFACE=bond0
  elif ip link show dev eth0 >/dev/null 2>&1; then
    RAY_IFACE=eth0
  fi
fi
NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${RAY_IFACE}}"
GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${RAY_IFACE}}"
NCCL_IB_HCA="${NCCL_IB_HCA:-}"
NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-}"
NCCL_IB_TC="${NCCL_IB_TC:-}"
NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET}"
RJOB_PRIORITY="${RJOB_PRIORITY:-5}"
RJOB_DRY_RUN="${RJOB_DRY_RUN:-0}"
DPLM2_DECODE_CACHE_SIZE="${DPLM2_DECODE_CACHE_SIZE:-16}"
DPLM2_TMALIGN_WORKERS="${DPLM2_TMALIGN_WORKERS:-4}"
# Megatron parallelism (and matching vLLM rollout parallelism).
TP="${TP:-4}"
PP="${PP:-1}"
GEN_TP="${GEN_TP:-${TP}}"
GPU_PER_NODE="${GPU_PER_NODE:-4}"
NNODES="${NNODES:-1}"
REPLICAS="${REPLICAS:-${NNODES}}"
# rjob admission only permits hostNetwork for an 8-GPU task.  The 4-GPU
# TP=4 smoke configuration therefore uses the regular pod network; the native
# launcher derives the Ray IP from that network.  Set RJOB_HOST_NETWORK=true
# only on a platform that explicitly permits it for the requested GPU count.
RJOB_HOST_NETWORK="${RJOB_HOST_NETWORK:-}"
if [[ -z "${RJOB_HOST_NETWORK}" ]]; then
  if (( GPU_PER_NODE == 8 )); then RJOB_HOST_NETWORK=true; else RJOB_HOST_NETWORK=false; fi
fi
case "${RJOB_HOST_NETWORK}" in
  true|false) ;;
  *) echo "RJOB_HOST_NETWORK must be true or false: ${RJOB_HOST_NETWORK}" >&2; exit 2 ;;
esac
if [[ "${RJOB_HOST_NETWORK}" == "true" && "${GPU_PER_NODE}" -ne 8 ]]; then
  echo "rjob policy allows --host-network=true only when --gpu=8; got --gpu=${GPU_PER_NODE}. Set RJOB_HOST_NETWORK=false or use GPU_PER_NODE=8." >&2
  exit 2
fi
# Explicitly pin this launcher to NNODES replicas x GPU_PER_NODE GPUs.  The
# FSDP wrapper is unnecessary (and incompatible with the current MCore build)
# when TP/PP already consume the whole world, so disable it automatically for
# the single-node TP=4 smoke/training configuration.  Set
# USE_MEGATRON_FSDP=true to opt in for a real DP>1 run.
FSDP_SIZE="${FSDP_SIZE:-${GPU_PER_NODE}}"
TOTAL_MODEL_PARALLEL_SIZE="$((TP * PP))"
TOTAL_WORLD_SIZE="$((GPU_PER_NODE * NNODES))"
(( TOTAL_WORLD_SIZE % TOTAL_MODEL_PARALLEL_SIZE == 0 )) || {
  echo "world size ${TOTAL_WORLD_SIZE} is not divisible by TP*PP=${TOTAL_MODEL_PARALLEL_SIZE}" >&2
  exit 2
}
DATA_PARALLEL_SIZE="$((TOTAL_WORLD_SIZE / TOTAL_MODEL_PARALLEL_SIZE))"
if [[ -z "${USE_MEGATRON_FSDP:-}" ]]; then
  if (( DATA_PARALLEL_SIZE > 1 )); then USE_MEGATRON_FSDP=true; else USE_MEGATRON_FSDP=false; fi
fi
TOTAL_GPUS="$((GPU_PER_NODE * NNODES))"
TEST_FREQ="${TEST_FREQ:-20}"
SAVE_FREQ="${SAVE_FREQ:-10}"
MAX_CKPT="${MAX_CKPT:-1}"
LR_MAX="${LR_MAX:-2e-6}"
# RewardLoopWorker actors are colocated with the training pods and do not
# reserve a Ray GPU resource.  One worker per visible GPU is the safe default:
# the reward-loop device assignment then round-robins decoders instead of
# putting every decoder on cuda:0.  Override this explicitly for a different
# CPU/GPU throughput trade-off.
REWARD_WORKERS="${REWARD_WORKERS:-${TOTAL_GPUS}}"
GRADIENT_RESPONSES="$((TRAIN_BATCH_SIZE * ROLLOUT_N))"
[[ "${GRADIENT_RESPONSES}" -eq 256 ]] || {
  echo "expected exactly 256 responses/gradient step, got ${GRADIENT_RESPONSES} (= ${TRAIN_BATCH_SIZE} x ${ROLLOUT_N})" >&2
  exit 2
}
STAMP="$(date +%Y%m%d-%H%M%S)"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/RL-${TOTAL_GPUS}GPU/grpo-4b-c5p-${TOTAL_GPUS}gpu-tp${TP}-grad256-${STAMP}}"
JOB_NAME="${JOB_NAME:-stable-grpo-c5p-4b-tp${TP}-fsdp${FSDP_SIZE}-${REPLICAS}x${GPU_PER_NODE}gpu-${STAMP}}"
LAUNCHER="${ROOT}/examples/grpo_trainer/rjob_train_c5p_4b_native_Megatron.sh"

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
export FSDP_SIZE TP PP GEN_TP GPU_PER_NODE NNODES REPLICAS REWARD_WORKERS USE_MEGATRON_FSDP RJOB_HOST_NETWORK RJOB_DRY_RUN
export PPO_MAX_TOKEN_LEN_PER_GPU LOG_PROB_MAX_TOKEN_LEN_PER_GPU ROLLOUT_TEMPERATURE ROLLOUT_TOP_P
export ROLLOUT_GPU_MEMORY_UTILIZATION="${VLLM_GPU_UTIL}" ROLLOUT_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_BATCHED_TOKENS}"
export ROLLOUT_MAX_NUM_SEQS="${VLLM_MAX_SEQS}" ROLLOUT_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN}"
export VLLM_ENFORCE_EAGER VLLM_FREE_CACHE_ENGINE VLLM_ENABLE_PREFIX_CACHING VLLM_ASYNC_SCHEDULING
export RAY_IFACE RAY_PORT RAY_TEMP_DIR NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_GID_INDEX NCCL_IB_TC NCCL_IB_DISABLE NCCL_DEBUG NCCL_DEBUG_SUBSYS
export DPLM2_DECODE_ONLY_STUB_ESM="${DPLM2_DECODE_ONLY_STUB_ESM:-1}" DPLM2_REWARD_EAGER_INIT="${DPLM2_REWARD_EAGER_INIT:-1}"
export REF_MODE="${REF_MODE:-gt_decode}" DPLM2_DECODE_CACHE_SIZE DPLM2_TMALIGN_WORKERS
export LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-100}" VAL_BEFORE_TRAIN RJOB_PRIORITY
export VAL_MAX_SAMPLES TOTAL_TRAINING_STEPS
export PYTHONPATH="${ROOT}:${ROOT}/examples/mupo:${TOKPRO_ROOT}/dplm2:${DPLM_ROOT}/src:${DPLM_ROOT}/vendor/openfold"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/usr/local/nvidia/lib64}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1 VERL_CUSTOM_REWARD_TORCH_THREADS=1
# sitecustomize is on PYTHONPATH when the rjob CLI is launched.  Keep the
# Qwen-specific patch disabled on the host (which may not have transformers);
# rjob_train_c5p_4b_native_Megatron.sh injects it inside the image.  Local
# execution still enables it before importing the model.
if [[ "${LOCAL_MODE}" == "1" ]]; then
  export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}" VERL_QWEN35_EAGER_KERNELS="${VERL_QWEN35_EAGER_KERNELS:-1}"
else
  export USE_HUB_KERNELS=0 VERL_QWEN35_EAGER_KERNELS=0
fi
export TEST_FREQ SAVE_FREQ MAX_CKPT LR_MAX

echo "submitting 4B C5P ${TOTAL_GPUS}-GPU GRPO (TP=${TP}, PP=${PP}, DP=${DATA_PARALLEL_SIZE}, Megatron-FSDP=${USE_MEGATRON_FSDP}, rollout TP=${GEN_TP}; ${REPLICAS} replicas x ${GPU_PER_NODE} GPUs, reward_workers=${REWARD_WORKERS}, host_network=${RJOB_HOST_NETWORK}): job_name=${JOB_NAME} output=${OUTPUT_DIR} priority=${RJOB_PRIORITY}"
echo "gradient_responses=${GRADIENT_RESPONSES} (${TRAIN_BATCH_SIZE} prompts x rollout_n=${ROLLOUT_N}); ppo_mini_batch=${PPO_MINI_BATCH_SIZE}"
echo "trainer.total_epochs=3 ; total_training_steps=${TOTAL_TRAINING_STEPS:-derived} ; val_before_train=${VAL_BEFORE_TRAIN} ; val_max_samples=${VAL_MAX_SAMPLES} ; TEST_FREQ=${TEST_FREQ} ; SAVE_FREQ=${SAVE_FREQ} ; MAX_CKPT=${MAX_CKPT} ; LR_MAX=${LR_MAX}"

echo "LOCAL_MODE=${LOCAL_MODE}"
if [[ "${LOCAL_MODE}" == "1" ]]; then
  exec env NNODES=1 REPLICAS=1 GPU_PER_NODE="${GPU_PER_NODE:-${TP:-$(nvidia-smi -L 2>/dev/null | wc -l)}}" RAY_PORT="${RAY_PORT}" RAY_TEMP_DIR="${RAY_TEMP_DIR}" bash "${LAUNCHER}" --local
else
  exec bash "${LAUNCHER}" --submit-rjob
fi
