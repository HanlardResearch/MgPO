#!/usr/bin/env bash
set -euo pipefail

# Canonical 4B Megatron/verl smoke launcher.
#
# The defaults intentionally describe a bounded diagnostic run (10 optimizer
# steps and a 10-example validation pass before training).  Every value is an
# environment override so the same entry point can be promoted to a longer
# run without editing this file.  Use --submit-rjob on the login/development
# machine, or --local inside a worker that already has the shared mounts.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd -- "${SCRIPT_DIR}/../.." && pwd)}"
MODE="${1:---submit-rjob}"
case "${MODE}" in
  --submit-rjob|--local) ;;
  --help|-h)
    sed -n '1,18p' "$0"
    echo "usage: $0 [--submit-rjob|--local]"
    exit 0
    ;;
  *)
    echo "usage: $0 [--submit-rjob|--local]" >&2
    exit 2
    ;;
esac

FOLDING="${ROOT}/examples/grpo_trainer/folding/run4b_grpo_c5p_Ngpu_grad256_magetron.sh"
[[ -f "${FOLDING}" ]] || {
  echo "4B folding launcher not found: ${FOLDING}" >&2
  exit 2
}

# Shared paths used by the rjob image.  Override these when the model or
# dataset lives in a different project directory.
MODEL="${MODEL:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/ckpts/checkpoint-33960}"
TRAIN="${TRAIN:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1.jsonl}"
VAL="${VAL:-${ROOT}/data/val.jsonl}"
REWARD="${REWARD:-${ROOT}/examples/mupo/dplm2_reward_c5p.py}"
PLUGIN="${PLUGIN:-/mnt/shared-storage-user/ai4sreason/zhanghan2/test_esm/dplm/rest}"
WHEELS="${WHEELS:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-deps/wheels-py311-cu128}"
IMAGE="${IMAGE:-registry.h.pjlab.org.cn/ailab-ai4sdata/modelscope-swift:ubuntu22.04-cuda12.8.1-py311-torch2.10.0-vllm0.17.1-modelscope1.34.0-swift4.1.0_esm_dplm}"
TOKPRO_ROOT="${TOKPRO_ROOT:-/mnt/shared-storage-user/ai4sreason/wangaoran/Tok-PRO}"
DPLM_ROOT="${DPLM_ROOT:-${TOKPRO_ROOT}/external/dplm}"
STRUCT_TOKENIZER="${STRUCT_TOKENIZER:-/mnt/shared-storage-user/ai4sreason/wangaoran/airkingbd_struct_tokenizer_local_path_20260510}"
TMALIGN_BIN="${TMALIGN_BIN:-/mnt/shared-storage-user/ai4sreason/scireason_2/data/evals/scireasoner2/qwen35_dplm2_oracleaa_matched_20260716/cameo22/structure_metrics/checkpoint_roots/clean_maskaa_lr4e4_c1985_oracleaa/bin/TMalign}"

# Topology: one H200 worker with TP=4 for this smoke test.  For a multi-node
# production run set GPU_PER_NODE, NNODES, REPLICAS, TP and PP together and
# keep world_size divisible by TP*PP.
TP="${TP:-4}"
PP="${PP:-1}"
GEN_TP="${GEN_TP:-${TP}}"
GPU_PER_NODE="${GPU_PER_NODE:-4}"
NNODES="${NNODES:-1}"
REPLICAS="${REPLICAS:-${NNODES}}"
FSDP_SIZE="${FSDP_SIZE:-${GPU_PER_NODE}}"
USE_MEGATRON_FSDP="${USE_MEGATRON_FSDP:-false}"
for topology_value in TP PP GEN_TP GPU_PER_NODE NNODES REPLICAS; do
  [[ "${!topology_value}" =~ ^[1-9][0-9]*$ ]] || {
    echo "${topology_value} must be a positive integer: ${!topology_value}" >&2
    exit 2
  }
done
(( REPLICAS == NNODES )) || {
  echo "REPLICAS (${REPLICAS}) must equal NNODES (${NNODES}) for the native Ray topology" >&2
  exit 2
}
WORLD_SIZE="$((GPU_PER_NODE * NNODES))"
MODEL_PARALLEL_SIZE="$((TP * PP))"
(( WORLD_SIZE % MODEL_PARALLEL_SIZE == 0 )) || {
  echo "world size ${WORLD_SIZE} is not divisible by TP*PP=${MODEL_PARALLEL_SIZE}" >&2
  exit 2
}

# A short, deterministic run.  Increase the response/token limits together
# for a real experiment; see megatron-verl 训练启动命令.md.
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-10}"
ROLLOUT_N="${ROLLOUT_N:-8}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
MICRO_BATCH="${MICRO_BATCH:-1}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-256}"
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-2048}"
LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-2048}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-10}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-true}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-10}"
TEST_FREQ="${TEST_FREQ:-100000}"
SAVE_FREQ="${SAVE_FREQ:-100000}"
MAX_CKPT="${MAX_CKPT:-0}"
LR_MAX="${LR_MAX:-2e-6}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-1}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-0.95}"

# vLLM and reward-loop memory controls for a 4-GPU H200 smoke test.
VLLM_ENABLE_PREFIX_CACHING="${VLLM_ENABLE_PREFIX_CACHING:-true}"
VLLM_MAX_BATCHED_TOKENS="${VLLM_MAX_BATCHED_TOKENS:-4096}"
VLLM_MAX_SEQS="${VLLM_MAX_SEQS:-8}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-2048}"
VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.20}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-true}"
VLLM_FREE_CACHE_ENGINE="${VLLM_FREE_CACHE_ENGINE:-true}"
VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING:-true}"
# One decoder per visible GPU keeps the structural reward model from piling
# up on cuda:0.  Set REWARD_WORKERS=1 deliberately only for a tiny debug run.
REWARD_WORKERS="${REWARD_WORKERS:-${WORLD_SIZE}}"

# Runtime/dependency settings.  The rjob launcher installs the pinned wheels
# on each replica; these variables are forwarded by the folding wrapper.
JOB_STAMP="$(date +%Y%m%d-%H%M%S)"
JOB_NAME="${JOB_NAME:-debug-4b-megatron-tp${TP}-rjob-${JOB_STAMP}}"
RAY_PORT="${RAY_PORT:-6401}"
RAY_TEMP_DIR="${RAY_TEMP_DIR:-/tmp/ray-megatron-4b-tp4-${JOB_STAMP}}"
# Do not guess the network interface on the development host.  A submit shell
# commonly runs on a Mac (where ``eth0`` does not exist), while the rjob worker
# may expose ``bond0`` or a pod-specific interface.  An empty value is
# resolved inside the worker by rjob_train_c5p_4b_native_Megatron.sh.
RAY_IFACE="${RAY_IFACE:-}"
NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${RAY_IFACE}}"
GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${RAY_IFACE}}"
NCCL_IB_HCA="${NCCL_IB_HCA:-}"
NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-}"
NCCL_IB_TC="${NCCL_IB_TC:-}"
NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-0}"
NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((GPU_PER_NODE - 1)))}"
RJOB_PRIORITY="${RJOB_PRIORITY:-5}"
RJOB_DRY_RUN="${RJOB_DRY_RUN:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/debug-4b-tp${TP}-10step-${JOB_STAMP}}"

export ROOT MODEL TRAIN VAL REWARD PLUGIN WHEELS IMAGE TOKPRO_ROOT DPLM_ROOT
export STRUCT_TOKENIZER TMALIGN_BIN TP PP GEN_TP GPU_PER_NODE NNODES REPLICAS
export FSDP_SIZE USE_MEGATRON_FSDP TRAIN_BATCH_SIZE VAL_BATCH_SIZE ROLLOUT_N
export PPO_MINI_BATCH_SIZE MICRO_BATCH MAX_RESPONSE_LENGTH
export PPO_MAX_TOKEN_LEN_PER_GPU LOG_PROB_MAX_TOKEN_LEN_PER_GPU
export TOTAL_TRAINING_STEPS VAL_BEFORE_TRAIN VAL_MAX_SAMPLES TEST_FREQ SAVE_FREQ MAX_CKPT
export LR_MAX LR_WARMUP_STEPS ROLLOUT_TEMPERATURE ROLLOUT_TOP_P REWARD_WORKERS
export VLLM_ENABLE_PREFIX_CACHING VLLM_MAX_BATCHED_TOKENS VLLM_MAX_SEQS VLLM_MAX_MODEL_LEN
export VLLM_GPU_UTIL VLLM_ENFORCE_EAGER VLLM_FREE_CACHE_ENGINE VLLM_ASYNC_SCHEDULING
export RAY_PORT RAY_TEMP_DIR RAY_IFACE NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME
export NCCL_IB_HCA NCCL_IB_GID_INDEX NCCL_IB_TC NCCL_CROSS_NIC NCCL_IB_DISABLE
export NCCL_DEBUG NCCL_DEBUG_SUBSYS CUDA_VISIBLE_DEVICES JOB_NAME OUTPUT_DIR RJOB_PRIORITY RJOB_DRY_RUN
export WANDB_MODE="${WANDB_MODE:-offline}" DO_NOT_TRACK="${DO_NOT_TRACK:-1}"
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES:-1}"
export VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1 VERL_CUSTOM_REWARD_TORCH_THREADS=1
export DPLM2_DECODE_ONLY_STUB_ESM="${DPLM2_DECODE_ONLY_STUB_ESM:-1}"
export DPLM2_REWARD_EAGER_INIT="${DPLM2_REWARD_EAGER_INIT:-1}"
export REF_MODE="${REF_MODE:-gt_decode}"
export DPLM2_DECODE_CACHE_SIZE="${DPLM2_DECODE_CACHE_SIZE:-16}"
export DPLM2_TMALIGN_WORKERS="${DPLM2_TMALIGN_WORKERS:-4}"
# Do not activate the repository's sitecustomize on the development host: the
# rjob CLI runs with this PYTHONPATH before the container starts, while the
# host may not have transformers installed.  The native rjob command below
# explicitly injects VERL_QWEN35_EAGER_KERNELS=1 inside each worker image.
if [[ "${MODE}" == "--local" ]]; then
  export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}" VERL_QWEN35_EAGER_KERNELS="${VERL_QWEN35_EAGER_KERNELS:-1}"
else
  export USE_HUB_KERNELS=0 VERL_QWEN35_EAGER_KERNELS=0
fi
export VLLM_NO_USAGE_STATS="${VLLM_NO_USAGE_STATS:-1}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

echo "4B Megatron launch: mode=${MODE} world=${WORLD_SIZE} TP=${TP} PP=${PP} DP=$((WORLD_SIZE / MODEL_PARALLEL_SIZE)) reward_workers=${REWARD_WORKERS}"
echo "10-step diagnostic: val_before_train=${VAL_BEFORE_TRAIN} val_max_samples=${VAL_MAX_SAMPLES} output=${OUTPUT_DIR}"
echo "ray=${RAY_IFACE:-auto}:${RAY_PORT} nccl_ib_disable=${NCCL_IB_DISABLE} cuda=${CUDA_VISIBLE_DEVICES}"

if [[ "${MODE}" == "--local" ]]; then
  # The folding wrapper interprets an empty argument as local mode.
  exec bash "${FOLDING}"
fi
exec bash "${FOLDING}" --submit-rjob
