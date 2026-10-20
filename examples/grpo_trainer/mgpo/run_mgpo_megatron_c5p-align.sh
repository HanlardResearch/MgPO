#!/usr/bin/env bash
set -euo pipefail

MODE="${1:---submit-rjob}"
[[ "${MODE}" == "--submit-rjob" || "${MODE}" == "--local" ]] || { echo "usage: $0 [--submit-rjob|--local]" >&2; exit 2; }
# Avoid loading examples/mupo/sitecustomize in the development-host Python
# process used by `rjob submit`; the worker image receives the eager-kernel
# flag explicitly in the embedded command below.
#if [[ "${MODE}" == "--submit-rjob" ]]; then
#  export VERL_QWEN35_EAGER_KERNELS=0 USE_HUB_KERNELS=0
#fi

# Multi-node native GRPO launcher.  --gpu is per replica; NNODES/REPLICAS
# replicas with eight GPUs each are used.  One replica is elected as the
# trainer/head on shared storage and the others join as Ray workers.
ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
DEPS_WHEEL_DIR="${DEPS_WHEEL_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-deps/wheels-py311-cu128}"
# The Python 3.11 worker image does not include NVIDIA Megatron-Bridge.  Keep
# the exact compatible wheels beside the shared dependency cache so every
# fresh rjob replica installs the same bridge stack (the bridge wheel metadata
# advertises Python >=3.12, hence --ignore-requires-python below).
MEGATRON_BRIDGE_WHEEL="${MEGATRON_BRIDGE_WHEEL:-${DEPS_WHEEL_DIR%/*}/megatron_bridge-0.4.2-py3-none-any.whl}"
MODEL_OPT_WHEEL="${MODEL_OPT_WHEEL:-${DEPS_WHEEL_DIR%/*}/nvidia_modelopt-0.46.0-py3-none-any.whl}"
PULP_WHEEL="${PULP_WHEEL:-${DEPS_WHEEL_DIR%/*}/pulp-3.3.2-py3-none-any.whl}"
IMAGE="${IMAGE:-registry.h.pjlab.org.cn/ailab-ai4sdata/modelscope-swift:ubuntu22.04-cuda12.8.1-py311-torch2.10.0-vllm0.17.1-modelscope1.34.0-swift4.1.0_esm_dplm}"
# Self-contained defaults.  Set MODEL_SIZE=4b for the validated 4B smoke
# topology, or MODEL_SIZE=27b (the default) for the 27B TP=8 topology.  Every
# value remains overridable from the environment for rlaunch/rjob.
MODEL_SIZE="${MODEL_SIZE:-27b}"
if [[ "${MODEL_SIZE}" == "4b" ]]; then
  MODEL_PATH="${MODEL_PATH:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/ckpts/checkpoint-33960}"
  GPU_PER_NODE="${GPU_PER_NODE:-4}"; TP="${TP:-4}"; NNODES="${NNODES:-1}"
  FSDP_SIZE="${FSDP_SIZE:-4}"; USE_MEGATRON_FSDP="${USE_MEGATRON_FSDP:-false}"
else
  MODEL_PATH="${MODEL_PATH:-/mnt/shared-storage-user/ai4sreason/wangaoran/ckpts/scireasoner2/qwen3.5-27B-dplm2-formatC5P-task1-first25pct-128gpu-3ep-20260814/hf-exports/checkpoint-5440}"
  GPU_PER_NODE="${GPU_PER_NODE:-8}"; TP="${TP:-8}"; NNODES="${NNODES:-1}"
  FSDP_SIZE="${FSDP_SIZE:-8}"; USE_MEGATRON_FSDP="${USE_MEGATRON_FSDP:-false}"
fi
#TRAIN_DATASET="${TRAIN_DATASET:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1.jsonl}"
# same data on ai4sreason
TRAIN_DATASET="${TRAIN_DATASET:-/mnt/shared-storage-user/ai4sreason/zhanghan2/datasets/minx_lca06_hitv11topP20v1.jsonl}"
VAL_DATASET="${VAL_DATASET:-${ROOT}/data/val.jsonl}"
# 4B checkpoint 是 C5 格式（无 pLDDT token），27B 是 C5P 格式（DPLM2+pLDDT 配对）
if [[ "${MODEL_SIZE}" == "4b" ]]; then
  REWARD_FILE="${REWARD_FILE:-${ROOT}/examples/mupo/dplm2_reward.py}"
else
  REWARD_FILE="${REWARD_FILE:-${ROOT}/examples/mupo/dplm2_reward_c5p.py}"
fi
DPLM2_REWARD_PLUGIN_DIR="${DPLM2_REWARD_PLUGIN_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/test_esm/dplm/rest}"
TOKPRO_ROOT="${TOKPRO_ROOT:-/mnt/shared-storage-user/ai4sreason/wangaoran/Tok-PRO}"
DPLM_ROOT="${DPLM_ROOT:-${TOKPRO_ROOT}/external/dplm}"
STRUCT_TOKENIZER="${STRUCT_TOKENIZER:-/mnt/shared-storage-user/ai4sreason/wangaoran/airkingbd_struct_tokenizer_local_path_20260510}"
TMALIGN_BIN="${TMALIGN_BIN:-/mnt/shared-storage-user/ai4sreason/scireason_2/data/evals/scireasoner2/qwen35_dplm2_oracleaa_matched_20260716/cameo22/structure_metrics/checkpoint_roots/clean_maskaa_lr4e4_c1985_oracleaa/bin/TMalign}"
JOB_STAMP="${JOB_STAMP:-$(date +%Y%m%d-%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/MGPO-outpus/${MODEL_SIZE}-megatron-${JOB_STAMP}}"
PYTHONPATH="${PYTHONPATH:-${ROOT}:${ROOT}/examples/mupo:${TOKPRO_ROOT}/dplm2:${DPLM_ROOT}/src:${DPLM_ROOT}/vendor/openfold}"
LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/usr/local/nvidia/lib64}"
PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS="${VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS:-1}"
VERL_CUSTOM_REWARD_TORCH_THREADS="${VERL_CUSTOM_REWARD_TORCH_THREADS:-1}"
# Each reward worker scores lDDT and TM-align as two passes over its rows; the second pass reuses the
# first pass's decoded structures only if the shared decode cache holds a whole worker chunk
# (rows per reward worker plus reference structures).  32 made every structure decode twice.
DPLM2_DECODE_CACHE_SIZE="${DPLM2_DECODE_CACHE_SIZE:-4096}"
# torch.compile the DPLM2 structure decoder in each reward worker (examples/mupo/dplm2_reward.py).
# Costs ~2.5 min of compilation per worker at the first scoring call and falls back to eager on any compile
# error; set 0 for eager decoding.
DPLM2_DECODE_COMPILE="${DPLM2_DECODE_COMPILE:-1}"
# Share the torch inductor compile cache across pods: compile=1 pays the ~2.5min
# warmup only once per code version, not on every fresh pod first step.
TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/.torch-inductor-cache}"
# Batch decoding requires the matching plugins; the dedicated wrapper selects them.
# Batch decode chunk size for the structural reward.  Batch decode does not speed up
# the colocated H200 path, but a modest chunk bounds peak memory (8 is the verified-safe
# setting; 16 OOMed before empty_cache was added).
DPLM2_DECODE_BATCH_SIZE="${DPLM2_DECODE_BATCH_SIZE:-8}"
DPLM2_DECODE_MAX_PAIR_TOKENS="${DPLM2_DECODE_MAX_PAIR_TOKENS:-1000000}"
VERL_REWARD_STRUCTURE_COST_POWER="${VERL_REWARD_STRUCTURE_COST_POWER:-0}"
MGPO_INCREMENTAL_ANCHOR_RESCORE="${MGPO_INCREMENTAL_ANCHOR_RESCORE:-false}"
# Opt-in switches of the narrowed old-log-prob pass and the fused structural reward; the defaults keep the
# behaviour above.  Narrowing only takes effect with PAD_BSHD_TO_MINIBATCH_MAX=false (see
# RayPPOTrainer._old_log_prob_rows), and the fused reward needs the plugins in examples/mupo/dplm2_plugins.
PAD_BSHD_TO_MINIBATCH_MAX="${PAD_BSHD_TO_MINIBATCH_MAX:-true}"
MGPO_NARROW_OLD_LOG_PROB="${MGPO_NARROW_OLD_LOG_PROB:-0}"
MGPO_VERIFY_OLD_LOG_PROB_ROWS="${MGPO_VERIFY_OLD_LOG_PROB_ROWS:-0}"
DPLM2_FUSED_STRUCT="${DPLM2_FUSED_STRUCT:-0}"
DPLM2_LDDT_DEVICE="${DPLM2_LDDT_DEVICE:-cpu}"
DPLM2_STAGE_TIMING="${DPLM2_STAGE_TIMING:-0}"
MODEL_PATH="${MODEL_PATH:?MODEL_PATH is required}"
TRAIN_DATASET="${TRAIN_DATASET:?TRAIN_DATASET is required}"
VAL_DATASET="${VAL_DATASET:?VAL_DATASET is required}"
OUTPUT_DIR="${OUTPUT_DIR:?OUTPUT_DIR is required}"
REWARD_FILE="${REWARD_FILE:?REWARD_FILE is required}"
DPLM2_REWARD_PLUGIN_DIR="${DPLM2_REWARD_PLUGIN_DIR:?DPLM2_REWARD_PLUGIN_DIR is required}"
TOKPRO_ROOT="${TOKPRO_ROOT:?TOKPRO_ROOT is required}"
DPLM_ROOT="${DPLM_ROOT:?DPLM_ROOT is required}"
STRUCT_TOKENIZER="${STRUCT_TOKENIZER:?STRUCT_TOKENIZER is required}"
TMALIGN_BIN="${TMALIGN_BIN:?TMALIGN_BIN is required}"
TEST_FREQ="${TEST_FREQ:-20}"
SAVE_FREQ="${SAVE_FREQ:-10}"
MAX_CKPT="${MAX_CKPT:-1}"
# Build the visible-device list after GPU_PER_NODE is known.  The old fixed
# 0..7 default was harmless on an 8-GPU pod but exposed nonexistent devices on
# the 4-GPU debug worker and made colocated reward actors ambiguous.
CUDA_DEVICE_LIST="${CUDA_DEVICE_LIST:-}"
PRIORITY="${RJOB_PRIORITY:-5}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-16}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-6784}"
FSDP_SIZE="${FSDP_SIZE:-16}"
USE_MEGATRON_FSDP="${USE_MEGATRON_FSDP:-false}"
# Megatron parallelism: use all eight GPUs in each node for tensor parallelism.
TP="${TP:-8}"
PP="${PP:-1}"
# Keep rollout TP independently overridable while defaulting to the actor TP.
GEN_TP="${GEN_TP:-${TP}}"
GPU_PER_NODE="${GPU_PER_NODE:-8}"
NNODES="${NNODES:-2}"
REPLICAS="${REPLICAS:-${NNODES}}"
# The rjob admission policy only permits hostNetwork on an 8-GPU task.  A
# 4-GPU TP=4 smoke task must use the normal pod network; Ray can still use the
# pod's eth0 address when hostNetwork is disabled.  Allow an explicit override
# for platforms with a different policy, but fail early instead of returning a
# webhook error after submission.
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
if [[ -z "${CUDA_DEVICE_LIST}" ]]; then
  CUDA_DEVICE_LIST=0
  for ((device_index = 1; device_index < GPU_PER_NODE; device_index++)); do
    CUDA_DEVICE_LIST+=",${device_index}"
  done
fi
# RewardLoopWorker is deliberately colocated with the training/rollout actors
# and therefore does not reserve a separate Ray GPU resource.  Tell Ray not to
# clear CUDA_VISIBLE_DEVICES for zero-GPU actors; the worker code pins each
# reward process to its assigned local slot.
RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES:-1}"
REWARD_WORKERS="${REWARD_WORKERS:-$((GPU_PER_NODE * REPLICAS))}"
ROLLOUT_N="${ROLLOUT_N:-8}"
MUPO_ENABLED="${MUPO_ENABLED:-true}"
MUPO_OBJECTIVE="${MUPO_OBJECTIVE:-mgpo}"
MUPO_STRATEGY="${MUPO_STRATEGY:-BatchCluster-QD}"
MUPO_ANCHOR_ONLY="${MUPO_ANCHOR_ONLY:-false}"
MGPO_USE_PSEUDO_IMPORTANCE="${MGPO_USE_PSEUDO_IMPORTANCE:-false}"
MGPO_GENERATIONS="${MGPO_GENERATIONS:-7}"
MGPO_MUTANTS_PER_GENERATION="${MGPO_MUTANTS_PER_GENERATION:-8}"
MGPO_MUTANT_LOSS_WEIGHT="${MGPO_MUTANT_LOSS_WEIGHT:-0.003}"
MGPO_RATIO_LOG_CAP="${MGPO_RATIO_LOG_CAP:-4.0}"
# The mutation process pool lives inside the single trainer process on the head pod, so size it by
# one pod rather than by the whole job (unlike REWARD_WORKERS, which spread across all replicas).
MGPO_MUTATION_WORKERS="${MGPO_MUTATION_WORKERS:-${GPU_PER_NODE}}"
POLICY_LOSS_MODE="${POLICY_LOSS_MODE:-mgpo}"
MICRO_BATCH="${MICRO_BATCH:-1}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-16}"
BALANCE_BATCH="${BALANCE_BATCH:-true}"
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-8192}"
LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-8192}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-0.95}"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.35}"
ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-8192}"
ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-8}"
ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-8192}"
# checkpoint-33960 declares endoftext as EOS although C5P uses im_end.
ROLLOUT_EOS_TOKEN_ID="${ROLLOUT_EOS_TOKEN_ID:-248046}"
VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING:-true}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-true}"
VLLM_FREE_CACHE_ENGINE="${VLLM_FREE_CACHE_ENGINE:-true}"
VLLM_ENABLE_PREFIX_CACHING="${VLLM_ENABLE_PREFIX_CACHING:-false}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-false}"
VAL_NUM_GENERATIONS="${VAL_NUM_GENERATIONS:-8}"
VAL_DO_SAMPLE="${VAL_DO_SAMPLE:-true}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-3}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-100}"
LR_MAX="${LR_MAX:-2e-6}"
TRAINER_USE_V1="${TRAINER_USE_V1:-false}"
TRAINER_MODE="${TRAINER_MODE:-sync}"
CHECKPOINT_SAVE_CONTENTS="${CHECKPOINT_SAVE_CONTENTS:-['hf_model']}"
# Megatron requires warmup_steps < decay_steps.  A short diagnostic run can
# otherwise inherit the production warmup (100) and fail before validation.
# Keep one warmup update for runs of ten steps or fewer when the inherited
# value is too large; normal multi-epoch runs are unchanged.
if [[ -n "${TOTAL_TRAINING_STEPS}" && "${TOTAL_TRAINING_STEPS}" =~ ^[1-9][0-9]*$ \
      && "${LR_WARMUP_STEPS}" =~ ^[0-9]+$ \
      && "${LR_WARMUP_STEPS}" -ge "${TOTAL_TRAINING_STEPS}" ]]; then
  if (( TOTAL_TRAINING_STEPS > 1 )); then LR_WARMUP_STEPS=1; else LR_WARMUP_STEPS=0; fi
  echo "short run: adjusted LR_WARMUP_STEPS=${LR_WARMUP_STEPS} for TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS}"
fi
# Ray uses a configurable port so independent local smoke tests can coexist
# with an already-running Ray session.  In an rjob all replicas inherit the
# same value from the submit environment.
RAY_PORT="${RAY_PORT:-6379}"
# ralunch is provisioned with 120 CPU cores for the colocated reward/data
# actors, while its local Ray session keeps the historical 96-core setting.
# Match that allocation only for rjob; do not alter the --local path.
RAY_NUM_CPUS="${RAY_NUM_CPUS:-120}"
# An optional short local temp directory keeps Ray's Unix socket names below
# the Linux 108-byte limit and prevents separate debug sessions from sharing
# /tmp/ray/session_latest.  It is intentionally empty by default so the
# normal rjob image keeps Ray's standard layout.
RAY_TEMP_DIR="${RAY_TEMP_DIR:-}"
# Optional NCCL/RDMA controls.  Leave HCA/interface empty to retain NCCL's
# topology discovery; set them in the submit shell once the node fabric is
# known.  CROSS_NIC=0 avoids mixing rails during this diagnostic run.
NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-}"
GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-}"
RAY_IFACE="${RAY_IFACE:-}"
NCCL_IB_HCA="${NCCL_IB_HCA:-mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7}"
NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
NCCL_IB_TC="${NCCL_IB_TC:-186}"
NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-}"
NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET}"
JOB_STAMP="$(date +%m%d-%H%M%S)"
JOB_NAME="${JOB_NAME:-mgpo-c5-${MODEL_SIZE}-tp${TP}-fsdp${FSDP_SIZE}-${REPLICAS}x${GPU_PER_NODE}gpu-${JOB_STAMP}}"
RJOB_DRY_RUN="${RJOB_DRY_RUN:-0}"

for path in "${ROOT}" "${MODEL_PATH}" "${TRAIN_DATASET}" "${VAL_DATASET}" "${REWARD_FILE}" \
  "${DPLM2_REWARD_PLUGIN_DIR}/dplm2_lddt_reward.py" "${DEPS_WHEEL_DIR}" "${STRUCT_TOKENIZER}" "${TMALIGN_BIN}"; do
  [[ -e "${path}" ]] || { echo "required path missing: ${path}" >&2; exit 2; }
done
[[ "${MUPO_OBJECTIVE}" == "mgpo" ]] || { echo "MGPO launcher requires MUPO_OBJECTIVE=mgpo" >&2; exit 2; }
[[ "${MUPO_STRATEGY}" == "BatchCluster-QD" ]] || { echo "MGPO requires MUPO_STRATEGY=BatchCluster-QD" >&2; exit 2; }
[[ "${MUPO_ENABLED}" == "true" ]] || { echo "MGPO launcher requires MUPO_ENABLED=true" >&2; exit 2; }
[[ "${MUPO_ANCHOR_ONLY}" == "false" ]] || { echo "MGPO requires MUPO_ANCHOR_ONLY=false" >&2; exit 2; }
[[ "${ROLLOUT_N}" == "8" ]] || { echo "MGPO requires ROLLOUT_N=8" >&2; exit 2; }
[[ "${MGPO_GENERATIONS}" == "7" && "${MGPO_MUTANTS_PER_GENERATION}" == "8" ]] || {
  echo "MGPO requires MGPO_GENERATIONS=7 and MGPO_MUTANTS_PER_GENERATION=8" >&2
  exit 2
}
[[ ! -e "${OUTPUT_DIR}/submission.started" ]] || { echo "refusing reused output: ${OUTPUT_DIR}" >&2; exit 2; }

# In local mode, emulate the rjob wrapper by executing its embedded container
# command directly on the current host.
if [[ "${MODE}" == "--local" ]]; then
  export VERL_ROOT="${ROOT}" MODEL_PATH TRAIN_DATASET VAL_DATASET DEPS_WHEEL_DIR OUTPUT_DIR REWARD_FILE JOB_NAME
  export PYTHONPATH LD_LIBRARY_PATH PYTORCH_ALLOC_CONF
  export VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS VERL_CUSTOM_REWARD_TORCH_THREADS VERL_REWARD_STRUCTURE_COST_POWER
  export MEGATRON_BRIDGE_WHEEL MODEL_OPT_WHEEL PULP_WHEEL
  export TOKPRO_ROOT DPLM_ROOT DPLM2_REWARD_PLUGIN_DIR STRUCT_TOKENIZER TMALIGN_BIN DPLM2_DECODE_CACHE_SIZE DPLM2_DECODE_COMPILE TORCHINDUCTOR_CACHE_DIR DPLM2_DECODE_BATCH_SIZE DPLM2_DECODE_MAX_PAIR_TOKENS MGPO_INCREMENTAL_ANCHOR_RESCORE
  export PAD_BSHD_TO_MINIBATCH_MAX MGPO_NARROW_OLD_LOG_PROB MGPO_VERIFY_OLD_LOG_PROB_ROWS DPLM2_FUSED_STRUCT DPLM2_LDDT_DEVICE DPLM2_STAGE_TIMING
  export TRAIN_BATCH_SIZE VAL_BATCH_SIZE VAL_MAX_SAMPLES TOTAL_TRAINING_STEPS MAX_RESPONSE_LENGTH FSDP_SIZE TP PP GEN_TP GPU_PER_NODE NNODES REPLICAS REWARD_WORKERS USE_MEGATRON_FSDP RAY_PORT RAY_TEMP_DIR RAY_NUM_CPUS RJOB_HOST_NETWORK TRAINER_USE_V1 TRAINER_MODE CHECKPOINT_SAVE_CONTENTS
  export ROLLOUT_N MICRO_BATCH PPO_MINI_BATCH_SIZE BALANCE_BATCH PPO_MAX_TOKEN_LEN_PER_GPU LOG_PROB_MAX_TOKEN_LEN_PER_GPU
  export MUPO_ENABLED MUPO_OBJECTIVE MUPO_STRATEGY MUPO_ANCHOR_ONLY MGPO_USE_PSEUDO_IMPORTANCE MGPO_GENERATIONS MGPO_MUTANTS_PER_GENERATION MGPO_MUTANT_LOSS_WEIGHT MGPO_RATIO_LOG_CAP MGPO_MUTATION_WORKERS POLICY_LOSS_MODE
  export ROLLOUT_EOS_TOKEN_ID
  export ROLLOUT_TEMPERATURE ROLLOUT_TOP_P ROLLOUT_GPU_MEMORY_UTILIZATION ROLLOUT_MAX_NUM_BATCHED_TOKENS ROLLOUT_MAX_NUM_SEQS ROLLOUT_MAX_MODEL_LEN
  export VLLM_ASYNC_SCHEDULING VLLM_ENFORCE_EAGER VLLM_FREE_CACHE_ENGINE VLLM_ENABLE_PREFIX_CACHING VAL_BEFORE_TRAIN VAL_NUM_GENERATIONS VAL_DO_SAMPLE TOTAL_EPOCHS LR_WARMUP_STEPS TEST_FREQ SAVE_FREQ MAX_CKPT LR_MAX
  # Local execution has no rjob-injected environment.  Keep wandb fully
  # offline so a smoke test never blocks on an interactive API-key prompt.
  export WANDB_MODE="${WANDB_MODE:-offline}" WANDB_ENTITY="${WANDB_ENTITY:-hanlard2022}" WANDB_PROJECT="${WANDB_PROJECT:-verl-mupo}" WANDB_DIR="${WANDB_DIR:-${OUTPUT_DIR}/wandb}" DO_NOT_TRACK="${DO_NOT_TRACK:-1}"
  export VERL_ROLLOUT_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING}" VERL_ROLLOUT_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER}" VERL_ROLLOUT_FREE_CACHE_ENGINE="${VLLM_FREE_CACHE_ENGINE}" VERL_ROLLOUT_ENABLE_PREFIX_CACHING="${VLLM_ENABLE_PREFIX_CACHING}"
  export CUDA_DEVICE_LIST RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES RAY_PORT RAY_TEMP_DIR
  # Preserve a scheduler-provided CUDA_VISIBLE_DEVICES mapping; on a plain
  # worker shell, initialize it from the validated per-node device list.
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${CUDA_DEVICE_LIST}}"
  export NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME RAY_IFACE NCCL_IB_HCA NCCL_IB_GID_INDEX NCCL_IB_TC NCCL_CROSS_NIC NCCL_IB_DISABLE NCCL_DEBUG NCCL_DEBUG_SUBSYS
  # Continue through the same body; the rjob shim below strips submit options.
  rjob() {
    while [[ "$#" -gt 0 && "$1" != "--" ]]; do shift; done
    [[ "$1" == "--" ]] || { echo "local mode: embedded command missing" >&2; return 2; }
    shift
    echo "local mode: executing embedded training command"
    exec "$@"
  }
fi

if [[ "${RJOB_DRY_RUN}" == "1" ]]; then
  echo "rjob dry-run: name=${JOB_NAME} --gpu=${GPU_PER_NODE} -P=${REPLICAS} --host-network=${RJOB_HOST_NETWORK}"
  echo "rjob dry-run: no task was submitted"
  exit 0
fi

# -P/--replica is the rjob CLI spelling for replica count; --gpu remains the
# per-replica maximum of eight.  Host networking is enabled only when the
# platform policy permits it; a single pod also works on its normal eth0 IP.
rjob submit --name="${JOB_NAME}" --gpu="${GPU_PER_NODE}" -P "${REPLICAS}" --cpu=120 --memory=1200000 --priority="${PRIORITY}" \
  --charged-group=ai4sdata_gpu --private-machine=group \
  --mount=gpfs://gpfs1/ai4sreason:/mnt/shared-storage-user/ai4sreason \
  --mount=gpfs://gpfs2/ai4sreason2:/mnt/shared-storage-gpfs2/ai4sreason2 \
  --image="${IMAGE}" --task-type=normal --gang-start=true --host-network="${RJOB_HOST_NETWORK}" \
  -e VERL_ROOT="${ROOT}" -e MODEL_PATH="${MODEL_PATH}" \
  -e TRAIN_DATASET="${TRAIN_DATASET}" -e VAL_DATASET="${VAL_DATASET}" \
  -e DEPS_WHEEL_DIR="${DEPS_WHEEL_DIR}" -e OUTPUT_DIR="${OUTPUT_DIR}" \
  -e MEGATRON_BRIDGE_WHEEL="${MEGATRON_BRIDGE_WHEEL}" -e MODEL_OPT_WHEEL="${MODEL_OPT_WHEEL}" -e PULP_WHEEL="${PULP_WHEEL}" \
  -e REWARD_FILE="${REWARD_FILE}" -e JOB_NAME="${JOB_NAME}" \
  -e TOKPRO_ROOT="${TOKPRO_ROOT}" -e DPLM_ROOT="${DPLM_ROOT}" \
  -e PYTHONPATH="${PYTHONPATH:-${ROOT}:${ROOT}/examples/mupo:${TOKPRO_ROOT}/dplm2:${DPLM_ROOT}/src:${DPLM_ROOT}/vendor/openfold}" \
  -e LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/usr/local/nvidia/lib64}" \
  -e PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}" \
  -e NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME}" -e GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME}" \
  -e RAY_IFACE="${RAY_IFACE}" \
  -e NCCL_IB_HCA="${NCCL_IB_HCA}" -e NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX}" \
  -e NCCL_IB_TC="${NCCL_IB_TC}" \
  -e NCCL_CROSS_NIC="${NCCL_CROSS_NIC}" -e NCCL_IB_DISABLE="${NCCL_IB_DISABLE}" \
  -e NCCL_DEBUG="${NCCL_DEBUG}" -e NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS}" \
  -e CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" -e RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES}" \
  -e DPLM2_REWARD_PLUGIN_DIR="${DPLM2_REWARD_PLUGIN_DIR}" -e STRUCT_TOKENIZER="${STRUCT_TOKENIZER}" -e TMALIGN_BIN="${TMALIGN_BIN}" \
  -e DPLM2_DECODE_ONLY_STUB_ESM="${DPLM2_DECODE_ONLY_STUB_ESM:-1}" -e DPLM2_REWARD_EAGER_INIT="${DPLM2_REWARD_EAGER_INIT:-1}" -e REF_MODE="${REF_MODE:-gt_decode}" \
  -e DPLM2_DECODE_CACHE_SIZE="${DPLM2_DECODE_CACHE_SIZE}" -e DPLM2_DECODE_COMPILE="${DPLM2_DECODE_COMPILE}" -e DPLM2_DECODE_BATCH_SIZE="${DPLM2_DECODE_BATCH_SIZE}" -e DPLM2_DECODE_MAX_PAIR_TOKENS="${DPLM2_DECODE_MAX_PAIR_TOKENS}" -e DPLM2_TMALIGN_WORKERS="${DPLM2_TMALIGN_WORKERS:-16}" -e TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR}" \
  -e VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS="${VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS}" \
  -e VERL_CUSTOM_REWARD_TORCH_THREADS="${VERL_CUSTOM_REWARD_TORCH_THREADS}" -e VERL_REWARD_STRUCTURE_COST_POWER="${VERL_REWARD_STRUCTURE_COST_POWER}" -e MGPO_INCREMENTAL_ANCHOR_RESCORE="${MGPO_INCREMENTAL_ANCHOR_RESCORE}" \
  -e PAD_BSHD_TO_MINIBATCH_MAX="${PAD_BSHD_TO_MINIBATCH_MAX}" -e MGPO_NARROW_OLD_LOG_PROB="${MGPO_NARROW_OLD_LOG_PROB}" -e MGPO_VERIFY_OLD_LOG_PROB_ROWS="${MGPO_VERIFY_OLD_LOG_PROB_ROWS}" \
  -e DPLM2_FUSED_STRUCT="${DPLM2_FUSED_STRUCT}" -e DPLM2_LDDT_DEVICE="${DPLM2_LDDT_DEVICE}" -e DPLM2_STAGE_TIMING="${DPLM2_STAGE_TIMING}" \
  -e WANDB_MODE=offline -e WANDB_ENTITY=hanlard2022 -e WANDB_PROJECT=verl-mupo -e WANDB_DIR="${OUTPUT_DIR}/wandb" \
  -e TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" -e VAL_BATCH_SIZE="${VAL_BATCH_SIZE}" -e VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES}" -e TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS}" -e MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH}" \
  -e FSDP_SIZE="${FSDP_SIZE}" -e TP="${TP}" -e PP="${PP}" -e GEN_TP="${GEN_TP:-${TP}}" -e GPU_PER_NODE="${GPU_PER_NODE}" -e NNODES="${NNODES}" -e REPLICAS="${REPLICAS}" -e REWARD_WORKERS="${REWARD_WORKERS}" -e USE_MEGATRON_FSDP="${USE_MEGATRON_FSDP:-}" -e TRAINER_USE_V1="${TRAINER_USE_V1}" -e TRAINER_MODE="${TRAINER_MODE}" -e CHECKPOINT_SAVE_CONTENTS="${CHECKPOINT_SAVE_CONTENTS}" \
  -e RAY_PORT="${RAY_PORT}" -e RAY_TEMP_DIR="${RAY_TEMP_DIR}" -e RAY_NUM_CPUS="${RAY_NUM_CPUS}" \
  -e ROLLOUT_N="${ROLLOUT_N}" -e MICRO_BATCH="${MICRO_BATCH}" -e PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE}" -e BALANCE_BATCH="${BALANCE_BATCH}" \
  -e MUPO_ENABLED="${MUPO_ENABLED}" -e MUPO_OBJECTIVE="${MUPO_OBJECTIVE}" -e MUPO_STRATEGY="${MUPO_STRATEGY}" -e MUPO_ANCHOR_ONLY="${MUPO_ANCHOR_ONLY}" -e MGPO_USE_PSEUDO_IMPORTANCE="${MGPO_USE_PSEUDO_IMPORTANCE}" -e MGPO_GENERATIONS="${MGPO_GENERATIONS}" -e MGPO_MUTANTS_PER_GENERATION="${MGPO_MUTANTS_PER_GENERATION}" -e MGPO_MUTANT_LOSS_WEIGHT="${MGPO_MUTANT_LOSS_WEIGHT}" -e MGPO_RATIO_LOG_CAP="${MGPO_RATIO_LOG_CAP}" -e MGPO_MUTATION_WORKERS="${MGPO_MUTATION_WORKERS}" -e POLICY_LOSS_MODE="${POLICY_LOSS_MODE}" \
  -e PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU}" -e LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
  -e ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE}" -e ROLLOUT_TOP_P="${ROLLOUT_TOP_P}" \
  -e ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION}" -e ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS}" \
  -e ROLLOUT_EOS_TOKEN_ID="${ROLLOUT_EOS_TOKEN_ID}" \
  -e ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS}" -e ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN}" \
  -e VERL_ROLLOUT_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING}" -e VERL_ROLLOUT_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER}" \
  -e VERL_ROLLOUT_FREE_CACHE_ENGINE="${VLLM_FREE_CACHE_ENGINE}" -e VERL_ROLLOUT_ENABLE_PREFIX_CACHING="${VLLM_ENABLE_PREFIX_CACHING}" \
  -e VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN}" -e LR_WARMUP_STEPS="${LR_WARMUP_STEPS}" \
  -e VAL_NUM_GENERATIONS="${VAL_NUM_GENERATIONS}" -e VAL_DO_SAMPLE="${VAL_DO_SAMPLE}" -e TOTAL_EPOCHS="${TOTAL_EPOCHS}" \
  -e TEST_FREQ="${TEST_FREQ}" \
  -e SAVE_FREQ="${SAVE_FREQ}" \
  -e MAX_CKPT="${MAX_CKPT}" \
  -e LR_MAX="${LR_MAX}" \
  -- bash -e -c '
    set -euo pipefail
    export PYTHONPATH="${PYTHONPATH}"
    export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
    export CUDA_VISIBLE_DEVICES RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES RAY_PORT RAY_TEMP_DIR RAY_NUM_CPUS
    export RAY_IFACE
    export TOKPRO_ROOT DPLM_ROOT DPLM2_REWARD_PLUGIN_DIR STRUCT_TOKENIZER TMALIGN_BIN
    export DPLM2_DECODE_ONLY_STUB_ESM DPLM2_REWARD_EAGER_INIT REF_MODE DPLM2_DECODE_CACHE_SIZE DPLM2_DECODE_COMPILE TORCHINDUCTOR_CACHE_DIR DPLM2_DECODE_BATCH_SIZE DPLM2_DECODE_MAX_PAIR_TOKENS
    export VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS VERL_CUSTOM_REWARD_TORCH_THREADS VERL_REWARD_STRUCTURE_COST_POWER
    export MGPO_MUTATION_WORKERS MGPO_INCREMENTAL_ANCHOR_RESCORE
    export MGPO_NARROW_OLD_LOG_PROB MGPO_VERIFY_OLD_LOG_PROB_ROWS DPLM2_FUSED_STRUCT DPLM2_LDDT_DEVICE DPLM2_STAGE_TIMING
    # The rjob submit path supplies WANDB_MODE, but local/debug invocations do
    # not necessarily inherit it.  Default to offline before Tracking calls
    # wandb.init(), avoiding an API-key prompt or UsageError.
    export WANDB_MODE="${WANDB_MODE:-offline}" WANDB_ENTITY="${WANDB_ENTITY:-hanlard2022}" WANDB_PROJECT="${WANDB_PROJECT:-verl-mupo}" WANDB_DIR="${WANDB_DIR:-${OUTPUT_DIR}/wandb}" DO_NOT_TRACK="${DO_NOT_TRACK:-1}"
    [[ -z "${NCCL_SOCKET_IFNAME}" ]] || export NCCL_SOCKET_IFNAME
    [[ -z "${GLOO_SOCKET_IFNAME}" ]] || export GLOO_SOCKET_IFNAME
    [[ -z "${NCCL_IB_HCA}" ]] || export NCCL_IB_HCA
    [[ -z "${NCCL_IB_GID_INDEX}" ]] || export NCCL_IB_GID_INDEX
    [[ -z "${NCCL_IB_TC}" ]] || export NCCL_IB_TC
    [[ -z "${NCCL_CROSS_NIC}" ]] || export NCCL_CROSS_NIC
    export NCCL_IB_DISABLE NCCL_DEBUG NCCL_DEBUG_SUBSYS
    VLLM_ASYNC_SCHEDULING="${VERL_ROLLOUT_ASYNC_SCHEDULING}"
    VLLM_ENFORCE_EAGER="${VERL_ROLLOUT_ENFORCE_EAGER}"
    VLLM_FREE_CACHE_ENGINE="${VERL_ROLLOUT_FREE_CACHE_ENGINE}"
    VLLM_ENABLE_PREFIX_CACHING="${VERL_ROLLOUT_ENABLE_PREFIX_CACHING}"
    cd "${VERL_ROOT}"
    mkdir -p "${OUTPUT_DIR}/data" "${OUTPUT_DIR}/rollouts" "${OUTPUT_DIR}/validation" "${OUTPUT_DIR}/wandb"
    export PYTHONUNBUFFERED=1
    REPLICA_NAME="${RJOB_REPLICA_NAME:-${KUBEBRAIN_REPLICA_NAME:-${RJOB_REPLICA:-unknown}}}"
    REPLICA_LABEL="$(printf "%s" "${REPLICA_NAME}-$(hostname)" | tr "/: " "___")"
    # rjob does not guarantee a numeric replica index in the environment.  An
    # atomic mkdir on shared storage elects exactly one Ray head/trainer.
    HEAD_LOCK="${OUTPUT_DIR}/ray_head.lock"
    if mkdir "${HEAD_LOCK}" 2>/dev/null; then IS_HEAD=1; else IS_HEAD=0; fi
    if [[ "${IS_HEAD}" == "1" ]]; then LOG_FILE="${OUTPUT_DIR}/train.log"; else LOG_FILE="${OUTPUT_DIR}/replica-${REPLICA_LABEL}.log"; fi
    exec > >(tee -a "${LOG_FILE}") 2>&1
    echo "replica_name=${REPLICA_NAME} is_head=${IS_HEAD} host=$(hostname)"
    date -Is > "${OUTPUT_DIR}/submission.started.${REPLICA_LABEL}"
    python3 -m pip install --no-index --no-deps --find-links="${DEPS_WHEEL_DIR}" \
      vllm==0.18.0 tensordict==0.10.0 pyvers codetiming dill pylatexenc tensorboard torchdata "TransferQueue==0.1.8"
    BRIDGE_WHEELS=()
    for bridge_wheel in "${PULP_WHEEL}" "${MODEL_OPT_WHEEL}" "${MEGATRON_BRIDGE_WHEEL}"; do
      if [[ -f "${bridge_wheel}" ]]; then
        BRIDGE_WHEELS+=("${bridge_wheel}")
      fi
    done
    if (( ${#BRIDGE_WHEELS[@]} > 0 )); then
      python3 -m pip install --no-index --no-deps --ignore-requires-python "${BRIDGE_WHEELS[@]}"
    fi
    python3 - <<'PY'
import importlib.util
if importlib.util.find_spec("megatron.bridge") is None:
    raise RuntimeError(
        "Megatron-Bridge is unavailable. Set MEGATRON_BRIDGE_WHEEL to the "
        "shared megatron_bridge-0.4.2 wheel or install it in the worker image."
    )
print("Megatron-Bridge package is present; verl will apply the MCore compatibility shim")
PY
    HEAD_FILE="${OUTPUT_DIR}/ray_head_ip"
    DATA_READY="${OUTPUT_DIR}/data.ready"
    DONE_FILE="${OUTPUT_DIR}/training.done"
    METRICS="${OUTPUT_DIR}/gpu_metrics-${REPLICA_LABEL}.csv"
    echo "timestamp,index,power_draw_w,power_limit_w,gpu_util_pct,memory_util_pct,memory_used_mib,memory_total_mib" > "${METRICS}"
    (while true; do nvidia-smi --query-gpu=timestamp,index,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv,noheader,nounits >> "${METRICS}" || true; sleep 15; done) & MON=$!
    # Never call the global `ray stop` command here: it stops every Ray
    # session on the worker and can terminate a concurrently running smoke
    # test (or an unrelated user job).  Instead remember this session
    # directory and terminate only processes whose command line belongs to
    # this invocation.  On an rjob pod this is also sufficient cleanup; the
    # pod lifecycle will reap any remaining children.
    RAY_SESSION_DIR=""
    stop_owned_ray() {
      [[ -n "${RAY_SESSION_DIR}" ]] || return 0
      local ray_pids pid
      ray_pids="$(pgrep -f -- "${RAY_SESSION_DIR}" 2>/dev/null || true)"
      for pid in ${ray_pids}; do
        [[ "${pid}" == "$$" ]] && continue
        kill "${pid}" 2>/dev/null || true
      done
    }
    ray_session_dir_for_cleanup() {
      if [[ -n "${RAY_TEMP_DIR:-}" && -e "${RAY_TEMP_DIR}/session_latest" ]]; then
        readlink -f "${RAY_TEMP_DIR}/session_latest"
      else
        readlink -f /tmp/ray/session_latest 2>/dev/null || true
      fi
    }
    cleanup() { kill "${MON}" 2>/dev/null || true; stop_owned_ray; }
    trap cleanup EXIT INT TERM
    # Resolve the interface inside the worker.  The submit host and the worker
    # often have different names (for example, macOS has no eth0 while this
    # H200 host uses bond0).  The old hard-coded fallback selected eth0 and,
    # with `set -euo pipefail`, exited silently when `ip` returned status 1.
    # Keep an explicit usable interface when supplied, then try the common
    # fabrics and finally the kernel default route.
    get_global_ipv4() {
      local iface="$1"
      ip -4 -o addr show dev "${iface}" scope global 2>/dev/null \
        | head -n1 | tr -s " " | cut -d" " -f4 | cut -d/ -f1 || true
    }
    if ! command -v ip >/dev/null 2>&1; then
      echo "cannot select Ray interface: the worker image has no ip command" >&2
      exit 2
    fi
    REQUESTED_RAY_IFACE="${RAY_IFACE:-}"
    LOCAL_IP=""
    if [[ -n "${REQUESTED_RAY_IFACE}" ]]; then
      LOCAL_IP="$(get_global_ipv4 "${REQUESTED_RAY_IFACE}")"
    fi
    if [[ -z "${LOCAL_IP}" ]]; then
      for candidate_iface in bond0 eth0; do
        if [[ "${candidate_iface}" == "${REQUESTED_RAY_IFACE}" ]]; then
          continue
        fi
        candidate_ip="$(get_global_ipv4 "${candidate_iface}")"
        if [[ -n "${candidate_ip}" ]]; then
          RAY_IFACE="${candidate_iface}"
          LOCAL_IP="${candidate_ip}"
          break
        fi
      done
    fi
    if [[ -z "${LOCAL_IP}" ]]; then
      DEFAULT_ROUTE="$(ip route show default 2>/dev/null | head -n1 || true)"
      DEFAULT_RAY_IFACE=""
      previous_route_word=""
      for route_word in ${DEFAULT_ROUTE}; do
        if [[ "${previous_route_word}" == "dev" ]]; then
          DEFAULT_RAY_IFACE="${route_word}"
          break
        fi
        previous_route_word="${route_word}"
      done
      if [[ -n "${DEFAULT_RAY_IFACE}" ]]; then
        candidate_ip="$(get_global_ipv4 "${DEFAULT_RAY_IFACE}")"
        if [[ -n "${candidate_ip}" ]]; then
          RAY_IFACE="${DEFAULT_RAY_IFACE}"
          LOCAL_IP="${candidate_ip}"
        fi
      fi
    fi
    [[ -n "${LOCAL_IP}" ]] || {
      echo "no global IPv4 address found (requested RAY_IFACE=${REQUESTED_RAY_IFACE:-auto})" >&2
      exit 2
    }
    # A blank NCCL/Gloo override follows the selected Ray interface.  An
    # explicit caller value remains untouched for fabrics that need it.
    NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${RAY_IFACE}}"
    GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${RAY_IFACE}}"
    export RAY_IFACE NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME
    echo "network: ray_iface=${RAY_IFACE} local_ip=${LOCAL_IP} nccl_socket=${NCCL_SOCKET_IFNAME:-auto} gloo_socket=${GLOO_SOCKET_IFNAME:-auto} ib_hca=${NCCL_IB_HCA:-auto} ib_gid=${NCCL_IB_GID_INDEX:-auto} ib_tc=${NCCL_IB_TC:-auto}"
    echo "env NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-<unset>}"
    echo "env NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-<unset>}"
    echo "env GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-<unset>}"
    echo "env NCCL_IB_HCA=${NCCL_IB_HCA:-<unset>}"
    echo "env NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-<unset>}"
    echo "env NCCL_IB_TC=${NCCL_IB_TC:-<unset>}"
    echo "env NCCL_CROSS_NIC=${NCCL_CROSS_NIC:-<unset>}"
    echo "env NCCL_DEBUG=${NCCL_DEBUG:-<unset>}"
    echo "env NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-<unset>}"
    if [[ "${IS_HEAD}" == "1" ]]; then
      HEAD_IP="${LOCAL_IP}"
      RAY_START=(ray start --head --node-ip-address="${HEAD_IP}" --port="${RAY_PORT}" --num-gpus="${GPU_PER_NODE}" --num-cpus="${RAY_NUM_CPUS}" --disable-usage-stats --include-dashboard=false)
      [[ -z "${RAY_TEMP_DIR}" ]] || RAY_START+=(--temp-dir="${RAY_TEMP_DIR}")
      echo "ray_start_begin: ${RAY_START[*]}"
      set +e
      "${RAY_START[@]}"
      RAY_START_RC=$?
      set -e
      if (( RAY_START_RC != 0 )); then
        echo "ray_start_failed: rc=${RAY_START_RC}" >&2
        exit "${RAY_START_RC}"
      fi
      RAY_SESSION_DIR="$(ray_session_dir_for_cleanup)"
      echo "ray_session_dir=${RAY_SESSION_DIR:-default} ray_port=${RAY_PORT}"
      # Do not rely on the /tmp/ray/ray_current_cluster discovery file.
      # A short-lived health-check client may remove that file on shutdown,
      # causing the immediately following trainer address=auto connection
      # to fail even though the head is healthy.  Keep the cluster address
      # explicit for both the probe and the trainer.
      export RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}"
      HEAD_TMP="${HEAD_FILE}.tmp.${RANDOM}"
      printf "%s\n" "${HEAD_IP}" > "${HEAD_TMP}"
      mv "${HEAD_TMP}" "${HEAD_FILE}"
      python3 examples/mupo/prepare_dplm2_jsonl.py "${TRAIN_DATASET}" "${OUTPUT_DIR}/data/train.jsonl"
      cp ${VAL_DATASET} ${OUTPUT_DIR}/data/val.jsonl
      touch "${DATA_READY}"
      python3 - <<PY
import time, ray
for attempt in range(120):
    try:
        ray.init(address="${HEAD_IP}:${RAY_PORT}", ignore_reinit_error=True, logging_level="ERROR")
        alive = [n for n in ray.nodes() if n.get("Alive")]
        ray.shutdown()
        print(f"ray_alive_nodes={len(alive)}")
        if len(alive) >= int("${NNODES}"):
            break
    except Exception as exc:
        print(f"waiting_for_ray_worker: {exc}")
    time.sleep(5)
else:
    raise RuntimeError("Ray worker did not join within 10 minutes")
PY
      set +e
      TRAINING_STEPS_OVERRIDE=""
      if [[ -n "${TOTAL_TRAINING_STEPS}" ]]; then
        if [[ ! "${TOTAL_TRAINING_STEPS}" =~ ^[1-9][0-9]*$ ]]; then
          echo "TOTAL_TRAINING_STEPS must be a positive integer: ${TOTAL_TRAINING_STEPS}" >&2
          exit 2
        fi
        TRAINING_STEPS_OVERRIDE="trainer.total_training_steps=${TOTAL_TRAINING_STEPS}"
      fi
      python3 -m verl.trainer.main_ppo \
        --config-path=config --config-name=ppo_megatron_trainer.yaml \
        +ray_kwargs.ray_init.address="${HEAD_IP}:${RAY_PORT}" \
        algorithm.adv_estimator=mupo_grpo algorithm.use_kl_in_reward=false algorithm.mupo.enabled="${MUPO_ENABLED}" \
        algorithm.mupo.objective="${MUPO_OBJECTIVE}" algorithm.mupo.strategy="${MUPO_STRATEGY}" \
        ++algorithm.mupo.mgpo_incremental_anchor_rescore="${MGPO_INCREMENTAL_ANCHOR_RESCORE}" \
        algorithm.mupo.anchor_only="${MUPO_ANCHOR_ONLY}" algorithm.mupo.mgpo_use_pseudo_importance="${MGPO_USE_PSEUDO_IMPORTANCE}" \
        algorithm.mupo.mgpo_generations="${MGPO_GENERATIONS}" algorithm.mupo.mgpo_mutants_per_generation="${MGPO_MUTANTS_PER_GENERATION}" algorithm.mupo.mgpo_mutation_workers="${MGPO_MUTATION_WORKERS}" \
        actor_rollout_ref.actor.policy_loss.loss_mode="${POLICY_LOSS_MODE}" \
        actor_rollout_ref.actor.policy_loss.mupo_mutant_loss_weight="${MGPO_MUTANT_LOSS_WEIGHT}" \
        actor_rollout_ref.actor.policy_loss.mupo_ratio_log_cap="${MGPO_RATIO_LOG_CAP}" \
        data.train_files="${OUTPUT_DIR}/data/train.jsonl" data.val_files="${OUTPUT_DIR}/data/val.jsonl" \
        data.train_batch_size="${TRAIN_BATCH_SIZE}" data.val_batch_size="${VAL_BATCH_SIZE}" data.dataloader_num_workers=0 \
        data.train_max_samples=-1 data.val_max_samples="${VAL_MAX_SAMPLES}" data.validation_shuffle=false data.max_prompt_length=1408 data.max_response_length="${MAX_RESPONSE_LENGTH}" \
        data.filter_overlong_prompts=true data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false \
        actor_rollout_ref.model.path="${MODEL_PATH}" actor_rollout_ref.model.use_remove_padding=false \
        +actor_rollout_ref.model.override_config.attn_implementation=sdpa actor_rollout_ref.model.enable_gradient_checkpointing=true \
        actor_rollout_ref.actor.strategy=megatron actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BATCH}" \
        ++actor_rollout_ref.actor.megatron.pad_bshd_to_minibatch_max="${PAD_BSHD_TO_MINIBATCH_MAX}" actor_rollout_ref.actor.use_dynamic_bsz=true actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
        actor_rollout_ref.actor.optim.lr="${LR_MAX}" actor_rollout_ref.actor.optim.lr_warmup_steps="${LR_WARMUP_STEPS}" actor_rollout_ref.actor.use_torch_compile=false \
        actor_rollout_ref.actor.megatron.tensor_model_parallel_size="${TP}" actor_rollout_ref.actor.megatron.pipeline_model_parallel_size="${PP}" \
        actor_rollout_ref.actor.megatron.use_mbridge=true actor_rollout_ref.actor.megatron.vanilla_mbridge=false actor_rollout_ref.actor.megatron.use_megatron_fsdp="${USE_MEGATRON_FSDP:-false}" \
        actor_rollout_ref.actor.megatron.param_offload="${ACTOR_PARAM_OFFLOAD:-false}" actor_rollout_ref.actor.megatron.grad_offload="${ACTOR_GRAD_OFFLOAD:-false}" actor_rollout_ref.actor.megatron.optimizer_offload="${ACTOR_OPTIMIZER_OFFLOAD:-false}" \
        ++actor_rollout_ref.actor.megatron.override_transformer_config.gradient_accumulation_fusion=false \
        actor_rollout_ref.ref.strategy=megatron actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH}" \
        actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
        actor_rollout_ref.ref.megatron.tensor_model_parallel_size="${TP}" actor_rollout_ref.ref.megatron.pipeline_model_parallel_size="${PP}" \
        actor_rollout_ref.ref.megatron.use_mbridge=true actor_rollout_ref.ref.megatron.vanilla_mbridge=false actor_rollout_ref.ref.megatron.use_megatron_fsdp="${USE_MEGATRON_FSDP:-false}" \
        ++actor_rollout_ref.ref.megatron.override_transformer_config.gradient_accumulation_fusion=false \
        actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n="${ROLLOUT_N}" actor_rollout_ref.rollout.tensor_model_parallel_size="${GEN_TP:-${TP}}" \
        actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH}" actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
        actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION}" actor_rollout_ref.rollout.max_model_len="${ROLLOUT_MAX_MODEL_LEN}" \
        actor_rollout_ref.rollout.max_num_batched_tokens="${ROLLOUT_MAX_NUM_BATCHED_TOKENS}" actor_rollout_ref.rollout.max_num_seqs="${ROLLOUT_MAX_NUM_SEQS}" \
        actor_rollout_ref.rollout.enable_chunked_prefill=true actor_rollout_ref.rollout.enable_prefix_caching="${VLLM_ENABLE_PREFIX_CACHING}" \
        actor_rollout_ref.rollout.free_cache_engine="${VLLM_FREE_CACHE_ENGINE}" actor_rollout_ref.rollout.enforce_eager="${VLLM_ENFORCE_EAGER}" \
        +actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only=true +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling="${VLLM_ASYNC_SCHEDULING}" \
        actor_rollout_ref.rollout.eos_token_id="${ROLLOUT_EOS_TOKEN_ID}" \
        actor_rollout_ref.rollout.temperature="${ROLLOUT_TEMPERATURE}" actor_rollout_ref.rollout.top_p="${ROLLOUT_TOP_P}" \
        reward.num_workers="${REWARD_WORKERS}" reward.reward_manager.skip_special_tokens=false reward.custom_reward_function.path="${REWARD_FILE}" \
        actor_rollout_ref.actor.checkpoint.save_contents="${CHECKPOINT_SAVE_CONTENTS}" actor_rollout_ref.actor.checkpoint.load_contents="${CHECKPOINT_SAVE_CONTENTS}" \
        trainer.n_gpus_per_node="${GPU_PER_NODE}" trainer.nnodes="${NNODES}" trainer.use_v1="${TRAINER_USE_V1}" trainer.v1.trainer_mode="${TRAINER_MODE}" trainer.v1.colocate_async.num_warmup_batches=1 trainer.balance_batch="${BALANCE_BATCH}" \
        trainer.total_epochs="${TOTAL_EPOCHS}" ${TRAINING_STEPS_OVERRIDE} trainer.val_before_train="${VAL_BEFORE_TRAIN}" \
        actor_rollout_ref.rollout.val_kwargs.n="${VAL_NUM_GENERATIONS}" actor_rollout_ref.rollout.val_kwargs.do_sample="${VAL_DO_SAMPLE}" \
        trainer.test_freq="${TEST_FREQ}" trainer.save_freq="${SAVE_FREQ}" trainer.max_actor_ckpt_to_keep="${MAX_CKPT}" trainer.logger='["console","wandb"]' trainer.project_name=verl-mupo trainer.experiment_name="${JOB_NAME}" \
        trainer.default_local_dir="${OUTPUT_DIR}" trainer.rollout_data_dir="${OUTPUT_DIR}/rollouts" trainer.validation_data_dir="${OUTPUT_DIR}/validation" trainer.mgpo_raw_anchor_data_dir="${OUTPUT_DIR}/raw_anchors"
      STATUS=$?
      DONE_TMP="${DONE_FILE}.tmp.${RANDOM}"
      printf "%s\n" "${STATUS}" > "${DONE_TMP}"
      mv "${DONE_TMP}" "${DONE_FILE}"
      exit "${STATUS}"
    fi
    for attempt in $(seq 1 120); do [[ -s "${HEAD_FILE}" ]] && break; sleep 5; done
    [[ -s "${HEAD_FILE}" ]] || { echo "Ray head file not created" >&2; exit 2; }
    HEAD_IP="$(head -n1 "${HEAD_FILE}")"
    RAY_START=(ray start --address="${HEAD_IP}:${RAY_PORT}" --node-ip-address="${LOCAL_IP}" --num-gpus="${GPU_PER_NODE}" --num-cpus="${RAY_NUM_CPUS}" --disable-usage-stats)
    "${RAY_START[@]}"
    RAY_SESSION_DIR="$(ray_session_dir_for_cleanup)"
    echo "ray_session_dir=${RAY_SESSION_DIR:-default} ray_port=${RAY_PORT}"
    for attempt in $(seq 1 120); do [[ -e "${DATA_READY}" ]] && break; sleep 5; done
    [[ -e "${DATA_READY}" ]] || { echo "training data was not prepared" >&2; exit 2; }
    while [[ ! -s "${DONE_FILE}" ]]; do sleep 10; done
    exit "$(head -n1 "${DONE_FILE}")"
  '
echo "submitted ${JOB_NAME}"
echo "output ${OUTPUT_DIR}"
