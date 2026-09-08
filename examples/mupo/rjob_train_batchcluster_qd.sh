#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
DEPS_WHEEL_DIR="${DEPS_WHEEL_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-deps/wheels-py311-cu128}"
IMAGE="${IMAGE:-registry.h.pjlab.org.cn/ailab-ai4sdata/modelscope-swift:ubuntu22.04-cuda12.8.1-py311-torch2.10.0-vllm0.17.1-modelscope1.34.0-swift4.1.0_esm_dplm}"
MODEL_PATH="${MODEL_PATH:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/ckpts/checkpoint-33960}"
MODEL_TAG="${MODEL_TAG:-4b}"
TRAIN_DATASET="${TRAIN_DATASET:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:?set OUTPUT_DIR to a new experiment directory}"
VAL_DATASET="${VAL_DATASET:-${OUTPUT_DIR}/eval/cameo22_gMpo_val.jsonl}"
REWARD_FILE="${REWARD_FILE:-${ROOT}/examples/mupo/dplm2_reward.py}"
# Match the Swift reward plugins and weights.  The adapter records each
# component; structural scorers are loaded from the shared DPLM2 checkout.
DPLM2_REWARD_PLUGIN_DIR="${DPLM2_REWARD_PLUGIN_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/test_esm/dplm/rest}"
DPLM2_REWARD_WEIGHT_TOKEN_ACC="${DPLM2_REWARD_WEIGHT_TOKEN_ACC:-0.20}"
DPLM2_REWARD_WEIGHT_LDDT_CA="${DPLM2_REWARD_WEIGHT_LDDT_CA:-0.10}"
DPLM2_REWARD_WEIGHT_TM_ALIGN="${DPLM2_REWARD_WEIGHT_TM_ALIGN:-1.00}"
DPLM2_REWARD_WEIGHT_FORMAT="${DPLM2_REWARD_WEIGHT_FORMAT:-0.00}"
STRUCT_TOKENIZER="${STRUCT_TOKENIZER:-/mnt/shared-storage-user/ai4sreason/wangaoran/airkingbd_struct_tokenizer_local_path_20260510}"
TMALIGN_BIN="${TMALIGN_BIN:-/mnt/shared-storage-user/ai4sreason/scireason_2/data/evals/scireasoner2/qwen35_dplm2_oracleaa_matched_20260716/cameo22/structure_metrics/checkpoint_roots/clean_maskaa_lr4e4_c1985_oracleaa/bin/TMalign}"
TOKPRO_ROOT="${TOKPRO_ROOT:-/mnt/shared-storage-user/ai4sreason/wangaoran/Tok-PRO}"
DPLM_ROOT="${DPLM_ROOT:-${TOKPRO_ROOT}/external/dplm}"
DPLM2_DECODE_CACHE_SIZE="${DPLM2_DECODE_CACHE_SIZE:-256}"
DPLM2_TMALIGN_WORKERS="${DPLM2_TMALIGN_WORKERS:-4}"
DPLM2_DECODE_ONLY_STUB_ESM="${DPLM2_DECODE_ONLY_STUB_ESM:-1}"
DPLM2_REWARD_EAGER_INIT="${DPLM2_REWARD_EAGER_INIT:-1}"
DPLM2_FAIL_ON_STRUCTURAL_ERROR="${DPLM2_FAIL_ON_STRUCTURAL_ERROR:-1}"
REF_MODE="${REF_MODE:-gt_decode}"
LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/usr/local/nvidia/lib64}"
REWARD_NUM_WORKERS="${REWARD_NUM_WORKERS:-${GPU:-8}}"
STRATEGY="${1:-BatchCluster-QD}"
MUPO_OBJECTIVE="${MUPO_OBJECTIVE:-anchor_only}"
MUPO_ENABLED="${MUPO_ENABLED:-true}"
ADV_ESTIMATOR="${ADV_ESTIMATOR:-mupo_grpo}"

case "${MUPO_OBJECTIVE}" in
  anchor_only|mgpo) ;;
  *) echo "unsupported MuPO objective: ${MUPO_OBJECTIVE}" >&2; exit 2 ;;
esac

if [[ "${MUPO_OBJECTIVE}" == mgpo && "${STRATEGY}" != BatchCluster-QD ]]; then
  echo "MGPO currently requires the BatchCluster-QD mutation backend" >&2
  exit 2
fi

case "${STRATEGY}" in
  standard_ga|seqQD|BatchCluster-QD|CAMP|QDPP|ISLE|AOPS|ELEX|MAPX) ;;
  *) echo "unsupported strategy: ${STRATEGY}" >&2; exit 2 ;;
esac

GPU="${GPU:-8}"
RJOB_PRIORITY="${RJOB_PRIORITY:-5}"
CUDA_DEVICE_LIST="${CUDA_DEVICE_LIST:-$(seq -s, 0 "$((GPU - 1))")}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-32}"
ROLLOUT_N="${ROLLOUT_N:-8}"
MICRO_BATCH="${MICRO_BATCH:-2}"
CHILDREN_PER_GROUP="${CHILDREN_PER_GROUP:-8}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
VAL_TOP_K="${VAL_TOP_K:--1}"
VAL_N="${VAL_N:-${ROLLOUT_N}}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-64}"
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-${MICRO_BATCH}}"
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-${PPO_MICRO_BATCH_SIZE_PER_GPU}}"
USE_DYNAMIC_BSZ="${USE_DYNAMIC_BSZ:-true}"
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-16384}"
LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-${PPO_MAX_TOKEN_LEN_PER_GPU}}"
 # Match the conservative, successful C5P GRPO runtime point.  The previous
 # 4B MuPO/MGPO defaults (0.7/49152/48 and non-eager) overfilled vLLM's KV
 # cache: MuPO then timed out in shm_broadcast and MGPO failed in wake_up().
VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.45}"
VLLM_MAX_BATCHED_TOKENS="${VLLM_MAX_BATCHED_TOKENS:-8192}"
VLLM_MAX_SEQS="${VLLM_MAX_SEQS:-8}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-12288}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-true}"
VLLM_FREE_CACHE_ENGINE="${VLLM_FREE_CACHE_ENGINE:-true}"
VLLM_ENABLE_PREFIX_CACHING="${VLLM_ENABLE_PREFIX_CACHING:-false}"
VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING:-true}"
# vLLM's total sequence length must cover the requested response.  Keep the
# data-side cap aligned with the requested engine max_model_len unless the
# caller explicitly supplies a different cap.
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-${VLLM_MAX_MODEL_LEN}}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-0.95}"
TRAIN_TEMPERATURE="${TRAIN_TEMPERATURE:-${ROLLOUT_TEMPERATURE}}"
TRAIN_TOP_P="${TRAIN_TOP_P:-${ROLLOUT_TOP_P}}"
VAL_TEMPERATURE="${VAL_TEMPERATURE:-${ROLLOUT_TEMPERATURE}}"
VAL_TOP_P="${VAL_TOP_P:-${ROLLOUT_TOP_P}}"
# rjob environment injection may preserve literal quote characters.  Strip
# them before passing numeric values to Hydra/OmegaConf; otherwise a value such
# as "1.0" remains a string and config validation fails on `temperature > 0`.
strip_outer_quotes() {
  local value="${1}"
  value="${value#\"}"; value="${value%\"}"
  value="${value#\'}"; value="${value%\'}"
  printf '%s' "${value}"
}
ROLLOUT_TEMPERATURE="$(strip_outer_quotes "${ROLLOUT_TEMPERATURE}")"
ROLLOUT_TOP_P="$(strip_outer_quotes "${ROLLOUT_TOP_P}")"
TRAIN_TEMPERATURE="$(strip_outer_quotes "${TRAIN_TEMPERATURE}")"
TRAIN_TOP_P="$(strip_outer_quotes "${TRAIN_TOP_P}")"
VAL_TEMPERATURE="$(strip_outer_quotes "${VAL_TEMPERATURE}")"
VAL_TOP_P="$(strip_outer_quotes "${VAL_TOP_P}")"
SAVE_FREQ="${SAVE_FREQ:-1000}"
CHECKPOINT_SAVE_CONTENTS="${CHECKPOINT_SAVE_CONTENTS:-model}"
TEST_FREQ="${TEST_FREQ:-40}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-null}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-true}"
GPU_MONITOR_INTERVAL="${GPU_MONITOR_INTERVAL:-15}"
WANDB_MODE="${WANDB_MODE:-offline}"
WANDB_PROJECT="${WANDB_PROJECT:-verl-mupo}"
WANDB_ENTITY="${WANDB_ENTITY:-hanlard2022}"
WANDB_DIR="${WANDB_DIR:-${OUTPUT_DIR}/wandb}"
ACTOR_LR="${ACTOR_LR:-1e-6}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-100}"
USE_KL_LOSS="${USE_KL_LOSS:-false}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.001}"
ENTROPY_COEFF="${ENTROPY_COEFF:-0}"
MUPO_MUTANT_LOSS_WEIGHT="${MUPO_MUTANT_LOSS_WEIGHT:-0.003}"
MUPO_RATIO_LOG_CAP="${MUPO_RATIO_LOG_CAP:-4.0}"
MGPO_USE_PSEUDO_IMPORTANCE="${MGPO_USE_PSEUDO_IMPORTANCE:-false}"
POLICY_LOSS_MODE="${POLICY_LOSS_MODE:-$([[ "${MUPO_OBJECTIVE}" == mgpo ]] && echo mgpo || echo mupo_sft)}"
ANCHOR_ONLY="${ANCHOR_ONLY:-$([[ "${MUPO_OBJECTIVE}" == mgpo ]] && echo false || echo true)}"
if [[ -z "${TRAINER_USE_V1+x}" ]]; then
  # Both MGPO and the nine MuPO searches mutate decoded prompt-aligned C5P
  # responses in the classic loop.  V1 has no equivalent evolution hook.
  TRAINER_USE_V1=false
fi

require_nonempty() {
  local name="$1"
  [[ -n "${!name:-}" ]] || { echo "preflight: ${name} must not be empty" >&2; exit 2; }
}

require_number() {
  local name="$1"
  require_nonempty "${name}"
  [[ "${!name}" =~ ^-?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][-+]?[0-9]+)?$ ]] || {
    echo "preflight: ${name} must be numeric, got '${!name}'" >&2
    exit 2
  }
}

require_integer() {
  local name="$1"
  require_nonempty "${name}"
  [[ "${!name}" =~ ^-?[0-9]+$ ]] || {
    echo "preflight: ${name} must be an integer, got '${!name}'" >&2
    exit 2
  }
}

for name in TRAIN_TEMPERATURE TRAIN_TOP_P VAL_TEMPERATURE VAL_TOP_P \
  ROLLOUT_TEMPERATURE ROLLOUT_TOP_P VLLM_GPU_UTIL ACTOR_LR KL_LOSS_COEF ENTROPY_COEFF \
  MUPO_MUTANT_LOSS_WEIGHT MUPO_RATIO_LOG_CAP; do
  require_number "${name}"
done
for name in GPU TOTAL_EPOCHS TRAIN_BATCH_SIZE VAL_BATCH_SIZE ROLLOUT_N VAL_N MICRO_BATCH \
  PPO_MINI_BATCH_SIZE PPO_MICRO_BATCH_SIZE_PER_GPU LOG_PROB_MICRO_BATCH_SIZE_PER_GPU \
  PPO_MAX_TOKEN_LEN_PER_GPU LOG_PROB_MAX_TOKEN_LEN_PER_GPU VLLM_MAX_BATCHED_TOKENS VLLM_MAX_SEQS VLLM_MAX_MODEL_LEN \
  TEST_FREQ SAVE_FREQ LR_WARMUP_STEPS; do
  require_integer "${name}"
done
for name in USE_DYNAMIC_BSZ VLLM_ASYNC_SCHEDULING VLLM_ENFORCE_EAGER VLLM_FREE_CACHE_ENGINE \
  VLLM_ENABLE_PREFIX_CACHING VAL_BEFORE_TRAIN TRAINER_USE_V1 MGPO_USE_PSEUDO_IMPORTANCE; do
  [[ "${!name}" == true || "${!name}" == false ]] || {
    echo "preflight: ${name} must be true or false, got '${!name}'" >&2
    exit 2
  }
done
(( GPU > 0 && TRAIN_BATCH_SIZE > 0 && ROLLOUT_N > 0 && TEST_FREQ > 0 )) || {
  echo "preflight: GPU, TRAIN_BATCH_SIZE, ROLLOUT_N and TEST_FREQ must be positive" >&2
  exit 2
}
(( MAX_RESPONSE_LENGTH <= VLLM_MAX_MODEL_LEN )) || {
  echo "preflight: MAX_RESPONSE_LENGTH (${MAX_RESPONSE_LENGTH}) cannot exceed VLLM_MAX_MODEL_LEN (${VLLM_MAX_MODEL_LEN})" >&2
  exit 2
}

for path in "${ROOT}" "${MODEL_PATH}" "${TRAIN_DATASET}" "${VAL_DATASET}" "${REWARD_FILE}" "${DEPS_WHEEL_DIR}"; do
  if [[ ! -e "${path}" ]]; then
    echo "required path does not exist: ${path}" >&2
    exit 2
  fi
done
for path in "${DPLM2_REWARD_PLUGIN_DIR}/dplm2_lddt_reward.py" "${STRUCT_TOKENIZER}"; do
  if [[ ! -e "${path}" ]]; then
    echo "required structural reward path does not exist: ${path}" >&2
    exit 2
  fi
done
if [[ ! -x "${TMALIGN_BIN}" ]]; then
  echo "required TMalign binary is missing or not executable: ${TMALIGN_BIN}" >&2
  exit 2
fi

if [[ -e "${OUTPUT_DIR}/submission.started" ]]; then
  echo "refusing to reuse submitted output directory: ${OUTPUT_DIR}" >&2
  exit 2
fi
mkdir -p "${OUTPUT_DIR}"
date -Is > "${OUTPUT_DIR}/submission.started"

JOB_STAMP="$(date +%m%d-%H%M%S)"
STRATEGY_SLUG="$(printf '%s' "${STRATEGY}" | tr '[:upper:]_' '[:lower:]-')"
OBJECTIVE_SLUG="$([[ "${MUPO_OBJECTIVE}" == mgpo ]] && echo mgpo- || true)"
JOB_NAME="verl-mupo-${OBJECTIVE_SLUG}${STRATEGY_SLUG}-${MODEL_TAG}-${GPU}g-${TOTAL_EPOCHS}ep-eval${TEST_FREQ}-${JOB_STAMP}"
WANDB_RUN_NAME="${OBJECTIVE_SLUG}${STRATEGY}-${MODEL_TAG}-${GPU}g-${TOTAL_EPOCHS}ep-${JOB_STAMP}"

rjob submit \
  --name="${JOB_NAME}" \
  --gpu="${GPU}" --cpu=64 --memory=480000 --priority="${RJOB_PRIORITY}" \
  --charged-group=ai4sdata_gpu --private-machine=group \
  --mount=gpfs://gpfs1/ai4sreason:/mnt/shared-storage-user/ai4sreason \
  --mount=gpfs://gpfs2/ai4sreason2:/mnt/shared-storage-gpfs2/ai4sreason2 \
  --image="${IMAGE}" --task-type=normal --host-network=false \
  -e MUPO_ROOT="${ROOT}" \
  -e DEPS_WHEEL_DIR="${DEPS_WHEEL_DIR}" \
  -e PYTHONPATH="${ROOT}:${ROOT}/examples/mupo:${TOKPRO_ROOT}/dplm2:${DPLM_ROOT}/src:${DPLM_ROOT}/vendor/openfold" \
  -e LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" \
  -e CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" \
  -e RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 \
  -e USE_HUB_KERNELS=0 -e VERL_QWEN35_EAGER_KERNELS=1 \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -e MODEL_PATH="${MODEL_PATH}" \
  -e STRATEGY="${STRATEGY}" \
  -e MUPO_OBJECTIVE="${MUPO_OBJECTIVE}" -e MUPO_ENABLED="${MUPO_ENABLED}" \
  -e ADV_ESTIMATOR="${ADV_ESTIMATOR}" -e POLICY_LOSS_MODE="${POLICY_LOSS_MODE}" \
  -e ANCHOR_ONLY="${ANCHOR_ONLY}" -e TRAINER_USE_V1="${TRAINER_USE_V1}" \
  -e TRAIN_DATASET="${TRAIN_DATASET}" -e VAL_DATASET="${VAL_DATASET}" \
  -e REWARD_FILE="${REWARD_FILE}" -e OUTPUT_DIR="${OUTPUT_DIR}" \
  -e DPLM2_REWARD_PLUGIN_DIR="${DPLM2_REWARD_PLUGIN_DIR}" \
  -e DPLM2_REWARD_WEIGHT_TOKEN_ACC="${DPLM2_REWARD_WEIGHT_TOKEN_ACC}" \
  -e DPLM2_REWARD_WEIGHT_LDDT_CA="${DPLM2_REWARD_WEIGHT_LDDT_CA}" \
  -e DPLM2_REWARD_WEIGHT_TM_ALIGN="${DPLM2_REWARD_WEIGHT_TM_ALIGN}" \
  -e DPLM2_REWARD_WEIGHT_FORMAT="${DPLM2_REWARD_WEIGHT_FORMAT}" \
  -e VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1 \
  -e STRUCT_TOKENIZER="${STRUCT_TOKENIZER}" -e TMALIGN_BIN="${TMALIGN_BIN}" \
  -e DPLM2_DECODE_ONLY_STUB_ESM="${DPLM2_DECODE_ONLY_STUB_ESM}" \
  -e DPLM2_REWARD_EAGER_INIT="${DPLM2_REWARD_EAGER_INIT}" \
  -e DPLM2_FAIL_ON_STRUCTURAL_ERROR="${DPLM2_FAIL_ON_STRUCTURAL_ERROR}" \
  -e DPLM2_ALLOW_STRUCTURAL_REWARD_FALLBACK=0 \
  -e REF_MODE="${REF_MODE}" \
  -e DPLM2_DECODE_CACHE_SIZE="${DPLM2_DECODE_CACHE_SIZE}" \
  -e DPLM2_TMALIGN_WORKERS="${DPLM2_TMALIGN_WORKERS}" \
  -e VERL_CUSTOM_REWARD_TORCH_THREADS=1 \
  -e REWARD_NUM_WORKERS="${REWARD_NUM_WORKERS}" \
  -e GPU="${GPU}" -e TOTAL_EPOCHS="${TOTAL_EPOCHS}" \
  -e TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" -e VAL_BATCH_SIZE="${VAL_BATCH_SIZE}" \
  -e ROLLOUT_N="${ROLLOUT_N}" -e MICRO_BATCH="${MICRO_BATCH}" -e CHILDREN_PER_GROUP="${CHILDREN_PER_GROUP}" \
  -e MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH}" -e MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH}" \
  -e PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE}" \
  -e PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU}" \
  -e LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}" \
  -e USE_DYNAMIC_BSZ="${USE_DYNAMIC_BSZ}" -e PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
  -e LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
  -e VLLM_GPU_UTIL="${VLLM_GPU_UTIL}" -e VLLM_MAX_BATCHED_TOKENS="${VLLM_MAX_BATCHED_TOKENS}" \
  -e VLLM_MAX_SEQS="${VLLM_MAX_SEQS}" -e VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN}" \
  -e VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER}" -e VLLM_FREE_CACHE_ENGINE="${VLLM_FREE_CACHE_ENGINE}" \
  -e VLLM_ENABLE_PREFIX_CACHING="${VLLM_ENABLE_PREFIX_CACHING}" \
  -e VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING}" \
  -e SAVE_FREQ="${SAVE_FREQ}" -e TEST_FREQ="${TEST_FREQ}" \
  -e TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS}" -e VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN}" \
  -e GPU_MONITOR_INTERVAL="${GPU_MONITOR_INTERVAL}" \
  -e ACTOR_LR="${ACTOR_LR}" -e LR_WARMUP_STEPS="${LR_WARMUP_STEPS}" -e USE_KL_LOSS="${USE_KL_LOSS}" \
  -e KL_LOSS_COEF="${KL_LOSS_COEF}" -e ENTROPY_COEFF="${ENTROPY_COEFF}" \
  -e MUPO_MUTANT_LOSS_WEIGHT="${MUPO_MUTANT_LOSS_WEIGHT}" \
  -e MUPO_RATIO_LOG_CAP="${MUPO_RATIO_LOG_CAP}" \
  -e MGPO_USE_PSEUDO_IMPORTANCE="${MGPO_USE_PSEUDO_IMPORTANCE}" \
  -e WANDB_MODE="${WANDB_MODE}" -e WANDB_PROJECT="${WANDB_PROJECT}" -e WANDB_ENTITY="${WANDB_ENTITY}" \
  -e ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE}" -e ROLLOUT_TOP_P="${ROLLOUT_TOP_P}" \
  -e TRAIN_TEMPERATURE="${TRAIN_TEMPERATURE}" -e TRAIN_TOP_P="${TRAIN_TOP_P}" \
  -e VAL_TEMPERATURE="${VAL_TEMPERATURE}" -e VAL_TOP_P="${VAL_TOP_P}" -e VAL_TOP_K="${VAL_TOP_K}" -e VAL_N="${VAL_N}" \
  -e WANDB_DIR="${WANDB_DIR}" -e WANDB_RUN_NAME="${WANDB_RUN_NAME}" \
  -- bash -e -c '
    cd "${MUPO_ROOT}"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
    echo "reward=token_acc:${DPLM2_REWARD_WEIGHT_TOKEN_ACC},lddt_ca:${DPLM2_REWARD_WEIGHT_LDDT_CA},tm_align:${DPLM2_REWARD_WEIGHT_TM_ALIGN},format:${DPLM2_REWARD_WEIGHT_FORMAT}"
    echo "reward_plugin_dir=${DPLM2_REWARD_PLUGIN_DIR} tokenizer=${STRUCT_TOKENIZER} tmalign=${TMALIGN_BIN}"
    echo "reward_eager_init=${DPLM2_REWARD_EAGER_INIT} fail_on_structural_error=${DPLM2_FAIL_ON_STRUCTURAL_ERROR} ref_mode=${REF_MODE} ld_library_path=${LD_LIBRARY_PATH}"
    echo "objective=${MUPO_OBJECTIVE} trainer_use_v1=${TRAINER_USE_V1} actor_forward_samples_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU} log_prob_forward_samples_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU} dynamic_bsz=${USE_DYNAMIC_BSZ}"
    nvidia-smi --query-gpu=index,uuid --format=csv,noheader
    python3 -m pip install --no-index --no-deps --find-links="${DEPS_WHEEL_DIR}" \
      vllm==0.18.0 tensordict==0.10.0 pyvers codetiming dill pylatexenc tensorboard torchdata TransferQueue==0.1.8
    python3 -c "import verl.trainer.main_ppo"
    python3 - <<'PY'
from examples.mupo.dplm2_reward import _StructuralScorers
_StructuralScorers()
print("DPLM2 structural reward preflight: decoder, lddt_ca and TM-align initialized")
PY

    mkdir -p "${OUTPUT_DIR}/data" "${OUTPUT_DIR}/rollouts" "${OUTPUT_DIR}/validation" "${WANDB_DIR}"
    GPU_METRICS_FILE="${OUTPUT_DIR}/gpu_metrics.csv"
    echo "timestamp,index,power_draw_w,power_limit_w,gpu_util_pct,memory_util_pct,memory_used_mib,memory_total_mib,sm_clock_mhz" > "${GPU_METRICS_FILE}"
    (
      while true; do
        nvidia-smi \
          --query-gpu=timestamp,index,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used,memory.total,clocks.sm \
          --format=csv,noheader,nounits >> "${GPU_METRICS_FILE}" || true
        sleep "${GPU_MONITOR_INTERVAL}"
      done
    ) &
    GPU_MONITOR_PID=$!
    trap '\''kill "${GPU_MONITOR_PID}" 2>/dev/null || true'\'' EXIT INT TERM
    VERL_TRAIN_FILE="${OUTPUT_DIR}/data/train.verl.jsonl"
    VERL_VAL_FILE="${OUTPUT_DIR}/data/cameo22_gMpo_val.verl.jsonl"
    python3 examples/mupo/prepare_dplm2_jsonl.py "${TRAIN_DATASET}" "${VERL_TRAIN_FILE}"
    python3 examples/mupo/prepare_dplm2_jsonl.py "${VAL_DATASET}" "${VERL_VAL_FILE}"

    python3 -m verl.trainer.main_ppo \
      algorithm.adv_estimator="${ADV_ESTIMATOR}" \
      algorithm.mupo.enabled="${MUPO_ENABLED}" \
      algorithm.mupo.objective="${MUPO_OBJECTIVE}" \
      algorithm.mupo.strategy="${STRATEGY}" \
      algorithm.mupo.children_per_group="${CHILDREN_PER_GROUP}" \
      algorithm.mupo.anchor_only="${ANCHOR_ONLY}" \
      algorithm.mupo.mgpo_use_pseudo_importance="${MGPO_USE_PSEUDO_IMPORTANCE}" \
      actor_rollout_ref.actor.policy_loss.loss_mode="${POLICY_LOSS_MODE}" \
      actor_rollout_ref.actor.policy_loss.mupo_mutant_loss_weight="${MUPO_MUTANT_LOSS_WEIGHT}" \
      actor_rollout_ref.actor.policy_loss.mupo_ratio_log_cap="${MUPO_RATIO_LOG_CAP}" \
      actor_rollout_ref.actor.checkpoint.save_contents='[model]' \
      actor_rollout_ref.actor.optim.lr="${ACTOR_LR}" \
      actor_rollout_ref.actor.optim.lr_warmup_steps="${LR_WARMUP_STEPS}" \
      actor_rollout_ref.actor.use_kl_loss="${USE_KL_LOSS}" \
      actor_rollout_ref.actor.kl_loss_coef="${KL_LOSS_COEF}" \
      actor_rollout_ref.actor.entropy_coeff="${ENTROPY_COEFF}" \
      actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
      actor_rollout_ref.rollout.name=vllm \
      actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
      actor_rollout_ref.rollout.max_model_len="${VLLM_MAX_MODEL_LEN}" \
      actor_rollout_ref.rollout.max_num_batched_tokens="${VLLM_MAX_BATCHED_TOKENS}" \
      actor_rollout_ref.rollout.max_num_seqs="${VLLM_MAX_SEQS}" \
      actor_rollout_ref.rollout.gpu_memory_utilization="${VLLM_GPU_UTIL}" \
      actor_rollout_ref.rollout.enable_chunked_prefill=true \
      actor_rollout_ref.rollout.enable_prefix_caching="${VLLM_ENABLE_PREFIX_CACHING}" \
      actor_rollout_ref.rollout.free_cache_engine="${VLLM_FREE_CACHE_ENGINE}" \
      actor_rollout_ref.rollout.enforce_eager="${VLLM_ENFORCE_EAGER}" \
      +actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only=true \
      +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling="${VLLM_ASYNC_SCHEDULING}" \
      actor_rollout_ref.rollout.temperature="${ROLLOUT_TEMPERATURE}" \
      actor_rollout_ref.rollout.top_p="${ROLLOUT_TOP_P}" \
      actor_rollout_ref.rollout.val_kwargs.temperature="${VAL_TEMPERATURE}" \
      actor_rollout_ref.rollout.val_kwargs.top_p="${VAL_TOP_P}" \
      actor_rollout_ref.rollout.val_kwargs.top_k="${VAL_TOP_K}" \
      actor_rollout_ref.rollout.val_kwargs.do_sample=true \
      actor_rollout_ref.rollout.val_kwargs.n="${VAL_N}" \
      actor_rollout_ref.actor.use_torch_compile=false \
      actor_rollout_ref.ref.use_torch_compile=false \
      actor_rollout_ref.model.use_remove_padding=false \
      +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
      actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
      actor_rollout_ref.actor.use_dynamic_bsz="${USE_DYNAMIC_BSZ}" \
      actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
      actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BATCH}" \
      actor_rollout_ref.ref.log_prob_use_dynamic_bsz="${USE_DYNAMIC_BSZ}" \
      actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
      actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH}" \
      actor_rollout_ref.rollout.log_prob_use_dynamic_bsz="${USE_DYNAMIC_BSZ}" \
      actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
      actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH}" \
      reward.reward_manager.skip_special_tokens=false \
      reward.num_workers="${REWARD_NUM_WORKERS}" \
      reward.custom_reward_function.path="${REWARD_FILE}" \
      +data.apply_chat_template_kwargs.enable_thinking=false \
      data.train_files="${VERL_TRAIN_FILE}" \
      data.val_files="${VERL_VAL_FILE}" \
      data.train_batch_size="${TRAIN_BATCH_SIZE}" \
      data.val_batch_size="${VAL_BATCH_SIZE}" \
      data.dataloader_num_workers=0 \
      data.train_max_samples=-1 \
      data.val_max_samples=-1 \
      data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
      data.max_response_length="${MAX_RESPONSE_LENGTH}" \
      data.filter_overlong_prompts=true \
      data.truncation=error \
      actor_rollout_ref.model.path="${MODEL_PATH}" \
      trainer.n_gpus_per_node="${GPU}" \
      trainer.nnodes=1 \
      trainer.use_v1="${TRAINER_USE_V1}" \
      trainer.total_epochs="${TOTAL_EPOCHS}" \
      trainer.total_training_steps="${TOTAL_TRAINING_STEPS}" \
      trainer.val_before_train="${VAL_BEFORE_TRAIN}" \
      trainer.logger='"'"'["console","wandb"]'"'"' \
      trainer.rollout_data_dir="${OUTPUT_DIR}/rollouts" \
      trainer.validation_data_dir="${OUTPUT_DIR}/validation" \
      trainer.save_freq="${SAVE_FREQ}" \
      trainer.test_freq="${TEST_FREQ}" \
      trainer.project_name="${WANDB_PROJECT}" \
      trainer.experiment_name="${WANDB_RUN_NAME}" \
      trainer.default_local_dir="${OUTPUT_DIR}"
  '

echo "submitted ${JOB_NAME}"
echo "output ${OUTPUT_DIR}"
