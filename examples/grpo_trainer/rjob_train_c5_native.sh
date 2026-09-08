#!/usr/bin/env bash
set -euo pipefail

# Native VERL GRPO C5 baseline.  This launcher intentionally does not pass any
# MuPO/evolution/TOPR configuration; only the shared C5 reward adapter is
# reused.  The legacy trainer is selected explicitly because the current V1
# path is the source of the failed GRPO runs (duplicate GPU, illegal access,
# and vLLM store failures).
ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
DEPS_WHEEL_DIR="${DEPS_WHEEL_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-deps/wheels-py311-cu128}"
IMAGE="${IMAGE:-registry.h.pjlab.org.cn/ailab-ai4sdata/modelscope-swift:ubuntu22.04-cuda12.8.1-py311-torch2.10.0-vllm0.17.1-modelscope1.34.0-swift4.1.0_esm_dplm}"
MODEL_PATH="${MODEL_PATH:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/ckpts/checkpoint-33960}"
TRAIN_DATASET="${TRAIN_DATASET:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1.jsonl}"
VAL_DATASET="${VAL_DATASET:?set VAL_DATASET to a C5 validation jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:?set OUTPUT_DIR to a new directory}"
REWARD_FILE="${REWARD_FILE:-${ROOT}/examples/mupo/dplm2_reward.py}"
DPLM2_REWARD_PLUGIN_DIR="${DPLM2_REWARD_PLUGIN_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/test_esm/dplm/rest}"
TOKPRO_ROOT="${TOKPRO_ROOT:-/mnt/shared-storage-user/ai4sreason/wangaoran/Tok-PRO}"
DPLM_ROOT="${DPLM_ROOT:-${TOKPRO_ROOT}/external/dplm}"
STRUCT_TOKENIZER="${STRUCT_TOKENIZER:-/mnt/shared-storage-user/ai4sreason/wangaoran/airkingbd_struct_tokenizer_local_path_20260510}"
TMALIGN_BIN="${TMALIGN_BIN:-/mnt/shared-storage-user/ai4sreason/scireason_2/data/evals/scireasoner2/qwen35_dplm2_oracleaa_matched_20260716/cameo22/structure_metrics/checkpoint_roots/clean_maskaa_lr4e4_c1985_oracleaa/bin/TMalign}"
GPU="${GPU:-8}"
CUDA_DEVICE_LIST="${CUDA_DEVICE_LIST:-0,1,2,3,4,5,6,7}"
PRIORITY="${RJOB_PRIORITY:-5}"
EPOCHS="${TOTAL_EPOCHS:-3}"
TRAIN_BATCH="${TRAIN_BATCH_SIZE:-64}"
VAL_BATCH="${VAL_BATCH_SIZE:-32}"
ROLLOUT_N="${ROLLOUT_N:-8}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-${TRAIN_BATCH}}"
TEST_FREQ="${TEST_FREQ:-40}"
TOTAL_STEPS="${TOTAL_STEPS:-10000}"
 # Keep the native 4B path on the same Qwen3.5 execution path as the
 # known-good MuPO/27B launchers.  The previous 32768/65536/64/0.88 defaults
 # exercised the packed remove-padding kernel and failed in
 # qwen3_5_gated_delta_net_forward with a CUDA illegal-memory-access.
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-${TOKEN_CAP:-24576}}"
LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-${PPO_MAX_TOKEN_LEN_PER_GPU}}"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-${VLLM_UTIL:-0.80}}"
ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-${MAX_BATCHED:-49152}}"
ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-${MAX_SEQS:-48}}"
ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-12288}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-false}"
VLLM_FREE_CACHE_ENGINE="${VLLM_FREE_CACHE_ENGINE:-true}"
VLLM_ENABLE_PREFIX_CACHING="${VLLM_ENABLE_PREFIX_CACHING:-true}"
VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING:-true}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-100}"
MICRO_BATCH="${MICRO_BATCH:-${PPO_MICRO_BATCH_SIZE_PER_GPU:-2}}"
TRAIN_TEMPERATURE="${TRAIN_TEMPERATURE:-1.0}"
TRAIN_TOP_P="${TRAIN_TOP_P:-0.95}"
VAL_TEMPERATURE="${VAL_TEMPERATURE:-1.0}"
VAL_TOP_P="${VAL_TOP_P:-0.95}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-${TRAIN_TEMPERATURE}}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-${TRAIN_TOP_P}}"
WANDB_PROJECT="${WANDB_PROJECT:-verl-mupo}"
WANDB_ENTITY="${WANDB_ENTITY:-hanlard2022}"
WANDB_MODE="${WANDB_MODE:-offline}"
JOB_STAMP="$(date +%m%d-%H%M%S)"
JOB_NAME="verl-native-grpo-c5-4b-${GPU}g-${EPOCHS}ep-eval${TEST_FREQ}-${JOB_STAMP}"

for p in "${ROOT}" "${MODEL_PATH}" "${TRAIN_DATASET}" "${VAL_DATASET}" "${REWARD_FILE}" "${DEPS_WHEEL_DIR}" \
  "${DPLM2_REWARD_PLUGIN_DIR}/dplm2_lddt_reward.py" "${STRUCT_TOKENIZER}" "${TMALIGN_BIN}"; do
  [[ -e "$p" ]] || { echo "required path does not exist: $p" >&2; exit 2; }
done
for pair in "GPU:${GPU}" "EPOCHS:${EPOCHS}" "TRAIN_BATCH:${TRAIN_BATCH}" "ROLLOUT_N:${ROLLOUT_N}" \
  "TEST_FREQ:${TEST_FREQ}" "PPO_MAX_TOKEN_LEN_PER_GPU:${PPO_MAX_TOKEN_LEN_PER_GPU}" "MICRO_BATCH:${MICRO_BATCH}" "LR_WARMUP_STEPS:${LR_WARMUP_STEPS}"; do
  name="${pair%%:*}"; value="${pair#*:}"
  [[ "${value}" =~ ^[0-9]+$ && "${value}" -gt 0 ]] || { echo "preflight: ${name} invalid: '${value}'" >&2; exit 2; }
done
for pair in "ROLLOUT_GPU_MEMORY_UTILIZATION:${ROLLOUT_GPU_MEMORY_UTILIZATION}" "TRAIN_TEMPERATURE:${TRAIN_TEMPERATURE}" "TRAIN_TOP_P:${TRAIN_TOP_P}" \
  "VAL_TEMPERATURE:${VAL_TEMPERATURE}" "VAL_TOP_P:${VAL_TOP_P}"; do
  name="${pair%%:*}"; value="${pair#*:}"
  [[ "${value}" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] || { echo "preflight: ${name} invalid: '${value}'" >&2; exit 2; }
done
[[ ! -e "${OUTPUT_DIR}/submission.started" ]] || { echo "refusing reused output: ${OUTPUT_DIR}" >&2; exit 2; }

# Let Ray assign each worker's CUDA device/rank.  Forcing a global
# CUDA_VISIBLE_DEVICES together with the Ray worker map caused Duplicate GPU
# failures in the native GRPO jobs.
rjob submit --name="${JOB_NAME}" --gpu="${GPU}" --cpu=64 --memory=480000 --priority="${PRIORITY}" \
  --charged-group=ai4sdata_gpu --private-machine=group \
  --mount=gpfs://gpfs1/ai4sreason:/mnt/shared-storage-user/ai4sreason \
  --mount=gpfs://gpfs2/ai4sreason2:/mnt/shared-storage-gpfs2/ai4sreason2 \
  --image="${IMAGE}" --task-type=normal --host-network=false \
  -e VERL_ROOT="${ROOT}" -e TOKPRO_ROOT="${TOKPRO_ROOT}" -e DPLM_ROOT="${DPLM_ROOT}" \
  -e PYTHONPATH="${ROOT}:${ROOT}/examples/mupo:${TOKPRO_ROOT}/dplm2:${DPLM_ROOT}/src:${DPLM_ROOT}/vendor/openfold" \
  -e LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/usr/local/nvidia/lib64}" \
  -e CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" -e RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 \
  -e DEPS_WHEEL_DIR="${DEPS_WHEEL_DIR}" \
  -e MODEL_PATH="${MODEL_PATH}" -e TRAIN_DATASET="${TRAIN_DATASET}" -e VAL_DATASET="${VAL_DATASET}" \
  -e REWARD_FILE="${REWARD_FILE}" -e OUTPUT_DIR="${OUTPUT_DIR}" -e GPU="${GPU}" \
  -e DPLM2_REWARD_PLUGIN_DIR="${DPLM2_REWARD_PLUGIN_DIR}" -e STRUCT_TOKENIZER="${STRUCT_TOKENIZER}" -e TMALIGN_BIN="${TMALIGN_BIN}" \
  -e DPLM2_DECODE_ONLY_STUB_ESM=1 -e DPLM2_REWARD_EAGER_INIT=1 -e REF_MODE=gt_decode -e DPLM2_DECODE_CACHE_SIZE=256 -e DPLM2_TMALIGN_WORKERS=8 \
  -e DPLM2_REWARD_WEIGHT_TOKEN_ACC=0.20 -e DPLM2_REWARD_WEIGHT_LDDT_CA=0.10 -e DPLM2_REWARD_WEIGHT_TM_ALIGN=1.00 -e DPLM2_REWARD_WEIGHT_FORMAT=0.00 \
  -e VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1 -e VERL_CUSTOM_REWARD_TORCH_THREADS=1 \
  -e VERL_NESTED_TENSOR_SAFE_INDEX=1 \
  -e TRAIN_BATCH="${TRAIN_BATCH}" -e VAL_BATCH="${VAL_BATCH}" -e ROLLOUT_N="${ROLLOUT_N}" \
  -e PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE}" -e PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
  -e LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" -e MICRO_BATCH="${MICRO_BATCH}" \
  -e ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION}" \
  -e ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS}" -e ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS}" \
  -e ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN}" -e VLLM_FREE_CACHE_ENGINE="${VLLM_FREE_CACHE_ENGINE}" \
  -e VLLM_ENABLE_PREFIX_CACHING="${VLLM_ENABLE_PREFIX_CACHING}" \
  -e ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE}" -e ROLLOUT_TOP_P="${ROLLOUT_TOP_P}" \
  -e EPOCHS="${EPOCHS}" -e TEST_FREQ="${TEST_FREQ}" \
  -e TOTAL_STEPS="${TOTAL_STEPS}" \
  -e TRAIN_TEMPERATURE="${TRAIN_TEMPERATURE}" -e TRAIN_TOP_P="${TRAIN_TOP_P}" \
  -e VAL_TEMPERATURE="${VAL_TEMPERATURE}" -e VAL_TOP_P="${VAL_TOP_P}" \
  -e JOB_NAME="${JOB_NAME}" \
  -e WANDB_PROJECT="${WANDB_PROJECT}" -e WANDB_ENTITY="${WANDB_ENTITY}" -e WANDB_MODE="${WANDB_MODE}" \
  -e USE_HUB_KERNELS=0 -e VERL_QWEN35_EAGER_KERNELS=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -e VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER}" -e VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING}" \
  -e LR_WARMUP_STEPS="${LR_WARMUP_STEPS}" \
  -- bash -e -c '
    set -euo pipefail
    export PYTHONPATH="${PYTHONPATH}"
    export TOKPRO_ROOT DPLM_ROOT DPLM2_REWARD_PLUGIN_DIR STRUCT_TOKENIZER TMALIGN_BIN
    export DPLM2_DECODE_ONLY_STUB_ESM DPLM2_REWARD_EAGER_INIT REF_MODE
    export VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS VERL_CUSTOM_REWARD_TORCH_THREADS VERL_NESTED_TENSOR_SAFE_INDEX
    cd "${VERL_ROOT}"; mkdir -p "${OUTPUT_DIR}/data" "${OUTPUT_DIR}/rollouts" "${OUTPUT_DIR}/validation" "${OUTPUT_DIR}/wandb"
    export PYTHONUNBUFFERED=1
    exec > >(tee -a "${OUTPUT_DIR}/train.log") 2>&1
    echo "train_log=${OUTPUT_DIR}/train.log"
    date -Is > "${OUTPUT_DIR}/submission.started"
    python3 -m pip install --no-index --no-deps --find-links="${DEPS_WHEEL_DIR}" vllm==0.18.0 tensordict==0.10.0 pyvers codetiming dill pylatexenc tensorboard torchdata "TransferQueue==0.1.8"
    python3 examples/mupo/prepare_dplm2_jsonl.py "${TRAIN_DATASET}" "${OUTPUT_DIR}/data/train.jsonl"
    python3 examples/mupo/prepare_dplm2_jsonl.py "${VAL_DATASET}" "${OUTPUT_DIR}/data/val.jsonl"
    echo "timestamp,index,power_draw_w,power_limit_w,gpu_util_pct,memory_util_pct,memory_used_mib,memory_total_mib" > "${OUTPUT_DIR}/gpu_metrics.csv"
    (while true; do nvidia-smi --query-gpu=timestamp,index,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv,noheader,nounits >> "${OUTPUT_DIR}/gpu_metrics.csv" || true; sleep 15; done) & MON=$!
    trap '\''kill "${MON}" 2>/dev/null || true'\'' EXIT INT TERM
    python3 -m verl.trainer.main_ppo \
      algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false algorithm.mupo.enabled=false \
      actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
      actor_rollout_ref.rollout.n="${ROLLOUT_N}" actor_rollout_ref.rollout.name=vllm \
      actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION}" \
      actor_rollout_ref.rollout.enforce_eager="${VLLM_ENFORCE_EAGER}" \
      actor_rollout_ref.rollout.max_model_len="${ROLLOUT_MAX_MODEL_LEN}" \
      actor_rollout_ref.rollout.max_num_batched_tokens="${ROLLOUT_MAX_NUM_BATCHED_TOKENS}" actor_rollout_ref.rollout.max_num_seqs="${ROLLOUT_MAX_NUM_SEQS}" \
      actor_rollout_ref.rollout.enable_chunked_prefill=true actor_rollout_ref.rollout.enable_prefix_caching="${VLLM_ENABLE_PREFIX_CACHING}" \
      actor_rollout_ref.rollout.free_cache_engine="${VLLM_FREE_CACHE_ENGINE}" \
      actor_rollout_ref.rollout.temperature="${ROLLOUT_TEMPERATURE}" actor_rollout_ref.rollout.top_p="${ROLLOUT_TOP_P}" \
      actor_rollout_ref.rollout.val_kwargs.temperature="${VAL_TEMPERATURE}" actor_rollout_ref.rollout.val_kwargs.top_p="${VAL_TOP_P}" \
      +actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only=true \
      +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling="${VLLM_ASYNC_SCHEDULING}" \
      actor_rollout_ref.model.use_remove_padding=false \
      +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
      actor_rollout_ref.actor.use_torch_compile=false actor_rollout_ref.ref.use_torch_compile=false \
      actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BATCH}" \
      actor_rollout_ref.actor.optim.lr_warmup_steps="${LR_WARMUP_STEPS}" \
      actor_rollout_ref.actor.use_dynamic_bsz=true actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
      actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
      actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH}" \
      reward.reward_manager.skip_special_tokens=false reward.custom_reward_function.path="${REWARD_FILE}" \
      +data.apply_chat_template_kwargs.enable_thinking=false \
      data.train_files="${OUTPUT_DIR}/data/train.jsonl" data.val_files="${OUTPUT_DIR}/data/val.jsonl" data.train_batch_size="${TRAIN_BATCH}" data.val_batch_size="${VAL_BATCH}" \
      data.max_prompt_length=2048 data.max_response_length=9216 data.filter_overlong_prompts=true data.truncation=error \
      actor_rollout_ref.model.path="${MODEL_PATH}" trainer.n_gpus_per_node="${GPU}" trainer.nnodes=1 trainer.use_v1=false \
      trainer.total_epochs="${EPOCHS}" trainer.total_training_steps="${TOTAL_STEPS}" trainer.val_before_train=false \
      trainer.logger="[\"console\",\"wandb\"]" trainer.rollout_data_dir="${OUTPUT_DIR}/rollouts" trainer.validation_data_dir="${OUTPUT_DIR}/validation" \
      trainer.save_freq=-1 trainer.test_freq="${TEST_FREQ}" trainer.project_name="${WANDB_PROJECT}" \
      trainer.experiment_name="${JOB_NAME}" trainer.default_local_dir="${OUTPUT_DIR}"
  '
echo "submitted ${JOB_NAME}"; echo "output ${OUTPUT_DIR}"
