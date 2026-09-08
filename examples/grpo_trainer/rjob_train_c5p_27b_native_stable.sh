#!/usr/bin/env bash
set -euo pipefail

# Native GRPO for the 27B C5P checkpoint.  This is intentionally separate from
# the MuPO/BatchCluster launcher: no mutation or TOPR settings are injected.
# The memory plan is TP8 + FSDP2 full offload + micro-batch 1 + token-balanced
# dynamic batching.  V1 is explicitly disabled because the earlier 27B V1
# probes failed inside the vLLM memory-pool path before training.
ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
DEPS_WHEEL_DIR="${DEPS_WHEEL_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-deps/wheels-py311-cu128}"
IMAGE="${IMAGE:-registry.h.pjlab.org.cn/ailab-ai4sdata/modelscope-swift:ubuntu22.04-cuda12.8.1-py311-torch2.10.0-vllm0.17.1-modelscope1.34.0-swift4.1.0_esm_dplm}"
MODEL_PATH="${MODEL_PATH:-/mnt/shared-storage-user/ai4sreason/wangaoran/ckpts/scireasoner2/qwen3.5-27B-dplm2-formatC5P-task1-first25pct-128gpu-3ep-20260814/hf-exports/checkpoint-2720}"
TRAIN_DATASET="${TRAIN_DATASET:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1.jsonl}"
VAL_DATASET="${VAL_DATASET:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/mupo-4b-3ep-eval80-recordfix-20260817-1905/qdpp/eval/cameo22_gMpo_val.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/native-grpo-c5p-27b-tp8-offload-$(date +%Y%m%d-%H%M%S)}"
REWARD_FILE="${REWARD_FILE:-${ROOT}/examples/mupo/dplm2_reward_c5p.py}"
DPLM2_REWARD_PLUGIN_DIR="${DPLM2_REWARD_PLUGIN_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/test_esm/dplm/rest}"
TOKPRO_ROOT="${TOKPRO_ROOT:-/mnt/shared-storage-user/wangaoran/Tok-PRO}"
DPLM_ROOT="${DPLM_ROOT:-${TOKPRO_ROOT}/external/dplm}"
STRUCT_TOKENIZER="${STRUCT_TOKENIZER:-/mnt/shared-storage-user/wangaoran/airkingbd_struct_tokenizer_local_path_20260510}"
TMALIGN_BIN="${TMALIGN_BIN:-/mnt/shared-storage-user/ai4sreason/scireason_2/data/evals/scireasoner2/qwen35_dplm2_oracleaa_matched_20260716/cameo22/structure_metrics/checkpoint_roots/clean_maskaa_lr4e4_c1985_oracleaa/bin/TMalign}"

GPU=8
CUDA_DEVICE_LIST="${CUDA_DEVICE_LIST:-0,1,2,3,4,5,6,7}"
PRIORITY="${RJOB_PRIORITY:-5}"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.45}"
ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-8192}"
ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-8}"
ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-12288}"
VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING:-true}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-true}"
VLLM_FREE_CACHE_ENGINE="${VLLM_FREE_CACHE_ENGINE:-true}"
VLLM_ENABLE_PREFIX_CACHING="${VLLM_ENABLE_PREFIX_CACHING:-false}"
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-6144}"
LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-${PPO_MAX_TOKEN_LEN_PER_GPU}}"
MICRO_BATCH="${MICRO_BATCH:-1}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
BALANCE_BATCH="${BALANCE_BATCH:-true}"
ROLLOUT_N="${ROLLOUT_N:-8}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-0.95}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-false}"
TOTAL_STEPS="${TOTAL_STEPS:-10000}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-8192}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-100}"
JOB_STAMP="$(date +%m%d-%H%M%S)"
JOB_NAME="verl-native-grpo-c5p-27b-tp8-offload-8g-3ep-eval40-${JOB_STAMP}"

for path in "${ROOT}" "${MODEL_PATH}" "${TRAIN_DATASET}" "${VAL_DATASET}" "${REWARD_FILE}" \
  "${DPLM2_REWARD_PLUGIN_DIR}/dplm2_lddt_reward.py" "${DEPS_WHEEL_DIR}" "${STRUCT_TOKENIZER}" "${TMALIGN_BIN}"; do
  [[ -e "${path}" ]] || { echo "required path missing: ${path}" >&2; exit 2; }
done
[[ ! -e "${OUTPUT_DIR}/submission.started" ]] || { echo "refusing reused output: ${OUTPUT_DIR}" >&2; exit 2; }

# Ray assigns CUDA devices per worker/rank; a forced global map caused
# Duplicate GPU/NCCL failures in the earlier native GRPO attempts.
rjob submit --name="${JOB_NAME}" --gpu=8 --cpu=96 --memory=800000 --priority="${PRIORITY}" \
  --charged-group=ai4sdata_gpu --private-machine=group \
  --mount=gpfs://gpfs1/ai4sreason:/mnt/shared-storage-user/ai4sreason \
  --mount=gpfs://gpfs2/ai4sreason2:/mnt/shared-storage-gpfs2/ai4sreason2 \
  --image="${IMAGE}" --task-type=normal --host-network=false \
  -e VERL_ROOT="${ROOT}" -e MODEL_PATH="${MODEL_PATH}" \
  -e TRAIN_DATASET="${TRAIN_DATASET}" -e VAL_DATASET="${VAL_DATASET}" \
  -e DEPS_WHEEL_DIR="${DEPS_WHEEL_DIR}" -e OUTPUT_DIR="${OUTPUT_DIR}" \
  -e REWARD_FILE="${REWARD_FILE}" -e JOB_NAME="${JOB_NAME}" \
  -e TOKPRO_ROOT="${TOKPRO_ROOT}" -e DPLM_ROOT="${DPLM_ROOT}" \
  -e PYTHONPATH="${ROOT}:${ROOT}/examples/mupo:${TOKPRO_ROOT}/dplm2:${DPLM_ROOT}/src:${DPLM_ROOT}/vendor/openfold" \
  -e LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/usr/local/nvidia/lib64}" \
  -e CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" -e RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 \
  -e DPLM2_REWARD_PLUGIN_DIR="${DPLM2_REWARD_PLUGIN_DIR}" \
  -e STRUCT_TOKENIZER="${STRUCT_TOKENIZER}" -e TMALIGN_BIN="${TMALIGN_BIN}" \
  -e DPLM2_DECODE_ONLY_STUB_ESM=1 -e DPLM2_REWARD_EAGER_INIT=1 -e REF_MODE=gt_decode \
  -e DPLM2_DECODE_CACHE_SIZE=64 -e DPLM2_TMALIGN_WORKERS=8 \
  -e VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1 -e VERL_CUSTOM_REWARD_TORCH_THREADS=1 \
  -e USE_HUB_KERNELS=0 -e VERL_QWEN35_EAGER_KERNELS=1 \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -e WANDB_MODE=offline -e WANDB_ENTITY=hanlard2022 -e WANDB_PROJECT=verl-mupo \
  -e ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION}" \
  -e ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS}" \
  -e ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS}" \
  -e ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN}" \
  -e VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING}" -e VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER}" \
  -e VLLM_FREE_CACHE_ENGINE="${VLLM_FREE_CACHE_ENGINE}" -e VLLM_ENABLE_PREFIX_CACHING="${VLLM_ENABLE_PREFIX_CACHING}" \
  -e PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU}" -e LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
  -e MICRO_BATCH="${MICRO_BATCH}" -e PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE}" -e BALANCE_BATCH="${BALANCE_BATCH}" -e ROLLOUT_N="${ROLLOUT_N}" \
  -e ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE}" -e ROLLOUT_TOP_P="${ROLLOUT_TOP_P}" \
  -e VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN}" \
  -e MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH}" \
  -e TOTAL_STEPS="${TOTAL_STEPS}" \
  -e LR_WARMUP_STEPS="${LR_WARMUP_STEPS}" \
  -e WANDB_DIR="${OUTPUT_DIR}/wandb" \
  -- bash -e -c '
    set -euo pipefail
    export PYTHONPATH="${PYTHONPATH}"
    export TOKPRO_ROOT DPLM_ROOT DPLM2_REWARD_PLUGIN_DIR STRUCT_TOKENIZER TMALIGN_BIN
    export DPLM2_DECODE_ONLY_STUB_ESM DPLM2_REWARD_EAGER_INIT REF_MODE
    export VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS VERL_CUSTOM_REWARD_TORCH_THREADS
    cd "${VERL_ROOT}"
    mkdir -p "${OUTPUT_DIR}/data" "${OUTPUT_DIR}/rollouts" "${OUTPUT_DIR}/validation" "${WANDB_DIR}"
    export PYTHONUNBUFFERED=1
    exec > >(tee -a "${OUTPUT_DIR}/train.log") 2>&1
    echo "train_log=${OUTPUT_DIR}/train.log"
    date -Is > "${OUTPUT_DIR}/submission.started"
    python3 -m pip install --no-index --no-deps --find-links="${DEPS_WHEEL_DIR}" \
      vllm==0.18.0 tensordict==0.10.0 pyvers codetiming dill pylatexenc tensorboard torchdata "TransferQueue==0.1.8"
    python3 examples/mupo/prepare_dplm2_jsonl.py "${TRAIN_DATASET}" "${OUTPUT_DIR}/data/train.jsonl"
    cp ${VAL_DATASET} ${OUTPUT_DIR}/data/val.jsonl
    echo "timestamp,index,power_draw_w,power_limit_w,gpu_util_pct,memory_util_pct,memory_used_mib,memory_total_mib" > "${OUTPUT_DIR}/gpu_metrics.csv"
    (while true; do nvidia-smi --query-gpu=timestamp,index,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv,noheader,nounits >> "${OUTPUT_DIR}/gpu_metrics.csv" || true; sleep 15; done) & MON=$!
    trap '\''kill "${MON}" 2>/dev/null || true'\'' EXIT INT TERM
    python3 -m verl.trainer.main_ppo \
      algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false algorithm.mupo.enabled=false \
      actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
      data.train_files="${OUTPUT_DIR}/data/train.jsonl" data.val_files="${OUTPUT_DIR}/data/val.jsonl" \
      data.train_batch_size=8 data.val_batch_size=8 data.dataloader_num_workers=0 \
      data.train_max_samples=-1 data.val_max_samples=-1 \
      data.max_prompt_length=2048 data.max_response_length="${MAX_RESPONSE_LENGTH}" \
      data.filter_overlong_prompts=true data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false \
      actor_rollout_ref.model.path="${MODEL_PATH}" actor_rollout_ref.model.use_remove_padding=false \
      +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
      actor_rollout_ref.model.enable_gradient_checkpointing=true \
      actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
      actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BATCH}" actor_rollout_ref.actor.use_dynamic_bsz=true \
      actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
      actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.lr_warmup_steps="${LR_WARMUP_STEPS}" \
      actor_rollout_ref.actor.use_torch_compile=false \
      actor_rollout_ref.actor.fsdp_config.fsdp_size=8 actor_rollout_ref.actor.fsdp_config.reshard_after_forward=true \
      actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=true \
      actor_rollout_ref.actor.fsdp_config.entropy_from_logits_with_chunking=true \
      actor_rollout_ref.actor.fsdp_config.offload_policy=true \
      actor_rollout_ref.actor.fsdp_config.param_offload=true \
      actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
      actor_rollout_ref.ref.strategy=fsdp2 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true \
      actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH}" actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
      actor_rollout_ref.ref.fsdp_config.fsdp_size=8 actor_rollout_ref.ref.fsdp_config.param_offload=true \
      actor_rollout_ref.ref.fsdp_config.reshard_after_forward=true actor_rollout_ref.ref.fsdp_config.offload_policy=true \
      actor_rollout_ref.ref.use_torch_compile=false \
      actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
      actor_rollout_ref.rollout.tensor_model_parallel_size=8 \
      actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
      actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH}" \
      actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
      actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION}" \
      actor_rollout_ref.rollout.max_model_len="${ROLLOUT_MAX_MODEL_LEN}" \
      actor_rollout_ref.rollout.max_num_batched_tokens="${ROLLOUT_MAX_NUM_BATCHED_TOKENS}" actor_rollout_ref.rollout.max_num_seqs="${ROLLOUT_MAX_NUM_SEQS}" \
      actor_rollout_ref.rollout.enable_chunked_prefill=true actor_rollout_ref.rollout.enable_prefix_caching="${VLLM_ENABLE_PREFIX_CACHING}" \
      actor_rollout_ref.rollout.free_cache_engine="${VLLM_FREE_CACHE_ENGINE}" actor_rollout_ref.rollout.enforce_eager="${VLLM_ENFORCE_EAGER}" \
      +actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only=true \
      +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling="${VLLM_ASYNC_SCHEDULING}" \
      actor_rollout_ref.rollout.temperature="${ROLLOUT_TEMPERATURE}" actor_rollout_ref.rollout.top_p="${ROLLOUT_TOP_P}" \
      reward.num_workers=8 reward.reward_manager.skip_special_tokens=false \
      reward.custom_reward_function.path="${REWARD_FILE}" \
      trainer.n_gpus_per_node=8 trainer.nnodes=1 trainer.use_v1=false trainer.balance_batch="${BALANCE_BATCH}" \
      trainer.total_epochs=3 trainer.total_training_steps="${TOTAL_STEPS}" trainer.val_before_train=false \
      trainer.test_freq=40 trainer.save_freq=-1 trainer.logger='["console","wandb"]' \
      trainer.project_name=verl-mupo trainer.experiment_name="${JOB_NAME}" \
      trainer.default_local_dir="${OUTPUT_DIR}" trainer.rollout_data_dir="${OUTPUT_DIR}/rollouts" \
      trainer.validation_data_dir="${OUTPUT_DIR}/validation"
  '
echo "submitted ${JOB_NAME}"
echo "output ${OUTPUT_DIR}"
