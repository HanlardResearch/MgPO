#!/usr/bin/env bash
set -euo pipefail

# Direct 8-GPU native VERL GRPO debug/training launcher for the C5 format.
# This intentionally uses the stable V0 runtime used by the BatchCluster-QD
# experiments and disables all MuPO/evolution logic.
ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
MODEL="${MODEL:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/ckpts/checkpoint-33960}"
TRAIN="${TRAIN:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1.jsonl}"
# This validation set is the schema-compatible C5/DPLM2 export used by the
# stable BatchCluster-QD runs.  The former TOPR-LFQ path was stale and is not
# present on the shared filesystem.  Keep VAL overridable for other datasets.
VAL="${VAL:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/mupo-4b-3ep-eval80-recordfix-20260817-1905/qdpp/eval/cameo22_gMpo_val.jsonl}"
REWARD="${REWARD:-${ROOT}/examples/mupo/dplm2_reward.py}"
PLUGIN="${PLUGIN:-/mnt/shared-storage-user/ai4sreason/zhanghan2/test_esm/dplm/rest}"
TOKPRO="${TOKPRO:-${TOKPRO_ROOT:-/mnt/shared-storage-user/ai4sreason/wangaoran/Tok-PRO}}"
DPLM_ROOT="${DPLM_ROOT:-${TOKPRO}/external/dplm}"
STRUCT_TOKENIZER="${STRUCT_TOKENIZER:-/mnt/shared-storage-user/ai4sreason/wangaoran/airkingbd_struct_tokenizer_local_path_20260510}"
TMALIGN_BIN="${TMALIGN_BIN:-/mnt/shared-storage-user/ai4sreason/scireason_2/data/evals/scireasoner2/qwen35_dplm2_oracleaa_matched_20260716/cameo22/structure_metrics/checkpoint_roots/clean_maskaa_lr4e4_c1985_oracleaa/bin/TMalign}"
WHEELS="${WHEELS:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-deps/wheels-py311-cu128}"

GPU_COUNT="${GPU_COUNT:-8}"
CUDA_DEVICE_LIST="${CUDA_DEVICE_LIST:-0,1,2,3,4,5,6,7}"
TRAIN_BATCH="${TRAIN_BATCH:-64}"
VAL_BATCH="${VAL_BATCH:-32}"
ROLLOUT_N="${ROLLOUT_N:-8}"
MICRO_BATCH="${MICRO_BATCH:-2}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-${TRAIN_BATCH}}"
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-${TOKEN_CAP:-24576}}"
LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-${PPO_MAX_TOKEN_LEN_PER_GPU}}"
VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.80}}"
VLLM_MAX_BATCHED_TOKENS="${VLLM_MAX_BATCHED_TOKENS:-${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-49152}}"
VLLM_MAX_SEQS="${VLLM_MAX_SEQS:-${ROLLOUT_MAX_NUM_SEQS:-48}}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-${ROLLOUT_MAX_MODEL_LEN:-12288}}"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-${VLLM_GPU_UTIL}}"
ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-${VLLM_MAX_BATCHED_TOKENS}}"
ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-${VLLM_MAX_SEQS}}"
ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-${VLLM_MAX_MODEL_LEN}}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-false}"
VLLM_FREE_CACHE_ENGINE="${VLLM_FREE_CACHE_ENGINE:-true}"
VLLM_ENABLE_PREFIX_CACHING="${VLLM_ENABLE_PREFIX_CACHING:-true}"
ASYNC_SCHEDULING="${ASYNC_SCHEDULING:-true}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-0.95}"
VAL_TEMPERATURE="${VAL_TEMPERATURE:-${ROLLOUT_TEMPERATURE}}"
VAL_TOP_P="${VAL_TOP_P:-${ROLLOUT_TOP_P}}"
TOTAL_STEPS="${TOTAL_STEPS:-10000}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-100}"

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="${OUT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/debug-4b-c5-v0-grpo-${STAMP}}"
mkdir -p "${OUT}/data" "${OUT}/rollouts" "${OUT}/validation" "${OUT}/wandb"
exec >"${OUT}/train.log" 2>&1

cd "${ROOT}"
export PYTHONPATH="${ROOT}:${ROOT}/examples/mupo:${TOKPRO}/dplm2:${DPLM_ROOT}/src:${DPLM_ROOT}/vendor/openfold"
export VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1 VERL_CUSTOM_REWARD_TORCH_THREADS=1
export VERL_NESTED_TENSOR_SAFE_INDEX=1
export DPLM2_DECODE_ONLY_STUB_ESM="${DPLM2_DECODE_ONLY_STUB_ESM:-1}" DPLM2_REWARD_EAGER_INIT="${DPLM2_REWARD_EAGER_INIT:-1}"
export REF_MODE="${REF_MODE:-gt_decode}" DPLM2_DECODE_CACHE_SIZE="${DPLM2_DECODE_CACHE_SIZE:-256}" DPLM2_TMALIGN_WORKERS="${DPLM2_TMALIGN_WORKERS:-8}"
export STRUCT_TOKENIZER TMALIGN_BIN LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/usr/local/nvidia/lib64}"
export DPLM2_REWARD_PLUGIN_DIR="${PLUGIN}"
export VERL_QWEN35_EAGER_KERNELS=1 USE_HUB_KERNELS=0
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export WANDB_MODE=offline WANDB_ENTITY=hanlard2022 WANDB_PROJECT=verl-mupo WANDB_DIR="${OUT}/wandb"
# Match the stable BatchCluster-QD launcher.  Ray's accelerator ids set each
# worker's LOCAL_RANK while this fixed list keeps the physical GPU namespace
# identical across the worker group.  Without this pair FSDP2 can make every
# rank fall back to the same visible device and NCCL reports Duplicate GPU.
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}"
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1

for path in "${ROOT}" "${MODEL}" "${TRAIN}" "${VAL}" "${REWARD}" "${PLUGIN}/dplm2_lddt_reward.py" "${WHEELS}" "${STRUCT_TOKENIZER}" "${TMALIGN_BIN}"; do
  [[ -e "${path}" ]] || { echo "required path does not exist: ${path}" >&2; exit 2; }
done

echo "runtime=legacy_v0 trainer.use_v1=false algorithm=grpo mupo=false"
echo "model=${MODEL} output=${OUT} gpu=${GPU_COUNT} tp=1 micro=${MICRO_BATCH} ppo_mini=${PPO_MINI_BATCH_SIZE} actor_cap=${PPO_MAX_TOKEN_LEN_PER_GPU} logprob_cap=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}"
echo "vllm_util=${VLLM_GPU_UTIL} max_model_len=${VLLM_MAX_MODEL_LEN} max_tokens=${VLLM_MAX_BATCHED_TOKENS} max_seqs=${VLLM_MAX_SEQS} enforce_eager=${VLLM_ENFORCE_EAGER} free_cache_engine=${VLLM_FREE_CACHE_ENGINE} prefix_caching=${VLLM_ENABLE_PREFIX_CACHING} async=${ASYNC_SCHEDULING} actor_lr_warmup_steps=${LR_WARMUP_STEPS}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES}"
nvidia-smi --query-gpu=index,uuid,power.draw,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits

ray stop --force >/dev/null 2>&1 || true
python3 -m pip install --no-index --no-deps --find-links="${WHEELS}" \
  vllm==0.18.0 tensordict==0.10.0 pyvers codetiming dill pylatexenc tensorboard torchdata "TransferQueue==0.1.8"

python3 examples/mupo/prepare_dplm2_jsonl.py "${TRAIN}" "${OUT}/data/train.jsonl"
python3 examples/mupo/prepare_dplm2_jsonl.py "${VAL}" "${OUT}/data/val.jsonl"

echo 'timestamp,index,power_draw_w,power_limit_w,gpu_util_pct,memory_util_pct,memory_used_mib,memory_total_mib,sm_clock_mhz' >"${OUT}/gpu_metrics.csv"
(
  while true; do
    nvidia-smi --query-gpu=timestamp,index,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used,memory.total,clocks.sm \
      --format=csv,noheader,nounits >>"${OUT}/gpu_metrics.csv" || true
    sleep 10
  done
) &
MONITOR_PID=$!
trap 'kill "${MONITOR_PID}" 2>/dev/null || true' EXIT INT TERM

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false algorithm.mupo.enabled=false \
  actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
  data.train_files="${OUT}/data/train.jsonl" data.val_files="${OUT}/data/val.jsonl" \
  data.train_batch_size="${TRAIN_BATCH}" data.val_batch_size="${VAL_BATCH}" data.dataloader_num_workers=0 \
  data.train_max_samples=-1 data.val_max_samples=-1 data.max_prompt_length=2048 data.max_response_length=9216 \
  data.filter_overlong_prompts=true data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false \
  actor_rollout_ref.model.path="${MODEL}" actor_rollout_ref.model.use_remove_padding=false \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BATCH}" actor_rollout_ref.actor.use_dynamic_bsz=true \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}" actor_rollout_ref.actor.optim.lr_warmup_steps="${LR_WARMUP_STEPS}" actor_rollout_ref.actor.use_torch_compile=false \
  actor_rollout_ref.actor.fsdp_config.fsdp_size="${GPU_COUNT}" actor_rollout_ref.actor.fsdp_config.reshard_after_forward=true \
  actor_rollout_ref.actor.fsdp_config.offload_policy=true actor_rollout_ref.actor.fsdp_config.param_offload=true \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
  actor_rollout_ref.ref.strategy=fsdp2 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH}" actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
  actor_rollout_ref.ref.fsdp_config.offload_policy=true actor_rollout_ref.ref.fsdp_config.param_offload=true \
  actor_rollout_ref.ref.fsdp_config.reshard_after_forward=true actor_rollout_ref.ref.use_torch_compile=false \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.max_model_len="${VLLM_MAX_MODEL_LEN}" \
  actor_rollout_ref.rollout.gpu_memory_utilization="${VLLM_GPU_UTIL}" \
  actor_rollout_ref.rollout.max_num_batched_tokens="${VLLM_MAX_BATCHED_TOKENS}" \
  actor_rollout_ref.rollout.max_num_seqs="${VLLM_MAX_SEQS}" actor_rollout_ref.rollout.enable_chunked_prefill=true \
  actor_rollout_ref.rollout.enable_prefix_caching="${VLLM_ENABLE_PREFIX_CACHING}" actor_rollout_ref.rollout.free_cache_engine="${VLLM_FREE_CACHE_ENGINE}" \
  actor_rollout_ref.rollout.enforce_eager="${VLLM_ENFORCE_EAGER}" \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only=true \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling="${ASYNC_SCHEDULING}" \
  actor_rollout_ref.rollout.temperature="${ROLLOUT_TEMPERATURE}" actor_rollout_ref.rollout.top_p="${ROLLOUT_TOP_P}" \
  actor_rollout_ref.rollout.val_kwargs.temperature="${VAL_TEMPERATURE}" actor_rollout_ref.rollout.val_kwargs.top_p="${VAL_TOP_P}" \
  actor_rollout_ref.rollout.val_kwargs.do_sample=true actor_rollout_ref.rollout.val_kwargs.n="${ROLLOUT_N}" \
  reward.num_workers=8 reward.reward_manager.skip_special_tokens=false reward.custom_reward_function.path="${REWARD}" \
  trainer.n_gpus_per_node="${GPU_COUNT}" trainer.nnodes=1 trainer.use_v1=false trainer.balance_batch=true \
  trainer.total_epochs=3 trainer.total_training_steps="${TOTAL_STEPS}" trainer.val_before_train=false \
  trainer.test_freq=40 trainer.save_freq=-1 trainer.logger='["console","wandb"]' \
  trainer.project_name=verl-mupo trainer.experiment_name="debug-4b-c5-grpo-${STAMP}" \
  trainer.default_local_dir="${OUT}" trainer.rollout_data_dir="${OUT}/rollouts" trainer.validation_data_dir="${OUT}/validation"
