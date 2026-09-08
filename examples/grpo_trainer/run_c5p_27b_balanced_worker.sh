#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
OUT="${OUT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/debug-27b-c5p-balanced-fxjdc-20260821-<stamp>}"
MODEL="${MODEL:-/mnt/shared-storage-user/ai4sreason/wangaoran/ckpts/scireasoner2/qwen3.5-27B-dplm2-formatC5P-task1-first25pct-128gpu-3ep-20260814/hf-exports/checkpoint-2720}"
TRAIN="${TRAIN:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1.jsonl}"
CUDA_DEVICE_LIST="${CUDA_DEVICE_LIST:-0,1,2,3,4,5,6,7}"
VAL="${VAL:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/ckpts/scireasoner2/RL_Scaling/TOPR-LFQ-frsftmodel-lca06hit11top20-0727-170145/eval/cameo22_gMpo_val.jsonl}"
WHEELS="${WHEELS:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-deps/wheels-py311-cu128}"
REWARD="${REWARD:-${ROOT}/examples/mupo/dplm2_reward_c5p.py}"
PLUGIN="${PLUGIN:-/mnt/shared-storage-user/ai4sreason/zhanghan2/test_esm/dplm/rest}"
TOKPRO="${TOKPRO:-/mnt/shared-storage-user/ai4sreason/wangaoran/Tok-PRO}"
DPLM_ROOT="${DPLM_ROOT:-${TOKPRO}/external/dplm}"
STRUCT_TOKENIZER="${STRUCT_TOKENIZER:-/mnt/shared-storage-user/ai4sreason/wangaoran/airkingbd_struct_tokenizer_local_path_20260510}"
TMALIGN_BIN="${TMALIGN_BIN:-/mnt/shared-storage-user/ai4sreason/scireason_2/data/evals/scireasoner2/qwen35_dplm2_oracleaa_matched_20260716/cameo22/structure_metrics/checkpoint_roots/clean_maskaa_lr4e4_c1985_oracleaa/bin/TMalign}"
ASYNC_SCHEDULING="${ASYNC_SCHEDULING:-true}"
VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.45}"
VLLM_MAX_BATCHED_TOKENS="${VLLM_MAX_BATCHED_TOKENS:-8192}"
VLLM_MAX_SEQS="${VLLM_MAX_SEQS:-8}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-12288}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-true}"
VLLM_FREE_CACHE_ENGINE="${VLLM_FREE_CACHE_ENGINE:-true}"
VLLM_ENABLE_PREFIX_CACHING="${VLLM_ENABLE_PREFIX_CACHING:-false}"
BALANCE_BATCH="${BALANCE_BATCH:-true}"
TOTAL_STEPS="${TOTAL_STEPS:-10000}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-8192}"
ROLLOUT_N="${ROLLOUT_N:-8}"
MICRO_BATCH="${MICRO_BATCH:-1}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-6144}"
LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-${PPO_MAX_TOKEN_LEN_PER_GPU}}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-0.95}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-100}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="${OUT/<stamp>/${STAMP}}"
mkdir -p "${OUT}/data" "${OUT}/rollouts" "${OUT}/validation" "${OUT}/wandb"
exec > "${OUT}/train.log" 2>&1

cd "${ROOT}"
export PYTHONPATH="${ROOT}:${ROOT}/examples/mupo:${TOKPRO}/dplm2:${DPLM_ROOT}/src:${DPLM_ROOT}/vendor/openfold"
export VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1 VERL_CUSTOM_REWARD_TORCH_THREADS=1
export DPLM2_DECODE_ONLY_STUB_ESM="${DPLM2_DECODE_ONLY_STUB_ESM:-1}" DPLM2_REWARD_EAGER_INIT="${DPLM2_REWARD_EAGER_INIT:-1}"
export REF_MODE="${REF_MODE:-gt_decode}" DPLM2_DECODE_CACHE_SIZE="${DPLM2_DECODE_CACHE_SIZE:-64}" DPLM2_TMALIGN_WORKERS="${DPLM2_TMALIGN_WORKERS:-8}"
export STRUCT_TOKENIZER TMALIGN_BIN LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/usr/local/nvidia/lib64}"
export DPLM2_REWARD_PLUGIN_DIR="${PLUGIN}"
# Match the stable 4B/MGPO runtime.  Keep all physical GPUs visible and let
# Verl's LOCAL_RANK select the assigned device.  On this rlaunch image, letting
# Ray rewrite visibility caused all FSDP ranks to resolve to CUDA device 19000.
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}"
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export VERL_QWEN35_EAGER_KERNELS=1 USE_HUB_KERNELS=0
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export WANDB_MODE=offline WANDB_ENTITY=hanlard2022 WANDB_PROJECT=verl-mupo WANDB_DIR="${OUT}/wandb"
echo "runtime=legacy_v0 trainer.use_v1=false async_scheduling=${ASYNC_SCHEDULING} gpu_util=${VLLM_GPU_UTIL} max_tokens=${VLLM_MAX_BATCHED_TOKENS} max_seqs=${VLLM_MAX_SEQS} max_response=${MAX_RESPONSE_LENGTH} enforce_eager=${VLLM_ENFORCE_EAGER} free_cache_engine=${VLLM_FREE_CACHE_ENGINE} prefix_caching=${VLLM_ENABLE_PREFIX_CACHING} rollout_n=${ROLLOUT_N} mini=${PPO_MINI_BATCH_SIZE} micro=${MICRO_BATCH} actor_cap=${PPO_MAX_TOKEN_LEN_PER_GPU} logprob_cap=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU} balance_batch=${BALANCE_BATCH} tp=8 offload=fsdp2 actor_lr_warmup_steps=${LR_WARMUP_STEPS}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES}"
nvidia-smi --query-gpu=index,uuid --format=csv,noheader

ray stop --force >/dev/null 2>&1 || true
python3 -m pip install --no-index --no-deps --find-links="${WHEELS}" vllm==0.18.0 tensordict==0.10.0 pyvers codetiming dill pylatexenc tensorboard torchdata "TransferQueue==0.1.8"
python3 examples/mupo/prepare_dplm2_jsonl.py "${TRAIN}" "${OUT}/data/train.jsonl"
cp ${VAL} ${OUT}/data/val.jsonl
echo 'timestamp,index,power_draw_w,power_limit_w,gpu_util_pct,memory_util_pct,memory_used_mib,memory_total_mib' > "${OUT}/gpu_metrics.csv"
(while true; do nvidia-smi --query-gpu=timestamp,index,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv,noheader,nounits >> "${OUT}/gpu_metrics.csv" || true; sleep 10; done) & MON=$!
trap 'kill "${MON}" 2>/dev/null || true' EXIT INT TERM

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false algorithm.mupo.enabled=false \
  data.train_files="${OUT}/data/train.jsonl" data.val_files="${OUT}/data/val.jsonl" data.train_batch_size=8 data.val_batch_size=8 data.dataloader_num_workers=0 \
  data.train_max_samples=-1 data.val_max_samples=-1 \
  data.max_prompt_length=2048 data.max_response_length="${MAX_RESPONSE_LENGTH}" data.filter_overlong_prompts=true data.truncation=error \
  +data.apply_chat_template_kwargs.enable_thinking=false \
  actor_rollout_ref.model.path="${MODEL}" actor_rollout_ref.model.use_remove_padding=false \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BATCH}" \
  actor_rollout_ref.actor.use_dynamic_bsz=true actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
  actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.lr_warmup_steps="${LR_WARMUP_STEPS}" actor_rollout_ref.actor.use_torch_compile=false \
  actor_rollout_ref.actor.fsdp_config.fsdp_size=8 actor_rollout_ref.actor.fsdp_config.reshard_after_forward=true \
  actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=true actor_rollout_ref.actor.fsdp_config.entropy_from_logits_with_chunking=true \
  actor_rollout_ref.actor.fsdp_config.offload_policy=true actor_rollout_ref.actor.fsdp_config.param_offload=true actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
  actor_rollout_ref.ref.strategy=fsdp2 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH}" actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
  actor_rollout_ref.ref.fsdp_config.param_offload=true actor_rollout_ref.ref.fsdp_config.reshard_after_forward=true actor_rollout_ref.ref.fsdp_config.offload_policy=true actor_rollout_ref.ref.use_torch_compile=false \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n="${ROLLOUT_N}" actor_rollout_ref.rollout.tensor_model_parallel_size=8 actor_rollout_ref.rollout.max_model_len="${VLLM_MAX_MODEL_LEN}" \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH}" actor_rollout_ref.rollout.gpu_memory_utilization="${VLLM_GPU_UTIL}" \
  actor_rollout_ref.rollout.max_num_batched_tokens="${VLLM_MAX_BATCHED_TOKENS}" actor_rollout_ref.rollout.max_num_seqs="${VLLM_MAX_SEQS}" actor_rollout_ref.rollout.enable_chunked_prefill=true \
  actor_rollout_ref.rollout.enable_prefix_caching="${VLLM_ENABLE_PREFIX_CACHING}" actor_rollout_ref.rollout.free_cache_engine="${VLLM_FREE_CACHE_ENGINE}" actor_rollout_ref.rollout.enforce_eager="${VLLM_ENFORCE_EAGER}" \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only=true +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling="${ASYNC_SCHEDULING}" \
  actor_rollout_ref.rollout.temperature="${ROLLOUT_TEMPERATURE}" actor_rollout_ref.rollout.top_p="${ROLLOUT_TOP_P}" \
  reward.num_workers=8 reward.reward_manager.skip_special_tokens=false reward.custom_reward_function.path="${REWARD}" \
  trainer.n_gpus_per_node=8 trainer.nnodes=1 trainer.use_v1=false trainer.balance_batch="${BALANCE_BATCH}" trainer.total_epochs=3 trainer.total_training_steps="${TOTAL_STEPS}" \
  trainer.val_before_train=false trainer.test_freq=40 trainer.save_freq=-1 trainer.logger='["console","wandb"]' \
  trainer.project_name=verl-mupo trainer.experiment_name="debug-27b-c5p-balanced-${STAMP}" trainer.default_local_dir="${OUT}" \
  trainer.rollout_data_dir="${OUT}/rollouts" trainer.validation_data_dir="${OUT}/validation"
