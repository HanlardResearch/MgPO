#!/usr/bin/env bash
set -euo pipefail

# Direct rlaunch 8-GPU debug for C5P 27B.  Ray owns GPU/rank assignment;
# no global CUDA_VISIBLE_DEVICES is injected.  The custom reward loop keeps
# its round-robin DPLM placement through VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS.
ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
OUT="${OUT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/debug-27b-c5p-balanced-20260821-<stamp>}"
IMAGE="${IMAGE:-registry.h.pjlab.org.cn/ailab-ai4sdata/modelscope-swift:ubuntu22.04-cuda12.8.1-py311-torch2.10.0-vllm0.17.1-modelscope1.34.0-swift4.1.0_esm_dplm_cc}"
MODEL="${MODEL:-/mnt/shared-storage-user/ai4sreason/wangaoran/ckpts/scireasoner2/qwen3.5-27B-dplm2-formatC5P-task1-first25pct-128gpu-3ep-20260814/hf-exports/checkpoint-2720}"
TRAIN="${TRAIN:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1.jsonl}"
VAL="${VAL:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/ckpts/scireasoner2/RL_Scaling/TOPR-LFQ-frsftmodel-lca06hit11top20-0727-170145/eval/cameo22_gMpo_val.jsonl}"
REWARD="${REWARD:-${ROOT}/examples/mupo/dplm2_reward_c5p.py}"
PLUGIN="${PLUGIN:-/mnt/shared-storage-user/ai4sreason/zhanghan2/test_esm/dplm/rest}"
WHEELS="${WHEELS:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-deps/wheels-py311-cu128}"
TOKEN_CAP="${TOKEN_CAP:-8192}"

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="${OUT/<stamp>/${STAMP}}"
LOG="${OUT}/rlaunch.log"
mkdir -p "${OUT}"

RLAUNCH_ARGS=(
  --detach --gpu=8 --memory=800000 --cpu=96 --namespace=ailab-ai4sdata
  --charged-group=ai4sdata_gpu --private-machine=yes
  --image="${IMAGE}"
  --mount=gpfs://gpfs1/ai4sreason:/mnt/shared-storage-user/ai4sreason
  --mount=gpfs://gpfs2/ai4sreason2:/mnt/shared-storage-gpfs2/ai4sreason2
  --mount=gpfs://gpfs1/zhanghan2:/mnt/shared-storage-user/zhanghan2
)

rlaunch "${RLAUNCH_ARGS[@]}" -- bash -lc "
  set -euo pipefail
  cd '${ROOT}'
  export PYTHONPATH='${ROOT}:${ROOT}/examples/mupo:/mnt/shared-storage-user/ai4sreason/wangaoran/Tok-PRO/dplm2:/mnt/shared-storage-user/ai4sreason/wangaoran/Tok-PRO/external/dplm/src:/mnt/shared-storage-user/ai4sreason/wangaoran/Tok-PRO/external/dplm/vendor/openfold'
  export DEPS_WHEEL_DIR='${WHEELS}' MODEL_PATH='${MODEL}'
  export TRAIN_DATASET='${TRAIN}' VAL_DATASET='${VAL}' OUTPUT_DIR='${OUT}'
  export REWARD_FILE='${REWARD}' DPLM2_REWARD_PLUGIN_DIR='${PLUGIN}'
  export DPLM2_DECODE_ONLY_STUB_ESM=1 REF_MODE=gt_decode DPLM2_DECODE_CACHE_SIZE=64 DPLM2_TMALIGN_WORKERS=8
  export DPLM2_REWARD_WEIGHT_TOKEN_ACC=0.20 DPLM2_REWARD_WEIGHT_LDDT_CA=0.10 DPLM2_REWARD_WEIGHT_TM_ALIGN=1.00 DPLM2_REWARD_WEIGHT_FORMAT=0.00
  export VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1 VERL_CUSTOM_REWARD_TORCH_THREADS=1
  export VERL_QWEN35_EAGER_KERNELS=0 USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  mkdir -p '${OUT}/data' '${OUT}/rollouts' '${OUT}/validation' '${OUT}/wandb'
  python3 -m pip install --no-index --no-deps --find-links='${WHEELS}' vllm==0.18.0 tensordict==0.10.0 pyvers codetiming dill pylatexenc tensorboard torchdata 'TransferQueue==0.1.8'
  python3 examples/mupo/prepare_dplm2_jsonl.py '${TRAIN}' '${OUT}/data/train.jsonl'
  python3 examples/mupo/prepare_dplm2_jsonl.py '${VAL}' '${OUT}/data/val.jsonl'
  echo 'timestamp,index,power_draw_w,power_limit_w,gpu_util_pct,memory_util_pct,memory_used_mib,memory_total_mib' > '${OUT}/gpu_metrics.csv'
  (while true; do nvidia-smi --query-gpu=timestamp,index,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv,noheader,nounits >> '${OUT}/gpu_metrics.csv' || true; sleep 10; done) & MON=\$!; trap 'kill \"\$MON\" 2>/dev/null || true' EXIT
  python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false algorithm.mupo.enabled=false \
    data.train_files='${OUT}/data/train.jsonl' data.val_files='${OUT}/data/val.jsonl' data.train_batch_size=8 data.val_batch_size=8 \
    data.max_prompt_length=2048 data.max_response_length=9216 data.filter_overlong_prompts=true data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false \
    actor_rollout_ref.model.path='${MODEL}' actor_rollout_ref.model.use_remove_padding=false +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.ppo_mini_batch_size=8 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=true actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${TOKEN_CAP} \
    actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.use_torch_compile=false \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=8 actor_rollout_ref.actor.fsdp_config.reshard_after_forward=true \
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=true actor_rollout_ref.actor.fsdp_config.entropy_from_logits_with_chunking=true \
    actor_rollout_ref.actor.fsdp_config.offload_policy=true actor_rollout_ref.actor.fsdp_config.param_offload=true actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.ref.strategy=fsdp2 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${TOKEN_CAP} \
    actor_rollout_ref.ref.fsdp_config.param_offload=true actor_rollout_ref.ref.fsdp_config.reshard_after_forward=true actor_rollout_ref.ref.fsdp_config.offload_policy=true actor_rollout_ref.ref.use_torch_compile=false \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.tensor_model_parallel_size=8 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
    actor_rollout_ref.rollout.max_num_batched_tokens=4096 actor_rollout_ref.rollout.max_num_seqs=8 actor_rollout_ref.rollout.enable_chunked_prefill=true \
    actor_rollout_ref.rollout.enable_prefix_caching=false actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.enforce_eager=true \
    actor_rollout_ref.rollout.temperature=0.9 actor_rollout_ref.rollout.top_p=0.9 \
    reward.num_workers=8 reward.reward_manager.skip_special_tokens=false reward.custom_reward_function.path='${REWARD}' \
    trainer.n_gpus_per_node=8 trainer.nnodes=1 trainer.balance_batch=false trainer.total_epochs=3 trainer.total_training_steps=8 trainer.val_before_train=false trainer.test_freq=40 trainer.save_freq=-1 \
    trainer.logger='[\"console\",\"wandb\"]' trainer.project_name=verl-mupo trainer.experiment_name=debug-27b-c5p-balanced-${STAMP} trainer.default_local_dir='${OUT}' \
    trainer.rollout_data_dir='${OUT}/rollouts' trainer.validation_data_dir='${OUT}/validation'
" > "${LOG}" 2>&1
echo "rlaunch started; log=${LOG}; output=${OUT}"
