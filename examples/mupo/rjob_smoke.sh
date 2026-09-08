#!/usr/bin/env bash
set -euo pipefail

# Minimal rjob launcher.  It uses the existing verl GSM8K recipe/data layout
# only as a framework smoke test; replace MODEL_PATH and TRAIN_FILE with the
# protein/DPLM2 assets when the production reward manager is ready.
ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
DEPS_WHEEL_DIR="${DEPS_WHEEL_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-deps/wheels-py311-cu128}"
IMAGE="${IMAGE:-registry.h.pjlab.org.cn/ailab-ai4sdata/modelscope-swift:ubuntu22.04-cuda12.8.1-py311-torch2.10.0-vllm0.17.1-modelscope1.34.0-swift4.1.0_esm_dplm}"
MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to a local/HF checkpoint}"
TRAIN_FILE="${TRAIN_FILE:?set TRAIN_FILE to a DPLM2 JSONL dataset}"
REWARD_FILE="${REWARD_FILE:-${ROOT}/examples/mupo/dplm2_reward.py}"
DPLM2_REWARD_PLUGIN_DIR="${DPLM2_REWARD_PLUGIN_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/test_esm/dplm/rest}"
DPLM2_REWARD_WEIGHT_TOKEN_ACC="${DPLM2_REWARD_WEIGHT_TOKEN_ACC:-0.20}"
DPLM2_REWARD_WEIGHT_LDDT_CA="${DPLM2_REWARD_WEIGHT_LDDT_CA:-0.10}"
DPLM2_REWARD_WEIGHT_TM_ALIGN="${DPLM2_REWARD_WEIGHT_TM_ALIGN:-1.00}"
DPLM2_REWARD_WEIGHT_FORMAT="${DPLM2_REWARD_WEIGHT_FORMAT:-0.00}"
STRUCT_TOKENIZER="${STRUCT_TOKENIZER:-/mnt/shared-storage-user/ai4sreason/wangaoran/airkingbd_struct_tokenizer_local_path_20260510}"
TMALIGN_BIN="${TMALIGN_BIN:-/mnt/shared-storage-user/ai4sreason/scireason_2/data/evals/scireasoner2/qwen35_dplm2_oracleaa_matched_20260716/cameo22/structure_metrics/checkpoint_roots/clean_maskaa_lr4e4_c1985_oracleaa/bin/TMalign}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/mupo-smoke}"
STRATEGY="${1:-standard_ga}"
GPU="${GPU:-4}"
TOTAL_STEPS="${TOTAL_STEPS:-30}"
WANDB_MODE="${WANDB_MODE:-offline}"
WANDB_PROJECT="${WANDB_PROJECT:-verl-mupo}"
WANDB_DIR="${WANDB_DIR:-${OUTPUT_DIR}/${STRATEGY}/wandb}"
JOB_STAMP="$(date +%m%d-%H%M%S)"
WANDB_RUN_NAME="${STRATEGY}-smoke-${JOB_STAMP}"

case "${STRATEGY}" in
  standard_ga|seqQD|BatchCluster-QD|CAMP|QDPP|ISLE|AOPS|ELEX|MAPX) ;;
  *) echo "unsupported strategy: ${STRATEGY}" >&2; exit 2 ;;
esac

rjob submit \
  --name="verl-mupo-${STRATEGY}-${JOB_STAMP}" \
  --gpu="${GPU}" --cpu=32 --memory=240000 --priority=5 \
  --charged-group=ai4sdata_gpu --private-machine=group \
  --mount=gpfs://gpfs1/ai4sreason:/mnt/shared-storage-user/ai4sreason \
  --mount=gpfs://gpfs2/ai4sreason2:/mnt/shared-storage-gpfs2/ai4sreason2 \
  --image="${IMAGE}" --task-type=normal --host-network=false \
  -e MUPO_ROOT="${ROOT}" -e PYTHONPATH="${ROOT}:${ROOT}/examples/mupo" -e USE_HUB_KERNELS=0 -e VERL_QWEN35_EAGER_KERNELS=1 -e CUDA_LAUNCH_BLOCKING=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 -e MODEL_PATH="${MODEL_PATH}" -e TRAIN_FILE="${TRAIN_FILE}" -e REWARD_FILE="${REWARD_FILE}" -e DPLM2_REWARD_PLUGIN_DIR="${DPLM2_REWARD_PLUGIN_DIR}" -e DPLM2_REWARD_WEIGHT_TOKEN_ACC="${DPLM2_REWARD_WEIGHT_TOKEN_ACC}" -e DPLM2_REWARD_WEIGHT_LDDT_CA="${DPLM2_REWARD_WEIGHT_LDDT_CA}" -e DPLM2_REWARD_WEIGHT_TM_ALIGN="${DPLM2_REWARD_WEIGHT_TM_ALIGN}" -e DPLM2_REWARD_WEIGHT_FORMAT="${DPLM2_REWARD_WEIGHT_FORMAT}" -e STRUCT_TOKENIZER="${STRUCT_TOKENIZER}" -e TMALIGN_BIN="${TMALIGN_BIN}" -e GPU="${GPU}" -e TOTAL_STEPS="${TOTAL_STEPS}" \
  -e OUTPUT_DIR="${OUTPUT_DIR}/${STRATEGY}" \
  -e WANDB_MODE="${WANDB_MODE}" -e WANDB_PROJECT="${WANDB_PROJECT}" \
  -e WANDB_DIR="${WANDB_DIR}" -e WANDB_RUN_NAME="${WANDB_RUN_NAME}" \
  -- bash -e -c '
    cd "${MUPO_ROOT}"
    python3 -m pip install --no-index --no-deps --find-links="${DEPS_WHEEL_DIR}" vllm==0.18.0 tensordict==0.10.0 codetiming dill pylatexenc tensorboard torchdata "TransferQueue==0.1.8"
    python3 -c "import verl.trainer.main_ppo"
    mkdir -p "${OUTPUT_DIR}" "${WANDB_DIR}"
    VERL_TRAIN_FILE="${OUTPUT_DIR}/verl_dataset.jsonl"
    python3 examples/mupo/prepare_dplm2_jsonl.py "${TRAIN_FILE}" "${VERL_TRAIN_FILE}" --limit 64
    python3 -m verl.trainer.main_ppo \
      algorithm.adv_estimator=mupo_grpo \
      algorithm.mupo.enabled=true \
      algorithm.mupo.strategy="'"${STRATEGY}"'" \
      algorithm.mupo.children_per_group=1 \
      algorithm.mupo.anchor_only=true \
      actor_rollout_ref.rollout.n=4 \
      actor_rollout_ref.rollout.name=vllm \
      actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
      +actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only=true \
      actor_rollout_ref.rollout.temperature=1.0 \
      actor_rollout_ref.rollout.max_num_seqs=16 \
      actor_rollout_ref.actor.use_torch_compile=false \
      actor_rollout_ref.ref.use_torch_compile=false \
      actor_rollout_ref.model.use_remove_padding=false \
      +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
      actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
      actor_rollout_ref.actor.ppo_mini_batch_size=8 \
      actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
      actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
      reward.reward_manager.skip_special_tokens=false \
      +data.apply_chat_template_kwargs.enable_thinking=false \
      data.train_files="${VERL_TRAIN_FILE}" \
      data.val_files="${VERL_TRAIN_FILE}" \
      data.train_batch_size=8 \
      data.dataloader_num_workers=0 \
      data.train_max_samples=64 \
      data.val_max_samples=64 \
      data.max_prompt_length=1024 \
      data.max_response_length=512 \
      data.filter_overlong_prompts=true \
      data.truncation=error \
      actor_rollout_ref.model.path="${MODEL_PATH}" \
      reward.custom_reward_function.path="${REWARD_FILE}" \
      trainer.n_gpus_per_node="${GPU}" \
      trainer.nnodes=1 \
      trainer.total_epochs=100 \
      trainer.total_training_steps="${TOTAL_STEPS}" \
      trainer.val_before_train=true \
      trainer.logger='["console","wandb"]' \
      trainer.rollout_data_dir="${OUTPUT_DIR}/rollouts" \
      trainer.save_freq=-1 \
      trainer.test_freq=40 \
      trainer.project_name="${WANDB_PROJECT}" \
      trainer.experiment_name="${WANDB_RUN_NAME}" \
      trainer.default_local_dir="${OUTPUT_DIR}/${STRATEGY}"
  '
