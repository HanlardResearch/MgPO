#!/usr/bin/env bash
set -euo pipefail

# Minimal rjob launcher.  It uses the existing verl GSM8K recipe/data layout
# only as a framework smoke test; replace MODEL_PATH and TRAIN_FILE with the
# protein/DPLM2 assets when the production reward manager is ready.
ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
IMAGE="${IMAGE:-registry.h.pjlab.org.cn/ailab-ai4sdata/modelscope-swift:ubuntu22.04-cuda12.8.1-py311-torch2.10.0-vllm0.17.1-modelscope1.34.0-swift4.1.0_esm_dplm}"
MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to a local/HF checkpoint}"
TRAIN_FILE="${TRAIN_FILE:?set TRAIN_FILE to a DPLM2 JSONL dataset}"
REWARD_FILE="${REWARD_FILE:-${ROOT}/examples/mupo/dplm2_reward.py}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/mupo-smoke}"
STRATEGY="${1:-standard_ga}"
GPU="${GPU:-4}"
TOTAL_STEPS="${TOTAL_STEPS:-30}"

case "${STRATEGY}" in
  standard_ga|seqQD|BatchCluster-QD|CAMP|QDPP|ISLE|AOPS|ELEX|MAPX) ;;
  *) echo "unsupported strategy: ${STRATEGY}" >&2; exit 2 ;;
esac

rjob submit \
  --name="verl-mupo-${STRATEGY}-$(date +%m%d-%H%M%S)" \
  --gpu="${GPU}" --cpu=32 --memory=240000 --priority=5 \
  --charged-group=ai4sdata_gpu --private-machine=group \
  --mount=gpfs://gpfs1/ai4sreason:/mnt/shared-storage-user/ai4sreason \
  --mount=gpfs://gpfs2/ai4sreason2:/mnt/shared-storage-gpfs2/ai4sreason2 \
  --image="${IMAGE}" --task-type=normal --host-network=false \
  -e MUPO_ROOT="${ROOT}" -e PYTHONPATH="${ROOT}" -e VERL_QWEN35_NATIVE=1 -e MODEL_PATH="${MODEL_PATH}" -e TRAIN_FILE="${TRAIN_FILE}" -e REWARD_FILE="${REWARD_FILE}" -e GPU="${GPU}" -e TOTAL_STEPS="${TOTAL_STEPS}" \
  -e OUTPUT_DIR="${OUTPUT_DIR}/${STRATEGY}" \
  -- bash -e -c '
    cd "${MUPO_ROOT}"
    python3 -m pip install --no-cache-dir --no-deps --index-url http://mirrors.i.h.pjlab.org.cn/repository/pypi-proxy/simple/ --trusted-host mirrors.i.h.pjlab.org.cn "vllm==0.18.0"
    python3 -m pip install --no-cache-dir --index-url http://mirrors.i.h.pjlab.org.cn/repository/pypi-proxy/simple/ --extra-index-url http://pypi.i.h.pjlab.org.cn/brain/dev/+simple --trusted-host mirrors.i.h.pjlab.org.cn --trusted-host pypi.i.h.pjlab.org.cn "tensordict==0.10.0" "codetiming>=1.4.0" dill pylatexenc tensorboard torchdata "TransferQueue==0.1.8"
    python3 -c "import verl.trainer.main_ppo"
    mkdir -p "${OUTPUT_DIR}"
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
      actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
      actor_rollout_ref.actor.ppo_mini_batch_size=8 \
      actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
      actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
      data.train_files="${VERL_TRAIN_FILE}" \
      data.val_files="${VERL_TRAIN_FILE}" \
      data.train_batch_size=8 \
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
      trainer.val_before_train=false \
      trainer.logger='["console"]' \
      trainer.save_freq=-1 \
      trainer.test_freq=-1 \
      trainer.project_name=verl-mupo-smoke \
      trainer.experiment_name="'"${STRATEGY}"'" \
      trainer.default_local_dir="${OUTPUT_DIR}/${STRATEGY}"
  '
