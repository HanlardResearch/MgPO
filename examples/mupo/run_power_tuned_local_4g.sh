#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-mupo}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-1}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:-$((TRAIN_BATCH_SIZE * TOTAL_TRAINING_STEPS))}"
ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
MODEL_PATH="${MODEL_PATH:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/ckpts/checkpoint-33960}"
TRAIN_DATASET="${TRAIN_DATASET:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:?set a unique OUTPUT_DIR}"
REWARD_FILE="${REWARD_FILE:-${ROOT}/examples/mupo/dplm2_reward.py}"
DPLM2_REWARD_PLUGIN_DIR="${DPLM2_REWARD_PLUGIN_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/test_esm/dplm/rest}"
DPLM2_REWARD_WEIGHT_TOKEN_ACC="${DPLM2_REWARD_WEIGHT_TOKEN_ACC:-0.20}"
DPLM2_REWARD_WEIGHT_LDDT_CA="${DPLM2_REWARD_WEIGHT_LDDT_CA:-0.10}"
DPLM2_REWARD_WEIGHT_TM_ALIGN="${DPLM2_REWARD_WEIGHT_TM_ALIGN:-1.00}"
DPLM2_REWARD_WEIGHT_FORMAT="${DPLM2_REWARD_WEIGHT_FORMAT:-0.00}"
STRUCT_TOKENIZER="${STRUCT_TOKENIZER:-/mnt/shared-storage-user/ai4sreason/wangaoran/airkingbd_struct_tokenizer_local_path_20260510}"
TMALIGN_BIN="${TMALIGN_BIN:-/mnt/shared-storage-user/ai4sreason/scireason_2/data/evals/scireasoner2/qwen35_dplm2_oracleaa_matched_20260716/cameo22/structure_metrics/checkpoint_roots/clean_maskaa_lr4e4_c1985_oracleaa/bin/TMalign}"
TOKPRO_ROOT="${TOKPRO_ROOT:-/mnt/shared-storage-user/ai4sreason/wangaoran/Tok-PRO}"
DPLM_ROOT="${DPLM_ROOT:-${TOKPRO_ROOT}/external/dplm}"
REWARD_NUM_WORKERS="${REWARD_NUM_WORKERS:-4}"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.84}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-9216}"
VAL_N="${VAL_N:-8}"
DPLM2_SCORE_WORKERS="${DPLM2_SCORE_WORKERS:-16}"

case "${MODE}" in
  mupo)
    OBJECTIVE=anchor_only
    STRATEGY=seqQD
    LOSS_MODE=mupo_sft
    ANCHOR_ONLY=true
    CHILDREN=8
    MICRO="${ACTOR_MICRO_BATCH_SIZE:-3}"
    ;;
  mgpo)
    OBJECTIVE=mgpo
    STRATEGY=BatchCluster-QD
    LOSS_MODE=mgpo
    ANCHOR_ONLY=false
    CHILDREN=0
    MICRO="${ACTOR_MICRO_BATCH_SIZE:-2}"
    ;;
  *) echo "MODE must be mupo or mgpo" >&2; exit 2 ;;
esac

ACTOR_TOKEN_CAP="${ACTOR_TOKEN_CAP:-32768}"
LOG_PROB_TOKEN_CAP="${LOG_PROB_TOKEN_CAP:-32768}"
LOG_PROB_MICRO_BATCH_SIZE="${LOG_PROB_MICRO_BATCH_SIZE:-${MICRO}}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-32}"

for path in "${ROOT}" "${MODEL_PATH}" "${TRAIN_DATASET}" "${REWARD_FILE}"; do
  [[ -e "${path}" ]] || { echo "missing ${path}" >&2; exit 2; }
done
[[ ! -e "${OUTPUT_DIR}" ]] || { echo "refusing to reuse ${OUTPUT_DIR}" >&2; exit 2; }

export PYTHONPATH="${ROOT}:${ROOT}/examples/mupo:${TOKPRO_ROOT}/dplm2:${DPLM_ROOT}/src:${DPLM_ROOT}/vendor/openfold"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1
export VERL_CUSTOM_REWARD_TORCH_THREADS=1
export USE_HUB_KERNELS=0
export VERL_QWEN35_EAGER_KERNELS=1
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export WANDB_MODE=disabled
export DPLM2_REWARD_PLUGIN_DIR DPLM2_REWARD_WEIGHT_TOKEN_ACC DPLM2_REWARD_WEIGHT_LDDT_CA DPLM2_REWARD_WEIGHT_TM_ALIGN DPLM2_REWARD_WEIGHT_FORMAT STRUCT_TOKENIZER TMALIGN_BIN
export DPLM2_DECODE_ONLY_STUB_ESM=1 REF_MODE=gt_decode DPLM2_DECODE_CACHE_SIZE=256
export DPLM2_TMALIGN_WORKERS="${DPLM2_SCORE_WORKERS}"

mkdir -p "${OUTPUT_DIR}/data" "${OUTPUT_DIR}/rollouts"
TRAIN_FILE="${OUTPUT_DIR}/data/train.verl.jsonl"
python3 "${ROOT}/examples/mupo/prepare_dplm2_jsonl.py" "${TRAIN_DATASET}" "${TRAIN_FILE}"

GPU_METRICS_FILE="${OUTPUT_DIR}/gpu_metrics.csv"
echo "timestamp,index,power_draw_w,power_limit_w,gpu_util_pct,memory_util_pct,memory_used_mib,memory_total_mib,sm_clock_mhz" > "${GPU_METRICS_FILE}"
(
  while true; do
    nvidia-smi --query-gpu=timestamp,index,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used,memory.total,clocks.sm --format=csv,noheader,nounits >> "${GPU_METRICS_FILE}" || true
    sleep 5
  done
) &
MONITOR_PID=$!
trap 'kill "${MONITOR_PID}" 2>/dev/null || true' EXIT INT TERM

cd "${ROOT}"
python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=mupo_grpo \
  algorithm.mupo.enabled=true \
  algorithm.mupo.objective="${OBJECTIVE}" \
  algorithm.mupo.strategy="${STRATEGY}" \
  algorithm.mupo.children_per_group="${CHILDREN}" \
  algorithm.mupo.anchor_only="${ANCHOR_ONLY}" \
  actor_rollout_ref.actor.policy_loss.loss_mode="${LOSS_MODE}" \
  actor_rollout_ref.actor.policy_loss.mupo_mutant_loss_weight=0.003 \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.max_model_len=12288 \
  actor_rollout_ref.rollout.max_num_batched_tokens=65536 \
  actor_rollout_ref.rollout.max_num_seqs=64 \
  actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION}" \
  actor_rollout_ref.rollout.enable_chunked_prefill=true \
  actor_rollout_ref.rollout.enable_prefix_caching=true \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only=true \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=true \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=0.95 \
  actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
  actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
  actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=true \
  actor_rollout_ref.rollout.val_kwargs.n="${VAL_N}" \
  actor_rollout_ref.actor.use_torch_compile=false \
  actor_rollout_ref.ref.use_torch_compile=false \
  actor_rollout_ref.model.use_remove_padding=false \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
  actor_rollout_ref.actor.use_dynamic_bsz=true \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${ACTOR_TOKEN_CAP}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO}" \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${LOG_PROB_TOKEN_CAP}" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${LOG_PROB_MICRO_BATCH_SIZE}" \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${LOG_PROB_TOKEN_CAP}" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${LOG_PROB_MICRO_BATCH_SIZE}" \
  reward.reward_manager.skip_special_tokens=false \
  reward.num_workers="${REWARD_NUM_WORKERS}" \
  reward.custom_reward_function.path="${REWARD_FILE}" \
  +data.apply_chat_template_kwargs.enable_thinking=false \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${TRAIN_FILE}" \
  data.train_batch_size="${TRAIN_BATCH_SIZE}" \
  data.val_batch_size=16 \
  data.dataloader_num_workers=0 \
  data.train_max_samples="${TRAIN_MAX_SAMPLES}" \
  data.val_max_samples=16 \
  data.max_prompt_length=2048 \
  data.max_response_length="${MAX_RESPONSE_LENGTH}" \
  data.filter_overlong_prompts=true \
  data.truncation=error \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  trainer.n_gpus_per_node=4 \
  trainer.nnodes=1 \
  trainer.use_v1=false \
  trainer.total_epochs=1 \
  trainer.total_training_steps="${TOTAL_TRAINING_STEPS}" \
  trainer.val_before_train=true \
  trainer.logger='["console"]' \
  trainer.rollout_data_dir="${OUTPUT_DIR}/rollouts" \
  trainer.save_freq=-1 \
  trainer.test_freq=40 \
  trainer.project_name=verl-mupo \
  trainer.experiment_name="4g-${MODE}-power-v2" \
  trainer.default_local_dir="${OUTPUT_DIR}"
