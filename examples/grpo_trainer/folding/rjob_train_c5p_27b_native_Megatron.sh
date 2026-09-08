#!/usr/bin/env bash
set -euo pipefail

# Multi-node native GRPO launcher.  --gpu is per replica; NNODES/REPLICAS
# replicas with eight GPUs each are used.  One replica is elected as the
# trainer/head on shared storage and the others join as Ray workers.
ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
DEPS_WHEEL_DIR="${DEPS_WHEEL_DIR:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-deps/wheels-py311-cu128}"
IMAGE="${IMAGE:-registry.h.pjlab.org.cn/ailab-ai4sdata/modelscope-swift:ubuntu22.04-cuda12.8.1-py311-torch2.10.0-vllm0.17.1-modelscope1.34.0-swift4.1.0_esm_dplm}"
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
CUDA_DEVICE_LIST="${CUDA_DEVICE_LIST:-0,1,2,3,4,5,6,7}"
PRIORITY="${RJOB_PRIORITY:-5}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-16}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-8192}"
FSDP_SIZE="${FSDP_SIZE:-16}"
# Megatron parallelism: use all eight GPUs in each node for tensor parallelism.
TP="${TP:-8}"
PP="${PP:-1}"
GPU_PER_NODE="${GPU_PER_NODE:-8}"
NNODES="${NNODES:-2}"
REPLICAS="${REPLICAS:-${NNODES}}"
REWARD_WORKERS="${REWARD_WORKERS:-$((8 * REPLICAS))}"
ROLLOUT_N="${ROLLOUT_N:-8}"
MICRO_BATCH="${MICRO_BATCH:-1}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-16}"
BALANCE_BATCH="${BALANCE_BATCH:-true}"
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-6144}"
LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-6144}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-0.95}"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.35}"
ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-8192}"
ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-8}"
ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-8192}"
VLLM_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING:-true}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-true}"
VLLM_FREE_CACHE_ENGINE="${VLLM_FREE_CACHE_ENGINE:-true}"
VLLM_ENABLE_PREFIX_CACHING="${VLLM_ENABLE_PREFIX_CACHING:-false}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-false}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-100}"
LR_MAX="${LR_MAX:-1e-6}"
# Optional NCCL/RDMA controls.  Leave HCA/interface empty to retain NCCL's
# topology discovery; set them in the submit shell once the node fabric is
# known.  CROSS_NIC=0 avoids mixing rails during this diagnostic run.
NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-}"
GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-}"
RAY_IFACE="${RAY_IFACE:-}"
NCCL_IB_HCA="${NCCL_IB_HCA:-}"
NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-}"
NCCL_IB_TC="${NCCL_IB_TC:-}"
NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-}"
NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET}"
JOB_STAMP="$(date +%m%d-%H%M%S)"
JOB_NAME="${JOB_NAME:-verl-native-grpo-c5p-27b-tp8-fsdp${FSDP_SIZE}-${REPLICAS}x${GPU_PER_NODE}gpu-${JOB_STAMP}}"

for path in "${ROOT}" "${MODEL_PATH}" "${TRAIN_DATASET}" "${VAL_DATASET}" "${REWARD_FILE}" \
  "${DPLM2_REWARD_PLUGIN_DIR}/dplm2_lddt_reward.py" "${DEPS_WHEEL_DIR}" "${STRUCT_TOKENIZER}" "${TMALIGN_BIN}"; do
  [[ -e "${path}" ]] || { echo "required path missing: ${path}" >&2; exit 2; }
done
[[ ! -e "${OUTPUT_DIR}/submission.started" ]] || { echo "refusing reused output: ${OUTPUT_DIR}" >&2; exit 2; }

# -P/--replica is the rjob CLI spelling for replica count; --gpu remains the
# per-replica maximum of eight.  Host networking makes the Ray head reachable.
rjob submit --name="${JOB_NAME}" --gpu="${GPU_PER_NODE}" -P "${REPLICAS}" --cpu=120 --memory=1200000 --priority="${PRIORITY}" \
  --charged-group=ai4sdata_gpu --private-machine=group \
  --mount=gpfs://gpfs1/ai4sreason:/mnt/shared-storage-user/ai4sreason \
  --mount=gpfs://gpfs2/ai4sreason2:/mnt/shared-storage-gpfs2/ai4sreason2 \
  --image="${IMAGE}" --task-type=normal --gang-start=true --host-network=true \
  -e VERL_ROOT="${ROOT}" -e MODEL_PATH="${MODEL_PATH}" \
  -e TRAIN_DATASET="${TRAIN_DATASET}" -e VAL_DATASET="${VAL_DATASET}" \
  -e DEPS_WHEEL_DIR="${DEPS_WHEEL_DIR}" -e OUTPUT_DIR="${OUTPUT_DIR}" \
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
  -e CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" -e RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 \
  -e DPLM2_REWARD_PLUGIN_DIR="${DPLM2_REWARD_PLUGIN_DIR}" -e STRUCT_TOKENIZER="${STRUCT_TOKENIZER}" -e TMALIGN_BIN="${TMALIGN_BIN}" \
  -e DPLM2_DECODE_ONLY_STUB_ESM="${DPLM2_DECODE_ONLY_STUB_ESM:-1}" -e DPLM2_REWARD_EAGER_INIT="${DPLM2_REWARD_EAGER_INIT:-1}" -e REF_MODE="${REF_MODE:-gt_decode}" \
  -e DPLM2_DECODE_CACHE_SIZE="${DPLM2_DECODE_CACHE_SIZE:-32}" -e DPLM2_TMALIGN_WORKERS="${DPLM2_TMALIGN_WORKERS:-8}" \
  -e VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1 -e VERL_CUSTOM_REWARD_TORCH_THREADS=1 \
  -e USE_HUB_KERNELS=0 -e VERL_QWEN35_EAGER_KERNELS=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -e WANDB_MODE=offline -e WANDB_ENTITY=hanlard2022 -e WANDB_PROJECT=verl-mupo -e WANDB_DIR="${OUTPUT_DIR}/wandb" \
  -e TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" -e VAL_BATCH_SIZE="${VAL_BATCH_SIZE}" -e MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH}" \
  -e FSDP_SIZE="${FSDP_SIZE}" -e TP="${TP}" -e PP="${PP}" -e GPU_PER_NODE="${GPU_PER_NODE}" -e NNODES="${NNODES}" -e REPLICAS="${REPLICAS}" -e REWARD_WORKERS="${REWARD_WORKERS}" \
  -e ROLLOUT_N="${ROLLOUT_N}" -e MICRO_BATCH="${MICRO_BATCH}" -e PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE}" -e BALANCE_BATCH="${BALANCE_BATCH}" \
  -e PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU}" -e LOG_PROB_MAX_TOKEN_LEN_PER_GPU="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
  -e ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE}" -e ROLLOUT_TOP_P="${ROLLOUT_TOP_P}" \
  -e ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION}" -e ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS}" \
  -e ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS}" -e ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN}" \
  -e VERL_ROLLOUT_ASYNC_SCHEDULING="${VLLM_ASYNC_SCHEDULING}" -e VERL_ROLLOUT_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER}" \
  -e VERL_ROLLOUT_FREE_CACHE_ENGINE="${VLLM_FREE_CACHE_ENGINE}" -e VERL_ROLLOUT_ENABLE_PREFIX_CACHING="${VLLM_ENABLE_PREFIX_CACHING}" \
  -e VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN}" -e LR_WARMUP_STEPS="${LR_WARMUP_STEPS}" \
  -e TEST_FREQ="${TEST_FREQ}" \
  -e SAVE_FREQ="${SAVE_FREQ}" \
  -e MAX_CKPT="${MAX_CKPT}" \
  -e LR_MAX="${LR_MAX}" \
  -- bash -e -c '
    set -euo pipefail
    export PYTHONPATH="${PYTHONPATH}"
    export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
    export RAY_IFACE
    export TOKPRO_ROOT DPLM_ROOT DPLM2_REWARD_PLUGIN_DIR STRUCT_TOKENIZER TMALIGN_BIN
    export DPLM2_DECODE_ONLY_STUB_ESM DPLM2_REWARD_EAGER_INIT REF_MODE
    export VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS VERL_CUSTOM_REWARD_TORCH_THREADS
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
    ray stop --force >/dev/null 2>&1 || true
    HEAD_FILE="${OUTPUT_DIR}/ray_head_ip"
    DATA_READY="${OUTPUT_DIR}/data.ready"
    DONE_FILE="${OUTPUT_DIR}/training.done"
    METRICS="${OUTPUT_DIR}/gpu_metrics-${REPLICA_LABEL}.csv"
    echo "timestamp,index,power_draw_w,power_limit_w,gpu_util_pct,memory_util_pct,memory_used_mib,memory_total_mib" > "${METRICS}"
    (while true; do nvidia-smi --query-gpu=timestamp,index,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv,noheader,nounits >> "${METRICS}" || true; sleep 15; done) & MON=$!
    cleanup() { kill "${MON}" 2>/dev/null || true; ray stop --force >/dev/null 2>&1 || true; }
    trap cleanup EXIT INT TERM
    RAY_IFACE="${RAY_IFACE:-bond0}"
    LOCAL_IP="$(ip -4 -o addr show dev "${RAY_IFACE}" scope global 2>/dev/null | head -n1 | tr -s " " | cut -d" " -f4 | cut -d/ -f1)"
    [[ -n "${LOCAL_IP}" ]] || { echo "no IPv4 address found on RAY_IFACE=${RAY_IFACE}" >&2; exit 2; }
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
      ray start --head --node-ip-address="${HEAD_IP}" --port=6379 --num-gpus="${GPU_PER_NODE}" --num-cpus=96 --disable-usage-stats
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
        ray.init(address="auto", ignore_reinit_error=True, logging_level="ERROR")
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
      # Keep total_training_steps unset: RayPPOTrainer gives it precedence
      # over total_epochs when it is explicitly provided.
      python3 -m verl.trainer.main_ppo \
        +ray_kwargs.ray_init.address=auto \
        algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false algorithm.mupo.enabled=false \
        actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
        data.train_files="${OUTPUT_DIR}/data/train.jsonl" data.val_files="${OUTPUT_DIR}/data/val.jsonl" \
        data.train_batch_size="${TRAIN_BATCH_SIZE}" data.val_batch_size="${VAL_BATCH_SIZE}" data.dataloader_num_workers=0 \
        data.train_max_samples=-1 data.val_max_samples=-1 data.max_prompt_length=1408 data.max_response_length="${MAX_RESPONSE_LENGTH}" \
        data.filter_overlong_prompts=true data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false \
        actor_rollout_ref.model.path="${MODEL_PATH}" actor_rollout_ref.model.use_remove_padding=false \
        +actor_rollout_ref.model.override_config.attn_implementation=sdpa actor_rollout_ref.model.enable_gradient_checkpointing=true \
        --config-path=verl/trainer/config --config-name=ppo_megatron_trainer.yaml \
        actor_rollout_ref.actor.strategy=megatron actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BATCH}" \
        actor_rollout_ref.actor.use_dynamic_bsz=true actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
        actor_rollout_ref.actor.optim.lr="${LR_MAX}" actor_rollout_ref.actor.optim.lr_warmup_steps="${LR_WARMUP_STEPS}" actor_rollout_ref.actor.use_torch_compile=false \
        actor_rollout_ref.actor.megatron.tensor_model_parallel_size="${TP}" actor_rollout_ref.actor.megatron.pipeline_model_parallel_size="${PP}" \
        actor_rollout_ref.actor.megatron.use_mbridge=true actor_rollout_ref.actor.megatron.vanilla_mbridge=false actor_rollout_ref.actor.megatron.use_megatron_fsdp=true \
        ++actor_rollout_ref.actor.megatron.override_transformer_config.gradient_accumulation_fusion=false \
        actor_rollout_ref.ref.strategy=megatron actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH}" \
        actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
        actor_rollout_ref.ref.megatron.tensor_model_parallel_size="${TP}" actor_rollout_ref.ref.megatron.pipeline_model_parallel_size="${PP}" \
        actor_rollout_ref.ref.megatron.use_mbridge=true actor_rollout_ref.ref.megatron.vanilla_mbridge=false actor_rollout_ref.ref.megatron.use_megatron_fsdp=true \
        ++actor_rollout_ref.ref.megatron.override_transformer_config.gradient_accumulation_fusion=false \
        actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n="${ROLLOUT_N}" actor_rollout_ref.rollout.tensor_model_parallel_size=8 \
        actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH}" actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}" \
        actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION}" actor_rollout_ref.rollout.max_model_len="${ROLLOUT_MAX_MODEL_LEN}" \
        actor_rollout_ref.rollout.max_num_batched_tokens="${ROLLOUT_MAX_NUM_BATCHED_TOKENS}" actor_rollout_ref.rollout.max_num_seqs="${ROLLOUT_MAX_NUM_SEQS}" \
        actor_rollout_ref.rollout.enable_chunked_prefill=true actor_rollout_ref.rollout.enable_prefix_caching="${VLLM_ENABLE_PREFIX_CACHING}" \
        actor_rollout_ref.rollout.free_cache_engine="${VLLM_FREE_CACHE_ENGINE}" actor_rollout_ref.rollout.enforce_eager="${VLLM_ENFORCE_EAGER}" \
        +actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only=true +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling="${VLLM_ASYNC_SCHEDULING}" \
        actor_rollout_ref.rollout.temperature="${ROLLOUT_TEMPERATURE}" actor_rollout_ref.rollout.top_p="${ROLLOUT_TOP_P}" \
        reward.num_workers="${REWARD_WORKERS}" reward.reward_manager.skip_special_tokens=false reward.custom_reward_function.path="${REWARD_FILE}" \
        trainer.n_gpus_per_node="${GPU_PER_NODE}" trainer.nnodes="${NNODES}" trainer.use_v1=false trainer.balance_batch="${BALANCE_BATCH}" \
        trainer.total_epochs=3 trainer.val_before_train="${VAL_BEFORE_TRAIN}" \
        trainer.test_freq="${TEST_FREQ}" trainer.save_freq="${SAVE_FREQ}" trainer.max_actor_ckpt_to_keep="${MAX_CKPT}" trainer.logger='["console","wandb"]' trainer.project_name=verl-mupo trainer.experiment_name="${JOB_NAME}" \
        trainer.default_local_dir="${OUTPUT_DIR}" trainer.rollout_data_dir="${OUTPUT_DIR}/rollouts" trainer.validation_data_dir="${OUTPUT_DIR}/validation"
      STATUS=$?
      DONE_TMP="${DONE_FILE}.tmp.${RANDOM}"
      printf "%s\n" "${STATUS}" > "${DONE_TMP}"
      mv "${DONE_TMP}" "${DONE_FILE}"
      exit "${STATUS}"
    fi
    for attempt in $(seq 1 120); do [[ -s "${HEAD_FILE}" ]] && break; sleep 5; done
    [[ -s "${HEAD_FILE}" ]] || { echo "Ray head file not created" >&2; exit 2; }
    HEAD_IP="$(head -n1 "${HEAD_FILE}")"
    ray start --address="${HEAD_IP}:6379" --node-ip-address="${LOCAL_IP}" --num-gpus="${GPU_PER_NODE}" --num-cpus=96 --disable-usage-stats
    for attempt in $(seq 1 120); do [[ -e "${DATA_READY}" ]] && break; sleep 5; done
    [[ -e "${DATA_READY}" ]] || { echo "training data was not prepared" >&2; exit 2; }
    while [[ ! -s "${DONE_FILE}" ]]; do sleep 10; done
    exit "$(head -n1 "${DONE_FILE}")"
  '
echo "submitted ${JOB_NAME}"
echo "output ${OUTPUT_DIR}"
