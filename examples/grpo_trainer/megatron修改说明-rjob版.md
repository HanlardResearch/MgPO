# Megatron 修改说明（rjob 版）

本文记录把 4B 的 native Megatron-VERL 运行方式迁移到 27B，并通过 rjob 提交多节点任务时需要改动的地方。目标拓扑是 8 节点 × 8 GPU（总共 64 张 H200），TP=8、PP=1。

重要的现状说明：

- 本文整理时，工作树中没有一份已经验证成功的 27B native Megatron 启动文件；
- 当前存在的旧 27B 文件（例如 folding/run27b_grpo_c5p_Ngpu_grad256.sh 和 rjob_train_c5p_27b_native_32gpu.sh）走的是 FSDP2/旧 rjob 流程，不能只把文件名改成 Megatron 就直接使用；
- 已经实际跑通的是 examples/grpo_trainer/folding/run4b_grpo_c5p_Ngpu_grad256_magetron.sh 加 rjob_train_c5p_4b_native_Megatron.sh 的 native 流程；
- 所以下面的 27B 命令是迁移模板，不能宣称 27B 已经在这套配置上跑通。应按第 8 节的阶梯先做 1 step、再做 10 step，最后再上完整任务。

## 1. 目标并行拓扑

### 1.1 64 GPU 的计算

~~~text
GPU_PER_NODE = 8
NNODES        = 8
REPLICAS      = 8
WORLD_SIZE    = 8 × 8 = 64
TP            = 8
PP            = 1
TP × PP       = 8
DP            = WORLD_SIZE / (TP × PP) = 64 / 8 = 8
~~~

TP=8 表示一个 tensor-parallel group 使用同一节点的 8 张卡。PP=1 不切 pipeline stage。剩余的 8 个数据并行副本负责吞吐和梯度同步。

Megatron-FSDP 与 DP 的关系如下：

- actor_rollout_ref.actor.strategy=megatron 和 actor_rollout_ref.ref.strategy=megatron 才会进入 Megatron engine；
- actor/ref 的 megatron.use_megatron_fsdp=true 才会启用 Megatron 侧的 FSDP/分布式参数和优化器处理；
- FSDP_SIZE 不是 Megatron 的 DP group 大小，不能用 FSDP_SIZE=64 代替 TP/PP；
- 在 TP=8、PP=1、DP=8 的 27B 任务中，建议先用 USE_MEGATRON_FSDP=true；如果特定 checkpoint 或 Bridge 版本不兼容，可先以 false 做加载 smoke test，再决定是否打开。

### 1.2 其他规模

TP×PP 必须整除总 GPU 数。常见可行组合：

| 节点 × GPU | world | TP | PP | DP | 备注 |
| --- | ---: | ---: | ---: | ---: | --- |
| 1×8 | 8 | 8 | 1 | 1 | 最小 27B 加载 smoke test |
| 4×8 | 32 | 8 | 1 | 4 | 多节点中等测试 |
| 8×8 | 64 | 8 | 1 | 8 | 目标生产拓扑 |

4 GPU 节点不能设置 TP=8。入口脚本应在提交前检查：

~~~bash
WORLD_SIZE=$((GPU_PER_NODE * NNODES))
MODEL_PARALLEL_SIZE=$((TP * PP))
(( WORLD_SIZE % MODEL_PARALLEL_SIZE == 0 )) || exit 2
~~~

## 2. 修改 27B folding 包装脚本

建议以 4B folding 脚本为结构模板，新建或恢复：

~~~text
examples/grpo_trainer/folding/run27b_grpo_c5p_Ngpu_grad256_magetron.sh
~~~

不要继续引用旧的 nonexistent launcher（例如 rjob_train_c5p_27b_native_16gpu.sh）。应明确指向 native rjob launcher：

~~~bash
LAUNCHER="${ROOT}/examples/grpo_trainer/rjob_train_c5p_27b_native_Megatron.sh"
~~~

路径中不要再增加一层 `grpo_trainer`。正确目录是 `examples/grpo_trainer/`；此前出现过的 `examples/grpo_trainer/grpo_trainer/rjob_...` 是重复目录，会导致提交脚本找不到或实际调用另一份代码。

如果 27B launcher 尚未单独创建，先复制 4B native rjob launcher 的逻辑，再把名称、默认资源和模型路径改成 27B；不要把旧 FSDP2 launcher 直接重命名。

### 2.1 27B 路径变量

下面是旧脚本中出现过的 27B checkpoint 和数据路径，实际提交前必须在每个 rjob replica 上检查可见性：

~~~bash
MODEL="${MODEL:-/mnt/shared-storage-user/ai4sreason/wangaoran/ckpts/scireasoner2/qwen3.5-27B-dplm2-formatC5P-task1-first25pct-128gpu-3ep-20260814/hf-exports/checkpoint-5440}"
TRAIN="${TRAIN:-/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1.jsonl}"
VAL="${VAL:-${ROOT}/data/val.jsonl}"
REWARD="${REWARD:-${ROOT}/examples/mupo/dplm2_reward_c5p.py}"
PLUGIN="${PLUGIN:-/mnt/shared-storage-user/ai4sreason/zhanghan2/test_esm/dplm/rest}"
WHEELS="${WHEELS:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-deps/wheels-py311-cu128}"
~~~

旧 27B checkpoint 路径和当前 4B checkpoint 路径不同，不能只改日志中的模型名。提交前在 head 和普通 replica 都执行：

~~~bash
test -e "$MODEL" &&
test -e "$TRAIN" &&
test -e "$VAL" &&
test -e "$REWARD" &&
test -e "$WHEELS"
~~~

结构奖励还依赖 TOKPRO_ROOT、DPLM_ROOT、STRUCT_TOKENIZER、TMALIGN_BIN 和插件目录。它们必须来自同一个共享存储版本，避免 head 使用一套 OpenFold、worker 使用另一套。

### 2.2 27B 的推荐默认值

生产模板中的关键变量应类似下面这样。所有变量都要用默认值初始化，避免 rjob shell 的 set -u 因空变量退出：

~~~bash
TP="${TP:-8}"
PP="${PP:-1}"
GEN_TP="${GEN_TP:-${TP}}"
GPU_PER_NODE="${GPU_PER_NODE:-8}"
NNODES="${NNODES:-8}"
REPLICAS="${REPLICAS:-${NNODES}}"
FSDP_SIZE="${FSDP_SIZE:-8}"
USE_MEGATRON_FSDP="${USE_MEGATRON_FSDP:-true}"
REWARD_WORKERS="${REWARD_WORKERS:-$((GPU_PER_NODE * REPLICAS))}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
ROLLOUT_N="${ROLLOUT_N:-8}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-32}"
MICRO_BATCH="${MICRO_BATCH:-1}"
~~~

32×8=256，仍然满足原实验“每步 256 个 sampled responses”的约束。若改变 TRAIN_BATCH_SIZE 或 ROLLOUT_N，应同时检查梯度累积和显存。

27B 的序列长度建议分两阶段：

1. 首次 smoke：MAX_RESPONSE_LENGTH=1024 或 2048，actor/ref token budget=2048，vLLM util=.20；
2. 通过 smoke 后：逐渐升到 MAX_RESPONSE_LENGTH=6784/8192、actor/ref token budget=8192，再尝试 batched tokens=8192–10240。

不要在第一次多节点启动就同时把 vLLM util=.30、MAX_RESPONSE_LENGTH=8192、REWARD_WORKERS=64 和完整训练集全部打开；任何一个环节失败都会让定位困难。

## 3. 修改 native rjob launcher

建议文件名：

~~~text
examples/grpo_trainer/rjob_train_c5p_27b_native_Megatron.sh
~~~

它应与 4B native launcher 保持相同的结构，只有模型规模、默认资源和输出命名不同。

### 3.1 参数模式

支持两种模式：

~~~bash
MODE="${1:---submit-rjob}"
[[ "$MODE" == "--submit-rjob" || "$MODE" == "--local" ]] || exit 2
~~~

开发机提交用 --submit-rjob；进入一个已经分配好的 worker 做单机排障用 --local。不要让 --local 继续调用 rjob submit。

### 3.2 rjob 资源和挂载

64 GPU 的 submit 主体应等价于：

~~~text
rjob submit
  --gpu=8
  -P 8
  --gang-start=true
  --host-network=true
  --mount=gpfs://gpfs1/ai4sreason:/mnt/shared-storage-user/ai4sreason
  --mount=gpfs://gpfs2/ai4sreason2:/mnt/shared-storage-gpfs2/ai4sreason2
~~~

--gpu 是“每个 replica”的 GPU 数，不是整个任务的 GPU 数；-P 8 才是 8 个 replica。GPU 总数为 8×8=64。CPU、memory、priority 依集群配额调整，但每个 replica 都必须能运行 reward actor 和 Ray worker。

平台 webhook 当前只允许 `--gpu=8` 的 task 使用 hostNetwork。因此 4-GPU 单节点 smoke 必须写 `--host-network=false`（当前 launcher 会自动处理），不能照搬 64-GPU 的 true；否则请求会在 admission 阶段被拒绝，Python 训练进程完全不会启动。对应的环境变量是：

~~~bash
RJOB_HOST_NETWORK=false   # GPU_PER_NODE=4
RJOB_HOST_NETWORK=true    # GPU_PER_NODE=8，且平台允许 hostNetwork
~~~

### 3.3 每个 replica 安装相同环境

不要只在 head 安装 Megatron-Bridge。rjob 的嵌入命令会在每个 replica 执行离线安装：

~~~bash
python3 -m pip install --no-index --no-deps \
  --find-links="${DEPS_WHEEL_DIR}" \
  vllm==0.18.0 tensordict==0.10.0 pyvers codetiming dill pylatexenc tensorboard \
  torchdata 'TransferQueue==0.1.8'
python3 -m pip install --no-index --no-deps --ignore-requires-python \
  "${PULP_WHEEL}" "${MODEL_OPT_WHEEL}" "${MEGATRON_BRIDGE_WHEEL}"
python3 -c 'import megatron.bridge; print("bridge ok")'
~~~

当前已经验证的 Bridge 栈是：

~~~text
Megatron-Bridge 0.4.2
nvidia-modelopt 0.46.0
pulp 3.3.2
~~~

缓存中虽然还有 megatron_bridge 0.5.1，但不能未经测试替换 0.4.2。镜像是 Python 3.11，Bridge wheel 的 Python 元数据与镜像不完全一致，因此保留 no-deps 和 ignore-requires-python。

### 3.4 Ray head 选举和网络

所有 replica 共享 OUTPUT_DIR。通过原子 mkdir 选 head：

~~~bash
HEAD_LOCK="${OUTPUT_DIR}/ray_head.lock"
if mkdir "$HEAD_LOCK" 2>/dev/null; then
  IS_HEAD=1
else
  IS_HEAD=0
fi
~~~

head 写入 HEAD_IP，其他 replica 读取后使用显式地址加入：

~~~text
RAY_ADDRESS=HEAD_IP:RAY_PORT
~~~

不要调用 ray address=auto。此前健康检查客户端执行 ray.shutdown() 后可能删除 discovery 文件，导致 trainer 报 Could not find any running Ray，即使 head 进程仍在运行。

网络配置应先根据节点实际网卡决定。测试 pod 使用 eth0 并关闭 IB：

~~~text
RAY_IFACE=eth0
NCCL_SOCKET_IFNAME=eth0
GLOO_SOCKET_IFNAME=eth0
NCCL_IB_DISABLE=1
~~~

生产裸机若确认 bond0、IB HCA、GID 和 TC 可用，再显式设置 NCCL_IB_HCA、NCCL_IB_GID_INDEX、NCCL_IB_TC。不要把开发 pod 上不存在的 bond0 硬编码到所有 rjob。

所有可选变量必须先初始化，例如：

~~~bash
NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-0}"
NCCL_IB_HCA="${NCCL_IB_HCA:-}"
NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-}"
NCCL_IB_TC="${NCCL_IB_TC:-}"
~~~

这能避免此前的 NCCL_CROSS_NIC、VERL_ROLLOUT_ASYNC_SCHEDULING 未绑定变量错误。

提交机若没有安装 transformers，不要在外层 export `VERL_QWEN35_EAGER_KERNELS=1`。因为仓库中的 sitecustomize 会随 PYTHONPATH 被 rjob CLI 提前加载并打印 ModuleNotFoundError。提交脚本把该值在 host 端设为 0，在 worker 容器的 embedded command 中再设为 1；因此 host 端不需要安装训练依赖。

不要使用全局 ray stop --force。清理时只根据本次 RAY_TEMP_DIR/session 目录终止自己的 Ray 进程，否则会影响同一 worker 上的其他任务。

## 4. Hydra/Megatron 配置必须怎么写

### 4.1 配置文件

入口必须使用与当前代码匹配的配置：

~~~text
--config-path=config
--config-name=ppo_megatron_trainer.yaml
~~~

对应配置文件包括：

~~~text
verl/trainer/config/ppo_megatron_trainer.yaml
verl/trainer/config/actor/megatron_actor.yaml
verl/trainer/config/ref/megatron_ref.yaml
verl/trainer/config/engine/megatron.yaml
verl/trainer/config/optim/megatron.yaml
~~~

此前出现的 main_ppo.py: unrecognized arguments，是因为启动命令没有加载正确的 Megatron Hydra 配置；不是因为 TP=8 语法本身错误。

### 4.2 actor 和 ref 的必要覆盖

27B 的 Hydra 命令至少要包含：

~~~text
actor_rollout_ref.actor.strategy=megatron
actor_rollout_ref.actor.megatron.tensor_model_parallel_size=8
actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=1
actor_rollout_ref.actor.megatron.use_mbridge=true
actor_rollout_ref.actor.megatron.vanilla_mbridge=false
actor_rollout_ref.actor.megatron.use_megatron_fsdp=true
++actor_rollout_ref.actor.megatron.override_transformer_config.gradient_accumulation_fusion=false

actor_rollout_ref.ref.strategy=megatron
actor_rollout_ref.ref.megatron.tensor_model_parallel_size=8
actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=1
actor_rollout_ref.ref.megatron.use_mbridge=true
actor_rollout_ref.ref.megatron.vanilla_mbridge=false
actor_rollout_ref.ref.megatron.use_megatron_fsdp=true
++actor_rollout_ref.ref.megatron.override_transformer_config.gradient_accumulation_fusion=false
~~~

上面两个以 ++ 开头的键表示允许覆盖配置中可能尚未声明的 transformer 字段。它们用于关闭当前 MCore/Bridge 组合下不稳定的 gradient accumulation fusion。

### 4.3 batch、动态 token 和优化器覆盖

27B 不应只改 TP；actor/ref 的 batch 和 token 字段也要成对设置。一个可工作的起点是：

~~~text
actor_rollout_ref.actor.ppo_mini_batch_size=32
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
actor_rollout_ref.actor.use_dynamic_bsz=true
actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192
actor_rollout_ref.actor.optim.lr=2e-6
actor_rollout_ref.actor.optim.lr_warmup_steps=100
actor_rollout_ref.actor.use_torch_compile=false

actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true
actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=8192
~~

如果 smoke 运行只设置 TOTAL_TRAINING_STEPS=10，应把 lr_warmup_steps 降到 1；Megatron 的 scheduler 要求 warmup 小于总训练步数。micro batch=1 是显存优先的起点，确认稳定后再逐步提高。

### 4.4 rollout 的必要覆盖

vLLM 是独立的 rollout backend，不能因为 actor TP=8 就假定它自动使用 TP=8。显式设置：

~~~text
actor_rollout_ref.rollout.name=vllm
actor_rollout_ref.rollout.tensor_model_parallel_size=8
actor_rollout_ref.rollout.n=8
actor_rollout_ref.rollout.gpu_memory_utilization=...
actor_rollout_ref.rollout.max_model_len=...
actor_rollout_ref.rollout.max_num_batched_tokens=...
actor_rollout_ref.rollout.max_num_seqs=...
actor_rollout_ref.rollout.enable_chunked_prefill=true
actor_rollout_ref.rollout.enable_prefix_caching=true
actor_rollout_ref.rollout.free_cache_engine=true
actor_rollout_ref.rollout.enforce_eager=true
+actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only=true
+actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=true
~~~

vLLM 的长度和显存参数必须与 data.max_response_length、actor/ref token budget 一起调，不能只改其中一个。

### 4.5 trainer、数据和评测

~~~text
trainer.n_gpus_per_node=8
trainer.nnodes=8
trainer.use_v1=false
trainer.total_epochs=3
trainer.val_before_train=true
data.val_max_samples=10       # smoke 时使用；正式训练改为 -1
data.validation_shuffle=false
~~~

预处理流程由 head 执行 prepare_dplm2_jsonl.py，并将验证集复制到 OUTPUT_DIR/data/val.jsonl。这样每个 replica 读取的是同一份共享数据，而不是各自临时生成不同文件。

## 5. MTP 和 MCore 兼容补丁

当前 Bridge 0.4.x 可能把默认 MTP 层数重新写回非零值，而模型 config 或 MCore 版本并不支持，最终在初始化或 forward 阶段报错。以下文件必须同步：

~~~text
verl/utils/megatron_utils.py
verl/workers/engine/megatron/transformer_impl.py
verl/models/mcore/bridge.py
verl/models/mcore/megatron_bridge_patch.py
~~~

检查重点：

1. check_mtp_config 在 MTP 未启用时将 HF config 和 engine override 的 mtp_num_layers 设为 0；
2. actor 初始化（forward_only=false）也执行 MTP 后处理；
3. bridge.py 对当前 MCore 缺少的 API 提供兼容实现。
4. bridge.py 自动加载 `megatron_bridge_patch.py`，放宽 Bridge 0.4.x 对 Qwen3.5
   `TP <= num_query_groups` 的错误限制；Megatron Core 仍负责检查整除关系。
   27B 的 `num_query_groups=4, TP=8` 不需要改模型配置或权重。

同步方式可以是提交同一个 git commit，也可以在开发机和共享仓库之间复制这四个文件；不要只复制 shell：

~~~bash
git diff --check
bash -n examples/grpo_trainer/folding/run27b_grpo_c5p_Ngpu_grad256_magetron.sh
bash -n examples/grpo_trainer/rjob_train_c5p_27b_native_Megatron.sh
~~~

在每个 replica 的 Python 环境中再执行：

~~~bash
python3 - <<'PY'
import megatron.bridge, torch, ray, vllm
print("torch", torch.__version__)
print("ray", ray.__version__)
print("vllm", vllm.__version__)
print("megatron bridge import: ok")
PY
~~~

## 6. 27B 的 rjob 提交模板

下面是目标 64 GPU 配置的模板。执行前先确认第 2 节的 27B folding 文件确实已经把 LAUNCHER 指向 native 27B rjob launcher。

~~~bash
MODEL=/mnt/shared-storage-user/ai4sreason/wangaoran/ckpts/scireasoner2/qwen3.5-27B-dplm2-formatC5P-task1-first25pct-128gpu-3ep-20260814/hf-exports/checkpoint-5440 \
TRAIN=/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1.jsonl \
PPO_MINI_BATCH_SIZE=32 \
TRAIN_BATCH_SIZE=32 \
ROLLOUT_N=8 \
REWARD_WORKERS=64 \
TP=8 \
PP=1 \
GEN_TP=8 \
GPU_PER_NODE=8 \
NNODES=8 \
REPLICAS=8 \
FSDP_SIZE=8 \
USE_MEGATRON_FSDP=true \
VLLM_ENABLE_PREFIX_CACHING=true \
VLLM_MAX_BATCHED_TOKENS=8192 \
VLLM_MAX_SEQS=12 \
VLLM_MAX_MODEL_LEN=8192 \
VLLM_GPU_UTIL=0.25 \
MAX_RESPONSE_LENGTH=8192 \
PPO_MAX_TOKEN_LEN_PER_GPU=8192 \
LOG_PROB_MAX_TOKEN_LEN_PER_GPU=8192 \
LR_MAX=2e-6 \
LR_WARMUP_STEPS=100 \
VAL_BEFORE_TRAIN=true \
VAL_MAX_SAMPLES=10 \
TOTAL_TRAINING_STEPS=10 \
JOB_NAME=rl-27b-megatron-tp8-smoke \
RAY_PORT=6501 \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/folding/run27b_grpo_c5p_Ngpu_grad256_magetron.sh --submit-rjob
~~~

这是 10-step smoke 模板，不是正式 3-epoch 命令。通过 smoke 后再将 TOTAL_TRAINING_STEPS 改为正式步数或删除该覆盖让 total_epochs 生效，并将 VAL_MAX_SAMPLES 改为 -1。第一次启动若显存不足，依次降低 VLLM_GPU_UTIL、MAX_RESPONSE_LENGTH、token budget 和 max batched tokens。

如果未来把同一套代码用于 32 GPU（4×8），只需把 NNODES、REPLICAS 改为 4，DP 会自动变成 4；TP、PP、reward worker 仍应保持明确。

## 7. reward worker 与显存规划

RewardLoopWorker 不申请 Ray GPU resource，而是与训练/rollout actor 共用可见 GPU。必须同时设置：

~~~text
RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1
VERL_CUSTOM_REWARD_TORCH_THREADS=1
~~~

设备槽位按 worker index 轮询。REWARD_WORKERS=1 时只有一个 decoder，通常落在 cuda:0；这正是之前 4B 运行中 cuda:0 多出约 6–8 GiB 的原因。分布开关不会自动创建更多 worker。

建议：

| 总 GPU | 起始 REWARD_WORKERS | 说明 |
| ---: | ---: | --- |
| 4 | 4 | 一卡一个 decoder，适合当前 4B smoke |
| 8 | 8 | 单节点 TP=8 时通常均衡 |
| 64 | 64 | 8 节点生产起始值；按 CPU/显存调小 |

worker 数少于 GPU 数时，显存可能不均匀；worker 数多于 GPU 数时，每张卡会有多个 decoder，显存和 CPU 压力会上升。应以 reward 吞吐和训练显存共同决定，而不是只追求 worker 数量。

## 8. 推荐的迁移/验证阶梯

### 阶段 A：代码和环境

~~~bash
python3 -m pip show torch ray vllm megatron-bridge nvidia-modelopt pulp
python3 -c 'import megatron.bridge'
test -e "$MODEL" && test -e "$TRAIN" && test -e "$VAL"
~~~

确认所有 replica 的 Python 包版本和兼容补丁一致。

### 阶段 B：单节点 8 GPU、1 step

TP=8、PP=1、NNODES=1、REPLICAS=1，关闭或限制验证，response/token budget=2048。目标是证明模型能被 Bridge 转换、Ray 能连上、actor/ref 能完成一次 forward/backward。

### 阶段 C：单节点 8 GPU、10 step＋训练前评测

设置：

~~~text
VAL_BEFORE_TRAIN=true
VAL_MAX_SAMPLES=10
TOTAL_TRAINING_STEPS=10
LR_WARMUP_STEPS=1
~~~

检查 validation/0.jsonl、validation/10.jsonl 和 training.done。

### 阶段 D：4 节点 32 GPU

验证多节点 host-network、显式 Ray 地址、NCCL/Gloo interface 和 reward worker 分布。不要在这一步同时调高所有 vLLM 长度。

### 阶段 E：8 节点 64 GPU 正式任务

通过前四阶段后再启用完整数据、正式 response 长度、正式评测频率和 checkpoint 保存。为每个任务使用唯一 OUTPUT_DIR、JOB_NAME、RAY_PORT。

## 9. 旧脚本到新脚本的映射

| 旧写法/问题 | 27B Megatron-rjob 写法 |
| --- | --- |
| actor.strategy=fsdp2 | actor.strategy=megatron |
| 只设置 FSDP_SIZE | 设置 TP、PP，并按 DP 决定 USE_MEGATRON_FSDP |
| rollout TP 未明确 | rollout.tensor_model_parallel_size=8 |
| 旧 16/32 GPU launcher | native rjob launcher，--gpu=8、-P=节点数 |
| ray address=auto | 显式 HEAD_IP:RAY_PORT |
| 全局 ray stop --force | 只清理本次 session |
| 可选 NCCL 变量未初始化 | 全部使用 VAR 的空默认值 |
| reward_workers 固定 16 | 先按总 GPU 一卡一个，再测吞吐 |
| 只同步 shell 文件 | 同步 shell、Hydra 配置和三份 MCore 兼容 Python 文件 |
| 空 TOTAL_TRAINING_STEPS 参与 Bash 数组 | 用字符串 TRAINING_STEPS_OVERRIDE，短跑自动修正 warmup |

## 10. 监控和完成判据

输出目录应包含：

~~~text
train.log
replica-*.log
gpu_metrics-*.csv
validation/0.jsonl
validation/<step>.jsonl
rollouts/<step>.jsonl
training.done
~~~

实时查看：

~~~bash
tail -f "$OUTPUT_DIR/train.log"
grep -E 'ray_alive_nodes|global step|update_actor|update_weights|ERROR|Traceback|OOM|NCCL' \
  "$OUTPUT_DIR/train.log"
~~~

每个 replica 的 GPU 监控 CSV 每 15 秒记录一次显存和利用率。训练结束必须确认 training.done 内容为 0，而不能只看 rjob 客户端显示“submitted”。

平台日志中可能出现 serviceaccount 无权 get/patch pod 的 Kubernetes forbidden warning。这是 rjob 平台上报失败的噪声；真正应依据 user command 的退出码、train.log 和 training.done 判断。

## 11. 常见失败及处理

| 报错/现象 | 优先检查 |
| --- | --- |
| main_ppo.py unrecognized arguments | config-path/config-name 是否为 ppo_megatron_trainer.yaml；PYTHONPATH 是否混入另一份 verl |
| rjob webhook: hostNetwork only allowed for 8 GPU | 4-GPU task 设置 `RJOB_HOST_NETWORK=false`；8-GPU task 才设置 true |
| Could not find any running Ray | head 是否写出 HEAD_IP；所有节点是否 host-network；RAY_PORT 是否被占用 |
| NCCL_CROSS_NIC/async scheduling 未绑定 | rjob 内层 shell 的 set -u 之前是否为所有可选变量赋值 |
| MTP、label、MCore API 错误 | Bridge 版本是否 0.4.2；四份兼容补丁是否在所有 replica 可见 |
| `TP size ... should be less than or equal to num_query_groups` | 是否使用包含 `verl/models/mcore/megatron_bridge_patch.py` 的仓库；不要修改 checkpoint 的 `num_query_groups` |
| TP group 初始化卡住 | world 是否能被 TP×PP 整除；TP=8 是否真的分配到同一节点的 8 张卡 |
| cuda:0 显存远高于其他卡 | REWARD_WORKERS 是否为 1；是否打开分布环境变量；检查 RewardLoopWorker assigned device |
| vLLM/actor OOM | 降低 util、max batched tokens、max model len、response/token budget；确认没有其他任务占 GPU |
| warmup assertion | LR_WARMUP_STEPS 必须小于 TOTAL_TRAINING_STEPS；10-step smoke 用 1 |
| rjob 只输出 pip 安装后退出 | 查看 replica 日志和 training.done；检查 launcher 参数模式和共享路径 |
| 训练后 W&B BrokenPipeError | 若训练状态为 0，通常是 offline W&B 退出清理告警，可忽略 |

## 12. 提交前最终清单

### 代码

- 27B folding 脚本的 LAUNCHER 指向 native Megatron rjob 文件；
- actor/ref 使用 strategy=megatron；
- actor/ref TP=8、PP=1、MBridge 开启；
- DP>1 时明确 USE_MEGATRON_FSDP=true；
- 四份 MCore/MTP/Bridge 兼容补丁已同步；
- bash -n 和 git diff --check 通过。

### 资源和环境

- 64 GPU 任务为 8 个 replica，每个 --gpu=8；
- 所有 replica 能读到模型、数据、reward、TMalign 和 wheel；
- Bridge=0.4.2、ModelOpt=0.46.0、PULP=3.3.2；
- RAY_IFACE、NCCL_SOCKET_IFNAME、GLOO_SOCKET_IFNAME 与节点真实网卡一致；
- 每个任务的 OUTPUT_DIR、JOB_NAME、RAY_PORT 唯一；
- REWARD_WORKERS 已根据显存和吞吐选择，且分布环境变量为 1。

### 运行

- 先完成 1 step，再完成 10 step＋eval-before-train；
- 确认 validation/0.jsonl 和最终 validation 文件行数；
- 确认 progress 到达目标步数、training.done=0；
- 记录 gen、old_log_prob、update_actor、update_weights 和 step 时间，再决定是否扩大 batch 或 vLLM 并发。
