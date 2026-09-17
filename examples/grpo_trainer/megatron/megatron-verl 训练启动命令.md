```shell
# 64 gpus / TOPR / plddt-token reward / shuffle / 稳定版
SAVE_FREQ=20 \
MAX_CKPT=5 \
LR_MAX=1e-6 \
KL_LOSS_COEF=0.01 \
POLICY_LOSS_MODE=topr \
OFFLOAD=false \
USE_KL_LOSS=true \
KL_LOSS_TYPE=low_var_kl \
DPLM2_REWARD_WEIGHT_PLDDT=0.2 \
TRAIN_DATASET=/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1-sort-3ep-10bin.jsonl \
DATA_SHUFFLE=false \
TOTAL_EPOCHS=1 \
VLLM_ENFORCE_EAGER=false \
VLLM_ASYNC_SCHEDULING=false \
MODEL_SIZE=27b \
GPU_PER_NODE=8 \
NNODES=8 \
GEN_TP=1 \
VLLM_ENFORCE_EAGER=false \
CHECKPOINT_SAVE_CONTENTS="['hf_model']" \
LR_WARMUP_STEPS=100 \
TP=4 \
PP=1 \
FSDP_SIZE=2 \
USE_MEGATRON_FSDP=false \
ROLLOUT_MAX_NUM_SEQS=16 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 \
RAY_IFACE=bond0 \
NCCL_SOCKET_IFNAME=bond0 \
GLOO_SOCKET_IFNAME=bond0 \
NCCL_IB_DISABLE=0 \
TRAIN_BATCH_SIZE=512 \
PPO_MINI_BATCH_SIZE=512 \
VAL_BATCH_SIZE=64 \
TEST_FREQ=40 \
VAL_BEFORE_TRAIN=true \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/megatron/run_megatron_c5p_rjob-ralunch_algin_vllm0181_offload.sh  --submit-rjob
```



```shell
# 4 gpus debug
ps -ef | grep verl | grep -v grep | awk '{print $2}' | xargs kill -9
ps -ef | grep ray | grep -v grep | awk '{print $2}' | xargs kill -9
ps -ef | grep VLLM | grep -v grep | awk '{print $2}' | xargs kill -9
ps -ef | grep grpo | grep -v grep | awk '{print $2}' | xargs kill -9
ps -ef | grep wandb | grep -v grep | awk '{print $2}' | xargs kill -9
# 4 gpus debug for lddt token 
USE_KL_LOSS=true \
KL_LOSS_COEF=0.005 \
KL_LOSS_TYPE=low_var_kl \
ROLLOUT_N=2 \
OFFLOAD=true \
RAY_IFACE=eth0 \
NCCL_SOCKET_IFNAME=eth0 \
GLOO_SOCKET_IFNAME=eth0 \
DPLM2_REWARD_WEIGHT_PLDDT=0.2 \
TRAIN_DATASET=/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1-sort-3ep-10bin.jsonl \
DATA_SHUFFLE=false \
TOTAL_EPOCHS=1 \
MODEL_SIZE=27b \
GPU_PER_NODE=4 \
NNODES=1 \
GEN_TP=1 \
VLLM_ENFORCE_EAGER=false \
CHECKPOINT_SAVE_CONTENTS="['hf_model']" \
TP=4 \
PP=1 \
FSDP_SIZE=1 \
USE_MEGATRON_FSDP=false \
ROLLOUT_MAX_NUM_SEQS=1 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=2048 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 \
NCCL_IB_DISABLE=1 \
TRAIN_BATCH_SIZE=4 \
PPO_MINI_BATCH_SIZE=1 \
VAL_BATCH_SIZE=64 \
TEST_FREQ=40 \
SAVE_FREQ=-1 \
VAL_BEFORE_TRAIN=false \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/megatron/run_megatron_c5p_rjob-ralunch_algin_vllm0181_offload.sh --local
```
```shell
# 64 gpus / TOPR / plddt-token reward / shuffle
POLICY_LOSS_MODE=topr \
OFFLOAD=false \
USE_KL_LOSS=true \
KL_LOSS_COEF=0.005 \
KL_LOSS_TYPE=low_var_kl \
DPLM2_REWARD_WEIGHT_PLDDT=0.2 \
DATA_SHUFFLE=true \
TOTAL_EPOCHS=1 \
VLLM_ENFORCE_EAGER=false \
VLLM_ASYNC_SCHEDULING=false \
MODEL_SIZE=27b \
GPU_PER_NODE=8 \
NNODES=8 \
GEN_TP=1 \
VLLM_ENFORCE_EAGER=false \
CHECKPOINT_SAVE_CONTENTS="['model','optimizer','extra','hf_model']" \
LR_WARMUP_STEPS=50 \
TP=4 \
PP=1 \
FSDP_SIZE=2 \
USE_MEGATRON_FSDP=false \
ROLLOUT_MAX_NUM_SEQS=16 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 \
RAY_IFACE=bond0 \
NCCL_SOCKET_IFNAME=bond0 \
GLOO_SOCKET_IFNAME=bond0 \
NCCL_IB_DISABLE=0 \
TRAIN_BATCH_SIZE=512 \
PPO_MINI_BATCH_SIZE=512 \
VAL_BATCH_SIZE=64 \
TEST_FREQ=40 \
SAVE_FREQ=10 \
VAL_BEFORE_TRAIN=true \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/megatron/run_megatron_c5p_rjob-ralunch_algin_vllm0181_offload.sh  --submit-rjob
```


```shell
# 64 gpus TOPR 14 bins with plddt-token reward
POLICY_LOSS_MODE=topr \
OFFLOAD=false \
USE_KL_LOSS=true \
KL_LOSS_COEF=0.005 \
KL_LOSS_TYPE=low_var_kl \
DPLM2_REWARD_WEIGHT_PLDDT=0.2 \
TRAIN_DATASET=/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1-sort-3ep-14bin.jsonl \
DATA_SHUFFLE=false \
TOTAL_EPOCHS=1 \
VLLM_ENFORCE_EAGER=false \
VLLM_ASYNC_SCHEDULING=false \
MODEL_SIZE=27b \
GPU_PER_NODE=8 \
NNODES=8 \
GEN_TP=1 \
VLLM_ENFORCE_EAGER=false \
CHECKPOINT_SAVE_CONTENTS="['model','optimizer','extra','hf_model']" \
LR_WARMUP_STEPS=50 \
TP=4 \
PP=1 \
FSDP_SIZE=2 \
USE_MEGATRON_FSDP=false \
ROLLOUT_MAX_NUM_SEQS=16 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 \
RAY_IFACE=bond0 \
NCCL_SOCKET_IFNAME=bond0 \
GLOO_SOCKET_IFNAME=bond0 \
NCCL_IB_DISABLE=0 \
TRAIN_BATCH_SIZE=512 \
PPO_MINI_BATCH_SIZE=512 \
VAL_BATCH_SIZE=64 \
TEST_FREQ=40 \
SAVE_FREQ=10 \
VAL_BEFORE_TRAIN=true \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/megatron/run_megatron_c5p_rjob-ralunch_algin_vllm0181_offload.sh  --submit-rjob
```



```shell
# 64 gpus resume 
RESUME_MODE=resume_path \
RESUME_FROM_PATH=/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/megatron/27b-megatron-20260907-161358/global_step_60 \
VLLM_ENFORCE_EAGER=false \
POLICY_LOSS_MODE=topr \
VLLM_ASYNC_SCHEDULING=false \
MODEL_SIZE=27b \
GPU_PER_NODE=8 \
NNODES=8 \
GEN_TP=1 \
VLLM_ENFORCE_EAGER=false \
CHECKPOINT_SAVE_CONTENTS="['model','optimizer','extra','hf_model']" \
LR_WARMUP_STEPS=50 \
TP=4 \
PP=1 \
FSDP_SIZE=2 \
USE_MEGATRON_FSDP=false \
ROLLOUT_MAX_NUM_SEQS=16 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 \
RAY_IFACE=bond0 \
NCCL_SOCKET_IFNAME=bond0 \
GLOO_SOCKET_IFNAME=bond0 \
NCCL_IB_DISABLE=0 \
TRAIN_BATCH_SIZE=512 \
PPO_MINI_BATCH_SIZE=512 \
VAL_BATCH_SIZE=64 \
TEST_FREQ=40 \
SAVE_FREQ=10 \
TOTAL_EPOCHS=3 \
VAL_BEFORE_TRAIN=false \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/megatron/run_megatron_c5p_rjob-ralunch_algin_vllm0181.sh --submit-rjob
```


```shell
# 64 gpus TOPR 10 bins
TRAIN_DATASET=/mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/datasets/minx_lca06_hitv11topP20v1-sort-3ep-10bin.jsonl \
DATA_SHUFFLE=false \
TOTAL_EPOCHS=1 \
VLLM_ENFORCE_EAGER=false \
POLICY_LOSS_MODE=topr \
VLLM_ASYNC_SCHEDULING=false \
MODEL_SIZE=27b \
GPU_PER_NODE=8 \
NNODES=8 \
GEN_TP=1 \
VLLM_ENFORCE_EAGER=false \
CHECKPOINT_SAVE_CONTENTS="['model','optimizer','extra','hf_model']" \
LR_WARMUP_STEPS=50 \
TP=4 \
PP=1 \
FSDP_SIZE=2 \
USE_MEGATRON_FSDP=false \
ROLLOUT_MAX_NUM_SEQS=16 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 \
RAY_IFACE=bond0 \
NCCL_SOCKET_IFNAME=bond0 \
GLOO_SOCKET_IFNAME=bond0 \
NCCL_IB_DISABLE=0 \
TRAIN_BATCH_SIZE=512 \
PPO_MINI_BATCH_SIZE=512 \
VAL_BATCH_SIZE=64 \
TEST_FREQ=40 \
SAVE_FREQ=10 \
VAL_BEFORE_TRAIN=false \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/megatron/run_megatron_c5p_rjob-ralunch_algin_vllm0181.sh --submit-rjob
```


```shell
# 64 gpus TOPR 
VLLM_ENFORCE_EAGER=true \
POLICY_LOSS_MODE=topr \
VLLM_ASYNC_SCHEDULING=false \
MODEL_SIZE=27b \
GPU_PER_NODE=8 \
NNODES=8 \
GEN_TP=1 \
VLLM_ENFORCE_EAGER=false \
CHECKPOINT_SAVE_CONTENTS="['model','optimizer','extra','hf_model']" \
LR_WARMUP_STEPS=50 \
TP=4 \
PP=1 \
FSDP_SIZE=2 \
USE_MEGATRON_FSDP=false \
ROLLOUT_MAX_NUM_SEQS=16 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 \
RAY_IFACE=bond0 \
NCCL_SOCKET_IFNAME=bond0 \
GLOO_SOCKET_IFNAME=bond0 \
NCCL_IB_DISABLE=0 \
TRAIN_BATCH_SIZE=512 \
PPO_MINI_BATCH_SIZE=512 \
VAL_BATCH_SIZE=64 \
TEST_FREQ=40 \
SAVE_FREQ=10 \
TOTAL_EPOCHS=3 \
VAL_BEFORE_TRAIN=false \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/megatron/run_megatron_c5p_rjob-ralunch_algin.sh --submit-rjob
```

```shell
# 64 gpus resume 
RESUME_MODE=resume_path \
RESUME_FROM_PATH=/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/megatron/27b-megatron-20260907-100220/global_step_40 \
VLLM_ASYNC_SCHEDULING=false \
MODEL_SIZE=27b \
GPU_PER_NODE=8 \
NNODES=8 \
GEN_TP=1 \
VLLM_ENFORCE_EAGER=false \
CHECKPOINT_SAVE_CONTENTS="['model','optimizer','extra','hf_model']" \
LR_WARMUP_STEPS=50 \
TP=4 \
PP=1 \
FSDP_SIZE=2 \
USE_MEGATRON_FSDP=false \
ROLLOUT_MAX_NUM_SEQS=16 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 \
RAY_IFACE=bond0 \
NCCL_SOCKET_IFNAME=bond0 \
GLOO_SOCKET_IFNAME=bond0 \
NCCL_IB_DISABLE=0 \
TRAIN_BATCH_SIZE=512 \
PPO_MINI_BATCH_SIZE=512 \
VAL_BATCH_SIZE=64 \
TEST_FREQ=40 \
SAVE_FREQ=10 \
TOTAL_EPOCHS=3 \
VAL_BEFORE_TRAIN=false \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/megatron/run_megatron_c5p_rjob-ralunch_algin.sh --submit-rjob
```


```shell
# 8 gpus rjob
MODEL_SIZE=27b \
GPU_PER_NODE=8 \
NNODES=1 \
GEN_TP=1 \
VLLM_ENFORCE_EAGER=false \
CHECKPOINT_SAVE_CONTENTS="['hf_model']" \
TP=4 \
PP=1 \
FSDP_SIZE=2 \
USE_MEGATRON_FSDP=false \
ROLLOUT_MAX_NUM_SEQS=16 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 \
RAY_IFACE=bond0 \
NCCL_SOCKET_IFNAME=bond0 \
GLOO_SOCKET_IFNAME=bond0 \
NCCL_IB_DISABLE=0 \
TRAIN_BATCH_SIZE=64 \
PPO_MINI_BATCH_SIZE=64 \
VAL_BATCH_SIZE=64 \
TEST_FREQ=40 \
SAVE_FREQ=40 \
TOTAL_EPOCHS=3 \
VAL_BEFORE_TRAIN=false \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/megatron/run_megatron_c5p_rjob-ralunch_algin.sh --submit-rjob
```

```shell
# 8 gpus rjob
MODEL_SIZE=27b \
GPU_PER_NODE=8 \
NNODES=1 \
GEN_TP=1 \
VLLM_ENFORCE_EAGER=false \
CHECKPOINT_SAVE_CONTENTS="['hf_model']" \
TP=4 \
PP=1 \
FSDP_SIZE=2 \
USE_MEGATRON_FSDP=false \
ROLLOUT_MAX_NUM_SEQS=16 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 \
RAY_IFACE=bond0 \
NCCL_SOCKET_IFNAME=bond0 \
GLOO_SOCKET_IFNAME=bond0 \
NCCL_IB_DISABLE=0 \
TRAIN_BATCH_SIZE=32 \
PPO_MINI_BATCH_SIZE=32 \
VAL_BATCH_SIZE=64 \
TEST_FREQ=40 \
SAVE_FREQ=40 \
TOTAL_EPOCHS=3 \
VAL_BEFORE_TRAIN=false \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/megatron/run_megatron_c5p_rjob-ralunch_algin.sh --submit-rjob
```

```shell
# 16 gpus
MODEL_SIZE=27b \
GPU_PER_NODE=8 \
NNODES=2 \
GEN_TP=1 \
VLLM_ENFORCE_EAGER=false \
CHECKPOINT_SAVE_CONTENTS="['hf_model']" \
TP=4 \
PP=1 \
FSDP_SIZE=2 \
USE_MEGATRON_FSDP=false \
ROLLOUT_MAX_NUM_SEQS=16 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 \
RAY_IFACE=bond0 \
NCCL_SOCKET_IFNAME=bond0 \
GLOO_SOCKET_IFNAME=bond0 \
NCCL_IB_DISABLE=0 \
TRAIN_BATCH_SIZE=64 \
PPO_MINI_BATCH_SIZE=64 \
VAL_BATCH_SIZE=64 \
TEST_FREQ=40 \
SAVE_FREQ=40 \
TOTAL_EPOCHS=3 \
VAL_BEFORE_TRAIN=false \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/megatron/run_megatron_c5p_rjob-ralunch_algin.sh --submit-rjob
```

```shell
# 32 gpus
MODEL_SIZE=27b \
GPU_PER_NODE=8 \
NNODES=4 \
GEN_TP=1 \
VLLM_ENFORCE_EAGER=false \
CHECKPOINT_SAVE_CONTENTS="['hf_model']" \
TP=4 \
PP=1 \
FSDP_SIZE=2 \
USE_MEGATRON_FSDP=false \
ROLLOUT_MAX_NUM_SEQS=16 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 \
RAY_IFACE=bond0 \
NCCL_SOCKET_IFNAME=bond0 \
GLOO_SOCKET_IFNAME=bond0 \
NCCL_IB_DISABLE=0 \
TRAIN_BATCH_SIZE=128 \
PPO_MINI_BATCH_SIZE=128 \
VAL_BATCH_SIZE=64 \
TEST_FREQ=40 \
SAVE_FREQ=40 \
TOTAL_EPOCHS=3 \
VAL_BEFORE_TRAIN=false \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/megatron/run_megatron_c5p_rjob-ralunch_algin.sh --submit-rjob
```


```shell
# 64 gpus
MODEL_SIZE=27b \
GPU_PER_NODE=8 \
NNODES=8 \
GEN_TP=1 \
VLLM_ENFORCE_EAGER=false \
CHECKPOINT_SAVE_CONTENTS="['hf_model']" \
TP=4 \
PP=1 \
FSDP_SIZE=2 \
USE_MEGATRON_FSDP=false \
ROLLOUT_MAX_NUM_SEQS=16 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 \
RAY_IFACE=bond0 \
NCCL_SOCKET_IFNAME=bond0 \
GLOO_SOCKET_IFNAME=bond0 \
NCCL_IB_DISABLE=0 \
TRAIN_BATCH_SIZE=128 \
PPO_MINI_BATCH_SIZE=128 \
VAL_BATCH_SIZE=64 \
TEST_FREQ=40 \
SAVE_FREQ=40 \
TOTAL_EPOCHS=3 \
VAL_BEFORE_TRAIN=false \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/megatron/run_megatron_c5p_rjob-ralunch_algin.sh --submit-rjob
```

```shell
MODEL_SIZE=27b GPU_PER_NODE=8 NNODES=1 REPLICAS=1 GEN_TP=1 VLLM_ENFORCE_EAGER=false TP=4 PP=1 FSDP_SIZE=2 USE_MEGATRON_FSDP=false ROLLOUT_MAX_NUM_SEQS=16 ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384 ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 RAY_IFACE=bond0 NCCL_SOCKET_IFNAME=bond0 GLOO_SOCKET_IFNAME=bond0 NCCL_IB_DISABLE=1 TOTAL_TRAINING_STEPS=10 bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/run_megatron_c5p.sh --local
```

```shell
MODEL_SIZE=27b GPU_PER_NODE=8 NNODES=1 REPLICAS=1 GEN_TP=1 VLLM_ENFORCE_EAGER=false TP=4 PP=1 FSDP_SIZE=2 USE_MEGATRON_FSDP=false ROLLOUT_MAX_NUM_SEQS=32 ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384 ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 RAY_IFACE=bond0 NCCL_SOCKET_IFNAME=bond0 GLOO_SOCKET_IFNAME=bond0 NCCL_IB_DISABLE=1 TOTAL_TRAINING_STEPS=10 bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/run_megatron_c5p.sh --local
```

```shell
MODEL_SIZE=27b \
GPU_PER_NODE=8 \
NNODES=1 \
REPLICAS=1 \
GEN_TP=1 \
VLLM_ENFORCE_EAGER=false \
TP=4 \
PP=1 \
USE_MEGATRON_FSDP=false \
CHECKPOINT_SAVE_CONTENTS="['hf_model']" \
ROLLOUT_MAX_NUM_SEQS=16 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.4 \
RAY_IFACE=bond0 \
NCCL_SOCKET_IFNAME=bond0 \
GLOO_SOCKET_IFNAME=bond0 \
NCCL_IB_DISABLE=1 \
TOTAL_TRAINING_STEPS=10 \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/megatron/run_megatron_c5p.sh --local
```

# Megatron-VERL 训练启动命令

本文是当前仓库中 4B C5P 模型的可复用启动说明。入口脚本默认执行一个安全的诊断运行：

- 单机 4 张 H200，Megatron TP=4、PP=1、DP=1；
- 训练前先评测 10 个 cameo22 样本；
- 训练 10 个 optimizer step；
- 每个训练 batch 为 32 个 prompt，每个 prompt 采样 8 个回答，即每步 256 个回答；
- 4 个 reward worker，按一张 GPU 一个 worker 分布结构奖励模型。

这组默认值用于验证通信、模型加载、reward 和训练主循环，不等同于生产超参数。生产运行请按本文最后的“放大到正式训练”部分逐项放宽长度和步数。

## 1. 推荐启动方式

在可以访问共享存储并且安装了 rjob 客户端的开发机上执行：

~~~bash
cd /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo
bash examples/grpo_trainer/launch_megatron_4b_tp4_rjob.sh --submit-rjob
~~~

也可以显式写出本次诊断运行最关键的参数：

~~~bash
PPO_MINI_BATCH_SIZE=8 \
VLLM_ENABLE_PREFIX_CACHING=true \
VLLM_MAX_BATCHED_TOKENS=4096 \
VLLM_MAX_SEQS=8 \
VLLM_MAX_MODEL_LEN=2048 \
VLLM_GPU_UTIL=0.20 \
REWARD_WORKERS=4 \
FSDP_SIZE=4 \
TP=4 \
PP=1 \
GPU_PER_NODE=4 \
NNODES=1 \
REPLICAS=1 \
VAL_BEFORE_TRAIN=true \
VAL_MAX_SAMPLES=10 \
TOTAL_TRAINING_STEPS=10 \
LR_MAX=2e-6 \
LR_WARMUP_STEPS=1 \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/launch_megatron_4b_tp4_rjob.sh --submit-rjob
~~~

在已经进入 rjob worker、且共享目录已经挂载的容器里做本地调试时：

~~~bash
 MODEL_SIZE=27b GPU_PER_NODE=8 NNODES=1 REPLICAS=1 GEN_TP=2 VLLM_ENFORCE_EAGER=true TP=4 PP=1 FSDP_SIZE=2 USE_MEGATRON_FSDP=true VLLM_MAX_SEQS=16 VLLM_MAX_BATCHED_TOKENS=16384 RAY_IFACE=bond0 NCCL_SOCKET_IFNAME=bond0 GLOO_SOCKET_IFNAME=bond0 NCCL_IB_DISABLE=1 TOTAL_TRAINING_STEPS=10 bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/run_megatron_c5p.sh --local
~~~



本地模式不会调用 rjob submit，而是直接执行同一套 Ray/Megatron 命令。开发机本身通常没有 /mnt/shared-storage-gpfs2 和 CUDA，因此不要在普通 Mac shell 中直接使用 --local，除非已经把路径和 CUDA 环境改成当前机器可用的路径。

入口脚本位置：

~~~text
/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/launch_megatron_4b_tp4_rjob.sh
~~~

它调用的两个底层文件是：

~~~text
examples/grpo_trainer/folding/run4b_grpo_c5p_Ngpu_grad256_magetron.sh
examples/grpo_trainer/rjob_train_c5p_4b_native_Megatron.sh
~~~

## 2. 入口脚本默认配置

| 类别 | 默认值 | 作用 |
| --- | --- | --- |
| 模型 | /mnt/shared-storage-gpfs2/ai4sreason2/zhanghan2/ckpts/checkpoint-33960 | 4B checkpoint |
| 训练集 | minx_lca06_hitv11topP20v1.jsonl | 训练数据 |
| 验证集 | verl-mupo/data/val.jsonl | cameo22 验证数据 |
| reward | examples/mupo/dplm2_reward_c5p.py | 自定义结构奖励 |
| TP/PP | 4/1 | 每个 Megatron 数据并行组使用 4 张卡 |
| world | 1 节点 × 4 GPU = 4 | 本次 smoke test 的总 GPU 数 |
| DP | 4 / (4×1) = 1 | TP 已经占满整个 world |
| Megatron-FSDP | false | DP=1 时没有必要启用 |
| rollout TP | 4 | vLLM rollout 的并行度 |
| train batch | 32 | 每步 prompt 数 |
| rollout_n | 8 | 每个 prompt 的采样数 |
| gradient responses | 32×8=256 | 每个 optimizer step 的回答数 |
| PPO mini batch | 8 | actor 更新时的 mini batch |
| response 长度 | 256 | 诊断值，故意限制显存和运行时间 |
| token budget | 2048 / GPU | actor 和 ref 的动态 token 上限 |
| vLLM | util .20，batched tokens 4096，seqs 8 | 保守显存设置 |
| reward workers | 4 | 一张可见 GPU 一个 reward actor |
| 验证 | 训练前 10 个样本 | VAL_BEFORE_TRAIN=true、VAL_MAX_SAMPLES=10 |
| 训练步数 | 10 | TOTAL_TRAINING_STEPS=10 |

所有值都可以在命令前用同名环境变量覆盖。入口脚本会把变量传给 folding 包装脚本，包装脚本再传给 rjob 的每个 replica。

## 3. rjob 镜像和 Python 环境

### 3.1 基础镜像和硬件

当前开发机上验证过的 rjob 镜像标签是：

~~~text
registry.h.pjlab.org.cn/ailab-ai4sdata/modelscope-swift:ubuntu22.04-cuda12.8.1-py311-torch2.10.0-vllm0.17.1-modelscope1.34.0-swift4.1.0_esm_dplm
~~~

标签中的 vllm0.17.1 是镜像原始标记；启动脚本在每个 replica 内从共享 wheel 缓存安装 vLLM 0.18.0，因此实际训练进程使用的是 0.18.0。

已检查的运行时：

~~~text
Python       3.11.11
PyTorch      2.10.0+cu128
GPU          NVIDIA H200，约 143771 MiB/卡
NVIDIA drv   595.71.05
Ray          2.54.0
Transformers 5.3.0
~~~

实际由 wheel 缓存安装或确认过的 Python 包版本如下（dill、pylatexenc 和 tensorboard 在基础镜像中已存在时，pip 会保留镜像版本；其余包由启动器按下面的要求安装）：

| 包 | 版本/要求 | 来源 |
| --- | --- | --- |
| vllm | 0.18.0 | 共享 wheel，覆盖镜像中的 0.17.1 |
| tensordict | 0.10.0 | 共享 wheel |
| pyvers | 0.2.3 | 共享 wheel |
| codetiming | 1.4.0 | 共享 wheel |
| torchdata | 0.11.0 | 共享 wheel |
| TransferQueue | 0.1.8 | 共享 wheel |
| Megatron-Bridge | 0.4.2 | 共享 wheel，当前兼容版本 |
| nvidia-modelopt | 0.46.0 | 共享 wheel |
| pulp | 3.3.2 | 共享 wheel |
| dill | 镜像中观测为 0.3.8（缓存另有 0.4.1） | 以 worker 实际 import 结果为准 |
| pylatexenc | 镜像中观测为 2.10（缓存另有 2.11） | 以 worker 实际 import 结果为准 |
| tensorboard | 镜像中观测为 2.20.0（缓存另有 2.21.0） | 以 worker 实际 import 结果为准 |

检查实际版本时应在 rjob worker 内执行 pip show，而不是只看开发机的虚拟环境；每个 replica 都会重新运行安装命令。

### 3.2 共享 wheel 缓存

默认缓存目录：

~~~text
/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-deps/wheels-py311-cu128
~~~

rjob 脚本在每个 replica 执行下面这类离线安装；没有联网依赖：

~~~bash
python3 -m pip install --no-index --no-deps \
  --find-links=/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-deps/wheels-py311-cu128 \
  vllm==0.18.0 tensordict==0.10.0 pyvers codetiming dill pylatexenc tensorboard \
  torchdata 'TransferQueue==0.1.8'
~~~

Megatron 相关的兼容栈使用以下 wheel：

~~~text
megatron_bridge-0.4.2-py3-none-any.whl
nvidia_modelopt-0.46.0-py3-none-any.whl
pulp-3.3.2-py3-none-any.whl
~~~

安装时使用 no-deps 和 ignore-requires-python，是因为当前 Python 3.11 镜像中的 wheel 元数据声明与实际可用环境不完全一致。当前代码针对 Megatron-Bridge 0.4.2 做过验证；不要在没有重新验证的情况下把 0.4.2 换成缓存中的 0.5.1。

启动后可在 worker 日志中确认：

~~~text
Megatron-Bridge package is present; verl will apply the MCore compatibility shim
~~~

### 3.3 代码兼容补丁

Megatron-Bridge 0.4.x 与本仓库当前 MCore 版本存在接口、MTP 默认值以及 Qwen3.5 并行度检查差异。下面四个文件必须和训练脚本来自同一份代码，不能只同步 shell 文件：

~~~text
verl/utils/megatron_utils.py
verl/workers/engine/megatron/transformer_impl.py
verl/models/mcore/bridge.py
verl/models/mcore/megatron_bridge_patch.py
~~~

补丁的核心作用是：

1. 未启用 MTP 时把 transformer config 的 mtp_num_layers 固定为 0；
2. 在 actor 初始化阶段也应用 MTP 后处理；
3. 为 Bridge 0.4.x 缺失的 MCore API 提供兼容实现。
4. 自动移除 Bridge 0.4.x 对 Qwen3.5 的过严 `TP <= num_query_groups` 检查，交给
   Megatron Core 校验合法的整除关系。因此 27B 模型的
   `num_query_groups=4, TP=8` 不需要修改 checkpoint 配置。

`verl/models/mcore/bridge.py` 在导入 Megatron-Bridge 后会自动调用
`megatron_bridge_patch.py`。该补丁是幂等的；Bridge 新版本已经删除该检查时会自动跳过，
不需要每次申请 rlaunch/rjob 或重新安装 wheel 后手工编辑 `site-packages`。

如果只把启动脚本复制到开发机、没有同步上述 Python 文件，常见结果是 MCore 初始化时报
label/mtp 或 `TP size ... num_query_groups ...` 错误，或者 Hydra 参数看起来正确但进程在模型加载阶段退出。

### 3.4 Python 路径和动态库

rjob 命令会设置以下路径（具体根目录由 ROOT、TOKPRO_ROOT、DPLM_ROOT 覆盖）：

~~~text
PYTHONPATH=
  ROOT
  ROOT/examples/mupo
  TOKPRO_ROOT/dplm2
  DPLM_ROOT/src
  DPLM_ROOT/vendor/openfold
LD_LIBRARY_PATH=/usr/local/nvidia/lib64（若调用方未设置）
PYTORCH_ALLOC_CONF=expandable_segments:True
~~~

结构 reward 还需要这些共享路径：

~~~text
TOKPRO_ROOT=/mnt/shared-storage-user/ai4sreason/wangaoran/Tok-PRO
DPLM_ROOT=${TOKPRO_ROOT}/external/dplm
STRUCT_TOKENIZER=/mnt/shared-storage-user/ai4sreason/wangaoran/airkingbd_struct_tokenizer_local_path_20260510
TMALIGN_BIN=.../cameo22/.../bin/TMalign
PLUGIN=/mnt/shared-storage-user/ai4sreason/zhanghan2/test_esm/dplm/rest
~~~

启动器会在提交前检查模型、数据、reward、插件、tokenizer 和 TMalign 路径是否存在；rjob worker 内也会再次检查。

## 4. Megatron、Ray 和 rjob 的执行关系

执行顺序如下：

1. 入口脚本计算 world、TP、PP，并检查 world 能被 TP×PP 整除；
2. folding 脚本创建唯一的输出目录，导出所有训练和网络变量；
3. rjob 为每个 replica 安装完全相同的 wheel；
4. 每个 replica 启动 Ray node；共享输出目录上的原子目录锁选出一个 head/trainer；
5. head 等待 Ray 节点全部存活，准备 train.jsonl/val.jsonl；
6. head 用显式的 HEAD_IP:RAY_PORT 启动 verl.trainer.main_ppo；
7. 训练结束后把退出状态原子写入 training.done，所有 replica 只清理本次 Ray session。

Ray 使用显式地址而不是 address=auto。原因是健康检查客户端调用 ray.shutdown() 后可能删除 discovery 文件，导致 head 仍存活但 trainer 用 auto 找不到集群。

rjob 的关键资源参数由 4B 原生 launcher 设置：

~~~text
--gpu=GPU_PER_NODE
-P REPLICAS
--gang-start=true
--host-network=false（4-GPU smoke；GPU_PER_NODE=8 时才默认 true）
gpfs1 -> /mnt/shared-storage-user/ai4sreason
gpfs2 -> /mnt/shared-storage-gpfs2/ai4sreason2
~~~

平台 admission webhook 当前只允许 `--gpu=8` 的 task 使用 hostNetwork。若给 4-GPU 任务强制设置 `--host-network=true`，rjob 会在提交阶段直接报 `hostNetwork is only allowed for 8 GPU tasks`，训练程序不会启动。当前 launcher 通过 `RJOB_HOST_NETWORK` 自动选择：4 GPU 为 `false`，8 GPU 为 `true`；如平台策略不同可以显式覆盖，但不应在 4-GPU 任务上覆盖为 `true`。

不要在脚本中使用全局 ray stop --force；那会杀掉同一 worker 上的其他 Ray 任务。当前脚本只根据本次 session 目录清理自己启动的进程。

## 5. 为什么 cuda:0 显存更高

结论：是 reward worker 数量和设备分配造成的，而不是 TP=4 本身失效。

刚才那次 4B 调试运行的环境里明确设置了：

~~~text
REWARD_WORKERS=1
~~~

日志同时出现了类似信息：

~~~text
reward_workers=1
RewardLoopWorker ... assigned custom reward to cuda:0
~~~

因此只有一个 reward actor，它加载 DPLM2/OpenFold 结构评分模型并落在 cuda:0；其余 GPU 没有对应的 reward decoder，cuda:0 多出约 6–8 GiB 是预期现象。VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1 只负责让“已有的 worker”按槽位轮询设备，不会把一个 worker 自动复制成四个。

当前实现中 reward actor 不申请 Ray GPU resource，所以还需要：

~~~text
RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1
VERL_CUSTOM_REWARD_TORCH_THREADS=1
~~~

本入口脚本默认 REWARD_WORKERS=4。四个 worker 会按 cuda:0、cuda:1、cuda:2、cuda:3 分布，通常能消除单卡偏高；代价是每张卡都会多一个 reward 模型副本，四卡总显存占用会一起上升。不要在 4 张卡上盲目设置 16：那表示每张卡可能有多个 decoder，虽然吞吐更高，但总显存和 CPU 压力也更大。

在 64 GPU（8 节点 × 8 GPU）生产任务中，通常从 REWARD_WORKERS=64 开始，再依据 CPU、显存和 reward 吞吐调小。若调小，必须接受 worker 到 GPU 的轮询可能不完全均匀。

## 6. 输出文件和监控

默认输出目录类似：

~~~text
/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/debug-4b-tp4-10step-YYYYmmdd-HHMMSS
~~~

重点文件：

| 文件 | 含义 |
| --- | --- |
| train.log | head/trainer 主日志 |
| replica-*.log | 非 head replica 日志 |
| gpu_metrics-*.csv | 每 15 秒采集的 GPU 指标 |
| validation/0.jsonl | 训练前评测结果 |
| validation/10.jsonl | 第 10 步评测结果 |
| rollouts/1.jsonl … rollouts/10.jsonl | 每个训练 step 的 rollout |
| training.done | 主进程退出状态，0 表示成功 |
| data/train.jsonl、data/val.jsonl | 预处理后的数据 |

提交后在开发机查看目录：

~~~bash
tail -f /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/debug-4b-tp4-10step-*/train.log
grep -E 'global step|step [0-9]+/|validation|update_actor|update_weights|ERROR|Traceback' \
  /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/debug-4b-tp4-10step-*/train.log
~~~

worker 内查看显存：

~~~bash
nvidia-smi
tail -f /path/to/output/gpu_metrics-*.csv
~~~

正常完成的判断条件：

1. training.done 内容为 0；
2. validation/0.jsonl 有 10 行；
3. validation/10.jsonl 有 10 行；
4. rollouts 目录有 10 个 step 文件；
5. 日志进度达到 10/10，且没有 OOM、NCCL 或 Ray fatal error。

W&B offline 退出时可能出现 wandb BrokenPipeError 的 atexit warning。只要 training.done 为 0、训练进度完整，这通常是 W&B teardown 噪声，不是训练失败。

提交端还可能看到 `VERL_QWEN35_EAGER_KERNELS failed: ModuleNotFoundError("No module named 'transformers'")`。旧脚本会在 rjob CLI 所在的开发机进程中提前加载 sitecustomize，而开发机未必安装 transformers；这不是 worker 训练错误。当前 launcher 已在提交端将该开关置 0，并在 rjob 容器内显式置 1。若仍看到该行，应检查是否使用了旧版本脚本或手工在外层 export 了该变量。

## 7. 一次已完成运行的参考结果

此前已经完成过一轮 10-step、训练前 10 样本评测。那一轮为了定位 cuda:0 显存问题，故意使用了 REWARD_WORKERS=1；下面的数值是运行记录，不是本入口脚本的性能承诺。

~~~text
输出：/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/debug-4b-tp4-val10-10step-b-20260901-1545
training.done=0
validation/0.jsonl=10 行
validation/10.jsonl=10 行
rollouts/1.jsonl … rollouts/10.jsonl
~~~

训练前 reward mean@1 为 0.1607668758，训练第 10 步为 0.1466467978。对应的 token_acc 从 0.0130173 变为 0.0105783，TM-align 从 0.140452 变为 0.127525。样本只有 10 个，且 6/10 个目标长度超过诊断运行的 256 token 上限，因此不能据此判断正式训练是否退化；它主要证明了 eval-before-train、10 步主循环和结果写盘链路是通的。

该次首步计时约为：

~~~text
gen            258.149 s
old_log_prob    31.279 s
update_actor    57.316 s
update_weights   3.903 s
step           350.772 s
~~~

这里的 gen 包含 rollout 生成以及随后释放/休眠 rollout replica 的操作；update_actor 是 actor 的完整 PPO 更新调用。若要细分这些阶段，需要在对应函数内部再加 timer，原始 VERL 只提供外层汇总计时。

## 8. 放大到正式 4B 训练

建议先保留 TP=4 和 REWARD_WORKERS=4，只逐步放大序列长度：

~~~bash
MAX_RESPONSE_LENGTH=6784 \
PPO_MAX_TOKEN_LEN_PER_GPU=8192 \
LOG_PROB_MAX_TOKEN_LEN_PER_GPU=8192 \
VLLM_MAX_MODEL_LEN=8192 \
VLLM_MAX_BATCHED_TOKENS=8192 \
VLLM_MAX_SEQS=8 \
VLLM_GPU_UTIL=0.25 \
VAL_MAX_SAMPLES=-1 \
VAL_BEFORE_TRAIN=true \
TOTAL_TRAINING_STEPS=1000 \
REWARD_WORKERS=4 \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/launch_megatron_4b_tp4_rjob.sh --submit-rjob
~~~

若用 total_epochs 推导步数，可以不设置 TOTAL_TRAINING_STEPS；短运行则必须保证 LR_WARMUP_STEPS 小于总步数。入口脚本默认 LR_WARMUP_STEPS=1，生产任务应根据总步数重新设定。

多个任务同时运行时，为每个任务指定不同的 JOB_NAME、OUTPUT_DIR 和 RAY_PORT。例如：

~~~bash
JOB_NAME=rl-4b-exp-a \
OUTPUT_DIR=/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/rl-4b-exp-a \
RAY_PORT=6411 \
bash /mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo/examples/grpo_trainer/launch_megatron_4b_tp4_rjob.sh --submit-rjob
~~~

## 9. 常见问题

| 现象 | 原因/处理 |
| --- | --- |
| main_ppo.py: unrecognized arguments | 使用了错误的 Hydra 配置；必须是 config-path=config、config-name=ppo_megatron_trainer.yaml，并确认 PYTHONPATH 指向同一份 verl |
| NCCL_CROSS_NIC 或其他变量未绑定 | 在 set -u 下所有可选网络变量都要用默认空值；当前入口已初始化 |
| rjob webhook 拒绝 hostNetwork | 4-GPU task 必须使用 `RJOB_HOST_NETWORK=false`；只有 `--gpu=8` 才能使用 true |
| Could not find any running Ray | 检查 host-network、RAY_IFACE、HEAD_IP:RAY_PORT；不要依赖 address=auto |
| MTP/label 为 None 或 MCore API 缺失 | 同步第 3.3 节的三个兼容补丁，并使用 Bridge 0.4.2 |
| cuda:0 明显高于其他卡 | 检查 REWARD_WORKERS 和 RewardLoopWorker 的 assigned device；4 卡建议设为 4 |
| OOM | 先降低 VLLM_GPU_UTIL、MAX_BATCHED_TOKENS、MAX_RESPONSE_LENGTH 和 token budget，再检查是否有其他任务占卡 |
| 训练只打印 pip 安装就退出 | 查看 train.log 和 training.done；确认底层 launcher 真的收到 --local 或 --submit-rjob，且路径存在 |
| rjob 的 Kubernetes forbidden warning | 若 user command 的 exit status 和 training.done 正常，通常只是平台上报权限噪声 |
