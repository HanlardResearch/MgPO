# MgPO: Mutant Group Policy Optimization

MgPO（Mutant Group Policy Optimization）是面向蛋白质结构生成强化学习的
分组策略优化算法。本仓库基于 [verl](https://github.com/verl-project/verl)，将
进化搜索得到的结构突变体作为补充训练信号，并通过结构空间分组避免“只保留
全局高分样本”导致的结构多样性坍缩。

当前实现针对 DPLM-2 的离散结构 token：给定固定的氨基酸序列，模型生成包含
推理文本和 DPLM-2 结构轨迹的 completion；MgPO 在不改变序列的前提下搜索、
解码并评价多个候选结构，再把其中一部分作为突变体训练样本。论文草稿中的
算法、消融定义和默认预算与本仓库实现保持一致；论文中的后端对比属于搜索
诊断，不应当解读为九个独立的 RL 目标。

## 核心思想

### 为什么在 LFQ 结构 token 空间突变

DPLM-2 的 lookup-free quantization（LFQ）使用 13 个独立二值变量表示每个
残基的结构 token，因此词表大小为 `8192 = 2^13`。整数 token `z_i` 与其
13 位表示是等价的：

```text
b_ik = 1[e_ik > 0],       z_i = sum_k 2^k b_ik
z'_i = z_i XOR m_i,        m_i in {0, ..., 8191}
```

这给进化搜索提供了三个实用性质：

- 任意 13 位模式都是模型词表中的合法 token，XOR/bit-flip 不需要额外码本；
- bit Hamming distance 可以在昂贵的结构解码前用于去重、聚类和多样性选择；
- 几何实现交给训练好的 IPA decoder，避免直接扰动 Cartesian 坐标造成非法局部几何。

LFQ 距离只是 proposal、分组和 off-policy proxy，**不是物理 RMSD/TM-score
度量**。每个最终候选仍必须解码并由结构 reward（默认 lDDT-CA 及其组合）评价。

### 一个 MgPO 更新步

对每个 prompt，默认固定以下数据流：

| 数据块 | 数量 | 用途 |
| --- | ---: | --- |
| policy anchors | 8 | 从 `pi_theta_old` 采样，使用原生 TOPR/GRPO 分支训练 |
| evolutionary mutants | 56 | 7 代 × 每代 8 个；全部用于分组统计，不直接全部训练 |
| selected mutant representatives | 24 | 3 组 × 每组 8 个，进入突变体损失 |
| actor batch | 32 | 8 anchors + 24 mutants，固定形状 |

步骤如下：

1. 从旧策略采样 8 个 anchor，并记录其结构 token 路径。
2. 运行默认的 Batch-Cluster QD：每代先在 token 空间生成便宜候选，再压缩并
   只对 8 个有效、唯一候选进行结构评价；连续 7 代累计得到 56 个突变体。
3. 对完整的 56 个突变体计算归一化 LFQ 距离矩阵，用**不读取 reward**的平衡
   k-medoids 分成 3 组；每组至少保留 8 个成员。
4. 每组按 reward 四分位区间各取 2 个代表，共 8 个。medoid 和高 reward 样本
   优先，其余槽位按覆盖增益、多样性和组内质量的加权分数贪心填充：

   ```text
   Score = 0.55 * coverage_gain + 0.30 * diversity + 0.15 * quality
   ```

   因此代表集同时包含负优势、接近基线和正优势样本，而不是 elite-only
   behavior cloning。

5. 用完整分组（压缩前的所有成员）计算组内相对优势。设组均值为 `b_g`，全体
   突变体 reward 标准差为 `s_M`，则代表 `i` 的优势为：

   ```text
   A_i^M = (R_i - b_g) / (s_M + epsilon)
   ```

   anchor 继续使用 prompt-group 的原生 GRPO/TOPR advantage。
6. 根据四个组（anchor + 3 个 mutant groups）的均值计算 softmax 组权重，设置
   `w_min = 0.2`。每组权重不低于 0.2，且四组权重之和为 4，避免低均值结构
   家族被整体丢弃。
7. 对突变体计算 root-anchor 与最近 anchor 的距离代理：

   ```text
   delta_i = 0.75 * d(mutant_i, root_anchor_i)
           + 0.25 * min_a d(mutant_i, anchor_a)
   q_i     = exp(-kappa * delta_i)
   ```

   `q_i` 不是 `pi_theta / mu` 的真实 importance ratio。实现默认只记录该诊断量；
   设置 `MGPO_USE_PSEUDO_IMPORTANCE=true` 时，才会对负优势突变体应用论文中的
   distance-calibrated attenuation。
8. 对固定的 32 行 actor batch 反向传播。anchor 分支使用 PPO/TOPR ratio、dual
   clipping 和可选 KL；mutant 分支使用带组权重/优势的序列 NLL，且不复用
   anchor rollout likelihood 作为突变行为策略。

## 目标函数与实现对应关系

令 `ell_bar_theta(y|x)` 为 completion 的 sequence-average log likelihood。实现
中的核心形式可以概括为：

```text
L_MGPO = mean(
    anchor_TOPR_loss(A_a, rho_a, W_0)
    + lambda_mutant * mutant_weight_i * A_i^M * (-ell_bar_theta(i|x))
)
```

其中默认 `lambda_mutant = 0.003`（配置名
`actor_rollout_ref.actor.policy_loss.mupo_mutant_loss_weight`）。突变体由搜索
合成，没有可追踪的行为策略概率，所以该项是有意设计的加权序列学习信号，
不是无偏的 off-policy policy-gradient estimator。

主要代码位置：

| 功能 | 文件 |
| --- | --- |
| LFQ 距离、k-medoids 分组、四分位代表选择、9 种搜索后端 | [`verl/trainer/ppo/mupo.py`](verl/trainer/ppo/mupo.py) |
| rollout 后构造 8 + 24 固定 actor batch、汇总 metadata/diagnostics | [`verl/trainer/ppo/ray_trainer.py`](verl/trainer/ppo/ray_trainer.py) |
| anchor TOPR、mutant weighted sequence loss、ratio cap/dual clipping | [`verl/trainer/ppo/core_algos.py`](verl/trainer/ppo/core_algos.py) |
| MgPO 配置字段与默认值 | [`verl/trainer/config/algorithm.py`](verl/trainer/config/algorithm.py)、[`verl/trainer/config/ppo_trainer.yaml`](verl/trainer/config/ppo_trainer.yaml) |
| DPLM-2 reward 与数据预处理 | [`examples/mupo/dplm2_reward_c5p.py`](examples/mupo/dplm2_reward_c5p.py)、[`examples/mupo/prepare_dplm2_jsonl.py`](examples/mupo/prepare_dplm2_jsonl.py) |
| 多节点 Megatron/vLLM/rjob 入口 | [`examples/grpo_trainer/mgpo/run_mgpo_megatron_c5p-align.sh`](examples/grpo_trainer/mgpo/run_mgpo_megatron_c5p-align.sh) |
| 4B 固定约束的生产封装 | [`examples/mupo/rjob_train_mgpo.sh`](examples/mupo/rjob_train_mgpo.sh) |
| CUDA-free 合约 smoke test | [`examples/mupo/mgpo_contract_smoke.py`](examples/mupo/mgpo_contract_smoke.py)、[`tests/trainer/ppo/test_mupo.py`](tests/trainer/ppo/test_mupo.py) |

## 安装与最小检查

本仓库继承 verl 的 GPU/Ray/Megatron 依赖；仅运行算法合约测试不需要 CUDA、vLLM
或模型 checkpoint：

```bash
git clone git@github.com:HanlardResearch/MgPO.git
cd MgPO
git submodule update --init --recursive
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install -r requirements-mupo.txt

python -m py_compile \
  verl/trainer/ppo/mupo.py \
  examples/mupo/mgpo_contract_smoke.py \
  tests/trainer/ppo/test_mupo.py
python examples/mupo/mgpo_contract_smoke.py
pytest -q tests/trainer/ppo/test_mupo.py
```

结构 reward 运行还需要 DPLM-2/Tok-PRO、结构 tokenizer、TMalign、训练数据和
Megatron-Bridge wheel；这些路径由 launcher 的环境变量传入，不随仓库发布。

## 启动 MgPO

### 1. 直接使用多节点 Megatron launcher（推荐入口）

具体查看:MgPO/examples/grpo_trainer/mgpo/运行指令.md


`run_mgpo_megatron_c5p-align.sh` 已经固定 MgPO 所需不变量：

```text
MUPO_ENABLED=true
MUPO_OBJECTIVE=mgpo
MUPO_STRATEGY=BatchCluster-QD
MUPO_ANCHOR_ONLY=false
POLICY_LOSS_MODE=mgpo
ROLLOUT_N=8
MGPO_GENERATIONS=7
MGPO_MUTANTS_PER_GENERATION=8
```

提交 rjob（默认 `MODEL_SIZE=27b`、TP=8；请先确认共享存储路径和镜像可用）：

```bash
ROOT=/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo \
MODEL_SIZE=27b \
MODEL_PATH=/path/to/qwen3.5-27b-checkpoint \
TRAIN_DATASET=/path/to/train.jsonl \
VAL_DATASET=/path/to/val.jsonl \
REWARD_FILE="$ROOT/examples/mupo/dplm2_reward_c5p.py" \
bash examples/grpo_trainer/mgpo/run_mgpo_megatron_c5p-align.sh --submit-rjob
```

4B 单节点调试/冒烟（先用 1-2 个 training steps）：

```bash
ROOT=/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo \
MODEL_SIZE=4b GPU_PER_NODE=4 NNODES=1 REPLICAS=1 TP=4 PP=1 GEN_TP=4 \
MODEL_PATH=/path/to/4b-checkpoint \
TRAIN_DATASET=/path/to/train.jsonl VAL_DATASET=/path/to/val.jsonl \
TOTAL_TRAINING_STEPS=2 TRAIN_BATCH_SIZE=1 SAVE_FREQ=-1 VAL_BEFORE_TRAIN=false \
bash examples/grpo_trainer/mgpo/run_mgpo_megatron_c5p-align.sh --local
```

`--local` 仍会执行完整训练命令，只是不经过 `rjob submit`；它适用于已经
准备好 Ray、vLLM、reward 依赖的 GPU 节点。提交前只打印资源和配置而不提交：

```bash
RJOB_DRY_RUN=1 MODEL_SIZE=4b GPU_PER_NODE=4 NNODES=1 REPLICAS=1 \
  bash examples/grpo_trainer/mgpo/run_mgpo_megatron_c5p-align.sh --submit-rjob
```

### 2. 4B BatchCluster-QD 封装

`examples/mupo/rjob_train_mgpo.sh` 为 Swift 风格的 4B 运行固定 `mgpo` 目标、
8 个 rollout、7×8 突变预算以及 `BatchCluster-QD` 后端：

```bash
OUTPUT_DIR=/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs/mgpo-4b-$(date +%Y%m%d-%H%M%S) \
TRAIN_BATCH_SIZE=1 TOTAL_TRAINING_STEPS=2 SAVE_FREQ=-1 VAL_BEFORE_TRAIN=false \
bash examples/mupo/rjob_train_mgpo.sh
```

### 常用调参项

所有变量都可以通过环境变量覆盖。修改搜索/训练预算时，请保持固定 actor
batch 的约束和显存上限：

| 变量 | 默认值 | 含义 |
| --- | ---: | --- |
| `MGPO_MUTANT_LOSS_WEIGHT` | `0.003` | mutant sequence loss 系数 |
| `MGPO_USE_PSEUDO_IMPORTANCE` | `false` | 是否应用负优势突变的距离衰减 |
| `MGPO_RATIO_LOG_CAP` | `4.0` | anchor ratio 的 log 截断 |
| `MICRO_BATCH` | `1` | 每 GPU 动态 micro-batch |
| `PPO_MAX_TOKEN_LEN_PER_GPU` | `8192` | actor 动态 token 上限 |
| `ROLLOUT_GPU_MEMORY_UTILIZATION` | `0.35` | vLLM 显存利用率 |
| `TOTAL_TRAINING_STEPS` | 空 | 设置正整数可做短 smoke |

## 运行日志与验收指标

每个 prompt 的 MGPO 更新必须满足：

- `pool_size = 56`，`selected_size = 24`，且 56 个突变体唯一；
- 三个结构组均至少有 8 个成员；
- actor batch 固定为 32 行（8 anchors + 24 mutants）；
- 四个组权重均不低于 0.2，权重和为 4；
- loss、距离、reward 和 invalid-rate 均为有限值。

训练输出会记录 `mgpo/pool_size`、`mgpo/selected_size`、
`mgpo/group_weight_sum`、`mgpo/pseudo_ratio_mean`、突变体比例、
child-parent reward delta、LFQ 距离、bit entropy，以及 expensive/cheap
proposal 数量。开始大规模运行前，建议先用单 prompt、1-2 steps 检查这些指标
和 56 次结构 reward 评价是否出现。

## 变异阶段的 GPU 空转、功率与吞吐量

### 为什么变异时 GPU 会空转

当前实现把 `_evolve_mgpo_batch` 同步地插在 rollout 和 actor update 之间。一个
训练 step 的时序大致是：

```text
rollout GPU -> anchor canonicalize
            -> 7 × (CPU proposal/mutation -> structural reward)
            -> CPU grouping/representative selection
            -> actor/ref GPU forward + backward
```

因此变异阶段看到部分或全部训练 GPU 利用率很低是预期现象，不一定是 CUDA
故障：

1. Batch-Cluster QD 的候选生成、C5 canonicalization、去重、LFQ 距离和 survivor
   selection 主要在 driver/CPU 上运行；当前 7 代是串行推进的，下一代必须等待
   上一代 reward 返回。
2. 每代 8 个突变体会被合并后送入 `_score_mgpo_batch`，但结构 reward 同时包含
   DPLM-2 解码和 TMalign。TMalign/文件与进程调度可能是 CPU 或 I/O 瓶颈，不能
   假设整个 reward 时间都在 GPU 上执行。
3. colocated `RewardLoopWorker` 默认不向 Ray 声明 GPU 资源；代码通过
   `VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1` 将 CUDA reward worker 轮询绑定到本地
   GPU。每个 worker 内的结构 scorer 有线程锁，以避免 decoder 非线程安全，这会
   保护正确性但限制单 worker 并发。
4. `_evolve_mgpo_batch` 的等待时间不属于 `timing_s/gen`；它被包含在
   `timing_s/step` 中，同时单独记录 MGPO phase metrics。因此只看 rollout 或
   actor 的 GPU 利用率会低估变异造成的 step 延迟。

### 先定位瓶颈，再调参

每个 step 应同时查看以下指标：

| 指标/文件 | 含义 |
| --- | --- |
| `mgpo/mutation_build_seconds` | CPU proposal、解析、去重和变异构造时间 |
| `mgpo/evolution_reward_seconds` | anchor 重评分 + 7 代结构 reward 时间 |
| `timing_s/step` | 完整 step 墙钟时间，包含变异阶段 |
| `timing_s/gen`、`timing_s/update_actor` | rollout 与 actor 更新时间，用于和变异耗时比较 |
| `gpu_metrics-*.csv` | 每 15 秒采集的功耗、GPU 利用率、显存和时钟 |

一个简单的判断方法是：若 `mutation_build_seconds` 占主导，增加 GPU 数量不会
解决问题；若 `evolution_reward_seconds` 占主导，则应优先优化 reward worker、
批处理和 TMalign；若两者都不大但 GPU 仍低利用率，应检查 Ray/NCCL 同步、数据
传输和 actor batch 的动态 token 上限。15 秒采样可能漏掉短 kernel，结论应和
phase timer 结合。

```bash
# 观察 MGPO 代际进度和 phase 计时
grep -E '\[MGPO\]|mutation_build_seconds|evolution_reward_seconds|timing_s/' \
  "$OUTPUT_DIR"/train.log

# 观察逐卡功率/利用率（launcher 会持续写入该文件）
tail -f "$OUTPUT_DIR"/gpu_metrics-*.csv
```

### 当前版本可直接尝试的优化

按风险从低到高，建议使用短 smoke 对比 `step time`、有效结构 reward/s 和功率：

1. **跨 prompt 批处理。** 在显存允许时增大 `TRAIN_BATCH_SIZE`，让同一代的多个
   prompt 一起进入 `_score_mgpo_batch`；这通常比把单个 prompt 的 8 个样本拆得
   更细更容易填满 decoder。代价是 actor 的 32-row/prompt batch 和 reward 峰值
   显存同步增长。
2. **增加并均衡 reward workers。** `REWARD_WORKERS` 从每个可见 GPU 一个 worker
   开始试；`VERL_DISTRIBUTE_CUSTOM_REWARD_GPUS=1` 会将自定义 CUDA reward 轮询
   到各卡。worker 太少会让单卡成为热点，太多则会复制 decoder、耗尽显存并增加
   CPU 调度开销。不要盲目把 worker 数设为 GPU 数的数倍。
3. **调节结构评分的 CPU 并发。** `DPLM2_TMALIGN_WORKERS` 和 `RAY_NUM_CPUS`
   应匹配实际 CPU 配额；TMalign 进程过多会争抢 CPU、I/O，反而拉长 reward
   phase。`DPLM2_DECODE_CACHE_SIZE` 可减少重复目标/结构解码，但必须监控 host
   memory 和 CUDA memory。
4. **提高单次 rollout 的有效工作量。** `VLLM_ASYNC_SCHEDULING=true`、
   `ROLLOUT_MAX_NUM_BATCHED_TOKENS`、`ROLLOUT_MAX_NUM_SEQS` 和
   `ROLLOUT_GPU_MEMORY_UTILIZATION` 主要改善 rollout，不会消除同步变异空档；
   调高前要确认 KV cache、wake-up 和显存稳定性。
5. **让 actor update 更饱满。** `MICRO_BATCH`、
   `PPO_MAX_TOKEN_LEN_PER_GPU` 和 `LOG_PROB_MAX_TOKEN_LEN_PER_GPU` 只影响
   actor/ref forward；若 `timing_s/update_actor` 中 GPU 利用率长期偏低，可在不
   OOM 的前提下提高 token cap 或 micro-batch。它们不能替代 reward 阶段优化。

### 功率与吞吐量的优化目标

变异等待时功率下降本身不是问题；真正应该优化的是单位有效工作量的成本。建议
同时报告：

```text
structures_per_second = evaluated_mutants / evolution_reward_wall_time
prompts_per_second    = prompts_per_step / timing_s/step
tokens_per_second     = valid_training_tokens / timing_s/step
energy_per_structure  ≈ average_power_w * evolution_reward_wall_time / evaluated_mutants
```

其中 `evaluated_mutants` 在默认配置下为每 prompt 56。对比实验应固定 prompt
数、7×8 结构评价预算和 reward 权重；否则提高吞吐量可能只是减少了搜索预算。
功率可以从 `gpu_metrics-*.csv` 的 `power_draw_w` 聚合，利用率从
`gpu_util_pct` 聚合，显存峰值则用于解释 OOM 或 worker 数上限。除非明确了解
集群策略，不建议直接修改 `nvidia-smi -pl`；功率上限变化可能影响时钟、稳定性
和其他任务配额。

### 中长期架构优化空间（当前未默认启用）

- **异步/双缓冲 evolution。** 在 actor 更新第 `t` 步时，CPU/Ray worker 预先构造
  第 `t+1` 步的 proposal，并把结构 reward 请求批量化；需要记录 policy/version
  和 anchor 快照，明确允许多大的 stale search，不能简单把同步循环改成后台线程。
- **独立 search/reward GPU 池。** 将 DPLM-2 decoder/TMalign worker 放到专用资源
  池，使训练 GPU 不必等待 CPU 评分；需要额外 GPU、跨节点传输和 Ray placement
  设计，适合 reward 时间已经明显支配 step 的场景。
- **代际级批量评分与多流解码。** 当前每代只评价 8 个候选，并按 generation
  等待 survivor selection。可以在保持 56 个样本和唯一性约束的前提下合并更多
  prompt 的评分请求，或为每个进程使用独立 decoder 实例；只有确认 decoder
  线程安全和显存余量后才应移除现有 scorer lock。
- **降低无效候选比例。** 通过更好的 token-space proposal、canonicalization
  缓存和 deterministic refill，减少 16 次重试与无效结构评分；必须保持 reward-
  blind proposal 和固定 56 个有效突变体的 MGPO 合约。

优化是否成功最终看 `timing_s/step`、有效结构 reward/s、GPU 平均功率和
`mupo/mutation_failed_prompt_fraction` 的联合变化，而不是只追求某一张 GPU 的
瞬时利用率。

## 设计边界与解读方式

- MgPO 的突变体来自进化搜索，不存在可直接记录的 `mu(y|x)`；距离 proxy 不是
  importance ratio，因此 mutant 分支不宣称无偏 off-policy policy gradient。
- LFQ Hamming distance 不保证与 RMSD、TM-score 单调对应；结构 reward 才是最终
  质量判断，距离主要服务于探索和分组。
- Batch-Cluster QD 是默认 evolutionary backend；Standard GA、Sequential QD、
  CAMP、QDPP、ISLE、AOPS、ELEX、MAPX 是保持 MgPO 下游分组/损失不变的后端消融。
- 论文中的 183-group、64-evaluation 曲线是搜索后端诊断，不能替代端到端 RL
  学习曲线，也不能单独证明 MgPO policy 的最终性能。

## 论文与引用

本实现对应论文草稿：**MGPO: Mutant Group Policy Optimization for
Structure-Diverse Protein Reinforcement Learning**
论文中的公式、算法 1/2、表 1/2 和后端消融是本 README 的技术依据；正式发表
版本和作者信息以论文页面为准。

```bibtex
@misc{mgpo2026,
  title  = {MGPO: Mutant Group Policy Optimization for Structure-Diverse Protein Reinforcement Learning},
  year   = {2026},
}
```

本项目的基础训练框架来自 [verl](https://github.com/verl-project/verl)。
