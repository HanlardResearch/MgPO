# Batch decode＋增量重评分（串行进化）

Last updated: 2026-09-22.

此配置启用 DPLM2 batch decode 与 canonicalization 修复行增量重评分，保留原来的串行 rollout→进化流程。已有八进程变异继续使用。本分支不包含异步流水线、old_log_prob 子集计算或 seed 编号修改。

## 使用

在已有可运行环境中，用新入口替换原来的 `run_mgpo_megatron_c5p-align.sh`；模型、数据、镜像、训练规模及其他参数继续由原环境提供：

```bash
bash examples/grpo_trainer/mgpo/run_mgpo_batch_incremental_megatron.sh --submit-rjob
# 已在训练容器中时使用 --local
```

新入口固定加载 `${ROOT}/examples/mupo/dplm2_plugins` 中本次归档的插件，避免仍使用共享盘旧插件。`ROOT` 必须指向计算节点也能访问的本分支检出目录；未设置时根据脚本位置推导。DPLM/Tok-PRO 源码、结构 tokenizer 权重、TMalign 和训练依赖仍由原环境提供，未把模型权重或依赖镜像上传到 GitHub。

| 开关 | 新入口默认值 | 用途 |
|---|---:|---|
| `DPLM2_DECODE_BATCH_SIZE` | 8 | 同链长合批上限 |
| `DPLM2_DECODE_MAX_PAIR_TOKENS` | 1000000 | 限制每批 B×L²；超长单条仍独立运行 |
| `DPLM2_DECODE_COMPILE` | 1 | 沿用 compile |
| `DPLM2_DECODE_CACHE_SIZE` | 1024 | 复用预测/参考坐标 |
| `DPLM2_TMALIGN_WORKERS` | 16 | 每 reward worker 的 TMalign 并发 |
| `VERL_REWARD_STRUCTURE_COST_POWER` | 2 | 按蛋白组 L² 平衡 reward 分配，返回时恢复原行序 |
| `MGPO_INCREMENTAL_ANCHOR_RESCORE` | true | 只重评被 canonicalization 修改的行 |

这些默认值均可通过同名环境变量覆盖。数据类/YAML 的增量评分默认仍为 false，只有明确启用才改变其他训练任务的评分流程。进化入口仍全量评分；每代新候选正常评分。增量评分仅适用于按行独立、可复用同一批次刚得到的奖励；缺失奖励或schema变化时退回全量，不跨step复用旧奖励。

显存优化包括按链长控制批量、单条复用scalar路径、裁剪并复制CPU缓存数组、请求内复用allocator并在请求结束时释放。分区/显存处理是此次对照共同使用的基础，不能将它们再加算到两项联合收益中。

## 已完成验证及计时范围

2026-09-21，8×H200、同一节点与相同GPU UUID；256 prompts×8 anchors、七代×8 mutants、8 reward workers/8 mutation processes。checkpoint33960；actor/rollout TP1、PPO minibatch256、microbatch1、token budget16384；vLLM max_num_seqs32/max_num_batched_tokens32768/memory0.5/eager=false，actor flash attention。**新入口只设置优化开关，不自动将其他训练参数改成这些实测参数。**

| 第2/3步平均墙钟 / 秒 | scalar＋全量重评 | batch＋增量重评 | 时间减少 |
|---|---:|---:|---:|
| 七代进化 | 269.75 | 214.67 | 20.42% |
| 模型生成＋初评＋进化等 | 404.44 | 337.44 | 16.57% |
| 完整 RL 步 | 897.11 | 827.15 | 7.80% |

三行是包含关系，不能相加。完整RL包含old_log_prob、PPO、权重同步和保存，排除启动加载与最终validation。每组3步、首步单列，主结果只用后2步；固定顺序A→C→B，B不同allocation/时段，共享已有编译缓存，不是长期统计结论。异步C完整RL为937.13秒，本次没有纳入该实现。

A/C run：`matched-ab-20260921-065137`；B run：`matched-b-20260921-090131`。共同替代环境Python3.12/Torch2.10+cu129/vLLM0.18/TE2.16.1/flash-attn2.8.3，同事原Python3.11/CUDA12.8镜像不可访问。这是同事参数在共同替代环境内的对照，不是原镜像完全复现。

实验基线commit `15654e7713eeefd5b1432c03b41157c3dd181c25`，实际RL冻结源码包SHA256 `d2d03d3da41a7910b93768c274ad8392cec3d43352a294b9f605f0f01140e0cb`。本分支移植已验证的串行功能，不复制实验包中的异步实现/计时和环境兼容补丁；上述数字来自实验包B串行路径，并非本次Git提交重新跑出的GPU结果。同事历史精确commit未确认。

2026-09-20固定输入七代回放四组为278.28/266.42/226.86/214.79秒（scalar全量/scalar增量/batch全量/batch增量），只计进化，均compile=1。不能与完整RL827.15秒直接对比，也不能声称所有收益来自compile。

## 数值范围

相同decode模式下，全量/增量七代回放的8192行逐字段一致；其他两个anchor批次通过原误差门槛，但并非普遍逐位相同。真实RL各步8192行、loss/grad有限、无OOM，只证明执行健康。

**scalar/batch严格等价验收未通过，不能称为已验证的等价替代。** 固定回放有16个候选替换、34个行位置变化，涉及5/256个prompt，2/256个最终第一名改变；另一anchor批次最大lDDT差0.001057082超过0.001门槛。微小解码/评分差异可能经进化及最终筛选放大，首次分叉尚未定位。未据此认定训练质量下降，也没有通过放宽阈值抹去失败。

需要保留scalar路径时，仍可使用增量重评分：

```bash
DPLM2_DECODE_BATCH_SIZE=1 \
  bash examples/grpo_trainer/mgpo/run_mgpo_batch_incremental_megatron.sh --submit-rjob
```

## CPU 回归

在安装本仓库CPU测试依赖的环境中：

```bash
python -m pytest -q \
  tests/trainer/ppo/test_mgpo_incremental_rescore.py \
  tests/trainer/ppo/test_dplm2_decode_policy.py \
  tests/trainer/ppo/test_dplm2_structure_partition.py \
  tests/trainer/ppo/test_dplm2_partition_integration.py \
  tests/trainer/ppo/test_dplm2_decode_compile.py \
  tests/trainer/ppo/test_mgpo_mutation_search.py
```

覆盖EOS移动后的整行奖励回填、schema回退、坏索引/评分异常、分桶/缓存/释放、分区后顺序与token奖励恢复，以及已有compile和多进程变异。CPU测试不会把此前GPU数值等价失败变成通过。

2026-09-22提交前检查：上述回归45项通过；初次因缺少fair-esm跳过的1项在补齐后单独通过，共46项。启动脚本batch默认值与scalar覆盖值经模拟rjob验证，未提交GPU作业；shell语法和生成配置检查通过。三路实际CLI审查无新增阻塞问题。新增Python文件Ruff通过，已有文件相对基线无新增lint问题。
