# Chunk-MoE 通信优化与验证

## 概述

Chunk-MoE 沿 token 维切分 MoE 输入，通过相邻 Chunk 的异步 AllToAll 与专家计算流水，减少暴露的专家并行通信，并控制单次专家计算和通信工作区规模。

当前有效方案采用 N=2 连续前向流水和 grouped-GEMM。实验表明，主要收益来自通信流水和 grouped-GEMM；继续增加 Chunk 数会增加小算子、调度和显存开销，不一定提高端到端吞吐。

本文汇总框架调研、已完成的低开销优化及 Qwen3-30B-A3B 验证结果。性能数据对应文中的具体环境，不作为其他模型和集群的收益承诺。

## 实现原理

单个 Chunk 的依赖关系为：

```text
路由与本地重排 -> Dispatch A2A -> 专家计算 -> Combine A2A -> 输出聚合
```

N=2 前向流水提前启动后续 Chunk 的 dispatch，并延迟一拍等待前一个 Chunk 的 combine：

```text
时间 ->
Chunk i:     Dispatch -> Expert -> Combine ------> Aggregate
Chunk i+1:        Dispatch -----> Expert -> Combine ------> Aggregate
Chunk i+2:             Dispatch预取 -----> Expert -> Combine
```

实现需要满足以下约束：

- 路由和 capacity 选择仍在完整输入上执行，分块不能改变路由结果。
- 异步通信的发送、接收 buffer 必须保留到对应的 `work.wait()` 完成。
- 反向 A2A 当前仍在 autograd 节点内等待，不能仅通过推迟 FSDP 等待来实现掩盖。
- 可选 pair 级重计算使用独立 pair，避免重放跨 pair 的预取通信。
- 默认不分块，只有显式设置 `moe_num_chunks` 或 `moe_chunk_size` 才启用。

## 框架调研结论

| 框架 | 主要方案 | 可借鉴内容 |
| --- | --- | --- |
| Megatron | Combined 1F1B，将相邻 micro-batch 的 FWD/BWD 与 EP A2A 流水 | 同时掩盖前向和反向通信；拆分 dgrad/wgrad，提供独立计算窗口 |
| TorchTitan | fused dispatch、重排 autograd 优化、DeepEP/HybridEP | 减少 permute、排序、索引和通信 buffer 拷贝 |
| MindSpeed-LLM | AllToAll overlap、FWD/BWD overlap、grouped-GEMM | 与 Ascend 平台相关，但需要完整管理调度、重计算和参数生命周期 |
| DeepSpeed | 经典同步 A2A，优化路由编码并可使用 Tutel | 没有可直接复用的 Chunk 流水，主要参考元数据优化 |

参考文档：

- [Megatron Combined 1F1B](https://docs.nvidia.com/megatron-core/developer-guide/nightly/user-guide/features/moe_a2a_overlap.html)
- [TorchTitan Token Dispatcher](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/moe/token_dispatcher.py)
- [DeepSpeed MoE](https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/moe/sharded_moe.py)

Megatron 的 Combined 1F1B 不是简单设置 `async_op=True`。它还需要独立计算/通信流、event 依赖、跨流 Tensor 生命周期管理，以及与 FSDP unshard/reshard 顺序配合。其实现要求至少两个 micro-batch；micro-batch=1 时没有稳态 FWD/BWD 配对。

## 本轮低开销优化

实验分支：`feat-chunk-moe-overhead-opt`。

改动集中在 `hyper_parallel/distributed/expert_parallel/experts.py`：

- Chunk 已预先计算通信 counts 时，不再构造未使用的专家索引、目标 rank 和重复直方图。
- fused NPU permute 路径不再提前构造不会使用的 `source_indices` 和 `expert_weights`。
- 普通非 Chunk dispatch 的通信 counts 交换和元数据行为保持不变。
- 未修改 Chunk 的数学计算、通信调度或 FSDP 参数和梯度生命周期。

`tests/ut/distributed/test_chunk_moe.py` 增加了预计算 counts 路径的单元测试，检查不会重复调用 `_expert_token_counts`。

## 单节点端到端验证

### 配置

| 项目 | 配置 |
| --- | --- |
| 模型 | Qwen3-30B-A3B，完整 48 层，随机参数，BF16 |
| 集群与通信 | 单节点 8 张 Ascend NPU，world size=8，HCCL |
| 数据并行 | DP8，`dp_shard_size=8` |
| 参数分片 | FSDP2，前向和反向均 reshard，前向/反向预取深度均为 1 |
| 专家并行 | EP8，`edp_shard_size=1`，grouped-GEMM |
| 其他并行 | TP1、PP1、CP1，不启用 sequence parallel |
| micro-batch / global batch | 1 / 8，DP8 下梯度累积步数为 1 |
| 激活与显存 | 48 层全量 activation checkpoint，不启用 offload；Chunk pair 重计算关闭 |
| 训练 | 12 步完整前向、反向和参数更新 |
| 序列长度 | 4K、8K、16K、32K |
| 对照 | 不分块 Baseline、原 N=2、元数据优化后的 N=2 |
| 稳态耗时 | 第 3–12 步算术平均 |

这里的 DP8 和 EP8 复用同一组 8 张卡，不能相乘计算设备数。每个优化 step 处理 8 条样本，因此 4K、8K、16K 的全局 step tokens 分别为 32,768、65,536、131,072。三组实验仅改变 MoE Chunk 配置，其余并行和训练参数保持一致。

### 性能

单位：秒/步。收益为耗时降低比例，正数表示更快。

| 序列长度 | 不分块 Baseline | 原 N=2 | 优化 N=2 | 原 N=2 对 Baseline | 优化 N=2 对原 N=2 | 优化 N=2 对 Baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 5.0343 | 4.0914 | **4.0599** | 18.73% | **0.77%** | **19.36%** |
| 8K | 8.5800 | 7.6142 | **7.5169** | 11.26% | **1.28%** | **12.39%** |
| 16K | 16.8198 | 16.1773 | **15.9398** | 3.82% | **1.47%** | **5.23%** |
| 32K | OOM | OOM | OOM | — | — | — |

元数据优化带来约 1% 的增量收益，主要加速仍来自 Chunk 通信流水。单节点 16K 与此前 8 节点 16K 基本持平的结果不同，说明收益还取决于 EP 拓扑、暴露通信比例和可用于掩盖的计算窗口。

### 训练吞吐

吞吐按 `全局 step tokens / 稳态平均步耗时` 计算，单位为全集群 tokens/s，不是单卡吞吐，也不是仅 MoE 层的算子吞吐。

| 序列长度 | 不分块 Baseline | 原 N=2 | 优化 N=2 | 优化 N=2 吞吐提升 |
| --- | ---: | ---: | ---: | ---: |
| 4K | 6,508.95 | 8,008.99 | **8,071.17** | **24.00%** |
| 8K | 7,638.27 | 8,607.12 | **8,718.48** | **14.14%** |
| 16K | 7,792.73 | 8,102.20 | **8,222.95** | **5.52%** |
| 32K | OOM | OOM | OOM | — |

优化 N=2 对应的单卡平均吞吐分别约为 1,008.90、1,089.81、1,027.87 tokens/s。吞吐提升按 `优化吞吐 / Baseline 吞吐 - 1` 计算，与上表的耗时降低比例定义不同，因此百分比数值不直接相等。

### 显存

以下为日志最后记录的 `device_max_allocated_gb`：

| 序列长度 | 不分块 Baseline | 原 N=2 | 优化 N=2 |
| --- | ---: | ---: | ---: |
| 4K | 26.0930 GiB | 24.8167 GiB | **24.8162 GiB** |
| 8K | 30.8800 GiB | 30.8800 GiB | **30.8800 GiB** |
| 16K | 46.5736 GiB | 46.5736 GiB | **46.5736 GiB** |

32K 三种配置均在已有约 43.37 GiB allocated、约 13.1–13.4 GiB free 时再申请 18.55 GiB，触发 `torch.OutOfMemoryError`。该问题不是本轮优化引入的，需要单独降低激活和通信工作区峰值。

### 数值

相同序列长度下，原 N=2 与优化 N=2 的逐步 loss、grad_norm 日志值一致：

| 序列长度 | 原 N=2 最终 loss | 优化 N=2 最终 loss | 最终 grad_norm |
| --- | ---: | ---: | ---: |
| 4K | 12.3078 | 12.3078 | 34 |
| 8K | 12.3434 | 12.3434 | 36 |
| 16K | 12.2050 | 12.2050 | 34.25 |

Chunk 与不分块之间存在少量浮点累加顺序差异；本轮元数据优化没有引入额外数值差异。

## 第二阶段：反向异步边界实验

独立工作区 `.worktrees/chunk-moe-backward-overlap` 实现了 Start/End autograd 配对：End.backward 启动反向 A2A，Start.backward 在原始输入梯度继续回传前等待，通信包同时持有 work 和实际发送 buffer。该方案不修改 FSDP，双卡 BF16 普通及 grouped-GEMM 前后向、梯度一致性均通过。

端到端对照使用单节点 4 卡、DP4/FSDP2、EP4、TP1/PP1/CP1、micro-batch=1、global batch=4、4K 序列和完整 48 层模型。两种版本连续训练 12 步的 loss、grad_norm 完全一致：

| 版本 | 第 3–12 步平均耗时 | 全集群吞吐 | 峰值 allocated memory |
| --- | ---: | ---: | ---: |
| 同步反向 | 4.4337 s | 3,695.55 tokens/s | 44.9739 GiB |
| Start/End 异步反向 | 4.4467 s | 3,684.81 tokens/s | 45.0331 GiB |

DP4 下没有获得可测收益，耗时差异约 -0.29%，显存增加约 0.06 GiB。异步边界本身不保证 autograd 在等待前调度足够的独立专家计算，因此需要继续用相同模型和序列矩阵检查其他并行拓扑。

### 单节点 8 卡完整矩阵

以下复用第一阶段的单节点配置：DP8/FSDP2、EP8、TP1/PP1/CP1、micro-batch=1、global batch=8、完整 48 层、grouped-GEMM、连续 12 步。Baseline 为不分块，同步反向 N=2 包含第一阶段元数据优化，异步反向 N=2 在其上增加 Start/End 配对。耗时取第 3–12 步平均。

| 序列长度 | Baseline 耗时 | 同步反向耗时 | 异步反向耗时 | 异步对同步 | 异步对 Baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K | 5.0343 s | 4.0599 s | **3.9814 s** | **1.93%** | **20.91%** |
| 8K | 8.5800 s | 7.5169 s | **7.4431 s** | **0.98%** | **13.25%** |
| 16K | 16.8198 s | 15.9398 s | **15.8509 s** | **0.56%** | **5.76%** |
| 32K | OOM | OOM | OOM | — | — |

对应的全集群训练吞吐：

| 序列长度 | Baseline | 同步反向 N=2 | 异步反向 N=2 | 异步对 Baseline 吞吐提升 |
| --- | ---: | ---: | ---: | ---: |
| 4K | 6,508.95 | 8,071.18 | **8,230.19 tokens/s** | **26.44%** |
| 8K | 7,638.27 | 8,718.47 | **8,804.95 tokens/s** | **15.27%** |
| 16K | 7,792.73 | 8,222.95 | **8,269.06 tokens/s** | **6.11%** |
| 32K | OOM | OOM | OOM | — |

三种成功配置的同步与异步 N=2 逐步 loss、grad_norm 完全一致，峰值 allocated memory 也一致：4K 为 24.8162 GiB，8K 为 30.8800 GiB，16K 为 46.5736 GiB。32K 仍在已有约 43.37 GiB allocated 时再申请 18.55 GiB，触发 HBM OOM。

DP8 下异步反向带来 0.56%–1.93% 的小幅增量收益，而 DP4 的 4K 对照基本持平。这说明收益依赖并行拓扑和 autograd 实际提供的独立计算窗口，不能视为所有配置下的稳定加速。当前结果支持保留该实验并继续做跨节点复测；若需要更大收益，仍应显式调度相邻 Chunk 的反向计算与通信。

## 路由无关元数据复用验证

`.worktrees/chunk-moe-metadata-cache` 在异步反向版本上增加了 peer-major 专家 ID 模板的有界缓存，不缓存动态路由 counts 或 splits。10 项 UT 和 AutoGit lint 通过，并在 `10.1.0.18` 使用相同 DP8/FSDP2、EP8、完整 48 层、12 步配置完成矩阵验证。

| 序列长度 | 异步反向 N=2 | 元数据复用 N=2 | 耗时变化 | 全集群吞吐变化 |
| --- | ---: | ---: | ---: | ---: |
| 4K | 3.9814 s | 3.9918 s | -0.26% | -0.26% |
| 8K | 7.4431 s | 7.4385 s | +0.06% | +0.06% |
| 16K | 15.8509 s | 15.8431 s | +0.05% | +0.05% |
| 32K | OOM | OOM | — | — |

两种版本的逐步 loss、grad_norm 和峰值 allocated/reserved memory 完全一致。元数据复用没有表现出统计上可确认的端到端收益，因此只保留为实验改动，不作为性能优化合入。32K 仍因 HBM 不足退出。

## 后续方向

1. 在 8 节点跨节点 EP 上复测 4K、8K、16K，确认低开销优化的适用范围。
2. 根据 trace 判断反向 A2A 的暴露比例，显式编排相邻 Chunk 的 expert backward 与 A2A；Start/End 在 DP8 只有小幅收益，不能替代显式调度。
3. 若实现相邻 micro-batch FWD/BWD overlap，应单独设计调度与 FSDP 集成，不能直接延后现有通信等待。
4. 继续评估 fused dispatch、专家内排序和通信 buffer 零拷贝，不再通过单纯增加 Chunk 数追求收益。
5. 32K 及更长序列优先解决 HBM 峰值，再进行通信性能调优。

## 实验记录

原始日志和详细报告位于：

- [实测结果与限制](results.md)
- [改进方向实验记录](optimization-experiments.md)
- HyperParallel 原始日志：`outputs/chunk_moe_e2e/qwen3_30b_single_node_<配置>_<序列长度>.log`
