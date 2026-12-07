# 改进方向实验记录

本文记录各方向的实际尝试、是否保留及原因，避免把设计建议写成已经实现的性能能力。

## 1. 路由无关常量复用：已保留

实现：`metadata.py` 使用最多 64 条的 LRU 缓存复用 peer-major 专家 ID 模板，缓存键包含本地专家数、EP size、EP rank、dtype 和 device。

不缓存每步变化的路由 counts、splits 或接收专家 ID。模板只读，`repeat_interleave` 为每个 Chunk 生成独立结果，不与模板或其他 Chunk 共享结果存储。

验证：19 项 CPU 测试通过，新增模板缓存和结果不共享存储测试；双 rank Gloo/HCCL 回归通过。HyperParallel 移植版本通过 10 项 UT 和 AutoGit lint，并在单节点 DP8/FSDP2、EP8、完整 48 层模型上完成 12 步矩阵。

| 序列长度 | 异步反向 N=2 | 元数据复用 N=2 | 耗时变化 |
| --- | ---: | ---: | ---: |
| 4K | 3.9814 s | 3.9918 s | -0.26% |
| 8K | 7.4431 s | 7.4385 s | +0.06% |
| 16K | 15.8509 s | 15.8431 s | +0.05% |
| 32K | OOM | OOM | — |

两种版本的逐步 loss、grad_norm 和峰值显存一致。

结论：实现本身可以保留，但端到端收益基本持平，不作为性能优化合入 HyperParallel。

## 2. fused dispatch/combine：环境不满足，暂不接入

尝试了 Ascend 环境的后端可用性和源码接口检查：

- 当前容器没有安装 `deep_ep`、`deep_ep_ascend` 或 `hybridep`。
- DeepEP-Ascend 源码提供训练、反向和 deferred epilogue API，方向上适合后续评估。
- 其公开验证环境为 Ascend 950、CANN 9.2 和指定 PyTorch/torch-npu 组合；当前环境为 Ascend 910、CANN 9.1、PyTorch/torch-npu 2.14。
- 现有硬件和软件栈与公开验证栈不同，不能直接假设可用或获得相同带宽。

结论：不为了补齐功能而引入未经验证的二进制后端。后续需要在兼容环境先完成双卡训练数值验证，再进行 fused 与普通 A2A 的同配置 benchmark。

## 3. 通信工作区复用：暂缓实现

检查了当前 Start/End 和 `InFlight` 生命周期：

- 发送 buffer 在匹配 `wait()` 后可以释放；
- 接收 buffer 在 `wait()` 后仍会被专家计算、聚合或 autograd 读取；
- 反向接收 buffer 还必须保留到 Start.backward 返回输入梯度；
- 因此不能在通信等待结束时统一归还所有 buffer。

现有 DP8 端到端结果中，同步和异步版本的 allocated memory 一致；reserved memory 在 4K 上异步更低，8K/16K 仅增加约 0.14–0.16 GiB，暂时没有证据表明通用池化能获得明显收益。

结论：不引入复杂的常驻 buffer pool。后续若 memory snapshot 显示明显碎片化，再分别为发送和接收工作区设计有界、事件驱动的复用机制。

## 4. 显式反向 Chunk 流水：完成接入分析，未宣称实现

当前公共 `expert_fn` 是一个整体可调用对象，只暴露 forward。独立仓库无法在不改变接口的情况下可靠拆分：

- expert dgrad；
- expert wgrad；
- FSDP 参数 unshard/reshard；
- 参数梯度归约。

简单把 Start.backward 的等待继续后移，无法保证原始输入梯度和 FSDP 生命周期正确，因此没有采用。

建议原型先限定在 HyperParallel 的单一配置：N=2、micro-batch=1、grouped-GEMM、无 Chunk pair 重计算。由接入层提供显式 expert backward 节点和 FSDP 生命周期回调，先实现 combine_grad 与相邻 Chunk expert backward 的流水，再评估 dispatch_grad 和延迟 wgrad。

结论：这是下一阶段的核心研发项，不是当前仓库已经具备的能力。独立仓库暂不增加没有实际消费者的 schedule-plan 抽象。

## 5. 共享专家与 micro-batch 调度：不在本仓库实施

共享专家 overlap 和相邻 micro-batch FWD/BWD overlap 都需要模型或训练框架提供额外计算节点。当前独立仓库明确不包含 shared expert、Trainer、FSDP 或 PP/VPP。

结论：在 HyperParallel 接入层验证，先检查 `overlap_shared_expert` 的现有覆盖，再从 micro-batch≥2 的配置开始评估 Combined 1F1B。独立仓库不为此扩张范围。

## 6. 全局代价感知重排：待原型验证

方案已加入[优化路线图](optimization-roadmap.md#方向七等长-chunk-的全局代价感知重排)。保持等长 Chunk 的内容、通信 splits 和输出顺序不变，复用现有全局专家计数，对通信和计算代价进行估计，所有 rank 生成相同的执行排列。

该方案目前只有设计，没有实现或性能结论。下一步先对比原始顺序与重排顺序，并单独测量规划器开销；N=2 的收益空间预计有限，需重点验证 N=4 和倾斜路由场景。

## 后续优先级

1. HyperParallel 显式反向 Chunk 流水原型。
2. 等长 Chunk 的全局代价感知重排原型。
3. 兼容环境下的 fused dispatch/combine 双卡验证。
4. 基于 memory snapshot 的有界工作区复用。
5. 接入层的 shared expert 和 micro-batch overlap。
