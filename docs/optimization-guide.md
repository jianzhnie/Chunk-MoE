# Chunk-MoE 优化与验证指南

## 1. 当前结论

Chunk-MoE 的主要收益已经来自 **N=2 连续前向流水和 grouped-GEMM**。后续优化不应继续简单增加 Chunk 数或推迟 `work.wait()`，而应针对以下问题展开：

1. 反向通信缺少稳定的独立计算窗口；
2. 路由、重排、索引和通信 buffer 仍有固定开销；
3. 长序列逐渐转为计算和显存瓶颈；
4. 收益依赖 EP 拓扑、专家宽度和 top-k，不能跨配置外推。

当前能力状态：

| 项目 | 状态 | 结论 |
| --- | --- | --- |
| N=2 连续前向流水 | 已验证 | 主要性能收益来源 |
| 批量元数据与 fused permute | 已验证 | 减少集合调用、DtoH 和重排开销 |
| Start/End 反向异步边界 | 实验性 | DP8 仅有小幅收益，不等于完整反向流水 |
| 路由无关常量缓存 | 已实现 | 数值一致，但端到端基本持平 |
| 共享专家 overlap | 接入框架已有 | 不需要重复实现 |
| 显式反向调度 | 未实现 | 下一阶段核心研发项 |
| fused dispatch/combine | 环境未满足 | 暂不接入 |
| 通信工作区池化 | 暂缓 | 缺少明确收益证据 |
| micro-batch FWD/BWD overlap | 上层框架功能 | 不属于独立 MoE 层 API |
| 全局代价感知重排 | 待原型 | 先验证顺序，不先改边界 |

## 2. 其他训练框架的借鉴

| 框架 | 核心做法 | 可借鉴点 |
| --- | --- | --- |
| Megatron | Combined 1F1B、细粒度 dispatch/expert/combine、独立计算与通信流、延迟 wgrad | 用相邻 micro-batch 的 FWD/BWD 掩盖前后向 A2A；拆分 dgrad/wgrad 增加计算窗口 |
| TorchTitan | fused dispatch、优化 permute autograd、缩窄排序类型、DeepEP/HybridEP | 优先减少小算子、索引、拷贝和 host sync |
| MindSpeed-LLM | AllToAll/AllGather overlap、FWD/BWD overlap、grouped-GEMM | 与 Ascend 相关，但必须同时管理重计算、stream 和参数生命周期 |
| DeepSpeed | 经典同步 A2A、路由编码优化、可选 Tutel | 主要参考元数据优化，没有可直接复用的 Chunk 流水 |

### Megatron：反向与 micro-batch 调度

[Combined 1F1B](https://docs.nvidia.com/megatron-core/developer-guide/nightly/user-guide/features/moe_a2a_overlap.html) 将 MoE 层拆成：

```text
pre_dispatch_computation → moe_dispatch → mlp → moe_combine
```

稳态时组合相邻 micro-batch：

```text
micro-batch i+1 Forward  ‖  micro-batch i Backward
```

它不是简单设置 `async_op=True`，还需要：

- 独立计算和通信 stream；
- event 管理跨流依赖；
- dgrad/wgrad 分离；
- FSDP 按新的执行顺序 unshard/reshard；
- `record_stream` 和 autograd edge 管理 Tensor 生命周期。

官方“暴露通信从 30–40% 降至 <5%”是通信暴露比例，不是端到端加速比。

### TorchTitan：先降低固定开销

[Token Dispatcher](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/moe/token_dispatcher.py) 提供三类参考：

- 用逆排列 gather 优化 permute 反向，避免通用索引反向产生额外排序和累加；
- 缩窄排序键类型，减少排序开销；
- 用 DeepEP/HybridEP 融合 dispatch、permute 和 combine。

普通 A2A 仍可能需要 DtoH，不能把所有 dispatcher 都视为无 host sync。

### MindSpeed 与 DeepSpeed

MindSpeed-LLM 的 FB overlap 会改变 Transformer 层、重计算和参数生命周期的接入方式，不能只推迟一个通信等待。DeepSpeed 的经典 MoE 路径仍使用同步 A2A，主要价值在路由编码和后端优化，而不是 Chunk 调度。

## 3. 单节点端到端验证

### 配置

| 项目 | 配置 |
| --- | --- |
| 模型 | Qwen3-30B-A3B，完整 48 层，随机参数，BF16 |
| 集群与通信 | 单节点 8 张 Ascend NPU，world size=8，HCCL |
| 数据与参数并行 | DP8/FSDP2，前向和反向均 reshard，预取深度为 1 |
| 专家并行 | EP8，`edp_shard_size=1`，grouped-GEMM |
| 其他并行 | TP1、PP1、CP1，不启用 sequence parallel |
| micro/global batch | 1 / 8，梯度累积步数为 1 |
| 激活 | 48 层全量 activation checkpoint，不启用 offload |
| 训练与统计 | 连续 12 步，取第 3–12 步平均 |

DP8 和 EP8 复用同一组 8 张卡，不能相乘计算设备数。4K、8K、16K 的全局 step tokens 分别为 32,768、65,536、131,072。

### 耗时

单位：秒/步。原 N=2 是初始 Chunk 实现，同步 N=2 增加元数据优化，异步 N=2 再增加 Start/End 反向边界。

| 序列长度 | 不分块 Baseline | 原 N=2 | 同步 N=2 | 异步 N=2 | 异步对 Baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K | 5.0343 | 4.0914 | 4.0599 | **3.9814** | **20.91%** |
| 8K | 8.5800 | 7.6142 | 7.5169 | **7.4431** | **13.25%** |
| 16K | 16.8198 | 16.1773 | 15.9398 | **15.8509** | **5.76%** |
| 32K | OOM | OOM | OOM | OOM | — |

元数据优化相对原 N=2 分别降低 0.77%、1.28%、1.47%；异步反向相对同步 N=2 再降低 1.93%、0.98%、0.56%。主要加速仍来自前向通信流水。

### 全集群训练吞吐

吞吐按 `全局 step tokens / 稳态平均步耗时` 计算，不是单卡或 MoE 层算子吞吐。

| 序列长度 | 不分块 Baseline | 原 N=2 | 同步 N=2 | 异步 N=2 | 异步对 Baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K | 6,508.95 | 8,008.99 | 8,071.17 | **8,230.19** | **+26.44%** |
| 8K | 7,638.27 | 8,607.12 | 8,718.47 | **8,804.95** | **+15.27%** |
| 16K | 7,792.73 | 8,102.20 | 8,222.95 | **8,269.06** | **+6.11%** |
| 32K | OOM | OOM | OOM | OOM | — |

异步 N=2 对应的单卡平均吞吐分别约为 1,008.90、1,089.81、1,027.87 tokens/s。吞吐提升和耗时降低的定义不同，百分比不会直接相等。

### 显存与数值

| 序列长度 | 不分块 Baseline | 原 N=2 | 同步 N=2 | 异步 N=2 |
| --- | ---: | ---: | ---: | ---: |
| 4K | 26.0930 GiB | 24.8167 GiB | 24.8162 GiB | 24.8162 GiB |
| 8K | 30.8800 GiB | 30.8800 GiB | 30.8800 GiB | 30.8800 GiB |
| 16K | 46.5736 GiB | 46.5736 GiB | 46.5736 GiB | 46.5736 GiB |

同步和异步 N=2 的逐步 loss、grad_norm 一致；Chunk 与不分块之间存在少量浮点累加顺序差异。32K 均在已有约 43.37 GiB allocated 时再申请 18.55 GiB，触发 HBM OOM。

单节点 16K 与此前 8 节点 16K 基本持平的结果不同，说明收益还取决于 EP 拓扑、通信暴露比例和可用计算窗口。

## 4. 其他对照实验

### DP4 与 DP8 的差异

DP4/FSDP2、EP4、4K、完整 48 层、连续 12 步：

| 版本 | 平均耗时 | 全集群吞吐 | 峰值 allocated memory |
| --- | ---: | ---: | ---: |
| 同步反向 | 4.4337 s | 3,695.55 tokens/s | 44.9739 GiB |
| Start/End 异步反向 | 4.4467 s | 3,684.81 tokens/s | 45.0331 GiB |

两种版本 loss、grad_norm 一致，但耗时基本持平。DP8 的小幅收益不能外推到所有并行拓扑。

### 路由无关常量复用

`metadata.py` 使用最多 64 条的 LRU 缓存复用 peer-major 专家 ID 模板，缓存键包含本地专家数、EP size、EP rank、dtype 和 device。路由 counts、splits 和接收专家 ID 不缓存，模板只读，每个 Chunk 的结果独立分配。

| 序列长度 | 异步反向 N=2 | 元数据复用 N=2 | 耗时变化 |
| --- | ---: | ---: | ---: |
| 4K | 3.9814 s | 3.9918 s | -0.26% |
| 8K | 7.4431 s | 7.4385 s | +0.06% |
| 16K | 15.8509 s | 15.8431 s | +0.05% |
| 32K | OOM | OOM | — |

两种版本的逐步 loss、grad_norm 和峰值显存一致。该实现可减少固定小算子，但没有可确认的端到端收益，因此不作为性能优化合入 HyperParallel。

### Grouped-GEMM 专家网格

独立 MoE 层网格覆盖 `intermediate={2048,4096,8192}`、`experts={128,256,384,512}`、`top-k={4,8,12}`，每种序列 36 组，预热 3 次后测量 10 次前后向。

| 序列长度 | N=2 受益组合 | N=2 最佳收益 | N=4 受益组合 | N=4 最佳收益 |
| --- | ---: | ---: | ---: | ---: |
| 4K | 0/36 | 无 | 0/36 | 无 |
| 8K | 2/36 | 21.43% | 1/36 | 2.54% |
| 16K | 4/36 | 11.02% | 1/36 | 9.90% |
| 32K | 12/36 | 11.44% | 5/36 | 13.06% |

收益主要集中在 `intermediate=4096/8192` 和 top-k=8/12，但大专家和大 top-k 本身不能保证收益。N=4 在部分 32K 场景中超过 N=2，但平均仍回退，不能作为通用默认值。

## 5. 后续优化路线

以下方向待实现或验证。显存优先时先缩小重计算范围，吞吐优先时先测首次 dispatch 的启动开销。
发送张量的引用清理可独立验证。是否投入显式反向流水，由反向暴露的通信等待决定。

### 优先级一：只重算专家内部计算

当前 `recompute=True` 以两个 Chunk 为一组，反向完整回放 permute、dispatch A2A、
专家计算、combine A2A 和输出归约。各组独立执行，普通前向的跨 pair 预取也未用于此路径。
实现见 [pair 调度与 checkpoint](../chunk_moe/scheduler.py#L116)。

候选方案是在收到专家输入后，只对专家计算做 checkpoint，继续使用普通前向的连续流水。
反向重放专家计算可避免额外的前向 dispatch 和 combine，但需跨前反向保留 dispatch 接收后的
专家输入及对应的路由信息。专家内部若支持更细粒度重算，可进一步只恢复必要的激活。
同时比较保留激活、整 pair 重算和专家内重算，记录重算前向 A2A 次数、反向耗时、峰值显存、
输入与路由梯度、专家权重梯度，以及接入 FSDP 时的参数重建顺序。

### 优先级二：缩短首次 dispatch 的准备路径

当前已批量交换所有 Chunk 的专家计数并合并 DtoH，但仍在首次 dispatch 前为每个 Chunk
用 `repeat_interleave` 展开接收端逐行专家 ID。dispatch 只需要收发 splits，专家执行
才需要这些 ID。可以保留计数和 splits，在消费对应 Chunk 时展开 ID，让首个 dispatch 更早发出。
实现见 [路由元数据](../chunk_moe/metadata.py#L117)及[派发与专家执行](../chunk_moe/dispatch.py#L67)。

先测路由到首次 A2A、首个专家开工和稳态前后向的耗时，确认推迟展开没有把等待转移到专家计算前。
若逐块直方图仍占明显时间，再与固定形状的批量直方图对照，保留非法专家 ID 的跨 rank 一致性检查。

### 优先级三：缩短 dispatch 发送张量的持有期

目前 `ChunkDispatch.states` 和聚合所需的映射、权重存放在同一对象中。dispatch 的
`wait()` 已清除通信 handle 中的引用，调度仍持有该对象直到 Chunk 完成 combine 和输出聚合。
将发送张量与聚合状态分开，异步通信继续持有发送张量直到匹配的 `wait()` 完成，调度只保留
聚合需要的数据。接收张量的生命周期仍由专家、聚合及 autograd 的消费者决定。
代码见 [ChunkDispatch](../chunk_moe/dispatch.py#L26)和[通信 handle](../chunk_moe/collectives.py#L50)。

用显存时间线检查发送张量何时释放，同时测峰值 allocated 和 reserved 显存。若 autograd
仍持有同一存储，应计入实际生命周期。这项修改可先于通信 buffer pool 独立验证。

### 优先级四：显式反向 Chunk 流水

当前 Start/End 反向节点只拆分逆向 A2A 的发起与等待。先在 HCCL 时间线上按 Chunk
测量两者之间实际运行的专家计算，以及首次消费仍需等待的时间。若等待明显，再原型验证以下显式顺序：

```text
Chunk i combine_grad 启动
    → Chunk i+1 expert backward
    → Chunk i combine_grad 等待
    → Chunk i dispatch_grad 启动
    → 另一个 Chunk 的 expert backward
    → Chunk i dispatch_grad 等待
```

进一步拆分 dgrad/wgrad，把 wgrad 放入通信窗口。主要难点是 autograd 图拆分、跨 stream event、参数梯度生命周期和 FSDP unshard/reshard 顺序。

当前 `expert_fn` 只暴露 forward，无法可靠拆分这些阶段。建议先在 HyperParallel 的单一配置中原型验证：N=2、micro-batch=1、grouped-GEMM、无 Chunk pair 重计算，由接入层提供专家反向节点和 FSDP 回调。独立仓库不增加没有实际消费者的 schedule-plan 抽象。

### 优先级五：等长 Chunk 的全局代价感知重排

等长只表示原始 token 数相同，不代表通信量或专家计算时间相同。该方案不改变 Chunk 的内容、边界、通信 splits 和输出顺序，只调整执行顺序，让通信密集型 Chunk 与计算密集型 Chunk 搭配。

复用现有专家计数 AllGather，不增加集合通信：

```text
comm_cost[c] ≈
    (dispatch_rows[c] + combine_rows[c])
    × hidden_size × dtype_size / 有效带宽
    + 集合调用固定开销

compute_cost[c] =
    max_over_rank(
        Σ tokens_received[c, rank, expert] × 单 token 专家计算量
        + 小专家分组和 launch 惩罚
    )
```

对候选执行顺序 π，估计：

```text
score(π) =
    Σ max(0, 相邻 Chunk 通信时间 - 当前 Chunk 计算时间)
    + 小专家分组惩罚
    + 调度与驻留开销
```

所有 rank 必须使用相同 counts、代价模型和 tie-break 规则，生成完全一致的执行排列，否则集合通信会错配。实际可以按 `0、2、1、3` 执行，最终仍按 `0、1、2、3` 拼接输出。

先对比原始顺序和重排顺序，并单独测量规划器开销。N=2 的空间有限，重点验证 N=4、自然 Router 和 Zipf 倾斜 Router。只有证明重排有效后，才研究动态边界和自适应 Chunk 数。

### 优先级六：fused dispatch/combine

当前路径：

```text
permute → 普通 A2A → expert → 普通 A2A → unpermute
```

候选路径：

```text
fused dispatch → grouped expert → fused combine
```

参考 TorchTitan 和 Megatron Flex dispatcher，减少 permute、专家 ID 搬运、聚合和临时 buffer。

当前容器未安装 `deep_ep`、`deep_ep_ascend` 或 `hybridep`。DeepEP-Ascend 的公开验证栈为 Ascend 950/CANN 9.2，而当前验证环境为 Ascend 910/CANN 9.1，不能直接假设可用或获得相同带宽。后续必须在兼容环境先完成双卡训练数值验证，再进行同配置 benchmark；基础包不能强依赖该后端。

### 优先级七：通信工作区复用

发送 buffer 在匹配 `wait()` 后可以释放，但接收 buffer 仍可能被专家计算、聚合或 autograd 读取，反向接收 buffer 还必须保留到 Start.backward 返回输入梯度。因此不能在 `wait()` 时统一归还所有 buffer。

当前同步和异步版本的 allocated memory 一致，reserved memory 差异较小，没有证据支持引入复杂的常驻 pool。后续先通过 memory snapshot 确认碎片化，再设计有界、事件驱动且区分发送/接收生命周期的复用机制。

### 优先级八：接入层调度

共享专家 overlap 已经在 HyperParallel 中覆盖，不需要重复实现。相邻 micro-batch FWD/BWD overlap 属于 Trainer、FSDP、PP/VPP 上层调度：

```text
micro-batch i+1 forward  ‖  micro-batch i backward
```

它要求至少两个 micro-batch，PP>1 通常还需要 VPP，不属于独立 MoE 层 API。

## 6. 不优先投入的方向

- 直接增加 N=4/8/16，已有小算子和驻留开销回退证据。
- 只调整 `async_op` 或继续推迟 `wait`，不能形成稳定调度。
- 缓存每步变化的路由 counts 或 splits。
- 为消除 DtoH 强行静态 padding，可能增加通信量、显存或改变 token dropping 语义。
- 在 16K/32K 上只优化通信，忽略计算和 HBM 瓶颈。
- 在缺少 profiling 证据时引入复杂的自适应 Chunk 调参器。

## 7. 验证要求

每个方向分别记录实现范围、数值检查、性能场景、显存、是否保留及原因，并满足：

- 比较前向输出及输入、Router、专家参数梯度；
- 覆盖空输入、空 Chunk、非整除和不同 rank token 数；
- 固定模型、并行拓扑、batch、序列、grouped-GEMM、重计算和后端；
- 报告稳态耗时、吞吐、allocated/reserved memory 和真实重叠区间；
- 保留负收益、OOM 和拓扑相关结果；
- 不把通信比例下降直接写成端到端加速，不把异步启动写成通信已经掩盖。

算法见 [algorithm.md](algorithm.md)，接入约定见 [integration.md](integration.md)，结果范围见 [results.md](results.md)。
