# Chunk-MoE 后续优化方向与验证计划

## 现有结论

当前 N=2 前向流水已经取得主要收益，反向 Start/End 只有小幅、拓扑相关的增量收益。继续增加 Chunk 数或简单推迟 `work.wait()` 不能替代更精细的调度。

HyperParallel 单节点 8 卡、DP8/EP8、Qwen3-30B-A3B 的端到端结果：

| 序列长度 | 异步 N=2 对不分块耗时降低 | 异步反向的额外收益 |
| --- | ---: | ---: |
| 4K | 20.91% | 1.93% |
| 8K | 13.25% | 0.98% |
| 16K | 5.76% | 0.56% |

其他约束：8 节点 16K 基本持平；N=4 在已测 4K 场景中回退；DP4 的反向异步基本持平；32K 因 HBM 不足退出。

## 方向一：显式反向 Chunk 流水

目标是摆脱对 autograd 偶然调度窗口的依赖：

```text
Chunk i combine_grad 启动
    → Chunk i+1 expert backward
    → Chunk i combine_grad 等待
    → Chunk i dispatch_grad 启动
    → 另一个 Chunk 的 expert backward
    → Chunk i dispatch_grad 等待
```

进一步拆分 dgrad/wgrad，把 wgrad 放入通信窗口。参考 Megatron Combined 1F1B。

主要风险是 autograd 图拆分、跨 stream event、参数梯度生命周期和 FSDP unshard/reshard 顺序。先在 HyperParallel 原型验证，独立仓库不引入 FSDP 专用逻辑。

验收：反向 trace 中存在真实重叠，所有梯度一致，无 NaN/SDMA，稳态吞吐提升且显存可接受。

## 方向二：fused dispatch/combine 后端

当前路径为：

```text
permute → 普通 A2A → expert → 普通 A2A → unpermute
```

候选路径为：

```text
fused dispatch → grouped expert → fused combine
```

参考 TorchTitan 的 DeepEP/HybridEP dispatcher 和 Megatron Flex dispatcher，减少 permute、通信、专家 ID 搬运和聚合之间的小算子与临时 buffer。

该后端必须可选，基础包不能强依赖 DeepEP。先检查 Ascend 环境的 API 和训练反向支持，再决定适配，不能用推理专用接口替代训练路径。

## 方向三：通信工作区复用

目标不是简单缓存所有 Tensor，而是在明确所有权后复用已经完成的通信工作区：

```text
分配 → 启动通信 → wait → 确认下游不再读取 → 归还 → 复用
```

约束：

- 未 wait 的 buffer 不能复用；
- autograd 或专家计算仍读取的 buffer 不能归还；
- 跨 stream 复用需要 event；
- pool 必须有界，不能成为永久缓存。

先用 memory snapshot 判断 reserved/allocated 差距和分配开销，再决定是否保留。发送 buffer 与接收 buffer 的释放时间不同，不能一刀切。

## 方向四：路由无关常量复用

路由结果每步变化，counts、splits 和接收专家 ID 不能缓存。只能复用路由无关对象，例如：

- 当前 rank 的本地专家 ID 模板；
- peer-major 专家 ID 模板；
- 固定 shape 的索引模板；
- 已证明可安全复用的工作区。

缓存 Tensor 必须视为只读，并限制缓存条目数，避免设备、dtype 和 EP 配置组合导致无限增长。

## 方向五：共享专家与同层独立计算

在模型接入层尝试：

```text
routed dispatch A2A  ‖  shared expert forward
routed combine A2A   ‖  其他本地计算
```

它不需要额外 micro-batch，但 shared expert 不属于独立仓库的核心 API。先检查 HyperParallel 的 `overlap_shared_expert` 是否已经覆盖，避免重复实现。

## 方向六：相邻 micro-batch FWD/BWD overlap

参考 Megatron Combined 1F1B：

```text
micro-batch i+1 forward  ‖  micro-batch i backward
```

它提供比层内 Chunk 更长的独立计算窗口，但要求至少两个 micro-batch；PP>1 通常还需要 VPP，并与 FSDP 参数生命周期紧密相关。该能力属于训练框架上层调度，不纳入独立 MoE 层仓库。

## 不优先投入的方向

- 直接增加 N=4/8/16，已有小算子和驻留开销回退证据。
- 只调整 `async_op` 或推迟 `wait`，不能形成稳定调度。
- 缓存每步变化的路由 counts 或 splits。
- 为消除 DtoH 而强行静态 padding，可能增加通信量、显存或改变 token dropping 语义。
- 在 16K/32K 上只优化通信，忽略计算和 HBM 瓶颈。

## 验证方法

每个方向单独记录：实现范围、数值检查、性能场景、显存、是否保留和原因。

性能比较必须固定模型、并行拓扑、batch、序列、grouped-GEMM、重计算和后端，报告稳态耗时、吞吐、allocated/reserved memory 及真实重叠区间。通信比例下降不能直接写成端到端加速。
