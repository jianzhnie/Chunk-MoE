# Chunk-MoE 算法与实现

专家并行（EP）把专家分布在不同的 rank 上。每条路由都要等输入到达目标专家后才能计算，等结果回到来源 rank 后才能聚合。Chunk-MoE 沿 token 维分块，让调度器在处理当前块时提前分发后续块，并推迟等待前一块的回传。

## 一个 token 如何分发与聚合

路由器在完整本地输入上执行一次。设 token $t$ 的第 $k$ 条路由选择全局专家 $e_{t,k}$，权重为 $w_{t,k}$。令 $S_t$ 为保留的路由集合，则输出为

$$
y_t = \sum_{k \in S_t} w_{t,k}\, E_{e_{t,k}}(x_t).
$$

例如，两个 rank 各持有两个专家。rank 0 上的一个 token 选中全局专家 1 和 2，权重分别为 0.75 和 0.25。分发时这两条路由各占一行，权重留在来源 rank。

```mermaid
flowchart LR
    x["rank 0<br/>输入 x"] -->|Dispatch| a["rank 0 · 专家 1<br/>本地 ID 1"]
    x -->|Dispatch| b["rank 1 · 专家 2<br/>本地 ID 0"]
    a -->|Combine| wa["rank 0<br/>乘以 0.75"]
    b -->|Combine| wb["rank 0<br/>乘以 0.25"]
    wa --> y["求和得到 y"]
    wb --> y
```

来源 rank 按全局专家 ID 重排路由。Combine 对调 Dispatch 的收发分片大小，按分发时的行序送回结果。通用路径在全局专家数不超过 $2^{24}$ 时使用 FP32 排序键，超出时使用整数键。回传后，`index_add_` 将加权结果累加到原 token 位置。

NPU 融合路径用 `npu_moe_token_permute` 生成排列索引，再由 `npu_moe_token_unpermute` 还原并加权聚合。两条路径都在拼接各块后恢复原 token 顺序和输入形状。详见[分发与聚合](../chunk_moe/dispatch.py)。

## 路由与通信元数据

1. **确定路由和块边界。** 默认保留全部路由。启用容量限制时，先在本地整批输入上选择路由，再按相同的顺序切分输入、专家 ID、权重和保留掩码。按 `chunk_size` 切分时，多 rank 的 EP 组通过 AllReduce 取最大块数，块数较少的 rank 补空块。
2. **交换专家计数。** 每个来源 rank 按块统计发往各专家的行数。多 rank 执行时，一次 AllGather 交换所有块的计数。各 rank 据此计算每块与各对端的收发大小，并一次性取回这些大小和越界 ID 计数。任一 rank 出现越界 ID，所有 rank 都会在分发输入前报错。
3. **还原本地专家 ID。** Dispatch 发起后，接收端按来源 rank 和本地专家的计数展开每行对应的 ID，在专家计算前等待输入就绪。这样就无需随激活张量逐行发送专家 ID。详见[元数据计算](../chunk_moe/metadata.py)。

`chunk_layout="adaptive"` 在第 1 步额外交换连续和交错两种布局的计数，用于比较原连续布局、轮转连续布局和轮转交错布局。每轮按来源 rank 和目标专家统计路由数，取最大值，两轮最大值之和即为该布局的得分。

若两种轮转布局的得分均不低于原连续布局，则整批执行。否则选择得分较低的轮转布局，同分时选轮转连续布局。各布局的 token 顺序见[分块示例](integration.md#分块与布局)。

## 连续前向流水

默认调度器在块之间连续预取。以四块为例，D 表示 Dispatch，C 表示 Combine，下标为块编号。按行从上到下、每行从左到右读取主机提交顺序。

| 阶段 | 等待输入，执行专家计算 | 发起回传 | 预取输入 | 等待回传，加权聚合 |
| --- | --- | --- | --- | --- |
| 填充 | — | — | D₀、D₁ | — |
| 第 0 块 | 等 D₀，计算第 0 块 | C₀ | D₂ | — |
| 第 1 块 | 等 D₁，计算第 1 块 | C₁ | D₃ | 等 C₀ |
| 第 2 块 | 等 D₂，计算第 2 块 | C₂ | — | 等 C₁ |
| 第 3 块 | 等 D₃，计算第 3 块 | C₃ | — | 等 C₂ |
| 排空 | — | — | — | 等 C₃ |

发起 $C_i$ 后，若还有第 $i+2$ 块，调度器会先发起 $D_{i+2}$，再聚合前一块的结果。只有一块时，分发、专家计算、回传和聚合依次执行。多块时，D₁ 有机会与第 0 块的专家计算重叠，C₀ 有机会与第 1 块的专家计算重叠。实际重叠取决于后端和各块负载。详见[前向调度](../chunk_moe/scheduler.py)。

## 反向传播与重计算

在多 rank 的 NCCL/HCCL 组中，默认路径通过 `AsyncAllToAllStart` 和 `AsyncAllToAllEnd` 两个 autograd 节点管理一次异步交换。下表将它们简记为 Start 和 End。通信状态持有工作句柄、实际发送张量（包括 `.contiguous()` 生成的副本）和接收张量，直到等待完成。

| 方向 | 发起交换 | 等待并交付结果 |
| --- | --- | --- |
| 前向 | `Start.forward` | `End.forward` 在消费数据前等待 |
| 反向 | `End.backward` 对调收发大小，发起逆向交换 | `Start.backward` 等待后返回输入梯度 |

默认路径由 autograd 安排两节点之间的计算。在多 rank 的 NCCL/HCCL 组中，若启用 `explicit_backward=True` 且两块的回传结果都需要梯度，调度器先发起两次逆向 Combine，再进入专家反向。两块的逆向 Dispatch 由各自的梯度触发，返回输入梯度前统一等待。详见[通信实现](../chunk_moe/collectives.py)。

启用 `recompute` 或传入 `alternate_ep_group` 时，前向按相邻两块独立调度，末尾落单的块独立执行。只有启用重计算才建立 checkpoint 区域。重计算时完整重放组内的分发、专家计算、回传和等待，路由与通信计数保留在区域外。

## 如何选择块数

可先对比整批和两块的稳态步耗时。增加块数会缩小每次专家计算的规模，也会增加排序和集合通信的次数。若通信等待减少但总耗时上升，应同时检查计算效率和设备空闲时间。[64 卡分块数对照](chunk_moe.md#分块数对训练步耗时的影响)给出了这样的例子。

## 参考

本仓的流水设计在 [HyperParallel 集成](https://github.com/mindspore-ai/hyper-parallel/pull/1833)中验证，分块思路参考了 [MindSpeed-MM](https://github.com/Ascend/MindSpeed-MM)。
