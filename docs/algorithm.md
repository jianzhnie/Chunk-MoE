# Chunk-MoE 算法与实现

## 1. 为什么需要 Chunk-MoE

专家并行（EP）把不同专家放在不同设备上。每个 token 被 Router 选中后，需要先发送到目标专家所在设备，计算完成后再发送回原设备。因此，一个 MoE 层包含两次 AllToAll：Dispatch 把 token 的各条路由发送给对应专家所在的 rank，Combine 把专家输出送回 token 的来源 rank。

```text
输入 tokens
    │
    ▼
Router：确定每个 token 的 top-k 专家和权重
    │
    ▼
Dispatch AllToAll：token 发送到专家所在 rank
    │
    ▼
本地专家计算
    │
    ▼
Combine AllToAll：专家输出发送回 token 原 rank
    │
    ▼
按 top-k 权重加权求和
```

不分块时，整个 MoE 层严格串行执行：

```text
时间 ──────────────────────────────────────────────────────>

Router → 重排 → Dispatch等待 → 专家计算 → Combine等待 → 聚合
                 └─ 暴露通信 ┘              └─ 暴露通信 ┘
```

Dispatch 期间专家计算无法开始，Combine 期间输出聚合也无法开始。两段通信都直接暴露在关键路径上。

## 2. 核心思想：切分 token，而不是切分专家

Chunk-MoE 沿 token 维把本地输入切成多个小批次：

```text
原始输入：[T, H]
              │
              ├── Chunk 0：tokens [0 : c]
              ├── Chunk 1：tokens [c : 2c]
              ├── Chunk 2：tokens [2c : 3c]
              └── ...
```

每个 Chunk 仍执行完整的 dispatch、专家计算和 combine：

```text
Chunk i：重排 → Dispatch → 本地专家计算 → Combine → 聚合
```

关键区别是：**不同 Chunk 之间没有数据依赖**。因此，Chunk i 进行专家计算时，可以提前传输 Chunk i+1 的输入，或者传输 Chunk i-1 的专家输出。

```text
原来：通信 → 计算 → 通信 → 计算
现在：一个 Chunk 计算 ‖ 另一个 Chunk 通信
```

Chunk 不会改变专家所在 rank，也不会改变 token 的专家分配。它只改变这些既有计算的执行顺序和通信工作区大小。

## 3. 路由语义保持不变

Router 在完整本地输入上只执行一次，得到每个 token 的 top-k 专家 ID 和权重。每个分块按全局专家 ID 重排路由，再用支持不等长分片的 AllToAll 发送 token。接收端按本地专家 ID 执行计算。Combine 沿原路径返回专家输出，来源 rank 按路由权重加权求和，并按原 token 顺序拼接各块输出。

同一个 token 的专家选择和权重与整批执行一致。浮点累加顺序和专家内核可能随分块变化，数值对照应同时检查输出、输入梯度、路由器梯度和专家参数梯度。

```text
完整输入 [T, H]
      │
      ▼
Router → topk_indices [T, K] + topk_weights [T, K]
      │
      ├── 按 token 切分索引和权重
      ├── Chunk 0 独立 dispatch / experts / combine
      ├── Chunk 1 独立 dispatch / experts / combine
      └── ...
      │
      ▼
按原 token 顺序拼接输出
```

对于 token t，数学语义仍为：

```text
output[t] = Σ topk_weights[t, k] × Expert(topk_indices[t, k], input[t])
            k=0..K-1
```

因此：

- top-k 专家选择和路由权重不因 Chunk 边界改变；
- 每个 Chunk 的输出按原 token 索引恢复；
- 同一 token 的多个专家结果最后加权求和；
- 分块只改变浮点累加和内核调度顺序，低精度下可能存在微小数值差异。

正确性验证不仅比较输出，还必须比较输入梯度、Router 梯度和专家参数梯度。

## 4. N=2 连续前向流水

未开启重计算时，只要有两块或更多，前向就先发起前两块的 Dispatch。处理第 i 块时，先等待它的 Dispatch，再执行专家计算并发起 Combine。随后预取第 i+2 块的 Dispatch（如果还有），再等待并聚合第 i−1 块。循环结束后聚合最后一块。

这里的 N=2 指**最多保持两个 Chunk 的通信预取窗口**，不是只能把输入切成两个 Chunk。`num_chunks` 可以大于 2。

调度规则：

1. 开始时先启动 Chunk 0 和 Chunk 1 的 dispatch；
2. 等待当前 Chunk 的 dispatch，执行专家计算，然后启动其 combine；
3. 立即预取后面第 2 个 Chunk 的 dispatch；
4. 等到下一个 Chunk 的专家计算启动后，再等待并聚合前一个 Chunk 的 combine。

以 4 个 Chunk 为例，实际调度顺序如下：

| 阶段 | 当前专家计算 | 新启动的通信 | 本阶段完成的等待与聚合 |
| --- | --- | --- | --- |
| 0 | — | Dispatch 0、Dispatch 1 | — |
| 1 | Expert 0 | Combine 0、Dispatch 2 | 等待 Dispatch 0 |
| 2 | Expert 1 | Combine 1、Dispatch 3 | 等待 Dispatch 1；等待 Combine 0，Aggregate 0 |
| 3 | Expert 2 | Combine 2 | 等待 Dispatch 2；等待 Combine 1，Aggregate 1 |
| 4 | Expert 3 | Combine 3 | 等待 Dispatch 3；等待 Combine 2，Aggregate 2 |
| 5 | — | — | 等待 Combine 3，Aggregate 3 |

画成时间线，可以看到通信与计算的重叠区域：

```text
时间 ─────────────────────────────────────────────────────────────>

Chunk 0:  D0 → E0 → C0 ────────→ A0
Chunk 1:  D1 ────→ E1 → C1 ────────→ A1
Chunk 2:       D2 ────→ E2 → C2 ────────→ A2
Chunk 3:            D3 ────→ E3 → C3 ────→ A3

D = Dispatch    E = 本地专家计算    C = Combine    A = 输出聚合
```

例如：

- Dispatch 1 在 Expert 0 之前启动，可与 Expert 0 重叠；
- Combine 0 在 Expert 1 之前启动，可与 Expert 1 重叠；
- Dispatch 2 在 Expert 0 完成后预取，可为 Expert 2 提前传输；
- 流水跨越 pair 边界，不会每两个 Chunk 都重新填充。

第一个 Dispatch 和最后一个 Combine 仍属于流水填充、排空阶段，无法完全消除。通信是否真正被掩盖，还取决于通信时长、专家计算时长以及设备是否能并行推进通信和计算。



下图以四个分块为例。箭头表示主机提交顺序，框内从上到下执行。

```mermaid
flowchart TB
    fill["预取<br/>发起 Dispatch 0、1"]
    step0["处理第 0 块<br/>等 Dispatch 0 → 专家 0 → 发起 Combine 0<br/>发起 Dispatch 2"]
    step1["处理第 1 块<br/>等 Dispatch 1 → 专家 1 → 发起 Combine 1<br/>发起 Dispatch 3 → 等 Combine 0 并聚合"]
    step2["处理第 2 块<br/>等 Dispatch 2 → 专家 2 → 发起 Combine 2<br/>等 Combine 1 并聚合"]
    step3["处理第 3 块<br/>等 Dispatch 3 → 专家 3 → 发起 Combine 3<br/>等 Combine 2 并聚合"]
    drain["收尾<br/>等 Combine 3 并聚合"]

    fill --> step0 --> step1 --> step2 --> step3 --> drain
    classDef boundary fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef step fill:#f0fdf4,stroke:#15803d,color:#14532d
    class fill,drain boundary
    class step0,step1,step2,step3 step
```

例如，Dispatch 1 可以在第 0 块专家计算期间推进，Combine 0 可以在第 1 块专家计算期间推进。实际重叠取决于设备、通信后端和负载，图中的顺序不代表实测耗时。这里的双分块预取与 `num_chunks` 独立，调度可以连续处理任意数量的分块。


## 计数与重排

- **通信大小与接收专家 ID**。先统计各块的专家计数，通过一次 AllGather 交换，再一次性取回各块的收发大小和越界 ID 计数。接收专家 ID 可由计数还原，token 交换只传状态或专家输出。固定 `chunk_size` 时，先用一次 AllReduce 对齐各 rank 的分块数，较短的 rank 补空块。
- **置换与聚合**。通用路径按专家 ID 排序，再按 token 索引累加加权结果。全局专家数不超过 2²⁴ 时用 FP32 作排序键，否则使用整数键。NPU 默认对非空本地块使用融合置换和还原算子，空块走通用路径。

## 反向与重计算

NCCL 和 HCCL 的 AllToAll 在前向由 Start 节点发起、End 节点等待。反向沿相反方向执行，`End.backward` 发起交换，`Start.backward` 等待后才交付输入梯度。每次交换都持有工作句柄以及实际收发张量，等待前保持这些对象存活，包括 `.contiguous()` 生成的临时发送张量。反向是否发生通信与计算重叠取决于 autograd 的实际调度。

启用 `recompute=True` 后，前向按相邻两块建立独立的 checkpoint 区域，末尾剩一块时单独成组。预取留在各组内，触发重计算时完整重放该组，确保每次交换都有对应的等待点。Router 和通信计数在区域外计算。

接入约定见 [integration.md](integration.md)，实测配置与结果见 [results.md](results.md)。



## 5. Dispatch 与 Combine 内部做什么

### Dispatch

```text
Chunk 的 hidden_states、topk_indices、topk_weights
                        │
                        ▼
按全局专家 ID 重排路由槽位
                        │
                        ▼
根据每个目标 rank 的 token 数执行 ragged AllToAll
                        │
                        ▼
目标 rank 获得本地专家输入和零基专家 ID
```

通信 splits 表示每个源 rank 向每个目标 rank 发送多少行。不同 rank、不同专家的 token 数可以不同，因此使用 ragged AllToAll，而不是要求所有行数相同。

### Combine

```text
本地专家输出
      │
      ▼
反向 AllToAll，发送回 token 原 rank
      │
      ▼
乘上对应 top-k 路由权重
      │
      ▼
按原 token 索引 index_add，恢复 [T, H]
```

NPU 默认使用 fused token permute/unpermute。该路径不再构造通用聚合所需的 source indices 和预排序 expert weights，也不计算用不到的逆排列。

通用路径在全局专家数不超过 `2^24` 时使用 FP32 排序键，避免 Ascend int64 AiCPU 排序；超过 FP32 精确整数范围时保留原整数类型。

## 6. 元数据为什么提前批量计算

如果每个 Chunk 都独立查询专家计数、交换计数并下载 splits，会引入多次小规模通信和 host 同步，抵消流水收益。

当前实现先为所有 Chunk 计算本地专家计数，然后：

```text
各 Chunk 本地专家计数
          │
          ▼
合并为一次 AllGather
          │
          ▼
一次下载 send_counts / receive_counts / 无效 ID 计数
          │
          ▼
预生成每个 Chunk 的通信 splits 和接收专家 ID
```

这样避免：

- 每个 Chunk 单独交换专家计数；
- 重复构造目标 rank 和直方图；
- 多次 device-to-host 同步；
- 在专家计算临界区构造通信元数据。

额外的无效 ID 计数槽位让所有 EP rank 在 payload 通信前一致发现越界专家 ID，避免部分 rank 报错、其他 rank 继续等待通信。

使用 `chunk_size` 时，还需要一次 AllReduce 对齐各 rank 的 Chunk 数；这次对齐同步与上述批量计数下载是两个不同阶段。

## 7. 反向异步边界

NCCL/HCCL 使用 `async_op=True`。前向在读取通信输出前必须等待，反向通过 Start/End autograd 配对管理逆向交换：

```text
前向：
Start ──启动 A2A──> End ──等待并输出──> 后续专家计算

反向：
上游梯度
   │
   ▼
End.backward：启动逆向 A2A，不在本节点等待
   │
   ├── autograd 可以调度其他独立 Chunk 的计算
   ▼
Start.backward：等待逆向 A2A，返回输入梯度
   │
   ▼
继续向上游传播
```

通信状态同时持有：

- work handle；
- 实际发送 buffer；
- 接收 buffer。

`.contiguous()` 可能创建新的发送张量，因此不能只保存原始输入或接收 buffer。只有匹配等待完成后，才能释放这些对象。

Start/End 只提供正确的异步边界，**不保证 autograd 一定在等待前安排足够的独立计算**。所以反向收益依赖实际调度，不能把异步启动直接等同于通信已掩盖。

## 8. 重计算为什么使用独立 pair

普通连续流水会预取其他 pair 的通信。如果 checkpoint 只重放其中一部分，可能出现某个集合通信已启动却没有匹配等待。

因此可选重计算采用独立 pair：

```text
Pair 0：Chunk 0 + Chunk 1  → 作为完整 checkpoint 区域重放
Pair 1：Chunk 2 + Chunk 3  → 作为完整 checkpoint 区域重放
```

每个 pair 内的 dispatch、专家计算、combine 和等待完整重放，不跨 pair 保留预取状态。

## 9. 模块职责

- `metadata.py`：Chunk ranges、专家计数、通信 splits、接收专家 ID 和跨 rank 对齐。
- `dispatch.py`：路由槽位重排、专家调用、输出加权和聚合。
- `collectives.py`：可微 A2A、异步边界和 buffer 生命周期。
- `scheduler.py`：连续前向流水、独立 pair 重计算和公共 API。

本仓库不实现 Router、专家权重、grouped-GEMM、FSDP 或训练循环。这些能力由调用方或接入框架提供。

## 10. 收益边界

Chunk-MoE 并不是 Chunk 越多越好：

- Chunk 太少，可能没有足够的独立计算掩盖通信；
- Chunk 太多，会增加索引、排序、集合调用、调度和驻留 buffer 开销；
- 长序列下专家计算占比提高，通信掩盖的相对收益可能下降；
- 反向 Start/End 的收益依赖 autograd 实际调度；
- 显存不足时，需要先解决激活和通信工作区峰值，而不是只优化通信。

当前推荐从 N=2 开始，并在相同模型、并行拓扑和 batch 配置下比较稳态耗时、吞吐、峰值显存及数值梯度。

## 参考

- [HyperParallel Chunk-MoE integration](https://github.com/mindspore-ai/hyper-parallel/pull/1833)
- [MindSpeed-MM Chunk-MoE](https://github.com/Ascend/MindSpeed-MM)
- [Megatron Combined 1F1B](https://docs.nvidia.com/megatron-core/developer-guide/nightly/user-guide/features/moe_a2a_overlap.html)
- [TorchTitan Token Dispatcher](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/moe/token_dispatcher.py)
