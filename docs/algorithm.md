# Chunk-MoE 算法与实现

## 路由与分块

专家并行（EP）将专家分布在多个 rank 上。Router 在完整本地输入 `[T, H]` 上执行一次，为每个 token 产生 K 个全局专家 ID 和相应权重。Chunk-MoE 沿 token 维切分输入，每块独立完成分发、专家计算和回传。

```text
来源 rank                         专家所在 rank                 来源 rank
按路由槽位重排 ── Dispatch ──→ 按本地专家 ID 计算 ── Combine ──→ 加权求和
```

对 token $t$，输出为 $y_t = \sum_{k \in S_t} w_{t,k} E_{e_{t,k}}(x_t)$，其中 $S_t$ 是保留的路由槽位。默认保留全部 K 条路由。启用容量限制后，每个来源 rank 在切块前按权重选择槽位，因此各块共享同一次容量决策。最终输出恢复为原 token 顺序。不同分块下的低精度结果可能因内核和浮点累加顺序而略有差异。

## 连续前向流水

默认调度器先发起前两块的 Dispatch。仅有一块时只发起该块。处理第 i 块时，先等待它的输入到达，再执行专家计算并发起 Combine。若还有后续块，预取第 i+2 块，再等待和聚合前一块。

下表为四块时的主机提交顺序，每行从左向右读。D 表示 Dispatch，C 表示 Combine，下标为块编号。

| 阶段 | 等待输入并执行专家计算 | 发起回传 | 预取输入 | 等待回传并聚合 |
| --- | --- | --- | --- | --- |
| 填充 | — | — | D₀、D₁ | — |
| 第 0 块 | 等 D₀，计算第 0 块 | C₀ | D₂ | — |
| 第 1 块 | 等 D₁，计算第 1 块 | C₁ | D₃ | 等 C₀ |
| 第 2 块 | 等 D₂，计算第 2 块 | C₂ | — | 等 C₁ |
| 第 3 块 | 等 D₃，计算第 3 块 | C₃ | — | 等 C₂ |
| 排空 | — | — | — | 等 C₃ |

D₁ 可以在第 0 块计算期间推进，C₀ 可以在第 1 块计算期间推进。实际重叠程度取决于通信后端和专家负载。成对重计算、第二通信组和显式双块反向使用独立 pair 调度。

## Dispatch、Combine 与元数据

### Dispatch

```text
Chunk 的 hidden_states、topk_indices、topk_weights
                        │
                        ▼
按全局专家 ID 重排路由槽位
                        │
                        ▼
按目标 rank 的 token 数执行 ragged AllToAll
                        │
                        ▼
目标 rank 获得专家输入和零基本地专家 ID
```

不同 rank、不同专家接收的 token 数可以不同，默认使用 ragged AllToAll。启用等长通信时，各 peer 分片按该块的最大分片宽度补齐，接收后移除填充。

### Combine

```text
本地专家输出
      │
      ▼
反向 AllToAll，返回 token 来源 rank
      │
      ▼
乘上对应的 top-k 路由权重
      │
      ▼
按原 token 索引 index_add，恢复 [T, H]
```

未设置容量限制时，NPU 默认对非空本地块使用 fused token permute/unpermute，不构造该路径不需要的 source indices、预排序 expert weights 或逆排列。空块使用通用路径。

通用路径在全局专家数不超过 `2^24` 时使用 FP32 排序键，避免 Ascend int64 AiCPU 排序；超出 FP32 精确整数范围时保留整数排序。

### 批量元数据

若每个 Chunk 独立交换计数并下载 splits，会引入多次小集合通信和 host 同步。当前实现先批量处理所有 Chunk：

```text
各 Chunk 的本地专家计数
          │
          ▼
合并为一次 AllGather
          │
          ▼
一次下载 send_counts、receive_counts 和无效 ID 计数
          │
          ▼
确定各块收发 splits，保留每个来源及专家的计数
```

调度器发起该块的 Dispatch 后，按来源和专家计数展开本地专家 ID，再等待输入。额外的无效 ID 计数槽位让所有 rank 在 payload 通信前一致发现越界专家 ID，避免部分 rank 报错后其他 rank 继续等待。

使用 `chunk_size` 时，还需要一次 AllReduce 对齐各 rank 的 Chunk 数，token 较少的 rank 补空 Chunk。这次对齐与批量计数交换是两个独立阶段。

## 反向异步边界

NCCL/HCCL 使用 `async_op=True`。前向在读取通信输出前必须等待；反向通过 Start/End autograd 配对管理逆向交换：

```text
前向：
Start：发起 A2A → End：等待并输出 → 后续专家计算

反向：
上游梯度
   │
   ▼
End.backward：发起逆向 A2A，不在当前节点等待
   │
   ├── autograd 可调度其他独立 Chunk 的计算
   ▼
Start.backward：等待逆向 A2A，返回输入梯度
   │
   ▼
继续向上游传播
```

每次交换的通信状态同时持有：

- work handle；
- 实际发送 buffer；
- 接收 buffer。

`.contiguous()` 可能创建新的发送张量，因此不能只保存原始输入或接收 buffer。所有对象必须存活到匹配等待完成。

Start/End 只提供正确的异步边界，不保证 autograd 一定在等待前安排足够的独立计算。**异步发起不等于通信已经被掩盖。**

## 重计算使用独立 pair

连续流水会跨 pair 预取通信。如果 checkpoint 只重放其中一部分，可能出现集合通信已发起却没有匹配等待。

因此，`recompute=True` 时使用独立 pair：

```text
Pair 0：Chunk 0 + Chunk 1 → 完整 checkpoint 区域
Pair 1：Chunk 2 + Chunk 3 → 完整 checkpoint 区域
末尾仅剩一个 Chunk 时单独成组
```

预取限制在 pair 内。重计算时完整重放该 pair 的 dispatch、专家计算、combine 和等待，Router 与批量通信计数仍在区域外计算。

## Chunk 配置与收益边界

支持两种互斥的切分方式：

| 配置 | 行为 |
| --- | --- |
| `num_chunks=N` | 默认连续切为 N 块，末块可较短，必要时保留空块 |
| `chunk_size=c` | 每块最多 c 个 token，各 rank 对齐 Chunk 数 |
| 两者均为 0 | 整个输入作为单个 Chunk 执行 |

当前推荐从 N=2 开始，但收益并非随 Chunk 数单调增加：

- Chunk 太少，可能没有足够的独立计算掩盖通信；
- Chunk 太多，会增加索引、排序、集合调用、调度和驻留 buffer 开销；
- 长序列下专家计算占比提高，通信掩盖的相对收益可能下降；
- 显存不足时，应先处理激活和通信工作区峰值，而不是只优化通信。

评估时必须使用相同模型、并行拓扑和 batch 配置，比较稳态耗时、吞吐、峰值显存和数值梯度。

## 模块职责

- `metadata.py`：Chunk ranges、专家计数、通信 splits、接收专家 ID 和跨 rank 对齐。
- `dispatch.py`：路由槽位重排、专家调用、输出加权和聚合。
- `collectives.py`：可微 A2A、异步边界和 buffer 生命周期。
- `scheduler.py`：连续前向流水、独立 pair 重计算和公共 API。

本仓库不实现 Router、专家权重、grouped-GEMM、FSDP 或训练循环，这些能力由调用方或接入框架提供。

接入约定见 [integration.md](integration.md)，实测配置与结果见 [chunk_moe.md](chunk_moe.md)，后续优化见 [optimization-guide.md](optimization-guide.md)。

## 参考

- [HyperParallel Chunk-MoE integration](https://github.com/mindspore-ai/hyper-parallel/pull/1833)
- [MindSpeed-MM Chunk-MoE](https://github.com/Ascend/MindSpeed-MM)
- [Megatron Combined 1F1B](https://docs.nvidia.com/megatron-core/developer-guide/nightly/user-guide/features/moe_a2a_overlap.html)
- [TorchTitan Token Dispatcher](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/moe/token_dispatcher.py)
