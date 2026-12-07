# Chunk-MoE 算法与实现

## 1. 问题：EP 通信暴露在关键路径

专家并行（Expert Parallel，EP）将不同专家放在不同 rank 上。Router 为每个 token 选择 top-k 专家后，MoE 层需要两次 AllToAll：

- **Dispatch**：将路由后的 token 发送到目标专家所在 rank。
- **Combine**：将专家输出送回 token 的来源 rank，并按路由权重聚合。

```text
输入 [T, H]
   │
   ▼
Router：top-k 专家 ID 和权重
   │
   ▼
Dispatch AllToAll
   │
   ▼
本地专家计算
   │
   ▼
Combine AllToAll
   │
   ▼
按 top-k 权重加权求和，输出 [T, H]
```

不分块时，各阶段存在严格的数据依赖：

```text
时间 ──────────────────────────────────────────────>

重排 → Dispatch → 等待 → 专家计算 → Combine → 等待 → 聚合
              └── 无法执行专家计算       └── 无法执行输出聚合
```

Dispatch 完成前不能开始专家计算，Combine 完成前不能恢复输出。两段通信因此直接暴露在关键路径上。

## 2. 核心思想：切分 token，复用相邻 Chunk 的计算窗口

Chunk-MoE 沿 token 维切分本地输入，而不是重新划分专家：

```text
输入 [T, H]
   │
   ├── Chunk 0：tokens [0 : c]
   ├── Chunk 1：tokens [c : 2c]
   ├── Chunk 2：tokens [2c : 3c]
   └── ...
```

每个 Chunk 仍执行完整流程：

```text
重排 → Dispatch → 本地专家计算 → Combine → 聚合
```

不同 Chunk 之间没有数据依赖，因此可以：

- 在 Chunk i 计算专家时，提前传输 Chunk i+1 的输入；
- 在 Chunk i 计算专家时，传输 Chunk i−1 的专家输出。

```text
不分块：通信 → 计算 → 通信 → 计算
分块后：Chunk i 计算  ‖  相邻 Chunk 通信
```

Chunk 只改变执行顺序和通信工作区大小，不改变专家所在 rank 或 token 的专家分配。

## 3. 路由与数值语义

Router 在完整本地输入上只执行一次，随后按 token 切分路由结果：

```text
完整输入 [T, H]
      │
      ▼
Router → topk_indices [T, K]、topk_weights [T, K]
      │
      ├── Chunk 0：dispatch / experts / combine
      ├── Chunk 1：dispatch / experts / combine
      └── ...
      │
      ▼
按原 token 顺序拼接输出
```

对 token t，计算语义保持为：

```text
output[t] = Σ topk_weights[t, k] × Expert(topk_indices[t, k], input[t])
            k=0..K-1
```

因此，Chunk 边界不会改变 top-k 专家选择、路由权重或最终加权求和关系。变化的是浮点累加和内核调度顺序，低精度下可能出现微小数值差异。

正确性验证必须同时比较：

- 前向输出；
- 输入梯度；
- Router 参数梯度；
- 专家参数梯度。

## 4. N=2 连续前向流水

### 调度规则

这里的 N=2 表示 **dispatch 预取距离为 2**，不是只能分成两个 Chunk，也不表示最多只有两个集合通信在飞行中。

未启用重计算时：

1. 先发起 Chunk 0、Chunk 1 的 Dispatch。
2. 处理 Chunk i 时，等待其 Dispatch，执行专家计算，并发起 Combine。
3. 若存在 Chunk i+2，立即预取其 Dispatch。
4. 若 i>0，等待并聚合 Chunk i−1；循环结束后聚合最后一个 Chunk。

### 四块示例

下表描述主机提交顺序，不代表各阶段实际耗时比例：

| 阶段 | 专家计算 | 新发起的通信 | 完成的等待与聚合 |
| --- | --- | --- | --- |
| 0 | — | Dispatch 0、Dispatch 1 | — |
| 1 | Expert 0 | Combine 0、Dispatch 2 | 等待 Dispatch 0 |
| 2 | Expert 1 | Combine 1、Dispatch 3 | 等待 Dispatch 1；等待 Combine 0，聚合 0 |
| 3 | Expert 2 | Combine 2 | 等待 Dispatch 2；等待 Combine 1，聚合 1 |
| 4 | Expert 3 | Combine 2 | 等待 Dispatch 3；等待 Combine 2，聚合 2 |
| 5 | — | — | 等待 Combine 3，聚合 3 |

对应的潜在重叠关系为：

```text
Expert 0  ‖  Dispatch 1
Expert 1  ‖  Combine 0、Dispatch 2 的后续传输
Expert 2  ‖  Combine 1、Dispatch 3 的后续传输
Expert 3  ‖  Combine 2 的后续传输
```

关键点是 **Combine 延迟一拍等待，Dispatch 提前两块预取**。预取跨越 pair 边界，不会每两个 Chunk 都重新填充流水。

首个 Dispatch 和最后一个 Combine 仍属于填充、排空开销。能否形成真实重叠取决于通信时长、专家计算时长以及后端能否并行推进通信和计算。

## 5. Dispatch、Combine 与元数据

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

不同 rank、不同专家接收的 token 数可以不同，因此使用支持不等长分片的 ragged AllToAll。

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

NPU 默认对非空本地块使用 fused token permute/unpermute，不构造该路径不需要的 source indices、预排序 expert weights 或逆排列。空块使用通用路径。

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
预生成各 Chunk 的通信 splits 和接收专家 ID
```

这样可以避免重复构造目标 rank、直方图以及多次 device-to-host 同步。额外的无效 ID 计数槽位让所有 rank 在 payload 通信前一致发现越界专家 ID，避免部分 rank 报错后其他 rank 继续等待。

使用 `chunk_size` 时，还需要一次 AllReduce 对齐各 rank 的 Chunk 数，token 较少的 rank 补空 Chunk。这次对齐与批量计数交换是两个独立阶段。

## 6. 反向异步边界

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

## 7. 重计算使用独立 pair

连续流水会跨 pair 预取通信。如果 checkpoint 只重放其中一部分，可能出现集合通信已发起却没有匹配等待。

因此，`recompute=True` 时使用独立 pair：

```text
Pair 0：Chunk 0 + Chunk 1 → 完整 checkpoint 区域
Pair 1：Chunk 2 + Chunk 3 → 完整 checkpoint 区域
末尾仅剩一个 Chunk 时单独成组
```

预取限制在 pair 内。重计算时完整重放该 pair 的 dispatch、专家计算、combine 和等待，Router 与批量通信计数仍在区域外计算。

## 8. Chunk 配置与收益边界

支持两种互斥的切分方式：

| 配置 | 行为 |
| --- | --- |
| `num_chunks=N` | 按固定 Chunk 数等长切分，必要时保留空 Chunk |
| `chunk_size=c` | 每块最多 c 个 token，各 rank 对齐 Chunk 数 |
| 两者均为 0 | 整个输入作为单个 Chunk 执行 |

当前推荐从 N=2 开始，但收益并非随 Chunk 数单调增加：

- Chunk 太少，可能没有足够的独立计算掩盖通信；
- Chunk 太多，会增加索引、排序、集合调用、调度和驻留 buffer 开销；
- 长序列下专家计算占比提高，通信掩盖的相对收益可能下降；
- 显存不足时，应先处理激活和通信工作区峰值，而不是只优化通信。

评估时必须使用相同模型、并行拓扑和 batch 配置，比较稳态耗时、吞吐、峰值显存和数值梯度。

## 9. 模块职责

- `metadata.py`：Chunk ranges、专家计数、通信 splits、接收专家 ID 和跨 rank 对齐。
- `dispatch.py`：路由槽位重排、专家调用、输出加权和聚合。
- `collectives.py`：可微 A2A、异步边界和 buffer 生命周期。
- `scheduler.py`：连续前向流水、独立 pair 重计算和公共 API。

本仓库不实现 Router、专家权重、grouped-GEMM、FSDP 或训练循环，这些能力由调用方或接入框架提供。

接入约定见 [integration.md](integration.md)，实测配置与结果见 [results.md](results.md)，后续优化见 [optimization-roadmap.md](optimization-roadmap.md)。

## 参考

- [HyperParallel Chunk-MoE integration](https://github.com/mindspore-ai/hyper-parallel/pull/1833)
- [MindSpeed-MM Chunk-MoE](https://github.com/Ascend/MindSpeed-MM)
- [Megatron Combined 1F1B](https://docs.nvidia.com/megatron-core/developer-guide/nightly/user-guide/features/moe_a2a_overlap.html)
- [TorchTitan Token Dispatcher](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/moe/token_dispatcher.py)
