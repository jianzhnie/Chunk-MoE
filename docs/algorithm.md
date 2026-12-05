# Chunk-MoE 算法与实现

## 问题

专家并行 MoE 层的关键路径包含两次 AllToAll：

```text
路由与本地重排 -> Dispatch A2A -> 本地专家计算 -> Combine A2A -> 输出聚合
```

当一个 MoE 层作为整体执行时，dispatch 和 combine 都直接暴露在关键路径上。Chunk-MoE 沿 token 维切分输入，在相邻 Chunk 的专家计算前发起通信，并在消费结果时等待，为计算与通信重叠提供调度机会。

## 前向流水

N=2 连续调度先启动两个 Chunk 的 dispatch。每次专家计算后预取后两块，并延迟一拍等待前一个 Chunk 的 combine：

```text
时间 ->

Chunk 0: Dispatch -> Expert -> Combine --------> Aggregate
Chunk 1: Dispatch --------> Expert -> Combine --------> Aggregate
Chunk 2:             Dispatch预取 -> Expert -> Combine
Chunk 3:                      Dispatch预取 -> Expert
```

预取跨越 pair 边界，避免每两个 Chunk 都重新填充流水。可选重计算则使用独立 pair，触发重计算时重放整对 Chunk，使已经发起的集合通信均到达对应的等待点。

## 路由与数值语义

路由只在完整本地输入上执行一次。所有 Chunk 共享 top-k 专家 ID 和权重，分块只改变执行顺序，不改变专家选择。输出按原 token 索引恢复并累加 top-k 路由结果。

分块会改变浮点累加和内核调度顺序，因此低精度下允许存在微小数值差异；正确性验证应同时比较输出、输入梯度、路由梯度和专家参数梯度。

## 元数据优化

所有 Chunk 的专家计数合并为一次 AllGather，并合并为一次 host 下载。额外的计数槽位让所有 EP rank 在交换 token 前识别越界专家 ID。每个 Chunk 的通信 splits 和接收专家 ID 在 payload 重排前预计算，避免：

- 每个 Chunk 单独交换专家计数；
- 重复构造目标 rank 和直方图；
- 多次 device-to-host 同步；
- 在专家计算临界区构造通信元数据。

NPU 默认使用 fused token permute/unpermute，并跳过该路径不会使用的 source indices 和 expert weights 预构造。通用路径在全局专家数不超过 2^24 时使用 FP32 排序键，避免 Ascend int64 AiCPU 排序；超出精确表示范围时保留原整数排序。

## 异步通信与生命周期

NCCL/HCCL 使用显式 `async_op=True`。前向仍在消费通信输出前等待。

反向采用 Start/End autograd 配对：

```text
End.backward:   启动反向 A2A，不立即等待
                autograd 可调度其他独立节点
Start.backward: 等待完成，再回传原始输入梯度
```

通信包同时持有 work、实际发送 buffer 和接收 buffer。`.contiguous()` 产生的临时张量也必须存活到 `work.wait()`，不能只保留接收 buffer。

Start 节点等待逆向交换完成后才把输入梯度交给上游。实际计算窗口取决于 autograd 调度，性能收益需要通过端到端测量验证。

## 模块边界

- `metadata.py`：Chunk ranges、专家计数、通信 splits、接收专家 ID。
- `dispatch.py`：路由槽位重排、专家调用、输出加权和聚合。
- `collectives.py`：可微 A2A、异步边界、buffer 生命周期。
- `scheduler.py`：连续前向流水、独立 pair 重计算、公共 API。

本仓库不实现 Router、专家权重、grouped-GEMM、FSDP 或训练循环。

## 参考

- [HyperParallel Chunk-MoE integration](https://github.com/mindspore-ai/hyper-parallel/pull/1833)
- [MindSpeed-MM Chunk-MoE](https://github.com/Ascend/MindSpeed-MM)
- [Megatron Combined 1F1B](https://docs.nvidia.com/megatron-core/developer-guide/nightly/user-guide/features/moe_a2a_overlap.html)
- [TorchTitan Token Dispatcher](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/moe/token_dispatcher.py)
