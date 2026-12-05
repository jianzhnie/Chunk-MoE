# 接入约定

## Router

`router_fn` 接收 `[T, H]` 的本地 token 状态，返回：

- `topk_indices`: `[T, K]`，全局专家 ID；
- `topk_weights`: `[T, K]`，对应路由权重。

两个返回值的形状必须一致，并与输入位于同一设备。`K` 必须大于零。专家 ID 使用 `torch.int32` 或 `torch.int64`，取值范围为 `[0, local_expert_count * ep_size)`。任一 rank 提供越界 ID 时，所有 EP rank 都会在交换 token 前抛出 `ValueError`。Router 可以包含可训练参数，梯度会正常回传。负载均衡损失、capacity limit 和共享专家由调用方处理，当前核心 API 不接管这些语义。

## Experts

`expert_fn(states, local_expert_indices)` 接收：

- `states`: `[R, H]`，按来源 rank 和专家排列的接收 token；
- `local_expert_indices`: `[R]`，当前 rank 内的零基专家 ID。

返回值必须与 `states` 形状相同。可以使用 grouped-GEMM、packed experts 或普通专家循环。专家函数应支持 `R=0`，并在训练时保留输入和参数的计算图。

## 并行约束

- 所有 EP rank 必须使用相同的全局专家数、top-k、本地专家数和分块、重计算配置，并共同参与前向和反向。
- 全局专家 ID 按 rank 连续划分：`[rank * local_expert_count, (rank + 1) * local_expert_count)`。
- `num_chunks` 在所有 rank 上生成相同数量的集合调用。
- `chunk_size` 通过 AllReduce 对齐最大 Chunk 数，必要时补空 Chunk。所有 rank 都没有本地 token 时也保留一个空 Chunk。
- NCCL/HCCL 使用 ragged 异步 A2A；其他后端退化为同步 ragged A2A。
- 未初始化分布式时传 `ep_group=None`，使用本地 EP=1 路径。
- NPU 上非空本地 Chunk 默认使用 fused permute/unpermute，空本地 Chunk 使用通用路径；可通过 `use_fused_permute=False` 使用通用路径进行对照。
- 通用排序在全局专家数不超过 2^24 时使用 FP32 排序键，超出精确表示范围时使用原整数类型。

## 调用方职责

核心库不负责：

- FSDP 参数 unshard/reshard；
- 梯度归约；
- Router aux loss；
- Token dropping 和 capacity factor；
- 共享专家；
- 训练精度和优化器；
- 数据加载与多节点启动。

如果调用方改变专家参数生命周期或激活重计算方式，应先运行双卡前后向及所有参数梯度一致性检查，再进行性能测试。
