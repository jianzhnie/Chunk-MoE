# 接入约定

## Router

`router_fn` 接收 `[T, H]` 的本地 token 状态，返回：

- `topk_indices`: `[T, K]`，全局专家 ID；
- `topk_weights`: `[T, K]`，对应路由权重。

两个返回值的形状必须一致，并与输入位于同一设备。`K` 必须大于零。专家 ID 使用 `torch.int32` 或 `torch.int64`，取值范围为 `[0, local_expert_count * ep_size)`。任一 rank 提供越界 ID 时，所有 EP rank 都会在交换 token 前抛出 `ValueError`。Router 可以包含可训练参数，梯度会正常回传。负载均衡损失和共享专家由调用方处理。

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
- NPU 上未启用容量限制的非空本地 Chunk 默认使用 fused permute/unpermute，空本地 Chunk 使用通用路径；可通过 `use_fused_permute=False` 使用通用路径进行对照。
- 通用排序在全局专家数不超过 2^24 时使用 FP32 排序键，超出精确表示范围时使用原整数类型。

## 调用方职责

核心库不负责：

- FSDP 参数 unshard/reshard；
- 梯度归约；
- Router aux loss；
- 共享专家；
- 训练精度和优化器；
- 数据加载与多节点启动。

如果调用方改变专家参数生命周期或激活重计算方式，应先运行双卡前后向及所有参数梯度一致性检查，再进行性能测试。

## 分块布局与双块反向调度

在所有 EP rank 上使用相同的调度参数。默认 `chunk_layout="contiguous"` 按连续 token 分块。`striped` 将第 i 个 token 放入第 i % N 块；`rotated` 让各 rank 从不同的连续块开始通信。两者均使用固定 `num_chunks`，返回前恢复原 token 顺序。

`chunk_layout="adaptive"` 适用于 `num_chunks=2`。各 rank 交换连续与交错两种布局的路由计数。每轮取各来源 rank 和专家上的最大路由数，再对两轮求和。轮转连续块或轮转交错块的估计值严格低于原连续顺序时才分块，否则整批执行。该选择增加一次元数据通信，耗时收益需按负载测量。

`explicit_backward=True` 适用于固定两块、关闭 pair 重计算且布局非自适应的配置。NCCL/HCCL 先发起两块的逆向 Combine，再执行专家反向；两块的逆向 Dispatch 由各自的专家梯度触发，在返回输入梯度前统一等待。专家参数梯度由 PyTorch autograd 计算。CPU 使用原有同步通信路径。

## 路由容量与等长通信

默认保留全部路由。设置正数 `capacity_factor` 时，每个来源 rank 在分块前为每个全局专家保留至多 `ceil(capacity_factor × T × K / E)` 条路由，其中 T 是本地 token 数，E 是全局专家数。权重大的路由优先，权重相同时按原槽位顺序保留。被丢弃的路由对输出和梯度的贡献为零，保留权重沿用 Router 原值。计数与分发均使用同一掩码。

默认 AllToAll 按实际行数传输。`padded_exchange=True` 将同一块内的所有 peer 分片补齐至该块的最大收发行数，在专家计算和加权聚合前移除填充。最大行数从已有的全组计数得到。该模式支持等长通信，路由偏斜时会增加通信量和缓冲区大小。

可为等长通信传入 `alternate_ep_group`，由调用方预先创建与主 EP 组后端及有序成员相同的第二通信组，并保持至反向结束。调度器按相邻两块执行，奇数编号块的 Dispatch 和 Combine 使用第二组。此组合使用自动反向调度。
