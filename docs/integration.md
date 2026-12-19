# Chunk-MoE 接入指南

从 `chunk_moe` 导入 `chunk_moe_forward`。调用方提供路由器、当前 rank 的专家和进程组。共享专家、路由辅助损失、FSDP 参数管理和梯度归约由训练框架处理。可先运行 [README 中的本地示例](../README.zh.md#最小接入示例)，再按下文接入 EP 组。

## 输入与回调

`hidden_states` 的形状为 `[T, H]` 或 `[B, S, H]`，其中 H 是隐藏维度。对三维输入，先合并前两维得到 `T = B × S` 个本地 token。返回值与输入形状相同，行序与原 token 一致。

| 回调 | 输入 | 返回值 |
| --- | --- | --- |
| `router_fn(states)` | 本地整批输入 `[T, H]` | `(topk_indices, topk_weights)`，均为 `[T, K]`，与输入在同一设备上，`K > 0` |
| `expert_fn(states, local_expert_indices)` | 每块接收的 `[R, H]` 行及其本地专家 ID `[R]` | 按接收行序返回 `[R, H]` 的专家输出 |

`K` 表示每个 token 选择的专家数。`torch.topk` 先返回权重，再返回索引。实现 `router_fn` 时要交换两者的顺序。索引必须是 `torch.int32` 或 `torch.int64`。路由器参数的梯度通过 `topk_weights` 回传。

`R` 是当前块从所有来源 rank 收到的有效路由行数。接收行先按来源 rank 排列，每个来源内部再按专家排列。同一专家的输入可能分散在多个来源段中。若使用 grouped-GEMM 按专家重新分组，返回前须恢复接收行序。即使 `R=0`，也要返回 `[0, H]`，训练时保留输入和参数的梯度路径。

## 专家编号与进程组

`ep_group=None` 始终表示本地执行，即使进程已初始化分布式环境。要使用整个默认进程组，显式传入 `ep_group=torch.distributed.group.WORLD`。

设 EP 组有 P 个 rank，每个 rank 持有 L 个专家（`local_expert_count=L`，正整数）。路由器返回的全局专家 ID 必须在 `[0, P × L)` 内。全局专家 `e` 位于组内 rank `e // L`，传给该 rank 的本地 ID 为 `e % L`。任一来源给出越界 ID 时，组内所有 rank 都会在交换 token 前抛出 `ValueError`。

各 rank 可以有不同的 T，但须使用一致的 L、K 和调度配置，并按相同顺序参与集合通信。即使本地没有 token，也要调用前向并在训练时参与反向。

## 分块与布局

`num_chunks` 和 `chunk_size` 均为非负整数，最多一个大于零，均为零时整批执行。

- `chunk_size=c` 将连续 token 切为每块至多 c 行，所有 rank 对齐到组内最大块数。例如两个 rank 分别有 7 和 4 个 token，设置 `chunk_size=3` 后，各轮块长分别为 `[3, 3, 1]` 和 `[3, 1, 0]`。全组输入为空时仍执行一块。
- `num_chunks=N` 指定块数。默认连续布局的块长上限为 `ceil(T / N)`，末尾可能有短块或空块。其他布局要求显式指定正整数 N。

以 `T=7`、`num_chunks=3` 为例，表中数字是从 0 开始的本地 token 编号。

| `chunk_layout` | 首轮 | 第二轮 | 第三轮 |
| --- | --- | --- | --- |
| `"contiguous"` | 0, 1, 2 | 3, 4, 5 | 6 |
| `"striped"` | 0, 3, 6 | 1, 4 | 2, 5 |
| `"rotated"`，组内 rank 1 | 3, 4, 5 | 6 | 0, 1, 2 |

`"striped"` 将 token `i` 分配给第 `i % N` 块。`"rotated"` 从连续布局的第 `rank % N` 块开始，循环处理其余块。`"adaptive"` 只接受 `num_chunks=2`，根据全组路由计数选择轮转连续、轮转交错或整批执行。选择规则见[路由与通信元数据](algorithm.md#路由与通信元数据)。

## 路由容量

默认 `capacity_factor=None`，保留所有路由。设全局专家数 `E = P × L`。将 `capacity_factor` 设为有限正数后，每个来源 rank 向每个专家最多发送 `ceil(min(capacity_factor, E) × T × K / E)` 条路由。优先保留权重较大的路由，权重相同时按原槽位顺序保留。

容量筛选在分块前完成。被丢弃的路由不参与分发和聚合，保留的权重不重新归一化。一个 token 的所有路由都被丢弃时，该 token 的输出为零。

## 选项组合

| 选项 | 生效条件与行为 |
| --- | --- |
| `use_fused_permute=True` | 仅用于未设置容量上限的非空 NPU 块。将 `capacity_factor` 设为正数时，即使没有路由被丢弃，也会使用通用路径。 |
| `padded_exchange=True` | 默认按实际行数传输。开启后，同一块内的所有收发分片补齐至该块最大分片的行数。专家计算和聚合前去掉填充。路由偏斜时，传输量和缓冲区可能增加。 |
| `alternate_ep_group` | 传入 `ep_group`，启用 `padded_exchange=True`。第二组须与主组后端、成员及顺序一致，用于奇数编号块的分发与回传。两组都须保留到反向结束。 |
| `recompute=True` | 可与第二通信组一起使用。路由器和计数交换都在[重计算区域](algorithm.md#反向传播与重计算)之外。 |
| `explicit_backward=True` | 要求 `num_chunks=2`、`recompute=False`、`alternate_ep_group=None`，且布局不能为 `"adaptive"`。多 rank 的 NCCL/HCCL 组使用双块反向调度，Gloo 采用同步交换。 |

[双进程验证](../README.zh.md#验证)以单块 EP 执行为参照，比较输出、输入梯度、路由器梯度和专家参数梯度。接入自己的专家内核时，可参考[验证脚本](../tests/distributed_check.py)中的对照方法。
