# Chunk-MoE

[English](README.md) | **中文**

Chunk-MoE 是一个轻量级 PyTorch 库，用于在专家并行 Mixture-of-Experts（MoE）层中执行 token 分块流水。它围绕相邻 Chunk 的专家计算调度 dispatch/combine AllToAll 通信，同时保持完整输入上的路由语义。

本仓库只包含 MoE 层算法，不包含 Trainer、数据集、模型定义或分布式训练启动框架。

## 特性

- N=2 连续前向流水，支持 dispatch 预取和延迟 combine 等待。
- 所有 Chunk 合并为一次专家计数交换和一次主机侧传输。
- 支持 fused NPU token permute/unpermute，并在整数可精确表示时使用 FP32 专家 ID 排序键。
- NCCL 和 HCCL 上提供可微异步 AllToAll，其他后端使用同步路径。
- 可选的独立 pair 激活重计算。
- 基于 Start/End autograd 边界的反向异步交换。
- 无需初始化分布式即可执行本地 EP=1。

反向异步执行目前属于实验能力：收益取决于 autograd 在启动和等待之间实际调度的独立计算，不等同于完整的显式反向流水。

## 安装

```bash
pip install .
```

要求 Python 3.9+ 和 PyTorch 2.0+，不依赖特定框架的模型包。

## 最小接入示例

调用方提供 Router 和专家计算函数。以下示例在本地执行，并计算输入、Router 和专家参数的梯度：

```python
import torch

from chunk_moe import chunk_moe_forward

hidden_states = torch.randn(7, 8, requires_grad=True)
router_weight = torch.nn.Parameter(torch.randn(4, 8))
expert_weights = torch.nn.Parameter(torch.randn(4, 8, 8))


def router_fn(states):
    scores = (states @ router_weight.T).softmax(dim=-1)
    weights, indices = scores.topk(2, dim=-1)
    return indices, weights


def expert_fn(states, local_expert_indices):
    return torch.bmm(states.unsqueeze(1), expert_weights[local_expert_indices]).squeeze(1)


output = chunk_moe_forward(
    hidden_states,
    router_fn=router_fn,
    expert_fn=expert_fn,
    local_expert_count=4,
    num_chunks=2,
)
output.square().mean().backward()
```

API 接受 `[T, H]` 和 `[B, S, H]` 输入，并保持输出形状不变。Router 在展平后的完整本地输入上只执行一次。使用专家并行时，通过 `ep_group` 传入进程组，并提供当前 rank 持有的专家。

## 参数

| 参数 | 含义 |
| --- | --- |
| `num_chunks` | 固定 Chunk 数，必要时包含末尾空 Chunk。`0` 表示不按固定数量分块。 |
| `chunk_size` | 每个 Chunk 的最大 token 数。所有 rank 对齐集合通信调用次数。 |
| `recompute` | 反向时重计算独立 pair，默认关闭。 |
| `use_fused_permute` | 在 NPU 上使用 fused token permute/unpermute，默认开启；其他设备使用通用重排路径。 |
| `ep_group` | Torch distributed 专家并行进程组，`None` 表示 EP=1。 |

`num_chunks` 和 `chunk_size` 互斥。两者均为零时，整个 MoE 层作为单个 Chunk 执行。建议从 N=2 开始；继续增加 N 可能因索引、调度和显存开销抵消通信收益。

## 验证

使用 `pip install -e '.[test]'` 安装开发依赖。

```bash
pytest -q

# 可选的双 rank 数值检查，不是训练任务。
torchrun --standalone --nproc_per_node=2 tests/distributed_check.py

# 在 Ascend 上通过环境变量选择设备和后端。
CHUNK_MOE_DEVICE=npu torchrun --standalone --nproc_per_node=2 tests/distributed_check.py
```

本地测试使用直接执行的完整 batch 实现作为参考，比较输出以及输入、Router、专家参数梯度。双 rank 检查以单 Chunk EP 路径为参考，覆盖不同 rank 的 token 数、空 Chunk、固定大小对齐、重计算和非法专家 ID。

## 文档

- [算法与实现](docs/algorithm.md)
- [接入约定](docs/integration.md)
- [实测结果与限制](docs/results.md)
- [通信优化与端到端验证](docs/optimization-and-validation.md)
- [训练框架通信优化调研](docs/framework-optimization-research.md)
- [后续优化方向](docs/optimization-roadmap.md)
- [改进方向实验记录](docs/optimization-experiments.md)
- [代码规范](docs/coding-style.md)
- [贡献指南](CONTRIBUTING.md)

HyperParallel 的生产集成在 [mindspore-ai/hyper-parallel#1833](https://github.com/mindspore-ai/hyper-parallel/pull/1833) 中独立开发。

## 许可证

Apache License 2.0，详见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。
