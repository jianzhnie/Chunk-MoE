# Chunk-MoE

[English](README.md) | **中文**

Chunk-MoE 为 PyTorch 混合专家（MoE）层调度专家并行（EP）通信。调用方提供路由器和本地专家。路由器对本地整批输入执行一次，随后按 token 分块，让一个块的 AllToAll 通信有机会与相邻块的专家计算重叠。

## 安装

在仓库根目录执行安装命令。环境要求为 Python 3.9+ 和 PyTorch 2.0+。

```bash
python -m pip install .
```

## 最小接入示例

示例在本地 CPU 上运行，无需初始化分布式环境。路由器为每个 token 从 4 个专家中选出 2 个。`num_chunks=2` 将 7 个 token 连续切为两块，分别包含 4 个和 3 个 token。

```python
import torch

from chunk_moe import chunk_moe_forward

torch.manual_seed(0)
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

assert output.shape == hidden_states.shape
assert all(t.grad is not None for t in (hidden_states, router_weight, expert_weights))
```

## 参数

`chunk_moe_forward` 接收形状为 `[T, H]` 或 `[B, S, H]` 的 `hidden_states`，返回相同形状的张量。其余参数均按关键字传入。三维输入会先展平，路由器接收 `T = B × S` 行。

`H` 是隐藏维度，`K` 是每个 token 选中的专家数，`R` 是当前 rank 在一个块内收到的路由行数。

| 必填关键字参数 | 约定 |
| --- | --- |
| `router_fn` | 接收 `[T, H]`，依次返回全局专家 ID（`int32` 或 `int64`）和路由权重。两者形状均为 `[T, K]`，与输入在同一设备上，且 `K > 0`。 |
| `expert_fn` | 接收 `[R, H]` 的输入和 `[R]` 的本地专家 ID（从 0 开始）。按原行序返回 `[R, H]`，需支持 `R=0`。 |
| `local_expert_count` | 每个 EP rank 持有的专家数，取正整数。 |

`num_chunks` 和 `chunk_size` 均为非负整数，最多一个大于零。默认两者均为零，整批作为一个块执行。

| 可选关键字参数 | 默认值 | 行为 |
| --- | --- | --- |
| `ep_group` | `None` | 默认在本地执行（EP=1）。跨 rank 路由时传入进程组。NCCL 和 HCCL 使用异步交换，其他后端使用同步交换。 |
| `num_chunks` | `0` | 指定块数，必要时保留空块。 |
| `chunk_size` | `0` | 限制每块的 token 数，块数较少的 rank 用空块补齐。 |
| `recompute` | `False` | 相邻两块共用一个重计算区域，末尾落单的块独立成组。 |
| `use_fused_permute` | `True` | 当 `capacity_factor=None` 时，NPU 上的非空本地块使用融合置换与还原。 |
| `explicit_backward` | `False` | 在 NCCL/HCCL 上成对调度逆向通信。要求 `num_chunks=2`、`recompute=False`、`alternate_ep_group=None`，且布局不能为 `"adaptive"`。 |
| `chunk_layout` | `"contiguous"` | `"striped"` 和 `"rotated"` 要求 `num_chunks` 为正整数。`"adaptive"` 要求 `num_chunks=2`，可回退到整批执行。 |
| `capacity_factor` | `None` | 默认保留全部路由。设为有限正数后，限制各来源 rank 发往每个专家的路由数，优先保留高权重路由。 |
| `padded_exchange` | `False` | 将各通信分片补齐至相同长度后执行 AllToAll。 |
| `alternate_ep_group` | `None` | 为奇数编号块指定第二个 EP 组。要求传入 `ep_group`，设置 `padded_exchange=True`、`explicit_backward=False`。两组的后端及 rank 顺序须一致。 |

## 验证

本地测试以直接执行整批计算为参考，比较输出和梯度。双进程检查以单块 EP 路径为参考，默认使用 CPU/Gloo。

```bash
python -m pip install -e '.[test]'
python -m pytest -q
torchrun --standalone --nproc_per_node=2 tests/distributed_check.py
```

在有两张可用 Ascend NPU 的环境中，安装 `torch_npu` 并配置 HCCL 后运行双卡检查。

```bash
CHUNK_MOE_DEVICE=npu torchrun --standalone --nproc_per_node=2 tests/distributed_check.py
```

## 文档

- [接入指南](docs/integration.md)介绍专家归属、路由容量和参数组合。
- [算法说明](docs/algorithm.md)展示四块前向流水，并说明反向通信的时序。
- [HyperParallel 性能报告](docs/chunk_moe.md)记录 Ascend 单层延迟和 Qwen3-30B-A3B 训练结果。
- [贡献指南](CONTRIBUTING.md) · [代码规范](docs/coding-style.md)

## 许可证

Apache License 2.0，详见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。
