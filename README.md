# Chunk-MoE

**English** | [中文](README.zh.md)

Chunk-MoE schedules a PyTorch mixture-of-experts (MoE) layer across an expert-parallel (EP) group. You supply the router and local experts. The router runs once per local batch, then Chunk-MoE splits tokens so that one chunk's AllToAll exchange can overlap another chunk's expert computation.

## Installation

Run from the repository root with Python 3.9+ and PyTorch 2.0+.

```bash
python -m pip install .
```

## Minimal integration

This CPU example routes seven tokens to two of four experts each. With `num_chunks=2`, the first chunk contains four tokens and the second contains three. It runs locally without distributed initialization.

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

## Options

`chunk_moe_forward` accepts `hidden_states` of shape `[T, H]` or `[B, S, H]` and returns the same shape. Pass all other arguments by keyword. For 3D inputs, the router sees `T = B × S` rows.

Here `H` is the hidden size, `K` is the number of experts selected per token, and `R` is the number of routed rows received by this rank for one chunk.

| Required keyword | Contract |
| --- | --- |
| `router_fn` | Takes `[T, H]`. Returns global expert IDs (`int32` or `int64`) followed by weights, both shaped `[T, K]` on the input device with `K > 0`. |
| `expert_fn` | Takes `[R, H]` received rows and `[R]` zero-based local expert IDs. Returns `[R, H]` in the same row order, including when `R=0`. |
| `local_expert_count` | Positive integer giving the number of experts on each EP rank. |

`num_chunks` and `chunk_size` are nonnegative integers. At most one can be positive. Both default to zero, which processes the local batch as one chunk.

| Optional keyword | Default | Behavior |
| --- | --- | --- |
| `ep_group` | `None` | Run locally (EP=1). Pass a process group for distributed routing. NCCL and HCCL use asynchronous exchanges. Other backends use synchronous exchanges. |
| `num_chunks` | `0` | Request a fixed number of chunks, including empty chunks when needed. |
| `chunk_size` | `0` | Limit tokens per chunk. Ranks with fewer chunks participate with empty chunks. |
| `recompute` | `False` | Checkpoint adjacent chunks in pairs. A final unpaired chunk gets its own checkpoint. |
| `use_fused_permute` | `True` | Use fused permutation and restoration for nonempty NPU chunks when `capacity_factor=None`. |
| `explicit_backward` | `False` | Pair inverse exchanges on NCCL/HCCL. Requires `num_chunks=2`, `recompute=False`, a non-adaptive layout and `alternate_ep_group=None`. |
| `chunk_layout` | `"contiguous"` | `"striped"` and `"rotated"` require a positive `num_chunks`. `"adaptive"` requires `num_chunks=2` and may fall back to a single chunk. |
| `capacity_factor` | `None` | Keep all routes by default. A finite positive factor limits routes per expert on each source rank, keeping the highest weights. |
| `padded_exchange` | `False` | Pad peer segments to equal lengths for AllToAll. |
| `alternate_ep_group` | `None` | Use a second group for odd-numbered chunks. Requires `ep_group`, matching backend and rank order, `padded_exchange=True` and `explicit_backward=False`. |

## Validation

The local tests compare outputs and gradients against a direct whole-batch calculation. The two-rank check uses the single-chunk EP path as its reference and runs on CPU/Gloo by default.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
torchrun --standalone --nproc_per_node=2 tests/distributed_check.py
```

For two Ascend devices with `torch_npu` and HCCL, run the distributed check with the NPU backend.

```bash
CHUNK_MOE_DEVICE=npu torchrun --standalone --nproc_per_node=2 tests/distributed_check.py
```

## Documentation

- [Integration guide](docs/integration.md) (Chinese) covers expert ownership, routing limits and compatible options.
- [Algorithm](docs/algorithm.md) (Chinese) shows the four-chunk forward schedule and explains backward communication.
- [HyperParallel benchmarks](docs/chunk_moe.md) (Chinese) report Ascend layer latency and Qwen3-30B-A3B training results.
- [Contributing](CONTRIBUTING.md) · [Coding style](docs/coding-style.md)

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
