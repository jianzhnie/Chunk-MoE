# Chunk-MoE

**English** | [中文](README.zh.md)

Chunk-MoE is a small PyTorch library for pipelined token-chunk execution in expert-parallel Mixture-of-Experts (MoE) layers. It schedules dispatch and combine AllToAll exchanges around adjacent chunks' expert computation and preserves whole-batch routing semantics.

This repository contains only the MoE-layer algorithm. It does not include a trainer, datasets, model definitions, or a distributed training launcher.

## Features

- Continuous N=2 forward pipeline with dispatch prefetch and delayed combine waits.
- One batched expert-count exchange and one host transfer for all chunks in the default layout.
- Fused NPU token permute/unpermute and FP32 expert-ID sort keys when exactly representable.
- Differentiable asynchronous AllToAll on NCCL and HCCL, with a synchronous fallback on other backends.
- Optional independent-pair activation recomputation.
- Start/End autograd boundaries for asynchronous backward exchanges.
- EP=1 execution without distributed initialization.

By default, autograd schedules the inverse exchanges. The optional two-chunk backward schedule launches both inverse combines before expert backward. The amount of overlap depends on the backend and workload.

## Installation

```bash
pip install .
```

Python 3.9+ and PyTorch 2.0+ are required. No framework-specific model package is required.

## Minimal integration

The caller supplies the router and expert functions. This example runs locally and computes input, router, and expert gradients.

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

The API accepts `[T, H]` and `[B, S, H]` inputs and returns the same shape. The router runs once on the flattened local input. For expert parallelism, pass the process group as `ep_group` and supply the experts owned by the local rank.

## Options

| Argument | Meaning |
| --- | --- |
| `num_chunks` | Fixed number of chunks, including empty trailing chunks when necessary. `0` disables fixed-count chunking. |
| `chunk_size` | Maximum tokens per chunk. Ranks are aligned to the same number of collective calls. |
| `recompute` | Recompute independent pairs during backward. Disabled by default. |
| `use_fused_permute` | Enable fused token permute/unpermute for nonempty NPU chunks when capacity is unlimited (default: enabled). |
| `ep_group` | Torch distributed EP process group. `None` means EP=1. |
| `chunk_layout` | Default: `"contiguous"`. Fixed-count chunks also support `"striped"` and `"rotated"`. With two chunks, `"adaptive"` compares route counts and may select whole-batch execution. |
| `capacity_factor` | Default: `None` (keep all routes). A positive factor caps routes per expert on each source rank before chunking, keeping the highest weights. |
| `padded_exchange` | Pad peer segments to a common width for equal-split AllToAll. Disabled by default. |
| `alternate_ep_group` | Optional second group for odd chunks in padded pairs. Both groups must have the same backend and ordered ranks. Requires automatic backward. |
| `explicit_backward` | Experimental paired inverse exchanges on NCCL/HCCL. Requires `num_chunks=2`, `recompute=False`, and a non-adaptive layout. Disabled by default. |

`num_chunks` and `chunk_size` are mutually exclusive. With both set to zero, the MoE layer executes as one chunk. N=2 is the recommended starting point; increasing N can add enough indexing, scheduling, and memory overhead to cancel communication gains.

## Validation

Install the development dependencies with `pip install -e '.[test]'`.

```bash
pytest -q

# Optional two-rank numerical check, not a training run.
torchrun --standalone --nproc_per_node=2 tests/distributed_check.py

# On Ascend, select devices and the backend through the environment.
CHUNK_MOE_DEVICE=npu torchrun --standalone --nproc_per_node=2 tests/distributed_check.py
```

Local tests compare outputs and input, router, and expert gradients against a direct whole-batch implementation. The two-rank check uses the one-chunk EP path as its reference and exercises uneven token counts, empty chunks, fixed-size alignment, recomputation, and invalid expert IDs.

## Documentation

- [Algorithm and implementation](docs/algorithm.md)
- [Integration contract](docs/integration.md)
- [Measured results and limitations](docs/chunk_moe.md)
- [Optimization and validation guide](docs/optimization-guide.md)
- [Coding style](docs/coding-style.md)
- [Contributing](CONTRIBUTING.md)

The production HyperParallel integration is developed separately in [mindspore-ai/hyper-parallel#1833](https://github.com/mindspore-ai/hyper-parallel/pull/1833).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
