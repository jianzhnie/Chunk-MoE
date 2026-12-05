# Chunk-MoE

Chunk-MoE is a small PyTorch library for pipelined token-chunk execution in expert-parallel Mixture-of-Experts (MoE) layers. It overlaps dispatch/combine AllToAll communication with adjacent chunks' expert computation while preserving whole-batch routing semantics.

This repository contains only the MoE-layer algorithm. It does not include a trainer, datasets, model definitions, or a distributed training launcher.

## Features

- Continuous N=2 forward pipeline with dispatch prefetch and delayed combine waits.
- One batched expert-count exchange and one host transfer for all chunks.
- Fused NPU token permute/unpermute and FP32 expert-ID sort keys when exactly representable.
- Differentiable asynchronous AllToAll on NCCL and HCCL, with a synchronous fallback on other backends.
- Optional independent-pair activation recomputation.
- Start/End autograd boundaries for asynchronous backward exchanges.
- EP=1 execution without distributed initialization.

Backward asynchronous execution is experimental: its benefit depends on the independent work that autograd schedules between launch and wait. It is not a full explicit backward pipeline.

## Installation

```bash
pip install .
```

Python 3.9+ and PyTorch 2.0+ are required. No framework-specific model package is required.

## Minimal integration

The caller owns the router and local expert implementation:

```python
from chunk_moe import chunk_moe_forward


def router_fn(hidden_states):
    # hidden_states: [T, H]
    # Return topk_indices and topk_weights, both [T, K].
    return topk_indices, topk_weights


def expert_fn(received_states, local_expert_indices):
    # received_states: [R, H]
    # local_expert_indices: zero-based IDs on this EP rank, [R]
    # Implement grouped GEMM, packed experts, or a custom expert loop.
    return expert_outputs  # [R, H]


output = chunk_moe_forward(
    hidden_states,  # [T, H] or [B, S, H]
    router_fn=router_fn,
    expert_fn=expert_fn,
    local_expert_count=experts_per_rank,
    ep_group=ep_group,  # None selects local EP=1 execution
    num_chunks=2,
    recompute=False,
)
```

The output has the same shape as `hidden_states`. Routing runs once on the complete local input, so chunk boundaries do not change top-k selection.

## Options

| Argument | Meaning |
| --- | --- |
| `num_chunks` | Fixed number of chunks, including empty trailing chunks when necessary. `0` disables fixed-count chunking. |
| `chunk_size` | Maximum tokens per chunk. Ranks are aligned to the same number of collective calls. |
| `recompute` | Recompute independent pairs during backward. Disabled by default. |
| `use_fused_permute` | Use fused token permute/unpermute on NPU. Enabled by default; other devices use generic permutation. |
| `ep_group` | Torch distributed EP process group. `None` means EP=1. |

`num_chunks` and `chunk_size` are mutually exclusive. With both set to zero, the MoE layer executes as one chunk. N=2 is the recommended starting point; increasing N can add enough indexing, scheduling, and memory overhead to cancel communication gains.

## Validation

```bash
pytest -q

# Optional two-rank numerical check, not a training run.
torchrun --standalone --nproc_per_node=2 tests/distributed_check.py

# On Ascend, select devices and the backend through the environment.
CHUNK_MOE_DEVICE=npu torchrun --standalone --nproc_per_node=2 tests/distributed_check.py
```

The checks compare whole-batch and chunked outputs, input/router/expert gradients, empty inputs and chunks, uneven chunks, invalid expert IDs, recomputation, scheduling order, and asynchronous buffer lifetime.

## Documentation

- [Algorithm and implementation](docs/algorithm.md)
- [Integration contract](docs/integration.md)
- [Measured results and limitations](docs/results.md)
- [Coding style](docs/coding-style.md)
- [Contributing](CONTRIBUTING.md)

The production HyperParallel integration is developed separately in [mindspore-ai/hyper-parallel#1833](https://github.com/mindspore-ai/hyper-parallel/pull/1833).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
