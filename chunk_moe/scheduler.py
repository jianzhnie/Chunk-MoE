# Copyright 2026 Chunk-MoE contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Continuous N=2 Chunk-MoE scheduling."""

from contextlib import nullcontext
from typing import Any, Callable, List, NamedTuple, Optional, Tuple

import torch
from torch.utils import checkpoint

from chunk_moe.dispatch import (
    ChunkDispatch,
    aggregate_chunk,
    launch_dispatch,
    prepare_dispatch,
    run_experts_and_launch_combine,
)
from chunk_moe.metadata import ChunkMetadata, ep_group_rank, ep_group_size, prepare_chunk_plan, validate_chunk_options

RouterFn = Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]
ExpertFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class ChunkInputs(NamedTuple):
    hidden_states: torch.Tensor
    topk_indices: torch.Tensor
    topk_weights: torch.Tensor
    ranges: List[Tuple[int, int]]
    metadata: List[ChunkMetadata]
    global_expert_count: int
    use_fused_permute: bool


def materialize_chunk_dispatch(inputs: ChunkInputs, index: int) -> ChunkDispatch:
    start, end = inputs.ranges[index]
    return prepare_dispatch(
        inputs.hidden_states[start:end],
        inputs.topk_indices[start:end],
        inputs.topk_weights[start:end],
        inputs.metadata[index],
        inputs.global_expert_count,
        inputs.use_fused_permute,
    )


def forward_pipeline(
    inputs: ChunkInputs,
    expert_fn: ExpertFn,
    ep_group: Optional[Any],
    expert_offset: int,
) -> torch.Tensor:
    """Keep one chunk of communication lookahead across pair boundaries."""
    chunk_count = len(inputs.metadata)
    dispatches = [None] * chunk_count
    states = [None] * chunk_count
    combined = [None] * chunk_count

    def prefetch(index: int) -> None:
        dispatches[index] = materialize_chunk_dispatch(inputs, index)
        states[index] = launch_dispatch(dispatches[index], ep_group)

    prefetch(0)
    if chunk_count > 1:
        prefetch(1)
    outputs = []
    for index in range(chunk_count):
        combined[index] = run_experts_and_launch_combine(
            states[index],
            dispatches[index],
            expert_fn,
            expert_offset,
            ep_group,
        )
        if index + 2 < chunk_count:
            prefetch(index + 2)
        if index > 0:
            previous = index - 1
            start, end = inputs.ranges[previous]
            outputs.append(
                aggregate_chunk(
                    combined[previous],
                    dispatches[previous],
                    end - start,
                    inputs.hidden_states.shape[-1],
                    ep_group,
                )
            )
            combined[previous] = None
            states[previous] = None
            dispatches[previous] = None
    start, end = inputs.ranges[-1]
    outputs.append(
        aggregate_chunk(
            combined[-1],
            dispatches[-1],
            end - start,
            inputs.hidden_states.shape[-1],
            ep_group,
        )
    )
    return torch.cat(outputs, dim=1)


def forward_pair(
    inputs: ChunkInputs,
    expert_fn: ExpertFn,
    ep_group: Optional[Any],
    expert_offset: int,
    index: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run an independent pair so checkpointing never replays another pair's collectives."""
    has_next = index + 1 < len(inputs.metadata)
    current = materialize_chunk_dispatch(inputs, index)
    current_states = launch_dispatch(current, ep_group)
    following = None
    next_states = None
    if has_next:
        following = materialize_chunk_dispatch(inputs, index + 1)
        next_states = launch_dispatch(following, ep_group)
    current_combined = run_experts_and_launch_combine(
        current_states,
        current,
        expert_fn,
        expert_offset,
        ep_group,
    )
    next_combined = None
    if has_next:
        next_combined = run_experts_and_launch_combine(
            next_states,
            following,
            expert_fn,
            expert_offset,
            ep_group,
        )
    start, end = inputs.ranges[index]
    current_output = aggregate_chunk(
        current_combined,
        current,
        end - start,
        inputs.hidden_states.shape[-1],
        ep_group,
    )
    next_output = None
    if has_next:
        start, end = inputs.ranges[index + 1]
        next_output = aggregate_chunk(
            next_combined,
            following,
            end - start,
            inputs.hidden_states.shape[-1],
            ep_group,
        )
    return current_output, next_output


def run_forward(
    inputs: ChunkInputs,
    expert_fn: ExpertFn,
    ep_group: Optional[Any],
    expert_offset: int,
    recompute: bool,
) -> torch.Tensor:
    if not recompute:
        return forward_pipeline(inputs, expert_fn, ep_group, expert_offset)
    outputs = []
    for index in range(0, len(inputs.metadata), 2):
        # Replay the full pair so every launch reaches its wait. PyTorch 2.0 always replays fully.
        with getattr(checkpoint, "set_checkpoint_early_stop", nullcontext)(False):
            current, following = checkpoint.checkpoint(
                forward_pair,
                inputs,
                expert_fn,
                ep_group,
                expert_offset,
                index,
                use_reentrant=False,
            )
        outputs.append(current)
        if following is not None:
            outputs.append(following)
    return torch.cat(outputs, dim=1)


def chunk_moe_forward(
    hidden_states: torch.Tensor,
    *,
    router_fn: RouterFn,
    expert_fn: ExpertFn,
    local_expert_count: int,
    ep_group: Optional[Any] = None,
    num_chunks: int = 0,
    chunk_size: int = 0,
    recompute: bool = False,
    use_fused_permute: bool = True,
) -> torch.Tensor:
    """Route once, then execute token chunks with pipelined expert-parallel communication.

    Two dispatches are issued before the first expert computation. Each expert
    step prefetches the chunk two positions ahead, while the previous combine
    waits until the current expert step has finished. NCCL and HCCL use explicit
    asynchronous exchanges. Other backends retain synchronous execution.

    Args:
        hidden_states: Local token states with shape ``[T, H]`` or ``[B, S, H]``.
        router_fn: Callable accepting flattened ``[T, H]`` states and returning
            ``(topk_indices, topk_weights)``, each with shape ``[T, K]``.
        expert_fn: Callable accepting received states and zero-based local expert
            IDs. It must return a tensor with the same shape as its input states.
        local_expert_count: Number of experts owned by each EP rank.
        ep_group: Expert-parallel process group. ``None`` selects local EP=1 execution.
        num_chunks: Fixed number of chunks. Zero disables fixed-count chunking.
        chunk_size: Maximum tokens per chunk. Mutually exclusive with ``num_chunks``.
        recompute: Recompute independent pairs during backward.
        use_fused_permute: Use fused token permutation on NPU. Other devices
            always use the generic permutation path.

    Returns:
        Weighted expert output with the same shape as ``hidden_states``.
    """
    if not isinstance(recompute, bool):
        raise ValueError(f"recompute must be a boolean, got {recompute!r}")
    if not isinstance(use_fused_permute, bool):
        raise ValueError(f"use_fused_permute must be a boolean, got {use_fused_permute!r}")
    validate_chunk_options(num_chunks, chunk_size)
    if isinstance(local_expert_count, bool) or not isinstance(local_expert_count, int) or local_expert_count <= 0:
        raise ValueError("local_expert_count must be a positive integer")
    original_shape = hidden_states.shape
    if hidden_states.ndim not in (2, 3):
        raise ValueError(f"hidden_states must have shape [T, H] or [B, S, H], got {original_shape}")
    flat_states = hidden_states.flatten(0, 1) if hidden_states.ndim == 3 else hidden_states
    routes = router_fn(flat_states)
    if not isinstance(routes, (tuple, list)) or len(routes) != 2:
        raise ValueError("router_fn must return a pair of tensors")
    topk_indices, topk_weights = routes
    if (
        not isinstance(topk_indices, torch.Tensor)
        or not isinstance(topk_weights, torch.Tensor)
        or topk_indices.ndim != 2
        or topk_indices.shape != topk_weights.shape
        or topk_indices.shape[0] != flat_states.shape[0]
        or topk_indices.shape[1] == 0
    ):
        raise ValueError("router_fn must return tensors with matching [T, K] shapes and K > 0")
    if topk_indices.device != flat_states.device or topk_weights.device != flat_states.device:
        raise ValueError("router_fn outputs must be on the same device as hidden_states")
    if topk_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("router_fn expert IDs must have dtype int32 or int64")
    ep_size = ep_group_size(ep_group)
    ep_rank = ep_group_rank(ep_group)
    plan = prepare_chunk_plan(topk_indices, local_expert_count, ep_group, num_chunks, chunk_size)
    inputs = ChunkInputs(
        flat_states,
        topk_indices,
        topk_weights,
        plan.ranges,
        plan.metadata,
        local_expert_count * ep_size,
        use_fused_permute,
    )
    output = run_forward(inputs, expert_fn, ep_group, ep_rank * local_expert_count, recompute)
    return output.view_as(hidden_states)
