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

import math
from contextlib import nullcontext
from typing import Any, Callable, List, NamedTuple, Optional, Tuple

import torch
import torch.distributed as dist
from torch.utils import checkpoint

from chunk_moe.collectives import PairedCombineEnd, PairedDispatchStart, PendingExchange
from chunk_moe.dispatch import (
    ChunkDispatch,
    aggregate_chunk,
    launch_dispatch,
    pad_peers,
    prepare_dispatch,
    run_experts_and_launch_combine,
)
from chunk_moe.metadata import (
    ChunkMetadata,
    capacity_mask,
    ep_group_size,
    prepare_chunk_plan,
    token_layout,
    validate_chunk_options,
)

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
    keep: Optional[torch.Tensor] = None
    alternate_ep_group: Optional[Any] = None


def materialize_chunk_dispatch(inputs: ChunkInputs, index: int) -> ChunkDispatch:
    start, end = inputs.ranges[index]
    return prepare_dispatch(
        inputs.hidden_states[start:end],
        inputs.topk_indices[start:end],
        inputs.topk_weights[start:end],
        inputs.metadata[index],
        inputs.global_expert_count,
        inputs.use_fused_permute,
        None if inputs.keep is None else inputs.keep[start:end],
    )


def forward_pipeline(
    inputs: ChunkInputs,
    expert_fn: ExpertFn,
    ep_group: Optional[Any],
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
    index: int,
    explicit_backward: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run an independent pair so checkpointing never replays another pair's collectives."""
    next_group = ep_group if inputs.alternate_ep_group is None else inputs.alternate_ep_group
    has_next = index + 1 < len(inputs.metadata)
    current = materialize_chunk_dispatch(inputs, index)
    following = None
    next_states = None
    paired = explicit_backward and ep_group_size(ep_group) > 1 and dist.get_backend(ep_group) in ("nccl", "hccl")
    if paired:
        following = materialize_chunk_dispatch(inputs, index + 1)
        m0, m1 = current.metadata, following.metadata
        h0, x0, h1, x1 = PairedDispatchStart.apply(
            pad_peers(current.states, m0.send_counts, m0.padded_rows_per_peer),
            pad_peers(following.states, m1.send_counts, m1.padded_rows_per_peer),
            m0,
            m1,
            ep_group,
        )
        current_states = PendingExchange(x0, m0.wire_send, m0.wire_receive, h0)
        next_states = PendingExchange(x1, m1.wire_send, m1.wire_receive, h1)
    else:
        current_states = launch_dispatch(current, ep_group)
        if has_next:
            following = materialize_chunk_dispatch(inputs, index + 1)
            next_states = launch_dispatch(following, next_group)
    current_combined = run_experts_and_launch_combine(
        current_states,
        current,
        expert_fn,
        ep_group,
    )
    next_combined = None
    if has_next:
        next_combined = run_experts_and_launch_combine(
            next_states,
            following,
            expert_fn,
            next_group,
        )
    if paired and current_combined.output.requires_grad == next_combined.output.requires_grad:
        current_combined.output, next_combined.output = PairedCombineEnd.apply(
            current_combined.output, next_combined.output, current_combined, next_combined, ep_group
        )
        current_combined.comm = next_combined.comm = None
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
            next_group,
        )
    return current_output, next_output


def run_forward(
    inputs: ChunkInputs,
    expert_fn: ExpertFn,
    ep_group: Optional[Any],
    recompute: bool,
) -> torch.Tensor:
    if not recompute and inputs.alternate_ep_group is None:
        return forward_pipeline(inputs, expert_fn, ep_group)
    outputs = []
    for index in range(0, len(inputs.metadata), 2):
        if recompute:
            # Replay the full pair so every launch reaches its wait. PyTorch 2.0 always replays fully.
            with getattr(checkpoint, "set_checkpoint_early_stop", nullcontext)(False):
                current, following = checkpoint.checkpoint(
                    forward_pair,
                    inputs,
                    expert_fn,
                    ep_group,
                    index,
                    use_reentrant=False,
                )
        else:
            current, following = forward_pair(inputs, expert_fn, ep_group, index)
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
    explicit_backward: bool = False,
    chunk_layout: str = "contiguous",
    capacity_factor: Optional[float] = None,
    padded_exchange: bool = False,
    alternate_ep_group: Optional[Any] = None,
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
        alternate_ep_group: Optional second communicator for odd chunks in padded pairs.
            Must have the same backend and ordered ranks as ep_group.
        padded_exchange: Pad peer segments to a common width for equal-split AllToAll.
        capacity_factor: Optional positive multiplier of the mean routes per global expert on this rank.
            Higher routing weights take priority before chunking.
        chunk_layout: Contiguous, striped, rank-rotated, or adaptive token layout.
            Use lowercase names. Adaptive selects between whole-batch and rotated two-chunk layouts.
        explicit_backward: Schedule both inverse combines before expert backward on NCCL/HCCL.
            Requires two fixed chunks and recompute=False.
        recompute: Recompute independent pairs during backward.
        use_fused_permute: Use fused token permutation on NPU. Other devices
            always use the generic permutation path.

    Returns:
        Weighted expert output with the same shape as ``hidden_states``.
    """
    validate_chunk_options(num_chunks, chunk_size)
    if not isinstance(recompute, bool):
        raise ValueError(f"recompute must be a boolean, got {recompute!r}")
    if not isinstance(use_fused_permute, bool):
        raise ValueError(f"use_fused_permute must be a boolean, got {use_fused_permute!r}")
    if not isinstance(explicit_backward, bool):
        raise ValueError("explicit_backward must be a boolean")
    if explicit_backward and (recompute or num_chunks != 2):
        raise ValueError("explicit_backward requires num_chunks=2 and recompute=False")
    if chunk_layout not in ("contiguous", "striped", "rotated", "adaptive"):
        raise ValueError("Unknown chunk_layout")
    if chunk_layout != "contiguous" and num_chunks < 1:
        raise ValueError("Non-contiguous layouts require fixed num_chunks")
    if chunk_layout == "adaptive" and (num_chunks != 2 or explicit_backward):
        raise ValueError("adaptive requires num_chunks=2 and automatic backward")
    if alternate_ep_group is not None:
        if ep_group is None or not padded_exchange or explicit_backward:
            raise ValueError("alternate_ep_group requires ep_group, padded_exchange=True and automatic backward")
        if dist.get_process_group_ranks(ep_group) != dist.get_process_group_ranks(
            alternate_ep_group
        ) or dist.get_backend(ep_group) != dist.get_backend(alternate_ep_group):
            raise ValueError("alternate_ep_group must match the EP backend and ordered ranks")
    if not isinstance(padded_exchange, bool):
        raise ValueError("padded_exchange must be a boolean")
    if capacity_factor is not None and (
        isinstance(capacity_factor, bool)
        or not isinstance(capacity_factor, (int, float))
        or not math.isfinite(capacity_factor)
        or capacity_factor <= 0
    ):
        raise ValueError("capacity_factor must be a finite positive number or None")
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
    keep = (
        None
        if capacity_factor is None
        else capacity_mask(topk_indices, topk_weights, local_expert_count * ep_size, capacity_factor)
    )
    order, ranges = None, None
    if chunk_layout != "contiguous":
        order, ranges = token_layout(
            topk_indices, num_chunks, chunk_layout, local_expert_count * ep_size, ep_group, keep
        )
        if order is not None:
            if keep is not None:
                keep = keep[order]
            flat_states = flat_states[order]
            topk_indices = topk_indices[order]
            topk_weights = topk_weights[order]
    plan = prepare_chunk_plan(
        topk_indices, local_expert_count, ep_group, num_chunks, chunk_size, ranges, keep, padded_exchange
    )
    inputs = ChunkInputs(
        flat_states,
        topk_indices,
        topk_weights,
        plan.ranges,
        plan.metadata,
        local_expert_count * ep_size,
        use_fused_permute,
        keep,
        alternate_ep_group,
    )
    if explicit_backward:
        first, second = forward_pair(inputs, expert_fn, ep_group, 0, True)
        output = torch.cat((first, second), dim=1)
    else:
        output = run_forward(inputs, expert_fn, ep_group, recompute)
    if order is not None:
        output = torch.empty_like(output).index_copy_(1, order, output)
    return output.view_as(hidden_states)
