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

"""Token permutation, expert dispatch, and weighted output aggregation."""

from dataclasses import dataclass
from typing import Optional

import torch

from chunk_moe.collectives import PendingExchange, launch_exchange, wait_exchange
from chunk_moe.metadata import ChunkMetadata


@dataclass(frozen=True)
class ChunkDispatch:
    """Prepared tensors needed to restore one chunk after expert execution."""

    states: torch.Tensor
    expert_weights: Optional[torch.Tensor]
    source_indices: Optional[torch.Tensor]
    dispatch_order: torch.Tensor
    metadata: ChunkMetadata
    unpermute_indices: Optional[torch.Tensor] = None
    routing_weights: Optional[torch.Tensor] = None


def prepare_dispatch(
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    metadata: ChunkMetadata,
    global_expert_count: int,
    use_fused_permute: bool,
) -> ChunkDispatch:
    """Sort routed slots by global expert ID without re-exchanging counts."""
    token_count, experts_per_token = topk_indices.shape
    flat_states = hidden_states.reshape(token_count, hidden_states.shape[-1])
    expert_indices = topk_indices.reshape(-1)
    if use_fused_permute and hidden_states.device.type == "npu":
        import torch_npu

        states, unpermute_indices = torch_npu.npu_moe_token_permute(
            flat_states,
            topk_indices.to(torch.int32),
        )
        dispatch_order = torch.empty_like(unpermute_indices, dtype=torch.int64)
        dispatch_order.scatter_(
            0,
            unpermute_indices.to(torch.int64),
            torch.arange(unpermute_indices.numel(), device=unpermute_indices.device),
        )
        return ChunkDispatch(
            states,
            None,
            None,
            dispatch_order,
            metadata,
            unpermute_indices,
            topk_weights,
        )

    source_indices = torch.arange(token_count, device=hidden_states.device).repeat_interleave(experts_per_token)
    sort_keys = expert_indices.to(torch.float32) if global_expert_count <= 2**24 else expert_indices
    dispatch_order = sort_keys.argsort()
    states = flat_states[source_indices[dispatch_order]].contiguous()
    expert_weights = topk_weights.reshape(-1).to(dtype=hidden_states.dtype)
    return ChunkDispatch(states, expert_weights, source_indices, dispatch_order, metadata)


def launch_dispatch(dispatch: ChunkDispatch, ep_group: Optional[object]) -> PendingExchange:
    """Start the hidden-state dispatch for one chunk."""
    return launch_exchange(
        dispatch.states,
        dispatch.metadata.receive_counts,
        dispatch.metadata.send_counts,
        ep_group,
    )


def run_experts_and_launch_combine(
    states_exchange: PendingExchange,
    dispatch: ChunkDispatch,
    expert_fn,
    expert_offset: int,
    ep_group: Optional[object],
) -> PendingExchange:
    """Consume dispatch, run local experts, and start the inverse exchange."""
    received_states = wait_exchange(states_exchange, ep_group)
    received_indices = dispatch.metadata.received_expert_indices - expert_offset
    local_outputs = expert_fn(received_states, received_indices)
    if local_outputs.shape != received_states.shape:
        raise ValueError(
            f"expert_fn must preserve the input shape, got {local_outputs.shape} and {received_states.shape}",
        )
    return launch_exchange(
        local_outputs.contiguous(),
        dispatch.metadata.send_counts,
        dispatch.metadata.receive_counts,
        ep_group,
    )


def aggregate_chunk(
    combined_exchange: PendingExchange,
    dispatch: ChunkDispatch,
    token_count: int,
    hidden_size: int,
    ep_group: Optional[object],
) -> torch.Tensor:
    """Restore token order and sum weighted top-k routes for one chunk."""
    combined_outputs = wait_exchange(combined_exchange, ep_group)
    if dispatch.unpermute_indices is not None:
        import torch_npu

        return torch_npu.npu_moe_token_unpermute(
            combined_outputs,
            dispatch.unpermute_indices,
            dispatch.routing_weights,
        ).unsqueeze(0)
    route_order = dispatch.dispatch_order
    weighted = combined_outputs * dispatch.expert_weights[route_order].unsqueeze(-1)
    output = combined_outputs.new_zeros((token_count, hidden_size))
    output.index_add_(0, dispatch.source_indices[route_order], weighted)
    return output.unsqueeze(0)
