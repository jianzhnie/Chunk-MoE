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
from typing import Callable, Optional

import torch

from chunk_moe.collectives import PendingExchange, launch_exchange, wait_exchange
from chunk_moe.metadata import ChunkMetadata


@dataclass(frozen=True)
class ChunkDispatch:
    """Prepared tensors needed to restore one chunk after expert execution."""

    states: torch.Tensor
    expert_weights: Optional[torch.Tensor]
    source_indices: Optional[torch.Tensor]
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
    keep: Optional[torch.Tensor] = None,
) -> ChunkDispatch:
    """Sort routed slots by global expert ID without re-exchanging counts."""
    token_count, experts_per_token = topk_indices.shape
    flat_states = hidden_states.reshape(token_count, hidden_states.shape[-1])
    expert_indices = topk_indices.reshape(-1)
    if keep is None and use_fused_permute and token_count > 0 and hidden_states.device.type == "npu":
        import torch_npu

        states, unpermute_indices = torch_npu.npu_moe_token_permute(
            flat_states,
            topk_indices.to(torch.int32),
        )
        return ChunkDispatch(states, None, None, metadata, unpermute_indices, topk_weights)

    if keep is not None:
        slots = keep.reshape(-1).nonzero().flatten()
        expert_indices = expert_indices[slots]
    sort_keys = expert_indices.to(torch.float32) if global_expert_count <= 2**24 else expert_indices
    dispatch_order = sort_keys.argsort()
    if keep is not None:
        dispatch_order = slots[dispatch_order]
    source_indices = dispatch_order.div(experts_per_token, rounding_mode="floor")
    states = flat_states[source_indices]
    expert_weights = topk_weights.reshape(-1).to(dtype=hidden_states.dtype)[dispatch_order]
    return ChunkDispatch(states, expert_weights, source_indices, metadata)


def pad_peers(states: torch.Tensor, counts: list[int], width: Optional[int]) -> torch.Tensor:
    if width is None or sum(counts) == len(counts) * width:
        return states
    return torch.cat(
        [torch.nn.functional.pad(part, (0, 0, 0, width - count)) for part, count in zip(states.split(counts), counts)]
    )


def unpad_peers(states: torch.Tensor, counts: list[int], width: Optional[int]) -> torch.Tensor:
    if width is None or sum(counts) == len(counts) * width:
        return states
    return torch.cat([states.narrow(0, peer * width, count) for peer, count in enumerate(counts)])


def launch_dispatch(dispatch: ChunkDispatch, ep_group: Optional[object]) -> PendingExchange:
    """Start the hidden-state dispatch for one chunk."""
    return launch_exchange(
        pad_peers(dispatch.states, dispatch.metadata.send_counts, dispatch.metadata.padded_rows_per_peer),
        dispatch.metadata.wire_receive,
        dispatch.metadata.wire_send,
        ep_group,
    )


def run_experts_and_launch_combine(
    states_exchange: PendingExchange,
    dispatch: ChunkDispatch,
    expert_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ep_group: Optional[object],
) -> PendingExchange:
    """Consume dispatch, run local experts, and start the inverse exchange."""
    metadata = dispatch.metadata
    received_indices = torch.repeat_interleave(
        metadata.peer_expert_ids,
        metadata.received_expert_counts,
        output_size=sum(metadata.receive_counts),
    )
    received_states = wait_exchange(states_exchange, ep_group)
    received_states = unpad_peers(received_states, metadata.receive_counts, metadata.padded_rows_per_peer)
    local_outputs = expert_fn(received_states, received_indices)
    if not isinstance(local_outputs, torch.Tensor):
        raise ValueError("expert_fn must return a tensor")
    if local_outputs.shape != received_states.shape:
        raise ValueError(
            f"expert_fn must preserve the input shape, got {local_outputs.shape} and {received_states.shape}",
        )
    return launch_exchange(
        pad_peers(local_outputs.contiguous(), metadata.receive_counts, metadata.padded_rows_per_peer),
        metadata.wire_send,
        metadata.wire_receive,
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
    combined_outputs = unpad_peers(
        combined_outputs, dispatch.metadata.send_counts, dispatch.metadata.padded_rows_per_peer
    )
    if dispatch.unpermute_indices is not None:
        import torch_npu

        return torch_npu.npu_moe_token_unpermute(
            combined_outputs,
            dispatch.unpermute_indices,
            dispatch.routing_weights,
        ).unsqueeze(0)
    weighted = combined_outputs * dispatch.expert_weights.unsqueeze(-1)
    output = weighted.new_zeros((token_count, hidden_size))
    output.index_add_(0, dispatch.source_indices, weighted)
    return output.unsqueeze(0)
