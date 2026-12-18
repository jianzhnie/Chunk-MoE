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

"""Routing metadata shared by all token chunks."""

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, List, Optional, Tuple

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class ChunkMetadata:
    """Communication splits and received expert IDs for one token range."""

    send_counts: List[int]
    receive_counts: List[int]
    peer_expert_ids: torch.Tensor
    received_expert_counts: torch.Tensor
    padded_rows_per_peer: Optional[int] = None

    @property
    def wire_send(self) -> List[int]:
        return self.send_counts if self.padded_rows_per_peer is None else []

    @property
    def wire_receive(self) -> List[int]:
        return self.receive_counts if self.padded_rows_per_peer is None else []


@dataclass(frozen=True)
class ChunkPlan:
    """Token ranges and their precomputed communication metadata."""

    ranges: List[Tuple[int, int]]
    metadata: List[ChunkMetadata]


def ep_group_size(group: Optional[Any]) -> int:
    return 1 if group is None else dist.get_world_size(group=group)


def ep_group_rank(group: Optional[Any]) -> int:
    return 0 if group is None else dist.get_rank(group=group)


def validate_chunk_options(num_chunks: int, chunk_size: int) -> None:
    """Validate mutually exclusive fixed-count and fixed-size chunking."""
    for name, value in (("num_chunks", num_chunks), ("chunk_size", chunk_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    if num_chunks > 0 and chunk_size > 0:
        raise ValueError("num_chunks and chunk_size are mutually exclusive")


def chunk_ranges(token_count: int, num_chunks: int, chunk_size: int) -> List[Tuple[int, int]]:
    """Create local token ranges, including empty fixed-count chunks."""
    if num_chunks > 0:
        chunk_length = (token_count + num_chunks - 1) // num_chunks
        return [
            (min(index * chunk_length, token_count), min((index + 1) * chunk_length, token_count))
            for index in range(num_chunks)
        ]
    if chunk_size > 0:
        return [(start, min(start + chunk_size, token_count)) for start in range(0, token_count, chunk_size)] or [
            (0, 0)
        ]
    return [(0, token_count)]


def align_chunk_ranges(
    ranges: List[Tuple[int, int]],
    token_count: int,
    chunk_size: int,
    device: torch.device,
    ep_group: Optional[Any],
) -> List[Tuple[int, int]]:
    if chunk_size <= 0 or ep_group_size(ep_group) == 1:
        return ranges
    count = torch.tensor([len(ranges)], dtype=torch.int64, device=device)
    dist.all_reduce(count, op=dist.ReduceOp.MAX, group=ep_group)
    ranges.extend([(token_count, token_count)] * (int(count.item()) - len(ranges)))
    return ranges


def exchange_expert_counts(counts: torch.Tensor, ep_group: Optional[Any]) -> torch.Tensor:
    ep_size = ep_group_size(ep_group)
    if ep_size == 1:
        return counts.unsqueeze(1)
    flat_counts = counts.reshape(-1)
    gathered = torch.empty(ep_size * flat_counts.numel(), dtype=counts.dtype, device=counts.device)
    dist.all_gather_into_tensor(gathered, flat_counts, group=ep_group)
    return gathered.reshape(ep_size, *counts.shape).transpose(0, 1)


@lru_cache(maxsize=64)
def peer_expert_id_template(
    local_expert_count: int,
    ep_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return a read-only peer-major expert ID template for one EP configuration."""
    return torch.arange(local_expert_count, dtype=dtype, device=device).repeat(ep_size)


def expert_histogram(ids: torch.Tensor, bins: int, keep: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Count into a known-size device buffer without querying the maximum ID."""
    ids = ids.reshape(-1)
    increments = torch.ones_like(ids) if keep is None else keep.reshape(-1).to(ids.dtype)
    return ids.new_zeros(bins).scatter_add_(0, ids, increments)


def capacity_mask(ids: torch.Tensor, weights: torch.Tensor, experts: int, factor: float) -> torch.Tensor:
    """Select the highest-weight routes per expert across this rank's complete input."""
    flat = ids.reshape(-1).long()
    cap = math.ceil(min(factor, experts) * flat.numel() / experts)
    valid = (flat >= 0) & (flat < experts)
    flat = flat.masked_fill(~valid, experts)
    by_score = weights.detach().reshape(-1).argsort(descending=True, stable=True)
    order = by_score[flat[by_score].argsort(stable=True)]
    counts = expert_histogram(flat, experts + 1)
    starts = counts.cumsum(0) - counts
    positions = torch.arange(flat.numel(), device=flat.device) - starts[flat[order]]
    keep = torch.empty_like(valid)
    keep[order] = positions < cap
    # Invalid IDs must reach the shared error bin even if they exceed capacity.
    return (keep | ~valid).view_as(ids)


def token_layout(
    indices: torch.Tensor,
    chunks: int,
    layout: str,
    experts: int,
    group: Optional[Any],
    keep: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], List[Tuple[int, int]]]:
    """Plan local token order while making the adaptive choice collectively."""
    tokens = indices.shape[0]
    ranges = chunk_ranges(tokens, chunks, 0)
    rotation = ep_group_rank(group) % chunks if layout != "striped" else 0
    if layout == "rotated" and rotation == 0:
        return None, ranges
    rows = torch.arange(tokens, device=indices.device)
    if layout == "adaptive":
        contiguous = [rows[start:end] for start, end in ranges]
        striped = [rows[i::chunks] for i in range(chunks)]
        # Keep the histogram width identical on all ranks, including invalid routes.
        ids = indices.long()
        ids = ids.masked_fill((ids < 0) | (ids >= experts), experts)
        loads = torch.stack(
            [
                torch.stack(
                    [expert_histogram(ids[part], experts + 1, None if keep is None else keep[part]) for part in parts]
                )
                for parts in (contiguous, striped)
            ]
        )
        # [layout, source rank, chunk, expert]
        gathered = exchange_expert_counts(loads, group)
        aligned = torch.stack(
            [gathered[:, rank].roll(-(rank % chunks), dims=1) for rank in range(ep_group_size(group))], dim=1
        )
        costs = aligned.amax(dim=(1, 3)).sum(dim=-1)
        baseline = gathered[0].amax(dim=(0, 2)).sum()
        contiguous_cost, striped_cost, baseline_cost = torch.cat((costs, baseline.view(1))).tolist()
        if min(contiguous_cost, striped_cost) >= baseline_cost:
            return None, [(0, tokens)]
        if contiguous_cost <= striped_cost and rotation == 0:
            return None, ranges
        parts = striped if striped_cost < contiguous_cost else contiguous
    elif layout == "rotated":
        parts = [rows[start:end] for start, end in ranges]
    else:
        parts = [rows[i::chunks] for i in range(chunks)]
    ordered = parts[rotation:] + parts[:rotation]
    offset = 0
    ranges = []
    for part in ordered:
        ranges.append((offset, offset + part.numel()))
        offset += part.numel()
    return torch.cat(ordered), ranges


def prepare_chunk_plan(
    topk_indices: torch.Tensor,
    local_expert_count: int,
    ep_group: Optional[Any],
    num_chunks: int,
    chunk_size: int,
    ranges: Optional[List[Tuple[int, int]]] = None,
    keep: Optional[torch.Tensor] = None,
    padded_exchange: bool = False,
) -> ChunkPlan:
    """Batch expert-count exchange and split downloads for all chunks."""
    token_count = topk_indices.shape[0]
    if ranges is None:
        ranges = chunk_ranges(token_count, num_chunks, chunk_size)
    ranges = align_chunk_ranges(ranges, token_count, chunk_size, topk_indices.device, ep_group)
    ep_size = ep_group_size(ep_group)
    ep_rank = ep_group_rank(ep_group)
    global_expert_count = local_expert_count * ep_size
    expert_offset = ep_rank * local_expert_count
    # The last bin carries invalid IDs to every rank in the existing counts exchange.
    count_indices = topk_indices.to(torch.int64)
    valid = (count_indices >= 0) & (count_indices < global_expert_count)
    count_indices = count_indices.masked_fill(~valid, global_expert_count)
    local_counts = torch.stack(
        [
            expert_histogram(
                count_indices[start:end], global_expert_count + 1, None if keep is None else keep[start:end]
            )
            for start, end in ranges
        ]
    )
    received_counts = exchange_expert_counts(local_counts, ep_group)
    send_counts = local_counts[:, :-1].reshape(len(ranges), ep_size, local_expert_count).sum(dim=-1)
    local_received = received_counts[..., expert_offset : expert_offset + local_expert_count]
    receive_counts = local_received.sum(dim=-1)
    invalid_count = received_counts[..., -1].sum().reshape(1)
    host_fields = [send_counts.reshape(-1), receive_counts.reshape(-1)]
    if padded_exchange:
        peer_rows = received_counts[..., :-1].reshape(len(ranges), ep_size, ep_size, local_expert_count).sum(-1)
        host_fields.append(peer_rows.amax(dim=(1, 2)))
    counts_host = torch.cat([*host_fields, invalid_count]).tolist()
    if counts_host.pop():
        raise ValueError(f"router_fn expert IDs must be in [0, {global_expert_count}) on every EP rank")
    receive_offset = len(ranges) * ep_size
    peer_expert_ids = peer_expert_id_template(
        local_expert_count,
        ep_size,
        topk_indices.dtype,
        topk_indices.device,
    )
    metadata = []
    for index in range(len(ranges)):
        receive_splits = counts_host[receive_offset + index * ep_size : receive_offset + (index + 1) * ep_size]
        metadata.append(
            ChunkMetadata(
                send_counts=counts_host[index * ep_size : (index + 1) * ep_size],
                receive_counts=receive_splits,
                padded_rows_per_peer=counts_host[2 * receive_offset + index] if padded_exchange else None,
                peer_expert_ids=peer_expert_ids,
                received_expert_counts=local_received[index].reshape(-1),
            )
        )
    return ChunkPlan(ranges, metadata)
