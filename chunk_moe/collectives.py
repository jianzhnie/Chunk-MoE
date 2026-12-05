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

"""Differentiable AllToAll with explicit asynchronous lifetime management."""

from dataclasses import dataclass
from typing import Any, List, Optional

import torch
import torch.distributed as dist


class _SynchronousAllToAll(torch.autograd.Function):
    """Apply a ragged exchange and its inverse on backends without async support."""

    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, send_counts: List[int], recv_counts: List[int], group: Any):
        """Exchange rows in peer-major order."""
        ctx.send_counts = send_counts
        ctx.recv_counts = recv_counts
        ctx.group = group
        output = inputs.new_empty((sum(recv_counts),) + tuple(inputs.shape[1:]))
        dist.all_to_all_single(
            output,
            inputs.contiguous(),
            output_split_sizes=recv_counts,
            input_split_sizes=send_counts,
            group=group,
        )
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        """Exchange gradients in the inverse direction."""
        grad_input = _SynchronousAllToAll.apply(grad_output, ctx.recv_counts, ctx.send_counts, ctx.group)
        return grad_input, None, None, None


class _AsyncAllToAllStart(torch.autograd.Function):
    """Launch an exchange and finish its inverse before input gradients propagate."""

    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, group: Any, output_splits: List[int], input_splits: List[int]):
        """Launch a ragged exchange and retain its work and send buffer."""
        send = inputs.contiguous()
        output = inputs.new_empty((sum(output_splits),) + tuple(inputs.shape[1:]))
        work = dist.all_to_all_single(
            output,
            send,
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=group,
            async_op=True,
        )
        ctx.comm = [(work, send)]
        return ctx.comm, output

    @staticmethod
    def backward(ctx: Any, grad_comm: Any, grad_output: torch.Tensor):
        """Wait for the inverse exchange launched by the matching end node."""
        del grad_comm, grad_output
        if ctx.comm:
            work, _ = ctx.comm.pop()
            if work is not None:
                work.wait()
        return None, None, None, None


class _AsyncAllToAllEnd(torch.autograd.Function):
    """Wait for forward communication and launch its inverse during backward."""

    @staticmethod
    def forward(
        ctx: Any,
        comm: list,
        inputs: torch.Tensor,
        output: torch.Tensor,
        group: Any,
        output_splits: List[int],
        input_splits: List[int],
    ):
        """Complete the forward exchange before exposing its output."""
        del inputs
        ctx.comm = comm
        if ctx.comm:
            work, _ = ctx.comm.pop()
            if work is not None:
                work.wait()
        ctx.group = group
        ctx.output_splits = input_splits
        ctx.input_splits = output_splits
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        """Launch the inverse exchange without waiting in this autograd node."""
        grad_send = grad_output.contiguous()
        grad_input = grad_output.new_empty((sum(ctx.output_splits),) + tuple(grad_output.shape[1:]))
        work = dist.all_to_all_single(
            grad_input,
            grad_send,
            output_split_sizes=ctx.output_splits,
            input_split_sizes=ctx.input_splits,
            group=ctx.group,
            async_op=True,
        )
        ctx.comm.append((work, grad_send))
        return None, grad_input, grad_output, None, None, None


@dataclass
class PendingExchange:
    """One in-flight exchange and the state needed by its consumer."""

    inputs: torch.Tensor
    output: torch.Tensor
    send_counts: List[int]
    receive_counts: List[int]
    comm: Optional[list] = None
    send_buffer: Optional[torch.Tensor] = None


def launch_exchange(
    inputs: torch.Tensor,
    output_splits: List[int],
    input_splits: List[int],
    group: Optional[Any],
) -> PendingExchange:
    """Launch an asynchronous exchange on NCCL/HCCL and a synchronous one elsewhere."""
    if group is None or dist.get_world_size(group=group) == 1:
        return PendingExchange(inputs, inputs, input_splits, output_splits)
    pending = PendingExchange(inputs, inputs, input_splits, output_splits)
    if dist.get_backend(group) in ("nccl", "hccl"):
        comm, output = _AsyncAllToAllStart.apply(inputs, group, output_splits, input_splits)
        pending.comm = comm
        pending.output = output
        pending.send_buffer = comm[0][1]
    else:
        pending.output = _SynchronousAllToAll.apply(inputs, input_splits, output_splits, group)
    return pending


def wait_exchange(exchange: PendingExchange, group: Optional[Any]) -> torch.Tensor:
    """Wait at the consumer and attach the inverse exchange to autograd."""
    if exchange.comm is not None:
        output = _AsyncAllToAllEnd.apply(
            exchange.comm,
            exchange.inputs,
            exchange.output,
            group,
            exchange.receive_counts,
            exchange.send_counts,
        )
        exchange.comm = None
        exchange.send_buffer = None
        return output
    return exchange.output
