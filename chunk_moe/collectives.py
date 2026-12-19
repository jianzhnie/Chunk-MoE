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


class SynchronousAllToAll(torch.autograd.Function):
    """Apply a ragged exchange and its inverse on backends without async support."""

    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, send_counts: List[int], recv_counts: List[int], group: Any):
        """Exchange rows in peer-major order."""
        ctx.send_counts = send_counts
        ctx.recv_counts = recv_counts
        ctx.group = group
        output = inputs.new_empty((sum(recv_counts) if recv_counts else inputs.shape[0],) + tuple(inputs.shape[1:]))
        dist.all_to_all_single(
            output,
            inputs.contiguous(),
            output_split_sizes=recv_counts or None,
            input_split_sizes=send_counts or None,
            group=group,
        )
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        """Exchange gradients in the inverse direction."""
        grad_input = SynchronousAllToAll.apply(grad_output, ctx.recv_counts, ctx.send_counts, ctx.group)
        return grad_input, None, None, None


@dataclass
class InFlight:
    """Own both buffers until the collective completes."""

    work: Any
    send: torch.Tensor
    receive: torch.Tensor

    def wait(self) -> torch.Tensor:
        self.work.wait()
        return self.receive


class AsyncAllToAllStart(torch.autograd.Function):
    """Launch an exchange and finish its inverse before input gradients propagate."""

    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, group: Any, output_splits: List[int], input_splits: List[int]):
        """Launch a ragged exchange and retain its work and send buffer."""
        exchange = launch_ragged(inputs, output_splits, input_splits, group)
        ctx.set_materialize_grads(False)
        ctx.comm = [exchange]
        return ctx.comm, exchange.receive

    @staticmethod
    def backward(ctx: Any, grad_comm: Any, grad_output: Optional[torch.Tensor]):
        """Wait for the inverse exchange launched by the matching end node."""
        del grad_comm, grad_output
        grad_input = ctx.comm.pop().wait()
        return grad_input, None, None, None


class AsyncAllToAllEnd(torch.autograd.Function):
    """Wait for forward communication and launch its inverse during backward."""

    @staticmethod
    def forward(
        ctx: Any,
        comm: list[InFlight],
        output: torch.Tensor,
        group: Any,
        output_splits: List[int],
        input_splits: List[int],
    ):
        """Complete the forward exchange before exposing its output."""
        ctx.comm = comm
        comm.pop().wait()
        ctx.group = group
        ctx.output_splits = input_splits
        ctx.input_splits = output_splits
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        """Launch the inverse exchange without waiting in this autograd node."""
        ctx.comm.append(launch_ragged(grad_output, ctx.output_splits, ctx.input_splits, ctx.group))
        # The edge schedules Start.backward, which returns the gradient after waiting.
        return None, None, None, None, None


def launch_ragged(inputs: torch.Tensor, output_splits: List[int], input_splits: List[int], group: Any) -> InFlight:
    send = inputs.contiguous()
    output = inputs.new_empty((sum(output_splits) if output_splits else inputs.shape[0],) + tuple(inputs.shape[1:]))
    work = dist.all_to_all_single(
        output,
        send,
        output_split_sizes=output_splits or None,
        input_split_sizes=input_splits or None,
        group=group,
        async_op=True,
    )
    return InFlight(work, send, output)


@dataclass
class PendingExchange:
    """One in-flight exchange and the state needed by its consumer."""

    output: torch.Tensor
    send_counts: List[int]
    receive_counts: List[int]
    comm: Optional[list[InFlight]] = None


def uses_async_exchange(group: Any) -> bool:
    """Select the asynchronous autograd path for a multi-rank group."""
    return dist.get_backend(group) in ("nccl", "hccl")


def launch_exchange(
    inputs: torch.Tensor,
    output_splits: List[int],
    input_splits: List[int],
    group: Optional[Any],
) -> PendingExchange:
    """Launch an asynchronous exchange on NCCL/HCCL and a synchronous one elsewhere."""
    if group is None or dist.get_world_size(group=group) == 1:
        return PendingExchange(inputs, input_splits, output_splits)
    if uses_async_exchange(group):
        comm, output = AsyncAllToAllStart.apply(inputs, group, output_splits, input_splits)
        return PendingExchange(output, input_splits, output_splits, comm)
    output = SynchronousAllToAll.apply(inputs, input_splits, output_splits, group)
    return PendingExchange(output, input_splits, output_splits)


def wait_exchange(exchange: PendingExchange, group: Optional[Any]) -> torch.Tensor:
    """Wait at the consumer and attach the inverse exchange to autograd."""
    if exchange.comm is not None:
        exchange.output = AsyncAllToAllEnd.apply(
            exchange.comm,
            exchange.output,
            group,
            exchange.receive_counts,
            exchange.send_counts,
        )
        exchange.comm = None
    return exchange.output


class PairedDispatchStart(torch.autograd.Function):
    """Defer both input-gradient waits until both inverse dispatches have launched."""

    @staticmethod
    def forward(ctx: Any, first_states, second_states, first, second, group):
        ctx.set_materialize_grads(False)
        ctx.handles = []
        for states, metadata in ((first_states, first), (second_states, second)):
            pending = launch_ragged(states, metadata.wire_receive, metadata.wire_send, group)
            ctx.handles.append([pending])
        first_handle, second_handle = ctx.handles
        return first_handle, first_handle[0].receive, second_handle, second_handle[0].receive

    @staticmethod
    def backward(ctx: Any, *unused):
        first, second = ctx.handles
        return first.pop().wait() if first else None, second.pop().wait() if second else None, None, None, None


class PairedCombineEnd(torch.autograd.Function):
    """Launch both inverse combines before autograd can enter either expert."""

    @staticmethod
    def forward(ctx: Any, first_output, second_output, first, second, group):
        ctx.exchanges = [(e.comm, e.send_counts, e.receive_counts) for e in (first, second)]
        ctx.group = group
        for comm, _, _ in ctx.exchanges:
            comm.pop().wait()
        return first_output, second_output

    @staticmethod
    def backward(ctx: Any, first_grad, second_grad):
        for (comm, send, receive), grad in zip(ctx.exchanges, (first_grad, second_grad)):
            comm.append(launch_ragged(grad, send, receive, ctx.group))
        return None, None, None, None, None
