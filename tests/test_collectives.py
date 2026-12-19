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

"""Asynchronous communication boundary tests without distributed setup."""

from unittest.mock import Mock, patch
from weakref import ref

import pytest
import torch

from chunk_moe import chunk_moe_forward
from chunk_moe.collectives import AsyncAllToAllEnd, AsyncAllToAllStart


def test_backward_launches_before_matching_wait_and_releases_buffer():
    """The inverse A2A starts before Start.backward waits and clears its buffer."""
    states = torch.arange(12, dtype=torch.float32).reshape(4, 3).t().requires_grad_()
    work = Mock()
    launches = []

    def exchange(output, inputs, **kwargs):
        launches.append(kwargs["async_op"])
        if len(launches) == 2:
            assert work.wait.call_count == 1
        send_ref, receive_ref = ref(inputs), ref(output)

        def complete():
            send, receive = send_ref(), receive_ref()
            assert send is not None and receive is not None
            receive.copy_(send)

        work.wait.side_effect = complete
        return work

    with patch("chunk_moe.collectives.dist.all_to_all_single", side_effect=exchange):
        comm, output = AsyncAllToAllStart.apply(states, object(), [1, 2], [2, 1])
        actual = AsyncAllToAllEnd.apply(comm, output, object(), [1, 2], [2, 1])
        (actual.square().sum() + states.sum()).backward()

    torch.testing.assert_close(actual, states)
    torch.testing.assert_close(states.grad, 2 * states + 1)
    assert work.wait.call_count == 2
    assert comm == []
    assert launches == [True, True]


@pytest.mark.parametrize("padded", [False, True])
def test_paired_backward_launch_order(monkeypatch, padded):
    """Both inverse combines precede expert gradients and both dispatches precede their waits."""
    events = []
    states = torch.arange(6, dtype=torch.float32).view(3, 2).requires_grad_()
    weights = torch.ones(3, 1, requires_grad=True)
    scale = torch.tensor(2.0, requires_grad=True)

    def gather(output, counts, group):
        # Only rank zero has tokens, all routed to its own expert.
        output.zero_()
        output[: counts.numel()].copy_(counts)

    def exchange(output, inputs, **kwargs):
        assert kwargs["async_op"]
        events.append("launch")

        def wait():
            events.append("wait")
            output.copy_(inputs)

        return Mock(wait=wait)

    def experts(rows, indices):
        result = rows * scale
        result.register_hook(lambda grad: events.append("expert"))
        return result

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: "hccl")
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
    output = chunk_moe_forward(
        states,
        router_fn=lambda _: (torch.zeros_like(weights, dtype=torch.long), weights),
        expert_fn=experts,
        local_expert_count=1,
        ep_group=object(),
        num_chunks=2,
        explicit_backward=True,
        padded_exchange=padded,
    )
    torch.testing.assert_close(output, states * 2)
    events.clear()
    output.sum().backward()
    assert events[:2] == ["launch", "launch"]
    assert events[-2:] == ["wait", "wait"]
    assert events.count("launch") == events.count("wait") == 4
    assert events.count("expert") == 2
    torch.testing.assert_close(states.grad, torch.full_like(states, 2))
    torch.testing.assert_close(weights.grad, (states * 2).sum(1, keepdim=True))
    torch.testing.assert_close(scale.grad, states.sum())
