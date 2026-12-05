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

import torch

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
