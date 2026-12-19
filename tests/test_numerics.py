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

"""Local numerical and scheduling tests for the public Chunk-MoE API."""

from unittest.mock import patch

import pytest
import torch
from torch import nn

from chunk_moe import chunk_moe_forward
from chunk_moe.metadata import peer_expert_id_template, token_layout
from chunk_moe.scheduler import aggregate_chunk as real_aggregate_chunk
from chunk_moe.scheduler import launch_dispatch as real_launch_dispatch


class PackedExperts(nn.Module):
    """Small packed SwiGLU experts used as an injected expert callable."""

    def __init__(self, num_experts=4, hidden_size=8, intermediate_size=6):
        super().__init__()
        self.gate_up = nn.Parameter(torch.randn(num_experts, hidden_size, 2 * intermediate_size) * 0.1)
        self.down = nn.Parameter(torch.randn(num_experts, intermediate_size, hidden_size) * 0.1)

    def forward(self, states, expert_indices):
        gate_up = torch.bmm(states.unsqueeze(1), self.gate_up[expert_indices]).squeeze(1)
        gate, up = gate_up.chunk(2, dim=-1)
        return torch.bmm((nn.functional.silu(gate) * up).unsqueeze(1), self.down[expert_indices]).squeeze(1)


def run_case(hidden, router_weight, experts, indices, **options):
    """Run the public API with a differentiable fixed-topk router."""

    def router_fn(states):
        logits = states @ router_weight.t()
        weights = logits.softmax(-1).gather(1, indices)
        return indices, weights

    return chunk_moe_forward(
        hidden,
        router_fn=router_fn,
        expert_fn=experts,
        local_expert_count=experts.gate_up.shape[0],
        **options,
    )


@pytest.mark.parametrize(
    "options",
    [
        {"num_chunks": 1},
        {"num_chunks": 2},
        {"num_chunks": 4},
        {"num_chunks": 5},
        {"num_chunks": 9},
        {"num_chunks": 3, "chunk_layout": "striped"},
        {"num_chunks": 4, "chunk_layout": "rotated"},
        {"chunk_size": 3},
        {"num_chunks": 2, "recompute": True},
        {"num_chunks": 4, "recompute": True},
    ],
)
def test_forward_backward_match_whole_batch(options):
    """Chunking must not change outputs or parameter/input/router gradients."""
    torch.manual_seed(20261205)
    hidden = torch.randn(7, 8, requires_grad=True)
    router_weight = nn.Parameter(torch.randn(4, 8) * 0.2)
    experts = PackedExperts()
    indices = torch.arange(14).reshape(7, 2) % 4

    route_weights = (hidden @ router_weight.t()).softmax(-1).gather(1, indices)
    expert_outputs = experts(hidden.repeat_interleave(2, dim=0), indices.flatten()).reshape(7, 2, 8)
    expected = (expert_outputs * route_weights.unsqueeze(-1)).sum(dim=1)
    expected.square().sum().backward()
    expected_grads = [hidden.grad.clone(), router_weight.grad.clone()]
    expected_grads.extend(parameter.grad.clone() for parameter in experts.parameters())

    for parameter in [hidden, router_weight, *experts.parameters()]:
        parameter.grad = None
    actual = run_case(hidden, router_weight, experts, indices, **options)
    actual.square().sum().backward()
    actual_grads = [hidden.grad, router_weight.grad]
    actual_grads.extend(parameter.grad for parameter in experts.parameters())

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-5)


def test_three_dimensional_input_and_single_router_call():
    """The public API preserves [B, S, H] and routes exactly once."""
    torch.manual_seed(7)
    hidden = torch.randn(1, 7, 8)
    experts = PackedExperts()
    router_weight = torch.randn(4, 8)
    indices = torch.arange(14).reshape(7, 2) % 4
    calls = []

    def router_fn(states):
        calls.append(states.shape)
        return indices, (states @ router_weight.t()).softmax(-1).gather(1, indices)

    output = chunk_moe_forward(
        hidden,
        router_fn=router_fn,
        expert_fn=experts,
        local_expert_count=4,
        num_chunks=2,
    )
    assert output.shape == hidden.shape
    assert calls == [torch.Size((7, 8))]


def test_pipeline_prefetches_before_expert_compute():
    """Two dispatches are issued before the first expert computation."""
    hidden = torch.randn(7, 8)
    experts = PackedExperts()
    indices = torch.arange(14).reshape(7, 2) % 4
    weights = torch.rand(7, 2)
    events = []

    def tracked_launch(dispatch, ep_group):
        events.append("dispatch")
        return real_launch_dispatch(dispatch, ep_group)

    def tracked_experts(states, expert_indices):
        events.append("experts")
        return experts(states, expert_indices)

    def tracked_aggregate(*args):
        events.append("aggregate")
        return real_aggregate_chunk(*args)

    with (
        patch("chunk_moe.scheduler.launch_dispatch", new=tracked_launch),
        patch("chunk_moe.scheduler.aggregate_chunk", new=tracked_aggregate),
    ):
        chunk_moe_forward(
            hidden,
            router_fn=lambda _: (indices, weights),
            expert_fn=tracked_experts,
            local_expert_count=4,
            num_chunks=4,
        )
    assert events == [
        "dispatch",
        "dispatch",
        "experts",
        "dispatch",
        "experts",
        "dispatch",
        "aggregate",
        "experts",
        "aggregate",
        "experts",
        "aggregate",
        "aggregate",
    ]


def test_invalid_options_raise_value_error():
    """Ambiguous or malformed public options fail before execution."""
    hidden = torch.randn(3, 8)
    experts = PackedExperts()
    indices = torch.zeros(3, 2, dtype=torch.long)
    weights = torch.rand(3, 2)
    for options in (
        {"num_chunks": -1},
        {"chunk_size": -1},
        {"num_chunks": 2, "chunk_size": 3},
        {"num_chunks": True},
        {"num_chunks": "2", "chunk_layout": "rotated"},
        {"recompute": 1},
        {"use_fused_permute": 1},
    ):
        with pytest.raises(ValueError):
            chunk_moe_forward(
                hidden,
                router_fn=lambda _: (indices, weights),
                expert_fn=experts,
                local_expert_count=4,
                **options,
            )


@pytest.mark.parametrize("recompute", [False, True])
def test_empty_fixed_size_batch_preserves_gradients(recompute):
    hidden = torch.empty(0, 8, requires_grad=True)
    router_weight = nn.Parameter(torch.randn(4, 8))
    experts = PackedExperts()
    indices = torch.empty(0, 2, dtype=torch.long)
    expected = run_case(hidden, router_weight, experts, indices)
    parameters = (hidden, router_weight, *experts.parameters())
    expected_grads = torch.autograd.grad(expected.sum(), parameters)

    actual = run_case(hidden, router_weight, experts, indices, chunk_size=3, recompute=recompute)
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(torch.autograd.grad(actual.sum(), parameters), expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("bad_id", [-1, 4, 2**40])
def test_invalid_expert_ids_raise_value_error(bad_id):
    hidden = torch.randn(3, 8)
    indices = torch.full((3, 2), bad_id)
    weights = torch.full((3, 2), 0.5)
    with pytest.raises(ValueError, match="expert IDs"):
        chunk_moe_forward(
            hidden,
            router_fn=lambda _: (indices, weights),
            expert_fn=PackedExperts(),
            local_expert_count=4,
        )


def test_generic_aggregation_uses_promoted_dtype():
    hidden = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    weights = torch.tensor([[0.25], [0.75]], requires_grad=True)
    indices = torch.zeros_like(weights, dtype=torch.long)
    expert_scale = nn.Parameter(torch.tensor(2.0))

    def expert_fn(states, _):
        return (states * expert_scale).to(torch.bfloat16)

    expected = expert_fn(hidden, indices.flatten()) * weights
    actual = chunk_moe_forward(
        hidden,
        router_fn=lambda _: (indices, weights),
        expert_fn=expert_fn,
        local_expert_count=1,
        chunk_size=1,
    )
    parameters = (hidden, weights, expert_scale)
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(
        torch.autograd.grad(actual.sum(), parameters),
        torch.autograd.grad(expected.sum(), parameters),
    ):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_peer_expert_id_template_is_cached_without_aliasing_results():
    """Constant metadata is reused, while each received-ID result owns new storage."""
    arguments = (2, 2, torch.int64, torch.device("cpu"))
    template = peer_expert_id_template(*arguments)
    assert template is peer_expert_id_template(*arguments)
    torch.testing.assert_close(template, torch.tensor([0, 1, 0, 1]))

    counts = torch.tensor([1, 2, 0, 1])
    first = torch.repeat_interleave(template, counts)
    second = torch.repeat_interleave(template, counts)
    assert first.data_ptr() != second.data_ptr()
    torch.testing.assert_close(first, second)


@pytest.mark.parametrize(
    ("ids", "expected_order"),
    [
        ([0, 1, 0, 1, 0, 1, 0, 1], None),
        ([0, 0, 0, 1, 1, 1, 1, 0], [0, 2, 4, 6, 1, 3, 5, 7]),
    ],
)
def test_adaptive_uses_stripes_only_for_lower_peak_load(ids, expected_order):
    order, ranges = token_layout(torch.tensor(ids).unsqueeze(1), 2, "adaptive", 2, None)
    if expected_order is None:
        assert order is None and ranges == [(0, len(ids))]
    else:
        assert order.tolist() == expected_order and ranges == [(0, 4), (4, 8)]


def test_capacity_selects_before_chunking_and_excludes_dropped_gradients():
    states = torch.tensor([[1.0], [2.0], [3.0]], requires_grad=True)
    weights = torch.tensor([[0.25], [0.75], [0.75]], requires_grad=True)
    scale = nn.Parameter(torch.tensor(2.0))
    rows = []

    def expert(received, ids):
        rows.append(ids.numel())
        return received * scale

    output = chunk_moe_forward(
        states,
        router_fn=lambda _: (torch.zeros_like(weights, dtype=torch.long), weights),
        expert_fn=expert,
        local_expert_count=2,
        num_chunks=3,
        capacity_factor=0.5,
    )
    assert sum(rows) == 1
    torch.testing.assert_close(output.flatten(), torch.tensor([0.0, 3.0, 0.0]))
    output.sum().backward()
    torch.testing.assert_close(states.grad.flatten(), torch.tensor([0.0, 1.5, 0.0]))
    torch.testing.assert_close(weights.grad.flatten(), torch.tensor([0.0, 4.0, 0.0]))
    torch.testing.assert_close(scale.grad, torch.tensor(1.5))
