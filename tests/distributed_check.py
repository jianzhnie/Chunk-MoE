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

"""Two-rank numerical check; run directly with torchrun, not a training script."""

import os
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn

from chunk_moe import chunk_moe_forward


class PackedExperts(nn.Module):
    """Packed SwiGLU experts with four global experts and two local IDs."""

    def __init__(self):
        super().__init__()
        self.gate_up = nn.Parameter(torch.randn(4, 8, 12) * 0.1)
        self.down = nn.Parameter(torch.randn(4, 6, 8) * 0.1)

    def forward(self, states, expert_indices):
        gate_up = torch.bmm(states.unsqueeze(1), self.gate_up[expert_indices]).squeeze(1)
        gate, up = gate_up.chunk(2, dim=-1)
        return torch.bmm((nn.functional.silu(gate) * up).unsqueeze(1), self.down[expert_indices]).squeeze(1)


def main():
    """Compare whole-batch and chunked forward/backward on every EP rank."""
    device_type = os.environ.get("CHUNK_MOE_DEVICE", "cpu")
    local_rank = int(os.environ["LOCAL_RANK"])
    if device_type == "npu":
        import torch_npu  # noqa: F401

        device = torch.device("npu", local_rank)
        torch.npu.set_device(device)
        backend = "hccl"
        dtype = torch.bfloat16
    else:
        device = torch.device("cpu")
        backend = "gloo"
        dtype = torch.float32
    dist.init_process_group(backend)
    rank = dist.get_rank()
    try:
        torch.manual_seed(20261205)
        experts = PackedExperts().to(device=device, dtype=dtype)
        router_weight = nn.Parameter((torch.randn(4, 8) * 0.2).to(device=device, dtype=dtype))
        generator = torch.Generator().manual_seed(20261206 + rank)
        token_count = (7, 2)[rank]
        hidden = torch.randn(token_count, 8, generator=generator).to(device=device, dtype=dtype).requires_grad_()
        indices = (torch.arange(token_count * 2).reshape(token_count, 2) % 4).to(device)
        upstream = torch.randn(token_count, 8, generator=generator).to(device=device, dtype=dtype)

        def run(input_states=hidden, selected_indices=indices, **options):
            def router_fn(states):
                weights = (states @ router_weight.t()).softmax(-1).gather(1, selected_indices)
                return selected_indices, weights

            output = chunk_moe_forward(
                input_states,
                router_fn=router_fn,
                expert_fn=experts,
                local_expert_count=2,
                ep_group=dist.group.WORLD,
                **options,
            )
            output.backward(upstream[: input_states.shape[0]])
            grads = [input_states.grad.clone(), router_weight.grad.clone()]
            grads.extend(parameter.grad.clone() for parameter in experts.parameters())
            for parameter in [input_states, router_weight, *experts.parameters()]:
                parameter.grad = None
            return output.detach(), grads

        alternate_group = dist.new_group()
        expected, expected_grads = run(use_fused_permute=False)
        fused_options = (False, True) if device_type == "npu" else (False,)
        for use_fused_permute in fused_options:
            for options in (
                {"num_chunks": 2},
                {"num_chunks": 2, "explicit_backward": True},
                {"num_chunks": 4},
                {"num_chunks": 5},
                {"num_chunks": 5, "padded_exchange": True, "recompute": True},
                {"num_chunks": 2, "explicit_backward": True, "padded_exchange": True},
                {"num_chunks": 3, "padded_exchange": True, "alternate_ep_group": alternate_group},
                {"num_chunks": 5, "chunk_layout": "rotated"},
                {"num_chunks": 4, "chunk_layout": "striped", "recompute": True},
                {"num_chunks": 2, "chunk_layout": "adaptive"},
                {"num_chunks": 2, "recompute": True},
                {"num_chunks": 4, "recompute": True},
                {"chunk_size": 3},
                {"chunk_size": 3, "recompute": True},
            ):
                actual, actual_grads = run(use_fused_permute=use_fused_permute, **options)
                tolerance = {"rtol": 2e-2, "atol": 2e-3} if dtype == torch.bfloat16 else {"rtol": 1e-4, "atol": 1e-5}
                torch.testing.assert_close(actual.float().cpu(), expected.float().cpu(), **tolerance)
                for actual_grad, expected_grad in zip(actual_grads, expected_grads):
                    torch.testing.assert_close(actual_grad.float().cpu(), expected_grad.float().cpu(), **tolerance)
        if backend == "gloo":
            # Exercise real asynchronous work handles against the synchronous reference.
            with patch("chunk_moe.collectives.uses_async_exchange", return_value=True):
                for options in (
                    {"num_chunks": 5},
                    {"num_chunks": 2, "explicit_backward": True},
                    {"num_chunks": 2, "explicit_backward": True, "padded_exchange": True},
                    {"chunk_size": 3, "recompute": True},
                ):
                    actual, actual_grads = run(**options)
                    torch.testing.assert_close(actual, expected, **tolerance)
                    for grad, reference in zip(actual_grads, expected_grads):
                        torch.testing.assert_close(grad, reference, **tolerance)
        expected, expected_grads = run(capacity_factor=0.5)
        actual, actual_grads = run(num_chunks=2, chunk_layout="adaptive", capacity_factor=0.5, padded_exchange=True)
        for actual_value, expected_value in zip([actual, *actual_grads], [expected, *expected_grads]):
            torch.testing.assert_close(actual_value.float().cpu(), expected_value.float().cpu(), **tolerance)
        invalid_indices = indices.clone()
        if rank == 0:
            invalid_indices[0, 0] = 4
        try:
            chunk_moe_forward(
                hidden,
                router_fn=lambda _: (invalid_indices, torch.ones_like(invalid_indices, dtype=dtype)),
                expert_fn=experts,
                local_expert_count=2,
                ep_group=dist.group.WORLD,
                chunk_size=3,
            )
        except ValueError as error:
            if "expert IDs" not in str(error):
                raise
        else:
            raise AssertionError("All EP ranks must reject invalid expert IDs")

        local_token_count = 0 if rank == 0 else hidden.shape[0]
        local_hidden = hidden[:local_token_count].detach().requires_grad_()
        local_indices = indices[:local_token_count]
        expected, expected_grads = run(local_hidden, local_indices, use_fused_permute=False)
        for use_fused_permute in fused_options:
            actual, actual_grads = run(
                local_hidden,
                local_indices,
                chunk_size=3,
                use_fused_permute=use_fused_permute,
            )
            torch.testing.assert_close(actual.float().cpu(), expected.float().cpu(), **tolerance)
            for actual_grad, expected_grad in zip(actual_grads, expected_grads):
                torch.testing.assert_close(actual_grad.float().cpu(), expected_grad.float().cpu(), **tolerance)
        dist.barrier()
        if rank == 0:
            print(f"Chunk-MoE distributed numerical check passed on {device_type} with {dist.get_world_size()} ranks")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
