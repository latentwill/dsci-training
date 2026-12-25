from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from dsci_training.adapters.base import install_backward_safe_offload


class _BlockPipeline(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input = torch.nn.Linear(3, 3)
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(3, 3), torch.nn.Tanh(), torch.nn.Linear(3, 2)])

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = self.input(values)
        for block in self.blocks:
            values = block(values)
        return values


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware unavailable"),
        ),
    ],
)
def test_backward_safe_offload_matches_frozen_gradient_and_releases_weights(device) -> None:
    torch.manual_seed(19)
    reference = _BlockPipeline().eval().requires_grad_(False).to(device)
    candidate = _BlockPipeline().eval()
    candidate.load_state_dict(reference.state_dict())
    candidate.requires_grad_(False)
    candidate.input.to(device)
    install_backward_safe_offload(candidate, device)

    first = torch.randn(4, 3, device=device, requires_grad=True)
    second = first.detach().clone().requires_grad_()
    expected = reference(first).square().mean()
    actual = candidate(second).square().mean()
    expected.backward()
    actual.backward()

    assert torch.allclose(expected, actual, atol=1e-6, rtol=1e-5)
    assert torch.allclose(first.grad, second.grad, atol=1e-6, rtol=1e-5)
    assert all(parameter.grad is None for parameter in candidate.parameters())
    assert all(parameter.device.type == "cpu" for block in candidate.blocks for parameter in block.parameters())

    install_backward_safe_offload(candidate, device)
    first.grad = second.grad = None
    reference(first).square().mean().backward()
    candidate(second).square().mean().backward()
    assert torch.allclose(first.grad, second.grad, atol=1e-6, rtol=1e-5)
