from __future__ import annotations

import torch

from lie_scan.affine_scan import (
    apply_affine_prefix,
    parallel_affine_prefix,
    serial_affine_prefix,
)


def _steps(requires_grad: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(31)
    matrices = (
        torch.eye(3, dtype=torch.float64).reshape(1, 1, 3, 3)
        + 0.05 * torch.randn(2, 17, 3, 3, dtype=torch.float64, generator=generator)
    ).requires_grad_(requires_grad)
    biases = (0.1 * torch.randn(2, 17, 3, dtype=torch.float64, generator=generator)).requires_grad_(
        requires_grad
    )
    return matrices, biases


def test_parallel_affine_scan_matches_serial() -> None:
    matrices, biases = _steps()
    serial = serial_affine_prefix(matrices, biases)
    parallel = parallel_affine_prefix(matrices, biases)
    torch.testing.assert_close(parallel[0], serial[0], atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(parallel[1], serial[1], atol=2e-12, rtol=2e-12)


def test_affine_scan_matches_direct_recurrence_states() -> None:
    matrices, biases = _steps()
    initial = torch.tensor([[0.2, -0.1, 0.8], [0.3, 0.4, -0.2]], dtype=torch.float64)
    prefix_matrices, prefix_biases = parallel_affine_prefix(matrices, biases)
    scanned_states = apply_affine_prefix(prefix_matrices, prefix_biases, initial)
    state = initial
    direct_states = []
    for step in range(matrices.shape[1]):
        state = torch.matmul(matrices[:, step], state.unsqueeze(-1)).squeeze(-1) + biases[:, step]
        direct_states.append(state)
    torch.testing.assert_close(
        scanned_states,
        torch.stack(direct_states, dim=1),
        atol=3e-12,
        rtol=3e-12,
    )


def test_affine_parallel_and_serial_gradients_match() -> None:
    serial_matrices, serial_biases = _steps(requires_grad=True)
    parallel_matrices = serial_matrices.detach().clone().requires_grad_(True)
    parallel_biases = serial_biases.detach().clone().requires_grad_(True)
    serial_outputs = serial_affine_prefix(serial_matrices, serial_biases)
    parallel_outputs = parallel_affine_prefix(parallel_matrices, parallel_biases)
    (serial_outputs[0].square().sum() + serial_outputs[1].square().sum()).backward()
    (parallel_outputs[0].square().sum() + parallel_outputs[1].square().sum()).backward()
    torch.testing.assert_close(serial_matrices.grad, parallel_matrices.grad, atol=3e-10, rtol=3e-10)
    torch.testing.assert_close(serial_biases.grad, parallel_biases.grad, atol=3e-10, rtol=3e-10)
