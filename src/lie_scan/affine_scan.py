"""Associative scans for affine recurrent maps.

Each step represents ``h -> A h + b``.  Function composition is associative, so an otherwise
linear recurrent layer with input-dependent group transports can expose all hidden prefixes to a
parallel scan.  Nonlinearities may be placed between stacked scan layers, but not inside this
finite-dimensional composition without changing the operator family.
"""

from __future__ import annotations

import torch


def temporal_affine_compose(
    earlier: tuple[torch.Tensor, torch.Tensor],
    later: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose two affine maps in chronological order."""

    earlier_matrix, earlier_bias = earlier
    later_matrix, later_bias = later
    matrix = later_matrix @ earlier_matrix
    transported_bias = torch.matmul(later_matrix, earlier_bias.unsqueeze(-1)).squeeze(-1)
    return matrix, transported_bias + later_bias


def serial_affine_prefix(
    matrices: torch.Tensor,
    biases: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return every serial prefix map for a sequence of affine recurrences."""

    _check_affine_steps(matrices, biases)
    length = matrices.shape[-3]
    if length == 0:
        return matrices.clone(), biases.clone()
    dimension = matrices.shape[-1]
    running_matrix = torch.eye(
        dimension,
        dtype=matrices.dtype,
        device=matrices.device,
    ).expand(*matrices.shape[:-3], dimension, dimension)
    running_bias = torch.zeros_like(biases[..., 0, :])
    matrix_prefixes: list[torch.Tensor] = []
    bias_prefixes: list[torch.Tensor] = []
    for step in range(length):
        running_matrix, running_bias = temporal_affine_compose(
            (running_matrix, running_bias),
            (matrices[..., step, :, :], biases[..., step, :]),
        )
        matrix_prefixes.append(running_matrix)
        bias_prefixes.append(running_bias)
    return torch.stack(matrix_prefixes, dim=-3), torch.stack(bias_prefixes, dim=-2)


def parallel_affine_prefix(
    matrices: torch.Tensor,
    biases: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return every affine prefix with a logarithmic-depth Hillis-Steele scan."""

    _check_affine_steps(matrices, biases)
    length = matrices.shape[-3]
    if length <= 1:
        return matrices.clone(), biases.clone()
    matrix_prefixes = matrices
    bias_prefixes = biases
    offset = 1
    while offset < length:
        unchanged_matrices = matrix_prefixes[..., :offset, :, :]
        unchanged_biases = bias_prefixes[..., :offset, :]
        combined_matrices, combined_biases = temporal_affine_compose(
            (
                matrix_prefixes[..., :-offset, :, :],
                bias_prefixes[..., :-offset, :],
            ),
            (
                matrix_prefixes[..., offset:, :, :],
                bias_prefixes[..., offset:, :],
            ),
        )
        matrix_prefixes = torch.cat((unchanged_matrices, combined_matrices), dim=-3)
        bias_prefixes = torch.cat((unchanged_biases, combined_biases), dim=-2)
        offset *= 2
    return matrix_prefixes, bias_prefixes


def apply_affine_prefix(
    prefix_matrices: torch.Tensor,
    prefix_biases: torch.Tensor,
    initial_state: torch.Tensor,
) -> torch.Tensor:
    """Apply every prefix map to a shared initial hidden state."""

    _check_affine_steps(prefix_matrices, prefix_biases)
    transformed = torch.matmul(prefix_matrices, initial_state[..., None, :, None]).squeeze(-1)
    return transformed + prefix_biases


def _check_affine_steps(matrices: torch.Tensor, biases: torch.Tensor) -> None:
    if matrices.ndim < 3 or matrices.shape[-1] != matrices.shape[-2]:
        raise ValueError(f"matrices must have shape (..., time, d, d), got {matrices.shape}")
    expected_bias_shape = (*matrices.shape[:-2], matrices.shape[-1])
    if biases.shape != expected_bias_shape:
        raise ValueError(f"biases must have shape {expected_bias_shape}, got {biases.shape}")
