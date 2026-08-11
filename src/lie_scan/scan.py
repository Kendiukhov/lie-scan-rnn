"""Serial and parallel prefix operations for time-ordered ``SE(2)`` links."""

from __future__ import annotations

import torch

from lie_scan.groups import (
    angle_translation,
    compose,
    from_angle_translation,
    identity,
    se2_bracket,
    se2_exp,
    se2_log,
)


def temporal_compose(earlier: torch.Tensor, later: torch.Tensor) -> torch.Tensor:
    """Concatenate trajectory segments that occur in temporal order.

    With world-frame links and column vectors, the later link multiplies on the left.  Thus the
    temporal operator is ``earlier ⊙ later = later @ earlier``.  It is associative because group
    multiplication is associative, but it is generally not commutative.
    """

    return compose(later, earlier)


def serial_prefix(links: torch.Tensor) -> torch.Tensor:
    """Evaluate inclusive prefixes ``a_t ... a_1`` with a serial recurrence."""

    _check_links(links)
    length = links.shape[-2]
    if length == 0:
        return links.clone()
    running = identity(links.shape[:-2], dtype=links.dtype, device=links.device)
    prefixes: list[torch.Tensor] = []
    for step in range(length):
        running = temporal_compose(running, links[..., step, :])
        prefixes.append(running)
    return torch.stack(prefixes, dim=-2)


def parallel_prefix(links: torch.Tensor) -> torch.Tensor:
    """Evaluate inclusive prefixes with a differentiable Hillis-Steele scan.

    The dependency depth is logarithmic in sequence length.  This compact reference implementation
    performs ``O(T log T)`` work and intentionally makes no claim of kernel-level speedup.
    """

    _check_links(links)
    length = links.shape[-2]
    if length <= 1:
        return links.clone()
    prefixes = links
    offset = 1
    while offset < length:
        unchanged = prefixes[..., :offset, :]
        earlier = prefixes[..., :-offset, :]
        later = prefixes[..., offset:, :]
        combined = temporal_compose(earlier, later)
        prefixes = torch.cat((unchanged, combined), dim=-2)
        offset *= 2
    return prefixes


def factorized_prefix(links: torch.Tensor) -> torch.Tensor:
    """Accumulate rotation and world-frame translation as independent flow channels."""

    _check_links(links)
    angles, translations = angle_translation(links)
    return from_angle_translation(
        torch.cumsum(angles, dim=-1),
        torch.cumsum(translations, dim=-2),
    )


def lie_additive_prefix(links: torch.Tensor) -> torch.Tensor:
    """Sum transition logarithms before exponentiating, thereby discarding order."""

    _check_links(links)
    return se2_exp(torch.cumsum(se2_log(links), dim=-2))


def bch2_prefix(links: torch.Tensor) -> torch.Tensor:
    """Approximate ordered products with the leading Baker-Campbell-Hausdorff commutator."""

    _check_links(links)
    length = links.shape[-2]
    if length == 0:
        return links.clone()
    accumulated = torch.zeros(*links.shape[:-2], 3, dtype=links.dtype, device=links.device)
    prefixes: list[torch.Tensor] = []
    for step in range(length):
        current = se2_log(links[..., step, :])
        # log(exp(current) exp(accumulated)) through second order.
        accumulated = current + accumulated + 0.5 * se2_bracket(current, accumulated)
        prefixes.append(se2_exp(accumulated))
    return torch.stack(prefixes, dim=-2)


def _check_links(links: torch.Tensor) -> None:
    if links.ndim < 2 or links.shape[-1] != 4:
        raise ValueError(f"links must have shape (..., time, 4), got {links.shape}")
