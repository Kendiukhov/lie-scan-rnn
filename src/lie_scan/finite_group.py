r"""Exact finite planar rigid motions on a periodic square grid.

The group is :math:`C_4 \ltimes \mathbb{Z}_N^2`.  A group element is an integer tensor
``(quarter_turns, tx, ty)``.  It acts on a coordinate ``(x, y)`` by first rotating it
counterclockwise in mathematical coordinates and then translating it, with both coordinates
reduced modulo ``N``.

``compose(left, right, N)`` means ``left @ right``: ``right`` acts first.  Consequently, a
time-ordered sequence of world-frame links has inclusive prefixes ``a_t ... a_1``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def identity(
    batch_shape: Sequence[int] | torch.Size = (),
    *,
    dtype: torch.dtype = torch.int64,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return identity elements with shape ``(*batch_shape, 3)``."""

    if dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError(f"dtype must be a signed integer dtype, got {dtype}")
    return torch.zeros((*batch_shape, 3), dtype=dtype, device=device)


def compose(left: torch.Tensor, right: torch.Tensor, modulus: int) -> torch.Tensor:
    """Compose finite poses so that ``right`` acts before ``left``.

    Leading dimensions follow PyTorch broadcasting rules.  Results are returned in canonical
    form: the rotation lies in ``{0, 1, 2, 3}`` and translations lie in ``{0, ..., N - 1}``.
    """

    _check_modulus(modulus)
    _check_pose(left)
    _check_pose(right)
    left_rotation, left_x, left_y = left.unbind(dim=-1)
    right_rotation, right_x, right_y = right.unbind(dim=-1)
    rotated_x, rotated_y = _rotate_vector(left_rotation, right_x, right_y)
    return torch.stack(
        (
            torch.remainder(left_rotation + right_rotation, 4),
            torch.remainder(left_x + rotated_x, modulus),
            torch.remainder(left_y + rotated_y, modulus),
        ),
        dim=-1,
    )


def inverse(pose: torch.Tensor, modulus: int) -> torch.Tensor:
    """Return the exact group inverse of each finite pose."""

    _check_modulus(modulus)
    _check_pose(pose)
    rotation, tx, ty = pose.unbind(dim=-1)
    inverse_rotation = torch.remainder(-rotation, 4)
    inverse_x, inverse_y = _rotate_vector(inverse_rotation, tx, ty)
    return torch.stack(
        (
            inverse_rotation,
            torch.remainder(-inverse_x, modulus),
            torch.remainder(-inverse_y, modulus),
        ),
        dim=-1,
    )


def act(pose: torch.Tensor, points: torch.Tensor, modulus: int) -> torch.Tensor:
    """Apply finite poses to integer coordinates ``(..., 2)`` on the periodic grid."""

    _check_modulus(modulus)
    _check_pose(pose)
    _check_points(points)
    rotation, tx, ty = pose.unbind(dim=-1)
    x, y = points.unbind(dim=-1)
    rotated_x, rotated_y = _rotate_vector(rotation, x, y)
    return torch.stack(
        (
            torch.remainder(rotated_x + tx, modulus),
            torch.remainder(rotated_y + ty, modulus),
        ),
        dim=-1,
    )


def temporal_compose(earlier: torch.Tensor, later: torch.Tensor, modulus: int) -> torch.Tensor:
    """Join trajectory segments in chronological order.

    For world-frame links, the later segment multiplies on the left, so this temporal operator is
    ``earlier ⊙ later = later @ earlier``.
    """

    return compose(later, earlier, modulus)


def serial_prefix(links: torch.Tensor, modulus: int) -> torch.Tensor:
    """Compute exact inclusive prefixes ``a_t ... a_1`` with a serial recurrence."""

    _check_modulus(modulus)
    _check_links(links)
    length = links.shape[-2]
    if length == 0:
        return links.clone()

    running = identity(links.shape[:-2], dtype=links.dtype, device=links.device)
    prefixes: list[torch.Tensor] = []
    for step in range(length):
        running = temporal_compose(running, links[..., step, :], modulus)
        prefixes.append(running)
    return torch.stack(prefixes, dim=-2)


def parallel_prefix(links: torch.Tensor, modulus: int) -> torch.Tensor:
    """Compute exact inclusive prefixes with a logarithmic-depth Hillis--Steele scan."""

    _check_modulus(modulus)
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
        combined = temporal_compose(earlier, later, modulus)
        prefixes = torch.cat((unchanged, combined), dim=-2)
        offset *= 2
    return prefixes


def act_image(pose: torch.Tensor, image: torch.Tensor, modulus: int) -> torch.Tensor:
    """Apply the exact induced action to scalar images on an ``N x N`` periodic grid.

    Images are indexed as ``image[..., y, x]``.  The output uses inverse-coordinate sampling,
    ``output[p] = image[pose^{-1}(p)]``, so a pixel located at ``p`` moves to ``pose(p)``.  Integer
    indexing makes this a permutation: there is no interpolation or floating-point error.

    The leading dimensions of ``pose`` and ``image`` must be broadcastable.  A multi-channel
    image can be handled by giving the pose a singleton channel dimension.
    """

    _check_modulus(modulus)
    _check_pose(pose)
    if image.ndim < 2 or image.shape[-2:] != (modulus, modulus):
        raise ValueError(
            f"image must have shape (..., {modulus}, {modulus}), got {tuple(image.shape)}"
        )

    batch_shape = torch.broadcast_shapes(pose.shape[:-1], image.shape[:-2])
    expanded_pose = pose.expand(*batch_shape, 3)
    expanded_image = image.expand(*batch_shape, modulus, modulus)

    axis = torch.arange(modulus, dtype=pose.dtype, device=pose.device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    output_points = torch.stack((x, y), dim=-1)
    source_points = act(
        inverse(expanded_pose, modulus)[..., None, None, :],
        output_points,
        modulus,
    )
    source_indices = (source_points[..., 1] * modulus + source_points[..., 0]).long()
    gathered = torch.gather(
        expanded_image.reshape(*batch_shape, modulus * modulus),
        dim=-1,
        index=source_indices.reshape(*batch_shape, modulus * modulus),
    )
    return gathered.reshape(*batch_shape, modulus, modulus)


def _rotate_vector(
    quarter_turns: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate integer vectors by a broadcastable number of counterclockwise quarter-turns."""

    rotation = torch.remainder(quarter_turns, 4)
    rotated_x = torch.where(
        rotation == 0,
        x,
        torch.where(rotation == 1, -y, torch.where(rotation == 2, -x, y)),
    )
    rotated_y = torch.where(
        rotation == 0,
        y,
        torch.where(rotation == 1, x, torch.where(rotation == 2, -y, -x)),
    )
    return rotated_x, rotated_y


def _check_modulus(modulus: int) -> None:
    if isinstance(modulus, bool) or not isinstance(modulus, int) or modulus <= 0:
        raise ValueError(f"modulus must be a positive integer, got {modulus!r}")


def _check_pose(pose: torch.Tensor) -> None:
    if pose.ndim < 1 or pose.shape[-1] != 3:
        raise ValueError(f"pose must have shape (..., 3), got {tuple(pose.shape)}")
    _check_integer_tensor(pose, "pose")


def _check_points(points: torch.Tensor) -> None:
    if points.ndim < 1 or points.shape[-1] != 2:
        raise ValueError(f"points must have shape (..., 2), got {tuple(points.shape)}")
    _check_integer_tensor(points, "points")


def _check_links(links: torch.Tensor) -> None:
    if links.ndim < 2 or links.shape[-1] != 3:
        raise ValueError(f"links must have shape (..., time, 3), got {tuple(links.shape)}")
    _check_integer_tensor(links, "links")


def _check_integer_tensor(value: torch.Tensor, name: str) -> None:
    if value.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError(f"{name} must use a signed integer dtype, got {value.dtype}")
