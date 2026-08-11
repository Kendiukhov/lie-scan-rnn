"""Numerically stable analytic operations for the planar rigid-motion group SE(2).

A pose is stored as ``(cos(theta), sin(theta), tx, ty)``.  This avoids matrix drift while retaining
the ordinary homogeneous-matrix group law.  ``compose(left, right)`` means ``left @ right``: the
right transformation acts first on column-vector points.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def identity(
    batch_shape: Sequence[int] | torch.Size = (),
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return identity poses with shape ``(*batch_shape, 4)``."""

    dtype = dtype or torch.get_default_dtype()
    one = torch.ones(*batch_shape, dtype=dtype, device=device)
    zero = torch.zeros_like(one)
    return torch.stack((one, zero, zero, zero), dim=-1)


def from_angle_translation(theta: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
    """Construct poses from angles in radians and two-dimensional translations."""

    if translation.shape[-1] != 2:
        raise ValueError(f"translation must end in dimension 2, got {translation.shape}")
    theta, tx, ty = torch.broadcast_tensors(theta, translation[..., 0], translation[..., 1])
    return torch.stack((torch.cos(theta), torch.sin(theta), tx, ty), dim=-1)


def angle_translation(pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return principal angle and translation coordinates from an SE(2) pose."""

    _check_pose(pose)
    angle = torch.atan2(pose[..., 1], pose[..., 0])
    return angle, pose[..., 2:4]


def compose(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Compose two poses using the noncommutative ``SE(2)`` group law.

    The result acts on a point as ``left(right(point))``.  Leading dimensions follow PyTorch
    broadcasting rules.
    """

    _check_pose(left)
    _check_pose(right)
    lc, ls, lx, ly = left.unbind(dim=-1)
    rc, rs, rx, ry = right.unbind(dim=-1)
    cosine = lc * rc - ls * rs
    sine = ls * rc + lc * rs
    tx = lx + lc * rx - ls * ry
    ty = ly + ls * rx + lc * ry
    return torch.stack((cosine, sine, tx, ty), dim=-1)


def inverse(pose: torch.Tensor) -> torch.Tensor:
    """Return the group inverse of each pose."""

    _check_pose(pose)
    cosine, sine, tx, ty = pose.unbind(dim=-1)
    inverse_tx = -cosine * tx - sine * ty
    inverse_ty = sine * tx - cosine * ty
    return torch.stack((cosine, -sine, inverse_tx, inverse_ty), dim=-1)


def act(pose: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Apply poses to two-dimensional column-vector points."""

    _check_pose(pose)
    if points.shape[-1] != 2:
        raise ValueError(f"points must end in dimension 2, got {points.shape}")
    cosine, sine, tx, ty = pose.unbind(dim=-1)
    px, py = points.unbind(dim=-1)
    x = cosine * px - sine * py + tx
    y = sine * px + cosine * py + ty
    return torch.stack((x, y), dim=-1)


def se2_exp(twist: torch.Tensor) -> torch.Tensor:
    """Map twists ``(omega, vx, vy)`` to group elements with the matrix exponential."""

    if twist.shape[-1] != 3:
        raise ValueError(f"twist must end in dimension 3, got {twist.shape}")
    omega, vx, vy = twist.unbind(dim=-1)
    omega2 = omega.square()
    small = omega.abs() < 1e-4
    # Taylor branches avoid the removable singularities at zero and retain useful gradients.
    a_taylor = 1.0 - omega2 / 6.0 + omega2.square() / 120.0
    b_taylor = omega / 2.0 - omega * omega2 / 24.0 + omega * omega2.square() / 720.0
    safe_omega = torch.where(small, torch.ones_like(omega), omega)
    a_exact = torch.sin(omega) / safe_omega
    b_exact = (1.0 - torch.cos(omega)) / safe_omega
    a = torch.where(small, a_taylor, a_exact)
    b = torch.where(small, b_taylor, b_exact)
    translation = torch.stack((a * vx - b * vy, b * vx + a * vy), dim=-1)
    return from_angle_translation(omega, translation)


def se2_log(pose: torch.Tensor) -> torch.Tensor:
    """Return the principal matrix logarithm as ``(omega, vx, vy)`` coordinates."""

    omega, translation = angle_translation(pose)
    omega2 = omega.square()
    small = omega.abs() < 1e-4
    a_taylor = 1.0 - omega2 / 6.0 + omega2.square() / 120.0
    b_taylor = omega / 2.0 - omega * omega2 / 24.0 + omega * omega2.square() / 720.0
    safe_omega = torch.where(small, torch.ones_like(omega), omega)
    a_exact = torch.sin(omega) / safe_omega
    b_exact = (1.0 - torch.cos(omega)) / safe_omega
    a = torch.where(small, a_taylor, a_exact)
    b = torch.where(small, b_taylor, b_exact)
    denominator = a.square() + b.square()
    tx, ty = translation.unbind(dim=-1)
    vx = (a * tx + b * ty) / denominator
    vy = (-b * tx + a * ty) / denominator
    return torch.stack((omega, vx, vy), dim=-1)


def se2_bracket(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Compute the Lie bracket in ``se(2)`` exponential coordinates."""

    if first.shape[-1] != 3 or second.shape[-1] != 3:
        raise ValueError("both twists must end in dimension 3")
    first_w, first_x, first_y = first.unbind(dim=-1)
    second_w, second_x, second_y = second.unbind(dim=-1)
    zero = torch.zeros_like(first_w + second_w)
    bracket_x = -first_w * second_y + second_w * first_y
    bracket_y = first_w * second_x - second_w * first_x
    return torch.stack((zero, bracket_x, bracket_y), dim=-1)


def normalize_rotation(pose: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """Project the stored rotation pair back to the unit circle."""

    _check_pose(pose)
    rotation = pose[..., :2]
    norm = torch.linalg.vector_norm(rotation, dim=-1, keepdim=True).clamp_min(eps)
    return torch.cat((rotation / norm, pose[..., 2:4]), dim=-1)


def to_homogeneous_matrix(pose: torch.Tensor) -> torch.Tensor:
    """Convert analytic poses to homogeneous 3 by 3 matrices."""

    _check_pose(pose)
    cosine, sine, tx, ty = pose.unbind(dim=-1)
    zero = torch.zeros_like(cosine)
    one = torch.ones_like(cosine)
    first_row = torch.stack((cosine, -sine, tx), dim=-1)
    second_row = torch.stack((sine, cosine, ty), dim=-1)
    third_row = torch.stack((zero, zero, one), dim=-1)
    return torch.stack((first_row, second_row, third_row), dim=-2)


def from_homogeneous_matrix(matrix: torch.Tensor) -> torch.Tensor:
    """Extract the stored pose coordinates from valid homogeneous ``SE(2)`` matrices."""

    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"matrix must end in shape (3, 3), got {matrix.shape}")
    return torch.stack(
        (matrix[..., 0, 0], matrix[..., 1, 0], matrix[..., 0, 2], matrix[..., 1, 2]),
        dim=-1,
    )


def _check_pose(pose: torch.Tensor) -> None:
    if pose.shape[-1] != 4:
        raise ValueError(f"pose must end in dimension 4, got {pose.shape}")
