"""Differentiable image rendering and pairwise ``SE(2)`` transition estimation.

The group convention is the one used by :mod:`lie_scan.groups`: points are column vectors,
``compose(left, right)`` applies ``right`` first, and translations are expressed in normalized
canvas coordinates with ``x`` pointing right and ``y`` pointing up.  Under
``align_corners=False``, a one-pixel displacement is ``2 / width`` horizontally or ``2 / height``
vertically.  Images use the usual row-down convention; :func:`act_image` performs that coordinate
conversion internally.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from lie_scan.groups import compose, from_angle_translation


@dataclass(frozen=True)
class FramePairBatch:
    """Rendered supervised pairs and the poses used to construct them.

    ``target_links`` are world-frame transitions, so every sample obeys
    ``next_poses = compose(target_links, initial_poses)``.
    """

    previous_frames: torch.Tensor
    next_frames: torch.Tensor
    target_links: torch.Tensor
    initial_poses: torch.Tensor
    next_poses: torch.Tensor
    is_rotation: torch.Tensor


def pad_to_canvas(
    images: torch.Tensor,
    canvas_size: int = 64,
    *,
    value: float = 0.0,
) -> torch.Tensor:
    """Centre-pad the final two image dimensions to a square canvas.

    The function accepts an arbitrary number of leading dimensions, including ``(H, W)``,
    ``(C, H, W)``, and ``(B, C, H, W)``.  When an odd number of padding pixels is needed, the extra
    pixel is placed on the bottom or right.
    """

    if images.ndim < 2:
        raise ValueError(f"images must have at least two dimensions, got {tuple(images.shape)}")
    if isinstance(canvas_size, bool) or not isinstance(canvas_size, int) or canvas_size <= 0:
        raise ValueError(f"canvas_size must be a positive integer, got {canvas_size!r}")

    height, width = images.shape[-2:]
    if height > canvas_size or width > canvas_size:
        raise ValueError(
            f"image dimensions {(height, width)} exceed the {canvas_size} by {canvas_size} canvas"
        )
    vertical_padding = canvas_size - height
    horizontal_padding = canvas_size - width
    left = horizontal_padding // 2
    right = horizontal_padding - left
    top = vertical_padding // 2
    bottom = vertical_padding - top
    return F.pad(images, (left, right, top, bottom), value=value)


def act_image(
    pose: torch.Tensor,
    image: torch.Tensor,
    *,
    mode: Literal["bilinear", "nearest", "bicubic"] = "bilinear",
    padding_mode: Literal["zeros", "border", "reflection"] = "zeros",
) -> torch.Tensor:
    r"""Apply the inverse-sampling image action induced by an ``SE(2)`` pose.

    ``pose`` has shape ``(..., 4)`` and ``image`` has shape ``(..., C, H, W)``; their leading
    dimensions are broadcast.  The returned image satisfies
    :math:`(g \cdot I)(p) = I(g^{-1}p)`, so visible content moves according to ``groups.act``.
    The pose is converted to the image dtype and device, preserving autograd through the cast.
    """

    if pose.ndim < 1 or pose.shape[-1] != 4:
        raise ValueError(f"pose must have shape (..., 4), got {tuple(pose.shape)}")
    if image.ndim < 3:
        raise ValueError(f"image must have shape (..., C, H, W), got {tuple(image.shape)}")
    if not image.is_floating_point():
        raise TypeError(f"image must have a floating-point dtype, got {image.dtype}")

    channels, height, width = image.shape[-3:]
    batch_shape = torch.broadcast_shapes(pose.shape[:-1], image.shape[:-3])
    expanded_image = image.expand(*batch_shape, channels, height, width)
    expanded_pose = pose.to(dtype=image.dtype, device=image.device).expand(*batch_shape, 4)

    cosine, sine, tx, ty = expanded_pose.reshape(-1, 4).unbind(dim=-1)
    # affine_grid maps each output location to a source location.  This is g^{-1} in normalized
    # coordinates after changing from mathematical y-up coordinates to image-grid y-down ones.
    theta = torch.stack(
        (
            cosine,
            -sine,
            -cosine * tx - sine * ty,
            sine,
            cosine,
            -sine * tx + cosine * ty,
        ),
        dim=-1,
    ).reshape(-1, 2, 3)
    flat_image = expanded_image.reshape(-1, channels, height, width)
    grid = F.affine_grid(theta, flat_image.shape, align_corners=False)
    transformed = F.grid_sample(
        flat_image,
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=False,
    )
    return transformed.reshape(*batch_shape, channels, height, width)


def render_pose_sequence(source_images: torch.Tensor, poses: torch.Tensor) -> torch.Tensor:
    """Render all poses directly from the original sources, never from a previous frame.

    ``source_images`` has shape ``(..., C, H, W)`` and ``poses`` has shape
    ``(..., time, 4)``.  The result has shape ``(..., time, C, H, W)``.  Direct rendering avoids
    the accumulating blur and boundary loss caused by recursively warping rasterized frames.
    """

    if poses.ndim < 2 or poses.shape[-1] != 4:
        raise ValueError(f"poses must have shape (..., time, 4), got {tuple(poses.shape)}")
    if source_images.ndim < 3:
        raise ValueError(
            f"source_images must have shape (..., C, H, W), got {tuple(source_images.shape)}"
        )
    return act_image(poses, source_images.unsqueeze(-4))


def sample_frame_pairs(
    source_images: torch.Tensor,
    *,
    canvas_size: int = 64,
    rotation_range: tuple[float, float] = (math.radians(4.0), math.radians(12.0)),
    translation_range: tuple[float, float] = (0.03, 0.08),
    initial_angle_range: tuple[float, float] = (-math.pi, math.pi),
    initial_translation_range: tuple[float, float] = (-0.12, 0.12),
    primitive: Literal["mixed", "rotation", "translation"] = "mixed",
    rotation_probability: float = 0.5,
    generator: torch.Generator | None = None,
) -> FramePairBatch:
    """Sample one supervised primitive transition for every source image.

    Each initial pose contains a random rotation and translation.  The target link is either a
    rotation about the fixed world origin or a translation in a uniformly random direction; it is
    multiplied on the left of the initial pose.  Rotation magnitudes are in radians and translation
    magnitudes are in normalized canvas coordinates.
    """

    if source_images.ndim != 4:
        raise ValueError(
            f"source_images must have shape (batch, channels, H, W), got {source_images.shape}"
        )
    if not source_images.is_floating_point():
        raise TypeError(
            f"source_images must have a floating-point dtype, got {source_images.dtype}"
        )
    _validate_interval("rotation_range", rotation_range, nonnegative=True)
    _validate_interval("translation_range", translation_range, nonnegative=True)
    _validate_interval("initial_angle_range", initial_angle_range)
    _validate_interval("initial_translation_range", initial_translation_range)
    if primitive not in {"mixed", "rotation", "translation"}:
        raise ValueError(
            f"primitive must be one of 'mixed', 'rotation', or 'translation', got {primitive!r}"
        )
    if not 0.0 <= rotation_probability <= 1.0:
        raise ValueError(f"rotation_probability must lie in [0, 1], got {rotation_probability}")

    source_images = pad_to_canvas(source_images, canvas_size)
    batch_size = source_images.shape[0]
    random_options = {
        "dtype": source_images.dtype,
        "device": source_images.device,
        "generator": generator,
    }
    initial_angles = _uniform((batch_size,), initial_angle_range, **random_options)
    initial_translations = _uniform((batch_size, 2), initial_translation_range, **random_options)
    initial_poses = from_angle_translation(initial_angles, initial_translations)

    if primitive == "rotation":
        is_rotation = torch.ones(batch_size, dtype=torch.bool, device=source_images.device)
    elif primitive == "translation":
        is_rotation = torch.zeros(batch_size, dtype=torch.bool, device=source_images.device)
    else:
        is_rotation = (
            torch.rand(batch_size, device=source_images.device, generator=generator)
            < rotation_probability
        )

    rotation_magnitudes = _uniform((batch_size,), rotation_range, **random_options)
    rotation_signs = torch.where(
        torch.rand(batch_size, device=source_images.device, generator=generator) < 0.5,
        -torch.ones((), dtype=source_images.dtype, device=source_images.device),
        torch.ones((), dtype=source_images.dtype, device=source_images.device),
    )
    target_angles = torch.where(
        is_rotation,
        rotation_signs * rotation_magnitudes,
        torch.zeros_like(rotation_magnitudes),
    )

    translation_magnitudes = _uniform((batch_size,), translation_range, **random_options)
    translation_directions = _uniform((batch_size,), (-math.pi, math.pi), **random_options)
    sampled_translations = translation_magnitudes[:, None] * torch.stack(
        (torch.cos(translation_directions), torch.sin(translation_directions)),
        dim=-1,
    )
    target_translations = torch.where(
        is_rotation[:, None],
        torch.zeros_like(sampled_translations),
        sampled_translations,
    )
    target_links = from_angle_translation(target_angles, target_translations)
    next_poses = compose(target_links, initial_poses)
    frames = render_pose_sequence(source_images, torch.stack((initial_poses, next_poses), dim=1))
    return FramePairBatch(
        previous_frames=frames[:, 0],
        next_frames=frames[:, 1],
        target_links=target_links,
        initial_poses=initial_poses,
        next_poses=next_poses,
        is_rotation=is_rotation,
    )


class PairTransitionEncoder(nn.Module):
    """Compact CNN that maps two frames to a valid, bounded ``SE(2)`` element.

    Previous, following, and signed-difference channels are processed jointly.  The three raw
    outputs are squashed into one angle and a two-dimensional translation; constructing the pose
    from sine and cosine makes the returned rotation valid by construction.
    """

    def __init__(
        self,
        in_channels: int = 1,
        *,
        max_angle: float = math.pi,
        max_translation: float = 0.25,
    ) -> None:
        super().__init__()
        if isinstance(in_channels, bool) or not isinstance(in_channels, int) or in_channels <= 0:
            raise ValueError(f"in_channels must be a positive integer, got {in_channels!r}")
        if not 0.0 < max_angle <= math.pi:
            raise ValueError(f"max_angle must lie in (0, pi], got {max_angle}")
        if max_translation <= 0.0:
            raise ValueError(f"max_translation must be positive, got {max_translation}")

        self.in_channels = in_channels
        self.max_angle = float(max_angle)
        self.max_translation = float(max_translation)
        self.features = nn.Sequential(
            nn.Conv2d(3 * in_channels, 24, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 3),
        )

    def forward(self, previous: torch.Tensor, following: torch.Tensor) -> torch.Tensor:
        """Estimate links from identically shaped ``(batch, channels, H, W)`` frames."""

        if previous.ndim != 4 or following.shape != previous.shape:
            raise ValueError(
                "previous and following must have the same (batch, channels, H, W) shape, "
                f"got {tuple(previous.shape)} and {tuple(following.shape)}"
            )
        if previous.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels, got {previous.shape[1]}")
        pair_channels = torch.cat((previous, following, following - previous), dim=1)
        raw_parameters = self.head(self.features(pair_channels))
        angle = self.max_angle * torch.tanh(raw_parameters[:, 0])
        translation = self.max_translation * torch.tanh(raw_parameters[:, 1:3])
        return from_angle_translation(angle, translation)


def adjacent_frame_pairs(frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return aligned views of all adjacent pairs in ``(..., time, C, H, W)`` frames."""

    if frames.ndim < 4:
        raise ValueError(f"frames must have shape (..., time, C, H, W), got {frames.shape}")
    if frames.shape[-4] < 2:
        raise ValueError(f"frames must contain at least two time steps, got {frames.shape[-4]}")
    return frames[..., :-1, :, :, :], frames[..., 1:, :, :, :]


def encode_adjacent_pairs(encoder: nn.Module, frames: torch.Tensor) -> torch.Tensor:
    """Encode every adjacent frame pair in one parallel CNN batch.

    The output has shape ``(..., time - 1, 4)``.  Flattening time into the batch dimension ensures
    the encoder is invoked once rather than in a Python loop.
    """

    previous, following = adjacent_frame_pairs(frames)
    channels, height, width = frames.shape[-3:]
    flat_previous = previous.reshape(-1, channels, height, width)
    flat_following = following.reshape(-1, channels, height, width)
    flat_links = encoder(flat_previous, flat_following)
    if flat_links.shape != (flat_previous.shape[0], 4):
        raise ValueError(
            "encoder must return one SE(2) element per pair with shape (batch, 4), "
            f"got {flat_links.shape}"
        )
    return flat_links.reshape(*frames.shape[:-4], frames.shape[-4] - 1, 4)


def _uniform(
    shape: tuple[int, ...],
    interval: tuple[float, float],
    *,
    dtype: torch.dtype,
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    lower, upper = interval
    return lower + (upper - lower) * torch.rand(
        shape,
        dtype=dtype,
        device=device,
        generator=generator,
    )


def _validate_interval(
    name: str,
    interval: tuple[float, float],
    *,
    nonnegative: bool = False,
) -> None:
    if len(interval) != 2:
        raise ValueError(f"{name} must contain exactly two bounds, got {interval!r}")
    lower, upper = interval
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise ValueError(f"{name} must be finite and increasing, got {interval!r}")
    if nonnegative and lower < 0.0:
        raise ValueError(f"{name} must be nonnegative, got {interval!r}")
