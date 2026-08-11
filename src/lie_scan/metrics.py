"""Evaluation metrics for trajectories of planar rigid transformations.

All pose functions use the package representation ``(cos(theta), sin(theta), tx, ty)``.
Trajectory inputs have shape ``(..., T, 4)`` and summary functions preserve every leading
dimension, returning one value per sequence.  Rotation errors are in radians and translation and
landmark errors use the same distance unit as the pose translations.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from lie_scan.groups import act, compose, inverse

# Eight equally spaced, unit-radius body-frame points.  Keeping this constant explicit makes the
# landmark metric independent of image content and reproducible across synthetic and MNIST runs.
SQRT_HALF = 2.0**-0.5
EIGHT_BODY_LANDMARKS = torch.tensor(
    [
        [1.0, 0.0],
        [SQRT_HALF, SQRT_HALF],
        [0.0, 1.0],
        [-SQRT_HALF, SQRT_HALF],
        [-1.0, 0.0],
        [-SQRT_HALF, -SQRT_HALF],
        [0.0, -1.0],
        [SQRT_HALF, -SQRT_HALF],
    ],
    dtype=torch.float64,
)


def group_residual(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return the left-invariant pose residual ``target^{-1} @ predicted``.

    The residual is identity exactly when the two poses are equal.  Its translation is expressed
    in the target frame; its Euclidean norm is nevertheless equal to the world-frame translation
    discrepancy because the frame change is a rotation.
    """

    _validate_pose_pair(predicted, target)
    return compose(inverse(target), predicted)


def wrapped_rotation_error(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return absolute principal-angle error in radians, with values in ``[0, pi]``."""

    residual = group_residual(predicted, target)
    return torch.atan2(residual[..., 1], residual[..., 0]).abs()


# Short alias retained for callers that already make the wrapping convention explicit in labels.
rotation_error = wrapped_rotation_error


def translation_error(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return Euclidean translation error at every pose."""

    residual = group_residual(predicted, target)
    return torch.linalg.vector_norm(residual[..., 2:4], dim=-1)


def landmark_rmse(
    predicted: torch.Tensor,
    target: torch.Tensor,
    *,
    landmarks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return root mean squared Euclidean displacement over fixed body landmarks.

    ``landmarks`` may override :data:`EIGHT_BODY_LANDMARKS` for an ablation, but must have shape
    ``(L, 2)``.  The square is taken over each landmark's Euclidean distance and then averaged over
    landmarks; coordinates are not treated as separate observations.
    """

    _validate_pose_pair(predicted, target)
    body_points = EIGHT_BODY_LANDMARKS if landmarks is None else landmarks
    if body_points.ndim != 2 or body_points.shape[0] == 0 or body_points.shape[1] != 2:
        raise ValueError(f"landmarks must have non-empty shape (L, 2), got {body_points.shape}")
    body_points = body_points.to(dtype=predicted.dtype, device=predicted.device)
    predicted_points = act(predicted.unsqueeze(-2), body_points)
    target_points = act(target.unsqueeze(-2), body_points)
    squared_distance = (predicted_points - target_points).square().sum(dim=-1)
    return squared_distance.mean(dim=-1).sqrt()


def pose_error_series(
    predicted: torch.Tensor,
    target: torch.Tensor,
    *,
    landmarks: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Return the three pose-error time series, each with shape ``(..., T)``."""

    _validate_trajectories(predicted, target)
    return {
        "rotation_error_rad": wrapped_rotation_error(predicted, target),
        "translation_error": translation_error(predicted, target),
        "landmark_rmse": landmark_rmse(predicted, target, landmarks=landmarks),
    }


def per_sequence_pose_metrics(
    predicted: torch.Tensor,
    target: torch.Tensor,
    *,
    landmarks: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Return path-mean and final-step errors with shape ``predicted.shape[:-2]``.

    The returned tensors can be flattened and written directly as columns in a per-sequence CSV.
    A path metric is the arithmetic mean of the corresponding per-step metric.
    """

    series = pose_error_series(predicted, target, landmarks=landmarks)
    summaries: dict[str, torch.Tensor] = {}
    for name, values in series.items():
        summaries[f"path_{name}"] = values.mean(dim=-1)
        summaries[f"final_{name}"] = values[..., -1]
    return summaries


# A descriptive alias used by analysis code and notebooks.
summarize_pose_errors = per_sequence_pose_metrics


def image_mse(
    predicted: torch.Tensor,
    target: torch.Tensor,
    *,
    feature_dims: int | Sequence[int] = (-3, -2, -1),
) -> torch.Tensor:
    """Return mean squared image error while preserving sequence dimensions.

    By default frames end in ``(C, H, W)``.  For channel-free frames ending in ``(H, W)``, pass
    ``feature_dims=(-2, -1)``.  Thus an input shaped ``(N, T, C, H, W)`` returns ``(N, T)``.
    """

    _validate_equal_tensor_shapes(predicted, target, name="images")
    dims = _canonical_feature_dims(predicted.ndim, feature_dims)
    difference = predicted - target
    return difference.square().mean(dim=dims)


def foreground_iou(
    predicted: torch.Tensor,
    target: torch.Tensor,
    *,
    threshold: float = 0.5,
    feature_dims: int | Sequence[int] = (-3, -2, -1),
) -> torch.Tensor:
    """Return thresholded foreground intersection-over-union for each frame.

    Pixels greater than or equal to ``threshold`` are foreground.  Two empty masks have IoU 1,
    reflecting exact agreement rather than an undefined or silently discarded observation.
    """

    _validate_equal_tensor_shapes(predicted, target, name="images")
    dims = _canonical_feature_dims(predicted.ndim, feature_dims)
    predicted_mask = predicted >= threshold
    target_mask = target >= threshold
    intersection = (predicted_mask & target_mask).sum(dim=dims)
    union = (predicted_mask | target_mask).sum(dim=dims)
    output_dtype = predicted.dtype if predicted.is_floating_point() else torch.get_default_dtype()
    ratio = intersection.to(output_dtype) / union.clamp_min(1).to(output_dtype)
    return torch.where(union == 0, torch.ones_like(ratio), ratio)


def per_sequence_image_metrics(
    predicted: torch.Tensor,
    target: torch.Tensor,
    *,
    threshold: float = 0.5,
    feature_dims: int | Sequence[int] = (-3, -2, -1),
) -> dict[str, torch.Tensor]:
    """Return path-mean and final frame MSE/foreground-IoU per sequence."""

    mse = image_mse(predicted, target, feature_dims=feature_dims)
    iou = foreground_iou(
        predicted,
        target,
        threshold=threshold,
        feature_dims=feature_dims,
    )
    if mse.ndim == 0 or mse.shape[-1] == 0:
        raise ValueError("image inputs must contain a non-empty time dimension before frame axes")
    return {
        "path_image_mse": mse.mean(dim=-1),
        "final_image_mse": mse[..., -1],
        "path_foreground_iou": iou.mean(dim=-1),
        "final_foreground_iou": iou[..., -1],
    }


summarize_image_errors = per_sequence_image_metrics


def normalized_equivariance_residual(
    observed: torch.Tensor,
    expected: torch.Tensor,
    *,
    feature_dims: int | Sequence[int] = -1,
    eps: float | None = None,
) -> torch.Tensor:
    """Return ``||observed - expected||_2 / max(||expected||_2, eps)``.

    The feature dimensions are reduced while batch and time dimensions are preserved.  For pose
    trajectories the default produces shape ``(..., T)``; for images, callers can pass the three
    frame dimensions.  The target-anchored normalization is conventional relative error and is
    deliberately reported alongside, rather than in place of, raw residuals.
    """

    _validate_equal_tensor_shapes(observed, expected, name="equivariance operands")
    if not observed.is_floating_point() or not expected.is_floating_point():
        raise TypeError("normalized equivariance residual requires floating-point tensors")
    dims = _canonical_feature_dims(observed.ndim, feature_dims)
    if eps is None:
        eps = torch.finfo(observed.dtype).eps
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    numerator = torch.linalg.vector_norm(observed - expected, dim=dims)
    denominator = torch.linalg.vector_norm(expected, dim=dims).clamp_min(eps)
    return numerator / denominator


def per_sequence_equivariance_metrics(
    observed: torch.Tensor,
    expected: torch.Tensor,
    *,
    feature_dims: int | Sequence[int] = -1,
    eps: float | None = None,
) -> dict[str, torch.Tensor]:
    """Return path-mean, final, and maximum normalized residual per sequence."""

    residual = normalized_equivariance_residual(
        observed,
        expected,
        feature_dims=feature_dims,
        eps=eps,
    )
    if residual.ndim == 0 or residual.shape[-1] == 0:
        raise ValueError("inputs must contain a non-empty time dimension before feature axes")
    return {
        "path_normalized_equivariance_residual": residual.mean(dim=-1),
        "final_normalized_equivariance_residual": residual[..., -1],
        "max_normalized_equivariance_residual": residual.amax(dim=-1),
    }


def _validate_pose_pair(predicted: torch.Tensor, target: torch.Tensor) -> None:
    _validate_equal_tensor_shapes(predicted, target, name="poses")
    if predicted.ndim == 0 or predicted.shape[-1] != 4:
        raise ValueError(f"poses must end in dimension 4, got {predicted.shape}")
    if not predicted.is_floating_point() or not target.is_floating_point():
        raise TypeError("pose metrics require floating-point tensors")
    if predicted.dtype != target.dtype or predicted.device != target.device:
        raise ValueError("predicted and target poses must have the same dtype and device")


def _validate_trajectories(predicted: torch.Tensor, target: torch.Tensor) -> None:
    _validate_pose_pair(predicted, target)
    if predicted.ndim < 2 or predicted.shape[-2] == 0:
        raise ValueError(
            f"pose trajectories must have non-empty shape (..., T, 4), got {predicted.shape}"
        )


def _validate_equal_tensor_shapes(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    name: str,
) -> None:
    if not isinstance(first, torch.Tensor) or not isinstance(second, torch.Tensor):
        raise TypeError(f"{name} must be torch.Tensor instances")
    if first.shape != second.shape:
        raise ValueError(f"{name} must have identical shapes, got {first.shape} and {second.shape}")


def _canonical_feature_dims(ndim: int, dims: int | Sequence[int]) -> tuple[int, ...]:
    requested = (dims,) if isinstance(dims, int) else tuple(dims)
    if not requested:
        raise ValueError("feature_dims must contain at least one dimension")
    canonical: list[int] = []
    for dim in requested:
        normalized = dim + ndim if dim < 0 else dim
        if normalized < 0 or normalized >= ndim:
            raise ValueError(f"feature dimension {dim} is invalid for a rank-{ndim} tensor")
        canonical.append(normalized)
    if len(set(canonical)) != len(canonical):
        raise ValueError(f"feature_dims contains duplicates: {requested}")
    return tuple(sorted(canonical))
