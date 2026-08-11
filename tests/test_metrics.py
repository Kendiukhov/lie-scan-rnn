from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from lie_scan.groups import compose, from_angle_translation
from lie_scan.metrics import (
    EIGHT_BODY_LANDMARKS,
    foreground_iou,
    group_residual,
    image_mse,
    normalized_equivariance_residual,
    per_sequence_pose_metrics,
    wrapped_rotation_error,
)
from lie_scan.statistics import hierarchical_bootstrap_ci, paired_bootstrap_ci


def _pose(theta: float, tx: float = 0.0, ty: float = 0.0) -> torch.Tensor:
    return from_angle_translation(
        torch.tensor(theta, dtype=torch.float64),
        torch.tensor([tx, ty], dtype=torch.float64),
    )


def test_pose_metrics_known_translation_rotation_and_output_shape() -> None:
    target = _pose(0.0).expand(2, 3, 4).clone()
    predicted = target.clone()
    predicted[0, 1] = _pose(math.pi / 2)
    predicted[0, 2] = _pose(0.0, 3.0, 4.0)

    metrics = per_sequence_pose_metrics(predicted, target)

    assert set(metrics) == {
        "path_rotation_error_rad",
        "final_rotation_error_rad",
        "path_translation_error",
        "final_translation_error",
        "path_landmark_rmse",
        "final_landmark_rmse",
    }
    assert all(value.shape == (2,) for value in metrics.values())
    torch.testing.assert_close(
        metrics["path_rotation_error_rad"],
        torch.tensor([math.pi / 6, 0.0], dtype=torch.float64),
    )
    torch.testing.assert_close(
        metrics["final_translation_error"],
        torch.tensor([5.0, 0.0], dtype=torch.float64),
    )
    # A pure translation displaces every landmark by the translation norm.
    torch.testing.assert_close(
        metrics["final_landmark_rmse"],
        torch.tensor([5.0, 0.0], dtype=torch.float64),
    )


def test_wrapped_rotation_error_crosses_branch_cut() -> None:
    predicted = _pose(math.radians(-179.0))
    target = _pose(math.radians(179.0))
    torch.testing.assert_close(
        wrapped_rotation_error(predicted, target),
        torch.tensor(math.radians(2.0), dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )


def test_group_residual_recovers_known_left_invariant_perturbation() -> None:
    target = _pose(0.8, 2.0, -1.0)
    perturbation = _pose(-0.3, 0.4, 0.7)
    predicted = compose(target, perturbation)
    torch.testing.assert_close(
        group_residual(predicted, target), perturbation, atol=1e-12, rtol=1e-12
    )


def test_identical_predictions_have_exact_zero_pose_and_equivariance_errors() -> None:
    poses = torch.stack([_pose(0.2, 0.5, -0.4), _pose(-0.7, 1.0, 2.0)]).unsqueeze(0)
    metrics = per_sequence_pose_metrics(poses, poses)
    for value in metrics.values():
        torch.testing.assert_close(value, torch.zeros_like(value), atol=1e-15, rtol=0)
    residual = normalized_equivariance_residual(poses, poses)
    torch.testing.assert_close(residual, torch.zeros_like(residual), atol=0, rtol=0)


def test_unit_circle_landmarks_give_closed_form_pure_rotation_rmse() -> None:
    predicted = _pose(math.pi / 2)
    target = _pose(0.0)
    assert EIGHT_BODY_LANDMARKS.shape == (8, 2)
    metrics = per_sequence_pose_metrics(predicted.unsqueeze(0), target.unsqueeze(0))
    # Every unit-radius point moves by chord length sqrt(2) under a ninety-degree rotation.
    torch.testing.assert_close(
        metrics["final_landmark_rmse"],
        torch.tensor(math.sqrt(2.0), dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )


def test_image_metrics_iou_empty_convention_and_mse() -> None:
    target = torch.zeros(1, 2, 1, 2, 2)
    predicted = target.clone()
    predicted[0, 1, 0, 0, 0] = 1.0

    torch.testing.assert_close(image_mse(predicted, target), torch.tensor([[0.0, 0.25]]))
    torch.testing.assert_close(foreground_iou(predicted, target), torch.tensor([[1.0, 0.0]]))


def test_normalized_equivariance_residual_has_known_relative_value() -> None:
    expected = torch.tensor([[[3.0, 4.0], [0.0, 2.0]]], dtype=torch.float64)
    observed = torch.tensor([[[6.0, 8.0], [0.0, 1.0]]], dtype=torch.float64)
    torch.testing.assert_close(
        normalized_equivariance_residual(observed, expected),
        torch.tensor([[1.0, 0.5]], dtype=torch.float64),
    )


def test_paired_bootstrap_is_deterministic_and_preserves_constant_effect() -> None:
    baseline = np.array([2.0, 3.0, 5.0, 8.0])
    method = baseline - 1.5

    first = paired_bootstrap_ci(method, baseline, n_resamples=257, seed=19)
    second = paired_bootstrap_ci(method, baseline, n_resamples=257, seed=19)

    assert first == second
    assert first.estimate == pytest.approx(-1.5)
    assert first.lower == pytest.approx(-1.5)
    assert first.upper == pytest.approx(-1.5)
    assert "p_value" not in first.to_dict()


def test_hierarchical_bootstrap_is_deterministic_and_seed_weighted() -> None:
    baseline = {
        11: np.array([3.0, 4.0, 5.0]),
        23: np.array([8.0, 9.0]),
        47: np.array([0.0, 2.0, 4.0, 6.0]),
    }
    method = {
        seed: values - shift
        for (seed, values), shift in zip(baseline.items(), [1.0, 2.0, 3.0], strict=True)
    }

    first = hierarchical_bootstrap_ci(method, baseline, n_resamples=301, seed=47)
    second = hierarchical_bootstrap_ci(method, baseline, n_resamples=301, seed=47)

    assert first == second
    assert first.estimate == pytest.approx(-2.0)
    assert first.lower <= first.estimate <= first.upper


def test_bootstrap_rejects_unpaired_or_nonfinite_observations() -> None:
    with pytest.raises(ValueError, match="identical shapes"):
        paired_bootstrap_ci([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap_ci([1.0, np.nan], [1.0, 2.0])
