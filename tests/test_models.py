from __future__ import annotations

import torch

from lie_scan.groups import from_angle_translation
from lie_scan.models import (
    GRUPoseIntegrator,
    IndependentFlowGRU,
    LearnedPoseComposer,
    pose_regression_loss,
    trainable_parameter_count,
)


def _links(batch: int = 3, length: int = 7) -> torch.Tensor:
    generator = torch.Generator().manual_seed(19)
    angles = 0.2 * torch.randn(batch, length, generator=generator)
    translations = 0.1 * torch.randn(batch, length, 2, generator=generator)
    return from_angle_translation(angles, translations)


def test_learned_integrators_return_valid_pose_sequences() -> None:
    links = _links()
    for model in (GRUPoseIntegrator(16), IndependentFlowGRU(8), LearnedPoseComposer(16)):
        prediction = model(links)
        assert prediction.shape == links.shape
        torch.testing.assert_close(
            torch.linalg.vector_norm(prediction[..., :2], dim=-1),
            torch.ones(links.shape[:2]),
            atol=1e-6,
            rtol=1e-6,
        )
        assert trainable_parameter_count(model) > 0


def test_empty_learned_composer_sequence_is_supported() -> None:
    links = torch.empty(2, 0, 4)
    assert LearnedPoseComposer(8)(links).shape == links.shape


def test_pose_loss_is_zero_for_identical_valid_poses() -> None:
    links = _links()
    torch.testing.assert_close(pose_regression_loss(links, links), torch.tensor(0.0))


def test_pose_loss_penalizes_rotation_and_translation() -> None:
    target = from_angle_translation(torch.tensor([0.0]), torch.zeros(1, 2))
    rotated = from_angle_translation(torch.tensor([0.5]), torch.zeros(1, 2))
    shifted = from_angle_translation(torch.tensor([0.0]), torch.tensor([[0.4, 0.0]]))
    assert pose_regression_loss(rotated, target) > 0
    assert pose_regression_loss(shifted, target) > 0
