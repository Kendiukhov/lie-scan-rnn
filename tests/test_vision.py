from __future__ import annotations

import math

import torch

from lie_scan.groups import compose, from_angle_translation, inverse
from lie_scan.vision import (
    PairTransitionEncoder,
    act_image,
    adjacent_frame_pairs,
    encode_adjacent_pairs,
    pad_to_canvas,
    render_pose_sequence,
    sample_frame_pairs,
)


def _asymmetric_images(batch_size: int, size: int = 15) -> torch.Tensor:
    """Make interpolation-sensitive test images without downloading MNIST."""

    images = torch.zeros(batch_size, 1, size, size)
    images[:, 0, 3:10, 4] = 0.7
    images[:, 0, 9, 4:11] = 1.0
    images[:, 0, 5:8, 8:10] = 0.4
    return images


def test_pad_to_canvas_centres_images() -> None:
    images = torch.arange(2 * 28 * 28, dtype=torch.float32).reshape(2, 1, 28, 28)
    padded = pad_to_canvas(images, canvas_size=63)

    assert padded.shape == (2, 1, 63, 63)
    torch.testing.assert_close(padded[..., 17:45, 17:45], images)
    assert torch.count_nonzero(padded[..., :17, :]) == 0
    assert torch.count_nonzero(padded[..., 45:, :]) == 0


def test_identity_image_action_is_identity() -> None:
    image = _asymmetric_images(2)
    identity_pose = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(2, -1)

    transformed = act_image(identity_pose, image)

    torch.testing.assert_close(transformed, image, atol=1e-6, rtol=0.0)


def test_positive_x_translation_moves_content_right_by_one_pixel() -> None:
    size = 9
    image = torch.zeros(1, 1, size, size)
    image[0, 0, 4, 3] = 1.0
    # With align_corners=False, one horizontal pixel is 2 / width normalized units.
    pose = from_angle_translation(torch.tensor([0.0]), torch.tensor([[2.0 / size, 0.0]]))

    transformed = act_image(pose, image)

    peak_row, peak_column = torch.nonzero(transformed[0, 0] == transformed.max())[0]
    assert (peak_row.item(), peak_column.item()) == (4, 4)
    assert transformed[0, 0, 4, 4] > 0.999


def test_image_action_matches_compose_for_grid_preserving_motions() -> None:
    image = _asymmetric_images(1, size=15)
    rotation = from_angle_translation(
        torch.tensor([math.pi / 2]),
        torch.zeros(1, 2),
    )
    translation = from_angle_translation(
        torch.tensor([0.0]),
        torch.tensor([[2.0 / 15.0, 0.0]]),
    )

    direct = act_image(compose(translation, rotation), image, mode="nearest")
    successive = act_image(translation, act_image(rotation, image, mode="nearest"), mode="nearest")

    torch.testing.assert_close(direct, successive, atol=0.0, rtol=0.0)


def test_render_pose_sequence_has_expected_shape_and_gradients() -> None:
    source = _asymmetric_images(2).requires_grad_()
    angles = torch.tensor(
        [[0.05, -0.12, 0.18], [-0.08, 0.14, 0.2]],
        requires_grad=True,
    )
    translations = torch.tensor(
        [
            [[0.01, 0.03], [0.04, -0.02], [-0.05, 0.02]],
            [[-0.03, 0.01], [0.02, 0.04], [0.05, -0.03]],
        ],
        requires_grad=True,
    )
    poses = from_angle_translation(angles, translations)

    frames = render_pose_sequence(source, poses)
    frames.square().mean().backward()

    assert frames.shape == (2, 3, 1, 15, 15)
    assert source.grad is not None and torch.isfinite(source.grad).all()
    assert angles.grad is not None and torch.count_nonzero(angles.grad) > 0
    assert translations.grad is not None and torch.count_nonzero(translations.grad) > 0


def test_sampled_pair_targets_are_world_frame_links() -> None:
    generator = torch.Generator().manual_seed(7)
    pairs = sample_frame_pairs(
        _asymmetric_images(16),
        canvas_size=21,
        primitive="mixed",
        generator=generator,
    )

    expected_next_poses = compose(pairs.target_links, pairs.initial_poses)
    recovered_links = compose(pairs.next_poses, inverse(pairs.initial_poses))
    torch.testing.assert_close(pairs.next_poses, expected_next_poses, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pairs.target_links, recovered_links, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        torch.linalg.vector_norm(pairs.target_links[..., :2], dim=-1),
        torch.ones(16),
    )
    assert pairs.previous_frames.shape == (16, 1, 21, 21)
    assert pairs.next_frames.shape == (16, 1, 21, 21)
    assert pairs.is_rotation.any() and (~pairs.is_rotation).any()
    assert torch.count_nonzero(pairs.target_links[pairs.is_rotation, 2:]) == 0
    torch.testing.assert_close(
        pairs.target_links[~pairs.is_rotation, :2],
        torch.tensor([1.0, 0.0]).expand((~pairs.is_rotation).sum(), -1),
    )


def test_encoder_returns_valid_bounded_group_elements_for_all_adjacent_pairs() -> None:
    torch.manual_seed(3)
    encoder = PairTransitionEncoder(in_channels=1, max_angle=0.4, max_translation=0.2)
    frames = torch.rand(2, 5, 1, 32, 32, requires_grad=True)
    previous, following = adjacent_frame_pairs(frames)

    parallel_links = encode_adjacent_pairs(encoder, frames)
    direct_links = encoder(
        previous.reshape(-1, 1, 32, 32),
        following.reshape(-1, 1, 32, 32),
    ).reshape(2, 4, 4)

    assert parallel_links.shape == (2, 4, 4)
    torch.testing.assert_close(parallel_links, direct_links)
    torch.testing.assert_close(
        torch.linalg.vector_norm(parallel_links[..., :2], dim=-1),
        torch.ones(2, 4),
        atol=1e-6,
        rtol=1e-6,
    )
    angles = torch.atan2(parallel_links[..., 1], parallel_links[..., 0])
    assert torch.all(angles.abs() <= 0.4)
    assert torch.all(parallel_links[..., 2:].abs() <= 0.2)

    parallel_links[..., 2:].square().mean().backward()
    assert frames.grad is not None and torch.isfinite(frames.grad).all()
