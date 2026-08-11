from __future__ import annotations

import torch

from lie_scan.finite_group import (
    act,
    act_image,
    compose,
    identity,
    inverse,
    parallel_prefix,
    serial_prefix,
)

MODULUS = 11


def _random_poses(*shape: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    rotations = torch.randint(0, 4, shape, generator=generator)
    translations = torch.randint(0, MODULUS, (*shape, 2), generator=generator)
    return torch.cat((rotations.unsqueeze(-1), translations), dim=-1)


def test_group_laws_and_coordinate_action_hold_exactly() -> None:
    first = _random_poses(257, seed=1)
    second = _random_poses(257, seed=2)
    third = _random_poses(257, seed=3)
    points = torch.randint(
        -3 * MODULUS,
        3 * MODULUS,
        (257, 2),
        generator=torch.Generator().manual_seed(4),
    )
    group_identity = identity((257,))

    assert torch.equal(
        compose(compose(first, second, MODULUS), third, MODULUS),
        compose(first, compose(second, third, MODULUS), MODULUS),
    )
    assert torch.equal(compose(first, group_identity, MODULUS), first)
    assert torch.equal(compose(group_identity, first, MODULUS), first)
    assert torch.equal(compose(first, inverse(first, MODULUS), MODULUS), group_identity)
    assert torch.equal(compose(inverse(first, MODULUS), first, MODULUS), group_identity)
    assert torch.equal(
        act(compose(first, second, MODULUS), points, MODULUS),
        act(first, act(second, points, MODULUS), MODULUS),
    )


def test_quarter_turn_and_translation_do_not_commute() -> None:
    rotation = torch.tensor([1, 0, 0])
    translation = torch.tensor([0, 1, 0])

    rotation_then_translation = compose(translation, rotation, MODULUS)
    translation_then_rotation = compose(rotation, translation, MODULUS)

    assert not torch.equal(rotation_then_translation, translation_then_rotation)
    assert torch.equal(rotation_then_translation, torch.tensor([1, 1, 0]))
    assert torch.equal(translation_then_rotation, torch.tensor([1, 0, 1]))


def test_parallel_prefix_matches_world_link_serial_prefix_bit_for_bit() -> None:
    links = _random_poses(7, 37, seed=5)
    serial = serial_prefix(links, MODULUS)
    parallel = parallel_prefix(links, MODULUS)

    assert torch.equal(parallel, serial)
    manual_final = identity((7,))
    for step in range(links.shape[-2]):
        manual_final = compose(links[:, step], manual_final, MODULUS)
    assert torch.equal(parallel[:, -1], manual_final)


def test_dynamic_gauge_covariance_telescopes_exactly() -> None:
    links = _random_poses(5, 29, seed=6)
    gauges = _random_poses(5, 30, seed=7)
    transformed_links = compose(
        compose(gauges[:, 1:], links, MODULUS),
        inverse(gauges[:, :-1], MODULUS),
        MODULUS,
    )

    prefixes = parallel_prefix(links, MODULUS)
    transformed_prefixes = parallel_prefix(transformed_links, MODULUS)
    expected = compose(
        compose(gauges[:, 1:], prefixes, MODULUS),
        inverse(gauges[:, :1], MODULUS).expand_as(prefixes),
        MODULUS,
    )

    assert torch.equal(transformed_prefixes, expected)


def test_image_action_is_an_exact_group_action() -> None:
    image = torch.arange(MODULUS * MODULUS).reshape(MODULUS, MODULUS)
    left = _random_poses(13, seed=8)
    right = _random_poses(13, seed=9)

    composed_action = act_image(compose(left, right, MODULUS), image, MODULUS)
    successive_action = act_image(left, act_image(right, image, MODULUS), MODULUS)

    assert torch.equal(composed_action, successive_action)


def test_image_action_moves_a_pixel_like_the_coordinate_action() -> None:
    source_point = torch.tensor([3, 8])
    pose = torch.tensor([1, 4, 2])
    image = torch.zeros(MODULUS, MODULUS, dtype=torch.int64)
    image[source_point[1], source_point[0]] = 1

    transformed = act_image(pose, image, MODULUS)
    destination = act(pose, source_point, MODULUS)

    assert transformed.sum().item() == 1
    assert transformed[destination[1], destination[0]].item() == 1
