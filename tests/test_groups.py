from __future__ import annotations

import math

import torch

from lie_scan.groups import (
    act,
    compose,
    from_angle_translation,
    identity,
    inverse,
    se2_exp,
    se2_log,
)


def test_identity_and_inverse_round_trip() -> None:
    pose = from_angle_translation(
        torch.tensor([0.7, -1.2], dtype=torch.float64),
        torch.tensor([[1.3, -0.2], [-0.4, 2.0]], dtype=torch.float64),
    )
    expected = identity((2,), dtype=torch.float64)
    torch.testing.assert_close(compose(pose, inverse(pose)), expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(compose(inverse(pose), pose), expected, atol=1e-12, rtol=1e-12)


def test_se2_exponential_logarithm_round_trip() -> None:
    twists = torch.tensor(
        [[0.0, 0.2, -0.4], [0.9, 1.2, -0.3], [-2.2, 0.4, 0.7]],
        dtype=torch.float64,
    )
    recovered = se2_log(se2_exp(twists))
    torch.testing.assert_close(recovered, twists, atol=2e-11, rtol=2e-11)


def test_rotation_and_translation_do_not_commute() -> None:
    rotation = from_angle_translation(
        torch.tensor(math.pi / 2, dtype=torch.float64),
        torch.zeros(2, dtype=torch.float64),
    )
    translation = from_angle_translation(
        torch.tensor(0.0, dtype=torch.float64),
        torch.tensor([1.0, 0.0], dtype=torch.float64),
    )
    point = torch.tensor([0.0, 0.0], dtype=torch.float64)
    rt = act(compose(rotation, translation), point)
    tr = act(compose(translation, rotation), point)
    assert not torch.allclose(rt, tr)
    torch.testing.assert_close(
        rt, torch.tensor([0.0, 1.0], dtype=torch.float64), atol=1e-12, rtol=0
    )
    torch.testing.assert_close(
        tr, torch.tensor([1.0, 0.0], dtype=torch.float64), atol=1e-12, rtol=0
    )
