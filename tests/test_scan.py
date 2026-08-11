from __future__ import annotations

import torch

from lie_scan.groups import compose, from_angle_translation, inverse
from lie_scan.scan import factorized_prefix, parallel_prefix, serial_prefix


def _random_links(batch: int, length: int, *, requires_grad: bool = False) -> torch.Tensor:
    generator = torch.Generator().manual_seed(7)
    angles = 0.3 * torch.randn(batch, length, generator=generator, dtype=torch.float64)
    translations = 0.2 * torch.randn(batch, length, 2, generator=generator, dtype=torch.float64)
    links = from_angle_translation(angles, translations)
    return links.requires_grad_(requires_grad)


def test_parallel_prefix_matches_serial_for_noncommuting_links() -> None:
    links = _random_links(batch=5, length=37)
    torch.testing.assert_close(parallel_prefix(links), serial_prefix(links), atol=2e-12, rtol=2e-12)


def test_parallel_prefix_matches_serial_gradients() -> None:
    serial_links = _random_links(batch=2, length=13, requires_grad=True)
    parallel_links = serial_links.detach().clone().requires_grad_(True)
    serial_prefix(serial_links).square().sum().backward()
    parallel_prefix(parallel_links).square().sum().backward()
    torch.testing.assert_close(serial_links.grad, parallel_links.grad, atol=2e-10, rtol=2e-10)


def test_dynamic_gauge_covariance_telescopes() -> None:
    links = _random_links(batch=3, length=19)
    gauges = _random_links(batch=3, length=20)
    transformed_links = compose(
        compose(gauges[:, 1:], links),
        inverse(gauges[:, :-1]),
    )
    prefixes = parallel_prefix(links)
    transformed_prefixes = parallel_prefix(transformed_links)
    expected = compose(
        compose(gauges[:, 1:], prefixes),
        inverse(gauges[:, :1]).expand_as(prefixes),
    )
    torch.testing.assert_close(transformed_prefixes, expected, atol=5e-12, rtol=5e-12)


def test_factorized_flow_baseline_is_order_blind() -> None:
    rotation = from_angle_translation(torch.tensor(0.8), torch.zeros(2))
    translation = from_angle_translation(torch.tensor(0.0), torch.tensor([0.5, -0.1]))
    first = torch.stack((rotation, translation)).unsqueeze(0)
    second = torch.stack((translation, rotation)).unsqueeze(0)
    torch.testing.assert_close(factorized_prefix(first)[:, -1], factorized_prefix(second)[:, -1])
    assert not torch.allclose(serial_prefix(first)[:, -1], serial_prefix(second)[:, -1])
