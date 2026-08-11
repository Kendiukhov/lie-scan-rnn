"""Numerical, equivariance, and rasterization audits for the claimed guarantees."""

from __future__ import annotations

import math

import torch

from lie_scan.finite_group import (
    act_image as finite_act_image,
)
from lie_scan.finite_group import (
    compose as finite_compose,
)
from lie_scan.finite_group import (
    inverse as finite_inverse,
)
from lie_scan.finite_group import (
    parallel_prefix as finite_parallel_prefix,
)
from lie_scan.finite_group import (
    serial_prefix as finite_serial_prefix,
)
from lie_scan.groups import compose, from_angle_translation, inverse
from lie_scan.metrics import normalized_equivariance_residual, translation_error
from lie_scan.scan import parallel_prefix, serial_prefix
from lie_scan.vision import act_image


def random_links(
    batch_size: int,
    length: int,
    *,
    seed: int,
    dtype: torch.dtype,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Generate reproducible mixed ``SE(2)`` links for audit-only stress tests."""

    generator = torch.Generator(device="cpu").manual_seed(seed)
    angles = 0.35 * torch.randn(batch_size, length, generator=generator, dtype=dtype)
    translations = 0.25 * torch.randn(
        batch_size,
        length,
        2,
        generator=generator,
        dtype=dtype,
    )
    return from_angle_translation(angles, translations).to(device)


def run_numerical_audit(
    *,
    seed: int = 11,
    batch_size: int = 8,
    length: int = 1_024,
) -> dict[str, float | int | bool]:
    """Measure scan consistency, dynamic gauge covariance, and exact finite controls."""

    report: dict[str, float | int | bool] = {
        "seed": seed,
        "batch_size": batch_size,
        "length": length,
    }
    for dtype, label in ((torch.float32, "float32"), (torch.float64, "float64")):
        links = random_links(batch_size, length, seed=seed, dtype=dtype)
        serial = serial_prefix(links)
        parallel = parallel_prefix(links)
        report[f"scan_loop_max_abs_{label}"] = float((parallel - serial).abs().max())
        report[f"scan_loop_final_translation_{label}"] = float(
            translation_error(parallel[:, -1], serial[:, -1]).max()
        )

    links64 = random_links(batch_size, length, seed=seed, dtype=torch.float64)
    gauges = random_links(batch_size, length + 1, seed=seed + 1, dtype=torch.float64)
    transformed_links = compose(
        compose(gauges[:, 1:], links64),
        inverse(gauges[:, :-1]),
    )
    prefixes = parallel_prefix(links64)
    transformed_prefixes = parallel_prefix(transformed_links)
    expected = compose(
        compose(gauges[:, 1:], prefixes),
        inverse(gauges[:, :1]).expand_as(prefixes),
    )
    report["dynamic_gauge_max_abs_float64"] = float((transformed_prefixes - expected).abs().max())

    gradient_length = min(length, 128)
    serial_links = random_links(
        min(batch_size, 4),
        gradient_length,
        seed=seed + 2,
        dtype=torch.float64,
    ).requires_grad_(True)
    parallel_links = serial_links.detach().clone().requires_grad_(True)
    serial_prefix(serial_links).square().mean().backward()
    parallel_prefix(parallel_links).square().mean().backward()
    report["scan_loop_gradient_max_abs_float64"] = float(
        (serial_links.grad - parallel_links.grad).abs().max()
    )

    finite_links = _random_finite_links(batch_size, length, modulus=31, seed=seed)
    report["finite_scan_loop_exact"] = bool(
        torch.equal(
            finite_parallel_prefix(finite_links, 31),
            finite_serial_prefix(finite_links, 31),
        )
    )
    finite_gauges = _random_finite_links(batch_size, length + 1, modulus=31, seed=seed + 3)
    finite_transformed = finite_compose(
        finite_compose(finite_gauges[:, 1:], finite_links, 31),
        finite_inverse(finite_gauges[:, :-1], 31),
        31,
    )
    finite_prefixes = finite_parallel_prefix(finite_links, 31)
    finite_expected = finite_compose(
        finite_compose(finite_gauges[:, 1:], finite_prefixes, 31),
        finite_inverse(finite_gauges[:, :1], 31).expand_as(finite_prefixes),
        31,
    )
    report["finite_dynamic_gauge_exact"] = bool(
        torch.equal(finite_parallel_prefix(finite_transformed, 31), finite_expected)
    )
    finite_image = torch.arange(31 * 31, dtype=torch.int64).reshape(31, 31)
    finite_left = finite_links[:, 0]
    finite_right = finite_links[:, 1]
    finite_direct = finite_act_image(
        finite_compose(finite_left, finite_right, 31),
        finite_image,
        31,
    )
    finite_successive = finite_act_image(
        finite_left,
        finite_act_image(finite_right, finite_image, 31),
        31,
    )
    report["finite_image_action_exact"] = bool(torch.equal(finite_direct, finite_successive))
    return report


def rasterization_composition_audit(
    *,
    image_size: int = 64,
    batch_size: int = 128,
    seed: int = 11,
) -> dict[str, float | int]:
    """Measure the representation defect caused solely by bilinear raster resampling."""

    images = torch.zeros(batch_size, 1, image_size, image_size)
    images[:, :, image_size // 3 : image_size // 2, image_size // 4] = 1.0
    images[:, :, image_size // 2, image_size // 4 : image_size // 2] = 0.7
    first = random_links(batch_size, 1, seed=seed + 1, dtype=torch.float32)[:, 0]
    second = random_links(batch_size, 1, seed=seed + 2, dtype=torch.float32)[:, 0]
    # Keep the audit well inside the canvas while retaining non-grid-aligned rotations.
    first = first.clone()
    second = second.clone()
    first[:, 2:] *= 0.25
    second[:, 2:] *= 0.25
    direct = act_image(compose(second, first), images)
    successive = act_image(second, act_image(first, images))
    residuals = normalized_equivariance_residual(
        successive,
        direct,
        feature_dims=(-3, -2, -1),
    )
    quantiles = torch.quantile(residuals, torch.tensor([0.5, 0.95]))
    return {
        "seed": seed,
        "batch_size": batch_size,
        "image_size": image_size,
        "relative_residual_mean": float(residuals.mean()),
        "relative_residual_median": float(quantiles[0]),
        "relative_residual_p95": float(quantiles[1]),
        "relative_residual_max": float(residuals.max()),
        "absolute_mse_mean": float((successive - direct).square().mean()),
        "absolute_mae_mean": float((successive - direct).abs().mean()),
    }


def order_swap_gap(angle_degrees: float = 90.0, distance: float = 1.0) -> float:
    """Return the endpoint gap between ``RT`` and ``TR`` for a fixed primitive pair."""

    angle = torch.tensor(math.radians(angle_degrees), dtype=torch.float64)
    rotation = from_angle_translation(angle, torch.zeros(2, dtype=torch.float64))
    translation = from_angle_translation(
        torch.tensor(0.0, dtype=torch.float64),
        torch.tensor([distance, 0.0], dtype=torch.float64),
    )
    first_order = compose(translation, rotation)
    second_order = compose(rotation, translation)
    return float(translation_error(first_order, second_order))


def _random_finite_links(
    batch_size: int,
    length: int,
    *,
    modulus: int,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    rotations = torch.randint(0, 4, (batch_size, length, 1), generator=generator)
    translations = torch.randint(
        0,
        modulus,
        (batch_size, length, 2),
        generator=generator,
    )
    return torch.cat((rotations, translations), dim=-1)
