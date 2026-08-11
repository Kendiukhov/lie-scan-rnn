from __future__ import annotations

import math

import pytest

from lie_scan.audits import order_swap_gap, rasterization_composition_audit, run_numerical_audit


def test_numerical_audit_reaches_expected_exact_and_float_floors() -> None:
    report = run_numerical_audit(batch_size=2, length=31)
    assert report["finite_scan_loop_exact"] is True
    assert report["finite_dynamic_gauge_exact"] is True
    assert report["finite_image_action_exact"] is True
    assert report["scan_loop_max_abs_float64"] < 1e-11
    assert report["dynamic_gauge_max_abs_float64"] < 1e-10
    assert report["scan_loop_gradient_max_abs_float64"] < 1e-10


def test_order_swap_gap_matches_closed_form() -> None:
    assert order_swap_gap(90.0, 2.0) == pytest.approx(2.0 * math.sqrt(2.0))


def test_rasterization_audit_is_finite_and_nonzero() -> None:
    report = rasterization_composition_audit(image_size=24, batch_size=4)
    assert 0.0 < report["relative_residual_mean"] < 2.0
    assert report["absolute_mse_mean"] > 0.0
    assert report["absolute_mae_mean"] > 0.0
