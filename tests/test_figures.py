from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest


def _figures_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_figures.py"
    specification = importlib.util.spec_from_file_location("make_figures_for_test", path)
    if specification is None or specification.loader is None:
        raise RuntimeError("could not load figure module")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_per_digit_summary_weights_seeds_not_rows() -> None:
    figures = _figures_module()
    records = pd.DataFrame(
        [
            *(
                {
                    "seed": 11,
                    "digit_label": 3,
                    "method": "lie_scan",
                    "final_landmark_rmse": 1.0,
                }
                for _ in range(100)
            ),
            {
                "seed": 23,
                "digit_label": 3,
                "method": "lie_scan",
                "final_landmark_rmse": 3.0,
            },
        ]
    )

    summary = figures.seed_balanced_metric_summary(
        records,
        group_columns=("digit_label", "method"),
        metric="final_landmark_rmse",
    )

    assert summary.loc[0, "metric_mean"] == pytest.approx(2.0)
    assert summary.loc[0, "seed_count"] == 2


def test_visual_condition_labels_describe_paths_and_magnitudes() -> None:
    figures = _figures_module()
    condition = figures.vision_condition_for("odd", "mnist_extrapolation")

    assert condition == "odd_magnitude_extrapolation"
    assert figures.vision_condition_label(condition) == "Odd path, extrapolated magnitudes"


def test_incomplete_supplemental_facets_fail_closed() -> None:
    figures = _figures_module()
    records = pd.DataFrame({"condition": ["even", "odd"]})

    with pytest.raises(ValueError, match="missing"):
        figures.require_exact_values(
            records,
            "condition",
            figures.SYNTHETIC_CONDITIONS,
            "synthetic conditions",
        )


def test_encoder_covariance_figure_contains_three_separate_panels() -> None:
    figures = _figures_module()
    rows = []
    conditions = figures.covariance_condition_order()
    for seed in (11, 23):
        for condition in conditions:
            for tier in figures.VISION_LINK_TIERS:
                pose_error = 1e-14 if tier == "oracle_link" else 0.02
                rows.append(
                    {
                        "seed": seed,
                        "sequence_id": 0,
                        "evaluation_condition": condition,
                        "link_tier": tier,
                        "local_path_landmark_rmse": pose_error,
                        "local_final_landmark_rmse": 1.2 * pose_error,
                        "prefix_path_landmark_rmse": 1.5 * pose_error,
                        "prefix_final_landmark_rmse": 1.8 * pose_error,
                        "raster_path_relative_residual": 0.10,
                        "raster_final_relative_residual": 0.12,
                    }
                )
    figure = figures.encoder_covariance_figure(
        {"encoder_covariance": pd.DataFrame(rows)}
    )

    try:
        assert len(figure.axes) == 3
        assert "Raster-action floor" in figure.axes[2].get_title()
    finally:
        figures.plt.close(figure)


def test_vision_supplement_accepts_tier_specific_method_sets() -> None:
    figures = _figures_module()
    rows = []
    tier_methods = {
        "oracle_link": ("lie_scan", "bch2"),
        "learned_link": ("lie_scan", "bch2", "gru"),
    }
    for condition in figures.VISION_CONDITIONS:
        for tier, methods in tier_methods.items():
            for method_index, method in enumerate(methods):
                rows.append(
                    {
                        "evaluation_condition": condition,
                        "sequence_length": 12,
                        "link_tier": tier,
                        "method": method,
                        "final_landmark_rmse_mean": 0.01 + 0.01 * method_index,
                        "final_landmark_rmse_seed_std": 0.001,
                    }
                )
    figure = figures.vision_all_conditions_figure(
        {"vision_summary": pd.DataFrame(rows)}
    )

    try:
        assert len(figure.axes) == 9
    finally:
        figures.plt.close(figure)
