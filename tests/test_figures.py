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


def test_architecture_figure_distinguishes_prefix_from_absolute_pose() -> None:
    figures = _figures_module()
    figure = figures.architecture_figure()

    try:
        all_text = " ".join(text.get_text() for axis in figure.axes for text in axis.texts)
        assert "$P_t=a_t\\cdots a_1$" in all_text
        assert "$p_t=P_t p_0$" in all_text
        assert figure.get_size_inches()[0] <= 7.25
    finally:
        figures.plt.close(figure)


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


def test_adjacent_swap_supplement_shows_both_regimes_and_all_lengths() -> None:
    figures = _figures_module()
    rows = []
    for regime in ("train", "extrapolation"):
        for length in (6, 12, 24):
            for method, scale in (("lie_scan", 1e-7), ("bch2", 1e-2)):
                rows.append(
                    {
                        "velocity_regime": regime,
                        "sequence_length": length,
                        "method": method,
                        "pair_gap_abs_error_mean": scale * length,
                        "pair_gap_abs_error_seed_std": 0.1 * scale * length,
                    }
                )

    figure = figures.synthetic_adjacent_all_conditions_figure(
        {"synthetic_adjacent": pd.DataFrame(rows)}
    )

    try:
        assert len(figure.axes) == 2
        assert [axis.get_title() for axis in figure.axes] == [
            "Training magnitudes",
            "Extrapolated magnitudes",
        ]
        for axis in figure.axes:
            assert [int(tick) for tick in axis.get_xticks()] == [6, 12, 24]
            assert len(axis.lines) == 2
        assert "per six-step word" in " ".join(text.get_text() for text in figure.texts)
        assert r"|\hat g-g|" in figure.axes[0].get_ylabel()
    finally:
        figures.plt.close(figure)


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
    figure = figures.encoder_covariance_figure({"encoder_covariance": pd.DataFrame(rows)})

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
    figure = figures.vision_all_conditions_figure({"vision_summary": pd.DataFrame(rows)})

    try:
        assert len(figure.axes) == 9
    finally:
        figures.plt.close(figure)


def test_figure_cli_requires_exactly_one_visual_outcome() -> None:
    figures = _figures_module()
    common = [
        "--synthetic-run",
        "synthetic",
        "--analysis",
        "analysis",
        "--benchmark",
        "benchmark",
        "--audit",
        "audit",
        "--output",
        "figures",
    ]

    no_go = figures.parse_arguments([*common, "--calibration-no-go", "calibration"])
    assert no_go.vision_run is None
    assert no_go.calibration_no_go == Path("calibration")
    assert figures.figure_stems(no_go) == (
        "architecture",
        "synthetic_results",
        "synthetic_all_conditions",
        "synthetic_adjacent_all_conditions",
        "calibration_no_go",
        "numerical_parallelism",
    )

    with pytest.raises(SystemExit):
        figures.parse_arguments(
            [
                *common,
                "--vision-run",
                "vision",
                "--calibration-no-go",
                "calibration",
            ]
        )


def test_calibration_no_go_figure_discloses_failure_and_test_stop() -> None:
    figures = _figures_module()
    history = pd.DataFrame(
        {
            "epoch": [1, 2, 3, 4],
            "train_loss": [0.4, 0.2, 0.12, 0.11],
            "validation_loss": [0.5, 0.25, 0.10, 0.12],
        }
    )
    metrics = {
        "reported_best_epoch": 3,
        "rotation_central_main_normalized_mse": 0.01,
        "rotation_edge_main_normalized_mse": 0.009,
        "translation_central_main_normalized_mse": 0.01,
        "translation_edge_main_normalized_mse": 0.034,
        "rotation_edge_to_central_main_mse_ratio": 0.9,
        "translation_edge_to_central_main_mse_ratio": 3.4,
        "rotation_main_normalized_mse": 0.008,
        "translation_main_normalized_mse": 0.014,
        "identity_rotation_normalized_mse": 0.5,
        "identity_translation_normalized_mse": 0.5,
    }
    summary = {
        "decision": "no_go",
        "seed": 904,
        "total_gates": 22,
        "passed_gates": 21,
        "failed_gates": ["translation_edge_position_degradation"],
        "official_test_loaded": False,
        "visual_sequence_evaluation": "not_run_by_prespecified_stopping_rule",
        "metrics": metrics,
    }

    figure = figures.calibration_no_go_figure(
        {"calibration_history": history, "calibration_summary": summary}
    )

    try:
        assert len(figure.axes) == 5
        all_text = " ".join(text.get_text() for axis in figure.axes for text in axis.texts)
        assert "21 / 22" in all_text
        assert "official test not loaded" in all_text
        assert "gate-bypassing smoke" in all_text
        assert "No official-test endpoint was produced" not in all_text
        assert any(line.get_ydata()[0] == pytest.approx(2.0) for line in figure.axes[3].lines)
    finally:
        figures.plt.close(figure)
