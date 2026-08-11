from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest


def _analysis_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "analyze_results.py"
    specification = importlib.util.spec_from_file_location("analyze_results_for_test", path)
    if specification is None or specification.loader is None:
        raise RuntimeError("could not load analysis module")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_endpoint_landmark_sensitivity_has_closed_form() -> None:
    analysis = _analysis_module()
    records = pd.DataFrame(
        {
            "final_translation_error": [3.0, 0.0],
            "final_rotation_error_rad": [np.pi, 0.0],
        }
    )
    values = analysis.endpoint_landmark_rmse(records, radius=2.0)
    np.testing.assert_allclose(values, [5.0, 0.0], atol=1e-12)
    with pytest.raises(ValueError, match="positive"):
        analysis.endpoint_landmark_rmse(records, radius=0.0)


def test_primary_effects_rejects_same_size_but_different_sequence_ids() -> None:
    analysis = _analysis_module()
    records = pd.DataFrame(
        {
            "seed": [11, 11, 11, 11],
            "method": ["lie_scan", "lie_scan", "baseline", "baseline"],
            "sequence_id": [0, 1, 1, 2],
            "metric": [0.0, 0.1, 1.0, 1.1],
        }
    )
    with pytest.raises(ValueError, match="sequence-ID mismatch"):
        analysis.primary_effects(
            records,
            reference="lie_scan",
            baselines=("baseline",),
            metric="metric",
            n_resamples=20,
            confidence_level=0.95,
            seed=1,
        )


def test_analysis_cli_requires_exactly_one_visual_outcome() -> None:
    analysis = _analysis_module()
    common = ["--synthetic", "synthetic", "--output", "analysis"]

    vision = analysis.parse_arguments([*common, "--vision", "vision"])
    assert vision.vision == Path("vision")
    assert vision.calibration_no_go is None

    no_go = analysis.parse_arguments([*common, "--calibration-no-go", "calibration"])
    assert no_go.vision is None
    assert no_go.calibration_no_go == Path("calibration")

    with pytest.raises(SystemExit):
        analysis.parse_arguments(
            [
                *common,
                "--vision",
                "vision",
                "--calibration-no-go",
                "calibration",
            ]
        )


def test_synthetic_radius_summary_does_not_require_vision_rows() -> None:
    analysis = _analysis_module()
    records = pd.DataFrame(
        {
            "condition": ["joint", "joint"],
            "sequence_length": [24, 24],
            "method": ["lie_scan", "lie_scan"],
            "seed": [11, 23],
            "final_translation_error": [0.2, 0.4],
            "final_rotation_error_rad": [0.0, 0.0],
        }
    )

    summary = analysis.synthetic_landmark_radius_summary(records)

    assert set(summary["landmark_radius"]) == set(analysis.LANDMARK_RADII)
    assert set(summary["dataset"]) == {"synthetic"}
    radius_one = summary.loc[summary["landmark_radius"] == 1.0].iloc[0]
    assert radius_one["final_landmark_rmse_mean"] == pytest.approx(0.3)
