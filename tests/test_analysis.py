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


def test_primary_effects_use_common_bootstrap_resamples_across_baselines() -> None:
    analysis = _analysis_module()
    reference_values = {
        11: [0.2, 0.5, 0.9, 1.4],
        23: [0.1, 0.8, 1.1, 1.7],
        47: [0.4, 0.6, 1.3, 2.0],
    }
    baseline_values = {
        11: [0.8, 1.0, 1.8, 2.1],
        23: [0.5, 1.6, 1.9, 2.9],
        47: [1.5, 1.2, 2.5, 3.8],
    }
    rows = []
    for seed in reference_values:
        for sequence_id, (reference_value, baseline_value) in enumerate(
            zip(reference_values[seed], baseline_values[seed], strict=True)
        ):
            rows.append(
                {
                    "seed": seed,
                    "method": "lie_scan",
                    "sequence_id": sequence_id,
                    "metric": reference_value,
                }
            )
            for method in ("factorized", "lie_additive"):
                rows.append(
                    {
                        "seed": seed,
                        "method": method,
                        "sequence_id": sequence_id,
                        "metric": baseline_value,
                    }
                )

    first = analysis.primary_effects(
        pd.DataFrame(rows),
        reference="lie_scan",
        baselines=("factorized", "lie_additive"),
        metric="metric",
        n_resamples=2_000,
        confidence_level=0.95,
        seed=17,
    )
    second = analysis.primary_effects(
        pd.DataFrame(rows),
        reference="lie_scan",
        baselines=("factorized", "lie_additive"),
        metric="metric",
        n_resamples=2_000,
        confidence_level=0.95,
        seed=17,
    )

    assert first == second
    assert all(effect["bootstrap_replicates"] == 2_000 for effect in first)
    assert first[0]["reference_minus_baseline"] == first[1]["reference_minus_baseline"]
    assert first[0]["ci_lower"] == first[1]["ci_lower"]
    assert first[0]["ci_upper"] == first[1]["ci_upper"]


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


def test_no_go_provenance_explicitly_discloses_excluded_test_smoke() -> None:
    analysis = _analysis_module()

    provenance = analysis.no_go_visual_evidence_provenance()

    assert provenance["reported_evidence"] == {
        "scope": "reported_calibration_and_final_evidential_visual_runner",
        "official_test_loaded": False,
        "visual_sequence_evaluation": "not_run_by_prespecified_stopping_rule",
    }
    assert provenance["excluded_retained_smoke"] == {
        "relative_path": "artifacts/runs/vision_checkpoint_smoke_v2",
        "included_in_analysis": False,
        "official_test_loaded": True,
        "evidential_status": "non_evidential",
        "protocol_status": "gate_bypassing_smoke",
    }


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
