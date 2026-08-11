"""Regression tests for the vision experiment orchestration layer."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pandas as pd

from lie_scan.vision_experiment import tag_evaluation_records


def _runner_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_vision.py"
    specification = importlib.util.spec_from_file_location("run_vision_for_test", path)
    if specification is None or specification.loader is None:
        raise RuntimeError("could not load vision runner")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_visual_condition_names_describe_paths_not_false_ood_splits() -> None:
    runner = _runner_module()
    assert tuple(condition[0] for condition in runner.PERMUTATION_CONDITIONS) == (
        "in_support",
        "odd_order_path",
        "interior_magnitude",
        "odd_interior_path",
        "magnitude_extrapolation",
        "odd_magnitude_extrapolation",
    )


def test_tag_evaluation_records_separates_encoder_and_sampling_seeds() -> None:
    records = pd.DataFrame({"seed": [11_000_039, 11_000_039], "method": ["lie_scan", "bch2"]})

    tagged = tag_evaluation_records(
        records,
        encoder_seed=11,
        evaluation_condition="odd_magnitude_extrapolation",
        sample_seed=11_000_039,
    )

    assert tagged["seed"].tolist() == [11, 11]
    assert tagged["sample_seed"].tolist() == [11_000_039, 11_000_039]
    assert tagged["evaluation_condition"].tolist() == [
        "odd_magnitude_extrapolation",
        "odd_magnitude_extrapolation",
    ]
    assert records.columns.tolist() == ["seed", "method"]
