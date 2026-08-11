from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from lie_scan.provenance import validate_complete_artifact
from lie_scan.vision import PairTransitionEncoder
from lie_scan.vision_experiment import (
    EncoderTrainingResult,
    load_mnist_train_validation,
)


def _calibration_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_vision_encoder.py"
    specification = importlib.util.spec_from_file_location(
        "calibrate_vision_encoder_for_test",
        path,
    )
    if specification is None or specification.loader is None:
        raise RuntimeError("could not load calibration runner")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _passing_diagnostics(rows_per_primitive: int = 400) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for primitive in ("rotation", "translation"):
        initial_radius = np.concatenate(
            (
                np.full(rows_per_primitive // 2, 0.1),
                np.full(rows_per_primitive - rows_per_primitive // 2, 0.5),
            )
        )
        main_error = np.where(initial_radius <= 0.2, 0.20, 0.30)
        frames.append(
            pd.DataFrame(
                {
                    "primitive": primitive,
                    "initial_radius": initial_radius,
                    "main_normalized_squared_error": main_error,
                    "cross_talk_normalized_squared_error": 0.05,
                    "identity_main_normalized_squared_error": 1.0,
                    "direction_score": 0.9 if primitive == "rotation" else 0.6,
                    "minimum_retained_mass": 0.99,
                    "saturated": False,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_train_validation_loader_never_instantiates_official_test_partition() -> None:
    calls: list[bool] = []
    labels = torch.tensor([0] * 12 + [1] * 8 + [2] * 20)

    class TrainOnlyMNIST:
        def __init__(self, *, root: str, train: bool, download: bool) -> None:
            del root, download
            calls.append(train)
            if not train:
                raise AssertionError("official test partition must not be instantiated")
            self.data = torch.arange(40 * 7 * 7, dtype=torch.int64).reshape(40, 7, 7) % 256
            self.targets = labels

    partitions = load_mnist_train_validation(
        "/unused",
        split_seed=17,
        train_size=30,
        validation_size=10,
        download=False,
        dataset_factory=TrainOnlyMNIST,
    )

    assert calls == [True]
    assert len(partitions.train) == 30
    assert len(partitions.validation) == 10
    assert partitions.train.official_partition == "train"
    assert partitions.validation.official_partition == "train"
    assert set(partitions.train.base_indices.tolist()).isdisjoint(
        partitions.validation.base_indices.tolist()
    )


def test_frozen_configuration_rejects_drift() -> None:
    calibration = _calibration_module()
    repository = Path(__file__).resolve().parents[1]
    source = yaml.safe_load((repository / "configs" / "pilot.yaml").read_text(encoding="utf-8"))

    resolved = calibration.resolve_calibration_config(
        source,
        seed=903,
        device="cpu",
        diagnostic_pairs_per_primitive=2_048,
    )

    assert resolved["runtime"]["seed"] == 903
    assert resolved["runtime"]["diagnostic_pairs_per_primitive"] == 2_048
    assert resolved["runtime"]["train_pairs_per_epoch"] == 30_000
    drifted = yaml.safe_load(yaml.safe_dump(source))
    drifted["mnist"]["max_epochs"] = 41
    with pytest.raises(ValueError, match="frozen MNIST calibration configuration"):
        calibration.resolve_calibration_config(
            drifted,
            seed=903,
            device="cpu",
            diagnostic_pairs_per_primitive=2_048,
        )
    with pytest.raises(ValueError, match="seed 903"):
        calibration.resolve_calibration_config(
            source,
            seed=11,
            device="cpu",
            diagnostic_pairs_per_primitive=2_048,
        )


def test_prespecified_calibration_gates_pass_and_fail_closed() -> None:
    calibration = _calibration_module()
    history = pd.DataFrame(
        {
            "epoch": [1, 2, 3],
            "train_loss": [0.5, 0.2, 0.25],
            "validation_loss": [0.6, 0.25, 0.3],
            "validation_rotation_error_rad": [0.1, 0.05, 0.06],
            "validation_translation_error": [0.04, 0.02, 0.025],
        }
    )
    diagnostics = _passing_diagnostics()

    metrics = calibration.summarize_calibration(
        history,
        diagnostics,
        reported_best_epoch=2,
        reported_best_validation_loss=0.25,
        max_epochs=40,
    )
    report = calibration.evaluate_calibration_gates(metrics)

    assert report["decision"] == "go"
    assert report["passed"] is True
    assert all(gate["passed"] for gate in report["gates"].values())
    assert metrics["central_example_count"] == 400
    assert metrics["edge_example_count"] == 400

    nonfinite = diagnostics.copy()
    nonfinite.loc[0, "main_normalized_squared_error"] = np.nan
    failed_metrics = calibration.summarize_calibration(
        history,
        nonfinite,
        reported_best_epoch=2,
        reported_best_validation_loss=0.25,
        max_epochs=40,
    )
    failed_report = calibration.evaluate_calibration_gates(failed_metrics)
    assert failed_report["decision"] == "no_go"
    assert failed_report["gates"]["finite_values"]["passed"] is False


def test_completed_artifact_is_hashed_last_and_refuses_overwrite(tmp_path: Path) -> None:
    calibration = _calibration_module()
    encoder = PairTransitionEncoder()
    history = pd.DataFrame(
        {
            "epoch": [1],
            "train_loss": [0.2],
            "validation_loss": [0.25],
            "validation_rotation_error_rad": [0.05],
            "validation_translation_error": [0.02],
        }
    )
    fitted = EncoderTrainingResult(
        encoder=encoder,
        history=history,
        best_epoch=1,
        best_validation_loss=0.25,
    )
    diagnostics = _passing_diagnostics()
    metrics = calibration.summarize_calibration(
        history,
        diagnostics,
        reported_best_epoch=1,
        reported_best_validation_loss=0.25,
        max_epochs=40,
    )
    gate_report = calibration.evaluate_calibration_gates(metrics)
    output = tmp_path / "calibration"

    calibration.write_completed_artifact(
        output,
        resolved_config={"runtime": {"seed": 903}},
        environment={"git_revision": "deadbeef"},
        dataset_manifest={"official_partition_loaded": "train"},
        fitted=fitted,
        diagnostics=diagnostics,
        metrics=metrics,
        gate_report=gate_report,
    )

    required = (
        "resolved_config.json",
        "environment.json",
        "dataset_manifest.json",
        "encoder_history.csv",
        "primitive_diagnostics.csv.gz",
        "calibration_metrics.json",
        "gate_report.json",
        "checkpoints/seed-903_encoder.pt",
    )
    complete = validate_complete_artifact(output, required_files=required)
    assert {record["path"] for record in complete["files"]} == set(required)
    assert complete["gate_decision"] == "go"
    assert (output / "COMPLETE.json").stat().st_mtime_ns >= max(
        path.stat().st_mtime_ns
        for path in output.rglob("*")
        if path.is_file() and path.name != "COMPLETE.json"
    )
    assert json.loads((output / "gate_report.json").read_text())["decision"] == "go"

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        calibration.write_completed_artifact(
            output,
            resolved_config={},
            environment={},
            dataset_manifest={},
            fitted=fitted,
            diagnostics=diagnostics,
            metrics=metrics,
            gate_report=gate_report,
        )
