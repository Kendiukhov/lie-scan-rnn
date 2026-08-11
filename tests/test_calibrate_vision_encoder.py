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
    ImagePartition,
    MNISTTrainValidation,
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


def _small_partitions() -> MNISTTrainValidation:
    train_images = torch.arange(6 * 7 * 7, dtype=torch.float32).reshape(6, 1, 7, 7) / 255.0
    validation_images = torch.arange(4 * 7 * 7, dtype=torch.float32).reshape(4, 1, 7, 7) / 255.0
    return MNISTTrainValidation(
        train=ImagePartition(
            images=train_images,
            labels=torch.tensor([0, 1, 2, 3, 4, 5]),
            base_indices=torch.tensor([8, 3, 11, 4, 9, 1]),
            official_partition="train",
        ),
        validation=ImagePartition(
            images=validation_images,
            labels=torch.tensor([6, 7, 8, 9]),
            base_indices=torch.tensor([13, 2, 15, 7]),
            official_partition="train",
        ),
    )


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
    for primitive in ("rotation", "translation"):
        assert metrics[f"{primitive}_central_example_count"] == 200
        assert metrics[f"{primitive}_edge_example_count"] == 200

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


def test_position_gates_reject_primitive_specific_edge_failure() -> None:
    calibration = _calibration_module()
    diagnostics = _passing_diagnostics()
    is_rotation = diagnostics["primitive"].eq("rotation")
    is_edge = diagnostics["initial_radius"].ge(0.45)
    diagnostics["identity_main_normalized_squared_error"] = 0.50
    diagnostics.loc[is_rotation & ~is_edge, "main_normalized_squared_error"] = 0.20
    diagnostics.loc[is_rotation & is_edge, "main_normalized_squared_error"] = 0.55
    diagnostics.loc[~is_rotation & ~is_edge, "main_normalized_squared_error"] = 0.20
    diagnostics.loc[~is_rotation & is_edge, "main_normalized_squared_error"] = 0.05
    history = pd.DataFrame(
        {
            "epoch": [1, 2, 3],
            "train_loss": [0.5, 0.2, 0.25],
            "validation_loss": [0.6, 0.25, 0.3],
        }
    )

    metrics = calibration.summarize_calibration(
        history,
        diagnostics,
        reported_best_epoch=2,
        reported_best_validation_loss=0.25,
        max_epochs=40,
    )
    report = calibration.evaluate_calibration_gates(metrics)

    assert metrics["rotation_edge_main_normalized_mse"] == pytest.approx(0.55)
    assert metrics["rotation_edge_identity_main_normalized_mse"] == pytest.approx(0.50)
    assert report["decision"] == "no_go"
    assert report["gates"]["rotation_edge_position_beats_identity"]["passed"] is False


def test_diagnostics_map_local_positions_to_official_validation_indices() -> None:
    calibration = _calibration_module()
    validation_images = torch.rand(8, 1, 9, 9)
    official_indices = torch.tensor([101, 207, 305, 411, 509, 603, 701, 809])

    diagnostics = calibration.collect_primitive_diagnostics(
        PairTransitionEncoder(),
        validation_images,
        validation_base_indices=official_indices,
        seed=903,
        device="cpu",
        pairs_per_primitive=4,
        batch_size=2,
        canvas_size=17,
        rotation_range=(0.08, 0.12),
        translation_range=(0.03, 0.05),
        initial_translation_range=(-0.1, 0.1),
        rotation_scale=0.12,
        translation_scale=0.05,
    )

    local_positions = torch.as_tensor(diagnostics["validation_index"].to_numpy())
    expected_official = official_indices.index_select(0, local_positions)
    assert diagnostics["official_validation_index"].tolist() == expected_official.tolist()


def test_dataset_manifest_and_split_table_bind_indices_labels_and_pixels() -> None:
    calibration = _calibration_module()
    partitions = _small_partitions()

    manifest = calibration._dataset_manifest(partitions)
    split_indices = calibration._split_index_table(partitions)
    mutated = _small_partitions()
    mutated.train.images[0, 0, 0, 0] += 1.0
    mutated_manifest = calibration._dataset_manifest(mutated)

    assert manifest["train_images_sha256"] != mutated_manifest["train_images_sha256"]
    assert manifest["validation_images_sha256"] == mutated_manifest["validation_images_sha256"]
    assert set(split_indices["subset"]) == {"train", "validation"}
    assert set(split_indices.query("subset == 'validation'")["official_index"]) == {13, 2, 15, 7}
    assert len(split_indices) == 10


def test_protected_dirty_paths_fail_while_artifact_changes_are_allowed() -> None:
    calibration = _calibration_module()

    calibration.validate_clean_calibration_environment(
        {
            "git_status_porcelain": (
                "?? artifacts/runs/calibration/\n M paper/main.tex\n?? paper/build/main.pdf"
            )
        }
    )
    for dirty_entry in (
        " M configs/pilot.yaml",
        " M scripts/calibrate_vision_encoder.py",
        " M src/lie_scan/vision.py",
        "?? tests/test_untracked.py",
        " M pyproject.toml",
    ):
        with pytest.raises(ValueError, match="uncommitted calibration inputs"):
            calibration.validate_clean_calibration_environment(
                {"git_status_porcelain": (f"?? artifacts/runs/calibration/\n{dirty_entry}")}
            )
    with pytest.raises(ValueError, match="uncommitted calibration inputs"):
        calibration.validate_clean_calibration_environment(
            {"git_status_porcelain": "R  src/old.py -> src/new.py"}
        )


def test_main_rejects_dirty_inputs_before_loading_mnist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calibration = _calibration_module()
    config_path = tmp_path / "pilot.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "device": "cpu",
                "dtype": "float32",
                "seeds": [11, 29],
                "mnist": calibration.FROZEN_MNIST_TRAINING_CONFIG,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        calibration,
        "environment_manifest",
        lambda **_kwargs: {"git_status_porcelain": " M src/lie_scan/vision.py"},
    )

    def fail_if_loaded(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("MNIST must not load when calibration inputs are dirty")

    monkeypatch.setattr(calibration, "load_mnist_train_validation", fail_if_loaded)

    with pytest.raises(ValueError, match="uncommitted calibration inputs"):
        calibration.main(
            [
                "--output",
                str(tmp_path / "calibration"),
                "--config",
                str(config_path),
                "--device",
                "cpu",
            ]
        )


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
    split_indices = pd.DataFrame(
        {
            "subset": ["train", "validation"],
            "official_partition": ["train", "train"],
            "official_index": [1, 2],
            "digit_label": [3, 4],
        }
    )

    calibration.write_completed_artifact(
        output,
        resolved_config={"runtime": {"seed": 903}},
        environment={"git_revision": "deadbeef"},
        dataset_manifest={"official_partition_loaded": "train"},
        split_indices=split_indices,
        fitted=fitted,
        diagnostics=diagnostics,
        metrics=metrics,
        gate_report=gate_report,
    )

    required = (
        "resolved_config.json",
        "environment.json",
        "dataset_manifest.json",
        "mnist_split_indices.csv.gz",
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
            split_indices=split_indices,
            fitted=fitted,
            diagnostics=diagnostics,
            metrics=metrics,
            gate_report=gate_report,
        )
