from __future__ import annotations

import hashlib
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from lie_scan.calibration import GATE_SPECIFICATION, recompute_calibration
from lie_scan.models import GRUPoseIntegrator, IndependentFlowGRU, LearnedPoseComposer
from lie_scan.provenance import integrity_inventory, write_dataframe, write_json
from lie_scan.result_validation import (
    ANALYSIS_NO_GO_REQUIRED_FILES,
    ANALYSIS_REQUIRED_FILES,
    CALIBRATION_FOLLOW_UP_AMENDMENT,
    CALIBRATION_NO_GO_FAILED_GATES,
    CALIBRATION_REQUIRED_FILES,
    COVARIANCE_METRICS,
    SYNTHETIC_REQUIRED_FILES,
    VISION_REQUIRED_FILES,
    _device_matches_runtime,
    _require_nested_close,
    _validate_encoder_covariance,
    _validate_exact_sequence_ids,
    _validate_recorded_git_status,
    _validate_relevant_configs,
    _validate_run_provenance,
    _validate_synthetic_training,
    _validate_vision_checkpoints,
    _vision_methods_for_tier,
    validate_analysis_inputs,
    validate_calibration_artifact,
    validate_no_go_analysis_inputs,
)
from lie_scan.synthetic_experiment import LEARNED_METHODS, TrainingConfig
from lie_scan.vision import PairTransitionEncoder


def test_device_matching_accepts_implicit_accelerator_zero_only() -> None:
    assert _device_matches_runtime("mps:0", "mps")
    assert _device_matches_runtime("cuda:0", "cuda")
    assert _device_matches_runtime("cuda:1", "cuda:1")
    assert _device_matches_runtime("cpu", "cpu")
    assert not _device_matches_runtime("cuda:1", "cuda")
    assert not _device_matches_runtime("cpu", "mps")
    assert not _device_matches_runtime("not-a-device", "mps")


def test_nested_evidence_comparison_allows_csv_roundtrip_but_rejects_drift() -> None:
    _require_nested_close(
        {"metric": 1.2345672, "near_zero": 8.0e-10},
        {"metric": 1.2345670, "near_zero": 0.0},
        "calibration evidence",
    )

    with pytest.raises(ValueError, match="differs from recomputed evidence"):
        _require_nested_close(
            {"metric": 1.2347},
            {"metric": 1.2345},
            "calibration evidence",
        )


def test_encoder_covariance_validation_is_paired_and_oracle_exact() -> None:
    rows: list[dict[str, object]] = []
    for condition_index, (condition, program, velocity, length) in enumerate(
        (
            ("in_support", "even", "mnist_train", 12),
            ("odd_magnitude_extrapolation", "odd", "mnist_extrapolation", 24),
        )
    ):
        for tier in ("oracle_link", "learned_link"):
            for sequence_id in range(2):
                row: dict[str, object] = {
                    "seed": 11,
                    "evaluation_condition": condition,
                    "sequence_length": length,
                    "link_tier": tier,
                    "sequence_id": sequence_id,
                    "sample_seed": 11 * 3_000_017 + condition_index * 30_013 + length,
                    "frame_seed": 11 * 4_000_037 + condition_index * 40_009 + length,
                    "base_index": 10 + sequence_id,
                    "digit_label": sequence_id,
                    "condition": program,
                    "velocity_regime": velocity,
                    "pose_frame": "relative_dynamic_frame",
                    "raster_comparison": "single_rewarp_vs_direct_source_render",
                    "device": "cpu",
                    "pose_dtype": "float64" if tier == "oracle_link" else "float32",
                }
                for metric in COVARIANCE_METRICS:
                    if metric.startswith(("local_", "prefix_")):
                        row[metric] = 1e-14 if tier == "oracle_link" else 0.2
                    else:
                        row[metric] = 0.1 + sequence_id
                rows.append(row)
    covariance = pd.DataFrame(rows)
    conditions = [
        {
            "name": "in_support",
            "program": "even",
            "velocity_regime": "mnist_train",
            "sequence_length": 12,
        },
        {
            "name": "odd_magnitude_extrapolation",
            "program": "odd",
            "velocity_regime": "mnist_extrapolation",
            "sequence_length": 24,
        },
    ]
    covariance_protocol = {
        "test_sequences": 2,
        "conditions": conditions,
        "frame_change_rotation_range_degrees": [-4.0, 4.0],
        "frame_change_translation_range": [-0.02, 0.02],
    }
    runtime = {
        "device": "cpu",
        "encoder_covariance_sequences_per_condition": 2,
        "encoder_covariance_conditions": conditions,
        "encoder_covariance_frame_change_rotation_range_degrees": [-4.0, 4.0],
        "encoder_covariance_frame_change_translation_range": [-0.02, 0.02],
    }

    report = _validate_encoder_covariance(
        covariance,
        seeds=(11,),
        protocol={"encoder_covariance": covariance_protocol},
        runtime=runtime,
    )
    assert report == {"rows": 8, "groups": 4, "paired_units": 4}

    mismatched_raster = covariance.copy()
    mismatched_raster.loc[
        (mismatched_raster["link_tier"] == "learned_link")
        & (mismatched_raster["sequence_id"] == 0),
        "raster_final_mse",
    ] += 1.0
    with pytest.raises(ValueError, match="paired metadata"):
        _validate_encoder_covariance(
            mismatched_raster,
            seeds=(11,),
            protocol={"encoder_covariance": covariance_protocol},
            runtime=runtime,
        )

    inaccurate_oracle = covariance.copy()
    inaccurate_oracle.loc[
        inaccurate_oracle["link_tier"] == "oracle_link", "prefix_final_landmark_rmse"
    ] = 1e-5
    with pytest.raises(ValueError, match="oracle dynamic-frame covariance"):
        _validate_encoder_covariance(
            inaccurate_oracle,
            seeds=(11,),
            protocol={"encoder_covariance": covariance_protocol},
            runtime=runtime,
        )


def test_exact_sequence_ids_reject_shifted_equal_cardinality() -> None:
    records = pd.DataFrame(
        {
            "seed": [11, 11, 11],
            "method": ["scan", "scan", "scan"],
            "sequence_id": [0, 1, 2],
        }
    )
    _validate_exact_sequence_ids(
        records,
        group_columns=("seed", "method"),
        count=3,
    )
    shifted = records.copy()
    shifted["sequence_id"] += 1
    with pytest.raises(ValueError, match="ordered IDs"):
        _validate_exact_sequence_ids(
            shifted,
            group_columns=("seed", "method"),
            count=3,
        )


def test_synthetic_training_validation_checks_selection_and_complete_history(
    tmp_path: Path,
) -> None:
    candidate = {
        "hidden_size": 32,
        "learning_rate": 1e-3,
        "batch_size": 16,
        "max_epochs": 2,
        "patience": 2,
        "weight_decay": 0.0,
        "min_delta": 0.0,
        "gradient_clip_norm": 1.0,
        "num_layers": 1,
        "translation_scale": 1.0,
    }
    metadata_rows = []
    history_rows = []
    selected_configs = []
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint_root.mkdir()
    checkpoint_models = {
        "gru": GRUPoseIntegrator(32),
        "independent_flow_gru": IndependentFlowGRU(32),
        "learned_pose_composer": LearnedPoseComposer(32),
    }
    for model in LEARNED_METHODS:
        torch.save(checkpoint_models[model].state_dict(), checkpoint_root / f"seed-11_{model}.pt")
        metadata_rows.append(
            {
                "seed": 11,
                "model": model,
                "candidate_index": 0,
                **candidate,
                "selected": True,
                "selection_metric": "validation_loss",
                "initial_train_loss": 1.2,
                "initial_validation_loss": 1.0,
                "best_validation_loss": 0.5,
                "restored_train_loss": 0.6,
                "restored_validation_loss": 0.5,
                "best_epoch": 1,
                "epochs_trained": 1,
                "train_validation_unique_overlap": 0,
                "sampling_with_replacement": True,
                "training_magnitude_jitter_fraction": 0.05,
                "support_overlap_policy": "continuous_magnitude_jitter_exact_overlap_negligible",
                "training_unique_sequences": 10,
                "validation_unique_sequences": 4,
            }
        )
        for epoch, loss in ((0, 1.0), (1, 0.5)):
            history_rows.append(
                {
                    "seed": 11,
                    "model": model,
                    "candidate_index": 0,
                    "epoch": epoch,
                    "train_loss": loss + 0.1,
                    "validation_loss": loss,
                    "is_best": True,
                    "selected": True,
                }
            )
        selected_configs.append({"seed": 11, "model": model, **candidate})
    write_dataframe(tmp_path / "training_metadata.csv", pd.DataFrame(metadata_rows))
    write_dataframe(tmp_path / "training_history.csv.gz", pd.DataFrame(history_rows))
    write_json(tmp_path / "selected_configs.json", selected_configs)
    resolved = {
        "source_config": {
            "seeds": [11],
            "synthetic": {
                "training_magnitude_jitter_fraction": 0.05,
                "train_sequences": 10,
                "validation_sequences": 4,
            },
        },
        "runtime": {"candidate_configs": [candidate]},
    }

    report = _validate_synthetic_training(tmp_path, resolved)
    assert report == {
        "candidate_rows": 3,
        "history_rows": 6,
        "selected_rows": 3,
        "checkpoint_files": 3,
    }

    selected_configs[0]["hidden_size"] = 64
    write_json(tmp_path / "selected_configs.json", selected_configs)
    with pytest.raises(ValueError, match="differs from selected training metadata"):
        _validate_synthetic_training(tmp_path, resolved)


def test_vision_checkpoints_require_exact_loadable_encoder_states(tmp_path: Path) -> None:
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint_root.mkdir()
    config = TrainingConfig(hidden_size=8)
    selected = []
    metadata_rows = []
    encoder_history_rows = []
    for seed in (11, 23):
        torch.manual_seed(seed)
        encoder = PairTransitionEncoder()
        torch.save(
            {
                "schema_version": 1,
                "model_type": "PairTransitionEncoder",
                "seed": seed,
                "best_epoch": 2,
                "best_validation_loss": 0.25,
                "history_minimum": {"epoch": 2, "validation_loss": 0.25},
                "epochs_trained": 2,
                "state_dict": encoder.state_dict(),
            },
            checkpoint_root / f"seed-{seed}_encoder.pt",
        )
        encoder_history_rows.extend(
            (
                {"seed": seed, "epoch": 1, "validation_loss": 0.5},
                {"seed": seed, "epoch": 2, "validation_loss": 0.25},
            )
        )
        models = {
            "gru": GRUPoseIntegrator(8),
            "independent_flow_gru": IndependentFlowGRU(8),
            "learned_pose_composer": LearnedPoseComposer(8),
        }
        for candidate_index, (model_name, model) in enumerate(models.items()):
            torch.save(
                {
                    "schema_version": 1,
                    "model_type": type(model).__name__,
                    "model": model_name,
                    "seed": seed,
                    "candidate_index": candidate_index,
                    "selected_config": asdict(config),
                    "best_epoch": 1,
                    "best_validation_loss": 0.125,
                    "state_dict": model.state_dict(),
                },
                checkpoint_root / f"seed-{seed}_{model_name}.pt",
            )
            selected.append(
                {
                    "seed": seed,
                    "model": model_name,
                    **asdict(config),
                }
            )
            metadata_rows.append(
                {
                    "seed": seed,
                    "model": model_name,
                    "candidate_index": candidate_index,
                    "selected": True,
                    "best_epoch": 1,
                    "best_validation_loss": 0.125,
                    **asdict(config),
                }
            )
    write_json(tmp_path / "aggregator_selected_configs.json", selected)
    write_dataframe(tmp_path / "aggregator_training_metadata.csv", pd.DataFrame(metadata_rows))
    write_dataframe(tmp_path / "encoder_history.csv", pd.DataFrame(encoder_history_rows))
    assert _validate_vision_checkpoints(tmp_path, seeds=(11, 23)) == {"checkpoint_files": 8}

    checkpoint_path = checkpoint_root / "seed-23_encoder.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint["best_epoch"] = 1
    torch.save(checkpoint, checkpoint_path)
    with pytest.raises(ValueError, match="history minimum"):
        _validate_vision_checkpoints(tmp_path, seeds=(11, 23))


def test_vision_method_grid_scopes_learned_aggregators_to_learned_links() -> None:
    assert set(_vision_methods_for_tier("oracle_link")) == {
        "lie_scan",
        "serial",
        "factorized",
        "lie_additive",
        "bch2",
    }
    assert set(_vision_methods_for_tier("learned_link")) == {
        "lie_scan",
        "serial",
        "factorized",
        "lie_additive",
        "bch2",
        *LEARNED_METHODS,
    }


def test_calibration_binding_rejects_a_hashed_no_go_artifact(tmp_path: Path) -> None:
    calibration = tmp_path / "calibration"
    (calibration / "checkpoints").mkdir(parents=True)
    json_files = {
        "resolved_config.json": {},
        "environment.json": {},
        "dataset_manifest.json": {},
        "calibration_metrics.json": {},
        "gate_report.json": {
            "decision": "no_go",
            "passed": False,
            "gates": {"primitive_learning": {"passed": False}},
        },
    }
    for filename, contents in json_files.items():
        write_json(calibration / filename, contents)
    (calibration / "encoder_history.csv").write_text("epoch,train_loss\n", encoding="utf-8")
    (calibration / "primitive_diagnostics.csv.gz").write_bytes(b"fixture")
    (calibration / "mnist_split_indices.csv.gz").write_bytes(b"fixture")
    (calibration / "checkpoints" / "seed-904_encoder.pt").write_bytes(b"fixture")
    write_json(
        calibration / "COMPLETE.json",
        {
            "status": "complete",
            "gate_decision": "no_go",
            "files": integrity_inventory([calibration], relative_to=calibration),
        },
    )
    config_path = tmp_path / "repository" / "configs" / "pilot.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("seeds: [11]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="all-gates go"):
        validate_calibration_artifact(calibration, config_path=config_path)


def test_no_go_decision_requires_exact_recomputed_failure_set() -> None:
    from lie_scan.result_validation import _validate_calibration_decision

    gates = {
        "finite_values": {"passed": True},
        "translation_edge_position_degradation": {"passed": False},
    }
    report = {"decision": "no_go", "passed": False, "gates": gates}
    complete = {"gate_decision": "no_go"}

    failed = _validate_calibration_decision(
        complete,
        report,
        expected_decision="no_go",
        expected_failed_gates=CALIBRATION_NO_GO_FAILED_GATES,
    )
    assert failed == CALIBRATION_NO_GO_FAILED_GATES

    self_attested = {
        "decision": "no_go",
        "passed": False,
        "gates": {
            **gates,
            "rotation_direction": {"passed": False},
        },
    }
    with pytest.raises(ValueError, match="failing gates"):
        _validate_calibration_decision(
            complete,
            self_attested,
            expected_decision="no_go",
            expected_failed_gates=CALIBRATION_NO_GO_FAILED_GATES,
        )

    with pytest.raises(ValueError, match="recomputed decision"):
        _validate_calibration_decision(
            complete,
            {"decision": "go", "passed": True, "gates": gates},
            expected_decision="no_go",
            expected_failed_gates=CALIBRATION_NO_GO_FAILED_GATES,
        )


def test_calibration_binding_accepts_exact_revision_and_rejects_code_drift(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    config_path = repository / "configs" / "pilot.yaml"
    mnist = {
        "canvas_size": 64,
        "train_pairs_per_epoch": 30_000,
        "validation_pairs": 5_000,
        "pair_train_rotation_range_degrees": [4.0, 12.0],
        "pair_train_translation_range": [0.03, 0.08],
        "encoder_initial_translation": [-0.45, 0.45],
        "rotation_loss_scale_degrees": 12.0,
        "translation_loss_scale": 0.08,
        "batch_size": 128,
        "max_epochs": 80,
        "patience": 6,
        "learning_rate": 0.001,
    }
    source_config = {"seeds": [11, 23, 47], "dtype": "float32", "mnist": mnist}
    config_path.parent.mkdir(parents=True)
    config_bytes = yaml.safe_dump(source_config, sort_keys=False).encode()
    config_path.write_bytes(config_bytes)
    code_paths = (
        "scripts/calibrate_vision_encoder.py",
        "src/lie_scan/calibration.py",
        "src/lie_scan/groups.py",
        "src/lie_scan/metrics.py",
        "src/lie_scan/vision.py",
        "src/lie_scan/vision_experiment.py",
    )
    for relative_path in code_paths:
        path = repository / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {relative_path}\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    subprocess.run(["git", "add", "configs", "scripts", "src"], cwd=repository, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "calibration implementation",
        ],
        cwd=repository,
        check=True,
    )
    calibration_revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    calibration = repository / "artifacts" / "calibration"
    (calibration / "checkpoints").mkdir(parents=True)
    runtime = {
        "seed": 904,
        "device": "cpu",
        "dtype": "float32",
        "split_seed": 0,
        "train_size": 50_000,
        "validation_size": 10_000,
        "diagnostic_pairs_per_primitive": 2_048,
        "weight_decay": 0.0,
        "min_delta": 0.0,
        **mnist,
    }
    write_json(
        calibration / "resolved_config.json",
        {
            "source_config": source_config,
            "runtime": runtime,
            "gate_specification": GATE_SPECIFICATION,
            "follow_up_amendment": CALIBRATION_FOLLOW_UP_AMENDMENT,
        },
    )
    write_json(
        calibration / "environment.json",
        {
            "git_revision": calibration_revision,
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "config_path": str(config_path),
            "command": ["scripts/calibrate_vision_encoder.py"],
            "git_status_porcelain": "",
        },
    )
    official_indices = np.arange(60_000, dtype=np.int64)
    labels = official_indices % 10
    split_indices = pd.DataFrame(
        {
            "subset": ["train"] * 50_000 + ["validation"] * 10_000,
            "subset_index": [*range(50_000), *range(10_000)],
            "official_partition": "train",
            "official_index": official_indices,
            "digit_label": labels,
        }
    )
    write_dataframe(calibration / "mnist_split_indices.csv.gz", split_indices)
    write_json(
        calibration / "dataset_manifest.json",
        {
            "dataset": "torchvision.datasets.MNIST",
            "official_partitions_instantiated": ["train"],
            "split_seed": 0,
            "train_examples": 50_000,
            "validation_examples": 10_000,
            "train_base_indices_sha256": hashlib.sha256(
                official_indices[:50_000].tobytes()
            ).hexdigest(),
            "validation_base_indices_sha256": hashlib.sha256(
                official_indices[50_000:].tobytes()
            ).hexdigest(),
            "train_labels_sha256": hashlib.sha256(labels[:50_000].tobytes()).hexdigest(),
            "validation_labels_sha256": hashlib.sha256(labels[50_000:].tobytes()).hexdigest(),
            "train_images_sha256": "1" * 64,
            "validation_images_sha256": "2" * 64,
            "train_images_dtype": "torch.float32",
            "validation_images_dtype": "torch.float32",
            "train_images_shape": [50_000, 1, 28, 28],
            "validation_images_shape": [10_000, 1, 28, 28],
        },
    )
    history = pd.DataFrame(
        {
            "epoch": [1, 2, 3, 4, 5],
            "train_loss": [0.5, 0.4, 0.3, 0.2, 0.1],
            "validation_loss": [0.5, 0.4, 0.3, 0.2, 0.1],
        }
    )
    radii = np.concatenate((np.full(300, 0.1), np.full(500, 0.5), np.full(1_248, 0.3)))
    diagnostic_rows = []
    for primitive in ("rotation", "translation"):
        diagnostic_rows.append(
            pd.DataFrame(
                {
                    "primitive": primitive,
                    "initial_radius": radii,
                    "main_normalized_squared_error": 0.01,
                    "cross_talk_normalized_squared_error": 0.01,
                    "identity_main_normalized_squared_error": 0.5,
                    "direction_score": 1.0,
                    "minimum_retained_mass": 1.0,
                    "saturated": False,
                }
            )
        )
    diagnostics = pd.concat(diagnostic_rows, ignore_index=True)
    recomputed = recompute_calibration(
        history,
        diagnostics,
        reported_best_epoch=5,
        reported_best_validation_loss=0.1,
        max_epochs=80,
    )
    write_dataframe(calibration / "encoder_history.csv", history)
    write_dataframe(calibration / "primitive_diagnostics.csv.gz", diagnostics)
    write_json(calibration / "calibration_metrics.json", recomputed["metrics"])
    write_json(calibration / "gate_report.json", recomputed["gate_report"])
    torch.save(
        {
            "model_type": "PairTransitionEncoder",
            "calibration_seed": 904,
            "training_horizon": {"max_epochs": 80, "patience": 6},
            "architecture": {
                "in_channels": 1,
                "max_angle": float(np.pi),
                "max_translation": 0.25,
            },
            "state_dict": PairTransitionEncoder().state_dict(),
            "best_epoch": 5,
            "best_validation_loss": 0.1,
        },
        calibration / "checkpoints" / "seed-904_encoder.pt",
    )
    complete_path = calibration / "COMPLETE.json"

    def write_calibration_complete() -> None:
        complete_path.unlink(missing_ok=True)
        write_json(
            complete_path,
            {
                "status": "complete",
                "gate_decision": "go",
                "calibration_seed": 904,
                "follow_up_amendment": CALIBRATION_FOLLOW_UP_AMENDMENT,
                "checkpoint": {
                    "path": "checkpoints/seed-904_encoder.pt",
                    "best_epoch": 5,
                    "best_validation_loss": 0.1,
                },
                "files": integrity_inventory([calibration], relative_to=calibration),
            },
        )

    write_calibration_complete()
    complete_sha256 = _sha256(complete_path)

    report = validate_calibration_artifact(
        calibration,
        config_path=config_path,
        consumer_revision=calibration_revision,
        expected_complete_sha256=complete_sha256,
    )
    assert report["gate_decision"] == "go"
    assert report["complete_sha256"] == complete_sha256

    self_attested = dict(recomputed["gate_report"])
    self_attested["gates"] = {"finite_values": {"passed": True}}
    write_json(calibration / "gate_report.json", self_attested)
    write_calibration_complete()
    with pytest.raises(ValueError, match="calibration gate report"):
        validate_calibration_artifact(
            calibration,
            config_path=config_path,
            consumer_revision=calibration_revision,
        )
    write_json(calibration / "gate_report.json", recomputed["gate_report"])
    write_calibration_complete()

    changed_code = repository / "src" / "lie_scan" / "vision.py"
    changed_code.write_text("# incompatible consumer\n", encoding="utf-8")
    subprocess.run(["git", "add", "src/lie_scan/vision.py"], cwd=repository, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "drift",
        ],
        cwd=repository,
        check=True,
    )
    changed_revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    with pytest.raises(ValueError, match="incompatible pair-training code"):
        validate_calibration_artifact(
            calibration,
            config_path=config_path,
            consumer_revision=changed_revision,
        )


def test_run_provenance_uses_config_at_recorded_revision(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    config_path = repository / "configs" / "pilot.yaml"
    config_path.parent.mkdir(parents=True)
    original_config = {"schema_version": 1, "project": "test", "seeds": [11]}
    config_bytes = yaml.safe_dump(original_config, sort_keys=False).encode()
    config_path.write_bytes(config_bytes)
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    subprocess.run(["git", "add", "configs/pilot.yaml"], cwd=repository, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "config",
        ],
        cwd=repository,
        check=True,
    )
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    artifact = repository / "artifact"
    artifact.mkdir()
    write_json(
        artifact / "resolved_config.json",
        {"source_config": original_config, "runtime": {"smoke": False}},
    )
    write_json(
        artifact / "environment.json",
        {
            "git_revision": revision,
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "config_path": str(config_path),
            "command": ["scripts/run_synthetic.py"],
            "git_status_porcelain": " M artifacts/compute_ledger.csv",
        },
    )
    for filename in set(SYNTHETIC_REQUIRED_FILES) - {
        "resolved_config.json",
        "environment.json",
    }:
        (artifact / filename).write_bytes(b"fixture\n")
    _write_complete(artifact)

    config_path.write_text(
        yaml.safe_dump({**original_config, "mnist": {"new_diagnostic": True}}, sort_keys=False),
        encoding="utf-8",
    )
    provenance = _validate_run_provenance(
        artifact,
        kind="synthetic",
        required_files=SYNTHETIC_REQUIRED_FILES,
        config_path=config_path,
    )
    assert provenance.recorded_config == original_config


def test_relevant_config_check_allows_later_mnist_only_addition() -> None:
    shared = {
        "schema_version": 1,
        "project": "lie-scan-rnn",
        "seeds": [11, 23, 47],
        "dtype": "float32",
        "statistics": {"bootstrap_replicates": 20, "confidence_level": 0.95},
        "synthetic": {"test_sequences": 10},
    }
    synthetic_recorded = {**shared, "mnist": {"test_sequences": 5}}
    current = {
        **shared,
        "mnist": {"test_sequences": 5, "encoder_covariance": {"test_sequences": 2}},
    }
    vision_recorded = dict(current)

    _validate_relevant_configs(
        current=current,
        synthetic=synthetic_recorded,
        vision=vision_recorded,
    )
    changed_synthetic = {**current, "synthetic": {"test_sequences": 99}}
    with pytest.raises(ValueError, match="synthetic protocol"):
        _validate_relevant_configs(
            current=changed_synthetic,
            synthetic=synthetic_recorded,
            vision=vision_recorded,
        )


def test_recorded_git_status_rejects_dirty_code_but_allows_artifacts() -> None:
    _validate_recorded_git_status(
        {"git_status_porcelain": " M artifacts/compute_ledger.csv\n M paper/main.tex"},
        kind="synthetic",
    )
    with pytest.raises(ValueError, match="uncommitted protocol or implementation"):
        _validate_recorded_git_status(
            {"git_status_porcelain": " M scripts/run_synthetic.py\n?? src/new_module.py"},
            kind="synthetic",
        )


def test_analysis_validation_binds_complete_input_sentinels(tmp_path: Path) -> None:
    synthetic = tmp_path / "synthetic"
    vision = tmp_path / "vision"
    analysis = tmp_path / "analysis"
    for root, required in (
        (synthetic, SYNTHETIC_REQUIRED_FILES),
        (vision, VISION_REQUIRED_FILES),
    ):
        root.mkdir()
        for filename in required:
            (root / filename).write_text("fixture\n", encoding="utf-8")
        _write_complete(root)
    analysis.mkdir()
    for filename in set(ANALYSIS_REQUIRED_FILES) - {"validation_report.json"}:
        (analysis / filename).write_text("fixture\n", encoding="utf-8")
    write_json(
        analysis / "validation_report.json",
        {
            "schema_version": 1,
            "status": "validated",
            "synthetic_input": {
                "complete_sha256": _sha256(synthetic / "COMPLETE.json"),
            },
            "vision_input": {"complete_sha256": _sha256(vision / "COMPLETE.json")},
        },
    )
    _write_complete(analysis)

    report = validate_analysis_inputs(
        analysis,
        synthetic_root=synthetic,
        vision_root=vision,
    )
    assert report["status"] == "validated"

    (vision / "per_sequence.csv.gz").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        validate_analysis_inputs(
            analysis,
            synthetic_root=synthetic,
            vision_root=vision,
        )


def test_no_go_analysis_validation_binds_synthetic_and_calibration(tmp_path: Path) -> None:
    synthetic = tmp_path / "synthetic"
    calibration = tmp_path / "calibration"
    analysis = tmp_path / "analysis"
    for root, required in (
        (synthetic, SYNTHETIC_REQUIRED_FILES),
        (calibration, CALIBRATION_REQUIRED_FILES),
    ):
        root.mkdir()
        for filename in required:
            path = root / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture\n", encoding="utf-8")
        _write_complete(root)
    analysis.mkdir()
    for filename in set(ANALYSIS_NO_GO_REQUIRED_FILES) - {"validation_report.json"}:
        (analysis / filename).write_text("fixture\n", encoding="utf-8")
    visual_evidence_provenance = {
        "reported_evidence": {
            "scope": "reported_calibration_and_final_evidential_visual_runner",
            "official_test_loaded": False,
            "visual_sequence_evaluation": "not_run_by_prespecified_stopping_rule",
        },
        "excluded_retained_smoke": {
            "relative_path": "artifacts/runs/vision_checkpoint_smoke_v2",
            "included_in_analysis": False,
            "official_test_loaded": True,
            "evidential_status": "non_evidential",
            "protocol_status": "gate_bypassing_smoke",
        },
    }
    inference_note = (
        "The false official-test-loading and not-run sequence-evaluation fields apply only "
        "to the reported development calibration and final evidential visual runner. The "
        "retained gate-bypassing smoke at artifacts/runs/vision_checkpoint_smoke_v2 did load "
        "official-test data, but it is non-evidential, excluded from this analysis, and "
        "contributes no metrics."
    )
    validation_report = {
        "schema_version": 2,
        "status": "validated",
        "analysis_mode": "calibration_no_go",
        "official_test_loaded": False,
        "official_test_scope": ("reported_calibration_and_final_evidential_visual_runner"),
        "visual_sequence_evaluation": "not_run_by_prespecified_stopping_rule",
        "visual_evidence_provenance": visual_evidence_provenance,
        "synthetic_input": {
            "complete_sha256": _sha256(synthetic / "COMPLETE.json"),
        },
        "calibration_input": {
            "complete_sha256": _sha256(calibration / "COMPLETE.json"),
            "gate_decision": "no_go",
            "failed_gates": ["translation_edge_position_degradation"],
            "passed_gates": 21,
            "total_gates": 22,
        },
    }
    write_json(
        analysis / "validation_report.json",
        validation_report,
    )
    calibration_summary = {
        "decision": "no_go",
        "failed_gates": ["translation_edge_position_degradation"],
        "passed_gates": 21,
        "total_gates": 22,
        "official_test_loaded": False,
        "official_test_scope": ("reported_calibration_and_final_evidential_visual_runner"),
        "visual_sequence_evaluation": "not_run_by_prespecified_stopping_rule",
        "visual_evidence_provenance": visual_evidence_provenance,
        "calibration_complete_sha256": _sha256(calibration / "COMPLETE.json"),
        "inference_note": inference_note,
    }
    write_json(
        analysis / "calibration_summary.json",
        calibration_summary,
    )
    completion = {
        "status": "complete",
        "analysis_mode": "calibration_no_go",
        "official_test_loaded": False,
        "official_test_scope": "reported_calibration_and_final_evidential_visual_runner",
        "visual_sequence_evaluation": "not_run_by_prespecified_stopping_rule",
        "visual_evidence_provenance": visual_evidence_provenance,
    }

    def write_analysis_completion(payload: dict[str, object]) -> None:
        (analysis / "COMPLETE.json").unlink(missing_ok=True)
        write_json(
            analysis / "COMPLETE.json",
            {
                **payload,
                "files": integrity_inventory([analysis], relative_to=analysis),
            },
        )

    write_analysis_completion(completion)

    report = validate_no_go_analysis_inputs(
        analysis,
        synthetic_root=synthetic,
        calibration_root=calibration,
    )
    assert report["analysis_mode"] == "calibration_no_go"

    for target, payload in (
        ("validation_report.json", validation_report),
        ("calibration_summary.json", calibration_summary),
        ("COMPLETE.json", completion),
    ):
        ambiguous_payload = {
            key: value for key, value in payload.items() if key != "visual_evidence_provenance"
        }
        if target == "COMPLETE.json":
            write_analysis_completion(ambiguous_payload)
        else:
            write_json(analysis / target, ambiguous_payload)
            write_analysis_completion(completion)
        with pytest.raises(ValueError, match="visual evidence provenance"):
            validate_no_go_analysis_inputs(
                analysis,
                synthetic_root=synthetic,
                calibration_root=calibration,
            )
        if target != "COMPLETE.json":
            write_json(analysis / target, payload)
        write_analysis_completion(completion)

    (calibration / "COMPLETE.json").unlink()
    write_json(
        calibration / "COMPLETE.json",
        {
            "status": "complete",
            "marker": "different-valid-sentinel",
            "files": integrity_inventory([calibration], relative_to=calibration),
        },
    )
    with pytest.raises(ValueError, match="calibration input"):
        validate_no_go_analysis_inputs(
            analysis,
            synthetic_root=synthetic,
            calibration_root=calibration,
        )


def _write_complete(root: Path) -> None:
    write_json(
        root / "COMPLETE.json",
        {"status": "complete", "files": integrity_inventory([root], relative_to=root)},
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
