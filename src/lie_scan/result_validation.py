"""Fail-closed validation for final experiment and analysis artifacts.

The experiment runners deliberately write tidy, redundant tables.  This module uses that
redundancy as an integrity check: every protocol cell, paired method observation, shared sequence
attribute, and training-selection record must agree before statistical analysis is allowed to
start.  Validation is intentionally stricter than the plotting and statistics code so that a
partially written or accidentally mixed run cannot produce publication artifacts.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from lie_scan.models import GRUPoseIntegrator, IndependentFlowGRU, LearnedPoseComposer
from lie_scan.provenance import sha256_file, validate_complete_artifact, validate_result_table
from lie_scan.synthetic_experiment import ANALYTIC_METHODS, LEARNED_METHODS
from lie_scan.vision import PairTransitionEncoder
from lie_scan.vision_experiment import (
    COVARIANCE_POSE_METRIC_COLUMNS,
    COVARIANCE_RASTER_METRIC_COLUMNS,
    DECOMPOSITION_METRIC_COLUMNS,
    IMAGE_METRIC_COLUMNS,
    POSE_METRIC_COLUMNS,
    STANDARD_AGGREGATORS,
)

SYNTHETIC_METHODS = (*ANALYTIC_METHODS, *LEARNED_METHODS)
VISION_METHODS = tuple(STANDARD_AGGREGATORS)
SYNTHETIC_PERMUTATION_CONDITIONS = (
    "even",
    "odd",
    "interpolation",
    "extrapolation",
    "joint",
)
SYNTHETIC_CONTROL_CONDITIONS = (
    "commutator",
    "rotation-control",
    "translation-control",
)
VISION_PERMUTATION_CONDITIONS = {
    "in_support": ("even", "mnist_train"),
    "odd_order_path": ("odd", "mnist_train"),
    "interior_magnitude": ("even", "mnist_interpolation"),
    "odd_interior_path": ("odd", "mnist_interpolation"),
    "magnitude_extrapolation": ("even", "mnist_extrapolation"),
    "odd_magnitude_extrapolation": ("odd", "mnist_extrapolation"),
}
VISION_CONTROL_CONDITIONS = {
    "commutator": ("commutator", "mnist_train"),
    "rotation_control": ("rotation", "mnist_train"),
    "translation_control": ("translation", "mnist_train"),
}
VISION_LINK_TIERS = ("oracle_link", "learned_link")

SYNTHETIC_METRICS = (
    *POSE_METRIC_COLUMNS,
    "path_normalized_pose_residual",
    "final_normalized_pose_residual",
    "max_normalized_pose_residual",
    "max_abs_target_error",
    "max_abs_serial_discrepancy",
)
VISION_METRICS = (*POSE_METRIC_COLUMNS, *IMAGE_METRIC_COLUMNS, *DECOMPOSITION_METRIC_COLUMNS)
ADJACENT_METRICS = (
    "target_pair_gap",
    "predicted_pair_gap",
    "pair_gap_abs_error",
    "original_final_landmark_rmse",
    "swapped_final_landmark_rmse",
)
DIAGNOSTIC_METRICS = (
    "initial_tx",
    "initial_ty",
    "initial_radius",
    "link_rotation_error_rad",
    "link_translation_error",
    "link_landmark_rmse",
    "previous_retained_mass",
    "next_retained_mass",
)
COVARIANCE_METRICS = (*COVARIANCE_POSE_METRIC_COLUMNS, *COVARIANCE_RASTER_METRIC_COLUMNS)

SYNTHETIC_REQUIRED_FILES = (
    "resolved_config.json",
    "per_sequence.csv.gz",
    "adjacent_swap.csv.gz",
    "training_metadata.csv",
    "training_history.csv.gz",
    "selected_configs.json",
    "environment.json",
)
VISION_REQUIRED_FILES = (
    "resolved_config.json",
    "per_sequence.csv.gz",
    "adjacent_swap.csv.gz",
    "link_diagnostics.csv.gz",
    "encoder_covariance.csv.gz",
    "encoder_history.csv",
    "mnist_split_indices.csv.gz",
    "dataset_manifest.json",
    "environment.json",
)
ANALYSIS_REQUIRED_FILES = (
    "validation_report.json",
    "synthetic_summary.csv",
    "vision_summary.csv",
    "synthetic_adjacent_summary.csv",
    "vision_adjacent_summary.csv",
    "encoder_covariance_summary.csv",
    "landmark_radius_summary.csv",
    "primary_effects.json",
)


@dataclass(frozen=True)
class ValidatedRuns:
    """Validated input tables and a JSON-serializable audit report."""

    synthetic: pd.DataFrame
    vision: pd.DataFrame
    synthetic_adjacent: pd.DataFrame
    vision_adjacent: pd.DataFrame
    link_diagnostics: pd.DataFrame
    encoder_covariance: pd.DataFrame
    report: dict[str, Any]


@dataclass(frozen=True)
class _RunProvenance:
    root: Path
    resolved: dict[str, Any]
    environment: dict[str, Any]
    recorded_config: dict[str, Any]
    complete_sha256: str


def validate_final_runs(
    synthetic_root: str | Path,
    vision_root: str | Path,
    *,
    config_path: str | Path,
) -> ValidatedRuns:
    """Validate two complete final runs before returning any analysis inputs."""

    synthetic_path = Path(synthetic_root).resolve()
    vision_path = Path(vision_root).resolve()
    supplied_config_path = Path(config_path).resolve()
    if synthetic_path == vision_path:
        raise ValueError("synthetic and vision artifacts must be distinct directories")

    synthetic_provenance = _validate_run_provenance(
        synthetic_path,
        kind="synthetic",
        required_files=SYNTHETIC_REQUIRED_FILES,
        config_path=supplied_config_path,
    )
    vision_provenance = _validate_run_provenance(
        vision_path,
        kind="vision",
        required_files=VISION_REQUIRED_FILES,
        config_path=supplied_config_path,
    )
    current_config = _read_yaml_mapping(supplied_config_path)
    config_compatibility = _validate_relevant_configs(
        current=current_config,
        synthetic=synthetic_provenance.recorded_config,
        vision=vision_provenance.recorded_config,
    )

    synthetic = pd.read_csv(synthetic_path / "per_sequence.csv.gz")
    synthetic_adjacent = pd.read_csv(synthetic_path / "adjacent_swap.csv.gz")
    vision = pd.read_csv(vision_path / "per_sequence.csv.gz")
    vision_adjacent = pd.read_csv(vision_path / "adjacent_swap.csv.gz")
    link_diagnostics = pd.read_csv(vision_path / "link_diagnostics.csv.gz")
    encoder_covariance = pd.read_csv(vision_path / "encoder_covariance.csv.gz")

    synthetic_report = _validate_synthetic_run(
        synthetic_path,
        synthetic,
        synthetic_adjacent,
        synthetic_provenance.resolved,
    )
    vision_report = _validate_vision_run(
        vision_path,
        vision,
        vision_adjacent,
        link_diagnostics,
        encoder_covariance,
        vision_provenance.resolved,
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "validated",
        "config_path": str(supplied_config_path),
        "config_sha256": sha256_file(supplied_config_path),
        "config_compatibility": config_compatibility,
        "synthetic_input": {
            "root": str(synthetic_path),
            "complete_sha256": synthetic_provenance.complete_sha256,
            **synthetic_report,
        },
        "vision_input": {
            "root": str(vision_path),
            "complete_sha256": vision_provenance.complete_sha256,
            **vision_report,
        },
        "tolerances": {
            "float32_scan_serial_max_abs": 1e-4,
            "float64_scan_serial_max_abs": 1e-10,
            "lie_scan_aggregation_max": 1e-7,
            "oracle_covariance_max": 1e-10,
        },
    }
    return ValidatedRuns(
        synthetic=synthetic,
        vision=vision,
        synthetic_adjacent=synthetic_adjacent,
        vision_adjacent=vision_adjacent,
        link_diagnostics=link_diagnostics,
        encoder_covariance=encoder_covariance,
        report=report,
    )


def validate_analysis_inputs(
    analysis_root: str | Path,
    *,
    synthetic_root: str | Path,
    vision_root: str | Path,
) -> dict[str, Any]:
    """Verify a completed analysis and bind it to the supplied immutable runs."""

    analysis_path = Path(analysis_root)
    validate_complete_artifact(synthetic_root, required_files=SYNTHETIC_REQUIRED_FILES)
    validate_complete_artifact(vision_root, required_files=VISION_REQUIRED_FILES)
    validate_complete_artifact(analysis_path, required_files=ANALYSIS_REQUIRED_FILES)
    report = _read_json_mapping(analysis_path / "validation_report.json")
    if report.get("status") != "validated" or report.get("schema_version") != 1:
        raise ValueError("analysis validation report is not a successful schema-version-1 report")
    expected = {
        "synthetic_input": sha256_file(Path(synthetic_root) / "COMPLETE.json"),
        "vision_input": sha256_file(Path(vision_root) / "COMPLETE.json"),
    }
    for key, digest in expected.items():
        entry = report.get(key)
        if not isinstance(entry, dict) or entry.get("complete_sha256") != digest:
            raise ValueError(f"analysis is not bound to the supplied {key.replace('_', ' ')}")
    return report


def _validate_run_provenance(
    root: Path,
    *,
    kind: str,
    required_files: tuple[str, ...],
    config_path: Path,
) -> _RunProvenance:
    validate_complete_artifact(root, required_files=required_files)
    resolved = _read_json_mapping(root / "resolved_config.json")
    environment = _read_json_mapping(root / "environment.json")
    source_config = resolved.get("source_config")
    runtime = resolved.get("runtime")
    if not isinstance(source_config, dict) or not isinstance(runtime, dict):
        raise ValueError(f"{kind} resolved_config must contain object source_config and runtime")
    if runtime.get("smoke") is not False:
        raise ValueError(f"{kind} analysis requires a completed non-smoke run")

    repository = config_path.parents[1]
    try:
        relative_config = config_path.relative_to(repository)
    except ValueError as error:
        raise ValueError("supplied config must be inside the repository") from error
    revision = environment.get("git_revision")
    recorded_hash = environment.get("config_sha256")
    recorded_path = environment.get("config_path")
    if not isinstance(revision, str) or not revision:
        raise ValueError(f"{kind} environment has no recorded git revision")
    if not isinstance(recorded_hash, str) or len(recorded_hash) != 64:
        raise ValueError(f"{kind} environment has no valid config SHA-256")
    if not isinstance(recorded_path, str) or not Path(recorded_path).as_posix().endswith(
        relative_config.as_posix()
    ):
        raise ValueError(f"{kind} environment identifies a different config path")
    completed = subprocess.run(
        ["git", "show", f"{revision}:{relative_config.as_posix()}"],
        cwd=repository,
        check=False,
        capture_output=True,
    )
    if completed.returncode != 0:
        message = completed.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"cannot recover {kind} config at revision {revision}: {message}")
    actual_hash = hashlib.sha256(completed.stdout).hexdigest()
    if actual_hash != recorded_hash:
        raise ValueError(
            f"{kind} environment config hash does not match config at recorded revision"
        )
    try:
        recorded_config = yaml.safe_load(completed.stdout)
    except yaml.YAMLError as error:
        raise ValueError(f"invalid {kind} config at recorded revision") from error
    if not isinstance(recorded_config, dict) or source_config != recorded_config:
        raise ValueError(f"{kind} resolved source_config differs from its recorded revision")
    _validate_recorded_git_status(environment, kind=kind)

    command = environment.get("command")
    expected_script = "run_synthetic.py" if kind == "synthetic" else "run_vision.py"
    if (
        not isinstance(command, list)
        or not command
        or Path(str(command[0])).name != expected_script
    ):
        raise ValueError(f"{kind} environment command does not identify {expected_script}")
    return _RunProvenance(
        root=root,
        resolved=resolved,
        environment=environment,
        recorded_config=recorded_config,
        complete_sha256=sha256_file(root / "COMPLETE.json"),
    )


def _validate_relevant_configs(
    *,
    current: dict[str, Any],
    synthetic: dict[str, Any],
    vision: dict[str, Any],
) -> dict[str, list[str]]:
    shared_fields = (
        "schema_version",
        "project",
        "seeds",
        "device",
        "dtype",
        "statistics",
    )
    for field in shared_fields:
        values = (current.get(field), synthetic.get(field), vision.get(field))
        if values[0] != values[1] or values[0] != values[2]:
            raise ValueError(f"shared config field {field!r} differs across final runs")
    if current.get("synthetic") != synthetic.get("synthetic"):
        raise ValueError("current synthetic protocol differs from the synthetic run")
    if current.get("mnist") != vision.get("mnist"):
        raise ValueError("current MNIST protocol differs from the vision run")
    synthetic_differences = _top_level_differences(current, synthetic)
    vision_differences = _top_level_differences(current, vision)
    unexpected_synthetic = set(synthetic_differences) - {"mnist"}
    unexpected_vision = set(vision_differences) - {"synthetic"}
    if unexpected_synthetic or unexpected_vision:
        raise ValueError(
            "current config changes affect unapproved top-level paths; "
            f"synthetic={sorted(unexpected_synthetic)}, vision={sorted(unexpected_vision)}"
        )
    return {
        "synthetic_recorded_top_level_differences": synthetic_differences,
        "vision_recorded_top_level_differences": vision_differences,
    }


def _validate_recorded_git_status(environment: dict[str, Any], *, kind: str) -> None:
    status = environment.get("git_status_porcelain")
    if not isinstance(status, str):
        raise ValueError(f"{kind} environment has no recorded git status")
    protected_prefixes = ("configs/", "scripts/", "src/", "tests/")
    protected_files = {"pyproject.toml"}
    dirty_protected: set[str] = set()
    for line in status.splitlines():
        entry = line[3:] if len(line) >= 4 else line
        paths = entry.split(" -> ")
        for path in paths:
            normalized = path.strip().strip('"')
            if normalized in protected_files or normalized.startswith(protected_prefixes):
                dirty_protected.add(normalized)
    if dirty_protected:
        raise ValueError(
            f"{kind} run used uncommitted protocol or implementation files: "
            f"{sorted(dirty_protected)}"
        )


def _validate_synthetic_run(
    root: Path,
    records: pd.DataFrame,
    adjacent: pd.DataFrame,
    resolved: dict[str, Any],
) -> dict[str, Any]:
    config = resolved["source_config"]
    runtime = resolved["runtime"]
    protocol = config["synthetic"]
    seeds = tuple(config["seeds"])
    lengths = tuple(protocol["test_lengths"])
    test_count = int(protocol["test_sequences"])
    _require_equal(runtime.get("seeds"), list(seeds), "synthetic runtime seeds")
    _require_equal(runtime.get("train_sequences"), protocol["train_sequences"], "train count")
    _require_equal(
        runtime.get("validation_sequences"),
        protocol["validation_sequences"],
        "validation count",
    )
    _require_equal(runtime.get("test_sequences_per_condition"), test_count, "synthetic test count")
    _require_equal(runtime.get("evaluation_sequence_lengths"), list(lengths), "test lengths")
    _require_equal(runtime.get("dtype"), config["dtype"], "synthetic dtype")
    _validate_synthetic_candidates(runtime, protocol)
    _validate_synthetic_velocity_regimes(runtime, protocol)

    schedule = _synthetic_schedule(lengths)
    expected_groups = {
        (seed, condition, length, method)
        for seed, (condition, length), method in product(seeds, schedule, SYNTHETIC_METHODS)
    }
    shared = (
        "sample_seed",
        "length_condition",
        "num_blocks",
        "sampling_with_replacement",
        "training_magnitude_jitter_fraction",
        "test_magnitudes_jittered",
        "support_overlap_policy",
        "exact_training_overlap",
        "exact_validation_overlap",
        "order_regime",
        "velocity_regime",
        "program_family",
        "rotation_degrees_min",
        "rotation_degrees_max",
        "translation_magnitude_min",
        "translation_magnitude_max",
        "device",
        "dtype",
    )
    table_report = validate_result_table(
        records,
        group_columns=("seed", "condition", "sequence_length", "method"),
        expected_groups=expected_groups,
        rows_per_group=test_count,
        key_columns=("seed", "condition", "sequence_length", "method", "sequence_id"),
        finite_columns=SYNTHETIC_METRICS,
        pairing_columns=("seed", "condition", "sequence_length", "sequence_id"),
        pair_member_columns=("method",),
        expected_pair_members={(method,) for method in SYNTHETIC_METHODS},
        shared_columns=shared,
    )
    _validate_exact_sequence_ids(
        records,
        group_columns=("seed", "condition", "sequence_length", "method"),
        count=test_count,
    )
    _validate_nonnegative(records, SYNTHETIC_METRICS, "synthetic metrics")
    _validate_synthetic_semantics(records, protocol, runtime=runtime, schedule=schedule)
    _validate_synthetic_exactness(records, runtime)

    adjacent_lengths = tuple(length for length in lengths if length % 6 == 0)
    adjacent_groups = {
        (seed, length, regime, method)
        for seed, length, regime, method in product(
            seeds,
            adjacent_lengths,
            ("train", "extrapolation"),
            SYNTHETIC_METHODS,
        )
    }
    adjacent_report = validate_result_table(
        adjacent,
        group_columns=("seed", "sequence_length", "velocity_regime", "method"),
        expected_groups=adjacent_groups,
        rows_per_group=test_count,
        key_columns=("seed", "sequence_length", "velocity_regime", "method", "sequence_id"),
        finite_columns=ADJACENT_METRICS,
        pairing_columns=("seed", "sequence_length", "velocity_regime", "sequence_id"),
        pair_member_columns=("method",),
        expected_pair_members={(method,) for method in SYNTHETIC_METHODS},
        shared_columns=("sample_seed", "target_pair_gap"),
    )
    _validate_exact_sequence_ids(
        adjacent,
        group_columns=("seed", "sequence_length", "velocity_regime", "method"),
        count=test_count,
    )
    _validate_nonnegative(adjacent, ADJACENT_METRICS, "synthetic adjacent metrics")
    for seed, length, regime_index in product(
        seeds,
        adjacent_lengths,
        range(2),
    ):
        regime = ("train", "extrapolation")[regime_index]
        selected = adjacent.loc[
            (adjacent["seed"] == seed)
            & (adjacent["sequence_length"] == length)
            & (adjacent["velocity_regime"] == regime)
        ]
        expected_seed = seed * 1_000_003 + length * 10_007 + regime_index
        if set(selected["sample_seed"]) != {expected_seed}:
            raise ValueError("synthetic adjacent sample seed differs from the frozen derivation")
    training_report = _validate_synthetic_training(root, resolved)
    return {
        "expected_result_rows": len(expected_groups) * test_count,
        "expected_adjacent_rows": len(adjacent_groups) * test_count,
        "result_table": table_report,
        "adjacent_table": adjacent_report,
        "training": training_report,
    }


def _validate_vision_run(
    root: Path,
    records: pd.DataFrame,
    adjacent: pd.DataFrame,
    diagnostics: pd.DataFrame,
    covariance: pd.DataFrame,
    resolved: dict[str, Any],
) -> dict[str, Any]:
    config = resolved["source_config"]
    runtime = resolved["runtime"]
    protocol = config["mnist"]
    seeds = tuple(config["seeds"])
    permutation_lengths = tuple(protocol["sequence_lengths"])
    control_lengths = tuple(protocol["control_sequence_lengths"])
    test_count = int(protocol["test_sequences"])
    expectations = {
        "seeds": list(seeds),
        "train_pairs_per_epoch": protocol["train_pairs_per_epoch"],
        "validation_pairs": protocol["validation_pairs"],
        "test_sequences_per_condition": test_count,
        "permutation_lengths": list(permutation_lengths),
        "control_lengths": list(control_lengths),
        "max_epochs": protocol["max_epochs"],
        "patience": protocol["patience"],
    }
    for name, expected in expectations.items():
        _require_equal(runtime.get(name), expected, f"vision runtime {name}")
    _validate_vision_velocity_regimes(runtime, protocol)

    schedule = (
        *(
            (name, length)
            for name in VISION_PERMUTATION_CONDITIONS
            for length in permutation_lengths
        ),
        *((name, length) for name in VISION_CONTROL_CONDITIONS for length in control_lengths),
    )
    expected_groups = {
        (seed, condition, length, tier, method)
        for seed, (condition, length), tier, method in product(
            seeds,
            schedule,
            VISION_LINK_TIERS,
            VISION_METHODS,
        )
    }
    table_report = validate_result_table(
        records,
        group_columns=(
            "seed",
            "evaluation_condition",
            "sequence_length",
            "link_tier",
            "method",
        ),
        expected_groups=expected_groups,
        rows_per_group=test_count,
        key_columns=(
            "seed",
            "evaluation_condition",
            "sequence_length",
            "link_tier",
            "method",
            "sequence_id",
        ),
        finite_columns=VISION_METRICS,
        pairing_columns=("seed", "evaluation_condition", "sequence_length", "sequence_id"),
        pair_member_columns=("link_tier", "method"),
        expected_pair_members={
            (tier, method) for tier, method in product(VISION_LINK_TIERS, VISION_METHODS)
        },
        shared_columns=("sample_seed", "base_index", "digit_label", "condition", "velocity_regime"),
    )
    _validate_exact_sequence_ids(
        records,
        group_columns=(
            "seed",
            "evaluation_condition",
            "sequence_length",
            "link_tier",
            "method",
        ),
        count=test_count,
    )
    _validate_nonnegative(records, VISION_METRICS, "vision metrics")
    _validate_iou(records)
    _validate_vision_semantics(records, runtime=runtime, schedule=schedule)
    _validate_vision_decomposition(records)

    adjacent_lengths = tuple(length for length in permutation_lengths if length % 6 == 0)
    adjacent_groups = {
        (seed, length, regime, tier, method)
        for seed, length, regime, tier, method in product(
            seeds,
            adjacent_lengths,
            ("mnist_train", "mnist_extrapolation"),
            VISION_LINK_TIERS,
            VISION_METHODS,
        )
    }
    adjacent_report = validate_result_table(
        adjacent,
        group_columns=("seed", "sequence_length", "velocity_regime", "link_tier", "method"),
        expected_groups=adjacent_groups,
        rows_per_group=test_count,
        key_columns=(
            "seed",
            "sequence_length",
            "velocity_regime",
            "link_tier",
            "method",
            "sequence_id",
        ),
        finite_columns=ADJACENT_METRICS,
        pairing_columns=(
            "seed",
            "sequence_length",
            "velocity_regime",
            "link_tier",
            "sequence_id",
        ),
        pair_member_columns=("method",),
        expected_pair_members={(method,) for method in VISION_METHODS},
        shared_columns=("sample_seed", "target_pair_gap", "device", "pose_dtype"),
    )
    _validate_exact_sequence_ids(
        adjacent,
        group_columns=("seed", "sequence_length", "velocity_regime", "link_tier", "method"),
        count=test_count,
    )
    _validate_nonnegative(adjacent, ADJACENT_METRICS, "vision adjacent metrics")
    for seed, length, regime_index in product(seeds, adjacent_lengths, range(2)):
        regime = ("mnist_train", "mnist_extrapolation")[regime_index]
        selected = adjacent.loc[
            (adjacent["seed"] == seed)
            & (adjacent["sequence_length"] == length)
            & (adjacent["velocity_regime"] == regime)
        ]
        expected_seed = seed * 2_000_003 + length * 20_011 + regime_index
        if set(selected["sample_seed"]) != {expected_seed}:
            raise ValueError("vision adjacent sample seed differs from the frozen derivation")
    diagnostic_pair_count = 32 if runtime.get("smoke") is True else 5_000
    diagnostic_report = _validate_link_diagnostics(
        diagnostics,
        seeds=seeds,
        pair_count=diagnostic_pair_count,
    )
    covariance_report = _validate_encoder_covariance(
        covariance,
        seeds=seeds,
        protocol=protocol,
        runtime=runtime,
    )
    checkpoint_report = _validate_vision_checkpoints(root, seeds=seeds)
    dataset_report = _validate_mnist_dataset_records(root)
    history_report = _validate_encoder_history(root, seeds=seeds, protocol=protocol)
    return {
        "expected_result_rows": len(expected_groups) * test_count,
        "expected_adjacent_rows": len(adjacent_groups) * test_count,
        "expected_diagnostic_rows": len(seeds) * 2 * diagnostic_pair_count,
        "expected_covariance_rows": (
            len(seeds)
            * len(protocol["encoder_covariance"]["conditions"])
            * len(VISION_LINK_TIERS)
            * int(protocol["encoder_covariance"]["test_sequences"])
        ),
        "result_table": table_report,
        "adjacent_table": adjacent_report,
        "link_diagnostics": diagnostic_report,
        "encoder_covariance": covariance_report,
        "checkpoints": checkpoint_report,
        "dataset": dataset_report,
        "encoder_history": history_report,
    }


def _validate_synthetic_candidates(runtime: dict[str, Any], protocol: dict[str, Any]) -> None:
    gru = protocol["gru"]
    expected = [
        {
            "hidden_size": hidden,
            "learning_rate": learning_rate,
            "batch_size": gru["batch_size"],
            "max_epochs": gru["max_epochs"],
            "patience": gru["patience"],
            "weight_decay": 0.0,
            "min_delta": 0.0,
            "gradient_clip_norm": 1.0,
            "num_layers": 1,
            "translation_scale": 1.0,
        }
        for hidden, learning_rate in product(gru["hidden_sizes"], gru["learning_rates"])
    ]
    _require_equal(runtime.get("candidate_configs"), expected, "synthetic candidate grid")


def _validate_synthetic_velocity_regimes(runtime: dict[str, Any], protocol: dict[str, Any]) -> None:
    expected = {
        "train": {
            "rotation_degrees": protocol["train_rotation_degrees"],
            "translation_magnitudes": protocol["train_translation"],
        },
        "interpolation": {
            "rotation_degrees": protocol["interpolation_rotation_degrees"],
            "translation_magnitudes": protocol["interpolation_translation"],
        },
        "extrapolation": {
            "rotation_degrees": protocol["extrapolation_rotation_degrees"],
            "translation_magnitudes": protocol["extrapolation_translation"],
        },
    }
    _require_equal(runtime.get("velocity_regimes"), expected, "synthetic velocity regimes")


def _validate_vision_velocity_regimes(runtime: dict[str, Any], protocol: dict[str, Any]) -> None:
    expected = {
        "mnist_train": {
            "rotation_degrees": protocol["sequence_train_rotation_degrees"],
            "translation_magnitudes": protocol["sequence_train_translation"],
        },
        "mnist_interpolation": {
            "rotation_degrees": protocol["sequence_interpolation_rotation_degrees"],
            "translation_magnitudes": protocol["sequence_interpolation_translation"],
        },
        "mnist_extrapolation": {
            "rotation_degrees": protocol["sequence_extrapolation_rotation_degrees"],
            "translation_magnitudes": protocol["sequence_extrapolation_translation"],
        },
    }
    _require_equal(runtime.get("velocity_regimes"), expected, "vision velocity regimes")


def _synthetic_schedule(lengths: tuple[int, ...]) -> tuple[tuple[str, int], ...]:
    schedule: list[tuple[str, int]] = []
    for length in lengths:
        if length % 6 == 0:
            schedule.extend((condition, length) for condition in SYNTHETIC_PERMUTATION_CONDITIONS)
        if length % 4 == 0:
            schedule.extend((condition, length) for condition in SYNTHETIC_CONTROL_CONDITIONS)
    return tuple(schedule)


def _validate_synthetic_semantics(
    records: pd.DataFrame,
    protocol: dict[str, Any],
    *,
    runtime: dict[str, Any],
    schedule: tuple[tuple[str, int], ...],
) -> None:
    expected = {
        "even": ("even", "train", "permutation"),
        "odd": ("odd", "train", "permutation"),
        "interpolation": ("even", "interpolation", "permutation"),
        "extrapolation": ("even", "extrapolation", "permutation"),
        "joint": ("odd", "extrapolation", "permutation"),
        "commutator": ("control", "train", "commutator"),
        "rotation-control": ("control", "train", "rotation"),
        "translation-control": ("control", "train", "translation"),
    }
    for condition, values in expected.items():
        selected = records.loc[records["condition"] == condition]
        for column, value in zip(
            ("order_regime", "velocity_regime", "program_family"), values, strict=True
        ):
            if set(selected[column]) != {value}:
                raise ValueError(f"synthetic condition {condition!r} has invalid {column}")
    if not records["sampling_with_replacement"].eq(True).all():  # noqa: E712
        raise ValueError("synthetic evaluation must sample with replacement")
    if not records["test_magnitudes_jittered"].eq(False).all():  # noqa: E712
        raise ValueError("synthetic final-test magnitudes must not be jittered")
    if records[["exact_training_overlap", "exact_validation_overlap"]].astype(bool).any().any():
        raise ValueError("synthetic final tests overlap exact train or validation examples")
    expected_jitter = float(protocol["training_magnitude_jitter_fraction"])
    if not np.allclose(records["training_magnitude_jitter_fraction"], expected_jitter):
        raise ValueError("synthetic table records the wrong training jitter")
    expected_overlap_policy = (
        "finite_support_independent_draws_exact_overlap_possible"
        if expected_jitter == 0.0
        else "continuous_magnitude_jitter_exact_overlap_negligible"
    )
    if set(records["support_overlap_policy"]) != {expected_overlap_policy}:
        raise ValueError("synthetic support-overlap policy differs from the frozen protocol")
    analytic = records["method"].isin(ANALYTIC_METHODS)
    if set(records.loc[analytic, "method_kind"]) != {"analytic"}:
        raise ValueError("synthetic analytic method kinds are inconsistent")
    if set(records.loc[~analytic, "method_kind"]) != {"learned"}:
        raise ValueError("synthetic learned method kinds are inconsistent")
    if not records.loc[analytic, "parameter_count"].eq(0).all():
        raise ValueError("synthetic analytic methods must have zero parameters")
    if not records.loc[~analytic, "parameter_count"].gt(0).all():
        raise ValueError("synthetic learned methods must have positive parameter counts")
    if set(records["device"]) != {runtime["device"]} or set(records["dtype"]) != {runtime["dtype"]}:
        raise ValueError("synthetic table device or dtype differs from resolved runtime")
    condition_regimes = {
        "even": "train",
        "odd": "train",
        "interpolation": "interpolation",
        "extrapolation": "extrapolation",
        "joint": "extrapolation",
        "commutator": "train",
        "rotation-control": "train",
        "translation-control": "train",
    }
    for condition, regime in condition_regimes.items():
        selected = records.loc[records["condition"] == condition]
        _validate_allowed_values(
            selected,
            ("rotation_degrees_min", "rotation_degrees_max"),
            protocol[f"{regime}_rotation_degrees"],
            f"synthetic {condition} rotations",
        )
        _validate_allowed_values(
            selected,
            ("translation_magnitude_min", "translation_magnitude_max"),
            protocol[f"{regime}_translation"],
            f"synthetic {condition} translations",
        )
        if (selected["rotation_degrees_min"] > selected["rotation_degrees_max"]).any() or (
            selected["translation_magnitude_min"] > selected["translation_magnitude_max"]
        ).any():
            raise ValueError("synthetic magnitude minima exceed maxima")
    for schedule_index, (condition, length) in enumerate(schedule):
        selected = records.loc[
            (records["condition"] == condition) & (records["sequence_length"] == length)
        ]
        block_length = 6 if condition in SYNTHETIC_PERMUTATION_CONDITIONS else 4
        if set(selected["length_condition"]) != {f"T={length}"} or set(selected["num_blocks"]) != {
            length // block_length
        }:
            raise ValueError("synthetic length labels or block counts differ from the schedule")
        for seed in set(selected["seed"]):
            expected_seed = int(seed) + 100_000 + schedule_index
            seed_rows = selected.loc[selected["seed"] == seed]
            if set(seed_rows["sample_seed"]) != {expected_seed}:
                raise ValueError("synthetic sample seed differs from the frozen derivation")


def _validate_synthetic_exactness(records: pd.DataFrame, runtime: dict[str, Any]) -> None:
    dtype = runtime["dtype"]
    tolerance = 1e-4 if dtype == "float32" else 1e-10
    scan = records.loc[records["method"] == "lie_scan", "max_abs_serial_discrepancy"]
    serial = records.loc[records["method"] == "serial", "max_abs_serial_discrepancy"]
    if float(scan.max()) > tolerance:
        raise ValueError(f"Lie-Scan differs from serial composition by more than {tolerance:g}")
    if not serial.eq(0.0).all():
        raise ValueError("serial composition has a nonzero self-discrepancy")


def _validate_synthetic_training(root: Path, resolved: dict[str, Any]) -> dict[str, int]:
    metadata = pd.read_csv(root / "training_metadata.csv")
    history = pd.read_csv(root / "training_history.csv.gz")
    selected = json.loads((root / "selected_configs.json").read_text(encoding="utf-8"))
    if not isinstance(selected, list) or not all(isinstance(row, dict) for row in selected):
        raise ValueError("selected_configs.json must contain a list of objects")
    config = resolved["source_config"]
    runtime = resolved["runtime"]
    seeds = tuple(config["seeds"])
    candidates = runtime["candidate_configs"]
    checkpoint_root = root / "checkpoints"
    expected_checkpoints = {
        f"seed-{seed}_{model}.pt" for seed, model in product(seeds, LEARNED_METHODS)
    }
    actual_checkpoints = {
        path.name
        for path in checkpoint_root.glob("*.pt")
        if path.is_file() and not path.name.startswith("._")
    }
    if actual_checkpoints != expected_checkpoints:
        raise ValueError(
            "synthetic checkpoints differ from the final seed/model grid; "
            f"missing={sorted(expected_checkpoints - actual_checkpoints)}, "
            f"extra={sorted(actual_checkpoints - expected_checkpoints)}"
        )
    if any((checkpoint_root / name).stat().st_size == 0 for name in expected_checkpoints):
        raise ValueError("synthetic checkpoint files must not be empty")
    expected_keys = {
        (seed, model, candidate_index)
        for seed, model, candidate_index in product(seeds, LEARNED_METHODS, range(len(candidates)))
    }
    required_metadata = {
        "seed",
        "model",
        "candidate_index",
        "selected",
        "selection_metric",
        "best_validation_loss",
        "restored_validation_loss",
        "best_epoch",
        "epochs_trained",
        "sampling_with_replacement",
        "training_magnitude_jitter_fraction",
        "support_overlap_policy",
        "training_unique_sequences",
        "validation_unique_sequences",
        "train_validation_unique_overlap",
        *candidates[0],
    }
    missing = required_metadata - set(metadata)
    if missing:
        raise ValueError(f"synthetic training metadata is missing columns: {sorted(missing)}")
    actual_keys = set(metadata[["seed", "model", "candidate_index"]].itertuples(False, None))
    if (
        actual_keys != expected_keys
        or metadata.duplicated(["seed", "model", "candidate_index"]).any()
    ):
        raise ValueError("synthetic training metadata does not contain the exact candidate grid")
    if not metadata["selection_metric"].eq("validation_loss").all():
        raise ValueError("synthetic selection must use validation_loss")
    if not metadata["train_validation_unique_overlap"].eq(0).all():
        raise ValueError("synthetic train and validation supports overlap")
    protocol = config["synthetic"]
    jitter = float(protocol["training_magnitude_jitter_fraction"])
    overlap_policy = (
        "finite_support_independent_draws_exact_overlap_possible"
        if jitter == 0.0
        else "continuous_magnitude_jitter_exact_overlap_negligible"
    )
    if not metadata["sampling_with_replacement"].eq(True).all():  # noqa: E712
        raise ValueError("synthetic training metadata must record sampling with replacement")
    if not np.allclose(metadata["training_magnitude_jitter_fraction"], jitter):
        raise ValueError("synthetic training metadata records the wrong magnitude jitter")
    if set(metadata["support_overlap_policy"]) != {overlap_policy}:
        raise ValueError("synthetic training metadata records the wrong overlap policy")
    if (
        not metadata["training_unique_sequences"].between(1, int(protocol["train_sequences"])).all()
        or not metadata["validation_unique_sequences"]
        .between(1, int(protocol["validation_sequences"]))
        .all()
    ):
        raise ValueError("synthetic training support cardinalities are invalid")
    numeric_metadata = (
        "best_validation_loss",
        "restored_validation_loss",
        "initial_train_loss",
        "initial_validation_loss",
        "restored_train_loss",
    )
    _validate_finite(metadata, numeric_metadata, "synthetic training metadata")
    _validate_nonnegative(metadata, numeric_metadata, "synthetic training metadata")

    for row in metadata.itertuples(index=False):
        expected_candidate = candidates[int(row.candidate_index)]
        for field, expected in expected_candidate.items():
            if getattr(row, field) != expected:
                raise ValueError("synthetic training metadata candidate values differ from runtime")
        if not np.isclose(row.restored_validation_loss, row.best_validation_loss, atol=1e-7):
            raise ValueError("restored synthetic checkpoint is not the best validation checkpoint")

    selected_rows = metadata.loc[metadata["selected"].astype(bool)]
    if not selected_rows.groupby(["seed", "model"], observed=True).size().eq(1).all():
        raise ValueError("synthetic training must select exactly one candidate per seed and model")
    for (_, _), group in metadata.groupby(["seed", "model"], sort=False, observed=True):
        minimum_index = int(group.sort_values("candidate_index")["best_validation_loss"].idxmin())
        if not bool(metadata.loc[minimum_index, "selected"]):
            raise ValueError("synthetic selected candidate does not minimize validation loss")

    expected_selected = {
        (int(row.seed), str(row.model)): {field: getattr(row, field) for field in candidates[0]}
        for row in selected_rows.itertuples(index=False)
    }
    actual_selected: dict[tuple[int, str], dict[str, Any]] = {}
    for row in selected:
        try:
            key = (int(row["seed"]), str(row["model"]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("selected config is missing a valid seed or model") from error
        if key in actual_selected:
            raise ValueError("selected_configs.json contains duplicate seed/model records")
        actual_selected[key] = {field: row.get(field) for field in candidates[0]}
    if actual_selected != expected_selected:
        raise ValueError("selected_configs.json differs from selected training metadata")
    for (seed, model_name), selected_config in actual_selected.items():
        hidden_size = int(selected_config["hidden_size"])
        if model_name == "gru":
            model = GRUPoseIntegrator(
                hidden_size,
                num_layers=int(selected_config["num_layers"]),
            )
        elif model_name == "independent_flow_gru":
            model = IndependentFlowGRU(hidden_size)
        elif model_name == "learned_pose_composer":
            model = LearnedPoseComposer(hidden_size)
        else:  # The exact method set is checked above; retain an explicit defensive branch.
            raise ValueError(f"unknown selected synthetic model: {model_name}")
        _validate_checkpoint_state(
            checkpoint_root / f"seed-{seed}_{model_name}.pt",
            expected_state=model.state_dict(),
        )

    history_required = {
        "seed",
        "model",
        "candidate_index",
        "epoch",
        "train_loss",
        "validation_loss",
        "is_best",
        "selected",
    }
    missing_history = history_required - set(history)
    if missing_history:
        raise ValueError(f"synthetic training history is missing: {sorted(missing_history)}")
    _validate_finite(history, ("train_loss", "validation_loss"), "synthetic history")
    _validate_nonnegative(history, ("train_loss", "validation_loss"), "synthetic history")
    if history.duplicated(["seed", "model", "candidate_index", "epoch"]).any():
        raise ValueError("synthetic training history contains duplicate epochs")
    metadata_index = metadata.set_index(["seed", "model", "candidate_index"])
    for key, group in history.groupby(["seed", "model", "candidate_index"], observed=True):
        if key not in metadata_index.index:
            raise ValueError("synthetic history contains an unknown candidate")
        metadata_row = metadata_index.loc[key]
        epochs_trained = int(metadata_row["epochs_trained"])
        actual_epochs = np.sort(group["epoch"].to_numpy(dtype=np.int64))
        if not np.array_equal(actual_epochs, np.arange(epochs_trained + 1)):
            raise ValueError("synthetic history epochs are not complete and contiguous")
        if group["selected"].astype(bool).nunique() != 1 or bool(group["selected"].iloc[0]) != bool(
            metadata_row["selected"]
        ):
            raise ValueError("synthetic history selected flag differs from metadata")
        best_loss = float(group["validation_loss"].min())
        if not np.isclose(best_loss, metadata_row["best_validation_loss"], atol=1e-7):
            raise ValueError("synthetic history does not contain the reported best validation loss")
        best_epoch = int(metadata_row["best_epoch"])
        if best_epoch not in set(group.loc[group["is_best"].astype(bool), "epoch"]):
            raise ValueError("synthetic best epoch is not marked as a best checkpoint")
    if len(history.groupby(["seed", "model", "candidate_index"], observed=True)) != len(
        expected_keys
    ):
        raise ValueError("synthetic history omits candidate histories")
    return {
        "candidate_rows": int(len(metadata)),
        "history_rows": int(len(history)),
        "selected_rows": int(len(selected_rows)),
        "checkpoint_files": len(expected_checkpoints),
    }


def _validate_vision_semantics(
    records: pd.DataFrame,
    *,
    runtime: dict[str, Any],
    schedule: tuple[tuple[str, int], ...],
) -> None:
    expected = {**VISION_PERMUTATION_CONDITIONS, **VISION_CONTROL_CONDITIONS}
    for evaluation_condition, (condition, velocity) in expected.items():
        selected = records.loc[records["evaluation_condition"] == evaluation_condition]
        if set(selected["condition"]) != {condition}:
            raise ValueError(f"vision condition mapping is wrong for {evaluation_condition}")
        if set(selected["velocity_regime"]) != {velocity}:
            raise ValueError(f"vision velocity mapping is wrong for {evaluation_condition}")
    if set(records["pose_frame"]) != {"absolute_canvas"}:
        raise ValueError("vision pose metrics must use the absolute_canvas frame")
    if not records["digit_label"].between(0, 9).all():
        raise ValueError("vision digit labels must lie in [0, 9]")
    if not records["base_index"].between(0, 9_999).all():
        raise ValueError("vision base indices must come from the official 10,000-image test set")
    for schedule_index, (evaluation_condition, length) in enumerate(schedule):
        selected = records.loc[
            (records["evaluation_condition"] == evaluation_condition)
            & (records["sequence_length"] == length)
        ]
        for seed in set(selected["seed"]):
            expected_seed = int(seed) * 1_000_003 + schedule_index * 10_007 + length
            seed_rows = selected.loc[selected["seed"] == seed]
            if set(seed_rows["sample_seed"]) != {expected_seed}:
                raise ValueError("vision sample seed differs from the frozen derivation")
    oracle = records.loc[records["link_tier"] == "oracle_link"]
    learned = records.loc[records["link_tier"] == "learned_link"]
    if set(oracle["device"]) != {"cpu"} or set(oracle["pose_dtype"]) != {"float64"}:
        raise ValueError("vision oracle links must retain CPU float64 precision")
    if set(learned["device"]) != {runtime["device"]} or set(learned["pose_dtype"]) != {"float32"}:
        raise ValueError("vision learned links do not match the resolved encoder runtime")


def _validate_vision_decomposition(records: pd.DataFrame) -> None:
    pairing = records.groupby(
        ["seed", "evaluation_condition", "sequence_length", "link_tier", "sequence_id"],
        observed=True,
        sort=False,
    )
    shared_columns = [
        "device",
        "pose_dtype",
        *(f"link_propagation_{metric}" for metric in POSE_METRIC_COLUMNS),
    ]
    if pairing[shared_columns].nunique(dropna=False).gt(1).any(axis=1).any():
        raise ValueError("vision methods do not share link-propagation diagnostics")
    scan = records.loc[records["method"] == "lie_scan"]
    aggregation_columns = [f"aggregation_{metric}" for metric in POSE_METRIC_COLUMNS]
    if float(scan[aggregation_columns].to_numpy(dtype=np.float64).max()) > 1e-7:
        raise ValueError("vision Lie-Scan aggregation diagnostics are not numerically zero")
    for metric in POSE_METRIC_COLUMNS:
        if not np.allclose(
            scan[metric],
            scan[f"link_propagation_{metric}"],
            atol=1e-7,
            rtol=1e-6,
        ):
            raise ValueError("vision Lie-Scan total error differs from link propagation error")
    oracle_scan = scan.loc[scan["link_tier"] == "oracle_link"]
    if float(oracle_scan[list(POSE_METRIC_COLUMNS)].to_numpy(dtype=np.float64).max()) > 1e-10:
        raise ValueError("vision oracle-link Lie-Scan does not match independent pose targets")
    serial = records.loc[records["method"] == "serial"]
    for tier, tolerance in (("oracle_link", 1e-10), ("learned_link", 1e-4)):
        selected = serial.loc[serial["link_tier"] == tier]
        if float(selected[aggregation_columns].to_numpy(dtype=np.float64).max()) > tolerance:
            raise ValueError(f"vision serial aggregation differs from Lie-Scan for {tier}")
    oracle_serial = serial.loc[serial["link_tier"] == "oracle_link"]
    if float(oracle_serial[list(POSE_METRIC_COLUMNS)].to_numpy(dtype=np.float64).max()) > 1e-10:
        raise ValueError("vision oracle-link serial composition does not match pose targets")


def _validate_encoder_covariance(
    covariance: pd.DataFrame,
    *,
    seeds: tuple[int, ...],
    protocol: dict[str, Any],
    runtime: dict[str, Any],
) -> dict[str, int]:
    covariance_protocol = protocol["encoder_covariance"]
    conditions = covariance_protocol["conditions"]
    sequence_count = int(covariance_protocol["test_sequences"])
    _require_equal(
        runtime.get("encoder_covariance_sequences_per_condition"),
        sequence_count,
        "encoder covariance sequence count",
    )
    _require_equal(
        runtime.get("encoder_covariance_conditions"),
        conditions,
        "encoder covariance conditions",
    )
    _require_equal(
        runtime.get("encoder_covariance_frame_change_rotation_range_degrees"),
        covariance_protocol["frame_change_rotation_range_degrees"],
        "encoder covariance rotation range",
    )
    _require_equal(
        runtime.get("encoder_covariance_frame_change_translation_range"),
        covariance_protocol["frame_change_translation_range"],
        "encoder covariance translation range",
    )
    condition_keys = [(item["name"], int(item["sequence_length"])) for item in conditions]
    if len(condition_keys) != len(set(condition_keys)):
        raise ValueError("encoder covariance condition names and lengths must be unique")
    expected_groups = {
        (seed, name, length, tier)
        for seed, (name, length), tier in product(seeds, condition_keys, VISION_LINK_TIERS)
    }
    report = validate_result_table(
        covariance,
        group_columns=("seed", "evaluation_condition", "sequence_length", "link_tier"),
        expected_groups=expected_groups,
        rows_per_group=sequence_count,
        key_columns=(
            "seed",
            "evaluation_condition",
            "sequence_length",
            "link_tier",
            "sequence_id",
        ),
        finite_columns=COVARIANCE_METRICS,
        pairing_columns=("seed", "evaluation_condition", "sequence_length", "sequence_id"),
        pair_member_columns=("link_tier",),
        expected_pair_members={(tier,) for tier in VISION_LINK_TIERS},
        shared_columns=(
            "sample_seed",
            "frame_seed",
            "base_index",
            "digit_label",
            "condition",
            "velocity_regime",
            "raster_path_mse",
            "raster_final_mse",
            "raster_path_relative_residual",
            "raster_final_relative_residual",
        ),
    )
    _validate_exact_sequence_ids(
        covariance,
        group_columns=("seed", "evaluation_condition", "sequence_length", "link_tier"),
        count=sequence_count,
    )
    _validate_nonnegative(covariance, COVARIANCE_METRICS, "encoder covariance metrics")
    for condition_index, specification in enumerate(conditions):
        selected = covariance.loc[
            (covariance["evaluation_condition"] == specification["name"])
            & (covariance["sequence_length"] == int(specification["sequence_length"]))
        ]
        if set(selected["condition"]) != {specification["program"]}:
            raise ValueError("encoder covariance program differs from the frozen condition")
        if set(selected["velocity_regime"]) != {specification["velocity_regime"]}:
            raise ValueError("encoder covariance velocity differs from the frozen condition")
        for seed in seeds:
            seed_rows = selected.loc[selected["seed"] == seed]
            length = int(specification["sequence_length"])
            expected_sample_seed = seed * 3_000_017 + condition_index * 30_013 + length
            expected_frame_seed = seed * 4_000_037 + condition_index * 40_009 + length
            if set(seed_rows["sample_seed"]) != {expected_sample_seed} or set(
                seed_rows["frame_seed"]
            ) != {expected_frame_seed}:
                raise ValueError("encoder covariance seeds differ from the frozen derivation")
    if set(covariance["pose_frame"]) != {"relative_dynamic_frame"}:
        raise ValueError("encoder covariance pose frame must be relative_dynamic_frame")
    if set(covariance["raster_comparison"]) != {"single_rewarp_vs_direct_source_render"}:
        raise ValueError("encoder covariance raster comparison is not the frozen diagnostic")
    if not covariance["digit_label"].between(0, 9).all():
        raise ValueError("encoder covariance digit labels must lie in [0, 9]")
    if not covariance["base_index"].between(0, 9_999).all():
        raise ValueError("encoder covariance base indices must come from official-test MNIST")
    oracle = covariance.loc[covariance["link_tier"] == "oracle_link"]
    learned = covariance.loc[covariance["link_tier"] == "learned_link"]
    if set(oracle["device"]) != {"cpu"} or set(oracle["pose_dtype"]) != {"float64"}:
        raise ValueError("encoder covariance oracle tier must retain CPU float64 precision")
    if set(learned["device"]) != {runtime["device"]} or set(learned["pose_dtype"]) != {"float32"}:
        raise ValueError("encoder covariance learned tier differs from the encoder runtime")
    oracle_max = float(oracle[list(COVARIANCE_POSE_METRIC_COLUMNS)].to_numpy().max())
    if oracle_max > 1e-10:
        raise ValueError("oracle dynamic-frame covariance exceeds the 1e-10 numerical tolerance")
    return report


def _validate_link_diagnostics(
    diagnostics: pd.DataFrame,
    *,
    seeds: tuple[int, ...],
    pair_count: int,
) -> dict[str, int]:
    regimes = ("mnist_train", "mnist_extrapolation")
    expected_groups = {(seed, regime) for seed, regime in product(seeds, regimes)}
    report = validate_result_table(
        diagnostics,
        group_columns=("seed", "velocity_regime"),
        expected_groups=expected_groups,
        rows_per_group=pair_count,
        key_columns=("seed", "velocity_regime", "pair_id"),
        finite_columns=DIAGNOSTIC_METRICS,
    )
    _validate_exact_sequence_ids(
        diagnostics,
        group_columns=("seed", "velocity_regime"),
        count=pair_count,
        id_column="pair_id",
    )
    _validate_nonnegative(
        diagnostics,
        (
            "initial_radius",
            "link_rotation_error_rad",
            "link_translation_error",
            "link_landmark_rmse",
            "previous_retained_mass",
            "next_retained_mass",
        ),
        "link diagnostics",
    )
    if not set(diagnostics["primitive"]).issubset({"rotation", "translation"}):
        raise ValueError("link diagnostics contain an unknown primitive")
    primitive_counts = diagnostics.groupby(
        ["seed", "velocity_regime", "primitive"], observed=True
    ).size()
    for seed, regime in expected_groups:
        for primitive in ("rotation", "translation"):
            if (seed, regime, primitive) not in primitive_counts:
                raise ValueError("each diagnostic cell must contain both primitive types")
    shared = diagnostics.groupby(["seed", "pair_id"], observed=True)[
        ["base_index", "digit_label"]
    ].nunique(dropna=False)
    if shared.gt(1).any(axis=1).any():
        raise ValueError("link diagnostic regimes do not use the same test images")
    if not diagnostics["digit_label"].between(0, 9).all():
        raise ValueError("link diagnostic digit labels must lie in [0, 9]")
    if not diagnostics["base_index"].between(0, 9_999).all():
        raise ValueError("link diagnostic base indices must come from official-test MNIST")
    return report


def _validate_vision_checkpoints(root: Path, *, seeds: tuple[int, ...]) -> dict[str, int]:
    checkpoint_root = root / "checkpoints"
    expected_files = {f"seed-{seed}_encoder.pt" for seed in seeds}
    actual_files = {
        path.name
        for path in checkpoint_root.glob("*.pt")
        if path.is_file() and not path.name.startswith("._")
    }
    if actual_files != expected_files:
        raise ValueError(
            "vision checkpoints differ from the final seed grid; "
            f"missing={sorted(expected_files - actual_files)}, "
            f"extra={sorted(actual_files - expected_files)}"
        )
    expected_state = PairTransitionEncoder().state_dict()
    for filename in expected_files:
        _validate_checkpoint_state(checkpoint_root / filename, expected_state=expected_state)
    return {"checkpoint_files": len(expected_files)}


def _validate_checkpoint_state(
    path: Path,
    *,
    expected_state: dict[str, torch.Tensor],
) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"checkpoint is missing or empty: {path}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"checkpoint is not a loadable weights-only state dict: {path}") from error
    if not isinstance(state, dict) or set(state) != set(expected_state):
        raise ValueError(f"checkpoint state keys differ from the expected architecture: {path}")
    for name, expected in expected_state.items():
        value = state[name]
        if not isinstance(value, torch.Tensor) or value.shape != expected.shape:
            raise ValueError(f"checkpoint tensor {name!r} has the wrong shape: {path}")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"checkpoint tensor {name!r} contains non-finite values: {path}")


def _validate_mnist_dataset_records(root: Path) -> dict[str, int]:
    splits = pd.read_csv(root / "mnist_split_indices.csv.gz")
    manifest = _read_json_mapping(root / "dataset_manifest.json")
    required = {"subset", "official_partition", "official_index", "digit_label"}
    missing = required - set(splits)
    if missing:
        raise ValueError(f"MNIST split table is missing columns: {sorted(missing)}")
    expected_counts = {"train": 50_000, "validation": 10_000, "test": 10_000}
    actual_counts = splits.groupby("subset", observed=True).size().to_dict()
    if actual_counts != expected_counts:
        raise ValueError(f"MNIST split counts are wrong: {actual_counts}")
    if splits.duplicated(["subset", "official_index"]).any():
        raise ValueError("MNIST split table contains duplicate official indices")
    train = set(splits.loc[splits["subset"] == "train", "official_index"])
    validation = set(splits.loc[splits["subset"] == "validation", "official_index"])
    test = set(splits.loc[splits["subset"] == "test", "official_index"])
    if train & validation or len(train | validation) != 60_000 or test != set(range(10_000)):
        raise ValueError("MNIST split indices do not partition the official datasets")
    if set(splits.loc[splits["subset"].isin(("train", "validation")), "official_partition"]) != {
        "train"
    }:
        raise ValueError("MNIST train/validation rows have the wrong official partition")
    if set(splits.loc[splits["subset"] == "test", "official_partition"]) != {"test"}:
        raise ValueError("MNIST test rows have the wrong official partition")
    if not splits["digit_label"].between(0, 9).all():
        raise ValueError("MNIST split labels must lie in [0, 9]")
    hash_fields = {
        "train": "train_base_indices_sha256",
        "validation": "validation_base_indices_sha256",
        "test": "test_base_indices_sha256",
    }
    for subset, field in hash_fields.items():
        values = splits.loc[splits["subset"] == subset, "official_index"].to_numpy(dtype=np.int64)
        digest = hashlib.sha256(values.tobytes()).hexdigest()
        if manifest.get(field) != digest:
            raise ValueError(f"dataset manifest has the wrong {subset} index hash")
    if manifest.get("dataset") != "torchvision.datasets.MNIST" or manifest.get("split_seed") != 0:
        raise ValueError("dataset manifest identifies the wrong MNIST source or split seed")
    raw_files = manifest.get("raw_files")
    if not isinstance(raw_files, list) or len(raw_files) < 4:
        raise ValueError("dataset manifest must inventory the downloaded MNIST raw files")
    raw_paths: set[str] = set()
    for record in raw_files:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("path"), str)
            or not isinstance(record.get("bytes"), int)
            or record["bytes"] <= 0
            or not isinstance(record.get("sha256"), str)
            or len(record["sha256"]) != 64
        ):
            raise ValueError("dataset manifest contains a malformed raw-file record")
        raw_paths.add(record["path"])
    if len(raw_paths) != len(raw_files):
        raise ValueError("dataset manifest contains duplicate raw-file paths")
    return {f"{name}_rows": count for name, count in expected_counts.items()}


def _validate_encoder_history(
    root: Path,
    *,
    seeds: tuple[int, ...],
    protocol: dict[str, Any],
) -> dict[str, int]:
    history = pd.read_csv(root / "encoder_history.csv")
    metrics = (
        "train_loss",
        "validation_loss",
        "validation_rotation_error_rad",
        "validation_translation_error",
    )
    required = {"seed", "epoch", *metrics}
    missing = required - set(history)
    if missing:
        raise ValueError(f"encoder history is missing columns: {sorted(missing)}")
    if set(history["seed"]) != set(seeds):
        raise ValueError("encoder history does not contain exactly the final seeds")
    if history.duplicated(["seed", "epoch"]).any():
        raise ValueError("encoder history contains duplicate epochs")
    _validate_finite(history, metrics, "encoder history")
    _validate_nonnegative(history, metrics, "encoder history")
    max_epochs = int(protocol["max_epochs"])
    patience = int(protocol["patience"])
    per_seed: dict[str, int] = {}
    for seed, group in history.groupby("seed", sort=True):
        epochs = np.sort(group["epoch"].to_numpy(dtype=np.int64))
        if not np.array_equal(epochs, np.arange(1, len(group) + 1)) or len(group) > max_epochs:
            raise ValueError("encoder history epochs are not complete and contiguous")
        if len(group) < max_epochs:
            ordered = group.sort_values("epoch")
            losses = ordered["validation_loss"].to_numpy(dtype=np.float64)
            best_before_tail = np.minimum.accumulate(losses)
            final_best_index = int(np.argmin(best_before_tail))
            if len(losses) - final_best_index - 1 < patience:
                raise ValueError(
                    "encoder history stops before the configured patience is exhausted"
                )
        per_seed[str(int(seed))] = int(len(group))
    return per_seed


def _validate_exact_sequence_ids(
    frame: pd.DataFrame,
    *,
    group_columns: tuple[str, ...],
    count: int,
    id_column: str = "sequence_id",
) -> None:
    expected = np.arange(count, dtype=np.int64)
    for group_key, group in frame.groupby(list(group_columns), sort=False, observed=True):
        try:
            actual = np.sort(group[id_column].to_numpy(dtype=np.int64))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{id_column} must contain integer identifiers") from error
        if not np.array_equal(actual, expected):
            raise ValueError(f"group {group_key!r} does not contain ordered IDs 0..{count - 1}")


def _validate_iou(records: pd.DataFrame) -> None:
    columns = [column for column in IMAGE_METRIC_COLUMNS if column.endswith("foreground_iou")]
    values = records[columns].to_numpy(dtype=np.float64)
    if (values < 0.0).any() or (values > 1.0).any():
        raise ValueError("vision IoU metrics must lie in [0, 1]")


def _validate_allowed_values(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    allowed: list[float],
    label: str,
) -> None:
    values = frame[list(columns)].to_numpy(dtype=np.float64).reshape(-1, 1)
    support = np.asarray(allowed, dtype=np.float64).reshape(1, -1)
    in_support = np.isclose(values, support, atol=1e-10, rtol=0.0).any(axis=1)
    if support.size == 0 or not in_support.all():
        raise ValueError(f"{label} contain values outside the frozen support")


def _validate_finite(frame: pd.DataFrame, columns: tuple[str, ...], label: str) -> None:
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")
    try:
        values = frame[list(columns)].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be numeric") from error
    if not np.isfinite(values).all():
        raise ValueError(f"{label} contain null or non-finite values")


def _validate_nonnegative(frame: pd.DataFrame, columns: tuple[str, ...], label: str) -> None:
    _validate_finite(frame, columns, label)
    if (frame[list(columns)].to_numpy(dtype=np.float64) < 0.0).any():
        raise ValueError(f"{label} contain negative values")


def _read_json_mapping(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read JSON object: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"cannot read YAML object: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"expected a YAML object in {path}")
    return value


def _require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label} differs from the frozen protocol: {actual!r} != {expected!r}")


def _top_level_differences(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    return sorted(key for key in set(left) | set(right) if left.get(key) != right.get(key))
