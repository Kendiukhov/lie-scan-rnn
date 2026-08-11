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

from lie_scan.calibration import GATE_SPECIFICATION, recompute_calibration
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
VISION_ANALYTIC_METHODS = tuple(STANDARD_AGGREGATORS)
VISION_METHODS = (*VISION_ANALYTIC_METHODS, *LEARNED_METHODS)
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
    "interior_magnitude": ("even", "mnist_interior"),
    "odd_interior_path": ("odd", "mnist_interior"),
    "magnitude_extrapolation": ("even", "mnist_extrapolation"),
    "odd_magnitude_extrapolation": ("odd", "mnist_extrapolation"),
}
VISION_CONTROL_CONDITIONS = {
    "commutator": ("commutator", "mnist_train"),
    "rotation_control": ("rotation", "mnist_train"),
    "translation_control": ("translation", "mnist_train"),
}
VISION_LINK_TIERS = ("oracle_link", "learned_link")


def _device_matches_runtime(observed: object, expected: object) -> bool:
    """Compare device records while treating an omitted accelerator index as device zero.

    PyTorch may stringify a requested ``mps`` or ``cuda`` device as ``mps:0`` or ``cuda:0`` once
    tensors are materialized.  An explicit nonzero runtime index remains strict.
    """

    try:
        observed_device = torch.device(str(observed))
        expected_device = torch.device(str(expected))
    except (RuntimeError, ValueError):
        return False
    if observed_device.type != expected_device.type:
        return False
    if expected_device.index is None:
        return observed_device.index in (None, 0)
    return observed_device.index == expected_device.index


def _vision_methods_for_tier(link_tier: str) -> tuple[str, ...]:
    """Return the frozen method set for one visual link tier."""

    if link_tier == "oracle_link":
        return VISION_ANALYTIC_METHODS
    if link_tier == "learned_link":
        return VISION_METHODS
    raise ValueError(f"unknown visual link tier: {link_tier!r}")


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
    "aggregator_dataset_provenance.csv.gz",
    "aggregator_training_metadata.csv",
    "aggregator_training_history.csv.gz",
    "aggregator_selected_configs.json",
    "mnist_split_indices.csv.gz",
    "dataset_manifest.json",
    "environment.json",
)
CALIBRATION_REQUIRED_FILES = (
    "resolved_config.json",
    "environment.json",
    "dataset_manifest.json",
    "mnist_split_indices.csv.gz",
    "encoder_history.csv",
    "primitive_diagnostics.csv.gz",
    "calibration_metrics.json",
    "gate_report.json",
    "checkpoints/seed-904_encoder.pt",
)
CALIBRATION_SEED = 904
CALIBRATION_FOLLOW_UP_AMENDMENT = {
    "status": "prespecified_single_final_follow_up_after_no_go",
    "predecessor_seed": 903,
    "follow_up_seed": CALIBRATION_SEED,
    "follow_up_design": "fresh_disjoint_one_shot_seed",
    "is_single_final_calibration": True,
    "failure_policy": "stop_without_further_seed_or_threshold_changes",
    "predecessor_decision": "no_go",
    "predecessor_failed_gates": [
        "training_not_still_improving_at_limit",
        "translation_edge_position_degradation",
    ],
    "changed_fields": {"max_epochs": {"before": 40, "after": 80}},
}
CALIBRATION_PAIR_CONFIG_FIELDS = (
    "canvas_size",
    "train_pairs_per_epoch",
    "validation_pairs",
    "pair_train_rotation_range_degrees",
    "pair_train_translation_range",
    "encoder_initial_translation",
    "rotation_loss_scale_degrees",
    "translation_loss_scale",
    "batch_size",
    "max_epochs",
    "patience",
    "learning_rate",
)
CALIBRATION_CODE_PATHS = (
    "scripts/calibrate_vision_encoder.py",
    "src/lie_scan/calibration.py",
    "src/lie_scan/groups.py",
    "src/lie_scan/metrics.py",
    "src/lie_scan/vision.py",
    "src/lie_scan/vision_experiment.py",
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
ANALYSIS_NO_GO_REQUIRED_FILES = (
    "validation_report.json",
    "synthetic_summary.csv",
    "synthetic_adjacent_summary.csv",
    "synthetic_radius_summary.csv",
    "primary_synthetic_effects.json",
    "calibration_summary.json",
)
CALIBRATION_NO_GO_FAILED_GATES = ("translation_edge_position_degradation",)
NO_GO_OFFICIAL_TEST_SCOPE = "reported_calibration_and_final_evidential_visual_runner"
NO_GO_VISUAL_SEQUENCE_EVALUATION = "not_run_by_prespecified_stopping_rule"
NO_GO_INFERENCE_NOTE = (
    "The false official-test-loading and not-run sequence-evaluation fields apply only "
    "to the reported development calibration and final evidential visual runner. The "
    "retained gate-bypassing smoke at artifacts/runs/vision_checkpoint_smoke_v2 did load "
    "official-test data, but it is non-evidential, excluded from this analysis, and "
    "contributes no metrics."
)


def no_go_visual_evidence_provenance() -> dict[str, Any]:
    """Return the explicit scope boundary for the stopped visual pilot."""

    return {
        "reported_evidence": {
            "scope": NO_GO_OFFICIAL_TEST_SCOPE,
            "official_test_loaded": False,
            "visual_sequence_evaluation": NO_GO_VISUAL_SEQUENCE_EVALUATION,
        },
        "excluded_retained_smoke": {
            "relative_path": "artifacts/runs/vision_checkpoint_smoke_v2",
            "included_in_analysis": False,
            "official_test_loaded": True,
            "evidential_status": "non_evidential",
            "protocol_status": "gate_bypassing_smoke",
        },
    }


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
class ValidatedNoGoInputs:
    """Validated synthetic and development-calibration evidence for stopped vision work."""

    synthetic: pd.DataFrame
    synthetic_adjacent: pd.DataFrame
    calibration_metrics: dict[str, Any]
    calibration_gate_report: dict[str, Any]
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
    calibration_report = _validate_vision_calibration_binding(
        vision_provenance,
        config_path=supplied_config_path,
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
            "calibration": calibration_report,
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


def validate_no_go_inputs(
    synthetic_root: str | Path,
    calibration_root: str | Path,
    *,
    config_path: str | Path,
) -> ValidatedNoGoInputs:
    """Validate the final synthetic run and the prespecified seed-904 visual stop."""

    synthetic_path = Path(synthetic_root).resolve()
    calibration_path = Path(calibration_root).resolve()
    supplied_config_path = Path(config_path).resolve()
    if synthetic_path == calibration_path:
        raise ValueError("synthetic and calibration artifacts must be distinct directories")

    synthetic_provenance = _validate_run_provenance(
        synthetic_path,
        kind="synthetic",
        required_files=SYNTHETIC_REQUIRED_FILES,
        config_path=supplied_config_path,
    )
    current_config = _read_yaml_mapping(supplied_config_path)
    config_compatibility = _validate_synthetic_only_config(
        current=current_config,
        synthetic=synthetic_provenance.recorded_config,
    )
    calibration_report = validate_calibration_no_go_artifact(
        calibration_path,
        config_path=supplied_config_path,
        require_clean_worktree=True,
    )

    synthetic = pd.read_csv(synthetic_path / "per_sequence.csv.gz")
    synthetic_adjacent = pd.read_csv(synthetic_path / "adjacent_swap.csv.gz")
    synthetic_report = _validate_synthetic_run(
        synthetic_path,
        synthetic,
        synthetic_adjacent,
        synthetic_provenance.resolved,
    )
    calibration_metrics = _read_json_mapping(calibration_path / "calibration_metrics.json")
    calibration_gate_report = _read_json_mapping(calibration_path / "gate_report.json")
    report: dict[str, Any] = {
        "schema_version": 2,
        "status": "validated",
        "analysis_mode": "calibration_no_go",
        "config_path": str(supplied_config_path),
        "config_sha256": sha256_file(supplied_config_path),
        "config_compatibility": config_compatibility,
        "official_test_loaded": False,
        "official_test_scope": NO_GO_OFFICIAL_TEST_SCOPE,
        "visual_sequence_evaluation": NO_GO_VISUAL_SEQUENCE_EVALUATION,
        "visual_evidence_provenance": no_go_visual_evidence_provenance(),
        "synthetic_input": {
            "root": str(synthetic_path),
            "complete_sha256": synthetic_provenance.complete_sha256,
            **synthetic_report,
        },
        "calibration_input": calibration_report,
        "tolerances": {
            "float32_scan_serial_max_abs": 1e-4,
            "float64_scan_serial_max_abs": 1e-10,
            "calibration_csv_recompute_rtol": 5e-7,
            "calibration_csv_recompute_atol": 1e-9,
        },
    }
    return ValidatedNoGoInputs(
        synthetic=synthetic,
        synthetic_adjacent=synthetic_adjacent,
        calibration_metrics=calibration_metrics,
        calibration_gate_report=calibration_gate_report,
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


def validate_no_go_analysis_inputs(
    analysis_root: str | Path,
    *,
    synthetic_root: str | Path,
    calibration_root: str | Path,
) -> dict[str, Any]:
    """Bind a stopped-vision analysis to exact synthetic and calibration sentinels."""

    analysis_path = Path(analysis_root)
    validate_complete_artifact(synthetic_root, required_files=SYNTHETIC_REQUIRED_FILES)
    validate_complete_artifact(calibration_root, required_files=CALIBRATION_REQUIRED_FILES)
    complete = validate_complete_artifact(
        analysis_path,
        required_files=ANALYSIS_NO_GO_REQUIRED_FILES,
    )
    if (
        complete.get("analysis_mode") != "calibration_no_go"
        or complete.get("official_test_loaded") is not False
        or complete.get("official_test_scope") != NO_GO_OFFICIAL_TEST_SCOPE
        or complete.get("visual_sequence_evaluation") != NO_GO_VISUAL_SEQUENCE_EVALUATION
    ):
        raise ValueError("analysis completion sentinel does not record the no-go stop")
    if complete.get("visual_evidence_provenance") != no_go_visual_evidence_provenance():
        raise ValueError("analysis completion sentinel has invalid visual evidence provenance")
    report = _read_json_mapping(analysis_path / "validation_report.json")
    expected_metadata = {
        "schema_version": 2,
        "status": "validated",
        "analysis_mode": "calibration_no_go",
        "official_test_loaded": False,
        "official_test_scope": NO_GO_OFFICIAL_TEST_SCOPE,
        "visual_sequence_evaluation": NO_GO_VISUAL_SEQUENCE_EVALUATION,
    }
    for field, expected_value in expected_metadata.items():
        if report.get(field) != expected_value:
            raise ValueError(f"no-go analysis report has invalid {field!r}")
    if report.get("visual_evidence_provenance") != no_go_visual_evidence_provenance():
        raise ValueError("no-go analysis report has invalid visual evidence provenance")
    expected_digests = {
        "synthetic_input": sha256_file(Path(synthetic_root) / "COMPLETE.json"),
        "calibration_input": sha256_file(Path(calibration_root) / "COMPLETE.json"),
    }
    for key, digest in expected_digests.items():
        entry = report.get(key)
        if not isinstance(entry, dict) or entry.get("complete_sha256") != digest:
            raise ValueError(f"analysis is not bound to the supplied {key.replace('_', ' ')}")
    calibration_entry = report.get("calibration_input")
    if (
        not isinstance(calibration_entry, dict)
        or calibration_entry.get("gate_decision") != "no_go"
        or tuple(calibration_entry.get("failed_gates", ())) != CALIBRATION_NO_GO_FAILED_GATES
        or calibration_entry.get("passed_gates") != 21
        or calibration_entry.get("total_gates") != 22
    ):
        raise ValueError("analysis validation report does not bind the exact calibration no-go")
    calibration_summary = _read_json_mapping(analysis_path / "calibration_summary.json")
    if (
        calibration_summary.get("decision") != "no_go"
        or tuple(calibration_summary.get("failed_gates", ())) != CALIBRATION_NO_GO_FAILED_GATES
        or calibration_summary.get("passed_gates") != 21
        or calibration_summary.get("total_gates") != 22
        or calibration_summary.get("official_test_loaded") is not False
        or calibration_summary.get("official_test_scope") != NO_GO_OFFICIAL_TEST_SCOPE
        or calibration_summary.get("visual_sequence_evaluation") != NO_GO_VISUAL_SEQUENCE_EVALUATION
        or calibration_summary.get("inference_note") != NO_GO_INFERENCE_NOTE
        or calibration_summary.get("calibration_complete_sha256")
        != expected_digests["calibration_input"]
    ):
        raise ValueError("analysis calibration summary differs from its validated no-go input")
    if calibration_summary.get("visual_evidence_provenance") != no_go_visual_evidence_provenance():
        raise ValueError("analysis calibration summary has invalid visual evidence provenance")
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


def _validate_synthetic_only_config(
    *, current: dict[str, Any], synthetic: dict[str, Any]
) -> dict[str, list[str]]:
    """Allow only the separately audited MNIST amendment after a synthetic run."""

    shared_fields = (
        "schema_version",
        "project",
        "seeds",
        "device",
        "dtype",
        "statistics",
    )
    for field in shared_fields:
        if current.get(field) != synthetic.get(field):
            raise ValueError(f"shared config field {field!r} differs from the synthetic run")
    if current.get("synthetic") != synthetic.get("synthetic"):
        raise ValueError("current synthetic protocol differs from the synthetic run")
    differences = _top_level_differences(current, synthetic)
    unexpected = set(differences) - {"mnist"}
    if unexpected:
        raise ValueError(
            "current config changes affect unapproved top-level paths; "
            f"synthetic={sorted(unexpected)}"
        )
    return {"synthetic_recorded_top_level_differences": differences}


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


def validate_calibration_artifact(
    root: str | Path,
    *,
    config_path: str | Path,
    consumer_revision: str | None = None,
    expected_complete_sha256: str | None = None,
    require_clean_worktree: bool = False,
) -> dict[str, Any]:
    """Recompute and bind an all-gates-go seed-904 calibration before vision use."""

    return _validate_calibration_artifact(
        root,
        config_path=config_path,
        consumer_revision=consumer_revision,
        expected_complete_sha256=expected_complete_sha256,
        require_clean_worktree=require_clean_worktree,
        expected_decision="go",
        expected_failed_gates=(),
    )


def validate_calibration_no_go_artifact(
    root: str | Path,
    *,
    config_path: str | Path,
    consumer_revision: str | None = None,
    expected_complete_sha256: str | None = None,
    require_clean_worktree: bool = False,
) -> dict[str, Any]:
    """Recompute and bind the exact prespecified seed-904 no-go outcome."""

    return _validate_calibration_artifact(
        root,
        config_path=config_path,
        consumer_revision=consumer_revision,
        expected_complete_sha256=expected_complete_sha256,
        require_clean_worktree=require_clean_worktree,
        expected_decision="no_go",
        expected_failed_gates=CALIBRATION_NO_GO_FAILED_GATES,
    )


def _validate_calibration_artifact(
    root: str | Path,
    *,
    config_path: str | Path,
    consumer_revision: str | None,
    expected_complete_sha256: str | None,
    require_clean_worktree: bool,
    expected_decision: str,
    expected_failed_gates: tuple[str, ...],
) -> dict[str, Any]:
    """Perform common provenance and row-level checks for one expected decision."""

    calibration_root = Path(root).resolve()
    complete = validate_complete_artifact(
        calibration_root,
        required_files=CALIBRATION_REQUIRED_FILES,
    )
    complete_sha256 = sha256_file(calibration_root / "COMPLETE.json")
    if expected_complete_sha256 is not None and complete_sha256 != expected_complete_sha256:
        raise ValueError("calibration COMPLETE SHA-256 differs from the recorded vision binding")
    if expected_decision == "go" and complete.get("gate_decision") != "go":
        raise ValueError("calibration artifact does not contain an all-gates go decision")
    if expected_decision == "no_go" and complete.get("gate_decision") != "no_go":
        raise ValueError("calibration artifact does not contain the expected no-go decision")
    stored_metrics = _read_json_mapping(calibration_root / "calibration_metrics.json")
    stored_gate_report = _read_json_mapping(calibration_root / "gate_report.json")

    resolved = _read_json_mapping(calibration_root / "resolved_config.json")
    environment = _read_json_mapping(calibration_root / "environment.json")
    source_config = resolved.get("source_config")
    runtime = resolved.get("runtime")
    gate_specification = resolved.get("gate_specification")
    follow_up_amendment = resolved.get("follow_up_amendment")
    if (
        not isinstance(source_config, dict)
        or not isinstance(runtime, dict)
        or gate_specification != GATE_SPECIFICATION
        or follow_up_amendment != CALIBRATION_FOLLOW_UP_AMENDMENT
    ):
        raise ValueError("calibration resolved config omits the exact frozen gates or amendment")
    expected_runtime = {
        "seed": CALIBRATION_SEED,
        "dtype": "float32",
        "split_seed": 0,
        "train_size": 50_000,
        "validation_size": 10_000,
        "diagnostic_pairs_per_primitive": 2_048,
        "max_epochs": 80,
        "patience": 6,
        "weight_decay": 0.0,
        "min_delta": 0.0,
    }
    for field, expected in expected_runtime.items():
        _require_equal(runtime.get(field), expected, f"calibration runtime {field}")
    if not isinstance(runtime.get("device"), str) or not runtime["device"]:
        raise ValueError("calibration runtime has no device")

    supplied_config_path = Path(config_path).resolve()
    repository = supplied_config_path.parents[1]
    current_config = _read_yaml_mapping(supplied_config_path)
    for config_name, calibration_config in (
        ("recorded", source_config),
        ("current", current_config),
    ):
        mnist = calibration_config.get("mnist")
        if not isinstance(mnist, dict):
            raise ValueError(f"{config_name} calibration config has no MNIST section")
        for field in CALIBRATION_PAIR_CONFIG_FIELDS:
            _require_equal(
                runtime.get(field),
                mnist.get(field),
                f"{config_name} calibration pair-training field {field}",
            )
    if current_config.get("dtype") != "float32" or source_config.get("dtype") != "float32":
        raise ValueError("calibration and current visual training must use float32")
    if CALIBRATION_SEED in set(current_config.get("seeds", [])):
        raise ValueError("calibration seed must be disjoint from final experiment seeds")

    revision = environment.get("git_revision")
    recorded_hash = environment.get("config_sha256")
    recorded_path = environment.get("config_path")
    try:
        relative_config = supplied_config_path.relative_to(repository).as_posix()
    except ValueError as error:
        raise ValueError("supplied config must be inside the repository") from error
    if not isinstance(revision, str) or not revision:
        raise ValueError("calibration environment has no recorded Git revision")
    if not isinstance(recorded_hash, str) or len(recorded_hash) != 64:
        raise ValueError("calibration environment has no valid config SHA-256")
    if not isinstance(recorded_path, str) or not Path(recorded_path).as_posix().endswith(
        relative_config
    ):
        raise ValueError("calibration environment identifies a different config path")
    recorded_config_bytes = _git_file_bytes(repository, revision, relative_config)
    if hashlib.sha256(recorded_config_bytes).hexdigest() != recorded_hash:
        raise ValueError("calibration config hash differs from its recorded Git revision")
    try:
        revision_config = yaml.safe_load(recorded_config_bytes)
    except yaml.YAMLError as error:
        raise ValueError("calibration revision contains invalid YAML") from error
    if revision_config != source_config:
        raise ValueError("calibration resolved config differs from its recorded Git revision")
    _validate_recorded_git_status(environment, kind="calibration")
    command = environment.get("command")
    if (
        not isinstance(command, list)
        or not command
        or Path(str(command[0])).name != "calibrate_vision_encoder.py"
    ):
        raise ValueError("calibration environment command is not calibrate_vision_encoder.py")

    if consumer_revision is None:
        consumer_revision = _git_text(repository, "rev-parse", "HEAD")
    for relative_path in CALIBRATION_CODE_PATHS:
        if _git_file_bytes(repository, revision, relative_path) != _git_file_bytes(
            repository,
            consumer_revision,
            relative_path,
        ):
            raise ValueError(
                f"calibration and visual run use incompatible pair-training code: {relative_path}"
            )
    if require_clean_worktree:
        _validate_recorded_git_status(
            {"git_status_porcelain": _git_text(repository, "status", "--porcelain")},
            kind="calibration consumer",
        )

    dataset_manifest = _read_json_mapping(calibration_root / "dataset_manifest.json")
    if dataset_manifest.get("dataset") != "torchvision.datasets.MNIST" or dataset_manifest.get(
        "official_partitions_instantiated"
    ) != ["train"]:
        raise ValueError("calibration did not isolate the official MNIST test partition")
    _validate_calibration_dataset_records(calibration_root, dataset_manifest)
    checkpoint_path = calibration_root / "checkpoints" / f"seed-{CALIBRATION_SEED}_encoder.pt"
    checkpoint = _load_checkpoint_envelope(
        checkpoint_path,
        expected_keys={
            "model_type",
            "calibration_seed",
            "training_horizon",
            "architecture",
            "state_dict",
            "best_epoch",
            "best_validation_loss",
        },
    )
    expected_encoder_state = PairTransitionEncoder().state_dict()
    expected_architecture = {
        "in_channels": 1,
        "max_angle": float(np.pi),
        "max_translation": 0.25,
    }
    if (
        checkpoint["model_type"] != "PairTransitionEncoder"
        or checkpoint["calibration_seed"] != CALIBRATION_SEED
        or checkpoint["training_horizon"] != {"max_epochs": 80, "patience": 6}
        or checkpoint["architecture"] != expected_architecture
    ):
        raise ValueError("calibration checkpoint identity or frozen architecture is wrong")
    _validate_checkpoint_state_mapping(
        checkpoint["state_dict"],
        expected_state=expected_encoder_state,
        path=checkpoint_path,
    )

    history = pd.read_csv(calibration_root / "encoder_history.csv")
    diagnostics = pd.read_csv(calibration_root / "primitive_diagnostics.csv.gz")
    expected_epochs = np.arange(1, int(runtime["max_epochs"]) + 1)
    actual_epochs = history.get("epoch", pd.Series(dtype=np.int64)).to_numpy(dtype=np.int64)
    primitive_counts = diagnostics.get("primitive", pd.Series(dtype=str)).value_counts().to_dict()
    expected_primitive_counts = {
        "rotation": int(runtime["diagnostic_pairs_per_primitive"]),
        "translation": int(runtime["diagnostic_pairs_per_primitive"]),
    }
    if (
        primitive_counts != expected_primitive_counts
        or not np.array_equal(actual_epochs, expected_epochs[: len(actual_epochs)])
        or len(actual_epochs) == 0
    ):
        raise ValueError("calibration row-level evidence has incomplete diagnostics or epochs")
    recomputed = recompute_calibration(
        history,
        diagnostics,
        reported_best_epoch=int(checkpoint["best_epoch"]),
        reported_best_validation_loss=float(checkpoint["best_validation_loss"]),
        max_epochs=int(runtime["max_epochs"]),
    )
    _require_nested_close(stored_metrics, recomputed["metrics"], "calibration metrics")
    _require_nested_close(
        stored_gate_report,
        recomputed["gate_report"],
        "calibration gate report",
    )
    failed_gates = _validate_calibration_decision(
        complete,
        recomputed["gate_report"],
        expected_decision=expected_decision,
        expected_failed_gates=expected_failed_gates,
    )
    expected_checkpoint_record = {
        "path": f"checkpoints/seed-{CALIBRATION_SEED}_encoder.pt",
        "best_epoch": int(checkpoint["best_epoch"]),
        "best_validation_loss": float(checkpoint["best_validation_loss"]),
    }
    if (
        complete.get("status") != "complete"
        or complete.get("calibration_seed") != CALIBRATION_SEED
        or complete.get("follow_up_amendment") != CALIBRATION_FOLLOW_UP_AMENDMENT
        or complete.get("checkpoint") != expected_checkpoint_record
    ):
        raise ValueError("calibration completion metadata differs from recomputed evidence")
    return {
        "root": str(calibration_root),
        "complete_sha256": complete_sha256,
        "git_revision": revision,
        "consumer_revision": consumer_revision,
        "gate_decision": expected_decision,
        "failed_gates": list(failed_gates),
        "passed_gates": len(recomputed["gate_report"]["gates"]) - len(failed_gates),
        "total_gates": len(recomputed["gate_report"]["gates"]),
        "official_test_loaded": False,
        "official_test_scope": "reported_calibration_and_final_evidential_visual_runner",
        "official_partitions_instantiated": ["train"],
        "seed": CALIBRATION_SEED,
    }


def _validate_calibration_decision(
    complete: dict[str, Any],
    gate_report: dict[str, Any],
    *,
    expected_decision: str,
    expected_failed_gates: tuple[str, ...],
) -> tuple[str, ...]:
    """Require a decision implied by every recomputed gate, never by self-attestation."""

    if expected_decision not in {"go", "no_go"}:
        raise ValueError(f"unsupported expected calibration decision: {expected_decision!r}")
    gates = gate_report.get("gates")
    if not isinstance(gates, dict) or not gates:
        raise ValueError("calibration recomputation has no gate outcomes")
    malformed = [
        name
        for name, gate in gates.items()
        if not isinstance(gate, dict) or not isinstance(gate.get("passed"), bool)
    ]
    if malformed:
        raise ValueError(f"calibration recomputation has malformed gates: {sorted(malformed)}")
    failed_gates = tuple(sorted(name for name, gate in gates.items() if not gate["passed"]))
    implied_passed = not failed_gates
    implied_decision = "go" if implied_passed else "no_go"
    if (
        gate_report.get("decision") != implied_decision
        or gate_report.get("passed") is not implied_passed
        or complete.get("gate_decision") != implied_decision
        or implied_decision != expected_decision
    ):
        raise ValueError("calibration recomputed decision differs from the expected decision")
    if failed_gates != tuple(sorted(expected_failed_gates)):
        raise ValueError(
            "calibration recomputed failing gates differ from the frozen outcome: "
            f"{list(failed_gates)} != {list(sorted(expected_failed_gates))}"
        )
    return failed_gates


def _validate_vision_calibration_binding(
    provenance: _RunProvenance,
    *,
    config_path: Path,
) -> dict[str, Any]:
    binding = provenance.resolved.get("runtime", {}).get("calibration")
    if not isinstance(binding, dict) or binding.get("bypassed_for_smoke") is not False:
        raise ValueError("final vision run is not bound to a required calibration artifact")
    calibration_path = binding.get("path")
    complete_sha256 = binding.get("complete_sha256")
    calibration_revision = binding.get("git_revision")
    if (
        not isinstance(calibration_path, str)
        or not calibration_path
        or not isinstance(complete_sha256, str)
        or len(complete_sha256) != 64
        or not isinstance(calibration_revision, str)
        or not calibration_revision
    ):
        raise ValueError("final vision calibration binding is incomplete")
    repository = config_path.parents[1]
    root = Path(calibration_path)
    if not root.is_absolute():
        root = repository / root
    report = validate_calibration_artifact(
        root,
        config_path=config_path,
        consumer_revision=str(provenance.environment["git_revision"]),
        expected_complete_sha256=complete_sha256,
    )
    if report["git_revision"] != calibration_revision:
        raise ValueError("vision runtime records the wrong calibration Git revision")
    environment_bindings = {
        "calibration_path": calibration_path,
        "calibration_complete_sha256": complete_sha256,
        "calibration_git_revision": calibration_revision,
    }
    for field, expected in environment_bindings.items():
        _require_equal(
            provenance.environment.get(field),
            expected,
            f"vision environment {field}",
        )
    return report


def _git_file_bytes(repository: Path, revision: str, relative_path: str) -> bytes:
    completed = subprocess.run(
        ["git", "show", f"{revision}:{relative_path}"],
        cwd=repository,
        check=False,
        capture_output=True,
    )
    if completed.returncode != 0:
        message = completed.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"cannot read {relative_path} at Git revision {revision}: {message}")
    return completed.stdout


def _git_text(repository: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise ValueError(completed.stderr.strip() or f"git {' '.join(arguments)} failed")
    return completed.stdout.strip()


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
    aggregator_protocol = protocol["learned_aggregators"]
    expectations = {
        "seeds": list(seeds),
        "train_pairs_per_epoch": protocol["train_pairs_per_epoch"],
        "validation_pairs": protocol["validation_pairs"],
        "test_sequences_per_condition": test_count,
        "permutation_lengths": list(permutation_lengths),
        "control_lengths": list(control_lengths),
        "max_epochs": protocol["max_epochs"],
        "patience": protocol["patience"],
        "aggregator_train_sequences": aggregator_protocol["train_sequences"],
        "aggregator_validation_sequences": aggregator_protocol["validation_sequences"],
        "aggregator_sequence_lengths": aggregator_protocol["sequence_lengths"],
        "aggregator_render_batch_size": aggregator_protocol["render_batch_size"],
        "aggregator_encoder_batch_size": protocol["batch_size"],
    }
    for name, expected in expectations.items():
        _require_equal(runtime.get(name), expected, f"vision runtime {name}")
    _validate_vision_velocity_regimes(runtime, protocol)
    _validate_vision_candidates(runtime, protocol)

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
        for seed, (condition, length), tier in product(seeds, schedule, VISION_LINK_TIERS)
        for method in _vision_methods_for_tier(tier)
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
            (tier, method)
            for tier in VISION_LINK_TIERS
            for method in _vision_methods_for_tier(tier)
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
        for seed, length, regime, tier in product(
            seeds,
            adjacent_lengths,
            ("mnist_train", "mnist_extrapolation"),
            VISION_LINK_TIERS,
        )
        for method in _vision_methods_for_tier(tier)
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
            "sequence_id",
        ),
        pair_member_columns=("link_tier", "method"),
        expected_pair_members={
            (tier, method)
            for tier in VISION_LINK_TIERS
            for method in _vision_methods_for_tier(tier)
        },
        shared_columns=("sample_seed",),
    )
    adjacent_shared = adjacent.groupby(
        ["seed", "sequence_length", "velocity_regime", "link_tier", "sequence_id"],
        observed=True,
        sort=False,
    )[["target_pair_gap", "device", "pose_dtype"]].nunique(dropna=False)
    if adjacent_shared.gt(1).any(axis=1).any():
        raise ValueError("vision adjacent methods do not share tier-local targets or runtime")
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
    dataset_report = _validate_mnist_dataset_records(root)
    aggregator_report = _validate_visual_aggregator_training(root, resolved)
    checkpoint_report = _validate_vision_checkpoints(root, seeds=seeds)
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
        "aggregator_training": aggregator_report,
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


def _validate_vision_candidates(runtime: dict[str, Any], protocol: dict[str, Any]) -> None:
    aggregator = protocol["learned_aggregators"]
    expected = [
        {
            "hidden_size": hidden,
            "learning_rate": learning_rate,
            "batch_size": aggregator["batch_size"],
            "max_epochs": aggregator["max_epochs"],
            "patience": aggregator["patience"],
            "weight_decay": 0.0,
            "min_delta": 0.0,
            "gradient_clip_norm": 1.0,
            "num_layers": 1,
            "translation_scale": 1.0,
        }
        for hidden, learning_rate in product(
            aggregator["hidden_sizes"],
            aggregator["learning_rates"],
        )
    ]
    _require_equal(
        runtime.get("aggregator_candidate_configs"),
        expected,
        "vision aggregator candidate grid",
    )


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
        "mnist_interior": {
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


def _validate_visual_aggregator_training(
    root: Path,
    resolved: dict[str, Any],
) -> dict[str, int]:
    """Validate visual sequence-data provenance and validation-only model selection."""

    provenance = pd.read_csv(root / "aggregator_dataset_provenance.csv.gz")
    metadata = pd.read_csv(root / "aggregator_training_metadata.csv")
    history = pd.read_csv(root / "aggregator_training_history.csv.gz")
    selected = json.loads((root / "aggregator_selected_configs.json").read_text(encoding="utf-8"))
    if not isinstance(selected, list) or not all(isinstance(row, dict) for row in selected):
        raise ValueError("aggregator_selected_configs.json must contain a list of objects")

    config = resolved["source_config"]
    runtime = resolved["runtime"]
    protocol = config["mnist"]["learned_aggregators"]
    seeds = tuple(config["seeds"])
    lengths = tuple(protocol["sequence_lengths"])
    candidates = runtime["aggregator_candidate_configs"]
    split_counts = {
        "train": int(protocol["train_sequences"]),
        "validation": int(protocol["validation_sequences"]),
    }
    provenance_required = {
        "seed",
        "split",
        "official_partition",
        "sequence_length",
        "sequence_id",
        "chunk_id",
        "chunk_seed",
        "base_index",
        "digit_label",
        "condition",
        "velocity_regime",
        "link_source",
        "training_target",
        "pose_frame",
        "composition_convention",
    }
    missing_provenance = provenance_required - set(provenance)
    if missing_provenance:
        raise ValueError(
            f"visual aggregator provenance is missing columns: {sorted(missing_provenance)}"
        )
    if provenance.duplicated(["seed", "split", "sequence_length", "sequence_id"]).any():
        raise ValueError("visual aggregator provenance contains duplicate sequence identifiers")
    if set(provenance["seed"]) != set(seeds):
        raise ValueError("visual aggregator provenance does not contain exactly the final seeds")
    if set(provenance["split"]) != set(split_counts):
        raise ValueError("visual aggregator provenance has an unknown data split")
    if set(provenance["sequence_length"]) != set(lengths):
        raise ValueError("visual aggregator provenance has an unknown sequence length")
    expected_cells = {
        (seed, split, length): split_counts[split] // len(lengths)
        for seed, split, length in product(seeds, split_counts, lengths)
    }
    actual_cells = provenance.groupby(["seed", "split", "sequence_length"], observed=True).size()
    if actual_cells.to_dict() != expected_cells:
        raise ValueError("visual aggregator provenance has the wrong split/length counts")
    for (seed, split, length), count in expected_cells.items():
        cell = provenance.loc[
            (provenance["seed"] == seed)
            & (provenance["split"] == split)
            & (provenance["sequence_length"] == length)
        ].sort_values("sequence_id")
        if not np.array_equal(cell["sequence_id"].to_numpy(dtype=np.int64), np.arange(count)):
            raise ValueError("visual aggregator sequence IDs are not complete and contiguous")
        expected_chunk_ids = np.arange(count, dtype=np.int64) // int(
            runtime["aggregator_render_batch_size"]
        )
        if not np.array_equal(cell["chunk_id"].to_numpy(dtype=np.int64), expected_chunk_ids):
            raise ValueError("visual aggregator chunk IDs differ from deterministic chunking")
        split_index = ("train", "validation").index(split)
        length_index = lengths.index(length)
        expected_chunk_seeds = (
            int(seed) * 5_000_011
            + split_index * 500_009
            + length_index * 50_021
            + expected_chunk_ids
        )
        if not np.array_equal(
            cell["chunk_seed"].to_numpy(dtype=np.int64),
            expected_chunk_seeds,
        ):
            raise ValueError("visual aggregator chunk seeds differ from the frozen derivation")
    if (
        set(provenance["official_partition"]) != {"train"}
        or set(provenance["condition"]) != {"even"}
        or set(provenance["velocity_regime"]) != {"mnist_train"}
        or set(provenance["link_source"]) != {"frozen_pair_encoder"}
        or set(provenance["training_target"]) != {"exact_relative_prefix"}
        or set(provenance["pose_frame"]) != {"canvas_world_relative_to_oracle_initial_pose"}
        or set(provenance["composition_convention"]) != {"current_link_left_multiplies_prefix"}
    ):
        raise ValueError("visual aggregator provenance records the wrong data-generating process")
    if not provenance["digit_label"].between(0, 9).all():
        raise ValueError("visual aggregator digit labels must lie in [0, 9]")

    split_table = pd.read_csv(root / "mnist_split_indices.csv.gz")
    official_training = split_table.loc[
        split_table["subset"].isin(("train", "validation")),
        ["subset", "official_index", "digit_label"],
    ].rename(
        columns={
            "subset": "split",
            "official_index": "base_index",
            "digit_label": "expected_digit_label",
        }
    )
    joined = provenance.merge(
        official_training,
        on=["split", "base_index"],
        how="left",
        validate="many_to_one",
    )
    if (
        joined["expected_digit_label"].isna().any()
        or not joined["digit_label"].eq(joined["expected_digit_label"]).all()
    ):
        raise ValueError("visual aggregator provenance does not match official-train split records")
    for seed in seeds:
        seed_rows = provenance.loc[provenance["seed"] == seed]
        train_images = set(seed_rows.loc[seed_rows["split"] == "train", "base_index"])
        validation_images = set(seed_rows.loc[seed_rows["split"] == "validation", "base_index"])
        if train_images & validation_images:
            raise ValueError("visual aggregator training and validation image identities overlap")

    expected_keys = {
        (seed, model, candidate_index)
        for seed, model, candidate_index in product(
            seeds,
            LEARNED_METHODS,
            range(len(candidates)),
        )
    }
    required_metadata = {
        "seed",
        "model",
        "candidate_index",
        "selected",
        "selection_metric",
        "link_source",
        "training_target",
        "pose_frame",
        "composition_convention",
        "device",
        "dtype",
        "parameter_count",
        "model_initialization_seed",
        "minibatch_seed",
        "initial_train_loss",
        "initial_validation_loss",
        "best_validation_loss",
        "restored_train_loss",
        "restored_validation_loss",
        "best_epoch",
        "epochs_trained",
        "stopped_early",
        *candidates[0],
    }
    missing_metadata = required_metadata - set(metadata)
    if missing_metadata:
        raise ValueError(
            f"visual aggregator training metadata is missing columns: {sorted(missing_metadata)}"
        )
    actual_keys = set(metadata[["seed", "model", "candidate_index"]].itertuples(False, None))
    if (
        actual_keys != expected_keys
        or metadata.duplicated(["seed", "model", "candidate_index"]).any()
    ):
        raise ValueError("visual aggregator metadata does not contain the exact candidate grid")
    if (
        not metadata["selection_metric"].eq("validation_loss").all()
        or not metadata["link_source"].eq("frozen_pair_encoder").all()
        or not metadata["training_target"].eq("exact_relative_prefix").all()
        or not metadata["pose_frame"].eq("canvas_world_relative_to_oracle_initial_pose").all()
        or not metadata["composition_convention"].eq("current_link_left_multiplies_prefix").all()
        or not metadata["device"].eq(runtime["device"]).all()
        or not metadata["dtype"].eq(config["dtype"]).all()
    ):
        raise ValueError("visual aggregator selection metadata records the wrong runtime")
    numeric_metadata = (
        "parameter_count",
        "model_initialization_seed",
        "minibatch_seed",
        "initial_train_loss",
        "initial_validation_loss",
        "best_validation_loss",
        "restored_train_loss",
        "restored_validation_loss",
        "best_epoch",
        "epochs_trained",
    )
    _validate_finite(metadata, numeric_metadata, "visual aggregator metadata")
    _validate_nonnegative(metadata, numeric_metadata, "visual aggregator metadata")
    for row in metadata.itertuples(index=False):
        expected_candidate = candidates[int(row.candidate_index)]
        for field, expected in expected_candidate.items():
            if getattr(row, field) != expected:
                raise ValueError("visual aggregator candidate values differ from runtime")
        model_index = LEARNED_METHODS.index(str(row.model))
        expected_model_seed = (
            int(row.seed) * 7_000_027
            + model_index * 70_001
            + int(row.hidden_size) * 101
            + int(row.num_layers)
        ) % (2**63 - 1)
        expected_minibatch_seed = (int(row.seed) * 7_000_027 + model_index * 70_001 + 777) % (
            2**63 - 1
        )
        if (
            int(row.model_initialization_seed) != expected_model_seed
            or int(row.minibatch_seed) != expected_minibatch_seed
        ):
            raise ValueError("visual aggregator training seeds differ from the frozen derivation")
        expected_model = _visual_aggregator_architecture(
            str(row.model),
            hidden_size=int(row.hidden_size),
            num_layers=int(row.num_layers),
        )
        expected_parameter_count = sum(
            parameter.numel()
            for parameter in expected_model.parameters()
            if parameter.requires_grad
        )
        if int(row.parameter_count) != expected_parameter_count:
            raise ValueError("visual aggregator metadata records the wrong parameter count")
        if not np.isclose(row.restored_validation_loss, row.best_validation_loss, atol=1e-7):
            raise ValueError("restored visual aggregator is not its best validation checkpoint")

    selected_rows = metadata.loc[metadata["selected"].astype(bool)]
    selected_counts = selected_rows.groupby(["seed", "model"], observed=True).size()
    if len(selected_counts) != len(seeds) * len(LEARNED_METHODS) or not selected_counts.eq(1).all():
        raise ValueError("visual aggregator selection must choose one candidate per seed/model")
    for (_, _), group in metadata.groupby(["seed", "model"], sort=False, observed=True):
        minimum_index = int(group.sort_values("candidate_index")["best_validation_loss"].idxmin())
        if not bool(metadata.loc[minimum_index, "selected"]):
            raise ValueError("selected visual aggregator does not minimize validation loss")
    expected_selected = {
        (int(row.seed), str(row.model)): {field: getattr(row, field) for field in candidates[0]}
        for row in selected_rows.itertuples(index=False)
    }
    actual_selected: dict[tuple[int, str], dict[str, Any]] = {}
    for row in selected:
        try:
            key = (int(row["seed"]), str(row["model"]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("visual selected config has no valid seed/model") from error
        if key in actual_selected:
            raise ValueError("aggregator_selected_configs.json has duplicate seed/model rows")
        actual_selected[key] = {field: row.get(field) for field in candidates[0]}
    if actual_selected != expected_selected:
        raise ValueError("aggregator_selected_configs.json differs from selection metadata")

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
        raise ValueError(f"visual aggregator history is missing: {sorted(missing_history)}")
    _validate_finite(history, ("train_loss", "validation_loss"), "visual aggregator history")
    _validate_nonnegative(
        history,
        ("train_loss", "validation_loss"),
        "visual aggregator history",
    )
    if history.duplicated(["seed", "model", "candidate_index", "epoch"]).any():
        raise ValueError("visual aggregator history contains duplicate epochs")
    metadata_index = metadata.set_index(["seed", "model", "candidate_index"])
    history_groups = history.groupby(
        ["seed", "model", "candidate_index"], observed=True, sort=False
    )
    for key, group in history_groups:
        if key not in metadata_index.index:
            raise ValueError("visual aggregator history contains an unknown candidate")
        metadata_row = metadata_index.loc[key]
        expected_epochs = np.arange(int(metadata_row["epochs_trained"]) + 1)
        actual_epochs = np.sort(group["epoch"].to_numpy(dtype=np.int64))
        if not np.array_equal(actual_epochs, expected_epochs):
            raise ValueError("visual aggregator history epochs are not complete and contiguous")
        if group["selected"].astype(bool).nunique() != 1 or bool(group["selected"].iloc[0]) != bool(
            metadata_row["selected"]
        ):
            raise ValueError("visual aggregator history selected flag differs from metadata")
        if not np.isclose(
            float(group["validation_loss"].min()),
            float(metadata_row["best_validation_loss"]),
            atol=1e-7,
        ):
            raise ValueError("visual aggregator history omits the reported validation minimum")
        if int(metadata_row["best_epoch"]) not in set(
            group.loc[group["is_best"].astype(bool), "epoch"]
        ):
            raise ValueError("visual aggregator best epoch is not marked as a checkpoint")
    if len(history_groups) != len(expected_keys):
        raise ValueError("visual aggregator history omits candidate histories")
    return {
        "dataset_rows": int(len(provenance)),
        "candidate_rows": int(len(metadata)),
        "history_rows": int(len(history)),
        "selected_rows": int(len(selected_rows)),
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
    if not all(
        _device_matches_runtime(device, runtime["device"]) for device in set(learned["device"])
    ) or set(learned["pose_dtype"]) != {"float32"}:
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
    if not all(
        _device_matches_runtime(device, runtime["device"]) for device in set(learned["device"])
    ) or set(learned["pose_dtype"]) != {"float32"}:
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
    metadata = pd.read_csv(root / "aggregator_training_metadata.csv")
    encoder_history = pd.read_csv(root / "encoder_history.csv")
    selected = json.loads((root / "aggregator_selected_configs.json").read_text(encoding="utf-8"))
    if not isinstance(selected, list) or not all(isinstance(row, dict) for row in selected):
        raise ValueError("aggregator selected configs must be a list of objects")
    expected_selected_keys = set(product(seeds, LEARNED_METHODS))
    selected_by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for row in selected:
        try:
            key = (int(row["seed"]), str(row["model"]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("aggregator selected config has no valid seed/model") from error
        if key in selected_by_key:
            raise ValueError("aggregator selected configs contain duplicate seed/model rows")
        selected_by_key[key] = row
    if set(selected_by_key) != expected_selected_keys:
        raise ValueError("aggregator selected configs differ from the final seed/model grid")
    expected_files = {
        *(f"seed-{seed}_encoder.pt" for seed in seeds),
        *(f"seed-{seed}_{model}.pt" for seed, model in expected_selected_keys),
    }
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
    state_fingerprints: dict[str, list[str]] = {
        "encoder": [],
        **{model_name: [] for model_name in LEARNED_METHODS},
    }
    expected_encoder_state = PairTransitionEncoder().state_dict()
    for seed in seeds:
        path = checkpoint_root / f"seed-{seed}_encoder.pt"
        checkpoint = _load_checkpoint_envelope(
            path,
            expected_keys={
                "schema_version",
                "model_type",
                "seed",
                "best_epoch",
                "best_validation_loss",
                "history_minimum",
                "epochs_trained",
                "state_dict",
            },
        )
        if (
            checkpoint["schema_version"] != 1
            or checkpoint["model_type"] != "PairTransitionEncoder"
            or checkpoint["seed"] != seed
        ):
            raise ValueError(f"encoder checkpoint identity is wrong: {path}")
        seed_history = encoder_history.loc[encoder_history["seed"] == seed]
        if seed_history.empty or seed_history["epoch"].duplicated().any():
            raise ValueError(f"encoder checkpoint has no unique history for seed {seed}")
        best_position = int(seed_history["validation_loss"].to_numpy(dtype=float).argmin())
        best_row = seed_history.iloc[best_position]
        best_epoch = int(best_row["epoch"])
        best_loss = float(best_row["validation_loss"])
        history_minimum = checkpoint["history_minimum"]
        if not isinstance(history_minimum, dict) or set(history_minimum) != {
            "epoch",
            "validation_loss",
        }:
            raise ValueError(f"encoder checkpoint history minimum is malformed: {path}")
        if (
            int(checkpoint["best_epoch"]) != best_epoch
            or int(history_minimum["epoch"]) != best_epoch
            or int(checkpoint["epochs_trained"]) != len(seed_history)
            or not np.isclose(
                float(checkpoint["best_validation_loss"]), best_loss, rtol=1e-9, atol=1e-12
            )
            or not np.isclose(
                float(history_minimum["validation_loss"]), best_loss, rtol=1e-9, atol=1e-12
            )
        ):
            raise ValueError(f"encoder checkpoint disagrees with its history minimum: {path}")
        state = _validate_checkpoint_state_mapping(
            checkpoint["state_dict"],
            expected_state=expected_encoder_state,
            path=path,
        )
        state_fingerprints["encoder"].append(_state_dict_fingerprint(state))

    selected_metadata = metadata.loc[metadata["selected"].astype(bool)]
    for (seed, model_name), selected_config in selected_by_key.items():
        model = _visual_aggregator_architecture(
            model_name,
            hidden_size=int(selected_config["hidden_size"]),
            num_layers=int(selected_config["num_layers"]),
        )
        path = checkpoint_root / f"seed-{seed}_{model_name}.pt"
        checkpoint = _load_checkpoint_envelope(
            path,
            expected_keys={
                "schema_version",
                "model_type",
                "model",
                "seed",
                "candidate_index",
                "selected_config",
                "best_epoch",
                "best_validation_loss",
                "state_dict",
            },
        )
        model_rows = selected_metadata.loc[
            (selected_metadata["seed"] == seed) & (selected_metadata["model"] == model_name)
        ]
        if len(model_rows) != 1:
            raise ValueError(f"checkpoint has no unique selected metadata row: {path}")
        metadata_row = model_rows.iloc[0]
        checkpoint_config = checkpoint["selected_config"]
        expected_config = {
            key: value for key, value in selected_config.items() if key not in {"seed", "model"}
        }
        if not isinstance(checkpoint_config, dict) or checkpoint_config != expected_config:
            raise ValueError(f"aggregator checkpoint selected config is wrong: {path}")
        for field, expected in expected_config.items():
            actual = metadata_row[field]
            matches = pd.isna(actual) if expected is None else actual == expected
            if not bool(matches):
                raise ValueError(f"aggregator checkpoint config differs from metadata: {path}")
        if (
            checkpoint["schema_version"] != 1
            or checkpoint["model_type"] != type(model).__name__
            or checkpoint["model"] != model_name
            or checkpoint["seed"] != seed
            or int(checkpoint["candidate_index"]) != int(metadata_row["candidate_index"])
            or int(checkpoint["best_epoch"]) != int(metadata_row["best_epoch"])
            or not np.isclose(
                float(checkpoint["best_validation_loss"]),
                float(metadata_row["best_validation_loss"]),
                rtol=1e-9,
                atol=1e-12,
            )
        ):
            raise ValueError(f"aggregator checkpoint disagrees with selected metadata: {path}")
        state = _validate_checkpoint_state_mapping(
            checkpoint["state_dict"],
            expected_state=model.state_dict(),
            path=path,
        )
        state_fingerprints[model_name].append(_state_dict_fingerprint(state))

    for role, fingerprints in state_fingerprints.items():
        if len(fingerprints) != len(seeds) or len(set(fingerprints)) != len(fingerprints):
            raise ValueError(f"vision {role} checkpoints duplicate weights across final seeds")
    return {"checkpoint_files": len(expected_files)}


def _load_checkpoint_envelope(path: Path, *, expected_keys: set[str]) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"checkpoint is missing or empty: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"checkpoint is not a loadable weights-only envelope: {path}") from error
    if not isinstance(checkpoint, dict) or set(checkpoint) != expected_keys:
        raise ValueError(f"checkpoint envelope fields differ from schema: {path}")
    return checkpoint


def _visual_aggregator_architecture(
    model_name: str,
    *,
    hidden_size: int,
    num_layers: int,
) -> torch.nn.Module:
    if model_name == "gru":
        return GRUPoseIntegrator(hidden_size, num_layers=num_layers)
    if num_layers != 1:
        raise ValueError(f"visual aggregator {model_name} requires num_layers=1")
    if model_name == "independent_flow_gru":
        return IndependentFlowGRU(hidden_size)
    if model_name == "learned_pose_composer":
        return LearnedPoseComposer(hidden_size)
    raise ValueError(f"unknown visual aggregator checkpoint model: {model_name}")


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
    _validate_checkpoint_state_mapping(state, expected_state=expected_state, path=path)


def _validate_checkpoint_state_mapping(
    state: object,
    *,
    expected_state: dict[str, torch.Tensor],
    path: Path,
) -> dict[str, torch.Tensor]:
    if not isinstance(state, dict) or set(state) != set(expected_state):
        raise ValueError(f"checkpoint state keys differ from the expected architecture: {path}")
    for name, expected in expected_state.items():
        value = state[name]
        if not isinstance(value, torch.Tensor) or value.shape != expected.shape:
            raise ValueError(f"checkpoint tensor {name!r} has the wrong shape: {path}")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"checkpoint tensor {name!r} contains non-finite values: {path}")
    return state


def _state_dict_fingerprint(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _validate_calibration_dataset_records(root: Path, manifest: dict[str, Any]) -> None:
    splits = pd.read_csv(root / "mnist_split_indices.csv.gz")
    required = {
        "subset",
        "subset_index",
        "official_partition",
        "official_index",
        "digit_label",
    }
    if missing := required - set(splits):
        raise ValueError(f"calibration split table is missing columns: {sorted(missing)}")
    expected_counts = {"train": 50_000, "validation": 10_000}
    if manifest.get("split_seed") != 0 or any(
        manifest.get(f"{subset}_examples") != count for subset, count in expected_counts.items()
    ):
        raise ValueError("calibration manifest has the wrong split seed or counts")
    if splits.groupby("subset", observed=True).size().to_dict() != expected_counts:
        raise ValueError("calibration split table has the wrong train/validation counts")
    if (
        set(splits["official_partition"]) != {"train"}
        or splits.duplicated(["official_index"]).any()
    ):
        raise ValueError("calibration split table does not isolate unique official-train images")
    if set(splits["official_index"]) != set(range(60_000)):
        raise ValueError("calibration split table does not partition all official training images")
    if not splits["digit_label"].between(0, 9).all():
        raise ValueError("calibration split labels must lie in [0, 9]")
    for subset, count in expected_counts.items():
        rows = splits.loc[splits["subset"] == subset]
        if not np.array_equal(rows["subset_index"].to_numpy(dtype=np.int64), np.arange(count)):
            raise ValueError(f"calibration {subset} subset indices are not contiguous")
        for column, suffix in (
            ("official_index", "base_indices_sha256"),
            ("digit_label", "labels_sha256"),
        ):
            values = rows[column].to_numpy(dtype=np.int64)
            if manifest.get(f"{subset}_{suffix}") != hashlib.sha256(values.tobytes()).hexdigest():
                raise ValueError(f"calibration manifest has the wrong {subset} {column} hash")
        if manifest.get(f"{subset}_images_dtype") != "torch.float32" or manifest.get(
            f"{subset}_images_shape"
        ) != [count, 1, 28, 28]:
            raise ValueError(f"calibration manifest has the wrong {subset} image tensor schema")
        image_digest = manifest.get(f"{subset}_images_sha256")
        if not isinstance(image_digest, str) or len(image_digest) != 64:
            raise ValueError(f"calibration manifest has no valid {subset} image hash")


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


def _require_nested_close(actual: Any, expected: Any, label: str) -> None:
    """Compare recomputed evidence within float32-to-CSV aggregation precision."""

    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"{label} has different object fields")
        for key in expected:
            _require_nested_close(actual[key], expected[key], f"{label}.{key}")
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{label} has a different list shape")
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected, strict=True)):
            _require_nested_close(actual_item, expected_item, f"{label}[{index}]")
        return
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        if actual != expected or type(actual) is not type(expected):
            raise ValueError(f"{label} differs from recomputed evidence")
        return
    if isinstance(expected, (int, float)):
        if (
            isinstance(actual, bool)
            or not isinstance(actual, (int, float))
            or not np.isclose(
                float(actual),
                float(expected),
                rtol=5e-7,
                atol=1e-9,
            )
        ):
            raise ValueError(f"{label} differs from recomputed evidence")
        return
    if actual != expected:
        raise ValueError(f"{label} differs from recomputed evidence")


def _top_level_differences(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    return sorted(key for key in set(left) | set(right) if left.get(key) != right.get(key))
