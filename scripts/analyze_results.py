#!/usr/bin/env python3
"""Aggregate final per-sequence records and compute pre-specified paired intervals."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from lie_scan.provenance import integrity_inventory, write_dataframe, write_json
from lie_scan.result_validation import (
    CALIBRATION_NO_GO_FAILED_GATES,
    COVARIANCE_METRICS,
    NO_GO_INFERENCE_NOTE,
    NO_GO_OFFICIAL_TEST_SCOPE,
    NO_GO_VISUAL_SEQUENCE_EVALUATION,
    no_go_visual_evidence_provenance,
    validate_final_runs,
    validate_no_go_inputs,
)
from lie_scan.statistics import hierarchical_bootstrap_ci

POSE_METRICS = (
    "final_landmark_rmse",
    "path_landmark_rmse",
    "final_translation_error",
    "final_rotation_error_rad",
)
DECOMPOSITION_POSE_METRICS = (
    "path_rotation_error_rad",
    "final_rotation_error_rad",
    "path_translation_error",
    "final_translation_error",
    "path_landmark_rmse",
    "final_landmark_rmse",
)
DECOMPOSITION_METRICS = tuple(
    f"{prefix}_{metric}"
    for prefix in ("aggregation", "link_propagation")
    for metric in DECOMPOSITION_POSE_METRICS
)
VISION_METRICS = (
    *POSE_METRICS,
    "final_image_mse",
    "final_foreground_iou",
    *DECOMPOSITION_METRICS,
)
LANDMARK_RADII = (0.25, 0.5, 1.0)


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse a fail-closed choice between completed vision and calibration no-go."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", type=Path, required=True)
    outcome = parser.add_mutually_exclusive_group(required=True)
    outcome.add_argument("--vision", type=Path)
    outcome.add_argument("--calibration-no-go", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    return parser.parse_args(argv)


def main() -> None:
    arguments = parse_arguments()
    if arguments.output.exists():
        raise FileExistsError(f"refusing to overwrite existing analysis: {arguments.output}")

    config = yaml.safe_load(arguments.config.read_text(encoding="utf-8"))
    if arguments.calibration_no_go is not None:
        run_no_go_analysis(arguments, config)
        return

    bootstrap = config["statistics"]
    assert arguments.vision is not None
    validated = validate_final_runs(
        arguments.synthetic,
        arguments.vision,
        config_path=arguments.config,
    )
    synthetic = validated.synthetic
    vision = validated.vision
    synthetic_adjacent = validated.synthetic_adjacent
    vision_adjacent = validated.vision_adjacent
    encoder_covariance = validated.encoder_covariance
    arguments.output.mkdir(parents=True)
    write_json(arguments.output / "validation_report.json", validated.report)

    synthetic_summary = summarize_across_seeds(
        synthetic,
        group_columns=("condition", "sequence_length", "method"),
        metric_columns=POSE_METRICS,
    )
    vision_summary = summarize_across_seeds(
        vision,
        group_columns=(
            "evaluation_condition",
            "sequence_length",
            "link_tier",
            "method",
        ),
        metric_columns=VISION_METRICS,
    )
    synthetic_adjacent_summary = summarize_across_seeds(
        synthetic_adjacent,
        group_columns=("velocity_regime", "sequence_length", "method"),
        metric_columns=("target_pair_gap", "predicted_pair_gap", "pair_gap_abs_error"),
    )
    vision_adjacent_summary = summarize_across_seeds(
        vision_adjacent,
        group_columns=("velocity_regime", "sequence_length", "link_tier", "method"),
        metric_columns=("target_pair_gap", "predicted_pair_gap", "pair_gap_abs_error"),
    )
    encoder_covariance_summary = summarize_across_seeds(
        encoder_covariance,
        group_columns=("evaluation_condition", "sequence_length", "link_tier"),
        metric_columns=COVARIANCE_METRICS,
    )
    write_dataframe(arguments.output / "synthetic_summary.csv", synthetic_summary)
    write_dataframe(arguments.output / "vision_summary.csv", vision_summary)
    write_dataframe(
        arguments.output / "synthetic_adjacent_summary.csv",
        synthetic_adjacent_summary,
    )
    write_dataframe(arguments.output / "vision_adjacent_summary.csv", vision_adjacent_summary)
    write_dataframe(
        arguments.output / "encoder_covariance_summary.csv",
        encoder_covariance_summary,
    )
    write_dataframe(
        arguments.output / "landmark_radius_summary.csv",
        landmark_radius_summary(synthetic, vision),
    )

    vision_learned_link_effects = primary_effects(
        vision.loc[
            (vision["evaluation_condition"] == "odd_magnitude_extrapolation")
            & (vision["sequence_length"] == 24)
            & (vision["link_tier"] == "learned_link")
        ],
        reference="lie_scan",
        baselines=(
            "factorized",
            "lie_additive",
            "bch2",
            "gru",
            "independent_flow_gru",
            "learned_pose_composer",
        ),
        metric="final_landmark_rmse",
        n_resamples=bootstrap["bootstrap_replicates"],
        confidence_level=bootstrap["confidence_level"],
        seed=41001,
    )
    independent_flow_effect = next(
        (
            effect
            for effect in vision_learned_link_effects
            if effect["baseline"] == "independent_flow_gru"
        ),
        None,
    )
    primary = {
        "synthetic": primary_effects(
            synthetic.loc[
                (synthetic["condition"] == "joint") & (synthetic["sequence_length"] == 24)
            ],
            reference="lie_scan",
            baselines=(
                "factorized",
                "lie_additive",
                "bch2",
                "gru",
                "independent_flow_gru",
                "learned_pose_composer",
            ),
            metric="final_landmark_rmse",
            n_resamples=bootstrap["bootstrap_replicates"],
            confidence_level=bootstrap["confidence_level"],
            seed=31001,
        ),
        "vision_learned_link": vision_learned_link_effects,
        "vision_learned_link_claim_gate": {
            "criterion": (
                "Lie-Scan final landmark RMSE is lower than independent-flow GRU "
                "for every final encoder seed"
            ),
            "required_baseline": "independent_flow_gru",
            "supported": (
                bool(independent_flow_effect["all_seeds_reference_lower"])
                if independent_flow_effect is not None
                else False
            ),
        },
        "vision_oracle_link": primary_effects(
            vision.loc[
                (vision["evaluation_condition"] == "odd_magnitude_extrapolation")
                & (vision["sequence_length"] == 24)
                & (vision["link_tier"] == "oracle_link")
            ],
            reference="lie_scan",
            baselines=("factorized", "lie_additive", "bch2"),
            metric="final_landmark_rmse",
            n_resamples=bootstrap["bootstrap_replicates"],
            confidence_level=bootstrap["confidence_level"],
            seed=51001,
        ),
    }
    write_json(arguments.output / "primary_effects.json", primary)
    write_json(
        arguments.output / "COMPLETE.json",
        {
            "status": "complete",
            "files": integrity_inventory([arguments.output], relative_to=arguments.output),
        },
    )


def run_no_go_analysis(arguments: argparse.Namespace, config: dict[str, object]) -> None:
    """Write synthetic results plus the exact seed-904 development stop record."""

    calibration_root = arguments.calibration_no_go
    if not isinstance(calibration_root, Path):
        raise ValueError("no-go analysis requires --calibration-no-go")
    statistics = config.get("statistics")
    if not isinstance(statistics, dict):
        raise ValueError("configuration has no statistics mapping")
    validated = validate_no_go_inputs(
        arguments.synthetic,
        calibration_root,
        config_path=arguments.config,
    )
    synthetic = validated.synthetic
    synthetic_summary = summarize_across_seeds(
        synthetic,
        group_columns=("condition", "sequence_length", "method"),
        metric_columns=POSE_METRICS,
    )
    synthetic_adjacent_summary = summarize_across_seeds(
        validated.synthetic_adjacent,
        group_columns=("velocity_regime", "sequence_length", "method"),
        metric_columns=("target_pair_gap", "predicted_pair_gap", "pair_gap_abs_error"),
    )
    primary_effect_rows = primary_effects(
        synthetic.loc[(synthetic["condition"] == "joint") & (synthetic["sequence_length"] == 24)],
        reference="lie_scan",
        baselines=(
            "factorized",
            "lie_additive",
            "bch2",
            "gru",
            "independent_flow_gru",
            "learned_pose_composer",
        ),
        metric="final_landmark_rmse",
        n_resamples=int(statistics["bootstrap_replicates"]),
        confidence_level=float(statistics["confidence_level"]),
        seed=31001,
    )
    failed_gates = sorted(
        name
        for name, gate in validated.calibration_gate_report["gates"].items()
        if not gate["passed"]
    )
    if tuple(failed_gates) != CALIBRATION_NO_GO_FAILED_GATES:
        raise ValueError("validated calibration failure set changed before analysis")
    visual_evidence_provenance = no_go_visual_evidence_provenance()

    arguments.output.mkdir(parents=True)
    write_json(arguments.output / "validation_report.json", validated.report)
    write_dataframe(arguments.output / "synthetic_summary.csv", synthetic_summary)
    write_dataframe(
        arguments.output / "synthetic_adjacent_summary.csv",
        synthetic_adjacent_summary,
    )
    write_dataframe(
        arguments.output / "synthetic_radius_summary.csv",
        synthetic_landmark_radius_summary(synthetic),
    )
    write_json(
        arguments.output / "primary_synthetic_effects.json",
        {
            "scope": "synthetic_joint_order_and_velocity_shift_at_T24",
            "effect": "lie_scan_minus_baseline_final_landmark_rmse",
            "interpretation": "negative values favor Lie-Scan",
            "uncertainty": (
                "descriptive paired hierarchical bootstrap intervals over three fixed seeds; "
                "no null-hypothesis test was performed"
            ),
            "effects": primary_effect_rows,
        },
    )
    total_gates = len(validated.calibration_gate_report["gates"])
    write_json(
        arguments.output / "calibration_summary.json",
        {
            "scope": "development_calibration_on_official_mnist_train_partition_only",
            "seed": 904,
            "decision": "no_go",
            "total_gates": total_gates,
            "passed_gates": total_gates - len(failed_gates),
            "failed_gates": failed_gates,
            "official_test_loaded": False,
            "official_test_scope": NO_GO_OFFICIAL_TEST_SCOPE,
            "visual_sequence_evaluation": NO_GO_VISUAL_SEQUENCE_EVALUATION,
            "visual_evidence_provenance": visual_evidence_provenance,
            "metrics": validated.calibration_metrics,
            "gates": validated.calibration_gate_report["gates"],
            "calibration_complete_sha256": validated.report["calibration_input"]["complete_sha256"],
            "inference_note": NO_GO_INFERENCE_NOTE,
        },
    )
    write_json(
        arguments.output / "COMPLETE.json",
        {
            "status": "complete",
            "analysis_mode": "calibration_no_go",
            "official_test_loaded": False,
            "official_test_scope": NO_GO_OFFICIAL_TEST_SCOPE,
            "visual_sequence_evaluation": NO_GO_VISUAL_SEQUENCE_EVALUATION,
            "visual_evidence_provenance": visual_evidence_provenance,
            "files": integrity_inventory([arguments.output], relative_to=arguments.output),
        },
    )


def summarize_across_seeds(
    records: pd.DataFrame,
    *,
    group_columns: tuple[str, ...],
    metric_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Summarize sequence means within seed, then equally weighted means across seeds."""

    required = {*group_columns, "seed", *metric_columns}
    missing = required - set(records)
    if missing:
        raise ValueError(f"records are missing columns: {sorted(missing)}")
    seed_means = (
        records.groupby([*group_columns, "seed"], observed=True)[list(metric_columns)]
        .mean()
        .reset_index()
    )
    grouped = seed_means.groupby(list(group_columns), observed=True)
    row_counts = records.groupby(list(group_columns), observed=True).size()
    rows: list[dict[str, object]] = []
    for group_key, group in grouped:
        keys = group_key if isinstance(group_key, tuple) else (group_key,)
        row: dict[str, object] = dict(zip(group_columns, keys, strict=True))
        row["seed_count"] = int(group["seed"].nunique())
        row["sequence_rows"] = int(row_counts.loc[group_key])
        for metric in metric_columns:
            values = group[metric].to_numpy(dtype=np.float64)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_seed_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric}_seed_min"] = float(values.min())
            row[f"{metric}_seed_max"] = float(values.max())
        rows.append(row)
    return pd.DataFrame(rows)


def primary_effects(
    records: pd.DataFrame,
    *,
    reference: str,
    baselines: tuple[str, ...],
    metric: str,
    n_resamples: int,
    confidence_level: float,
    seed: int,
) -> list[dict[str, object]]:
    """Return paired hierarchical intervals and all-seed consistency checks."""

    if records.empty:
        return []
    outputs: list[dict[str, object]] = []
    reference_clusters = _method_clusters(records, reference, metric)
    for baseline in baselines:
        baseline_clusters = _method_clusters(records, baseline, metric)
        if reference_clusters.keys() != baseline_clusters.keys():
            raise ValueError(f"seed mismatch between {reference} and {baseline}")
        for cluster_seed in reference_clusters:
            reference_ids, _ = reference_clusters[cluster_seed]
            baseline_ids, _ = baseline_clusters[cluster_seed]
            if not np.array_equal(reference_ids, baseline_ids):
                raise ValueError(
                    f"sequence-ID mismatch between {reference} and {baseline} "
                    f"for seed={cluster_seed}"
                )
        reference_values = {
            cluster_seed: values for cluster_seed, (_, values) in reference_clusters.items()
        }
        baseline_values = {
            cluster_seed: values for cluster_seed, (_, values) in baseline_clusters.items()
        }
        interval = hierarchical_bootstrap_ci(
            reference_values,
            baseline_values,
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            # Common random numbers make intervals directly comparable across baselines and
            # guarantee that identical paired effect arrays receive identical intervals.
            seed=seed,
        )
        seed_effects = {
            cluster_seed: float(
                reference_values[cluster_seed].mean() - baseline_values[cluster_seed].mean()
            )
            for cluster_seed in reference_values
        }
        baseline_mean = float(np.mean([values.mean() for values in baseline_values.values()]))
        reference_mean = float(np.mean([values.mean() for values in reference_values.values()]))
        outputs.append(
            {
                "reference": reference,
                "baseline": baseline,
                "metric": metric,
                "reference_mean": reference_mean,
                "baseline_mean": baseline_mean,
                "reference_minus_baseline": interval.estimate,
                "ci_lower": interval.lower,
                "ci_upper": interval.upper,
                "confidence_level": interval.confidence_level,
                "bootstrap_replicates": interval.n_resamples,
                "relative_error_reduction": (
                    1.0 - reference_mean / baseline_mean if baseline_mean > 0.0 else None
                ),
                "all_seeds_reference_lower": all(effect < 0.0 for effect in seed_effects.values()),
                "per_seed_effects": {str(key): value for key, value in seed_effects.items()},
            }
        )
    return outputs


def _method_clusters(
    records: pd.DataFrame,
    method: str,
    metric: str,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    selected = records.loc[records["method"] == method]
    if selected.empty:
        raise ValueError(f"no records for method {method!r}")
    clusters: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for seed, group in selected.groupby("seed", sort=True):
        ordered = group.sort_values("sequence_id")
        if ordered["sequence_id"].duplicated().any():
            raise ValueError(f"duplicate sequence ids for method={method}, seed={seed}")
        clusters[int(seed)] = (
            ordered["sequence_id"].to_numpy(dtype=np.int64),
            ordered[metric].to_numpy(dtype=np.float64),
        )
    return clusters


def landmark_radius_summary(synthetic: pd.DataFrame, vision: pd.DataFrame) -> pd.DataFrame:
    """Return the pre-specified endpoint landmark sensitivity at three body radii."""

    return pd.concat(
        [
            synthetic_landmark_radius_summary(synthetic),
            _landmark_radius_summary_for_dataset(
                vision,
                dataset="vision",
                group_columns=(
                    "evaluation_condition",
                    "sequence_length",
                    "link_tier",
                    "method",
                ),
            ),
        ],
        ignore_index=True,
        sort=False,
    )


def synthetic_landmark_radius_summary(synthetic: pd.DataFrame) -> pd.DataFrame:
    """Summarize synthetic radius sensitivity without requiring a visual run."""

    synthetic_records = synthetic.rename(columns={"condition": "evaluation_condition"}).copy()
    synthetic_records["link_tier"] = "exact_link"
    return _landmark_radius_summary_for_dataset(
        synthetic_records,
        dataset="synthetic",
        group_columns=("evaluation_condition", "sequence_length", "link_tier", "method"),
    )


def _landmark_radius_summary_for_dataset(
    records: pd.DataFrame,
    *,
    dataset: str,
    group_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Apply the same endpoint sensitivity calculation to one validated dataset."""

    frames: list[pd.DataFrame] = []
    for radius in LANDMARK_RADII:
        values = endpoint_landmark_rmse(records, radius=radius)
        working = records[[*group_columns, "seed"]].copy()
        working["final_landmark_rmse"] = values
        summary = summarize_across_seeds(
            working,
            group_columns=group_columns,
            metric_columns=("final_landmark_rmse",),
        )
        summary.insert(0, "dataset", dataset)
        summary.insert(1, "landmark_radius", radius)
        frames.append(summary)
    return pd.concat(frames, ignore_index=True, sort=False)


def endpoint_landmark_rmse(records: pd.DataFrame, *, radius: float) -> np.ndarray:
    """Recompute endpoint landmark RMSE from translation and wrapped-angle errors."""

    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("landmark radius must be finite and positive")
    required = {"final_translation_error", "final_rotation_error_rad"}
    missing = required - set(records)
    if missing:
        raise ValueError(f"records are missing landmark components: {sorted(missing)}")
    translation = records["final_translation_error"].to_numpy(dtype=np.float64)
    rotation = records["final_rotation_error_rad"].to_numpy(dtype=np.float64)
    if not np.isfinite(translation).all() or not np.isfinite(rotation).all():
        raise ValueError("landmark components must be finite")
    rotational_displacement = 2.0 * radius * np.sin(0.5 * rotation)
    return np.sqrt(translation**2 + rotational_displacement**2)


if __name__ == "__main__":
    main()
