#!/usr/bin/env python3
"""Aggregate final per-sequence records and compute pre-specified paired intervals."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from lie_scan.provenance import write_dataframe, write_json
from lie_scan.statistics import hierarchical_bootstrap_ci

POSE_METRICS = (
    "final_landmark_rmse",
    "path_landmark_rmse",
    "final_translation_error",
    "final_rotation_error_rad",
)
VISION_METRICS = (*POSE_METRICS, "final_image_mse", "final_foreground_iou")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise FileExistsError(f"refusing to overwrite existing analysis: {arguments.output}")
    arguments.output.mkdir(parents=True)

    config = yaml.safe_load(arguments.config.read_text(encoding="utf-8"))
    bootstrap = config["statistics"]
    synthetic = pd.read_csv(arguments.synthetic / "per_sequence.csv.gz")
    vision = pd.read_csv(arguments.vision / "per_sequence.csv.gz")
    synthetic_adjacent = pd.read_csv(arguments.synthetic / "adjacent_swap.csv.gz")
    vision_adjacent = pd.read_csv(arguments.vision / "adjacent_swap.csv.gz")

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
    write_dataframe(arguments.output / "synthetic_summary.csv", synthetic_summary)
    write_dataframe(arguments.output / "vision_summary.csv", vision_summary)
    write_dataframe(
        arguments.output / "synthetic_adjacent_summary.csv",
        synthetic_adjacent_summary,
    )
    write_dataframe(arguments.output / "vision_adjacent_summary.csv", vision_adjacent_summary)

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
        "vision_learned_link": primary_effects(
            vision.loc[
                (vision["evaluation_condition"] == "joint_ood")
                & (vision["sequence_length"] == 24)
                & (vision["link_tier"] == "learned_link")
            ],
            reference="lie_scan",
            baselines=("factorized", "lie_additive", "bch2"),
            metric="final_landmark_rmse",
            n_resamples=bootstrap["bootstrap_replicates"],
            confidence_level=bootstrap["confidence_level"],
            seed=41001,
        ),
    }
    write_json(arguments.output / "primary_effects.json", primary)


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
    for baseline_index, baseline in enumerate(baselines):
        baseline_clusters = _method_clusters(records, baseline, metric)
        if reference_clusters.keys() != baseline_clusters.keys():
            raise ValueError(f"seed mismatch between {reference} and {baseline}")
        interval = hierarchical_bootstrap_ci(
            reference_clusters,
            baseline_clusters,
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            seed=seed + baseline_index,
        )
        seed_effects = {
            cluster_seed: float(
                reference_clusters[cluster_seed].mean() - baseline_clusters[cluster_seed].mean()
            )
            for cluster_seed in reference_clusters
        }
        baseline_mean = float(np.mean([values.mean() for values in baseline_clusters.values()]))
        reference_mean = float(np.mean([values.mean() for values in reference_clusters.values()]))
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
) -> dict[int, np.ndarray]:
    selected = records.loc[records["method"] == method]
    if selected.empty:
        raise ValueError(f"no records for method {method!r}")
    clusters: dict[int, np.ndarray] = {}
    for seed, group in selected.groupby("seed", sort=True):
        ordered = group.sort_values("sequence_id")
        if ordered["sequence_id"].duplicated().any():
            raise ValueError(f"duplicate sequence ids for method={method}, seed={seed}")
        clusters[int(seed)] = ordered[metric].to_numpy(dtype=np.float64)
    return clusters


if __name__ == "__main__":
    main()
