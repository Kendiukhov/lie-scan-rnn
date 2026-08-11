#!/usr/bin/env python3
"""Create publication figures from immutable Lie-Scan experiment artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from lie_scan.result_validation import validate_analysis_inputs

# Okabe--Ito-derived colors, paired with distinct markers and line styles so that
# methods remain distinguishable in grayscale and for readers with color-vision deficits.
METHOD_STYLE = {
    "lie_scan": ("Lie-Scan", "#0072B2", "o", "-"),
    "bch2": ("BCH (2nd order)", "#E69F00", "s", "--"),
    "factorized": ("Factorized R + T", "#D55E00", "^", "-."),
    "lie_additive": ("Lie-additive", "#CC79A7", "D", ":"),
    "gru": ("GRU", "#009E73", "v", "--"),
    "independent_flow_gru": ("Independent-flow GRU", "#56B4E9", "P", "-."),
    "learned_pose_composer": ("Learned composer", "#7A5C00", "X", ":"),
    "serial": ("Serial composition", "#111111", "+", "-"),
}
METHOD_ORDER = tuple(METHOD_STYLE)
CONTROL_STYLE = {
    "translation-control": ("Translations only", "#009E73", "o"),
    "rotation-control": ("Rotations only", "#CC79A7", "s"),
}
REGIME_STYLE = {
    "train": ("Training velocity", "#0072B2", "o", "-"),
    "extrapolation": ("Extrapolated velocity", "#D55E00", "s", "--"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-run", type=Path, required=True)
    parser.add_argument("--vision-run", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    for name in ("synthetic_run", "vision_run", "analysis", "benchmark", "audit"):
        source = getattr(arguments, name)
        if not source.is_dir():
            raise FileNotFoundError(f"{name.replace('_', '-')} directory does not exist: {source}")

    validate_analysis_inputs(
        arguments.analysis,
        synthetic_root=arguments.synthetic_run,
        vision_root=arguments.vision_run,
    )
    inputs = load_inputs(arguments)
    arguments.output.mkdir(parents=True, exist_ok=False)
    configure_style()

    figures = {
        "architecture": architecture_figure(),
        "synthetic_results": synthetic_figure(inputs),
        "mnist_results": mnist_figure(inputs),
        "encoder_diagnostics": encoder_diagnostics_figure(inputs),
        "numerical_parallelism": numerical_figure(inputs),
    }
    try:
        for stem, figure in figures.items():
            save_figure(figure, arguments.output, stem)
    finally:
        for figure in figures.values():
            plt.close(figure)


def load_inputs(arguments: argparse.Namespace) -> dict[str, Any]:
    """Load inputs before creating the output directory, avoiding empty failed runs."""

    link_diagnostics = read_required_csv(arguments.vision_run / "link_diagnostics.csv.gz")
    validate_link_diagnostics(link_diagnostics)
    return {
        "synthetic_raw": read_csv_or_empty(arguments.synthetic_run / "per_sequence.csv.gz"),
        "vision_raw": read_csv_or_empty(arguments.vision_run / "per_sequence.csv.gz"),
        "link_diagnostics": link_diagnostics,
        "synthetic_summary": read_csv_or_empty(arguments.analysis / "synthetic_summary.csv"),
        "vision_summary": read_csv_or_empty(arguments.analysis / "vision_summary.csv"),
        "synthetic_adjacent": read_csv_or_empty(
            arguments.analysis / "synthetic_adjacent_summary.csv"
        ),
        "benchmark": read_csv_or_empty(arguments.benchmark / "timing_summary.csv"),
        "numerical_audit": read_json_or_empty(arguments.audit / "numerical_audit.json"),
        "raster_audit": read_json_or_empty(arguments.audit / "rasterization_audit.json"),
        "order_audit": read_json_or_empty(arguments.audit / "order_swap.json"),
    }


def read_csv_or_empty(path: Path) -> pd.DataFrame:
    """Read an optional table; an absent artifact is represented explicitly as empty."""

    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def read_required_csv(path: Path) -> pd.DataFrame:
    """Read a required table and name the missing artifact clearly."""

    if not path.is_file():
        raise FileNotFoundError(f"required diagnostics artifact does not exist: {path}")
    return pd.read_csv(path)


def read_json_or_empty(path: Path) -> dict[str, Any]:
    """Read an optional JSON object."""

    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def configure_style() -> None:
    """Apply a compact, accessible style suitable for two-column paper figures."""

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            "legend.frameon": False,
            "legend.fontsize": 8.0,
            "lines.linewidth": 1.8,
            "lines.markersize": 5.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def architecture_figure() -> Figure:
    """Show the data path and the boundary of the conditional exactness claim."""

    figure, axis = plt.subplots(figsize=(11.5, 4.7))
    axis.set_xlim(0.0, 12.0)
    axis.set_ylim(0.0, 5.1)
    axis.axis("off")

    exact_region = FancyBboxPatch(
        (4.15, 0.55),
        5.45,
        3.8,
        boxstyle="round,pad=0.12,rounding_size=0.12",
        facecolor="#EAF4FB",
        edgecolor="#0072B2",
        linewidth=1.8,
        linestyle="--",
        zorder=0,
    )
    axis.add_patch(exact_region)
    axis.text(
        6.875,
        4.25,
        "Exact ordered composition given the links\n(up to floating-point error)",
        ha="center",
        va="top",
        color="#005A8D",
        weight="bold",
    )

    box(
        axis,
        0.25,
        2.05,
        1.65,
        1.2,
        "Adjacent frames\n$x_{t-1}, x_t$",
        face="#F3F3F3",
        edge="#555555",
    )
    box(
        axis,
        2.15,
        1.8,
        1.75,
        1.7,
        "Frame-pair\nencoder\n$E(x_{t-1},x_t)$",
        face="#FFF2CC",
        edge="#A67600",
        linestyle="--",
    )
    box(
        axis,
        4.4,
        2.05,
        1.45,
        1.2,
        "Ordered link\n$a_t\\in SE(2)$",
        face="#DCEEFF",
        edge="#0072B2",
    )
    box(
        axis,
        6.15,
        1.65,
        1.7,
        2.0,
        "Associative scan\n\n$a_1\\diamond a_2=a_2a_1$\n(noncommutative)",
        face="#DCEEFF",
        edge="#0072B2",
    )
    box(
        axis,
        8.15,
        2.05,
        1.2,
        1.2,
        "Prefixes\n$p_t=a_t\\cdots a_1$",
        face="#DCEEFF",
        edge="#0072B2",
    )
    box(
        axis,
        9.9,
        1.8,
        1.85,
        1.7,
        "Pose / image\nreadout\n$\\rho(p_t)x_0$",
        face="#FFF2CC",
        edge="#A67600",
        linestyle="--",
    )

    for start, end in (
        ((1.9, 2.65), (2.15, 2.65)),
        ((3.9, 2.65), (4.4, 2.65)),
        ((5.85, 2.65), (6.15, 2.65)),
        ((7.85, 2.65), (8.15, 2.65)),
        ((9.35, 2.65), (9.9, 2.65)),
    ):
        arrow(axis, start, end)

    axis.text(
        3.025,
        1.47,
        "Estimated links are not guaranteed exact",
        ha="center",
        va="top",
        color="#7A5600",
    )
    axis.text(
        10.825,
        1.47,
        "Bilinear resampling and cropping\nare not exact group actions",
        ha="center",
        va="top",
        color="#7A5600",
    )
    axis.text(
        6.99,
        0.9,
        "Parallel depth $O(\\log T)$; work $O(T\\log T)$ for Hillis--Steele",
        ha="center",
        va="center",
        color="#005A8D",
    )
    axis.text(
        0.15,
        4.8,
        "Lie-Scan pipeline and exactness boundary",
        ha="left",
        va="top",
        fontsize=13,
        weight="bold",
    )
    return figure


def synthetic_figure(inputs: dict[str, Any]) -> Figure:
    """Plot the synthetic ordered-composition results and controls."""

    summary = inputs["synthetic_summary"]
    raw = inputs["synthetic_raw"]
    adjacent = inputs["synthetic_adjacent"]
    figure, axes = plt.subplots(2, 2, figsize=(12.0, 8.2))

    joint = filter_rows(summary, condition="joint")
    plot_error_by_length(
        axes[0, 0],
        joint,
        "Joint order + velocity shift",
        "Final landmark RMSE (pose units)",
    )
    annotate_missing_length(axes[0, 0], joint, requested=24)

    joint_raw = filter_rows(raw, condition="joint")
    selected, length_note = select_requested_length(joint_raw, requested=24)
    plot_seed_comparison(
        axes[0, 1],
        selected,
        title=length_title("Joint shift: method comparison", selected),
        ylabel="Final landmark RMSE (pose units)",
    )
    annotate_note(axes[0, 1], length_note)

    adjacent_extrapolation = filter_rows(adjacent, velocity_regime="extrapolation")
    selected_adjacent, adjacent_note = select_requested_length(
        adjacent_extrapolation, requested=24
    )
    plot_adjacent_recovery(
        axes[1, 0],
        selected_adjacent,
        length_title("Adjacent-swap displacement", selected_adjacent),
    )
    annotate_note(axes[1, 0], adjacent_note)

    controls = summary.loc[
        summary.get("condition", pd.Series(dtype=str)).isin(CONTROL_STYLE)
    ] if not summary.empty else summary
    selected_controls, control_note = select_requested_length(controls, requested=24)
    plot_commuting_controls(
        axes[1, 1],
        selected_controls,
        length_title("Commuting controls", selected_controls),
        condition_column="condition",
        styles=CONTROL_STYLE,
    )
    annotate_note(axes[1, 1], control_note)

    add_panel_labels(axes)
    handles = method_legend_handles(methods_in(summary))
    if handles:
        figure.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.005),
            ncol=min(4, len(handles)),
        )
    figure.suptitle("Synthetic pose integration", fontsize=14, weight="bold", y=0.995)
    figure.tight_layout(rect=(0.0, 0.10, 1.0, 0.97), h_pad=2.3, w_pad=1.8)
    return figure


def mnist_figure(inputs: dict[str, Any]) -> Figure:
    """Plot MNIST pose-integration results with perceptual error decomposition."""

    summary = inputs["vision_summary"]
    raw = inputs["vision_raw"]
    learned_joint = filter_rows(
        summary,
        evaluation_condition="joint_ood",
        link_tier="learned_link",
    )
    figure, axes = plt.subplots(2, 2, figsize=(12.0, 8.2))

    plot_error_by_length(
        axes[0, 0],
        learned_joint,
        "Estimated links: joint order + velocity shift",
        "Final landmark RMSE (normalized canvas)",
    )
    annotate_missing_length(axes[0, 0], learned_joint, requested=24)

    learned_joint_raw = filter_rows(
        raw,
        evaluation_condition="joint_ood",
        link_tier="learned_link",
    )
    selected, length_note = select_requested_length(learned_joint_raw, requested=24)
    plot_seed_comparison(
        axes[0, 1],
        selected,
        title=length_title("Estimated links: method comparison", selected),
        ylabel="Final landmark RMSE (normalized canvas)",
    )
    annotate_note(axes[0, 1], length_note)

    both_tiers = filter_rows(summary, evaluation_condition="joint_ood")
    selected_tiers, tier_note = select_requested_length(both_tiers, requested=24)
    plot_link_tiers(
        axes[1, 0],
        selected_tiers,
        length_title("Supplied vs estimated links", selected_tiers),
    )
    annotate_note(axes[1, 0], tier_note)

    selected_digits, digit_note = select_requested_length(learned_joint_raw, requested=24)
    plot_per_digit(
        axes[1, 1],
        selected_digits,
        length_title("Estimated-link error by digit", selected_digits),
    )
    annotate_note(axes[1, 1], digit_note)

    add_panel_labels(axes)
    handles = method_legend_handles(methods_in(learned_joint))
    if handles:
        figure.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.005),
            ncol=min(4, len(handles)),
        )
    figure.suptitle("Rotating and translating MNIST", fontsize=14, weight="bold", y=0.995)
    figure.tight_layout(rect=(0.0, 0.10, 1.0, 0.97), h_pad=2.3, w_pad=1.8)
    return figure


def encoder_diagnostics_figure(inputs: dict[str, Any]) -> Figure:
    """Plot frame-pair encoder errors against position, visibility, and digit."""

    records = select_diagnostic_regimes(inputs["link_diagnostics"])
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))

    plot_binned_encoder_metric(
        axes[0, 0],
        records.loc[records["primitive"] == "rotation"],
        x_column="initial_radius",
        metric_column="link_rotation_error_rad",
        metric_scale=180.0 / np.pi,
        title="Rotation links: position dependence",
        xlabel="Initial radius (normalized canvas units)",
        ylabel="Absolute rotation link error (degrees)",
    )
    plot_binned_encoder_metric(
        axes[0, 1],
        records.loc[records["primitive"] == "translation"],
        x_column="initial_radius",
        metric_column="link_translation_error",
        metric_scale=1.0,
        title="Translation links: position dependence",
        xlabel="Initial radius (normalized canvas units)",
        ylabel="Translation link error (normalized canvas units)",
    )
    plot_binned_encoder_metric(
        axes[1, 0],
        records,
        x_column="next_retained_mass",
        metric_column="link_landmark_rmse",
        metric_scale=1.0,
        title="Visibility dependence",
        xlabel="Foreground mass retained after motion",
        ylabel="Link landmark RMSE (normalized canvas units)",
    )
    plot_digit_encoder_metric(axes[1, 1], records)

    add_panel_labels(axes)
    regime_handles = []
    for regime, (_default_label, color, marker, linestyle) in REGIME_STYLE.items():
        regime_handles.append(
            Line2D(
                [],
                [],
                label=diagnostic_regime_label(records, regime),
                color=color,
                marker=marker,
                linestyle=linestyle,
            )
        )
    figure.legend(
        handles=regime_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.018),
        ncol=2,
    )
    figure.text(
        0.5,
        0.003,
        "Each point gives equal weight to each seed. Continuous axes use six pooled "
        "quantile bins; bands/error bars show ±1 SD across seed means when available.",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#444444",
    )
    figure.suptitle("Frame-pair encoder diagnostics", fontsize=14, weight="bold", y=0.995)
    figure.tight_layout(rect=(0.0, 0.10, 1.0, 0.96), h_pad=2.2, w_pad=2.0)
    return figure


def validate_link_diagnostics(records: pd.DataFrame) -> None:
    """Reject incomplete encoder diagnostics before creating any output files."""

    required = {
        "seed",
        "primitive",
        "initial_radius",
        "link_rotation_error_rad",
        "link_translation_error",
        "link_landmark_rmse",
        "next_retained_mass",
        "digit_label",
    }
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"link diagnostics are missing required columns: {sorted(missing)}")
    diagnostic_regime_column(records)
    primitives = set(records["primitive"].dropna().astype(str).str.lower())
    missing_primitives = {"rotation", "translation"} - primitives
    if missing_primitives:
        raise ValueError(
            "link diagnostics are missing required primitive rows: "
            f"{sorted(missing_primitives)}"
        )
    select_diagnostic_regimes(records)


def diagnostic_regime_column(records: pd.DataFrame) -> str:
    """Resolve the regime field used by current and earlier experiment artifacts."""

    for column in ("velocity_regime", "evaluation_condition", "regime", "condition"):
        if column in records:
            return column
    raise ValueError(
        "link diagnostics require one regime column: velocity_regime, "
        "evaluation_condition, regime, or condition"
    )


def select_diagnostic_regimes(records: pd.DataFrame) -> pd.DataFrame:
    """Select comparable training-support and velocity-extrapolation records."""

    regime_column = diagnostic_regime_column(records)
    raw_values = records[regime_column].dropna().astype(str).unique().tolist()
    normalized = {value: normalize_regime(value) for value in raw_values}
    train_value = first_matching_regime(
        normalized,
        ("mnist_train", "train", "training", "in_support"),
        contains="train",
    )
    extrapolation_value = first_matching_regime(
        normalized,
        (
            "mnist_extrapolation",
            "velocity_extrapolation",
            "joint_ood",
            "extrapolation",
            "extrap",
        ),
        contains="extrap",
    )
    if train_value is None or extrapolation_value is None:
        raise ValueError(
            "link diagnostics must contain training and extrapolation regimes; "
            f"found {sorted(raw_values)} in {regime_column!r}"
        )
    selected = records.loc[
        records[regime_column].isin((train_value, extrapolation_value))
    ].copy()
    selected["_plot_regime"] = selected[regime_column].map(
        {train_value: "train", extrapolation_value: "extrapolation"}
    )
    extrapolation_label = (
        "Joint OOD"
        if normalize_regime(extrapolation_value) == "joint_ood"
        else "Extrapolated velocity"
    )
    selected["_plot_label"] = selected[regime_column].map(
        {train_value: "Training velocity", extrapolation_value: extrapolation_label}
    )
    selected["primitive"] = selected["primitive"].astype(str).str.lower()
    return selected


def normalize_regime(value: str) -> str:
    """Normalize a regime label without weakening exact preferred matches."""

    return value.strip().lower().replace("-", "_").replace(" ", "_")


def first_matching_regime(
    normalized: dict[str, str], preferred: tuple[str, ...], *, contains: str
) -> str | None:
    """Return the raw label for the first preferred normalized regime."""

    for candidate in preferred:
        for raw_value, normalized_value in normalized.items():
            if normalized_value == candidate:
                return raw_value
    for raw_value, normalized_value in normalized.items():
        if contains in normalized_value:
            return raw_value
    return None


def diagnostic_regime_label(records: pd.DataFrame, regime: str) -> str:
    """Return the unambiguous display label attached during regime selection."""

    labels = records.loc[records["_plot_regime"] == regime, "_plot_label"].unique()
    if len(labels) != 1:
        raise ValueError(f"expected one display label for diagnostic regime {regime!r}")
    return str(labels[0])


def plot_binned_encoder_metric(
    axis: Axes,
    records: pd.DataFrame,
    *,
    x_column: str,
    metric_column: str,
    metric_scale: float,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    """Plot pooled-quantile bins after averaging rows within each seed."""

    if records.empty:
        raise ValueError(f"encoder diagnostic panel {title!r} has no matching rows")
    summary = binned_seed_summary(
        records,
        x_column=x_column,
        metric_column=metric_column,
        metric_scale=metric_scale,
        bin_count=6,
    )
    upper_values: list[float] = []
    for regime in REGIME_STYLE:
        rows = summary.loc[summary["_plot_regime"] == regime].sort_values("bin_index")
        if rows.empty:
            raise ValueError(f"encoder diagnostic panel {title!r} has no {regime} rows")
        _default_label, color, marker, linestyle = REGIME_STYLE[regime]
        label = diagnostic_regime_label(records, regime)
        x_values = rows["bin_center"].to_numpy(dtype=float)
        means = rows["metric_mean"].to_numpy(dtype=float)
        std = rows["metric_seed_std"].to_numpy(dtype=float)
        axis.plot(
            x_values,
            means,
            color=color,
            marker=marker,
            linestyle=linestyle,
            label=label,
        )
        available_std = np.where(np.isfinite(std), std, 0.0)
        lower = np.maximum(means - available_std, 0.0)
        upper = means + available_std
        axis.fill_between(
            x_values,
            lower,
            upper,
            where=np.isfinite(std),
            color=color,
            alpha=0.13,
            linewidth=0.0,
        )
        upper_values.extend(upper.tolist())
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    set_nonnegative_limits(axis, pd.Series(upper_values, dtype=float))


def binned_seed_summary(
    records: pd.DataFrame,
    *,
    x_column: str,
    metric_column: str,
    metric_scale: float,
    bin_count: int,
) -> pd.DataFrame:
    """Return equal-seed summaries in shared pooled-quantile bins."""

    columns = ["seed", "_plot_regime", x_column, metric_column]
    working = records[columns].copy()
    working[x_column] = pd.to_numeric(working[x_column], errors="coerce")
    working[metric_column] = pd.to_numeric(working[metric_column], errors="coerce")
    working = working.replace([np.inf, -np.inf], np.nan).dropna()
    if working.empty:
        raise ValueError(f"no finite {x_column}/{metric_column} diagnostic pairs")
    edges = np.unique(
        np.quantile(working[x_column].to_numpy(dtype=float), np.linspace(0.0, 1.0, bin_count + 1))
    )
    if len(edges) < 3:
        raise ValueError(f"{x_column} requires at least three distinct pooled bin edges")
    working["bin_index"] = pd.cut(
        working[x_column], bins=edges, include_lowest=True, labels=False
    )
    working["scaled_metric"] = working[metric_column] * metric_scale
    seed_means = (
        working.groupby(["_plot_regime", "seed", "bin_index"], observed=True)[
            "scaled_metric"
        ]
        .mean()
        .reset_index()
    )
    grouped = seed_means.groupby(["_plot_regime", "bin_index"], observed=True)[
        "scaled_metric"
    ]
    summary = grouped.agg(metric_mean="mean", metric_seed_std="std", seed_count="count")
    summary = summary.reset_index()
    centers = (edges[:-1] + edges[1:]) / 2.0
    summary["bin_index"] = summary["bin_index"].astype(int)
    summary["bin_center"] = summary["bin_index"].map(dict(enumerate(centers)))
    return summary


def plot_digit_encoder_metric(axis: Axes, records: pd.DataFrame) -> None:
    """Plot seed-balanced link landmark error for each MNIST digit."""

    working = records[["seed", "_plot_regime", "digit_label", "link_landmark_rmse"]].copy()
    working["digit_label"] = pd.to_numeric(working["digit_label"], errors="coerce")
    working["link_landmark_rmse"] = pd.to_numeric(
        working["link_landmark_rmse"], errors="coerce"
    )
    working = working.replace([np.inf, -np.inf], np.nan).dropna()
    if working.empty:
        raise ValueError("per-digit encoder diagnostic has no finite rows")
    seed_means = (
        working.groupby(["_plot_regime", "seed", "digit_label"], observed=True)[
            "link_landmark_rmse"
        ]
        .mean()
        .reset_index()
    )
    summary = (
        seed_means.groupby(["_plot_regime", "digit_label"], observed=True)[
            "link_landmark_rmse"
        ]
        .agg(metric_mean="mean", metric_seed_std="std", seed_count="count")
        .reset_index()
    )
    upper_values: list[float] = []
    for regime in REGIME_STYLE:
        rows = summary.loc[summary["_plot_regime"] == regime].sort_values("digit_label")
        if rows.empty:
            raise ValueError(f"per-digit encoder diagnostic has no {regime} rows")
        _default_label, color, marker, linestyle = REGIME_STYLE[regime]
        label = diagnostic_regime_label(records, regime)
        means = rows["metric_mean"].to_numpy(dtype=float)
        std = rows["metric_seed_std"].to_numpy(dtype=float)
        available_std = np.where(np.isfinite(std), std, 0.0)
        axis.errorbar(
            rows["digit_label"],
            means,
            yerr=np.where(np.isfinite(std), std, 0.0),
            color=color,
            marker=marker,
            linestyle=linestyle,
            capsize=2,
            label=label,
        )
        upper_values.extend((means + available_std).tolist())
    axis.set_title("Digit-specific link error")
    axis.set_xlabel("MNIST digit")
    axis.set_ylabel("Link landmark RMSE (normalized canvas units)")
    axis.set_xticks(range(10))
    set_nonnegative_limits(axis, pd.Series(upper_values, dtype=float))


def numerical_figure(inputs: dict[str, Any]) -> Figure:
    """Plot observed timing and annotate numerical and rasterization audits."""

    timing = inputs["benchmark"]
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 7.8))
    plot_timing(axes[0, 0], timing, "forward", "Forward pass")
    plot_timing(axes[0, 1], timing, "forward_backward", "Forward + backward")
    plot_speedup(axes[1, 0], timing)
    plot_audit_panel(
        axes[1, 1],
        inputs["numerical_audit"],
        inputs["raster_audit"],
        inputs["order_audit"],
    )
    add_panel_labels(axes)
    figure.suptitle("Numerical agreement and observed parallelism", fontsize=14, weight="bold")
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96), h_pad=2.2, w_pad=2.0)
    return figure


def plot_error_by_length(axis: Axes, records: pd.DataFrame, title: str, ylabel: str) -> None:
    """Plot across-seed means and one-standard-deviation bands versus sequence length."""

    required = {"method", "sequence_length", "final_landmark_rmse_mean"}
    if records.empty or not required.issubset(records.columns):
        unavailable(axis, "No matching sequence-length results")
        axis.set_title(title)
        return
    plotted = False
    for method in ordered_methods(records["method"]):
        method_rows = records.loc[records["method"] == method].sort_values("sequence_length")
        if method_rows.empty:
            continue
        label, color, marker, linestyle = style_for(method)
        lengths = method_rows["sequence_length"].to_numpy(dtype=float)
        means = method_rows["final_landmark_rmse_mean"].to_numpy(dtype=float)
        axis.plot(
            lengths,
            means,
            label=label,
            color=color,
            marker=marker,
            linestyle=linestyle,
        )
        std_column = "final_landmark_rmse_seed_std"
        if std_column in method_rows:
            std = method_rows[std_column].to_numpy(dtype=float)
            axis.fill_between(
                lengths,
                np.maximum(means - std, 0.0),
                means + std,
                color=color,
                alpha=0.10,
            )
        plotted = True
    if not plotted:
        unavailable(axis, "No matching sequence-length results")
    axis.set_title(title)
    axis.set_xlabel("Sequence length $T$")
    axis.set_ylabel(ylabel)
    axis.set_yscale("symlog", linthresh=1e-7)
    upper_values = records["final_landmark_rmse_mean"]
    if "final_landmark_rmse_seed_std" in records:
        upper_values = upper_values + records["final_landmark_rmse_seed_std"]
    set_nonnegative_limits(axis, upper_values)
    axis.set_xticks(sorted(records["sequence_length"].dropna().unique()))


def plot_seed_comparison(axis: Axes, records: pd.DataFrame, title: str, ylabel: str) -> None:
    """Plot per-seed means as points and the cross-seed mean as a horizontal tick."""

    required = {"method", "seed", "final_landmark_rmse"}
    if records.empty or not required.issubset(records.columns):
        unavailable(axis, "Requested method comparison unavailable")
        axis.set_title(title)
        return
    seed_means = (
        records.groupby(["method", "seed"], observed=True)["final_landmark_rmse"]
        .mean()
        .reset_index()
    )
    methods = ordered_methods(seed_means["method"])
    for index, method in enumerate(methods):
        values = seed_means.loc[
            seed_means["method"] == method, "final_landmark_rmse"
        ].to_numpy(dtype=float)
        _, color, marker, _ = style_for(method)
        offsets = np.linspace(-0.12, 0.12, len(values)) if len(values) > 1 else np.zeros(1)
        axis.scatter(
            index + offsets,
            values,
            color=color,
            marker=marker,
            edgecolor="white",
            linewidth=0.5,
            s=38,
            zorder=3,
        )
        axis.hlines(values.mean(), index - 0.25, index + 0.25, color="#111111", linewidth=2.0)
    axis.set_xticks(range(len(methods)), [style_for(method)[0] for method in methods], rotation=28)
    axis.set_ylabel(ylabel)
    axis.set_yscale("symlog", linthresh=1e-7)
    set_nonnegative_limits(axis, seed_means["final_landmark_rmse"])
    axis.set_title(title)
    axis.text(
        0.99,
        0.98,
        "points: seed means\nblack ticks: cross-seed means",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        color="#444444",
    )


def plot_adjacent_recovery(axis: Axes, records: pd.DataFrame, title: str) -> None:
    """Compare the true and predicted change caused by one adjacent swap."""

    required = {"method", "target_pair_gap_mean", "predicted_pair_gap_mean"}
    if records.empty or not required.issubset(records.columns):
        unavailable(axis, "Adjacent-swap audit unavailable")
        axis.set_title(title)
        return
    methods = ordered_methods(records["method"])
    selected = records.drop_duplicates("method").set_index("method")
    x_values = np.arange(len(methods), dtype=float)
    target = np.array([selected.loc[m, "target_pair_gap_mean"] for m in methods], dtype=float)
    predicted = np.array(
        [selected.loc[m, "predicted_pair_gap_mean"] for m in methods], dtype=float
    )
    axis.scatter(
        x_values - 0.10,
        target,
        marker="o",
        facecolors="none",
        edgecolors="#333333",
        linewidths=1.5,
        label="True swap displacement",
        zorder=3,
    )
    axis.scatter(
        x_values + 0.10,
        predicted,
        marker="x",
        color="#0072B2",
        linewidths=1.8,
        label="Predicted displacement",
        zorder=3,
    )
    for index, (left, right) in enumerate(zip(target, predicted, strict=True)):
        axis.plot([index - 0.10, index + 0.10], [left, right], color="#BBBBBB", linewidth=0.8)
    axis.set_xticks(x_values, [style_for(method)[0] for method in methods], rotation=28)
    axis.set_ylabel("Landmark displacement after swap")
    axis.set_title(title)
    axis.legend(loc="best")


def plot_commuting_controls(
    axis: Axes,
    records: pd.DataFrame,
    title: str,
    *,
    condition_column: str,
    styles: dict[str, tuple[str, str, str]],
) -> None:
    """Plot rotation-only and translation-only controls."""

    required = {condition_column, "method", "final_landmark_rmse_mean"}
    if records.empty or not required.issubset(records.columns):
        unavailable(axis, "Commuting-control results unavailable")
        axis.set_title(title)
        return
    methods = ordered_methods(records["method"])
    x_values = np.arange(len(methods), dtype=float)
    for condition, (label, color, marker) in styles.items():
        condition_rows = records.loc[records[condition_column] == condition].set_index("method")
        available = [
            (i, method)
            for i, method in enumerate(methods)
            if method in condition_rows.index
        ]
        if not available:
            continue
        positions = [item[0] for item in available]
        values = [condition_rows.loc[item[1], "final_landmark_rmse_mean"] for item in available]
        axis.plot(positions, values, color=color, marker=marker, linestyle="-", label=label)
    axis.set_xticks(x_values, [style_for(method)[0] for method in methods], rotation=28)
    axis.set_ylabel("Final landmark RMSE (pose units)")
    axis.set_yscale("symlog", linthresh=1e-7)
    set_nonnegative_limits(axis, records["final_landmark_rmse_mean"])
    axis.set_title(title)
    axis.legend(loc="best")


def plot_link_tiers(axis: Axes, records: pd.DataFrame, title: str) -> None:
    """Separate algebraic aggregation error from frame-pair link-estimation error."""

    required = {"link_tier", "method", "final_landmark_rmse_mean"}
    if records.empty or not required.issubset(records.columns):
        unavailable(axis, "Link-tier decomposition unavailable")
        axis.set_title(title)
        return
    methods = ordered_methods(records["method"])
    tier_styles = {
        "oracle_link": ("Supplied links", "o", "none"),
        "learned_link": ("Estimated links", "X", "full"),
    }
    for index, method in enumerate(methods):
        method_rows = records.loc[records["method"] == method].set_index("link_tier")
        _, color, _, _ = style_for(method)
        for offset, (tier, (_label, marker, fillstyle)) in zip(
            (-0.11, 0.11), tier_styles.items(), strict=True
        ):
            if tier not in method_rows.index:
                continue
            value = float(method_rows.loc[tier, "final_landmark_rmse_mean"])
            axis.plot(
                index + offset,
                value,
                marker=marker,
                color=color,
                markerfacecolor="white" if fillstyle == "none" else color,
                markeredgewidth=1.3,
                linestyle="none",
                markersize=7,
            )
        if set(tier_styles).issubset(method_rows.index):
            values = [
                float(method_rows.loc[tier, "final_landmark_rmse_mean"])
                for tier in tier_styles
            ]
            axis.plot([index - 0.11, index + 0.11], values, color="#BBBBBB", linewidth=0.8)
    axis.set_xticks(range(len(methods)), [style_for(method)[0] for method in methods], rotation=28)
    axis.set_ylabel("Final landmark RMSE (normalized canvas)")
    axis.set_yscale("symlog", linthresh=1e-7)
    set_nonnegative_limits(axis, records["final_landmark_rmse_mean"])
    axis.set_title(title)
    axis.legend(
        handles=[
            Line2D(
                [],
                [],
                marker=marker,
                markerfacecolor="white" if fillstyle == "none" else "#555555",
                markeredgecolor="#555555",
                linestyle="none",
                label=label,
            )
            for label, marker, fillstyle in tier_styles.values()
        ],
        loc="best",
    )


def plot_per_digit(axis: Axes, records: pd.DataFrame, title: str) -> None:
    """Plot primary errors by MNIST label to expose digit-specific failures."""

    required = {"digit_label", "method", "final_landmark_rmse"}
    if records.empty or not required.issubset(records.columns):
        unavailable(axis, "Per-digit primary errors unavailable")
        axis.set_title(title)
        return
    means = (
        records.groupby(["digit_label", "method"], observed=True)["final_landmark_rmse"]
        .mean()
        .reset_index()
    )
    preferred = ("lie_scan", "bch2", "factorized", "lie_additive")
    methods = [method for method in preferred if method in set(means["method"])]
    for method in methods:
        method_rows = means.loc[means["method"] == method].sort_values("digit_label")
        label, color, marker, linestyle = style_for(method)
        axis.plot(
            method_rows["digit_label"],
            method_rows["final_landmark_rmse"],
            label=label,
            color=color,
            marker=marker,
            linestyle=linestyle,
        )
    axis.set_xticks(range(10))
    axis.set_xlabel("MNIST digit")
    axis.set_ylabel("Final landmark RMSE (normalized canvas)")
    axis.set_title(title)


def plot_timing(axis: Axes, timing: pd.DataFrame, direction: str, title: str) -> None:
    """Plot median elapsed time with interquartile intervals."""

    required = {"implementation", "direction", "length", "median_ms", "q1_ms", "q3_ms"}
    if timing.empty or not required.issubset(timing.columns):
        unavailable(axis, "Timing results unavailable")
        axis.set_title(title)
        return
    selected = timing.loc[timing["direction"] == direction]
    implementation_styles = {
        "serial": ("Serial loop", "#D55E00", "s", "--"),
        "hillis_steele": ("Hillis--Steele scan", "#0072B2", "o", "-"),
    }
    for implementation, (label, color, marker, linestyle) in implementation_styles.items():
        rows = selected.loc[selected["implementation"] == implementation].sort_values("length")
        if rows.empty:
            continue
        medians = rows["median_ms"].to_numpy(dtype=float)
        lower = medians - rows["q1_ms"].to_numpy(dtype=float)
        upper = rows["q3_ms"].to_numpy(dtype=float) - medians
        axis.errorbar(
            rows["length"],
            medians,
            yerr=np.vstack((lower, upper)),
            label=label,
            color=color,
            marker=marker,
            linestyle=linestyle,
            capsize=2,
        )
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xlabel("Sequence length $T$")
    axis.set_ylabel("Observed time (ms; median and IQR)")
    axis.set_title(title)
    axis.legend(loc="best")
    if "device" in selected and not selected.empty:
        device = ", ".join(sorted(selected["device"].astype(str).unique()))
        batch = ", ".join(sorted(selected["batch_size"].astype(str).unique()))
        axis.text(
            0.02,
            0.98,
            f"device: {device}; batch: {batch}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=7.5,
            color="#444444",
        )


def plot_speedup(axis: Axes, timing: pd.DataFrame) -> None:
    """Plot the observed serial-to-scan timing ratio."""

    required = {"implementation", "direction", "length", "median_ms"}
    if timing.empty or not required.issubset(timing.columns):
        unavailable(axis, "Timing results unavailable")
        axis.set_title("Observed speedup")
        return
    colors = {"forward": "#0072B2", "forward_backward": "#009E73"}
    labels = {"forward": "Forward", "forward_backward": "Forward + backward"}
    for direction in ("forward", "forward_backward"):
        selected = timing.loc[timing["direction"] == direction]
        pivot = selected.pivot_table(
            index="length", columns="implementation", values="median_ms", aggfunc="first"
        )
        if not {"serial", "hillis_steele"}.issubset(pivot.columns):
            continue
        ratio = pivot["serial"] / pivot["hillis_steele"]
        axis.plot(
            ratio.index,
            ratio,
            color=colors[direction],
            marker="o" if direction == "forward" else "s",
            linestyle="-" if direction == "forward" else "--",
            label=labels[direction],
        )
    axis.axhline(1.0, color="#555555", linestyle=":", linewidth=1.2)
    axis.set_xscale("log", base=2)
    axis.set_xlabel("Sequence length $T$")
    axis.set_ylabel("Speedup = serial time / scan time")
    axis.set_title("Observed speedup")
    axis.legend(loc="best")
    axis.text(
        0.02,
        0.98,
        "Scan depth $O(\\log T)$; serial depth $O(T)$\n"
        "Hillis--Steele work $O(T\\log T)$",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        color="#444444",
    )


def plot_audit_panel(
    axis: Axes,
    numerical: dict[str, Any],
    raster: dict[str, Any],
    order: dict[str, Any],
) -> None:
    """Render audit values without substituting defaults for missing measurements."""

    axis.axis("off")
    axis.set_title("Numerical and representation audit", loc="left")
    if not numerical and not raster and not order:
        unavailable(axis, "Audit results unavailable")
        return
    lines: list[str] = []
    length = numerical.get("length")
    batch = numerical.get("batch_size")
    if length is not None and batch is not None:
        lines.append(f"Scan vs serial, T={length}, batch={batch}")
    append_measurement(
        lines, "  max |difference| (float64)", numerical, "scan_loop_max_abs_float64"
    )
    append_measurement(
        lines, "  max |difference| (float32)", numerical, "scan_loop_max_abs_float32"
    )
    append_measurement(
        lines,
        "  max gradient difference (float64)",
        numerical,
        "scan_loop_gradient_max_abs_float64",
    )
    append_measurement(
        lines,
        "Dynamic-gauge residual (float64)",
        numerical,
        "dynamic_gauge_max_abs_float64",
    )
    for label, key in (
        ("Finite-group scan exactly equal", "finite_scan_loop_exact"),
        ("Finite image action exactly equal", "finite_image_action_exact"),
        ("Finite dynamic gauge exactly equal", "finite_dynamic_gauge_exact"),
    ):
        if key in numerical:
            lines.append(f"{label}: {'yes' if numerical[key] else 'no'}")
    append_measurement(
        lines,
        "Bilinear-warp relative residual (mean)",
        raster,
        "relative_residual_mean",
    )
    append_measurement(
        lines,
        "Bilinear-warp relative residual (95th pct.)",
        raster,
        "relative_residual_p95",
    )
    append_measurement(lines, "RT vs TR translation gap", order, "rt_tr_translation_gap")
    axis.text(
        0.02,
        0.94,
        "\n".join(lines),
        transform=axis.transAxes,
        ha="left",
        va="top",
        family="DejaVu Sans Mono",
        fontsize=8.1,
        linespacing=1.45,
    )
    axis.text(
        0.02,
        0.05,
        "Exactness applies to ordered group composition.\n"
        "Pixel interpolation is measured separately and is not exact.",
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        color="#7A5600",
        weight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFF2CC", "edgecolor": "#A67600"},
    )


def append_measurement(
    lines: list[str], label: str, values: dict[str, Any], key: str
) -> None:
    """Append a measured value only when that key is present in the artifact."""

    if key not in values:
        return
    value = values[key]
    formatted = f"{value:.3e}" if isinstance(value, float) else str(value)
    lines.append(f"{label}: {formatted}")


def set_nonnegative_limits(axis: Axes, values: pd.Series) -> None:
    """Reserve marker headroom while retaining zero-valued exact controls."""

    finite = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    maximum = float(finite.max()) if len(finite) else 0.0
    axis.set_ylim(bottom=0.0, top=1.25 * maximum if maximum > 0.0 else 1.0)


def filter_rows(records: pd.DataFrame, **conditions: object) -> pd.DataFrame:
    """Filter a table, returning an empty frame when a requested column is absent."""

    selected = records
    for column, value in conditions.items():
        if column not in selected:
            return records.iloc[0:0].copy()
        selected = selected.loc[selected[column] == value]
    return selected.copy()


def select_requested_length(
    records: pd.DataFrame, *, requested: int
) -> tuple[pd.DataFrame, str | None]:
    """Select T=requested, or the longest measured T with an explicit disclosure."""

    if records.empty or "sequence_length" not in records:
        return records.iloc[0:0].copy(), f"T={requested} unavailable"
    lengths = sorted(int(value) for value in records["sequence_length"].dropna().unique())
    if not lengths:
        return records.iloc[0:0].copy(), f"T={requested} unavailable"
    selected_length = requested if requested in lengths else lengths[-1]
    note = None
    if selected_length != requested:
        note = f"T={requested} unavailable; showing longest measured T={selected_length}"
    return records.loc[records["sequence_length"] == selected_length].copy(), note


def annotate_missing_length(axis: Axes, records: pd.DataFrame, *, requested: int) -> None:
    """Disclose when a length-curve input omits the pre-specified primary length."""

    if "sequence_length" not in records or requested not in set(records["sequence_length"]):
        annotate_note(axis, f"T={requested} unavailable in this run")


def annotate_note(axis: Axes, note: str | None) -> None:
    """Place a compact, high-contrast data-availability note on a panel."""

    if note is None:
        return
    axis.text(
        0.02,
        0.02,
        note,
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.4,
        color="#7A5600",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFF2CC", "edgecolor": "#A67600"},
        zorder=10,
    )


def length_title(prefix: str, records: pd.DataFrame) -> str:
    """Add the actual plotted sequence length to a panel title."""

    if records.empty or "sequence_length" not in records:
        return prefix
    lengths = records["sequence_length"].dropna().unique()
    return f"{prefix} ($T={int(lengths[0])}$)" if len(lengths) == 1 else prefix


def ordered_methods(values: pd.Series) -> list[str]:
    """Return stable method order while excluding the serial numerical duplicate."""

    present = {str(value) for value in values.dropna().unique() if str(value) != "serial"}
    ordered = [method for method in METHOD_ORDER if method in present]
    return ordered + sorted(present - set(ordered))


def methods_in(records: pd.DataFrame) -> list[str]:
    """Return methods present in a table in stable order."""

    return ordered_methods(records["method"]) if "method" in records else []


def style_for(method: str) -> tuple[str, str, str, str]:
    """Return a stable accessible style, including a conservative unknown fallback."""

    return METHOD_STYLE.get(method, (method.replace("_", " ").title(), "#555555", "o", "-"))


def method_legend_handles(methods: list[str]) -> list[Line2D]:
    """Create one shared method legend without serial composition."""

    handles = []
    for method in methods:
        label, color, marker, linestyle = style_for(method)
        handles.append(
            Line2D([], [], label=label, color=color, marker=marker, linestyle=linestyle)
        )
    return handles


def unavailable(axis: Axes, message: str) -> None:
    """Mark an unavailable panel rather than substituting or fabricating data."""

    axis.text(
        0.5,
        0.5,
        message,
        transform=axis.transAxes,
        ha="center",
        va="center",
        color="#666666",
        style="italic",
    )
    axis.set_xticks([])
    axis.set_yticks([])


def add_panel_labels(axes: np.ndarray[Any, Any]) -> None:
    """Label panels in reading order."""

    for label, axis in zip("abcd", axes.flat, strict=True):
        axis.text(
            -0.02,
            1.08,
            label,
            transform=axis.transAxes,
            fontsize=12,
            weight="bold",
            ha="right",
            va="top",
        )


def box(
    axis: Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    label: str,
    *,
    face: str,
    edge: str,
    linestyle: str = "-",
) -> None:
    """Draw one labeled architecture block."""

    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.08,rounding_size=0.08",
        facecolor=face,
        edgecolor=edge,
        linewidth=1.6,
        linestyle=linestyle,
    )
    axis.add_patch(patch)
    axis.text(x + width / 2.0, y + height / 2.0, label, ha="center", va="center")


def arrow(axis: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    """Draw an architecture arrow."""

    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.4,
            color="#333333",
        )
    )


def save_figure(figure: Figure, output: Path, stem: str) -> None:
    """Save vector and 300 dpi raster versions of one figure."""

    figure.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    figure.savefig(output / f"{stem}.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
