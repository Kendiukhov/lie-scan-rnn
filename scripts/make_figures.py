#!/usr/bin/env python3
"""Create publication figures from immutable Lie-Scan experiment artifacts."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from lie_scan.result_validation import (
    CALIBRATION_NO_GO_FAILED_GATES,
    SYNTHETIC_CONTROL_CONDITIONS,
    SYNTHETIC_PERMUTATION_CONDITIONS,
    VISION_CONTROL_CONDITIONS,
    VISION_LINK_TIERS,
    VISION_PERMUTATION_CONDITIONS,
    validate_analysis_inputs,
    validate_no_go_analysis_inputs,
)

# Okabe--Ito-derived colors, paired with distinct markers and line styles so that
# methods remain distinguishable in grayscale and for readers with color-vision deficits.
METHOD_STYLE = {
    "lie_scan": ("Lie-Scan", "#0072B2", "o", "-"),
    "bch2": ("BCH-2", "#E69F00", "s", "--"),
    "factorized": ("Factorized", "#D55E00", "^", "-."),
    "lie_additive": ("Lie-additive", "#CC79A7", "D", ":"),
    "gru": ("GRU", "#009E73", "v", "--"),
    "independent_flow_gru": ("Indep.-flow GRU", "#56B4E9", "P", "-."),
    "learned_pose_composer": ("Composer", "#7A5C00", "X", ":"),
    "serial": ("Serial composition", "#111111", "+", "-"),
}
METHOD_ORDER = tuple(METHOD_STYLE)
CONTROL_STYLE = {
    "translation-control": ("Translations only", "#009E73", "o"),
    "rotation-control": ("Rotations only", "#CC79A7", "s"),
}
REGIME_STYLE = {
    "train": ("Training magnitudes", "#0072B2", "o", "-"),
    "extrapolation": ("Extrapolated magnitudes", "#D55E00", "s", "--"),
}
SYNTHETIC_CONDITIONS = (*SYNTHETIC_PERMUTATION_CONDITIONS, *SYNTHETIC_CONTROL_CONDITIONS)
VISION_CONDITIONS = (*VISION_PERMUTATION_CONDITIONS, *VISION_CONTROL_CONDITIONS)
CONDITION_LABELS = {
    "even": "In-support order and velocity",
    "odd": "Order OOD",
    "interpolation": "Velocity interpolation",
    "extrapolation": "Velocity extrapolation",
    "joint": "Joint order and velocity OOD",
    "commutator": "Commutator word",
    "rotation-control": "Rotations only",
    "translation-control": "Translations only",
}
TIER_STYLE = {
    "learned_link": ("Estimated links", "-", "full"),
    "oracle_link": ("Supplied links", "--", "none"),
}
TIER_COLOR = {"learned_link": "#D55E00", "oracle_link": "#0072B2"}


def vision_condition_for(program: str, magnitude_regime: str) -> str:
    """Resolve a condition by semantics so plots track validated naming changes."""

    matches = [
        name
        for name, specification in VISION_PERMUTATION_CONDITIONS.items()
        if specification == (program, magnitude_regime)
    ]
    if len(matches) != 1:
        raise ValueError(
            "expected one vision condition for "
            f"program={program!r}, magnitude_regime={magnitude_regime!r}"
        )
    return matches[0]


def vision_condition_label(condition: str) -> str:
    """Describe a visual path without implying that path order was learned."""

    if condition in VISION_PERMUTATION_CONDITIONS:
        program, magnitude_regime = VISION_PERMUTATION_CONDITIONS[condition]
        program_label = {"even": "Even path", "odd": "Odd path"}[program]
        magnitude_label = {
            "mnist_train": "in-support magnitudes",
            "mnist_interior": "interior magnitudes",
            "mnist_extrapolation": "extrapolated magnitudes",
        }[magnitude_regime]
        return f"{program_label}, {magnitude_label}"
    if condition in VISION_CONTROL_CONDITIONS:
        program, _magnitude_regime = VISION_CONTROL_CONDITIONS[condition]
        return {
            "commutator": "Commutator word",
            "rotation": "Rotations only",
            "translation": "Translations only",
        }[program]
    raise ValueError(f"unknown vision condition: {condition!r}")


def vision_condition_short_label(condition: str) -> str:
    """Return compact labels for the two covariance diagnostic paths."""

    program, magnitude_regime = VISION_PERMUTATION_CONDITIONS[condition]
    program_label = {"even": "Even", "odd": "Odd"}[program]
    magnitude_label = {
        "mnist_train": "support",
        "mnist_interior": "interior",
        "mnist_extrapolation": "extrapolated",
    }[magnitude_regime]
    return f"{program_label}/{magnitude_label}"


def covariance_condition_order() -> tuple[str, str]:
    """Return the prespecified even/support and odd/extrapolated covariance conditions."""

    return (
        vision_condition_for("even", "mnist_train"),
        vision_condition_for("odd", "mnist_extrapolation"),
    )


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse a mutually exclusive completed-vision or calibration-stop input."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-run", type=Path, required=True)
    outcome = parser.add_mutually_exclusive_group(required=True)
    outcome.add_argument("--vision-run", type=Path)
    outcome.add_argument("--calibration-no-go", type=Path)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def figure_stems(arguments: argparse.Namespace) -> tuple[str, ...]:
    """Return the exact output set for the selected evidential mode."""

    common = (
        "architecture",
        "synthetic_results",
        "synthetic_all_conditions",
        "synthetic_adjacent_all_conditions",
    )
    if arguments.calibration_no_go is not None:
        return (*common, "calibration_no_go", "numerical_parallelism")
    return (
        *common,
        "mnist_results",
        "vision_all_conditions",
        "encoder_diagnostics",
        "encoder_covariance",
        "numerical_parallelism",
    )


def main() -> None:
    arguments = parse_arguments()

    source_names = ["synthetic_run", "analysis", "benchmark", "audit"]
    source_names.append(
        "calibration_no_go" if arguments.calibration_no_go is not None else "vision_run"
    )
    for name in source_names:
        source = getattr(arguments, name)
        if not source.is_dir():
            raise FileNotFoundError(f"{name.replace('_', '-')} directory does not exist: {source}")

    if arguments.calibration_no_go is not None:
        validate_no_go_analysis_inputs(
            arguments.analysis,
            synthetic_root=arguments.synthetic_run,
            calibration_root=arguments.calibration_no_go,
        )
        inputs = load_no_go_inputs(arguments)
    else:
        assert arguments.vision_run is not None
        validate_analysis_inputs(
            arguments.analysis,
            synthetic_root=arguments.synthetic_run,
            vision_root=arguments.vision_run,
        )
        inputs = load_inputs(arguments)
    arguments.output.mkdir(parents=True, exist_ok=False)
    configure_style()

    all_figures = {
        "architecture": architecture_figure(),
        "synthetic_results": synthetic_figure(inputs),
        "synthetic_all_conditions": synthetic_all_conditions_figure(inputs),
        "synthetic_adjacent_all_conditions": synthetic_adjacent_all_conditions_figure(inputs),
        "numerical_parallelism": numerical_figure(inputs),
    }
    if arguments.calibration_no_go is not None:
        all_figures["calibration_no_go"] = calibration_no_go_figure(inputs)
    else:
        all_figures.update(
            {
                "mnist_results": mnist_figure(inputs),
                "vision_all_conditions": vision_all_conditions_figure(inputs),
                "encoder_diagnostics": encoder_diagnostics_figure(inputs),
                "encoder_covariance": encoder_covariance_figure(inputs),
            }
        )
    figures = {stem: all_figures[stem] for stem in figure_stems(arguments)}
    try:
        for stem, figure in figures.items():
            save_figure(figure, arguments.output, stem)
    finally:
        for figure in figures.values():
            plt.close(figure)


def load_inputs(arguments: argparse.Namespace) -> dict[str, Any]:
    """Load inputs before creating the output directory, avoiding empty failed runs."""

    link_diagnostics = read_required_csv(arguments.vision_run / "link_diagnostics.csv.gz")
    encoder_covariance = read_required_csv(arguments.vision_run / "encoder_covariance.csv.gz")
    validate_link_diagnostics(link_diagnostics)
    return {
        "synthetic_raw": read_required_csv(arguments.synthetic_run / "per_sequence.csv.gz"),
        "vision_raw": read_required_csv(arguments.vision_run / "per_sequence.csv.gz"),
        "link_diagnostics": link_diagnostics,
        "encoder_covariance": encoder_covariance,
        "synthetic_summary": read_required_csv(arguments.analysis / "synthetic_summary.csv"),
        "vision_summary": read_required_csv(arguments.analysis / "vision_summary.csv"),
        "synthetic_adjacent": read_required_csv(
            arguments.analysis / "synthetic_adjacent_summary.csv"
        ),
        "benchmark": read_csv_or_empty(arguments.benchmark / "timing_summary.csv"),
        "numerical_audit": read_json_or_empty(arguments.audit / "numerical_audit.json"),
        "raster_audit": read_json_or_empty(arguments.audit / "rasterization_audit.json"),
        "order_audit": read_json_or_empty(arguments.audit / "order_swap.json"),
    }


def load_no_go_inputs(arguments: argparse.Namespace) -> dict[str, Any]:
    """Load only synthetic, calibration, timing, and audit evidence after a no-go."""

    calibration_root = arguments.calibration_no_go
    if not isinstance(calibration_root, Path):
        raise ValueError("no-go figures require --calibration-no-go")
    calibration_summary = read_required_json(arguments.analysis / "calibration_summary.json")
    return {
        "synthetic_raw": read_required_csv(arguments.synthetic_run / "per_sequence.csv.gz"),
        "synthetic_summary": read_required_csv(arguments.analysis / "synthetic_summary.csv"),
        "synthetic_adjacent": read_required_csv(
            arguments.analysis / "synthetic_adjacent_summary.csv"
        ),
        "calibration_history": read_required_csv(calibration_root / "encoder_history.csv"),
        "calibration_summary": calibration_summary,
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


def read_required_json(path: Path) -> dict[str, Any]:
    """Read a required JSON mapping."""

    if not path.is_file():
        raise FileNotFoundError(f"required JSON artifact does not exist: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def configure_style() -> None:
    """Apply an accessible style at the manuscript's final full-column width."""

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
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
            "lines.linewidth": 1.5,
            "lines.markersize": 4.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def architecture_figure() -> Figure:
    """Show the data path and the boundary of the conditional exactness claim."""

    figure, axis = plt.subplots(figsize=(7.2, 3.9))
    axis.set_xlim(0.0, 12.0)
    axis.set_ylim(0.0, 6.0)
    axis.axis("off")

    exact_region = FancyBboxPatch(
        (3.85, 0.55),
        5.70,
        4.40,
        boxstyle="round,pad=0.12,rounding_size=0.12",
        facecolor="#EAF4FB",
        edgecolor="#0072B2",
        linewidth=1.8,
        linestyle="--",
        zorder=0,
    )
    axis.add_patch(exact_region)
    axis.text(
        6.70,
        4.78,
        "Exact ordered composition given the links\n(up to floating-point error)",
        ha="center",
        va="top",
        color="#005A8D",
        weight="bold",
    )

    box(
        axis,
        0.10,
        2.25,
        1.55,
        1.45,
        "Adjacent\nframes\n$x_{t-1}, x_t$",
        face="#F3F3F3",
        edge="#555555",
    )
    box(
        axis,
        1.85,
        2.00,
        1.75,
        1.95,
        "Frame-pair\nencoder\n$E(x_{t-1},x_t)$",
        face="#FFF2CC",
        edge="#A67600",
        linestyle="--",
    )
    box(
        axis,
        4.05,
        2.25,
        1.40,
        1.45,
        "Ordered\nlink\n$a_t\\in SE(2)$",
        face="#DCEEFF",
        edge="#0072B2",
    )
    box(
        axis,
        5.70,
        1.95,
        2.00,
        2.05,
        "Associative\nscan\n$a_1\\diamond a_2=a_2a_1$\n(order matters)",
        face="#DCEEFF",
        edge="#0072B2",
    )
    box(
        axis,
        7.95,
        2.25,
        1.35,
        1.45,
        "Prefixes\n$P_t=a_t\\cdots a_1$",
        face="#DCEEFF",
        edge="#0072B2",
    )
    box(
        axis,
        9.60,
        1.95,
        2.25,
        2.05,
        "Pose / image\nreadout\n$p_t=P_t p_0$\n$\\rho(p_t)x_{\\rm ref}$",
        face="#FFF2CC",
        edge="#A67600",
        linestyle="--",
    )

    for start, end in (
        ((1.65, 2.975), (1.85, 2.975)),
        ((3.60, 2.975), (4.05, 2.975)),
        ((5.45, 2.975), (5.70, 2.975)),
        ((7.70, 2.975), (7.95, 2.975)),
        ((9.30, 2.975), (9.60, 2.975)),
    ):
        arrow(axis, start, end)

    axis.text(
        2.725,
        1.62,
        "Estimated links:\nnot guaranteed exact",
        ha="center",
        va="top",
        color="#7A5600",
        fontsize=7.5,
    )
    axis.text(
        10.725,
        1.62,
        "Bilinear readout:\nnot exact under resampling/cropping",
        ha="center",
        va="top",
        color="#7A5600",
        fontsize=7.5,
    )
    axis.text(
        6.70,
        0.82,
        "Hillis--Steele scan: depth $O(\\log T)$, work $O(T\\log T)$",
        ha="center",
        va="center",
        color="#005A8D",
        fontsize=7.5,
    )
    axis.text(
        0.15,
        5.85,
        "Lie-Scan pipeline and exactness boundary",
        ha="left",
        va="top",
        fontsize=12,
        weight="bold",
    )
    return figure


def synthetic_figure(inputs: dict[str, Any]) -> Figure:
    """Plot the synthetic ordered-composition results and controls."""

    summary = inputs["synthetic_summary"]
    raw = inputs["synthetic_raw"]
    adjacent = inputs["synthetic_adjacent"]
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 6.2))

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
    selected_adjacent, adjacent_note = select_requested_length(adjacent_extrapolation, requested=24)
    plot_adjacent_recovery(
        axes[1, 0],
        selected_adjacent,
        length_title("Adjacent-swap displacement", selected_adjacent),
    )
    annotate_note(axes[1, 0], adjacent_note)

    controls = (
        summary.loc[summary.get("condition", pd.Series(dtype=str)).isin(CONTROL_STYLE)]
        if not summary.empty
        else summary
    )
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
    figure.suptitle("Synthetic pose integration", fontsize=12, weight="bold", y=0.995)
    figure.tight_layout(rect=(0.02, 0.15, 0.99, 0.95), h_pad=3.2, w_pad=2.0)
    return figure


def synthetic_all_conditions_figure(inputs: dict[str, Any]) -> Figure:
    """Show every non-paired endpoint condition at every compatible length."""

    summary = inputs["synthetic_summary"]
    require_exact_values(summary, "condition", SYNTHETIC_CONDITIONS, "synthetic conditions")
    methods = methods_in(summary)
    figure, axes = plt.subplots(4, 2, figsize=(7.2, 8.4), sharex=True, sharey=True)
    lengths = sorted(int(value) for value in summary["sequence_length"].unique())
    plotted = summary.loc[summary["method"].isin(methods)]
    upper = plotted["final_landmark_rmse_mean"] + plotted["final_landmark_rmse_seed_std"]

    for axis, condition in zip(axes.flat, SYNTHETIC_CONDITIONS, strict=True):
        condition_rows = summary.loc[summary["condition"] == condition]
        for method in methods:
            rows = condition_rows.loc[condition_rows["method"] == method].sort_values(
                "sequence_length"
            )
            if rows.empty:
                raise ValueError(f"synthetic supplement has no rows for {condition}/{method}")
            label, color, marker, linestyle = style_for(method)
            means = rows["final_landmark_rmse_mean"].to_numpy(dtype=float)
            std = rows["final_landmark_rmse_seed_std"].to_numpy(dtype=float)
            x_values = rows["sequence_length"].to_numpy(dtype=float)
            axis.plot(
                x_values,
                means,
                label=label,
                color=color,
                marker=marker,
                linestyle=linestyle,
            )
            axis.fill_between(
                x_values,
                np.maximum(means - std, 0.0),
                means + std,
                color=color,
                alpha=0.10,
                linewidth=0.0,
            )
        axis.set_title(CONDITION_LABELS[condition])
        axis.set_xscale("log", base=2)
        axis.set_yscale("symlog", linthresh=1e-7)
        axis.set_xticks(lengths, [str(length) for length in lengths])
        set_nonnegative_limits(axis, upper)

    for axis in axes[-1, :]:
        axis.set_xlabel("Sequence length $T$")
    figure.supylabel("Final landmark RMSE (pose units)", x=0.012, fontsize=8.5)
    add_panel_labels(axes)
    figure.legend(
        handles=method_legend_handles(methods),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.052),
        ncol=4,
    )
    figure.text(
        0.5,
        0.004,
        "All eight non-paired endpoint conditions and compatible lengths are shown.\n"
        "Every named method except serial is included; the paired-swap diagnostic is separate.\n"
        "Lines are equal-seed means; bands show ±1 SD across seed means.\n"
        "Serial duplicates Lie-Scan algebraically and is omitted.",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="#444444",
    )
    figure.suptitle(
        "Synthetic endpoint results; paired-swap diagnostic shown separately",
        fontsize=12,
        weight="bold",
        y=0.997,
    )
    figure.tight_layout(rect=(0.035, 0.15, 0.995, 0.965), h_pad=1.8, w_pad=1.8)
    return figure


def synthetic_adjacent_all_conditions_figure(inputs: dict[str, Any]) -> Figure:
    """Show paired adjacent-swap recovery across both regimes and every length."""

    adjacent = inputs["synthetic_adjacent"]
    required = {
        "velocity_regime",
        "sequence_length",
        "method",
        "pair_gap_abs_error_mean",
        "pair_gap_abs_error_seed_std",
    }
    missing = required - set(adjacent)
    if missing:
        raise ValueError(f"adjacent-swap summary is missing columns: {sorted(missing)}")
    regimes = ("train", "extrapolation")
    require_exact_values(adjacent, "velocity_regime", regimes, "adjacent-swap regimes")
    methods = tuple(method for method in methods_in(adjacent) if method != "serial")
    if not methods:
        raise ValueError("adjacent-swap summary contains no non-serial methods")
    lengths = sorted(int(value) for value in adjacent["sequence_length"].unique())

    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), sharex=True, sharey=True)
    for axis, regime in zip(axes, regimes, strict=True):
        regime_rows = adjacent.loc[adjacent["velocity_regime"] == regime]
        for method in methods:
            rows = regime_rows.loc[regime_rows["method"] == method].sort_values(
                "sequence_length"
            )
            if rows.empty or rows["sequence_length"].nunique() != len(lengths):
                raise ValueError(
                    f"adjacent-swap supplement has incomplete lengths for {regime}/{method}"
                )
            label, color, marker, linestyle = style_for(method)
            x_values = rows["sequence_length"].to_numpy(dtype=float)
            means = rows["pair_gap_abs_error_mean"].to_numpy(dtype=float)
            std = rows["pair_gap_abs_error_seed_std"].to_numpy(dtype=float)
            axis.plot(
                x_values,
                means,
                label=label,
                color=color,
                marker=marker,
                linestyle=linestyle,
            )
            axis.fill_between(
                x_values,
                np.maximum(means - std, np.finfo(float).tiny),
                means + std,
                color=color,
                alpha=0.10,
                linewidth=0.0,
            )
        axis.set_title(REGIME_STYLE[regime][0])
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xticks(lengths, [str(length) for length in lengths])
        axis.set_xlabel("Sequence length $T$")
    axes[0].set_ylabel(r"Absolute gap-magnitude error $|\hat d-d|$ (pose units)")
    add_panel_labels(axes)
    figure.legend(
        handles=method_legend_handles(methods),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=4,
    )
    figure.text(
        0.5,
        0.008,
        "Absolute error in recovered endpoint landmark-displacement magnitude, "
        "$|\\hat d-d|$; paired sequences\n"
        "differ by one adjacent swap per six-step word. "
        "All non-serial methods and lengths are shown; factorized and Lie-additive curves "
        "overlap visually.",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#444444",
    )
    figure.suptitle(
        "Adjacent-swap recovery across the complete paired grid",
        fontsize=12,
        weight="bold",
        y=0.995,
    )
    figure.tight_layout(rect=(0.025, 0.25, 0.995, 0.92), w_pad=2.0)
    return figure


def calibration_no_go_figure(inputs: dict[str, Any]) -> Figure:
    """Show why the visual pilot stopped, without implying official-test evidence."""

    history = inputs["calibration_history"]
    summary = inputs["calibration_summary"]
    required_history = {"epoch", "train_loss", "validation_loss"}
    missing_history = required_history - set(history)
    if missing_history:
        raise ValueError(f"calibration history is missing columns: {sorted(missing_history)}")
    metrics = summary.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("calibration summary has no metrics mapping")
    failed_gates = tuple(sorted(summary.get("failed_gates", [])))
    expected_failed = tuple(sorted(CALIBRATION_NO_GO_FAILED_GATES))
    if (
        summary.get("decision") != "no_go"
        or summary.get("seed") != 904
        or summary.get("official_test_loaded") is not False
        or summary.get("visual_sequence_evaluation") != "not_run_by_prespecified_stopping_rule"
        or failed_gates != expected_failed
        or summary.get("total_gates") != 22
        or summary.get("passed_gates") != 21
    ):
        raise ValueError("calibration summary differs from the validated seed-904 no-go")

    metric_names = {
        "reported_best_epoch",
        "rotation_central_main_normalized_mse",
        "rotation_edge_main_normalized_mse",
        "translation_central_main_normalized_mse",
        "translation_edge_main_normalized_mse",
        "rotation_edge_to_central_main_mse_ratio",
        "translation_edge_to_central_main_mse_ratio",
        "rotation_main_normalized_mse",
        "translation_main_normalized_mse",
        "identity_rotation_normalized_mse",
        "identity_translation_normalized_mse",
    }
    missing_metrics = metric_names - set(metrics)
    if missing_metrics:
        raise ValueError(f"calibration summary is missing metrics: {sorted(missing_metrics)}")

    figure = plt.figure(figsize=(7.2, 5.9))
    grid = figure.add_gridspec(2, 3, height_ratios=(1.0, 1.05), hspace=0.62, wspace=0.58)
    history_axis = figure.add_subplot(grid[0, :2])
    gate_axis = figure.add_subplot(grid[0, 2])
    position_axis = figure.add_subplot(grid[1, 0])
    ratio_axis = figure.add_subplot(grid[1, 1])
    primitive_axis = figure.add_subplot(grid[1, 2])

    history_axis.plot(
        history["epoch"],
        history["train_loss"],
        color="#0072B2",
        label="Training loss",
    )
    history_axis.plot(
        history["epoch"],
        history["validation_loss"],
        color="#D55E00",
        linestyle="--",
        label="Validation loss",
    )
    best_epoch = int(metrics["reported_best_epoch"])
    best_rows = history.loc[history["epoch"] == best_epoch, "validation_loss"]
    if len(best_rows) != 1:
        raise ValueError("reported calibration best epoch is absent or duplicated in history")
    history_axis.axvline(best_epoch, color="#555555", linestyle=":", linewidth=1.2)
    history_axis.scatter(
        [best_epoch],
        [float(best_rows.iloc[0])],
        color="#D55E00",
        edgecolor="white",
        zorder=3,
    )
    history_axis.annotate(
        f"best epoch {best_epoch}",
        (best_epoch, float(best_rows.iloc[0])),
        xytext=(8, 10),
        textcoords="offset points",
        fontsize=8,
    )
    history_axis.set_xlabel("Epoch")
    history_axis.set_ylabel("Normalized pair-training loss")
    history_axis.set_yscale("log")
    history_axis.set_title("Development loss")
    history_axis.legend(loc="best")

    gate_axis.axis("off")
    gate_axis.set_title("Gate decision", loc="left")
    gate_axis.text(
        0.02,
        0.82,
        "NO-GO",
        transform=gate_axis.transAxes,
        color="#B43C2E",
        fontsize=18,
        weight="bold",
    )
    gate_axis.text(
        0.02,
        0.65,
        "21 / 22 gates passed",
        transform=gate_axis.transAxes,
        fontsize=10.5,
        weight="bold",
    )
    gate_axis.text(
        0.02,
        0.49,
        "Failed: translation edge / central\nnormalized MSE ratio > 2",
        transform=gate_axis.transAxes,
        fontsize=7.5,
        color="#B43C2E",
    )
    gate_axis.text(
        0.02,
        0.28,
        "Reported calibration/final runner:\n"
        "official test not loaded.",
        transform=gate_axis.transAxes,
        fontsize=7.0,
    )
    gate_axis.text(
        0.02,
        0.02,
        "A gate-bypassing smoke\n"
        "loaded test data; it is not evidence.\n"
        "Full-scale run stopped.",
        transform=gate_axis.transAxes,
        fontsize=7.0,
        weight="bold",
    )

    primitives = ("Rotation", "Translation")
    x_values = np.arange(2)
    central = np.array(
        [
            metrics["rotation_central_main_normalized_mse"],
            metrics["translation_central_main_normalized_mse"],
        ],
        dtype=float,
    )
    edge = np.array(
        [
            metrics["rotation_edge_main_normalized_mse"],
            metrics["translation_edge_main_normalized_mse"],
        ],
        dtype=float,
    )
    position_axis.bar(x_values - 0.18, central, width=0.36, label="Central", color="#56B4E9")
    position_axis.bar(x_values + 0.18, edge, width=0.36, label="Edge", color="#D55E00")
    position_axis.set_xticks(x_values, primitives)
    position_axis.set_yscale("log")
    position_axis.set_ylabel("Normalized main MSE")
    position_axis.set_title("Position-stratified error")
    position_axis.legend(loc="best")

    ratios = np.array(
        [
            metrics["rotation_edge_to_central_main_mse_ratio"],
            metrics["translation_edge_to_central_main_mse_ratio"],
        ],
        dtype=float,
    )
    ratio_axis.bar(
        x_values,
        ratios,
        color=["#0072B2", "#B43C2E"],
        edgecolor="white",
    )
    ratio_axis.axhline(2.0, color="#111111", linestyle="--", linewidth=1.4)
    ratio_axis.text(
        0.98,
        2.0,
        "maximum = 2",
        transform=ratio_axis.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=7.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.0},
    )
    for index, value in enumerate(ratios):
        ratio_axis.text(index, value, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    ratio_axis.set_xticks(x_values, primitives)
    ratio_axis.set_ylabel("Edge / central MSE")
    ratio_axis.set_title("Frozen position gate")
    set_nonnegative_limits(ratio_axis, pd.Series([*ratios, 2.0]))

    learned = np.array(
        [
            metrics["rotation_main_normalized_mse"],
            metrics["translation_main_normalized_mse"],
        ],
        dtype=float,
    )
    identity = np.array(
        [
            metrics["identity_rotation_normalized_mse"],
            metrics["identity_translation_normalized_mse"],
        ],
        dtype=float,
    )
    primitive_axis.bar(
        x_values - 0.18,
        learned,
        width=0.36,
        label="Encoder",
        color="#0072B2",
    )
    primitive_axis.bar(
        x_values + 0.18,
        identity,
        width=0.36,
        label="Identity",
        color="#999999",
    )
    primitive_axis.set_xticks(x_values, primitives)
    primitive_axis.set_yscale("log")
    primitive_axis.set_ylabel("Normalized main MSE")
    primitive_axis.set_title("Encoder vs identity")
    # Leave explicit headroom so the horizontal legend does not obscure the tall identity bars.
    primitive_axis.set_ylim(top=2.0)
    primitive_axis.legend(loc="upper center", ncol=2)

    for label, axis in zip("abcde", figure.axes, strict=True):
        axis.text(
            -0.10,
            1.06,
            label,
            transform=axis.transAxes,
            fontsize=9.5,
            weight="bold",
            ha="right",
            va="top",
        )
    figure.suptitle(
        "Seed-904 MNIST development calibration: prespecified no-go",
        fontsize=12,
        weight="bold",
        y=0.995,
    )
    figure.text(
        0.5,
        0.006,
        "Calibration used only the official-training split (50k train / 10k validation).\n"
        "Diagnostic pool: 2,048 pairs per primitive; position bars use frozen central/edge "
        "subsets.\n"
        "The separate gate-bypassing smoke is plumbing-only, not scientific evidence.",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#444444",
    )
    figure.subplots_adjust(top=0.91, bottom=0.15, left=0.08, right=0.99)
    return figure


def mnist_figure(inputs: dict[str, Any]) -> Figure:
    """Plot MNIST pose-integration results with perceptual error decomposition."""

    summary = inputs["vision_summary"]
    raw = inputs["vision_raw"]
    primary_condition = vision_condition_for("odd", "mnist_extrapolation")
    learned_joint = filter_rows(
        summary,
        evaluation_condition=primary_condition,
        link_tier="learned_link",
    )
    figure, axes = plt.subplots(2, 2, figsize=(12.0, 8.2))

    plot_error_by_length(
        axes[0, 0],
        learned_joint,
        "Estimated links: odd path + magnitude extrapolation",
        "Final landmark RMSE (normalized canvas)",
    )
    annotate_missing_length(axes[0, 0], learned_joint, requested=24)

    learned_joint_raw = filter_rows(
        raw,
        evaluation_condition=primary_condition,
        link_tier="learned_link",
    )
    selected, length_note = select_requested_length(learned_joint_raw, requested=24)
    plot_seed_comparison(
        axes[0, 1],
        selected,
        title=length_title("Odd extrapolated path: method comparison", selected),
        ylabel="Final landmark RMSE (normalized canvas)",
    )
    annotate_note(axes[0, 1], length_note)

    both_tiers = filter_rows(summary, evaluation_condition=primary_condition)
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


def vision_all_conditions_figure(inputs: dict[str, Any]) -> Figure:
    """Show all vision conditions, methods, lengths, and supplied/estimated link tiers."""

    summary = inputs["vision_summary"]
    require_exact_values(
        summary,
        "evaluation_condition",
        VISION_CONDITIONS,
        "vision evaluation conditions",
    )
    require_exact_values(summary, "link_tier", VISION_LINK_TIERS, "vision link tiers")
    methods_by_tier = {
        tier: methods_in(summary.loc[summary["link_tier"] == tier]) for tier in VISION_LINK_TIERS
    }
    methods = ordered_methods(summary["method"])
    figure, axes = plt.subplots(3, 3, figsize=(13.2, 10.0), sharex=True, sharey=True)
    lengths = sorted(int(value) for value in summary["sequence_length"].unique())
    plotted = summary.loc[summary["method"].isin(methods)]
    upper = plotted["final_landmark_rmse_mean"] + plotted["final_landmark_rmse_seed_std"]

    for axis, condition in zip(axes.flat, VISION_CONDITIONS, strict=True):
        condition_rows = summary.loc[summary["evaluation_condition"] == condition]
        for tier in VISION_LINK_TIERS:
            for method in methods_by_tier[tier]:
                _label, color, marker, _method_linestyle = style_for(method)
                rows = condition_rows.loc[
                    (condition_rows["method"] == method) & (condition_rows["link_tier"] == tier)
                ].sort_values("sequence_length")
                if rows.empty:
                    raise ValueError(
                        f"vision supplement has no rows for {condition}/{tier}/{method}"
                    )
                _tier_label, linestyle, fillstyle = TIER_STYLE[tier]
                means = rows["final_landmark_rmse_mean"].to_numpy(dtype=float)
                std = rows["final_landmark_rmse_seed_std"].to_numpy(dtype=float)
                axis.errorbar(
                    rows["sequence_length"],
                    means,
                    yerr=std,
                    color=color,
                    marker=marker,
                    markerfacecolor="white" if fillstyle == "none" else color,
                    markeredgewidth=1.1,
                    linestyle=linestyle,
                    linewidth=1.35,
                    capsize=1.5,
                    alpha=0.92,
                )
        axis.set_title(vision_condition_label(condition))
        axis.set_xscale("log", base=2)
        axis.set_yscale("symlog", linthresh=1e-7)
        axis.set_xticks(lengths, [str(length) for length in lengths])
        set_nonnegative_limits(axis, upper)

    for axis in axes[-1, :]:
        axis.set_xlabel("Sequence length $T$")
    for axis in axes[:, 0]:
        axis.set_ylabel("Final landmark RMSE\n(normalized canvas units)")
    add_panel_labels(axes)
    method_handles = []
    for method in methods:
        label, color, marker, _linestyle = style_for(method)
        method_handles.append(
            Line2D([], [], label=label, color=color, marker=marker, linestyle="-")
        )
    tier_handles = [
        Line2D(
            [],
            [],
            label=label,
            color="#333333",
            marker="o",
            markerfacecolor="white" if fillstyle == "none" else "#333333",
            linestyle=linestyle,
        )
        for label, linestyle, fillstyle in TIER_STYLE.values()
    ]
    figure.legend(
        handles=[*method_handles, *tier_handles],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=6,
    )
    figure.text(
        0.5,
        0.008,
        "All nine validated conditions, both link tiers, all compatible lengths, and all "
        "nonduplicate methods available within each tier are shown. Error bars are ±1 SD across "
        "equal-weight seed means; the serial algebraic duplicate is omitted.",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color="#444444",
    )
    figure.suptitle(
        "Vision results across all prespecified conditions",
        fontsize=14,
        weight="bold",
        y=0.997,
    )
    figure.tight_layout(rect=(0.0, 0.10, 1.0, 0.97), h_pad=1.8, w_pad=1.4)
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


def encoder_covariance_figure(inputs: dict[str, Any]) -> Figure:
    """Separate learned-link covariance, oracle numerical error, and the raster floor."""

    records = inputs["encoder_covariance"]
    required = {
        "seed",
        "sequence_id",
        "evaluation_condition",
        "link_tier",
        "local_path_landmark_rmse",
        "local_final_landmark_rmse",
        "prefix_path_landmark_rmse",
        "prefix_final_landmark_rmse",
        "raster_path_relative_residual",
        "raster_final_relative_residual",
    }
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"encoder covariance is missing required columns: {sorted(missing)}")
    conditions = covariance_condition_order()
    require_exact_values(
        records,
        "evaluation_condition",
        conditions,
        "encoder covariance conditions",
    )
    require_exact_values(records, "link_tier", VISION_LINK_TIERS, "covariance link tiers")

    local = covariance_endpoint_summary(records, scope="local")
    prefix = covariance_endpoint_summary(records, scope="prefix")
    figure, axes = plt.subplots(1, 3, figsize=(13.0, 5.0))
    plot_covariance_pose_panel(axes[0], local, "Local link covariance")
    plot_covariance_pose_panel(axes[1], prefix, "Ordered-prefix covariance")
    pose_upper = pd.concat(
        [
            local["metric_mean"] + local["metric_seed_std"].fillna(0.0),
            prefix["metric_mean"] + prefix["metric_seed_std"].fillna(0.0),
        ],
        ignore_index=True,
    )
    for axis in axes[:2]:
        axis.set_yscale("symlog", linthresh=1e-12)
        set_nonnegative_limits(axis, pose_upper)
    plot_covariance_raster_panel(axes[2], records)

    add_panel_labels(axes)
    tier_handles = []
    for tier in VISION_LINK_TIERS:
        label, linestyle, fillstyle = TIER_STYLE[tier]
        color = TIER_COLOR[tier]
        tier_handles.append(
            Line2D(
                [],
                [],
                label=label,
                color=color,
                marker="o",
                markerfacecolor="white" if fillstyle == "none" else color,
                linestyle=linestyle,
            )
        )
    figure.legend(
        handles=tier_handles,
        loc="lower center",
        bbox_to_anchor=(0.37, 0.035),
        ncol=2,
    )
    figure.text(
        0.5,
        0.005,
        "Path means and final-step errors are both shown. Pose panels use a symmetric-log "
        "scale that is linear within 10⁻¹² of zero. Raster residuals are identical across "
        "link tiers by construction and are counted once, not labeled as latent covariance.",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color="#444444",
    )
    figure.suptitle(
        "Dynamic-frame covariance and raster-action floor",
        fontsize=14,
        weight="bold",
        y=0.995,
    )
    figure.tight_layout(rect=(0.0, 0.18, 1.0, 0.94), w_pad=1.7)
    return figure


def covariance_endpoint_summary(records: pd.DataFrame, *, scope: str) -> pd.DataFrame:
    """Return equal-seed path/final landmark covariance summaries for one scope."""

    frames = []
    for endpoint in ("path", "final"):
        metric = f"{scope}_{endpoint}_landmark_rmse"
        summary = seed_balanced_metric_summary(
            records,
            group_columns=("evaluation_condition", "link_tier"),
            metric=metric,
        )
        summary["endpoint"] = endpoint
        frames.append(summary)
    return pd.concat(frames, ignore_index=True)


def plot_covariance_pose_panel(axis: Axes, summary: pd.DataFrame, title: str) -> None:
    """Plot learned and oracle covariance for path means and final steps."""

    categories = tuple(
        (condition, endpoint)
        for condition in covariance_condition_order()
        for endpoint in ("path", "final")
    )
    positions = dict(zip(categories, (0, 1, 3, 4), strict=True))
    for tier in VISION_LINK_TIERS:
        tier_rows = summary.loc[summary["link_tier"] == tier].copy()
        tier_rows["position"] = [
            positions[(condition, endpoint)]
            for condition, endpoint in zip(
                tier_rows["evaluation_condition"], tier_rows["endpoint"], strict=True
            )
        ]
        tier_rows = tier_rows.sort_values("position")
        if len(tier_rows) != len(categories):
            raise ValueError(f"covariance panel has incomplete {tier} endpoint coverage")
        label, linestyle, fillstyle = TIER_STYLE[tier]
        color = TIER_COLOR[tier]
        axis.errorbar(
            tier_rows["position"],
            tier_rows["metric_mean"],
            yerr=tier_rows["metric_seed_std"].fillna(0.0),
            label=label,
            color=color,
            marker="o" if tier == "learned_link" else "s",
            markerfacecolor="white" if fillstyle == "none" else color,
            linestyle=linestyle,
            capsize=2,
        )
    configure_covariance_category_axis(axis, categories, positions)
    axis.set_ylabel("Landmark covariance discrepancy\n(normalized canvas units)")
    axis.set_title(title)


def plot_covariance_raster_panel(axis: Axes, records: pd.DataFrame) -> None:
    """Plot the distinct image-resampling residual exactly once per sequence."""

    raster_records = records.loc[records["link_tier"] == "oracle_link"]
    frames = []
    for endpoint in ("path", "final"):
        summary = seed_balanced_metric_summary(
            raster_records,
            group_columns=("evaluation_condition",),
            metric=f"raster_{endpoint}_relative_residual",
        )
        summary["endpoint"] = endpoint
        frames.append(summary)
    combined = pd.concat(frames, ignore_index=True)
    categories = tuple(
        (condition, endpoint)
        for condition in covariance_condition_order()
        for endpoint in ("path", "final")
    )
    positions = dict(zip(categories, (0, 1, 3, 4), strict=True))
    combined["position"] = [
        positions[(condition, endpoint)]
        for condition, endpoint in zip(
            combined["evaluation_condition"], combined["endpoint"], strict=True
        )
    ]
    combined = combined.sort_values("position")
    if len(combined) != len(categories):
        raise ValueError("raster covariance panel has incomplete endpoint coverage")
    axis.errorbar(
        combined["position"],
        combined["metric_mean"],
        yerr=combined["metric_seed_std"].fillna(0.0),
        color="#555555",
        marker="D",
        linestyle="-",
        capsize=2,
    )
    configure_covariance_category_axis(axis, categories, positions)
    axis.set_ylabel("Relative raster-action residual")
    axis.set_title("Raster-action floor (separate)")
    upper = combined["metric_mean"] + combined["metric_seed_std"].fillna(0.0)
    set_nonnegative_limits(axis, upper)


def configure_covariance_category_axis(
    axis: Axes,
    categories: tuple[tuple[str, str], ...],
    positions: dict[tuple[str, str], int],
) -> None:
    """Label path/final endpoints within two uncluttered condition groups."""

    axis.set_xticks(
        [positions[category] for category in categories],
        ["Path" if endpoint == "path" else "Final" for _condition, endpoint in categories],
    )
    for condition in covariance_condition_order():
        group_positions = [positions[(condition, endpoint)] for endpoint in ("path", "final")]
        axis.text(
            float(np.mean(group_positions)),
            -0.16,
            vision_condition_short_label(condition),
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8,
            weight="bold",
        )
    axis.axvline(2.0, color="#D9D9D9", linewidth=0.8)
    axis.set_xlim(-0.35, 4.35)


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
            f"link diagnostics are missing required primitive rows: {sorted(missing_primitives)}"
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
    """Select comparable training-support and magnitude-extrapolation records."""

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
            "magnitude_extrapolation",
            "odd_magnitude_extrapolation",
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
    selected = records.loc[records[regime_column].isin((train_value, extrapolation_value))].copy()
    selected["_plot_regime"] = selected[regime_column].map(
        {train_value: "train", extrapolation_value: "extrapolation"}
    )
    extrapolation_label = (
        "Odd path, extrapolated magnitudes"
        if normalize_regime(extrapolation_value) == "odd_magnitude_extrapolation"
        else "Extrapolated magnitudes"
    )
    selected["_plot_label"] = selected[regime_column].map(
        {train_value: "Training magnitudes", extrapolation_value: extrapolation_label}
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
    working["bin_index"] = pd.cut(working[x_column], bins=edges, include_lowest=True, labels=False)
    working["scaled_metric"] = working[metric_column] * metric_scale
    seed_means = (
        working.groupby(["_plot_regime", "seed", "bin_index"], observed=True)["scaled_metric"]
        .mean()
        .reset_index()
    )
    grouped = seed_means.groupby(["_plot_regime", "bin_index"], observed=True)["scaled_metric"]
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
    working["link_landmark_rmse"] = pd.to_numeric(working["link_landmark_rmse"], errors="coerce")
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
        seed_means.groupby(["_plot_regime", "digit_label"], observed=True)["link_landmark_rmse"]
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
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 6.2))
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
    figure.suptitle("Numerical agreement and observed parallelism", fontsize=12, weight="bold")
    figure.tight_layout(rect=(0.02, 0.02, 0.99, 0.95), h_pad=3.0, w_pad=2.2)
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
        values = seed_means.loc[seed_means["method"] == method, "final_landmark_rmse"].to_numpy(
            dtype=float
        )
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
    axis.set_xticks(
        range(len(methods)),
        [style_for(method)[0] for method in methods],
        rotation=32,
        ha="right",
        rotation_mode="anchor",
    )
    axis.set_ylabel(ylabel)
    axis.set_yscale("symlog", linthresh=1e-7)
    set_nonnegative_limits(axis, seed_means["final_landmark_rmse"])
    axis.set_title(title)


def plot_adjacent_recovery(axis: Axes, records: pd.DataFrame, title: str) -> None:
    """Compare the true and predicted change caused by one swap per six-step word."""

    required = {"method", "target_pair_gap_mean", "predicted_pair_gap_mean"}
    if records.empty or not required.issubset(records.columns):
        unavailable(axis, "Adjacent-swap audit unavailable")
        axis.set_title(title)
        return
    methods = ordered_methods(records["method"])
    selected = records.drop_duplicates("method").set_index("method")
    x_values = np.arange(len(methods), dtype=float)
    target = np.array([selected.loc[m, "target_pair_gap_mean"] for m in methods], dtype=float)
    predicted = np.array([selected.loc[m, "predicted_pair_gap_mean"] for m in methods], dtype=float)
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
    axis.set_xticks(
        x_values,
        [style_for(method)[0] for method in methods],
        rotation=32,
        ha="right",
        rotation_mode="anchor",
    )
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
            (i, method) for i, method in enumerate(methods) if method in condition_rows.index
        ]
        if not available:
            continue
        positions = [item[0] for item in available]
        values = [condition_rows.loc[item[1], "final_landmark_rmse_mean"] for item in available]
        axis.plot(positions, values, color=color, marker=marker, linestyle="-", label=label)
    axis.set_xticks(
        x_values,
        [style_for(method)[0] for method in methods],
        rotation=32,
        ha="right",
        rotation_mode="anchor",
    )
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
                float(method_rows.loc[tier, "final_landmark_rmse_mean"]) for tier in tier_styles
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

    required = {"seed", "digit_label", "method", "final_landmark_rmse"}
    if records.empty or not required.issubset(records.columns):
        unavailable(axis, "Per-digit primary errors unavailable")
        axis.set_title(title)
        return
    summary = seed_balanced_metric_summary(
        records,
        group_columns=("digit_label", "method"),
        metric="final_landmark_rmse",
    )
    methods = ordered_methods(summary["method"])
    for method in methods:
        method_rows = summary.loc[summary["method"] == method].sort_values("digit_label")
        label, color, marker, linestyle = style_for(method)
        axis.errorbar(
            method_rows["digit_label"],
            method_rows["metric_mean"],
            yerr=method_rows["metric_seed_std"].fillna(0.0),
            label=label,
            color=color,
            marker=marker,
            linestyle=linestyle,
            capsize=1.5,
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
        fontsize=7.2,
        linespacing=1.25,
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
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFF2CC", "edgecolor": "#A67600"},
    )


def append_measurement(lines: list[str], label: str, values: dict[str, Any], key: str) -> None:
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


def seed_balanced_metric_summary(
    records: pd.DataFrame,
    *,
    group_columns: tuple[str, ...],
    metric: str,
) -> pd.DataFrame:
    """Average within each seed first, then give every seed equal weight."""

    required = {"seed", metric, *group_columns}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"seed-balanced summary is missing columns: {sorted(missing)}")
    seed_means = (
        records.groupby([*group_columns, "seed"], observed=True)[metric].mean().reset_index()
    )
    return (
        seed_means.groupby(list(group_columns), observed=True)[metric]
        .agg(metric_mean="mean", metric_seed_std="std", seed_count="count")
        .reset_index()
    )


def require_exact_values(
    records: pd.DataFrame,
    column: str,
    expected: tuple[str, ...],
    context: str,
) -> None:
    """Fail closed when a supposedly complete supplemental facet is absent or unexpected."""

    if column not in records:
        raise ValueError(f"{context} table is missing {column!r}")
    actual = set(records[column].dropna().astype(str))
    expected_set = set(expected)
    if actual != expected_set:
        raise ValueError(
            f"{context} mismatch: missing={sorted(expected_set - actual)}, "
            f"unexpected={sorted(actual - expected_set)}"
        )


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
        handles.append(Line2D([], [], label=label, color=color, marker=marker, linestyle=linestyle))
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

    flattened = list(axes.flat)
    labels = [chr(ord("a") + index) for index in range(len(flattened))]
    for label, axis in zip(labels, flattened, strict=True):
        axis.text(
            -0.10,
            1.06,
            label,
            transform=axis.transAxes,
            fontsize=9.5,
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
    axis.text(
        x + width / 2.0,
        y + height / 2.0,
        label,
        ha="center",
        va="center",
        fontsize=7.5,
    )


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
