"""Canonical encoder-calibration metrics and go/no-go gates.

The calibration runner and final-result validator both import this module.  Keeping the
recomputation here prevents a stored metrics file or gate report from becoming its own source of
truth: both can be regenerated from the training history and primitive-level diagnostics.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

# These are the original seed-903 thresholds.  The seed-904 follow-up changes only the maximum
# epoch ceiling; patience and every diagnostic and decision threshold remain unchanged.
GATE_SPECIFICATION: dict[str, Any] = {
    "identity_loss_scale_ratio": {"minimum": 0.80, "maximum": 1.25},
    "primitive_main_mse_ratio_to_identity": {"maximum": 0.75},
    "primitive_cross_talk_normalized_mse": {"maximum": 0.10},
    "rotation_sign_accuracy": {"minimum": 0.75},
    "translation_direction_cosine_mean": {"minimum": 0.50},
    "output_saturation_fraction": {"maximum": 0.001, "bound_fraction": 0.95},
    "retained_mass": {"first_percentile_minimum": 0.98, "minimum": 0.90},
    "position_support": {
        "primitives": ["rotation", "translation"],
        "central_radius_maximum": 0.20,
        "edge_radius_minimum": 0.45,
        "minimum_examples_per_primitive_and_region": 200,
    },
    "position_generalization": {
        "per_primitive_edge_to_central_main_mse_ratio_maximum": 2.0,
        "each_primitive_edge_must_beat_its_identity_baseline": True,
    },
    "training": {
        "validation_to_train_ratio_at_best_maximum": 2.0,
        "late_window_epochs": 5,
        "late_best_epoch_window": 3,
        "material_slope_fraction_per_epoch": 0.005,
    },
}


def summarize_calibration(
    history: pd.DataFrame,
    diagnostics: pd.DataFrame,
    *,
    reported_best_epoch: int,
    reported_best_validation_loss: float,
    max_epochs: int,
) -> dict[str, Any]:
    """Recompute scalar calibration metrics from row-level evidence."""

    required_history = {"epoch", "train_loss", "validation_loss"}
    required_diagnostics = {
        "primitive",
        "initial_radius",
        "main_normalized_squared_error",
        "cross_talk_normalized_squared_error",
        "identity_main_normalized_squared_error",
        "direction_score",
        "minimum_retained_mass",
        "saturated",
    }
    missing_history = required_history - set(history)
    missing_diagnostics = required_diagnostics - set(diagnostics)
    if missing_history or missing_diagnostics:
        raise ValueError(
            f"calibration inputs omit columns: history={sorted(missing_history)}, "
            f"diagnostics={sorted(missing_diagnostics)}"
        )
    primitive_names = set(diagnostics["primitive"].unique())
    if primitive_names != {"rotation", "translation"}:
        raise ValueError(
            "diagnostics must contain exactly rotation and translation primitives, "
            f"got {sorted(primitive_names)}"
        )

    numeric_history = history.select_dtypes(include=[np.number]).to_numpy()
    numeric_diagnostics = diagnostics.select_dtypes(include=[np.number]).to_numpy()
    all_values_finite = bool(
        numeric_history.size
        and numeric_diagnostics.size
        and np.isfinite(numeric_history).all()
        and np.isfinite(numeric_diagnostics).all()
        and diagnostics["saturated"].notna().all()
    )

    rotation = diagnostics.loc[diagnostics["primitive"] == "rotation"]
    translation = diagnostics.loc[diagnostics["primitive"] == "translation"]
    rotation_identity = float(rotation["identity_main_normalized_squared_error"].mean())
    translation_identity = float(translation["identity_main_normalized_squared_error"].mean())
    position_metrics: dict[str, float | int] = {}
    position_support = GATE_SPECIFICATION["position_support"]
    for primitive, primitive_rows in (
        ("rotation", rotation),
        ("translation", translation),
    ):
        central = primitive_rows.loc[
            primitive_rows["initial_radius"] <= position_support["central_radius_maximum"]
        ]
        edge = primitive_rows.loc[
            primitive_rows["initial_radius"] >= position_support["edge_radius_minimum"]
        ]
        central_main = float(central["main_normalized_squared_error"].mean())
        edge_main = float(edge["main_normalized_squared_error"].mean())
        edge_identity = float(edge["identity_main_normalized_squared_error"].mean())
        position_metrics.update(
            {
                f"{primitive}_central_example_count": int(len(central)),
                f"{primitive}_edge_example_count": int(len(edge)),
                f"{primitive}_central_main_normalized_mse": central_main,
                f"{primitive}_edge_main_normalized_mse": edge_main,
                f"{primitive}_edge_identity_main_normalized_mse": edge_identity,
                f"{primitive}_edge_to_central_main_mse_ratio": _safe_ratio(
                    edge_main,
                    central_main,
                ),
            }
        )

    history_validation = history["validation_loss"].to_numpy(dtype=float)
    if history_validation.size and np.isfinite(history_validation).all():
        minimum_position = int(np.argmin(history_validation))
        history_best_epoch = int(history.iloc[minimum_position]["epoch"])
        history_best_loss = float(history_validation[minimum_position])
        best_matches = bool(
            history_best_epoch == reported_best_epoch
            and np.isclose(
                history_best_loss,
                reported_best_validation_loss,
                rtol=1e-9,
                atol=1e-12,
            )
        )
    else:
        history_best_epoch = -1
        history_best_loss = math.nan
        best_matches = False

    matching_best_rows = history.loc[history["epoch"] == reported_best_epoch]
    if len(matching_best_rows) == 1:
        best_row = matching_best_rows.iloc[0]
        validation_train_ratio = _safe_ratio(
            float(best_row["validation_loss"]),
            float(best_row["train_loss"]),
        )
    else:
        validation_train_ratio = math.inf

    training_specification = GATE_SPECIFICATION["training"]
    late_window = int(training_specification["late_window_epochs"])
    if len(history) >= late_window:
        late_values = history["validation_loss"].tail(late_window).to_numpy(dtype=float)
        late_slope = float(np.polyfit(np.arange(late_window), late_values, deg=1)[0])
    else:
        late_slope = math.nan
    reached_maximum_epoch = bool(len(history) > 0 and int(history["epoch"].max()) >= max_epochs)
    best_is_late = reported_best_epoch >= (
        max_epochs - int(training_specification["late_best_epoch_window"]) + 1
    )
    material_downward_slope = bool(
        math.isfinite(late_slope)
        and math.isfinite(reported_best_validation_loss)
        and late_slope
        < -float(training_specification["material_slope_fraction_per_epoch"])
        * reported_best_validation_loss
    )
    still_improving_at_limit = reached_maximum_epoch and best_is_late and material_downward_slope

    return {
        "diagnostic_rows": int(len(diagnostics)),
        "diagnostic_rows_per_primitive": {
            "rotation": int(len(rotation)),
            "translation": int(len(translation)),
        },
        "identity_rotation_normalized_mse": rotation_identity,
        "identity_translation_normalized_mse": translation_identity,
        "identity_loss_scale_ratio": _safe_ratio(rotation_identity, translation_identity),
        "rotation_main_normalized_mse": float(rotation["main_normalized_squared_error"].mean()),
        "translation_main_normalized_mse": float(
            translation["main_normalized_squared_error"].mean()
        ),
        "rotation_main_mse_ratio_to_identity": _safe_ratio(
            float(rotation["main_normalized_squared_error"].mean()),
            rotation_identity,
        ),
        "translation_main_mse_ratio_to_identity": _safe_ratio(
            float(translation["main_normalized_squared_error"].mean()),
            translation_identity,
        ),
        "rotation_cross_talk_normalized_mse": float(
            rotation["cross_talk_normalized_squared_error"].mean()
        ),
        "translation_cross_talk_normalized_mse": float(
            translation["cross_talk_normalized_squared_error"].mean()
        ),
        "rotation_sign_accuracy": float(rotation["direction_score"].mean()),
        "translation_direction_cosine_mean": float(translation["direction_score"].mean()),
        "output_saturation_fraction": float(diagnostics["saturated"].astype(float).mean()),
        "retained_mass_first_percentile": float(
            diagnostics["minimum_retained_mass"].quantile(0.01)
        ),
        "retained_mass_minimum": float(diagnostics["minimum_retained_mass"].min()),
        **position_metrics,
        "epochs_trained": int(len(history)),
        "reported_best_epoch": int(reported_best_epoch),
        "reported_best_validation_loss": float(reported_best_validation_loss),
        "history_best_epoch": history_best_epoch,
        "history_best_validation_loss": history_best_loss,
        "reported_best_matches_history_minimum": best_matches,
        "validation_to_train_ratio_at_best": validation_train_ratio,
        "last_five_validation_loss_slope": late_slope,
        "reached_maximum_epoch": reached_maximum_epoch,
        "still_improving_at_training_limit": still_improving_at_limit,
        "all_values_finite": all_values_finite,
    }


def evaluate_calibration_gates(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the frozen thresholds to recomputed calibration metrics."""

    identity = GATE_SPECIFICATION["identity_loss_scale_ratio"]
    learning = GATE_SPECIFICATION["primitive_main_mse_ratio_to_identity"]
    cross_talk = GATE_SPECIFICATION["primitive_cross_talk_normalized_mse"]
    retained = GATE_SPECIFICATION["retained_mass"]
    position = GATE_SPECIFICATION["position_support"]
    position_generalization = GATE_SPECIFICATION["position_generalization"]
    training = GATE_SPECIFICATION["training"]

    gates = {
        "finite_values": _gate(
            metrics["all_values_finite"],
            "all history and diagnostic numeric values are finite",
            bool(metrics["all_values_finite"]),
        ),
        "identity_loss_scale_balance": _gate(
            metrics["identity_loss_scale_ratio"],
            f"{identity['minimum']} <= ratio <= {identity['maximum']}",
            identity["minimum"] <= metrics["identity_loss_scale_ratio"] <= identity["maximum"],
        ),
        "rotation_primitive_learning": _gate(
            metrics["rotation_main_mse_ratio_to_identity"],
            f"ratio <= {learning['maximum']}",
            metrics["rotation_main_mse_ratio_to_identity"] <= learning["maximum"],
        ),
        "translation_primitive_learning": _gate(
            metrics["translation_main_mse_ratio_to_identity"],
            f"ratio <= {learning['maximum']}",
            metrics["translation_main_mse_ratio_to_identity"] <= learning["maximum"],
        ),
        "rotation_pair_translation_cross_talk": _gate(
            metrics["rotation_cross_talk_normalized_mse"],
            f"normalized MSE <= {cross_talk['maximum']}",
            metrics["rotation_cross_talk_normalized_mse"] <= cross_talk["maximum"],
        ),
        "translation_pair_rotation_cross_talk": _gate(
            metrics["translation_cross_talk_normalized_mse"],
            f"normalized MSE <= {cross_talk['maximum']}",
            metrics["translation_cross_talk_normalized_mse"] <= cross_talk["maximum"],
        ),
        "rotation_direction": _gate(
            metrics["rotation_sign_accuracy"],
            f"accuracy >= {GATE_SPECIFICATION['rotation_sign_accuracy']['minimum']}",
            metrics["rotation_sign_accuracy"]
            >= GATE_SPECIFICATION["rotation_sign_accuracy"]["minimum"],
        ),
        "translation_direction": _gate(
            metrics["translation_direction_cosine_mean"],
            f"mean cosine >= {GATE_SPECIFICATION['translation_direction_cosine_mean']['minimum']}",
            metrics["translation_direction_cosine_mean"]
            >= GATE_SPECIFICATION["translation_direction_cosine_mean"]["minimum"],
        ),
        "output_saturation": _gate(
            metrics["output_saturation_fraction"],
            f"fraction <= {GATE_SPECIFICATION['output_saturation_fraction']['maximum']}",
            metrics["output_saturation_fraction"]
            <= GATE_SPECIFICATION["output_saturation_fraction"]["maximum"],
        ),
        "visibility_first_percentile": _gate(
            metrics["retained_mass_first_percentile"],
            f"first percentile >= {retained['first_percentile_minimum']}",
            metrics["retained_mass_first_percentile"] >= retained["first_percentile_minimum"],
        ),
        "visibility_minimum": _gate(
            metrics["retained_mass_minimum"],
            f"minimum >= {retained['minimum']}",
            metrics["retained_mass_minimum"] >= retained["minimum"],
        ),
        "checkpoint_matches_history": _gate(
            metrics["reported_best_matches_history_minimum"],
            "reported best epoch and loss equal the history minimum",
            bool(metrics["reported_best_matches_history_minimum"]),
        ),
        "validation_train_ratio": _gate(
            metrics["validation_to_train_ratio_at_best"],
            f"ratio <= {training['validation_to_train_ratio_at_best_maximum']}",
            metrics["validation_to_train_ratio_at_best"]
            <= training["validation_to_train_ratio_at_best_maximum"],
        ),
        "training_not_still_improving_at_limit": _gate(
            metrics["still_improving_at_training_limit"],
            "false under the prespecified final-three-epoch and last-five-slope rule",
            not bool(metrics["still_improving_at_training_limit"]),
        ),
    }
    minimum_position_examples = position["minimum_examples_per_primitive_and_region"]
    maximum_position_ratio = position_generalization[
        "per_primitive_edge_to_central_main_mse_ratio_maximum"
    ]
    require_edge_identity_improvement = position_generalization[
        "each_primitive_edge_must_beat_its_identity_baseline"
    ]
    for primitive in position["primitives"]:
        central_count = metrics[f"{primitive}_central_example_count"]
        edge_count = metrics[f"{primitive}_edge_example_count"]
        edge_to_central_ratio = metrics[f"{primitive}_edge_to_central_main_mse_ratio"]
        edge_main = metrics[f"{primitive}_edge_main_normalized_mse"]
        edge_identity = metrics[f"{primitive}_edge_identity_main_normalized_mse"]
        gates[f"{primitive}_central_position_support"] = _gate(
            central_count,
            f"count >= {minimum_position_examples} for {primitive}",
            central_count >= minimum_position_examples,
        )
        gates[f"{primitive}_edge_position_support"] = _gate(
            edge_count,
            f"count >= {minimum_position_examples} for {primitive}",
            edge_count >= minimum_position_examples,
        )
        gates[f"{primitive}_edge_position_degradation"] = _gate(
            edge_to_central_ratio,
            f"{primitive} edge/central ratio <= {maximum_position_ratio}",
            edge_to_central_ratio <= maximum_position_ratio,
        )
        gates[f"{primitive}_edge_position_beats_identity"] = _gate(
            {"learned": edge_main, "identity": edge_identity},
            f"{primitive} edge learned main MSE < edge identity main MSE",
            not require_edge_identity_improvement or edge_main < edge_identity,
        )
    passed = all(gate["passed"] for gate in gates.values())
    return {
        "decision": "go" if passed else "no_go",
        "passed": passed,
        "gates": gates,
    }


def recompute_calibration(
    history: pd.DataFrame,
    diagnostics: pd.DataFrame,
    *,
    reported_best_epoch: int,
    reported_best_validation_loss: float,
    max_epochs: int,
) -> dict[str, dict[str, Any]]:
    """Recompute both stored calibration summaries from the underlying row-level files."""

    metrics = summarize_calibration(
        history,
        diagnostics,
        reported_best_epoch=reported_best_epoch,
        reported_best_validation_loss=reported_best_validation_loss,
        max_epochs=max_epochs,
    )
    return {
        "metrics": metrics,
        "gate_report": evaluate_calibration_gates(metrics),
    }


def _safe_ratio(numerator: float, denominator: float) -> float:
    if not math.isfinite(numerator) or not math.isfinite(denominator) or denominator <= 0.0:
        return math.inf
    return numerator / denominator


def _gate(value: Any, criterion: str, passed: bool) -> dict[str, Any]:
    return {"value": value, "criterion": criterion, "passed": bool(passed)}
