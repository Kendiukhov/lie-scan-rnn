from __future__ import annotations

import inspect

import pandas as pd
import pytest
import torch

from lie_scan.models import LearnedPoseComposer
from lie_scan.synthetic import VelocityRegime, sample_repeated_word_batch
from lie_scan.synthetic_experiment import (
    ANALYTIC_METHODS,
    EVALUATION_CONDITIONS,
    LEARNED_METHODS,
    SyntheticExperimentResult,
    TrainingConfig,
    run_synthetic_experiment,
    train_model,
)


def test_training_reduces_loss_and_restores_best_validation_state() -> None:
    training = sample_repeated_word_batch(
        32,
        1,
        parity="even",
        velocity_regime="train",
        seed=101,
    )
    validation = sample_repeated_word_batch(
        16,
        1,
        parity="even",
        velocity_regime="train",
        seed=202,
    )
    torch.manual_seed(7)
    deterministic_mode_before = torch.are_deterministic_algorithms_enabled()
    fitted = train_model(
        LearnedPoseComposer(hidden_size=16),
        training,
        validation,
        TrainingConfig(
            hidden_size=16,
            learning_rate=1e-2,
            batch_size=8,
            max_epochs=20,
            patience=20,
            min_delta=0.5,
        ),
        seed=303,
        device="cpu",
    )

    assert fitted.restored_train_loss < 0.5 * fitted.initial_train_loss
    assert fitted.restored_validation_loss == pytest.approx(fitted.best_validation_loss)
    assert fitted.best_validation_loss == min(
        float(row["validation_loss"]) for row in fitted.history
    )
    assert fitted.best_epoch > 0
    assert torch.are_deterministic_algorithms_enabled() is deterministic_mode_before


@pytest.fixture(scope="module")
def tiny_experiment() -> SyntheticExperimentResult:
    return run_synthetic_experiment(
        candidate_configs=(
            TrainingConfig(
                hidden_size=4,
                learning_rate=1e-2,
                batch_size=4,
                max_epochs=1,
                patience=1,
            ),
        ),
        seeds=(17,),
        train_sequences=4,
        validation_sequences=4,
        test_sequences=2,
        train_num_words=(1,),
        evaluation_num_words=(1, 2),
        evaluation_batch_size=2,
        device="cpu",
        dtype="float32",
    )


def test_runner_returns_one_tidy_row_per_sequence_method_and_condition(
    tiny_experiment: SyntheticExperimentResult,
) -> None:
    records = tiny_experiment.records
    expected_methods = set((*ANALYTIC_METHODS, *LEARNED_METHODS))
    expected_rows = len(EVALUATION_CONDITIONS) * 2 * 2 * len(expected_methods)

    assert isinstance(records, pd.DataFrame)
    assert len(records) == expected_rows
    assert set(records["condition"]) == set(EVALUATION_CONDITIONS)
    assert set(records["method"]) == expected_methods
    assert records.groupby(["condition", "num_blocks", "method"]).size().eq(2).all()
    assert {
        "sequence_id",
        "sequence_length",
        "parameter_count",
        "device",
        "dtype",
        "path_landmark_rmse",
        "final_landmark_rmse",
        "final_rotation_error_rad",
        "final_translation_error",
        "path_normalized_pose_residual",
        "max_abs_serial_discrepancy",
    } <= set(records.columns)
    assert not any("equivariance" in column for column in records.columns)
    assert records["device"].eq("cpu").all()
    assert records["dtype"].eq("float32").all()
    assert records["training_magnitude_jitter_fraction"].eq(0.05).all()
    assert not records["test_magnitudes_jittered"].any()
    assert not records["exact_training_overlap"].any()
    assert records.loc[records["method_kind"] == "analytic", "parameter_count"].eq(0).all()
    assert records.loc[records["method_kind"] == "learned", "parameter_count"].gt(0).all()


def test_parallel_scan_matches_serial_product_in_runner(
    tiny_experiment: SyntheticExperimentResult,
) -> None:
    records = tiny_experiment.records
    scan = records.loc[records["method"] == "lie_scan"]

    assert scan["max_abs_serial_discrepancy"].max() < 1e-6


def test_actual_horizon_api_skips_incompatible_control_lengths() -> None:
    experiment = run_synthetic_experiment(
        candidate_configs=(
            TrainingConfig(
                hidden_size=4,
                learning_rate=1e-2,
                batch_size=2,
                max_epochs=1,
                patience=1,
            ),
        ),
        seeds=(19,),
        train_sequences=2,
        validation_sequences=2,
        test_sequences=1,
        train_num_words=(1,),
        evaluation_num_words=(),  # Ignored when actual sequence lengths are provided.
        evaluation_sequence_lengths=(6, 12),
        evaluation_batch_size=1,
        device="cpu",
    )
    records = experiment.records
    methods_per_sequence = len(ANALYTIC_METHODS) + len(LEARNED_METHODS)

    assert len(records) == (5 + 8) * methods_per_sequence
    assert set(records.loc[records["sequence_length"] == 6, "condition"]) == set(
        EVALUATION_CONDITIONS[:5]
    )
    assert set(records.loc[records["sequence_length"] == 12, "condition"]) == set(
        EVALUATION_CONDITIONS
    )
    control_rows = records[records["condition"].isin(EVALUATION_CONDITIONS[5:])]
    assert control_rows["sequence_length"].eq(12).all()
    assert control_rows["num_blocks"].eq(3).all()


def test_runner_uses_explicit_velocity_regimes_instead_of_module_defaults() -> None:
    regimes = {
        "train": VelocityRegime((1.0,), (0.1,)),
        "interpolation": VelocityRegime((2.0,), (0.2,)),
        "extrapolation": VelocityRegime((3.0,), (0.3,)),
    }
    experiment = run_synthetic_experiment(
        candidate_configs=(
            TrainingConfig(
                hidden_size=2,
                learning_rate=1e-2,
                batch_size=1,
                max_epochs=1,
                patience=1,
            ),
        ),
        seeds=(5,),
        train_sequences=1,
        validation_sequences=1,
        test_sequences=1,
        train_num_words=(1,),
        evaluation_sequence_lengths=(6,),
        evaluation_batch_size=1,
        velocity_regimes=regimes,
        device="cpu",
    )

    observed = (
        experiment.records.groupby("condition")
        .first()[["rotation_degrees_min", "translation_magnitude_min"]]
        .to_dict("index")
    )
    assert observed["even"] == {
        "rotation_degrees_min": pytest.approx(1.0),
        "translation_magnitude_min": pytest.approx(0.1),
    }
    assert observed["interpolation"] == {
        "rotation_degrees_min": pytest.approx(2.0),
        "translation_magnitude_min": pytest.approx(0.2),
    }
    assert observed["joint"] == {
        "rotation_degrees_min": pytest.approx(3.0),
        "translation_magnitude_min": pytest.approx(0.3),
    }


def test_selection_metadata_cannot_depend_on_test_results(
    tiny_experiment: SyntheticExperimentResult,
) -> None:
    metadata = tiny_experiment.training_metadata
    history = tiny_experiment.history

    # The fitting boundary accepts only train and validation data; evaluation is a later phase.
    assert "test" not in inspect.signature(train_model).parameters
    assert not any("test" in column for column in metadata.columns)
    assert not any("test" in column for column in history.columns)
    assert metadata["selection_metric"].eq("validation_loss").all()
    assert metadata["deterministic_algorithms"].all()
    assert metadata["training_magnitude_jitter_fraction"].eq(0.05).all()
    assert metadata["train_validation_unique_overlap"].eq(0).all()
    assert metadata.groupby(["seed", "model"])["selected"].sum().eq(1).all()
    assert set(metadata["model"]) == set(LEARNED_METHODS)
