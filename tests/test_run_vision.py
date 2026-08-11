"""Regression tests for the vision experiment orchestration layer."""

import importlib.util
from dataclasses import asdict
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
import torch

from lie_scan.models import GRUPoseIntegrator, IndependentFlowGRU, LearnedPoseComposer
from lie_scan.synthetic_experiment import LEARNED_METHODS, TrainingConfig
from lie_scan.vision import PairTransitionEncoder
from lie_scan.vision_experiment import EncoderTrainingResult, tag_evaluation_records


def _runner_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_vision.py"
    specification = importlib.util.spec_from_file_location("run_vision_for_test", path)
    if specification is None or specification.loader is None:
        raise RuntimeError("could not load vision runner")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_visual_condition_names_describe_paths_not_false_ood_splits() -> None:
    runner = _runner_module()
    assert tuple(condition[0] for condition in runner.PERMUTATION_CONDITIONS) == (
        "in_support",
        "odd_order_path",
        "interior_magnitude",
        "odd_interior_path",
        "magnitude_extrapolation",
        "odd_magnitude_extrapolation",
    )


def test_tag_evaluation_records_separates_encoder_and_sampling_seeds() -> None:
    records = pd.DataFrame({"seed": [11_000_039, 11_000_039], "method": ["lie_scan", "bch2"]})

    tagged = tag_evaluation_records(
        records,
        encoder_seed=11,
        evaluation_condition="odd_magnitude_extrapolation",
        sample_seed=11_000_039,
    )

    assert tagged["seed"].tolist() == [11, 11]
    assert tagged["sample_seed"].tolist() == [11_000_039, 11_000_039]
    assert tagged["evaluation_condition"].tolist() == [
        "odd_magnitude_extrapolation",
        "odd_magnitude_extrapolation",
    ]
    assert records.columns.tolist() == ["seed", "method"]


def test_visual_prefix_predictions_keep_learned_models_off_oracle_tier() -> None:
    runner = _runner_module()
    links = torch.tensor(
        [[[1.0, 0.0, 0.1, 0.0], [1.0, 0.0, 0.0, 0.1]]],
        dtype=torch.float32,
    )
    learned = {
        "gru": GRUPoseIntegrator(8),
        "independent_flow_gru": IndependentFlowGRU(8),
        "learned_pose_composer": LearnedPoseComposer(8),
    }

    oracle = runner._prefix_predictions(
        links,
        link_tier="oracle_link",
        learned_aggregators=learned,
    )
    estimated = runner._prefix_predictions(
        links,
        link_tier="learned_link",
        learned_aggregators=learned,
    )

    assert set(oracle) == set(runner.STANDARD_AGGREGATORS)
    assert set(estimated) == {*runner.STANDARD_AGGREGATORS, *LEARNED_METHODS}


def test_encoder_checkpoint_envelope_binds_history_minimum() -> None:
    runner = _runner_module()
    encoder = PairTransitionEncoder()
    fitted = EncoderTrainingResult(
        encoder=encoder,
        history=pd.DataFrame(
            {
                "epoch": [1, 2, 3],
                "validation_loss": [0.75, 0.25, 0.5],
            }
        ),
        best_epoch=2,
        best_validation_loss=0.25,
    )

    checkpoint = runner._encoder_checkpoint_envelope(fitted, seed=23)

    assert checkpoint["schema_version"] == 1
    assert checkpoint["model_type"] == "PairTransitionEncoder"
    assert checkpoint["seed"] == 23
    assert checkpoint["best_epoch"] == 2
    assert checkpoint["best_validation_loss"] == pytest.approx(0.25)
    assert checkpoint["history_minimum"] == {
        "epoch": 2,
        "validation_loss": pytest.approx(0.25),
    }
    assert checkpoint["epochs_trained"] == 3
    assert set(checkpoint["state_dict"]) == set(encoder.state_dict())
    assert all(value.device.type == "cpu" for value in checkpoint["state_dict"].values())


def test_encoder_checkpoint_rejects_report_that_disagrees_with_history() -> None:
    runner = _runner_module()
    fitted = EncoderTrainingResult(
        encoder=PairTransitionEncoder(),
        history=pd.DataFrame({"epoch": [1, 2], "validation_loss": [0.5, 0.25]}),
        best_epoch=1,
        best_validation_loss=0.5,
    )

    with pytest.raises(ValueError, match="history minimum"):
        runner._encoder_checkpoint_envelope(fitted, seed=11)


def test_aggregator_checkpoint_envelope_uses_selected_metadata_row() -> None:
    runner = _runner_module()
    selected_config = TrainingConfig(
        hidden_size=8,
        learning_rate=3e-4,
        batch_size=16,
        max_epochs=4,
        patience=2,
    )
    unselected_config = TrainingConfig(
        hidden_size=16,
        learning_rate=1e-3,
        batch_size=16,
        max_epochs=4,
        patience=2,
    )
    metadata = pd.DataFrame(
        [
            {
                "seed": 47,
                "model": "gru",
                "candidate_index": 0,
                **asdict(unselected_config),
                "best_epoch": 1,
                "best_validation_loss": 0.8,
                "selected": False,
            },
            {
                "seed": 47,
                "model": "gru",
                "candidate_index": 1,
                **asdict(selected_config),
                "best_epoch": 3,
                "best_validation_loss": 0.2,
                "selected": True,
            },
        ]
    )
    model = GRUPoseIntegrator(selected_config.hidden_size)

    checkpoint = runner._aggregator_checkpoint_envelope(
        model,
        model_name="gru",
        seed=47,
        selected_config=selected_config,
        metadata=metadata,
    )

    assert checkpoint["schema_version"] == 1
    assert checkpoint["model_type"] == "GRUPoseIntegrator"
    assert checkpoint["model"] == "gru"
    assert checkpoint["seed"] == 47
    assert checkpoint["candidate_index"] == 1
    assert checkpoint["selected_config"] == asdict(selected_config)
    assert checkpoint["best_epoch"] == 3
    assert checkpoint["best_validation_loss"] == pytest.approx(0.2)
    assert set(checkpoint["state_dict"]) == set(model.state_dict())


def test_aggregator_checkpoint_rejects_config_metadata_disagreement() -> None:
    runner = _runner_module()
    selected_config = TrainingConfig(hidden_size=8)
    metadata = pd.DataFrame(
        [
            {
                "seed": 11,
                "model": "gru",
                "candidate_index": 0,
                **{**asdict(selected_config), "hidden_size": 16},
                "best_epoch": 2,
                "best_validation_loss": 0.25,
                "selected": True,
            }
        ]
    )

    with pytest.raises(ValueError, match="selected config"):
        runner._aggregator_checkpoint_envelope(
            GRUPoseIntegrator(8),
            model_name="gru",
            seed=11,
            selected_config=selected_config,
            metadata=metadata,
        )
