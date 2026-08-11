from __future__ import annotations

import inspect
import math

import pandas as pd
import pytest
import torch
from torch import nn

import lie_scan.vision_experiment as experiment
from lie_scan.groups import compose, from_angle_translation, inverse
from lie_scan.metrics import per_sequence_pose_metrics
from lie_scan.scan import serial_prefix
from lie_scan.synthetic import VelocityRegime, sample_control_batch, sample_repeated_word_batch
from lie_scan.synthetic_experiment import TrainingConfig
from lie_scan.vision import act_image, render_pose_sequence
from lie_scan.vision_experiment import (
    COVARIANCE_RESULT_COLUMNS,
    IMAGE_METRIC_COLUMNS,
    MNIST_VELOCITY_REGIMES,
    POSE_METRIC_COLUMNS,
    RESULT_COLUMNS,
    balanced_pose_regression_loss,
    build_rendered_sequences,
    evaluate_dynamic_frame_covariance,
    evaluate_vision_sequences,
    load_mnist_splits,
    local_link_diagnostics,
    prepare_visual_aggregator_data,
    sample_rendered_sequences,
    sample_time_varying_frame_changes,
    stratified_split_indices,
    train_pair_transition_encoder,
    tune_visual_aggregators,
)


def _asymmetric_images(batch_size: int, size: int = 13) -> torch.Tensor:
    images = torch.zeros(batch_size, 1, size, size)
    images[:, 0, 2:9, 3] = 0.75
    images[:, 0, 8, 3:10] = 1.0
    images[:, 0, 4:7, 7:9] = 0.35
    for index in range(batch_size):
        images[index, 0, 2 + index % 3, 9] = 0.2 + 0.1 * index
    return images


def test_stratified_indices_are_deterministic_disjoint_and_proportional() -> None:
    labels = torch.tensor([0] * 12 + [1] * 8 + [2] * 20)

    train_indices, validation_indices = stratified_split_indices(
        labels,
        train_size=30,
        validation_size=10,
        seed=17,
    )
    repeated_train, repeated_validation = stratified_split_indices(
        labels,
        train_size=30,
        validation_size=10,
        seed=17,
    )

    assert torch.equal(train_indices, repeated_train)
    assert torch.equal(validation_indices, repeated_validation)
    assert set(train_indices.tolist()).isdisjoint(validation_indices.tolist())
    assert set(train_indices.tolist()) | set(validation_indices.tolist()) == set(range(40))
    assert torch.bincount(labels[train_indices], minlength=3).tolist() == [9, 6, 15]
    assert torch.bincount(labels[validation_indices], minlength=3).tolist() == [3, 2, 5]


def test_loader_uses_official_test_partition_without_downloading() -> None:
    calls: list[tuple[bool, bool]] = []
    train_labels = torch.tensor([0] * 12 + [1] * 8 + [2] * 20)
    test_labels = torch.tensor([9, 8, 7, 6, 5, 4])

    class FakeMNIST:
        def __init__(self, *, root: str, train: bool, download: bool) -> None:
            del root
            calls.append((train, download))
            if train:
                self.data = torch.arange(40 * 9 * 9, dtype=torch.int64).reshape(40, 9, 9) % 256
                self.targets = train_labels
            else:
                self.data = torch.full((6, 9, 9), 231, dtype=torch.uint8)
                self.targets = test_labels

    splits = load_mnist_splits(
        "/unused",
        split_seed=3,
        train_size=30,
        validation_size=10,
        download=False,
        dataset_factory=FakeMNIST,
    )

    assert calls == [(True, False), (False, False)]
    assert len(splits.train) == 30
    assert len(splits.validation) == 10
    assert len(splits.test) == 6
    assert splits.train.official_partition == splits.validation.official_partition == "train"
    assert splits.test.official_partition == "test"
    assert set(splits.train.base_indices.tolist()).isdisjoint(
        splits.validation.base_indices.tolist()
    )
    torch.testing.assert_close(splits.test.labels, test_labels)
    torch.testing.assert_close(
        splits.test.images,
        torch.full((6, 1, 9, 9), 231.0 / 255.0),
    )


def test_sequence_builder_renders_every_pose_once_from_the_source() -> None:
    programs = sample_control_batch(
        batch_size=3,
        num_loops=2,
        control="commutator",
        velocity_regime=VelocityRegime((12.0,), (0.075,)),
        seed=5,
    )
    sequences = build_rendered_sequences(
        _asymmetric_images(3),
        torch.tensor([2, 5, 8]),
        programs,
        seed=7,
        canvas_size=21,
        initial_angle_range=(0.13, 0.13),
        initial_translation_range=(0.025, 0.025),
        condition="commutator",
        velocity_regime="test",
    )

    expected_absolute = compose(programs.targets, sequences.initial_poses[:, None])
    all_poses = torch.cat((sequences.initial_poses[:, None], expected_absolute), dim=1)
    expected_frames = render_pose_sequence(sequences.source_images, all_poses)
    torch.testing.assert_close(sequences.absolute_target_poses, expected_absolute)
    torch.testing.assert_close(sequences.frames, expected_frames)
    assert sequences.frames.shape == (3, 9, 1, 21, 21)

    # Recursive raster warping is observably different after repeated interpolation.
    recursive_frame = sequences.frames[:, 0]
    for step in range(sequences.sequence_length):
        recursive_frame = act_image(programs.links[:, step], recursive_frame)
    assert torch.max((recursive_frame - sequences.frames[:, -1]).abs()) > 1e-3


@pytest.mark.parametrize(
    ("condition", "expected_length"),
    [("even", 6), ("odd", 6), ("commutator", 4), ("rotation", 4), ("translation", 4)],
)
def test_sampling_wrapper_supports_order_splits_and_controls(
    condition: experiment.SequenceCondition,
    expected_length: int,
) -> None:
    sequences = sample_rendered_sequences(
        _asymmetric_images(7),
        torch.arange(7),
        condition=condition,
        batch_size=2,
        num_blocks=1,
        velocity_regime=VelocityRegime((6.0,), (0.04,)),
        seed=11,
        canvas_size=17,
    )

    assert sequences.condition == condition
    assert sequences.num_sequences == 2
    assert sequences.sequence_length == expected_length
    assert sequences.frames.shape[:2] == (2, expected_length + 1)


@pytest.mark.parametrize("regime_name", tuple(MNIST_VELOCITY_REGIMES))
def test_named_mnist_velocity_regimes_preserve_their_labels(regime_name: str) -> None:
    sequences = sample_rendered_sequences(
        _asymmetric_images(5),
        torch.arange(5),
        condition="even",
        batch_size=2,
        num_blocks=1,
        velocity_regime=regime_name,
        seed=31,
        canvas_size=17,
    )
    expected_regime = MNIST_VELOCITY_REGIMES[regime_name]

    assert sequences.velocity_regime == regime_name
    assert set(sequences.rotation_degrees.flatten().tolist()).issubset(
        expected_regime.rotation_degrees
    )
    assert set(sequences.translation_magnitudes.flatten().tolist()).issubset(
        expected_regime.translation_magnitudes
    )


def test_sampling_wrapper_accepts_config_supplied_named_velocity_regime() -> None:
    configured = {"configured_train": VelocityRegime((3.0,), (0.0125,))}
    sequences = sample_rendered_sequences(
        _asymmetric_images(5),
        torch.arange(5),
        condition="even",
        batch_size=2,
        num_blocks=1,
        velocity_regime="configured_train",
        velocity_regimes=configured,
        seed=37,
        canvas_size=17,
    )

    assert sequences.velocity_regime == "configured_train"
    assert sequences.rotation_degrees.unique().item() == pytest.approx(3.0)
    assert sequences.translation_magnitudes.unique().item() == pytest.approx(0.0125)


def test_balanced_pose_loss_uses_fixed_rotation_and_translation_scales() -> None:
    rotation_scale = 0.2
    translation_scale = 0.07
    target = from_angle_translation(torch.zeros(2), torch.zeros(2, 2))
    prediction = from_angle_translation(
        torch.tensor([rotation_scale, 0.0]),
        torch.tensor([[0.0, 0.0], [translation_scale, 0.0]]),
    )

    loss = balanced_pose_regression_loss(
        prediction,
        target,
        rotation_scale=rotation_scale,
        translation_scale=translation_scale,
    )

    torch.testing.assert_close(loss, torch.tensor(1.0), atol=1e-6, rtol=1e-6)


def test_local_link_diagnostics_expose_position_and_primitive_errors() -> None:
    targets = from_angle_translation(torch.zeros(2), torch.zeros(2, 2))
    predictions = from_angle_translation(
        torch.tensor([0.1, 0.0]),
        torch.tensor([[0.0, 0.0], [0.03, 0.04]]),
    )
    initial_poses = from_angle_translation(
        torch.zeros(2),
        torch.tensor([[0.3, 0.4], [0.0, 0.2]]),
    )

    diagnostics = local_link_diagnostics(
        predictions,
        targets,
        initial_poses,
        is_rotation=torch.tensor([True, False]),
    )

    assert diagnostics["primitive"].tolist() == ["rotation", "translation"]
    assert diagnostics["initial_radius"].tolist() == pytest.approx([0.5, 0.2])
    assert diagnostics["link_rotation_error_rad"].tolist() == pytest.approx([0.1, 0.0])
    assert diagnostics["link_translation_error"].tolist() == pytest.approx([0.0, 0.05])


def test_time_varying_frame_changes_are_reproducible_and_bounded() -> None:
    frame_changes = sample_time_varying_frame_changes(
        batch_size=3,
        num_frames=7,
        rotation_range=(-math.radians(4.0), math.radians(4.0)),
        translation_range=(-0.02, 0.02),
        seed=101,
        dtype=torch.float64,
    )
    repeated = sample_time_varying_frame_changes(
        batch_size=3,
        num_frames=7,
        rotation_range=(-math.radians(4.0), math.radians(4.0)),
        translation_range=(-0.02, 0.02),
        seed=101,
        dtype=torch.float64,
    )

    assert frame_changes.shape == (3, 7, 4)
    assert frame_changes.dtype == torch.float64
    torch.testing.assert_close(frame_changes, repeated)
    angles = torch.atan2(frame_changes[..., 1], frame_changes[..., 0])
    assert angles.abs().max() <= math.radians(4.0)
    assert frame_changes[..., 2:4].abs().max() <= 0.02
    assert not torch.equal(frame_changes[:, 0], frame_changes[:, 1])


class _ConstantPairEncoder(experiment.PairTransitionEncoder):
    """Tiny constant encoder that makes early-stopping behavior inexpensive to test."""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.raw_pose = nn.Parameter(torch.zeros(3))

    def forward(self, previous: torch.Tensor, following: torch.Tensor) -> torch.Tensor:
        del following
        # Multiplication by zero retains a gradient path while keeping validation loss constant.
        zeros = self.raw_pose * 0.0
        angle = zeros[0].expand(previous.shape[0])
        translation = zeros[1:].expand(previous.shape[0], 2)
        return from_angle_translation(angle, translation)


def test_encoder_training_samples_validation_once_and_restores_best_state(monkeypatch) -> None:
    real_sampler = experiment.sample_frame_pairs
    sampled_source_means: list[float] = []
    sampled_initial_ranges: list[tuple[float, float]] = []

    def recording_sampler(source_images: torch.Tensor, **kwargs):
        sampled_source_means.append(float(source_images.mean()))
        sampled_initial_ranges.append(kwargs["initial_translation_range"])
        return real_sampler(source_images, **kwargs)

    monkeypatch.setattr(experiment, "sample_frame_pairs", recording_sampler)
    train_images = _asymmetric_images(5)
    validation_images = 0.5 * _asymmetric_images(4)
    encoder = _ConstantPairEncoder()
    initial_state = encoder.raw_pose.detach().clone()

    trained = train_pair_transition_encoder(
        train_images,
        validation_images,
        seed=13,
        canvas_size=17,
        train_pairs_per_epoch=4,
        validation_pairs=3,
        batch_size=2,
        max_epochs=5,
        patience=1,
        initial_translation_range=(-0.45, 0.45),
        encoder=encoder,
    )

    # Two fixed validation batches are created once, followed by two training epochs (two each).
    assert len(sampled_source_means) == 6
    assert sampled_source_means[0] < sampled_source_means[2]
    assert set(sampled_initial_ranges) == {(-0.45, 0.45)}
    assert trained.epochs_trained == 2
    assert trained.best_epoch == 1
    assert trained.best_validation_loss == trained.history["validation_loss"].min()
    assert {
        "validation_rotation_error_rad",
        "validation_translation_error",
    }.issubset(trained.history)
    assert not trained.encoder.training
    torch.testing.assert_close(trained.encoder.raw_pose, initial_state)


class _FixedLinkEncoder(nn.Module):
    def __init__(self, links: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("links", links)
        self.call_count = 0

    def forward(self, previous: torch.Tensor, following: torch.Tensor) -> torch.Tensor:
        del following
        self.call_count += 1
        assert previous.shape[0] == self.links.numel() // 4
        return self.links.reshape(-1, 4)


class _QueuedLinkEncoder(nn.Module):
    """Return prespecified links for the original and transformed frame batches."""

    def __init__(self, original_links: torch.Tensor, transformed_links: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("original_links", original_links)
        self.register_buffer("transformed_links", transformed_links)
        self.call_count = 0

    def forward(self, previous: torch.Tensor, following: torch.Tensor) -> torch.Tensor:
        del following
        links = self.original_links if self.call_count == 0 else self.transformed_links
        self.call_count += 1
        assert previous.shape[0] == links.numel() // 4
        return links.reshape(-1, 4)


class _RecordingSerialAggregator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_pointers: list[int] = []

    def forward(self, links: torch.Tensor) -> torch.Tensor:
        self.input_pointers.append(links.data_ptr())
        return serial_prefix(links)


class _RotationBiasedAggregator(nn.Module):
    def forward(self, links: torch.Tensor) -> torch.Tensor:
        prefixes = serial_prefix(links)
        angle = torch.atan2(prefixes[..., 1], prefixes[..., 0]) + 0.2
        return from_angle_translation(angle, prefixes[..., 2:4])


def test_evaluation_shares_links_and_returns_tidy_pose_and_image_rows() -> None:
    programs = sample_repeated_word_batch(
        batch_size=2,
        num_words=1,
        parity="odd",
        velocity_regime=VelocityRegime((7.5,), (0.045,)),
        seed=23,
    )
    sequences = build_rendered_sequences(
        _asymmetric_images(2),
        torch.tensor([3, 9]),
        programs,
        seed=23,
        canvas_size=19,
        condition="odd",
        velocity_regime="interpolation",
    )
    encoder = _FixedLinkEncoder(programs.links.to(torch.float32))
    first_recorder = _RecordingSerialAggregator()
    second_recorder = _RecordingSerialAggregator()

    rows = evaluate_vision_sequences(
        sequences,
        encoder=encoder,
        learned_aggregators={"learned_a": first_recorder, "learned_b": second_recorder},
        batch_size=8,
    )

    assert encoder.call_count == 1
    assert first_recorder.input_pointers == second_recorder.input_pointers
    assert len(first_recorder.input_pointers) == 1  # learned aggregators only see learned links
    assert tuple(rows.columns) == RESULT_COLUMNS
    assert len(rows) == 2 * (5 + 7)
    assert set(rows["link_tier"]) == {"oracle_link", "learned_link"}
    assert set(rows["method"]) == {
        "lie_scan",
        "serial",
        "factorized",
        "lie_additive",
        "bch2",
        "learned_a",
        "learned_b",
    }
    assert set(rows.query("link_tier == 'oracle_link'")["method"]) == set(
        experiment.STANDARD_AGGREGATORS
    )
    assert set(rows["digit_label"]) == {3, 9}
    assert set(rows["pose_frame"]) == {"absolute_canvas"}
    assert not rows[[*POSE_METRIC_COLUMNS, *IMAGE_METRIC_COLUMNS]].isna().any().any()

    decomposition_columns = [
        f"{prefix}_{metric}"
        for prefix in ("aggregation", "link_propagation")
        for metric in POSE_METRIC_COLUMNS
    ]
    assert not rows[decomposition_columns].isna().any().any()

    scan_rows = rows.query("method == 'lie_scan'")
    assert scan_rows[[f"aggregation_{metric}" for metric in POSE_METRIC_COLUMNS]].max().max() < 1e-7
    for _, tier_rows in rows.groupby(["link_tier", "sequence_id"]):
        for metric in POSE_METRIC_COLUMNS:
            assert tier_rows[f"link_propagation_{metric}"].nunique() == 1
        tier_scan = tier_rows.query("method == 'lie_scan'").iloc[0]
        for metric in POSE_METRIC_COLUMNS:
            assert tier_scan[f"link_propagation_{metric}"] == pytest.approx(tier_scan[metric])

    oracle_scan = rows.query("link_tier == 'oracle_link' and method == 'lie_scan'")
    assert oracle_scan["final_landmark_rmse"].max() < 1e-12
    assert oracle_scan["final_image_mse"].max() < 1e-12
    assert oracle_scan["final_foreground_iou"].min() == 1.0


def test_dynamic_frame_covariance_has_oracle_floor_and_direct_render_audit() -> None:
    programs = sample_repeated_word_batch(
        batch_size=2,
        num_words=1,
        parity="even",
        velocity_regime=VelocityRegime((8.0,), (0.055,)),
        seed=43,
    )
    sequences = build_rendered_sequences(
        _asymmetric_images(2),
        torch.tensor([1, 7]),
        programs,
        seed=43,
        canvas_size=21,
        condition="even",
        velocity_regime="mnist_train",
    )
    frame_changes = sample_time_varying_frame_changes(
        batch_size=2,
        num_frames=sequences.sequence_length + 1,
        rotation_range=(-math.radians(4.0), math.radians(4.0)),
        translation_range=(-0.02, 0.02),
        seed=47,
        dtype=sequences.links.dtype,
    )
    transformed_links = compose(
        frame_changes[:, 1:],
        compose(sequences.links, inverse(frame_changes[:, :-1])),
    )
    encoder = _QueuedLinkEncoder(
        sequences.links.to(torch.float32),
        transformed_links.to(torch.float32),
    )

    rows = evaluate_dynamic_frame_covariance(
        sequences,
        frame_changes,
        encoder=encoder,
        batch_size=8,
        device="cpu",
    )

    assert encoder.call_count == 2
    assert tuple(rows.columns) == COVARIANCE_RESULT_COLUMNS
    assert len(rows) == 2 * sequences.num_sequences
    assert set(rows["link_tier"]) == {"oracle_link", "learned_link"}
    assert set(rows["pose_frame"]) == {"relative_dynamic_frame"}
    pose_columns = [
        column for column in COVARIANCE_RESULT_COLUMNS if column.startswith(("local_", "prefix_"))
    ]
    oracle = rows.query("link_tier == 'oracle_link'")
    learned = rows.query("link_tier == 'learned_link'")
    assert oracle[pose_columns].max().max() < 1e-12
    assert (
        oracle[[column for column in pose_columns if column.startswith("prefix_")]].max().max()
        < 1e-12
    )
    assert learned[pose_columns].max().max() < 2e-6
    assert (rows["raster_path_mse"] > 0).all()
    assert (rows["raster_path_relative_residual"] > 0).all()
    assert (
        rows.groupby("sequence_id")[
            [
                "raster_path_mse",
                "raster_final_mse",
                "raster_path_relative_residual",
                "raster_final_relative_residual",
            ]
        ]
        .nunique()
        .eq(1)
        .all()
        .all()
    )


@pytest.mark.skipif(
    not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_available(),
    reason="MPS is unavailable",
)
def test_mps_dynamic_frame_covariance_keeps_float64_oracle_on_cpu() -> None:
    programs = sample_repeated_word_batch(
        batch_size=1,
        num_words=1,
        parity="odd",
        velocity_regime=VelocityRegime((6.0,), (0.04,)),
        seed=53,
    )
    sequences = build_rendered_sequences(
        _asymmetric_images(1),
        torch.tensor([5]),
        programs,
        seed=53,
        canvas_size=19,
    )
    frame_changes = sample_time_varying_frame_changes(
        batch_size=1,
        num_frames=sequences.sequence_length + 1,
        rotation_range=(-0.04, 0.04),
        translation_range=(-0.01, 0.01),
        seed=59,
        dtype=torch.float64,
    )
    transformed_links = compose(
        frame_changes[:, 1:],
        compose(sequences.links, inverse(frame_changes[:, :-1])),
    )
    encoder = _QueuedLinkEncoder(
        sequences.links.to(torch.float32),
        transformed_links.to(torch.float32),
    ).to("mps")

    rows = evaluate_dynamic_frame_covariance(
        sequences,
        frame_changes,
        encoder=encoder,
        batch_size=1,
        device="mps",
    )

    oracle = rows.query("link_tier == 'oracle_link'")
    learned = rows.query("link_tier == 'learned_link'")
    assert set(oracle["device"]) == {"cpu"}
    assert set(oracle["pose_dtype"]) == {"float64"}
    assert set(learned["device"]) == {"mps:0"}
    assert set(learned["pose_dtype"]) == {"float32"}


def test_primary_pose_metrics_use_absolute_canvas_poses() -> None:
    programs = sample_repeated_word_batch(
        batch_size=1,
        num_words=1,
        parity="odd",
        velocity_regime=VelocityRegime((7.5,), (0.045,)),
        seed=37,
    )
    sequences = build_rendered_sequences(
        _asymmetric_images(1),
        torch.tensor([4]),
        programs,
        seed=37,
        canvas_size=19,
        initial_angle_range=(0.0, 0.0),
        initial_translation_range=(0.3, 0.3),
    )
    aggregator = _RotationBiasedAggregator()
    rows = evaluate_vision_sequences(
        sequences,
        encoder=_FixedLinkEncoder(programs.links.to(torch.float32)),
        learned_aggregators={"rotation_biased": aggregator},
        batch_size=1,
    )

    predicted_relative = aggregator(programs.links)
    predicted_absolute = compose(predicted_relative, sequences.initial_poses[:, None])
    expected = per_sequence_pose_metrics(predicted_absolute, sequences.absolute_target_poses)
    reported = rows.query("link_tier == 'learned_link' and method == 'rotation_biased'").iloc[0]
    for metric_name in POSE_METRIC_COLUMNS:
        assert reported[metric_name] == pytest.approx(float(expected[metric_name][0]))

    relative = per_sequence_pose_metrics(predicted_relative, sequences.target_prefixes)
    assert reported["final_translation_error"] != pytest.approx(
        float(relative["final_translation_error"][0])
    )


def test_learned_aggregators_require_and_only_consume_learned_links() -> None:
    programs = sample_repeated_word_batch(
        batch_size=1,
        num_words=1,
        parity="even",
        velocity_regime=VelocityRegime((5.0,), (0.03,)),
        seed=71,
    )
    sequences = build_rendered_sequences(
        _asymmetric_images(1),
        torch.tensor([2]),
        programs,
        seed=71,
        canvas_size=19,
    )
    with pytest.raises(ValueError, match="learned-link encoder"):
        evaluate_vision_sequences(
            sequences,
            learned_aggregators={"learned": _RecordingSerialAggregator()},
        )


def test_visual_aggregator_data_is_deterministic_disjoint_and_has_no_test_api() -> None:
    assert "test" not in inspect.signature(prepare_visual_aggregator_data).parameters
    images = _asymmetric_images(12)
    labels = torch.arange(12) % 10
    training = experiment.ImagePartition(
        images=images[:8],
        labels=labels[:8],
        base_indices=torch.arange(8),
        official_partition="train",
    )
    validation = experiment.ImagePartition(
        images=images[8:],
        labels=labels[8:],
        base_indices=torch.arange(8, 12),
        official_partition="train",
    )
    encoder = experiment.PairTransitionEncoder()
    options = {
        "seed": 11,
        "training_sequences": 8,
        "validation_sequences": 4,
        "sequence_lengths": (6, 12),
        "render_batch_size": 2,
        "encoder_batch_size": 4,
        "canvas_size": 19,
        "initial_translation_range": (-0.1, 0.1),
        "velocity_regime": VelocityRegime((4.0,), (0.03,)),
        "device": "cpu",
    }
    first = prepare_visual_aggregator_data(encoder, training, validation, **options)
    second = prepare_visual_aggregator_data(encoder, training, validation, **options)

    assert sum(batch.links.shape[0] for batch in first.training_batches) == 8
    assert sum(batch.links.shape[0] for batch in first.validation_batches) == 4
    assert first.provenance.groupby(["split", "sequence_length"]).size().to_dict() == {
        ("train", 6): 4,
        ("train", 12): 4,
        ("validation", 6): 2,
        ("validation", 12): 2,
    }
    assert set(first.provenance.query("split == 'train'")["base_index"]).isdisjoint(
        first.provenance.query("split == 'validation'")["base_index"]
    )
    assert set(first.provenance["training_target"]) == {"exact_relative_prefix"}
    assert set(first.provenance["pose_frame"]) == {"canvas_world_relative_to_oracle_initial_pose"}
    assert set(first.provenance["composition_convention"]) == {
        "current_link_left_multiplies_prefix"
    }
    pd.testing.assert_frame_equal(first.provenance, second.provenance)
    for left, right in zip(
        (*first.training_batches, *first.validation_batches),
        (*second.training_batches, *second.validation_batches),
        strict=True,
    ):
        torch.testing.assert_close(left.links, right.links)
        torch.testing.assert_close(left.targets, right.targets)

    with pytest.raises(ValueError, match="official training partition"):
        prepare_visual_aggregator_data(
            encoder,
            training,
            experiment.ImagePartition(
                images=validation.images,
                labels=validation.labels,
                base_indices=validation.base_indices,
                official_partition="test",
            ),
            **options,
        )


def test_visual_aggregator_selection_uses_validation_only_and_returns_all_models() -> None:
    assert "test" not in inspect.signature(tune_visual_aggregators).parameters
    batch = sample_repeated_word_batch(
        6,
        1,
        parity="even",
        velocity_regime=VelocityRegime((5.0,), (0.03,)),
        seed=91,
    )
    selection = tune_visual_aggregators(
        training_batches=(batch,),
        validation_batches=(batch,),
        candidate_configs=(
            TrainingConfig(
                hidden_size=8,
                learning_rate=1e-3,
                batch_size=3,
                max_epochs=1,
                patience=1,
            ),
        ),
        seed=91,
        device="cpu",
        dtype="float32",
    )

    assert set(selection.models) == {
        "gru",
        "independent_flow_gru",
        "learned_pose_composer",
    }
    assert set(selection.selected_configs) == set(selection.models)
    assert len(selection.metadata) == 3
    assert selection.metadata["selected"].all()
    assert set(selection.metadata["selection_metric"]) == {"validation_loss"}
    assert set(selection.metadata["training_target"]) == {"exact_relative_prefix"}
    assert set(selection.history["epoch"]) == {0, 1}


@pytest.mark.skipif(
    not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_available(),
    reason="MPS is unavailable",
)
def test_mps_evaluation_keeps_float64_oracle_on_cpu() -> None:
    programs = sample_repeated_word_batch(
        batch_size=1,
        num_words=1,
        parity="odd",
        velocity_regime=VelocityRegime((5.0,), (0.03,)),
        seed=41,
    )
    sequences = build_rendered_sequences(
        torch.rand(1, 1, 28, 28),
        torch.tensor([6]),
        programs,
        seed=41,
        canvas_size=32,
    )
    encoder = _FixedLinkEncoder(programs.links.to(torch.float32)).to("mps")

    rows = evaluate_vision_sequences(sequences, encoder=encoder, batch_size=1, device="mps")

    oracle_rows = rows.query("link_tier == 'oracle_link'")
    learned_rows = rows.query("link_tier == 'learned_link'")
    assert set(oracle_rows["device"]) == {"cpu"}
    assert set(oracle_rows["pose_dtype"]) == {"float64"}
    assert set(learned_rows["device"]) == {"mps:0"}
    assert set(learned_rows["pose_dtype"]) == {"float32"}
