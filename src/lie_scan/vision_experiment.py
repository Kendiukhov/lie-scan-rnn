"""Leakage-safe training and evaluation utilities for the MNIST pose experiment.

This module joins the deliberately small building blocks in :mod:`lie_scan.vision`,
:mod:`lie_scan.synthetic`, :mod:`lie_scan.scan`, and :mod:`lie_scan.metrics`.  It keeps three
experimental invariants explicit:

* validation examples come from a deterministic subset of the official MNIST training partition;
* sequence frames are rendered once from the original digit, never by recursively warping frames;
* every aggregator in an evaluation tier receives the same tensor of local links.

The functions return tensors, dataclasses, and a tidy :class:`pandas.DataFrame`; they do not write
checkpoints, metrics, or other artifacts to disk.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from os import PathLike
from typing import Any, Literal

import pandas as pd
import torch
from torch import nn

from lie_scan.groups import compose, from_angle_translation, inverse, se2_log
from lie_scan.metrics import (
    image_mse,
    landmark_rmse,
    normalized_equivariance_residual,
    per_sequence_image_metrics,
    per_sequence_pose_metrics,
    translation_error,
    wrapped_rotation_error,
)
from lie_scan.models import (
    GRUPoseIntegrator,
    IndependentFlowGRU,
    LearnedPoseComposer,
    trainable_parameter_count,
)
from lie_scan.scan import (
    bch2_prefix,
    factorized_prefix,
    lie_additive_prefix,
    parallel_prefix,
    serial_prefix,
)
from lie_scan.synthetic import (
    SyntheticBatch,
    VelocityRegime,
    sample_control_batch,
    sample_repeated_word_batch,
)
from lie_scan.synthetic_experiment import LEARNED_METHODS, TrainingConfig, train_model
from lie_scan.vision import (
    FramePairBatch,
    PairTransitionEncoder,
    act_image,
    encode_adjacent_pairs,
    pad_to_canvas,
    render_pose_sequence,
    sample_frame_pairs,
)

SequenceCondition = Literal["even", "odd", "commutator", "rotation", "translation"]

# Image translations use normalized canvas coordinates.  The interpolation points lie strictly
# inside the training intervals, while extrapolation starts beyond their upper endpoints.
MNIST_VELOCITY_REGIMES: dict[str, VelocityRegime] = {
    "mnist_train": VelocityRegime((4.0, 8.0, 12.0), (0.03, 0.055, 0.08)),
    "mnist_interior": VelocityRegime((6.0, 10.0), (0.04, 0.07)),
    "mnist_extrapolation": VelocityRegime((16.0, 20.0, 24.0), (0.10, 0.13, 0.16)),
}

STANDARD_AGGREGATORS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "lie_scan": parallel_prefix,
    "serial": serial_prefix,
    "factorized": factorized_prefix,
    "lie_additive": lie_additive_prefix,
    "bch2": bch2_prefix,
}

POSE_METRIC_COLUMNS = (
    "path_rotation_error_rad",
    "final_rotation_error_rad",
    "path_translation_error",
    "final_translation_error",
    "path_landmark_rmse",
    "final_landmark_rmse",
)
IMAGE_METRIC_COLUMNS = (
    "path_image_mse",
    "final_image_mse",
    "path_foreground_iou",
    "final_foreground_iou",
)
DECOMPOSITION_METRIC_COLUMNS = tuple(
    f"{prefix}_{metric}"
    for prefix in ("aggregation", "link_propagation")
    for metric in POSE_METRIC_COLUMNS
)
RESULT_COLUMNS = (
    "sequence_id",
    "base_index",
    "digit_label",
    "condition",
    "velocity_regime",
    "seed",
    "sequence_length",
    "link_tier",
    "method",
    "device",
    "pose_dtype",
    "pose_frame",
    *POSE_METRIC_COLUMNS,
    *IMAGE_METRIC_COLUMNS,
    *DECOMPOSITION_METRIC_COLUMNS,
)
COVARIANCE_POSE_METRIC_COLUMNS = tuple(
    f"{scope}_{metric}" for scope in ("local", "prefix") for metric in POSE_METRIC_COLUMNS
)
COVARIANCE_RASTER_METRIC_COLUMNS = (
    "raster_path_mse",
    "raster_final_mse",
    "raster_path_relative_residual",
    "raster_final_relative_residual",
)
COVARIANCE_RESULT_COLUMNS = (
    "sequence_id",
    "base_index",
    "digit_label",
    "condition",
    "velocity_regime",
    "seed",
    "sequence_length",
    "link_tier",
    "device",
    "pose_dtype",
    "pose_frame",
    "raster_comparison",
    *COVARIANCE_POSE_METRIC_COLUMNS,
    *COVARIANCE_RASTER_METRIC_COLUMNS,
)


@dataclass(frozen=True)
class ImagePartition:
    """An in-memory image partition with indices into its official MNIST split."""

    images: torch.Tensor
    labels: torch.Tensor
    base_indices: torch.Tensor
    official_partition: Literal["train", "test"]

    def __post_init__(self) -> None:
        if self.images.ndim != 4:
            raise ValueError(
                "partition images must have shape (examples, channels, H, W), "
                f"got {tuple(self.images.shape)}"
            )
        size = self.images.shape[0]
        if self.labels.shape != (size,) or self.base_indices.shape != (size,):
            raise ValueError("partition labels and base_indices must have one entry per image")

    def __len__(self) -> int:
        return self.images.shape[0]


@dataclass(frozen=True)
class MNISTSplits:
    """Official-test-isolated MNIST train, validation, and test tensors."""

    train: ImagePartition
    validation: ImagePartition
    test: ImagePartition


@dataclass(frozen=True)
class VisualAggregatorData:
    """Frozen estimated-link train/validation data for visual pose aggregators."""

    training_batches: tuple[SyntheticBatch, ...]
    validation_batches: tuple[SyntheticBatch, ...]
    provenance: pd.DataFrame


@dataclass(frozen=True)
class VisualAggregatorSelection:
    """Validation-selected visual aggregators and their complete tuning records."""

    models: dict[str, nn.Module]
    selected_configs: dict[str, TrainingConfig]
    metadata: pd.DataFrame
    history: pd.DataFrame


@dataclass(frozen=True)
class MNISTTrainValidation:
    """Train and validation tensors derived only from the official training partition."""

    train: ImagePartition
    validation: ImagePartition


@dataclass(frozen=True)
class EncoderTrainingResult:
    """The best early-stopped encoder and its per-epoch loss history."""

    encoder: PairTransitionEncoder
    history: pd.DataFrame
    best_epoch: int
    best_validation_loss: float

    @property
    def epochs_trained(self) -> int:
        """Number of completed epochs, including the best epoch."""

        return len(self.history)


@dataclass(frozen=True)
class RenderedSequenceBatch:
    """One-shot-rendered digit trajectories and their exact relative programs.

    ``frames`` includes the randomly posed initial frame at index zero.  ``links`` and
    ``target_prefixes`` have one fewer time step and are relative to the initial pose.  Absolute
    targets obey ``absolute_target_poses = compose(target_prefixes, initial_poses[:, None])``.
    """

    source_images: torch.Tensor
    frames: torch.Tensor
    links: torch.Tensor
    target_prefixes: torch.Tensor
    initial_poses: torch.Tensor
    absolute_target_poses: torch.Tensor
    digit_labels: torch.Tensor
    base_indices: torch.Tensor
    token_ids: torch.Tensor
    rotation_degrees: torch.Tensor
    translation_magnitudes: torch.Tensor
    condition: str
    velocity_regime: str
    seed: int

    def __post_init__(self) -> None:
        if self.source_images.ndim != 4:
            raise ValueError("source_images must have shape (batch, channels, H, W)")
        batch_size = self.source_images.shape[0]
        if self.links.ndim != 3 or self.links.shape[0] != batch_size or self.links.shape[-1] != 4:
            raise ValueError("links must have shape (batch, time, 4)")
        time_steps = self.links.shape[1]
        expected_frame_shape = (
            batch_size,
            time_steps + 1,
            *self.source_images.shape[1:],
        )
        if self.frames.shape != expected_frame_shape:
            raise ValueError(
                f"frames must have shape {expected_frame_shape}, got {tuple(self.frames.shape)}"
            )
        if self.target_prefixes.shape != self.links.shape:
            raise ValueError("target_prefixes must have the same shape as links")
        if self.absolute_target_poses.shape != self.links.shape:
            raise ValueError("absolute_target_poses must have the same shape as links")
        if self.initial_poses.shape != (batch_size, 4):
            raise ValueError("initial_poses must have shape (batch, 4)")
        if self.digit_labels.shape != (batch_size,) or self.base_indices.shape != (batch_size,):
            raise ValueError("digit_labels and base_indices must have one entry per sequence")
        if self.token_ids.shape != (batch_size, time_steps):
            raise ValueError("token_ids must have shape (batch, time)")

    @property
    def num_sequences(self) -> int:
        return self.links.shape[0]

    @property
    def sequence_length(self) -> int:
        return self.links.shape[1]


def stratified_split_indices(
    labels: torch.Tensor,
    *,
    train_size: int = 50_000,
    validation_size: int = 10_000,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partition base indices with deterministic proportional class stratification.

    The two requested sizes must exhaust ``labels``.  Validation allocations use exact integer
    largest-remainder apportionment, so the result has the requested size even when class counts
    are unequal.  Returned indices are CPU ``int64`` tensors and are shuffled independently.
    """

    if not isinstance(labels, torch.Tensor) or labels.ndim != 1:
        raise ValueError("labels must be a one-dimensional torch.Tensor")
    if labels.numel() == 0:
        raise ValueError("labels must not be empty")
    _validate_positive_int("train_size", train_size)
    _validate_positive_int("validation_size", validation_size)
    if train_size + validation_size != labels.numel():
        raise ValueError(
            "train_size and validation_size must partition every base example: "
            f"{train_size} + {validation_size} != {labels.numel()}"
        )

    cpu_labels = labels.detach().to(device="cpu")
    classes, counts = torch.unique(cpu_labels, sorted=True, return_counts=True)
    total = labels.numel()
    # Integer arithmetic avoids platform-dependent rounding in proportional allocation.
    validation_counts = torch.div(
        counts * validation_size,
        total,
        rounding_mode="floor",
    )
    remainders = (counts * validation_size) % total
    unallocated = validation_size - int(validation_counts.sum().item())
    remainder_order = sorted(
        range(len(classes)),
        key=lambda index: (-int(remainders[index]), int(classes[index])),
    )
    for class_index in remainder_order[:unallocated]:
        validation_counts[class_index] += 1

    generator = torch.Generator(device="cpu").manual_seed(seed)
    train_parts: list[torch.Tensor] = []
    validation_parts: list[torch.Tensor] = []
    for class_index, class_label in enumerate(classes):
        class_positions = torch.nonzero(cpu_labels == class_label, as_tuple=False).squeeze(1)
        class_positions = class_positions[
            torch.randperm(class_positions.numel(), generator=generator)
        ]
        class_validation_size = int(validation_counts[class_index].item())
        validation_parts.append(class_positions[:class_validation_size])
        train_parts.append(class_positions[class_validation_size:])

    train_indices = torch.cat(train_parts)
    validation_indices = torch.cat(validation_parts)
    train_indices = train_indices[torch.randperm(train_indices.numel(), generator=generator)]
    validation_indices = validation_indices[
        torch.randperm(validation_indices.numel(), generator=generator)
    ]
    if train_indices.numel() != train_size or validation_indices.numel() != validation_size:
        raise RuntimeError("internal stratification error: split sizes do not match the request")
    return train_indices, validation_indices


def load_mnist_train_validation(
    root: str | PathLike[str],
    *,
    split_seed: int = 0,
    train_size: int = 50_000,
    validation_size: int = 10_000,
    download: bool = False,
    dataset_factory: Callable[..., Any] | None = None,
) -> MNISTTrainValidation:
    """Load a deterministic split without instantiating the official test dataset.

    This deliberately narrower loader is for calibration and model-selection code.  Its return
    type has no test field, so callers cannot accidentally inspect official-test images after
    loading.  ``dataset_factory`` follows the ``torchvision.datasets.MNIST`` constructor and is an
    injection point for offline tests.
    """

    if dataset_factory is None:
        # Keep torchvision optional at module import time; pure tensor experiments need not import
        # its compiled image operators.
        from torchvision.datasets import MNIST

        dataset_factory = MNIST

    official_train = dataset_factory(root=str(root), train=True, download=download)
    train_images, train_labels = _extract_mnist_tensors(official_train)
    train_indices, validation_indices = stratified_split_indices(
        train_labels,
        train_size=train_size,
        validation_size=validation_size,
        seed=split_seed,
    )
    return MNISTTrainValidation(
        train=ImagePartition(
            images=train_images.index_select(0, train_indices),
            labels=train_labels.index_select(0, train_indices),
            base_indices=train_indices,
            official_partition="train",
        ),
        validation=ImagePartition(
            images=train_images.index_select(0, validation_indices),
            labels=train_labels.index_select(0, validation_indices),
            base_indices=validation_indices,
            official_partition="train",
        ),
    )


def load_mnist_splits(
    root: str | PathLike[str],
    *,
    split_seed: int = 0,
    train_size: int = 50_000,
    validation_size: int = 10_000,
    download: bool = False,
    dataset_factory: Callable[..., Any] | None = None,
) -> MNISTSplits:
    """Load official torchvision MNIST tensors without exposing test images to model selection.

    ``dataset_factory`` is an injection point for tests and offline mirrors.  It must follow the
    ``torchvision.datasets.MNIST(root=..., train=..., download=...)`` interface and expose ``data``
    and ``targets`` tensors.  Downloading is opt-in because it is the only operation here that may
    write to ``root``.
    """

    if dataset_factory is None:
        # Keep torchvision optional at module import time; pure tensor experiments need not import
        # its compiled image operators.
        from torchvision.datasets import MNIST

        dataset_factory = MNIST

    train_validation = load_mnist_train_validation(
        root,
        split_seed=split_seed,
        train_size=train_size,
        validation_size=validation_size,
        download=download,
        dataset_factory=dataset_factory,
    )
    official_test = dataset_factory(root=str(root), train=False, download=download)
    test_images, test_labels = _extract_mnist_tensors(official_test)
    test_indices = torch.arange(test_labels.numel(), dtype=torch.int64)

    return MNISTSplits(
        train=train_validation.train,
        validation=train_validation.validation,
        test=ImagePartition(
            images=test_images,
            labels=test_labels,
            base_indices=test_indices,
            official_partition="test",
        ),
    )


# A longer alias makes the official partition guarantee visible at call sites.
load_official_mnist_splits = load_mnist_splits


def balanced_pose_regression_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    rotation_scale: float,
    translation_scale: float,
) -> torch.Tensor:
    """Return dimensionless pose loss with fixed angular and translational scales.

    The two terms are squared wrapped-angle error and squared Euclidean translation error.  A
    rotation error of ``rotation_scale`` therefore contributes one, as does a translation error of
    ``translation_scale``.  Explicit scales prevent the relative loss weighting from changing with
    the random primitive sampled in a particular batch.
    """

    _validate_positive_scale("rotation_scale", rotation_scale)
    _validate_positive_scale("translation_scale", translation_scale)
    rotation_term = (wrapped_rotation_error(prediction, target) / rotation_scale).square()
    translation_term = (translation_error(prediction, target) / translation_scale).square()
    return (rotation_term + translation_term).mean()


def local_link_diagnostics(
    predicted_links: torch.Tensor,
    target_links: torch.Tensor,
    initial_poses: torch.Tensor,
    *,
    is_rotation: torch.Tensor | None = None,
) -> pd.DataFrame:
    """Return per-pair link errors alongside the initial image position.

    These records make it straightforward to plot encoder error against distance from the canvas
    centre and to inspect rotation and translation primitives separately.  No binning is imposed;
    analysis code can choose bins without regenerating predictions.
    """

    if predicted_links.ndim != 2 or predicted_links.shape[-1] != 4:
        raise ValueError("predicted_links must have shape (pairs, 4)")
    if target_links.shape != predicted_links.shape or initial_poses.shape != predicted_links.shape:
        raise ValueError("target_links and initial_poses must match predicted_links")
    pair_count = predicted_links.shape[0]
    if is_rotation is not None and is_rotation.shape != (pair_count,):
        raise ValueError(f"is_rotation must have shape ({pair_count},)")

    targets = target_links.to(device=predicted_links.device, dtype=predicted_links.dtype)
    positions = initial_poses[:, 2:4].detach().cpu()
    diagnostics: dict[str, Any] = {
        "pair_id": range(pair_count),
        "initial_tx": positions[:, 0].tolist(),
        "initial_ty": positions[:, 1].tolist(),
        "initial_radius": torch.linalg.vector_norm(positions, dim=-1).tolist(),
        "link_rotation_error_rad": wrapped_rotation_error(predicted_links, targets)
        .detach()
        .cpu()
        .tolist(),
        "link_translation_error": translation_error(predicted_links, targets)
        .detach()
        .cpu()
        .tolist(),
        "link_landmark_rmse": landmark_rmse(predicted_links, targets).detach().cpu().tolist(),
    }
    if is_rotation is not None:
        diagnostics["primitive"] = [
            "rotation" if value else "translation" for value in is_rotation.detach().cpu().tolist()
        ]
    return pd.DataFrame(diagnostics)


def sample_time_varying_frame_changes(
    *,
    batch_size: int,
    num_frames: int,
    rotation_range: tuple[float, float],
    translation_range: tuple[float, float],
    seed: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Sample independent absolute frame changes ``q_t`` for every sequence and time.

    Angles and both normalized-coordinate translation components are sampled independently and
    uniformly from the supplied closed intervals.  Sampling occurs on CPU for reproducibility and
    the resulting valid ``SE(2)`` poses are moved to ``device`` only after construction.
    """

    _validate_positive_int("batch_size", batch_size)
    _validate_positive_int("num_frames", num_frames)
    _validate_interval("rotation_range", rotation_range)
    _validate_interval("translation_range", translation_range)
    if not dtype.is_floating_point:
        raise TypeError(f"dtype must be floating point, got {dtype}")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    angles = _cpu_uniform(
        (batch_size, num_frames),
        rotation_range,
        dtype=dtype,
        generator=generator,
    )
    translations = _cpu_uniform(
        (batch_size, num_frames, 2),
        translation_range,
        dtype=dtype,
        generator=generator,
    )
    return from_angle_translation(angles, translations).to(device)


def evaluate_dynamic_frame_covariance(
    sequences: RenderedSequenceBatch,
    frame_changes: torch.Tensor,
    *,
    encoder: nn.Module | None = None,
    batch_size: int = 128,
    device: torch.device | str | None = None,
    include_oracle: bool = True,
) -> pd.DataFrame:
    r"""Evaluate the two-endpoint covariance law on directly rendered frame sequences.

    If the original absolute digit pose is ``p_t``, the counterfactual frame is rendered directly
    from the source digit at ``q_t p_t``.  The observed transformed link is compared with
    ``q_t \hat a_t q_{t-1}^{-1}``, where ``\hat a_t`` is the link obtained from the original pair.
    Ordered prefixes are compared with ``q_t \hat P_t q_0^{-1}``.  Oracle and learned tiers share
    the same ``q_t`` and pixels.

    Bilinear rasterization is not a group representation.  Its separate diagnostic compares the
    direct rendering at ``q_t p_t`` with a single rewarp of the already rendered original frame by
    ``q_t``; it is duplicated across link tiers solely to keep every row self-contained.
    """

    _validate_positive_int("batch_size", batch_size)
    expected_change_shape = (
        sequences.num_sequences,
        sequences.sequence_length + 1,
        4,
    )
    if frame_changes.shape != expected_change_shape:
        raise ValueError(
            f"frame_changes must have shape {expected_change_shape}, "
            f"got {tuple(frame_changes.shape)}"
        )
    if not frame_changes.is_floating_point():
        raise TypeError("frame_changes must have a floating-point dtype")
    if not include_oracle and encoder is None:
        raise ValueError("covariance evaluation needs include_oracle=True or an encoder")

    all_absolute_poses = torch.cat(
        (sequences.initial_poses[:, None], sequences.absolute_target_poses),
        dim=1,
    )
    render_changes = frame_changes.to(
        device=all_absolute_poses.device,
        dtype=all_absolute_poses.dtype,
    )
    transformed_absolute_poses = compose(render_changes, all_absolute_poses)
    transformed_frames = render_pose_sequence(
        sequences.source_images,
        transformed_absolute_poses,
    )
    rewarped_frames = act_image(
        frame_changes.to(device=sequences.frames.device, dtype=sequences.frames.dtype),
        sequences.frames,
    )
    direct_path = transformed_frames[:, 1:]
    rewarped_path = rewarped_frames[:, 1:]
    raster_mse = image_mse(rewarped_path, direct_path)
    raster_relative = normalized_equivariance_residual(
        rewarped_path,
        direct_path,
        feature_dims=(-3, -2, -1),
    )
    raster_metrics = {
        "raster_path_mse": raster_mse.mean(dim=-1),
        "raster_final_mse": raster_mse[:, -1],
        "raster_path_relative_residual": raster_relative.mean(dim=-1),
        "raster_final_relative_residual": raster_relative[:, -1],
    }

    exact_transformed_poses = transformed_absolute_poses.to(
        device=sequences.links.device,
        dtype=sequences.links.dtype,
    )
    # Derive the oracle counterfactual links independently from absolute poses.  Computing them
    # from the covariance formula itself would make the local oracle residual tautologically zero.
    exact_transformed_links = compose(
        exact_transformed_poses[:, 1:],
        inverse(exact_transformed_poses[:, :-1]),
    )
    tiers: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    if include_oracle:
        tiers.append(("oracle_link", sequences.links, exact_transformed_links))
    if encoder is not None:
        encoder_device = torch.device(device) if device is not None else _module_device(encoder)
        encoder.to(encoder_device)
        original_estimates = estimate_adjacent_links(
            encoder,
            sequences.frames,
            batch_size=batch_size,
            device=encoder_device,
        )
        transformed_estimates = estimate_adjacent_links(
            encoder,
            transformed_frames,
            batch_size=batch_size,
            device=encoder_device,
        )
        tiers.append(("learned_link", original_estimates, transformed_estimates))

    records: list[dict[str, int | float | str]] = []
    with torch.no_grad():
        for link_tier, original_links, observed_transformed_links in tiers:
            tier_changes = frame_changes.to(
                device=original_links.device,
                dtype=original_links.dtype,
            )
            expected_transformed_links = compose(
                tier_changes[:, 1:],
                compose(original_links, inverse(tier_changes[:, :-1])),
            )
            original_prefixes = parallel_prefix(original_links)
            observed_transformed_prefixes = parallel_prefix(observed_transformed_links)
            expected_transformed_prefixes = compose(
                tier_changes[:, 1:],
                compose(original_prefixes, inverse(tier_changes[:, :1])),
            )
            local_metrics = per_sequence_pose_metrics(
                observed_transformed_links,
                expected_transformed_links,
            )
            prefix_metrics = per_sequence_pose_metrics(
                observed_transformed_prefixes,
                expected_transformed_prefixes,
            )
            tier_metrics = {
                **{f"local_{name}": values for name, values in local_metrics.items()},
                **{f"prefix_{name}": values for name, values in prefix_metrics.items()},
                **raster_metrics,
            }
            _append_covariance_records(
                records,
                sequences=sequences,
                link_tier=link_tier,
                prediction_device=str(original_links.device),
                prediction_dtype=str(original_links.dtype).removeprefix("torch."),
                metrics=tier_metrics,
            )
    return pd.DataFrame.from_records(records, columns=COVARIANCE_RESULT_COLUMNS)


def train_pair_transition_encoder(
    train_images: torch.Tensor,
    validation_images: torch.Tensor,
    *,
    seed: int,
    canvas_size: int = 64,
    train_pairs_per_epoch: int = 30_000,
    validation_pairs: int = 5_000,
    batch_size: int = 128,
    max_epochs: int = 40,
    patience: int = 6,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    min_delta: float = 0.0,
    rotation_range: tuple[float, float] = (math.radians(4.0), math.radians(12.0)),
    translation_range: tuple[float, float] = (0.03, 0.08),
    initial_angle_range: tuple[float, float] = (-math.pi, math.pi),
    initial_translation_range: tuple[float, float] = (-0.45, 0.45),
    rotation_scale: float = math.radians(12.0),
    translation_scale: float = 0.08,
    device: torch.device | str = "cpu",
    encoder: PairTransitionEncoder | None = None,
) -> EncoderTrainingResult:
    """Train a pair encoder on fresh primitive motions with fixed validation pairs.

    Training transformations are regenerated for every optimization batch.  In contrast, all
    validation pairs are sampled exactly once before the first epoch and reused for early
    stopping.  The returned encoder contains the state from the epoch with minimum validation
    loss, not the final optimization state.
    """

    train_images = _validate_image_tensor("train_images", train_images)
    validation_images = _validate_image_tensor("validation_images", validation_images)
    if train_images.shape[1] != validation_images.shape[1]:
        raise ValueError("training and validation images must have the same channel count")
    for name, value in (
        ("train_pairs_per_epoch", train_pairs_per_epoch),
        ("validation_pairs", validation_pairs),
        ("batch_size", batch_size),
        ("max_epochs", max_epochs),
        ("patience", patience),
    ):
        _validate_positive_int(name, value)
    if learning_rate <= 0.0 or not math.isfinite(learning_rate):
        raise ValueError("learning_rate must be finite and positive")
    if weight_decay < 0.0 or not math.isfinite(weight_decay):
        raise ValueError("weight_decay must be finite and nonnegative")
    if min_delta < 0.0 or not math.isfinite(min_delta):
        raise ValueError("min_delta must be finite and nonnegative")
    _validate_positive_scale("rotation_scale", rotation_scale)
    _validate_positive_scale("translation_scale", translation_scale)

    compute_device = torch.device(device)
    if encoder is None:
        # Isolate initialization from the caller's global RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            encoder = PairTransitionEncoder(in_channels=train_images.shape[1])
    encoder = encoder.to(compute_device)
    optimizer = torch.optim.Adam(
        encoder.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    train_index_generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    validation_index_generator = torch.Generator(device="cpu").manual_seed(seed + 2)
    train_motion_generator = _make_motion_generator(compute_device, seed + 3)
    validation_motion_generator = _make_motion_generator(compute_device, seed + 4)
    pair_options = {
        "canvas_size": canvas_size,
        "rotation_range": rotation_range,
        "translation_range": translation_range,
        "initial_angle_range": initial_angle_range,
        "initial_translation_range": initial_translation_range,
        "primitive": "mixed",
    }
    fixed_validation_batches = _sample_pair_batches(
        validation_images,
        num_pairs=validation_pairs,
        batch_size=batch_size,
        index_generator=validation_index_generator,
        motion_generator=validation_motion_generator,
        device=compute_device,
        pair_options=pair_options,
    )

    best_loss = math.inf
    early_stopping_reference = math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history_records: list[dict[str, float | int]] = []

    for epoch in range(1, max_epochs + 1):
        encoder.train()
        train_loss_sum = 0.0
        train_count = 0
        for pairs in _iter_pair_batches(
            train_images,
            num_pairs=train_pairs_per_epoch,
            batch_size=batch_size,
            index_generator=train_index_generator,
            motion_generator=train_motion_generator,
            device=compute_device,
            pair_options=pair_options,
        ):
            optimizer.zero_grad(set_to_none=True)
            prediction = encoder(pairs.previous_frames, pairs.next_frames)
            loss = balanced_pose_regression_loss(
                prediction,
                pairs.target_links,
                rotation_scale=rotation_scale,
                translation_scale=translation_scale,
            )
            loss.backward()
            optimizer.step()
            current_batch_size = pairs.target_links.shape[0]
            train_loss_sum += float(loss.detach()) * current_batch_size
            train_count += current_batch_size

        encoder.eval()
        validation_loss_sum = 0.0
        validation_rotation_error_sum = 0.0
        validation_translation_error_sum = 0.0
        validation_count = 0
        with torch.no_grad():
            for pairs in fixed_validation_batches:
                prediction = encoder(pairs.previous_frames, pairs.next_frames)
                loss = balanced_pose_regression_loss(
                    prediction,
                    pairs.target_links,
                    rotation_scale=rotation_scale,
                    translation_scale=translation_scale,
                )
                current_batch_size = pairs.target_links.shape[0]
                validation_loss_sum += float(loss) * current_batch_size
                validation_rotation_error_sum += float(
                    wrapped_rotation_error(prediction, pairs.target_links).sum()
                )
                validation_translation_error_sum += float(
                    translation_error(prediction, pairs.target_links).sum()
                )
                validation_count += current_batch_size

        train_loss = train_loss_sum / train_count
        validation_loss = validation_loss_sum / validation_count
        validation_rotation_error = validation_rotation_error_sum / validation_count
        validation_translation_error = validation_translation_error_sum / validation_count
        history_records.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_rotation_error_rad": validation_rotation_error,
                "validation_translation_error": validation_translation_error,
            }
        )
        # Checkpoint every strict improvement.  ``min_delta`` controls patience only; it must not
        # cause a worse checkpoint to be returned when a smaller improvement was observed.
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone() for name, value in encoder.state_dict().items()
            }

        if validation_loss < early_stopping_reference - min_delta:
            early_stopping_reference = validation_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        raise RuntimeError("training completed without a finite validation checkpoint")
    encoder.load_state_dict(best_state)
    encoder.eval()
    history = pd.DataFrame.from_records(
        history_records,
        columns=(
            "epoch",
            "train_loss",
            "validation_loss",
            "validation_rotation_error_rad",
            "validation_translation_error",
        ),
    )
    return EncoderTrainingResult(
        encoder=encoder,
        history=history,
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
    )


def build_rendered_sequences(
    base_images: torch.Tensor,
    digit_labels: torch.Tensor,
    programs: SyntheticBatch,
    *,
    seed: int,
    canvas_size: int = 64,
    initial_angle_range: tuple[float, float] = (-math.pi, math.pi),
    initial_translation_range: tuple[float, float] = (-0.12, 0.12),
    base_indices: torch.Tensor | None = None,
    condition: str = "custom",
    velocity_regime: str = "custom",
    initial_pose_seed: int | None = None,
) -> RenderedSequenceBatch:
    """Render supplied source digits under a synthetic program and random initial poses.

    The returned time axis contains the initial frame followed by one frame per link.  All of them
    are produced in a single call to :func:`render_pose_sequence` from ``source_images``.  This is
    important: recursively warping the previous raster would introduce time-dependent blur that is
    unrelated to pose integration.
    """

    base_images = _validate_image_tensor("base_images", base_images)
    batch_size = programs.links.shape[0]
    if base_images.shape[0] != batch_size:
        raise ValueError(
            f"base_images has {base_images.shape[0]} examples but programs has batch {batch_size}"
        )
    digit_labels = _validate_labels(digit_labels, batch_size)
    if base_indices is None:
        base_indices = torch.arange(batch_size, dtype=torch.int64)
    else:
        base_indices = _validate_labels(base_indices, batch_size, name="base_indices")
    _validate_interval("initial_angle_range", initial_angle_range)
    _validate_interval("initial_translation_range", initial_translation_range)

    source_images = pad_to_canvas(base_images, canvas_size=canvas_size)
    pose_device = source_images.device
    pose_dtype = programs.targets.dtype
    pose_generator = torch.Generator(device="cpu").manual_seed(
        seed if initial_pose_seed is None else initial_pose_seed
    )
    initial_angles = _cpu_uniform(
        (batch_size,),
        initial_angle_range,
        dtype=pose_dtype,
        generator=pose_generator,
    ).to(pose_device)
    initial_translations = _cpu_uniform(
        (batch_size, 2),
        initial_translation_range,
        dtype=pose_dtype,
        generator=pose_generator,
    ).to(pose_device)
    initial_poses = from_angle_translation(initial_angles, initial_translations)

    links = programs.links.to(pose_device)
    target_prefixes = programs.targets.to(pose_device)
    absolute_target_poses = compose(target_prefixes, initial_poses[:, None, :])
    all_absolute_poses = torch.cat((initial_poses[:, None, :], absolute_target_poses), dim=1)
    frames = render_pose_sequence(source_images, all_absolute_poses)
    return RenderedSequenceBatch(
        source_images=source_images,
        frames=frames,
        links=links,
        target_prefixes=target_prefixes,
        initial_poses=initial_poses,
        absolute_target_poses=absolute_target_poses,
        digit_labels=digit_labels.detach().clone(),
        base_indices=base_indices.detach().clone(),
        token_ids=programs.token_ids.to(pose_device),
        rotation_degrees=programs.rotation_degrees.to(pose_device),
        translation_magnitudes=programs.translation_magnitudes.to(pose_device),
        condition=condition,
        velocity_regime=velocity_regime,
        seed=seed,
    )


def sample_rendered_sequences(
    base_images: torch.Tensor,
    digit_labels: torch.Tensor,
    *,
    condition: SequenceCondition,
    batch_size: int,
    num_blocks: int,
    velocity_regime: str | VelocityRegime,
    seed: int,
    canvas_size: int = 64,
    initial_angle_range: tuple[float, float] = (-math.pi, math.pi),
    initial_translation_range: tuple[float, float] = (-0.12, 0.12),
    base_indices: torch.Tensor | None = None,
    velocity_regimes: Mapping[str, VelocityRegime] | None = None,
) -> RenderedSequenceBatch:
    """Select source digits and build an even, odd, or control sequence batch.

    Selection is without replacement when enough source images are available and with replacement
    otherwise.  ``num_blocks`` means six-step words for ``even``/``odd`` and four-step loops for
    control conditions.
    """

    base_images = _validate_image_tensor("base_images", base_images)
    digit_labels = _validate_labels(digit_labels, base_images.shape[0])
    _validate_positive_int("batch_size", batch_size)
    _validate_positive_int("num_blocks", num_blocks)
    if base_indices is None:
        base_indices = torch.arange(base_images.shape[0], dtype=torch.int64)
    else:
        base_indices = _validate_labels(
            base_indices,
            base_images.shape[0],
            name="base_indices",
        )

    selection_generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    if batch_size <= base_images.shape[0]:
        selected_positions = torch.randperm(base_images.shape[0], generator=selection_generator)[
            :batch_size
        ]
    else:
        selected_positions = torch.randint(
            base_images.shape[0],
            (batch_size,),
            generator=selection_generator,
        )
    selected_images = _index_first_dimension(base_images, selected_positions)
    selected_labels = _index_first_dimension(digit_labels, selected_positions)
    selected_base_indices = _index_first_dimension(base_indices, selected_positions)

    named_velocity_regimes = (
        MNIST_VELOCITY_REGIMES if velocity_regimes is None else velocity_regimes
    )
    resolved_velocity_regime = (
        named_velocity_regimes.get(velocity_regime, velocity_regime)
        if isinstance(velocity_regime, str)
        else velocity_regime
    )
    if condition in ("even", "odd"):
        programs = sample_repeated_word_batch(
            batch_size=batch_size,
            num_words=num_blocks,
            parity=condition,
            velocity_regime=resolved_velocity_regime,
            seed=seed,
        )
    elif condition in ("commutator", "rotation", "translation"):
        programs = sample_control_batch(
            batch_size=batch_size,
            num_loops=num_blocks,
            control=condition,
            velocity_regime=resolved_velocity_regime,
            seed=seed,
        )
    else:
        raise ValueError(f"unknown sequence condition: {condition!r}")
    regime_name = velocity_regime if isinstance(velocity_regime, str) else "custom"
    return build_rendered_sequences(
        selected_images,
        selected_labels,
        programs,
        seed=seed,
        canvas_size=canvas_size,
        initial_angle_range=initial_angle_range,
        initial_translation_range=initial_translation_range,
        base_indices=selected_base_indices,
        condition=condition,
        velocity_regime=regime_name,
        initial_pose_seed=seed + 2,
    )


def estimate_adjacent_links(
    encoder: nn.Module,
    frames: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Encode each adjacent pair exactly once, in sequence-sized memory batches."""

    _validate_positive_int("batch_size", batch_size)
    if frames.ndim != 5 or frames.shape[1] < 2:
        raise ValueError("frames must have shape (batch, time >= 2, channels, H, W)")
    compute_device = torch.device(device) if device is not None else _module_device(encoder)
    input_dtype = _module_dtype(encoder, fallback=frames.dtype)
    was_training = encoder.training
    encoder.eval()
    estimated_chunks: list[torch.Tensor] = []
    try:
        with torch.no_grad():
            for start in range(0, frames.shape[0], batch_size):
                frame_chunk = frames[start : start + batch_size].to(
                    device=compute_device,
                    dtype=input_dtype,
                )
                estimated_chunks.append(encode_adjacent_pairs(encoder, frame_chunk))
    finally:
        encoder.train(was_training)
    return torch.cat(estimated_chunks, dim=0)


def prepare_visual_aggregator_data(
    encoder: nn.Module,
    training_partition: ImagePartition,
    validation_partition: ImagePartition,
    *,
    seed: int,
    training_sequences: int,
    validation_sequences: int,
    sequence_lengths: Sequence[int],
    render_batch_size: int,
    encoder_batch_size: int,
    canvas_size: int,
    initial_translation_range: tuple[float, float],
    velocity_regime: VelocityRegime,
    device: torch.device | str,
) -> VisualAggregatorData:
    """Render disjoint official-train splits and encode every adjacent pair exactly once.

    Both supplied partitions must derive from the official MNIST training partition.  The API has
    no official-test argument, making test-image access during model selection structurally
    unnecessary.  Each split is balanced exactly over the requested sequence lengths and rendered
    in deterministic chunks so the retained tensors contain links and targets, not pixel videos.
    """

    if training_partition.official_partition != "train" or (
        validation_partition.official_partition != "train"
    ):
        raise ValueError("visual aggregator fitting requires the official training partition")
    training_indices = set(training_partition.base_indices.tolist())
    validation_indices = set(validation_partition.base_indices.tolist())
    if training_indices & validation_indices:
        raise ValueError("visual aggregator train and validation image indices must be disjoint")
    lengths = tuple(int(length) for length in sequence_lengths)
    if not lengths or len(set(lengths)) != len(lengths):
        raise ValueError("sequence_lengths must be nonempty and unique")
    if any(length <= 0 or length % 6 for length in lengths):
        raise ValueError("visual aggregator sequence lengths must be positive multiples of six")
    for name, count in (
        ("training_sequences", training_sequences),
        ("validation_sequences", validation_sequences),
    ):
        _validate_positive_int(name, count)
        if count % len(lengths):
            raise ValueError(f"{name} must split equally over sequence_lengths")
    _validate_positive_int("render_batch_size", render_batch_size)
    _validate_positive_int("encoder_batch_size", encoder_batch_size)

    batch_groups: dict[str, list[SyntheticBatch]] = {"train": [], "validation": []}
    provenance_frames: list[pd.DataFrame] = []
    split_specs = (
        ("train", training_partition, 0),
        ("validation", validation_partition, 1),
    )
    per_split_length_count = {
        "train": training_sequences // len(lengths),
        "validation": validation_sequences // len(lengths),
    }
    for split, partition, split_index in split_specs:
        count_per_length = per_split_length_count[split]
        for length_index, length in enumerate(lengths):
            for chunk_id, start in enumerate(range(0, count_per_length, render_batch_size)):
                chunk_count = min(render_batch_size, count_per_length - start)
                chunk_seed = (
                    seed * 5_000_011 + split_index * 500_009 + length_index * 50_021 + chunk_id
                )
                rendered = sample_rendered_sequences(
                    partition.images,
                    partition.labels,
                    condition="even",
                    batch_size=chunk_count,
                    num_blocks=length // 6,
                    velocity_regime="mnist_train",
                    seed=chunk_seed,
                    canvas_size=canvas_size,
                    initial_translation_range=initial_translation_range,
                    base_indices=partition.base_indices,
                    velocity_regimes={"mnist_train": velocity_regime},
                )
                estimated_links = (
                    estimate_adjacent_links(
                        encoder,
                        rendered.frames,
                        batch_size=encoder_batch_size,
                        device=device,
                    )
                    .detach()
                    .cpu()
                )
                targets = rendered.target_prefixes.to(dtype=estimated_links.dtype).cpu()
                batch_groups[split].append(
                    SyntheticBatch(
                        token_ids=rendered.token_ids.cpu(),
                        twists=se2_log(estimated_links),
                        links=estimated_links,
                        targets=targets,
                        rotation_degrees=rendered.rotation_degrees.cpu(),
                        translation_magnitudes=rendered.translation_magnitudes.cpu(),
                    )
                )
                provenance_frames.append(
                    pd.DataFrame(
                        {
                            "seed": seed,
                            "split": split,
                            "official_partition": partition.official_partition,
                            "sequence_length": length,
                            "sequence_id": range(start, start + chunk_count),
                            "chunk_id": chunk_id,
                            "chunk_seed": chunk_seed,
                            "base_index": rendered.base_indices.cpu().numpy(),
                            "digit_label": rendered.digit_labels.cpu().numpy(),
                            "condition": "even",
                            "velocity_regime": "mnist_train",
                            "link_source": "frozen_pair_encoder",
                            "training_target": "exact_relative_prefix",
                            "pose_frame": "canvas_world_relative_to_oracle_initial_pose",
                            "composition_convention": "current_link_left_multiplies_prefix",
                        }
                    )
                )
    return VisualAggregatorData(
        training_batches=tuple(batch_groups["train"]),
        validation_batches=tuple(batch_groups["validation"]),
        provenance=pd.concat(provenance_frames, ignore_index=True),
    )


def tune_visual_aggregators(
    *,
    training_batches: Sequence[SyntheticBatch],
    validation_batches: Sequence[SyntheticBatch],
    candidate_configs: Sequence[TrainingConfig],
    seed: int,
    device: torch.device | str,
    dtype: torch.dtype | str,
) -> VisualAggregatorSelection:
    """Validation-select the three learned pose integrators on frozen estimated links."""

    candidates = tuple(candidate_configs)
    if not candidates:
        raise ValueError("candidate_configs must be nonempty")
    if not training_batches or not validation_batches:
        raise ValueError("training_batches and validation_batches must be nonempty")
    models: dict[str, nn.Module] = {}
    selected_configs: dict[str, TrainingConfig] = {}
    metadata_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    for model_index, model_name in enumerate(LEARNED_METHODS):
        candidate_results = []
        for candidate_index, config in enumerate(candidates):
            model_seed = (
                seed * 7_000_027
                + model_index * 70_001
                + config.hidden_size * 101
                + config.num_layers
            ) % (2**63 - 1)
            minibatch_seed = (seed * 7_000_027 + model_index * 70_001 + 777) % (2**63 - 1)
            _seed_module_initialization(model_seed)
            model = _make_visual_aggregator(model_name, config)
            fitted = train_model(
                model,
                training_batches,
                validation_batches,
                config,
                seed=minibatch_seed,
                device=device,
                dtype=dtype,
            )
            candidate_results.append(fitted)
            common = {
                "seed": seed,
                "model": model_name,
                "candidate_index": candidate_index,
                **asdict(config),
                "parameter_count": trainable_parameter_count(model),
                "device": str(device),
                "dtype": str(dtype).removeprefix("torch."),
                "model_initialization_seed": model_seed,
                "minibatch_seed": minibatch_seed,
                "selection_metric": "validation_loss",
                "link_source": "frozen_pair_encoder",
                "training_target": "exact_relative_prefix",
                "pose_frame": "canvas_world_relative_to_oracle_initial_pose",
                "composition_convention": "current_link_left_multiplies_prefix",
            }
            metadata_rows.append(
                {
                    **common,
                    "initial_train_loss": fitted.initial_train_loss,
                    "initial_validation_loss": fitted.initial_validation_loss,
                    "best_validation_loss": fitted.best_validation_loss,
                    "restored_train_loss": fitted.restored_train_loss,
                    "restored_validation_loss": fitted.restored_validation_loss,
                    "best_epoch": fitted.best_epoch,
                    "epochs_trained": fitted.epochs_trained,
                    "stopped_early": fitted.stopped_early,
                }
            )
            history_rows.extend({**common, **epoch_values} for epoch_values in fitted.history)
        selected_index = min(
            range(len(candidate_results)),
            key=lambda index: candidate_results[index].best_validation_loss,
        )
        for row in metadata_rows:
            if row["model"] == model_name:
                row["selected"] = row["candidate_index"] == selected_index
        for row in history_rows:
            if row["model"] == model_name:
                row["selected"] = row["candidate_index"] == selected_index
        selected_result = candidate_results[selected_index]
        selected_result.model.eval()
        models[model_name] = selected_result.model
        selected_configs[model_name] = candidates[selected_index]
    return VisualAggregatorSelection(
        models=models,
        selected_configs=selected_configs,
        metadata=pd.DataFrame(metadata_rows),
        history=pd.DataFrame(history_rows),
    )


def _make_visual_aggregator(model_name: str, config: TrainingConfig) -> nn.Module:
    if model_name == "gru":
        return GRUPoseIntegrator(config.hidden_size, num_layers=config.num_layers)
    if config.num_layers != 1:
        raise ValueError(f"num_layers must be one for visual aggregator {model_name}")
    if model_name == "independent_flow_gru":
        return IndependentFlowGRU(config.hidden_size)
    if model_name == "learned_pose_composer":
        return LearnedPoseComposer(config.hidden_size)
    raise ValueError(f"unknown visual aggregator: {model_name}")


def _seed_module_initialization(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    mps_module = getattr(torch, "mps", None)
    if mps_module is not None and hasattr(mps_module, "manual_seed"):
        mps_module.manual_seed(seed)


def evaluate_vision_sequences(
    sequences: RenderedSequenceBatch,
    *,
    encoder: nn.Module | None = None,
    learned_aggregators: Mapping[str, nn.Module] | None = None,
    batch_size: int = 128,
    device: torch.device | str | None = None,
    foreground_threshold: float = 0.5,
    include_oracle: bool = True,
) -> pd.DataFrame:
    """Evaluate oracle-link and, when an encoder is supplied, learned-link trajectories.

    Each row describes one ``(sequence, link tier, aggregation method)`` observation.  Primary pose
    errors compare absolute canvas poses after composing each predicted prefix with the sequence's
    initial pose.  The five analytic methods always receive the exact same link tensor object
    within a tier.  Oracle links remain on their native device and dtype (normally CPU float64),
    while learned links use the encoder device.  This permits a combined MPS run without weakening
    the numerical oracle.  Adjacent frames are encoded before any aggregator runs and never
    re-encoded per method.
    """

    _validate_positive_int("batch_size", batch_size)
    if not 0.0 <= foreground_threshold <= 1.0:
        raise ValueError("foreground_threshold must lie in [0, 1]")
    learned_aggregators = dict(learned_aggregators or {})
    collisions = set(learned_aggregators).intersection(STANDARD_AGGREGATORS)
    if collisions:
        raise ValueError(f"learned aggregator names collide with standard methods: {collisions}")
    if any(not name for name in learned_aggregators):
        raise ValueError("learned aggregator names must be non-empty")
    if learned_aggregators and encoder is None:
        raise ValueError("learned aggregators require a learned-link encoder")
    if not include_oracle and encoder is None:
        raise ValueError("evaluation needs include_oracle=True or a learned-link encoder")

    if device is not None:
        encoder_device = torch.device(device)
    elif encoder is not None:
        encoder_device = _module_device(encoder)
    else:
        encoder_device = sequences.frames.device

    tier_links: list[tuple[str, torch.Tensor]] = []
    if include_oracle:
        tier_links.append(("oracle_link", sequences.links))
    if encoder is not None:
        encoder.to(encoder_device)
        estimated_links = estimate_adjacent_links(
            encoder,
            sequences.frames,
            batch_size=batch_size,
            device=encoder_device,
        )
        tier_links.append(("learned_link", estimated_links))

    model_modes = {name: model.training for name, model in learned_aggregators.items()}
    for model in learned_aggregators.values():
        model.eval()

    records: list[dict[str, int | float | str]] = []
    try:
        with torch.no_grad():
            for start in range(0, sequences.num_sequences, batch_size):
                stop = min(start + batch_size, sequences.num_sequences)
                for link_tier, all_links in tier_links:
                    # This one view is shared by every analytic aggregator in this tier/chunk.
                    shared_links = all_links[start:stop]
                    predictions = {
                        name: aggregate(shared_links)
                        for name, aggregate in STANDARD_AGGREGATORS.items()
                    }
                    if link_tier == "learned_link":
                        for name, model in learned_aggregators.items():
                            model_device = _module_device(model)
                            model_dtype = _module_dtype(model, fallback=shared_links.dtype)
                            model_links = shared_links.to(device=model_device, dtype=model_dtype)
                            predictions[name] = model(model_links)

                    # The ordered product is the conditional reference for this exact tensor of
                    # links.  Comparing each aggregator with that reference isolates aggregation
                    # error from link-estimation error.  These diagnostics are not additive:
                    # aggregation bias can reinforce or cancel encoder bias in the total error.
                    reference_prefixes = predictions["lie_scan"]
                    reference_initial_poses = sequences.initial_poses[start:stop].to(
                        device=reference_prefixes.device,
                        dtype=reference_prefixes.dtype,
                    )
                    reference_absolute_poses = compose(
                        reference_prefixes,
                        reference_initial_poses[:, None, :],
                    )
                    reference_targets = sequences.absolute_target_poses[start:stop].to(
                        device=reference_prefixes.device,
                        dtype=reference_prefixes.dtype,
                    )
                    link_propagation_metrics = per_sequence_pose_metrics(
                        reference_absolute_poses,
                        reference_targets,
                    )

                    for method, predicted_prefixes in predictions.items():
                        expected_shape = (stop - start, sequences.sequence_length, 4)
                        if predicted_prefixes.shape != expected_shape:
                            raise ValueError(
                                f"aggregator {method!r} returned "
                                f"{tuple(predicted_prefixes.shape)}; "
                                f"expected {expected_shape}"
                            )
                        initial_poses = sequences.initial_poses[start:stop].to(
                            device=predicted_prefixes.device,
                            dtype=predicted_prefixes.dtype,
                        )
                        predicted_absolute_poses = compose(
                            predicted_prefixes,
                            initial_poses[:, None, :],
                        )
                        target_absolute_poses = sequences.absolute_target_poses[start:stop].to(
                            device=predicted_prefixes.device,
                            dtype=predicted_prefixes.dtype,
                        )
                        pose_metrics = per_sequence_pose_metrics(
                            predicted_absolute_poses,
                            target_absolute_poses,
                        )
                        aggregation_reference = reference_absolute_poses.to(
                            device=predicted_prefixes.device,
                            dtype=predicted_prefixes.dtype,
                        )
                        aggregation_metrics = per_sequence_pose_metrics(
                            predicted_absolute_poses,
                            aggregation_reference,
                        )
                        source_images = sequences.source_images[start:stop].to(
                            device=predicted_prefixes.device
                        )
                        predicted_frames = render_pose_sequence(
                            source_images,
                            predicted_absolute_poses,
                        )
                        target_frames = sequences.frames[start:stop, 1:].to(
                            device=predicted_frames.device,
                            dtype=predicted_frames.dtype,
                        )
                        image_metrics = per_sequence_image_metrics(
                            predicted_frames,
                            target_frames,
                            threshold=foreground_threshold,
                        )
                        _append_metric_records(
                            records,
                            sequences=sequences,
                            start=start,
                            stop=stop,
                            link_tier=link_tier,
                            method=method,
                            prediction_device=str(predicted_prefixes.device),
                            prediction_dtype=str(predicted_prefixes.dtype).removeprefix("torch."),
                            metrics={
                                **pose_metrics,
                                **image_metrics,
                                **{
                                    f"aggregation_{name}": values
                                    for name, values in aggregation_metrics.items()
                                },
                                **{
                                    f"link_propagation_{name}": values
                                    for name, values in link_propagation_metrics.items()
                                },
                            },
                        )
    finally:
        for name, model in learned_aggregators.items():
            model.train(model_modes[name])

    return pd.DataFrame.from_records(records, columns=RESULT_COLUMNS)


def tag_evaluation_records(
    records: pd.DataFrame,
    *,
    encoder_seed: int,
    evaluation_condition: str,
    sample_seed: int,
) -> pd.DataFrame:
    """Attach experiment-level identifiers without conflating two distinct seeds.

    :class:`RenderedSequenceBatch` stores the seed that generated a particular schedule.  The
    outer experiment seed instead identifies the independently trained encoder and is the cluster
    used for statistical summaries.  Keeping both columns prevents accidental pseudo-replication.
    """

    if "seed" not in records:
        raise ValueError("evaluation records must contain the rendered-sequence seed")
    tagged = records.copy()
    tagged["seed"] = encoder_seed
    tagged.insert(min(3, len(tagged.columns)), "evaluation_condition", evaluation_condition)
    tagged.insert(min(4, len(tagged.columns)), "sample_seed", sample_seed)
    return tagged


def _extract_mnist_tensors(dataset: Any) -> tuple[torch.Tensor, torch.Tensor]:
    try:
        images = torch.as_tensor(dataset.data)
        labels = torch.as_tensor(dataset.targets, dtype=torch.int64)
    except AttributeError as error:
        raise TypeError("MNIST datasets must expose data and targets tensors") from error
    if images.ndim == 3:
        images = images.unsqueeze(1)
    if images.ndim != 4 or images.shape[0] != labels.numel():
        raise ValueError("MNIST data must have shape (examples, H, W) or (examples, C, H, W)")
    if images.is_floating_point():
        images = images.to(torch.float32)
        if images.numel() and float(images.max()) > 1.0:
            images = images / 255.0
    else:
        images = images.to(torch.float32) / 255.0
    return images.contiguous(), labels.reshape(-1).contiguous()


def _validate_image_tensor(name: str, images: torch.Tensor) -> torch.Tensor:
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        raise ValueError(f"{name} must have shape (examples, channels, H, W)")
    if images.shape[0] == 0 or images.shape[1] == 0 or min(images.shape[-2:]) == 0:
        raise ValueError(f"{name} must have non-empty dimensions")
    if not images.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype")
    return images


def _validate_labels(
    labels: torch.Tensor,
    expected_size: int,
    *,
    name: str = "digit_labels",
) -> torch.Tensor:
    if not isinstance(labels, torch.Tensor) or labels.shape != (expected_size,):
        raise ValueError(f"{name} must have shape ({expected_size},)")
    return labels


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_positive_scale(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")


def _validate_interval(name: str, interval: tuple[float, float]) -> None:
    if len(interval) != 2:
        raise ValueError(f"{name} must contain two bounds")
    lower, upper = interval
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise ValueError(f"{name} must be finite and increasing, got {interval!r}")


def _cpu_uniform(
    shape: tuple[int, ...],
    interval: tuple[float, float],
    *,
    dtype: torch.dtype,
    generator: torch.Generator,
) -> torch.Tensor:
    lower, upper = interval
    return lower + (upper - lower) * torch.rand(shape, dtype=dtype, generator=generator)


def _make_motion_generator(device: torch.device, seed: int) -> torch.Generator:
    # torch.Generator supports CPU and CUDA.  MPS pair sampling is performed on CPU below.
    generator_device = device if device.type == "cuda" else torch.device("cpu")
    return torch.Generator(device=generator_device).manual_seed(seed)


def _sample_pair_batches(
    images: torch.Tensor,
    *,
    num_pairs: int,
    batch_size: int,
    index_generator: torch.Generator,
    motion_generator: torch.Generator,
    device: torch.device,
    pair_options: Mapping[str, Any],
) -> tuple[FramePairBatch, ...]:
    return tuple(
        _iter_pair_batches(
            images,
            num_pairs=num_pairs,
            batch_size=batch_size,
            index_generator=index_generator,
            motion_generator=motion_generator,
            device=device,
            pair_options=pair_options,
        )
    )


def _iter_pair_batches(
    images: torch.Tensor,
    *,
    num_pairs: int,
    batch_size: int,
    index_generator: torch.Generator,
    motion_generator: torch.Generator,
    device: torch.device,
    pair_options: Mapping[str, Any],
):
    remaining = num_pairs
    while remaining:
        current_batch_size = min(batch_size, remaining)
        indices = torch.randint(
            images.shape[0],
            (current_batch_size,),
            generator=index_generator,
        )
        selected_images = _index_first_dimension(images, indices)
        # MPS random operators do not accept a CPU generator.  Sampling and rendering on CPU keeps
        # seeded behavior consistent there; CUDA and CPU use their native device generators.
        sampling_device = torch.device("cpu") if device.type == "mps" else device
        pairs = sample_frame_pairs(
            selected_images.to(sampling_device),
            generator=motion_generator,
            **pair_options,
        )
        if sampling_device != device:
            pairs = _move_frame_pair_batch(pairs, device)
        yield pairs
        remaining -= current_batch_size


def _move_frame_pair_batch(batch: FramePairBatch, device: torch.device) -> FramePairBatch:
    return FramePairBatch(
        previous_frames=batch.previous_frames.to(device),
        next_frames=batch.next_frames.to(device),
        target_links=batch.target_links.to(device),
        initial_poses=batch.initial_poses.to(device),
        next_poses=batch.next_poses.to(device),
        is_rotation=batch.is_rotation.to(device),
    )


def _index_first_dimension(tensor: torch.Tensor, cpu_indices: torch.Tensor) -> torch.Tensor:
    return tensor.index_select(0, cpu_indices.to(tensor.device))


def _module_device(module: nn.Module) -> torch.device:
    parameter = next(module.parameters(), None)
    if parameter is not None:
        return parameter.device
    buffer = next(module.buffers(), None)
    if buffer is not None:
        return buffer.device
    return torch.device("cpu")


def _module_dtype(module: nn.Module, *, fallback: torch.dtype) -> torch.dtype:
    for tensor in (*module.parameters(), *module.buffers()):
        if tensor.is_floating_point():
            return tensor.dtype
    return fallback


def _append_metric_records(
    records: list[dict[str, int | float | str]],
    *,
    sequences: RenderedSequenceBatch,
    start: int,
    stop: int,
    link_tier: str,
    method: str,
    prediction_device: str,
    prediction_dtype: str,
    metrics: Mapping[str, torch.Tensor],
) -> None:
    metric_values = {name: values.detach().cpu().tolist() for name, values in metrics.items()}
    labels = sequences.digit_labels[start:stop].detach().cpu().tolist()
    base_indices = sequences.base_indices[start:stop].detach().cpu().tolist()
    for offset, sequence_index in enumerate(range(start, stop)):
        record: dict[str, int | float | str] = {
            "sequence_id": sequence_index,
            "base_index": int(base_indices[offset]),
            "digit_label": int(labels[offset]),
            "condition": sequences.condition,
            "velocity_regime": sequences.velocity_regime,
            "seed": sequences.seed,
            "sequence_length": sequences.sequence_length,
            "link_tier": link_tier,
            "method": method,
            "device": prediction_device,
            "pose_dtype": prediction_dtype,
            "pose_frame": "absolute_canvas",
        }
        record.update(
            {
                name: float(metric_values[name][offset])
                for name in (
                    *POSE_METRIC_COLUMNS,
                    *IMAGE_METRIC_COLUMNS,
                    *DECOMPOSITION_METRIC_COLUMNS,
                )
            }
        )
        records.append(record)


def _append_covariance_records(
    records: list[dict[str, int | float | str]],
    *,
    sequences: RenderedSequenceBatch,
    link_tier: str,
    prediction_device: str,
    prediction_dtype: str,
    metrics: Mapping[str, torch.Tensor],
) -> None:
    metric_values = {name: values.detach().cpu().tolist() for name, values in metrics.items()}
    labels = sequences.digit_labels.detach().cpu().tolist()
    base_indices = sequences.base_indices.detach().cpu().tolist()
    for sequence_index in range(sequences.num_sequences):
        record: dict[str, int | float | str] = {
            "sequence_id": sequence_index,
            "base_index": int(base_indices[sequence_index]),
            "digit_label": int(labels[sequence_index]),
            "condition": sequences.condition,
            "velocity_regime": sequences.velocity_regime,
            "seed": sequences.seed,
            "sequence_length": sequences.sequence_length,
            "link_tier": link_tier,
            "device": prediction_device,
            "pose_dtype": prediction_dtype,
            "pose_frame": "relative_dynamic_frame",
            "raster_comparison": "single_rewarp_vs_direct_source_render",
        }
        record.update(
            {
                name: float(metric_values[name][sequence_index])
                for name in (
                    *COVARIANCE_POSE_METRIC_COLUMNS,
                    *COVARIANCE_RASTER_METRIC_COLUMNS,
                )
            }
        )
        records.append(record)
