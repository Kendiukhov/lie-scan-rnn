"""Deterministic training and evaluation for the synthetic ``SE(2)`` study.

The functions in this module deliberately return in-memory objects.  Writing checkpoints, tables,
and provenance records is the responsibility of a command-line or orchestration layer, which
keeps the scientific core straightforward to test and reuse.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from itertools import chain
from typing import Any, Literal

import pandas as pd
import torch
from torch import nn

from lie_scan.metrics import normalized_equivariance_residual, per_sequence_pose_metrics
from lie_scan.models import (
    GRUPoseIntegrator,
    IndependentFlowGRU,
    LearnedPoseComposer,
    pose_regression_loss,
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
    VELOCITY_REGIMES,
    Primitive,
    SyntheticBatch,
    VelocityRegime,
    homogeneous_matrix_prefix_targets,
    sample_control_batch,
    sample_repeated_word_batch,
)

ANALYTIC_METHODS: tuple[str, ...] = (
    "lie_scan",
    "serial",
    "factorized",
    "lie_additive",
    "bch2",
)
LEARNED_METHODS: tuple[str, ...] = (
    "gru",
    "independent_flow_gru",
    "learned_pose_composer",
)
EVALUATION_CONDITIONS: tuple[str, ...] = (
    "even",
    "odd",
    "interpolation",
    "extrapolation",
    "joint",
    "commutator",
    "rotation-control",
    "translation-control",
)
_PERMUTATION_CONDITIONS = frozenset(EVALUATION_CONDITIONS[:5])
_CONTROL_CONDITIONS = frozenset(EVALUATION_CONDITIONS[5:])

_MODEL_ALIASES = {
    "gru": "gru",
    "GRUPoseIntegrator": "gru",
    "independent_flow": "independent_flow_gru",
    "independent_flow_gru": "independent_flow_gru",
    "IndependentFlowGRU": "independent_flow_gru",
    "learned_composer": "learned_pose_composer",
    "learned_pose_composer": "learned_pose_composer",
    "LearnedPoseComposer": "learned_pose_composer",
}


@dataclass(frozen=True)
class TrainingConfig:
    """One validation-selected learned-baseline configuration."""

    hidden_size: int = 64
    learning_rate: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 120
    patience: int = 12
    weight_decay: float = 0.0
    min_delta: float = 0.0
    gradient_clip_norm: float | None = 1.0
    num_layers: int = 1
    translation_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if self.batch_size < 1 or self.max_epochs < 1 or self.patience < 1:
            raise ValueError("batch_size, max_epochs, and patience must be positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("min_delta must be finite and nonnegative")
        if self.gradient_clip_norm is not None and (
            not math.isfinite(self.gradient_clip_norm) or self.gradient_clip_norm <= 0
        ):
            raise ValueError("gradient_clip_norm must be finite and positive when provided")
        if self.num_layers < 1:
            raise ValueError("num_layers must be positive")
        if not math.isfinite(self.translation_scale) or self.translation_scale <= 0:
            raise ValueError("translation_scale must be finite and positive")


@dataclass
class ModelTrainingResult:
    """A fitted model and validation-only early-stopping diagnostics."""

    model: nn.Module
    history: list[dict[str, int | float | bool]]
    initial_train_loss: float
    initial_validation_loss: float
    best_validation_loss: float
    restored_train_loss: float
    restored_validation_loss: float
    best_epoch: int
    epochs_trained: int
    stopped_early: bool


@dataclass
class SyntheticExperimentResult:
    """All in-memory outputs from :func:`run_synthetic_experiment`."""

    records: pd.DataFrame
    training_metadata: pd.DataFrame
    history: pd.DataFrame
    models: dict[tuple[int, str], nn.Module]
    selected_configs: dict[tuple[int, str], TrainingConfig]


def candidate_grid(
    hidden_sizes: Sequence[int],
    learning_rates: Sequence[float],
    **shared_values: Any,
) -> tuple[TrainingConfig, ...]:
    """Build the Cartesian candidate grid used by the pre-specified pilot configuration."""

    if not hidden_sizes or not learning_rates:
        raise ValueError("hidden_sizes and learning_rates must both be nonempty")
    return tuple(
        TrainingConfig(
            hidden_size=hidden_size,
            learning_rate=learning_rate,
            **shared_values,
        )
        for hidden_size in hidden_sizes
        for learning_rate in learning_rates
    )


def resolve_device(requested: str | torch.device = "auto") -> torch.device:
    """Resolve ``auto`` as CUDA, then Apple MPS, then CPU, and validate explicit devices."""

    if isinstance(requested, str) and requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if device.type == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise RuntimeError("MPS was requested but is not available")
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"unsupported training device: {device}")
    return device


def resolve_dtype(requested: str | torch.dtype, *, device: torch.device) -> torch.dtype:
    """Resolve a floating dtype supported by the learned recurrent baselines."""

    aliases = {
        "float32": torch.float32,
        "torch.float32": torch.float32,
        "float64": torch.float64,
        "torch.float64": torch.float64,
    }
    if isinstance(requested, str):
        try:
            dtype = aliases[requested]
        except KeyError as error:
            choices = ", ".join(sorted(aliases))
            raise ValueError(f"unknown dtype {requested!r}; choose from {choices}") from error
    else:
        dtype = requested
    if dtype not in {torch.float32, torch.float64}:
        raise ValueError("synthetic learned baselines support only float32 and float64")
    if device.type == "mps" and dtype == torch.float64:
        raise ValueError("MPS does not support float64; request float32 instead")
    return dtype


def train_model(
    model: nn.Module,
    training_batches: SyntheticBatch | Sequence[SyntheticBatch],
    validation_batches: SyntheticBatch | Sequence[SyntheticBatch],
    config: TrainingConfig,
    *,
    seed: int,
    device: str | torch.device = "auto",
    dtype: str | torch.dtype = torch.float32,
    deterministic_algorithms: bool = True,
    deterministic_warn_only: bool = True,
) -> ModelTrainingResult:
    """Fit one model with deterministic minibatches and validation-only early stopping.

    Epoch zero records the untrained model.  The returned model is restored to the state with the
    lowest validation mean, including the possibility that training never improves over epoch
    zero.  No test batch is accepted by this API, making test-based selection structurally
    impossible.
    """

    with _deterministic_algorithm_mode(
        enabled=deterministic_algorithms,
        warn_only=deterministic_warn_only,
    ):
        return _train_model_impl(
            model,
            training_batches,
            validation_batches,
            config,
            seed=seed,
            device=device,
            dtype=dtype,
        )


def _train_model_impl(
    model: nn.Module,
    training_batches: SyntheticBatch | Sequence[SyntheticBatch],
    validation_batches: SyntheticBatch | Sequence[SyntheticBatch],
    config: TrainingConfig,
    *,
    seed: int,
    device: str | torch.device,
    dtype: str | torch.dtype,
) -> ModelTrainingResult:
    """Implementation isolated so deterministic-mode global state is always restored."""

    resolved_device = resolve_device(device)
    resolved_dtype = resolve_dtype(dtype, device=resolved_device)
    training = _normalize_batches(training_batches, name="training_batches")
    validation = _normalize_batches(validation_batches, name="validation_batches")
    model.to(device=resolved_device, dtype=resolved_dtype)

    initial_train_loss = _mean_dataset_loss(
        model,
        training,
        batch_size=config.batch_size,
        device=resolved_device,
        dtype=resolved_dtype,
        translation_scale=config.translation_scale,
    )
    initial_validation_loss = _mean_dataset_loss(
        model,
        validation,
        batch_size=config.batch_size,
        device=resolved_device,
        dtype=resolved_dtype,
        translation_scale=config.translation_scale,
    )
    best_validation_loss = initial_validation_loss
    best_epoch = 0
    best_state = _cpu_state_dict(model)
    history: list[dict[str, int | float | bool]] = [
        {
            "epoch": 0,
            "train_loss": initial_train_loss,
            "validation_loss": initial_validation_loss,
            "is_best": True,
        }
    ]

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    minibatch_generator = torch.Generator(device="cpu")
    minibatch_generator.manual_seed(_bounded_seed(seed))
    epochs_without_improvement = 0
    early_stopping_reference = initial_validation_loss

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        weighted_training_loss = 0.0
        training_sequence_count = 0
        for batch, indices in _shuffled_minibatches(
            training,
            batch_size=config.batch_size,
            generator=minibatch_generator,
        ):
            links = batch.links[indices].to(device=resolved_device, dtype=resolved_dtype)
            targets = batch.targets[indices].to(device=resolved_device, dtype=resolved_dtype)
            optimizer.zero_grad(set_to_none=True)
            loss = pose_regression_loss(
                model(links),
                targets,
                translation_scale=config.translation_scale,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            if config.gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config.gradient_clip_norm,
                    error_if_nonfinite=True,
                )
            optimizer.step()
            current_batch_size = int(indices.numel())
            weighted_training_loss += float(loss.detach().cpu()) * current_batch_size
            training_sequence_count += current_batch_size

        validation_loss = _mean_dataset_loss(
            model,
            validation,
            batch_size=config.batch_size,
            device=resolved_device,
            dtype=resolved_dtype,
            translation_scale=config.translation_scale,
        )
        train_loss = weighted_training_loss / training_sequence_count
        # Always retain the absolute minimum.  ``min_delta`` governs patience only; using it for
        # checkpointing could restore a worse state than one actually observed.
        is_new_best = validation_loss < best_validation_loss
        meaningful_improvement = validation_loss < early_stopping_reference - config.min_delta
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "is_best": is_new_best,
            }
        )
        if is_new_best:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = _cpu_state_dict(model)
        if meaningful_improvement:
            early_stopping_reference = validation_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    # Restoration is done before reporting final losses, so callers can audit the returned state.
    model.load_state_dict(best_state)
    restored_train_loss = _mean_dataset_loss(
        model,
        training,
        batch_size=config.batch_size,
        device=resolved_device,
        dtype=resolved_dtype,
        translation_scale=config.translation_scale,
    )
    restored_validation_loss = _mean_dataset_loss(
        model,
        validation,
        batch_size=config.batch_size,
        device=resolved_device,
        dtype=resolved_dtype,
        translation_scale=config.translation_scale,
    )
    return ModelTrainingResult(
        model=model,
        history=history,
        initial_train_loss=initial_train_loss,
        initial_validation_loss=initial_validation_loss,
        best_validation_loss=best_validation_loss,
        restored_train_loss=restored_train_loss,
        restored_validation_loss=restored_validation_loss,
        best_epoch=best_epoch,
        epochs_trained=len(history) - 1,
        stopped_early=len(history) - 1 < config.max_epochs,
    )


def run_synthetic_experiment(
    *,
    candidate_configs: Sequence[TrainingConfig] | Mapping[str, Sequence[TrainingConfig]],
    seeds: Sequence[int] = (11, 23, 47),
    train_sequences: int = 50_000,
    validation_sequences: int = 5_000,
    test_sequences: int = 5_000,
    train_num_words: Sequence[int] = (1, 2),
    evaluation_num_words: Sequence[int] = (1, 2, 4, 8, 16),
    evaluation_sequence_lengths: Sequence[int] | None = None,
    device: str | torch.device = "auto",
    dtype: str | torch.dtype = torch.float32,
    evaluation_batch_size: int = 512,
    training_magnitude_jitter_fraction: float = 0.05,
    velocity_regimes: Mapping[str, VelocityRegime] | None = None,
    deterministic_algorithms: bool = True,
    deterministic_warn_only: bool = True,
) -> SyntheticExperimentResult:
    """Tune learned baselines, then evaluate every method on held-out synthetic conditions.

    ``train_sequences`` and ``validation_sequences`` are totals split as evenly as possible over
    ``train_num_words``.  ``test_sequences`` is the number of independent examples for *each*
    condition, length, and seed.  The legacy ``evaluation_num_words`` mode repeats the requested
    number of blocks for every family.  When ``evaluation_sequence_lengths`` is provided, it takes
    precedence and specifies actual horizons: permutation families run at lengths divisible by six
    and four-step control families run at lengths divisible by four.  Thus a requested length six
    is correctly omitted for controls rather than compared at a mismatched horizon.  Sampling uses
    replacement, as frozen in the study protocol.  ``training_magnitude_jitter_fraction``
    multiplies each independently sampled train/validation word magnitude by
    ``Uniform(1-fraction, 1+fraction)``.  This explicitly recorded amendment makes exact
    train/validation duplicates negligibly likely while retaining the nominal bands.  Final test
    regimes remain exact and unjittered.
    """

    resolved_device = resolve_device(device)
    resolved_dtype = resolve_dtype(dtype, device=resolved_device)
    normalized_seeds = _validate_positive_int_sequence(seeds, name="seeds", allow_zero=True)
    training_lengths = _validate_positive_int_sequence(train_num_words, name="train_num_words")
    evaluation_schedule = _build_evaluation_schedule(
        evaluation_num_words=evaluation_num_words,
        evaluation_sequence_lengths=evaluation_sequence_lengths,
    )
    if train_sequences < 1 or validation_sequences < 1 or test_sequences < 1:
        raise ValueError(
            "train_sequences, validation_sequences, and test_sequences must be positive"
        )
    if evaluation_batch_size < 1:
        raise ValueError("evaluation_batch_size must be positive")
    if (
        not math.isfinite(training_magnitude_jitter_fraction)
        or training_magnitude_jitter_fraction < 0
        or training_magnitude_jitter_fraction >= 1
    ):
        raise ValueError("training_magnitude_jitter_fraction must be finite and in [0, 1)")
    configurations = _normalize_candidate_configs(candidate_configs)
    resolved_velocity_regimes = _normalize_velocity_regimes(velocity_regimes)

    selected_models: dict[tuple[int, str], nn.Module] = {}
    selected_configs: dict[tuple[int, str], TrainingConfig] = {}
    metadata_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    support_fingerprints: dict[
        int,
        tuple[set[tuple[int, bytes]], set[tuple[int, bytes]]],
    ] = {}

    # This entire phase completes before any test condition is sampled.  Selection code therefore
    # has no test observations available, beyond merely documenting that it uses validation loss.
    for seed in normalized_seeds:
        training_batches = _sample_even_datasets(
            train_sequences,
            training_lengths,
            seed=_derive_seed(seed, 10_000),
            magnitude_jitter_fraction=training_magnitude_jitter_fraction,
            velocity_regime=resolved_velocity_regimes["train"],
        )
        validation_batches = _sample_even_datasets(
            validation_sequences,
            training_lengths,
            seed=_derive_seed(seed, 20_000),
            magnitude_jitter_fraction=training_magnitude_jitter_fraction,
            velocity_regime=resolved_velocity_regimes["train"],
        )
        training_fingerprints = _batch_fingerprints(training_batches)
        validation_fingerprints = _batch_fingerprints(validation_batches)
        support_fingerprints[seed] = (training_fingerprints, validation_fingerprints)
        data_metadata = {
            "sampling_with_replacement": True,
            "training_magnitude_jitter_fraction": training_magnitude_jitter_fraction,
            "support_overlap_policy": _support_overlap_policy(training_magnitude_jitter_fraction),
            "training_unique_sequences": len(training_fingerprints),
            "validation_unique_sequences": len(validation_fingerprints),
            "train_validation_unique_overlap": len(training_fingerprints & validation_fingerprints),
        }
        for model_index, model_name in enumerate(LEARNED_METHODS):
            selected_model, selected_config, model_metadata, model_history = _tune_model(
                model_name,
                configurations[model_name],
                training_batches,
                validation_batches,
                seed=_derive_seed(seed, 30_000 + 1_000 * model_index),
                device=resolved_device,
                dtype=resolved_dtype,
                deterministic_algorithms=deterministic_algorithms,
                deterministic_warn_only=deterministic_warn_only,
            )
            selected_models[(seed, model_name)] = selected_model
            selected_configs[(seed, model_name)] = selected_config
            metadata_rows.extend({"seed": seed, **data_metadata, **row} for row in model_metadata)
            history_rows.extend({"seed": seed, **row} for row in model_history)

    record_frames: list[pd.DataFrame] = []
    for seed in normalized_seeds:
        learned_models = {
            model_name: selected_models[(seed, model_name)] for model_name in LEARNED_METHODS
        }
        for schedule_index, (condition, num_blocks) in enumerate(evaluation_schedule):
            sample_seed = _derive_seed(seed, 100_000 + schedule_index)
            batch, condition_metadata = _sample_evaluation_batch(
                condition,
                test_sequences=test_sequences,
                num_words=num_blocks,
                seed=sample_seed,
                velocity_regimes=resolved_velocity_regimes,
            )
            training_fingerprints, validation_fingerprints = support_fingerprints[seed]
            record_frames.extend(
                _evaluate_batch(
                    batch,
                    learned_models=learned_models,
                    seed=seed,
                    sample_seed=sample_seed,
                    condition=condition,
                    num_blocks=num_blocks,
                    condition_metadata=condition_metadata,
                    training_fingerprints=training_fingerprints,
                    validation_fingerprints=validation_fingerprints,
                    training_magnitude_jitter_fraction=training_magnitude_jitter_fraction,
                    device=resolved_device,
                    dtype=resolved_dtype,
                    batch_size=evaluation_batch_size,
                )
            )

    records = pd.concat(record_frames, ignore_index=True)
    training_metadata = pd.DataFrame(metadata_rows)
    history = pd.DataFrame(history_rows)
    return SyntheticExperimentResult(
        records=records,
        training_metadata=training_metadata,
        history=history,
        models=selected_models,
        selected_configs=selected_configs,
    )


def _tune_model(
    model_name: str,
    configurations: Sequence[TrainingConfig],
    training_batches: Sequence[SyntheticBatch],
    validation_batches: Sequence[SyntheticBatch],
    *,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    deterministic_algorithms: bool,
    deterministic_warn_only: bool,
) -> tuple[nn.Module, TrainingConfig, list[dict[str, Any]], list[dict[str, Any]]]:
    candidate_results: list[ModelTrainingResult] = []
    metadata: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []

    for candidate_index, config in enumerate(configurations):
        # Architecture-derived seeds are stable under grid reordering.  Candidates that differ
        # only in optimization settings share initialization and minibatch order.
        model_seed = _architecture_seed(seed, model_name, config)
        minibatch_seed = _derive_seed(seed, 777)
        _seed_torch(model_seed)
        model = _make_model(model_name, config)
        training_result = train_model(
            model,
            training_batches,
            validation_batches,
            config,
            seed=minibatch_seed,
            device=device,
            dtype=dtype,
            deterministic_algorithms=deterministic_algorithms,
            deterministic_warn_only=deterministic_warn_only,
        )
        candidate_results.append(training_result)
        common = {
            "model": model_name,
            "candidate_index": candidate_index,
            **asdict(config),
            "parameter_count": trainable_parameter_count(model),
            "device": str(device),
            "dtype": _dtype_name(dtype),
            "model_initialization_seed": model_seed,
            "minibatch_seed": minibatch_seed,
            "deterministic_algorithms": deterministic_algorithms,
            "deterministic_warn_only": deterministic_warn_only,
        }
        metadata.append(
            {
                **common,
                "initial_train_loss": training_result.initial_train_loss,
                "initial_validation_loss": training_result.initial_validation_loss,
                "best_validation_loss": training_result.best_validation_loss,
                "restored_train_loss": training_result.restored_train_loss,
                "restored_validation_loss": training_result.restored_validation_loss,
                "best_epoch": training_result.best_epoch,
                "epochs_trained": training_result.epochs_trained,
                "stopped_early": training_result.stopped_early,
                "selection_metric": "validation_loss",
            }
        )
        history.extend(
            {
                **common,
                **epoch_values,
            }
            for epoch_values in training_result.history
        )

    # Python's min is stable, so exact ties select the first pre-specified candidate.
    selected_index = min(
        range(len(candidate_results)),
        key=lambda index: candidate_results[index].best_validation_loss,
    )
    for row in metadata:
        row["selected"] = row["candidate_index"] == selected_index
    for row in history:
        row["selected"] = row["candidate_index"] == selected_index
    selected_result = candidate_results[selected_index]
    selected_result.model.eval()
    return (
        selected_result.model,
        configurations[selected_index],
        metadata,
        history,
    )


def _make_model(model_name: str, config: TrainingConfig) -> nn.Module:
    if model_name == "gru":
        return GRUPoseIntegrator(config.hidden_size, num_layers=config.num_layers)
    if config.num_layers != 1:
        raise ValueError(f"num_layers is only configurable for GRUPoseIntegrator, not {model_name}")
    if model_name == "independent_flow_gru":
        return IndependentFlowGRU(config.hidden_size)
    if model_name == "learned_pose_composer":
        return LearnedPoseComposer(config.hidden_size)
    raise ValueError(f"unknown learned model: {model_name!r}")


def _build_evaluation_schedule(
    *,
    evaluation_num_words: Sequence[int],
    evaluation_sequence_lengths: Sequence[int] | None,
) -> tuple[tuple[str, int], ...]:
    if evaluation_sequence_lengths is None:
        block_counts = _validate_positive_int_sequence(
            evaluation_num_words,
            name="evaluation_num_words",
        )
        return tuple(
            (condition, num_blocks)
            for num_blocks in block_counts
            for condition in EVALUATION_CONDITIONS
        )

    horizons = _validate_positive_int_sequence(
        evaluation_sequence_lengths,
        name="evaluation_sequence_lengths",
    )
    schedule: list[tuple[str, int]] = []
    for horizon in horizons:
        for condition in EVALUATION_CONDITIONS:
            block_length = 6 if condition in _PERMUTATION_CONDITIONS else 4
            if horizon % block_length == 0:
                schedule.append((condition, horizon // block_length))
    if not schedule:
        raise ValueError("evaluation_sequence_lengths contains no horizon divisible by six or four")
    return tuple(schedule)


def _sample_even_datasets(
    total_sequences: int,
    num_words_values: Sequence[int],
    *,
    seed: int,
    magnitude_jitter_fraction: float,
    velocity_regime: VelocityRegime,
) -> list[SyntheticBatch]:
    quotient, remainder = divmod(total_sequences, len(num_words_values))
    datasets: list[SyntheticBatch] = []
    for index, num_words in enumerate(num_words_values):
        count = quotient + (index < remainder)
        if count:
            sampled = sample_repeated_word_batch(
                count,
                num_words,
                parity="even",
                velocity_regime=velocity_regime,
                seed=_derive_seed(seed, index),
            )
            datasets.append(
                _jitter_batch_magnitudes(
                    sampled,
                    fraction=magnitude_jitter_fraction,
                    seed=_derive_seed(seed, 5_000 + index),
                )
            )
    if not datasets:
        raise ValueError("at least one training length must receive a sequence")
    return datasets


def _sample_evaluation_batch(
    condition: str,
    *,
    test_sequences: int,
    num_words: int,
    seed: int,
    velocity_regimes: Mapping[str, VelocityRegime],
) -> tuple[SyntheticBatch, dict[str, str]]:
    repeated_conditions: dict[str, tuple[Literal["even", "odd"], str]] = {
        "even": ("even", "train"),
        "odd": ("odd", "train"),
        "interpolation": ("even", "interpolation"),
        "extrapolation": ("even", "extrapolation"),
        "joint": ("odd", "extrapolation"),
    }
    if condition in repeated_conditions:
        parity, velocity_regime = repeated_conditions[condition]
        sampled = sample_repeated_word_batch(
            test_sequences,
            num_words,
            parity=parity,
            velocity_regime=velocity_regimes[velocity_regime],
            seed=seed,
        )
        return (
            sampled,
            {
                "order_regime": parity,
                "velocity_regime": velocity_regime,
                "program_family": "permutation",
            },
        )

    control_names = {
        "commutator": "commutator",
        "rotation-control": "rotation",
        "translation-control": "translation",
    }
    try:
        control = control_names[condition]
    except KeyError as error:
        raise ValueError(f"unknown evaluation condition: {condition!r}") from error
    sampled = sample_control_batch(
        test_sequences,
        num_words,
        control=control,  # type: ignore[arg-type]
        velocity_regime=velocity_regimes["train"],
        seed=seed,
    )
    return (
        sampled,
        {
            "order_regime": "control",
            "velocity_regime": "train",
            "program_family": control,
        },
    )


def _evaluate_batch(
    batch: SyntheticBatch,
    *,
    learned_models: Mapping[str, nn.Module],
    seed: int,
    sample_seed: int,
    condition: str,
    num_blocks: int,
    condition_metadata: Mapping[str, str],
    training_fingerprints: set[tuple[int, bytes]],
    validation_fingerprints: set[tuple[int, bytes]],
    training_magnitude_jitter_fraction: float,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
) -> list[pd.DataFrame]:
    method_names = (*ANALYTIC_METHODS, *LEARNED_METHODS)
    parameter_counts = {
        **{method: 0 for method in ANALYTIC_METHODS},
        **{method: trainable_parameter_count(learned_models[method]) for method in LEARNED_METHODS},
    }
    metric_chunks: dict[str, dict[str, list[torch.Tensor]]] = {
        method: {} for method in method_names
    }
    for start in range(0, batch.links.shape[0], batch_size):
        stop = min(start + batch_size, batch.links.shape[0])
        links = batch.links[start:stop].to(device=device, dtype=dtype)
        targets = batch.targets[start:stop].to(device=device, dtype=dtype)
        with torch.inference_mode():
            serial_prediction = serial_prefix(links)
            predictions = {
                "lie_scan": parallel_prefix(links),
                "serial": serial_prediction,
                "factorized": factorized_prefix(links),
                "lie_additive": lie_additive_prefix(links),
                "bch2": bch2_prefix(links),
                **{method: learned_models[method](links) for method in LEARNED_METHODS},
            }
            for method, prediction in predictions.items():
                # This helper computes a generic normalized tensor residual.  Here it is a pose
                # prediction error, not an equivariance test; the output labels make that explicit.
                normalized_pose_residual = normalized_equivariance_residual(
                    prediction,
                    targets,
                )
                metrics = {
                    **per_sequence_pose_metrics(prediction, targets),
                    "path_normalized_pose_residual": normalized_pose_residual.mean(dim=-1),
                    "final_normalized_pose_residual": normalized_pose_residual[..., -1],
                    "max_normalized_pose_residual": normalized_pose_residual.amax(dim=-1),
                    "max_abs_target_error": (prediction - targets).abs().amax(dim=(-2, -1)),
                    "max_abs_serial_discrepancy": (prediction - serial_prediction)
                    .abs()
                    .amax(dim=(-2, -1)),
                }
                for metric_name, values in metrics.items():
                    metric_chunks[method].setdefault(metric_name, []).append(values.cpu())

    frames: list[pd.DataFrame] = []
    sequence_count = batch.links.shape[0]
    sequence_length = batch.links.shape[1]
    fingerprints = _sequence_fingerprints(batch)
    exact_training_overlap = [value in training_fingerprints for value in fingerprints]
    exact_validation_overlap = [value in validation_fingerprints for value in fingerprints]
    for method in method_names:
        columns: dict[str, Any] = {
            "seed": seed,
            "sample_seed": sample_seed,
            "condition": condition,
            "length_condition": f"T={sequence_length}",
            "num_blocks": num_blocks,
            "sequence_length": sequence_length,
            "sequence_id": range(sequence_count),
            "method": method,
            "method_kind": "analytic" if method in ANALYTIC_METHODS else "learned",
            "parameter_count": parameter_counts[method],
            "device": str(device),
            "dtype": _dtype_name(dtype),
            "sampling_with_replacement": True,
            "training_magnitude_jitter_fraction": training_magnitude_jitter_fraction,
            "test_magnitudes_jittered": False,
            "support_overlap_policy": _support_overlap_policy(training_magnitude_jitter_fraction),
            "exact_training_overlap": exact_training_overlap,
            "exact_validation_overlap": exact_validation_overlap,
            **condition_metadata,
            "rotation_degrees_min": batch.rotation_degrees.amin(dim=-1).numpy(),
            "rotation_degrees_max": batch.rotation_degrees.amax(dim=-1).numpy(),
            "translation_magnitude_min": batch.translation_magnitudes.amin(dim=-1).numpy(),
            "translation_magnitude_max": batch.translation_magnitudes.amax(dim=-1).numpy(),
        }
        columns.update(
            {
                metric_name: torch.cat(chunks).numpy()
                for metric_name, chunks in metric_chunks[method].items()
            }
        )
        frames.append(pd.DataFrame(columns))
    return frames


def _mean_dataset_loss(
    model: nn.Module,
    batches: Sequence[SyntheticBatch],
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    translation_scale: float,
) -> float:
    model.eval()
    weighted_loss = 0.0
    sequence_count = 0
    with torch.inference_mode():
        for batch in batches:
            for start in range(0, batch.links.shape[0], batch_size):
                stop = min(start + batch_size, batch.links.shape[0])
                links = batch.links[start:stop].to(device=device, dtype=dtype)
                targets = batch.targets[start:stop].to(device=device, dtype=dtype)
                loss = pose_regression_loss(
                    model(links),
                    targets,
                    translation_scale=translation_scale,
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite evaluation loss")
                current_batch_size = stop - start
                weighted_loss += float(loss.cpu()) * current_batch_size
                sequence_count += current_batch_size
    return weighted_loss / sequence_count


def _shuffled_minibatches(
    batches: Sequence[SyntheticBatch],
    *,
    batch_size: int,
    generator: torch.Generator,
) -> list[tuple[SyntheticBatch, torch.Tensor]]:
    minibatches: list[tuple[SyntheticBatch, torch.Tensor]] = []
    for batch in batches:
        permutation = torch.randperm(batch.links.shape[0], generator=generator)
        minibatches.extend(
            (batch, permutation[start : start + batch_size])
            for start in range(0, batch.links.shape[0], batch_size)
        )
    order = torch.randperm(len(minibatches), generator=generator).tolist()
    return [minibatches[index] for index in order]


def _normalize_batches(
    batches: SyntheticBatch | Sequence[SyntheticBatch],
    *,
    name: str,
) -> tuple[SyntheticBatch, ...]:
    normalized = (batches,) if isinstance(batches, SyntheticBatch) else tuple(batches)
    if not normalized:
        raise ValueError(f"{name} must be nonempty")
    for batch in normalized:
        if not isinstance(batch, SyntheticBatch):
            raise TypeError(f"{name} must contain SyntheticBatch instances")
        if batch.links.ndim != 3 or batch.links.shape[-1] != 4:
            raise ValueError(f"{name} links must have shape (batch, time, 4)")
        if batch.links.shape != batch.targets.shape or batch.links.shape[0] == 0:
            raise ValueError(f"{name} links and targets must have matching nonempty shapes")
    return normalized


def _normalize_candidate_configs(
    candidates: Sequence[TrainingConfig] | Mapping[str, Sequence[TrainingConfig]],
) -> dict[str, tuple[TrainingConfig, ...]]:
    if isinstance(candidates, Mapping):
        normalized_keys: dict[str, Sequence[TrainingConfig]] = {}
        for key, values in candidates.items():
            try:
                canonical_key = _MODEL_ALIASES[key]
            except KeyError as error:
                raise ValueError(f"unknown candidate-config model key: {key!r}") from error
            if canonical_key in normalized_keys:
                raise ValueError(f"duplicate candidate configs for {canonical_key!r}")
            normalized_keys[canonical_key] = values
        missing = set(LEARNED_METHODS) - set(normalized_keys)
        if missing:
            raise ValueError(f"candidate configs missing learned models: {sorted(missing)}")
        by_model = normalized_keys
    else:
        common = tuple(candidates)
        by_model = {model_name: common for model_name in LEARNED_METHODS}

    normalized: dict[str, tuple[TrainingConfig, ...]] = {}
    for model_name in LEARNED_METHODS:
        values = tuple(by_model[model_name])
        if not values or any(not isinstance(value, TrainingConfig) for value in values):
            raise ValueError(f"{model_name} must have at least one TrainingConfig")
        normalized[model_name] = values
    return normalized


def _normalize_velocity_regimes(
    regimes: Mapping[str, VelocityRegime] | None,
) -> dict[str, VelocityRegime]:
    """Validate the three named magnitude grids used by the frozen experiment."""

    source = VELOCITY_REGIMES if regimes is None else regimes
    required = {"train", "interpolation", "extrapolation"}
    missing = required - set(source)
    extra = set(source) - required
    if missing or extra:
        raise ValueError(
            "velocity_regimes must contain exactly train, interpolation, and extrapolation; "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )
    normalized: dict[str, VelocityRegime] = {}
    for name in sorted(required):
        regime = source[name]
        if not isinstance(regime, VelocityRegime):
            raise TypeError(f"velocity_regimes[{name!r}] must be a VelocityRegime")
        for field_name, values in (
            ("rotation_degrees", regime.rotation_degrees),
            ("translation_magnitudes", regime.translation_magnitudes),
        ):
            if not values or any(not math.isfinite(value) or value <= 0.0 for value in values):
                raise ValueError(
                    f"velocity_regimes[{name!r}].{field_name} must be finite and positive"
                )
            if len(set(values)) != len(values):
                raise ValueError(f"velocity_regimes[{name!r}].{field_name} has duplicates")
        normalized[name] = VelocityRegime(
            tuple(float(value) for value in regime.rotation_degrees),
            tuple(float(value) for value in regime.translation_magnitudes),
        )
    return normalized


def _jitter_batch_magnitudes(
    batch: SyntheticBatch,
    *,
    fraction: float,
    seed: int,
) -> SyntheticBatch:
    """Apply auditable per-block continuous jitter while preserving inverse-paired programs."""

    if fraction == 0.0:
        return batch
    generator = torch.Generator(device="cpu")
    generator.manual_seed(_bounded_seed(seed))
    rotation_multiplier = 1.0 + fraction * (
        2.0
        * torch.rand(
            batch.rotation_degrees.shape,
            dtype=torch.float64,
            generator=generator,
        )
        - 1.0
    )
    translation_multiplier = 1.0 + fraction * (
        2.0
        * torch.rand(
            batch.translation_magnitudes.shape,
            dtype=torch.float64,
            generator=generator,
        )
        - 1.0
    )
    rotation_degrees = batch.rotation_degrees * rotation_multiplier
    translation_magnitudes = batch.translation_magnitudes * translation_multiplier
    num_blocks = rotation_degrees.shape[1]
    if batch.links.shape[1] % num_blocks:
        raise ValueError("batch length must be divisible by its number of magnitude blocks")
    block_length = batch.links.shape[1] // num_blocks
    repeated_angles = torch.deg2rad(rotation_degrees).repeat_interleave(block_length, dim=-1)
    repeated_translations = translation_magnitudes.repeat_interleave(block_length, dim=-1)
    zero = torch.zeros_like(repeated_angles)
    omega = torch.where(
        batch.token_ids == Primitive.R_POS,
        repeated_angles,
        torch.where(batch.token_ids == Primitive.R_NEG, -repeated_angles, zero),
    )
    vx = torch.where(
        batch.token_ids == Primitive.TX_POS,
        repeated_translations,
        torch.where(batch.token_ids == Primitive.TX_NEG, -repeated_translations, zero),
    )
    vy = torch.where(
        batch.token_ids == Primitive.TY_POS,
        repeated_translations,
        torch.where(batch.token_ids == Primitive.TY_NEG, -repeated_translations, zero),
    )
    twists = torch.stack((omega, vx, vy), dim=-1)
    links = torch.stack((torch.cos(omega), torch.sin(omega), vx, vy), dim=-1)
    return SyntheticBatch(
        token_ids=batch.token_ids,
        twists=twists,
        links=links,
        targets=homogeneous_matrix_prefix_targets(links),
        rotation_degrees=rotation_degrees,
        translation_magnitudes=translation_magnitudes,
    )


def _sequence_fingerprints(batch: SyntheticBatch) -> list[tuple[int, bytes]]:
    links = batch.links.detach().cpu().contiguous()
    return [(links.shape[1], sequence.numpy().tobytes()) for sequence in links]


def _batch_fingerprints(batches: Sequence[SyntheticBatch]) -> set[tuple[int, bytes]]:
    return set(chain.from_iterable(_sequence_fingerprints(batch) for batch in batches))


def _support_overlap_policy(magnitude_jitter_fraction: float) -> str:
    if magnitude_jitter_fraction == 0.0:
        return "finite_support_independent_draws_exact_overlap_possible"
    return "continuous_magnitude_jitter_exact_overlap_negligible"


def _validate_positive_int_sequence(
    values: Sequence[int],
    *,
    name: str,
    allow_zero: bool = False,
) -> tuple[int, ...]:
    normalized = tuple(values)
    if not normalized:
        raise ValueError(f"{name} must be nonempty")
    minimum = 0 if allow_zero else 1
    invalid = any(
        isinstance(value, bool) or not isinstance(value, int) or value < minimum
        for value in normalized
    )
    if invalid:
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must contain only {qualifier} integers")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} must not contain duplicates")
    return normalized


def _cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


@contextmanager
def _deterministic_algorithm_mode(*, enabled: bool, warn_only: bool):
    previous_enabled = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(
            previous_enabled,
            warn_only=previous_warn_only,
        )


def _architecture_seed(seed: int, model_name: str, config: TrainingConfig) -> int:
    payload = json.dumps(
        {
            "seed": _bounded_seed(seed),
            "model": model_name,
            "hidden_size": config.hidden_size,
            "num_layers": config.num_layers,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8, person=b"lie-scan").digest()
    return _bounded_seed(int.from_bytes(digest, byteorder="big", signed=False))


def _seed_torch(seed: int) -> None:
    bounded = _bounded_seed(seed)
    torch.manual_seed(bounded)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(bounded)
    mps_module = getattr(torch, "mps", None)
    if mps_module is not None and hasattr(mps_module, "manual_seed"):
        mps_module.manual_seed(bounded)


def _derive_seed(seed: int, offset: int) -> int:
    return _bounded_seed(seed + offset)


def _bounded_seed(seed: int) -> int:
    return int(seed) % (2**63 - 1)


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")
