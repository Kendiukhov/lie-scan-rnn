#!/usr/bin/env python3
"""Train frozen MNIST link encoders and evaluate shared-link pose aggregators."""

from __future__ import annotations

import argparse
import hashlib
import math
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch
import yaml

from lie_scan.groups import compose, se2_log
from lie_scan.metrics import landmark_rmse
from lie_scan.provenance import (
    ComputeInterval,
    environment_manifest,
    integrity_inventory,
    sha256_file,
    write_dataframe,
    write_json,
)
from lie_scan.result_validation import validate_calibration_artifact
from lie_scan.synthetic import SyntheticBatch, VelocityRegime, adjacent_rotation_translation_swap
from lie_scan.synthetic_experiment import (
    LEARNED_METHODS,
    TrainingConfig,
    candidate_grid,
    resolve_device,
)
from lie_scan.vision import pad_to_canvas, sample_frame_pairs
from lie_scan.vision_experiment import (
    STANDARD_AGGREGATORS,
    EncoderTrainingResult,
    ImagePartition,
    build_rendered_sequences,
    estimate_adjacent_links,
    evaluate_dynamic_frame_covariance,
    evaluate_vision_sequences,
    load_mnist_splits,
    local_link_diagnostics,
    prepare_visual_aggregator_data,
    sample_rendered_sequences,
    sample_time_varying_frame_changes,
    tag_evaluation_records,
    train_pair_transition_encoder,
    tune_visual_aggregators,
)

PERMUTATION_CONDITIONS = (
    ("in_support", "even", "mnist_train"),
    ("odd_order_path", "odd", "mnist_train"),
    ("interior_magnitude", "even", "mnist_interior"),
    ("odd_interior_path", "odd", "mnist_interior"),
    ("magnitude_extrapolation", "even", "mnist_extrapolation"),
    ("odd_magnitude_extrapolation", "odd", "mnist_extrapolation"),
)
CONTROL_CONDITIONS = (
    ("commutator", "commutator", "mnist_train"),
    ("rotation_control", "rotation", "mnist_train"),
    ("translation_control", "translation", "mnist_train"),
)
VISION_CHECKPOINT_SCHEMA_VERSION = 1
_AGGREGATOR_MODEL_TYPES = {
    "gru": "GRUPoseIntegrator",
    "independent_flow_gru": "IndependentFlowGRU",
    "learned_pose_composer": "LearnedPoseComposer",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()

    if arguments.output.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {arguments.output}")
    repository = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(arguments.config.read_text(encoding="utf-8"))
    vision = config["mnist"]
    aggregator_protocol = vision["learned_aggregators"]
    device = str(resolve_device(arguments.device or config["device"]))
    seeds = [config["seeds"][0]] if arguments.smoke else config["seeds"]
    test_sequences = 16 if arguments.smoke else vision["test_sequences"]
    train_pairs = 256 if arguments.smoke else vision["train_pairs_per_epoch"]
    validation_pairs = 64 if arguments.smoke else vision["validation_pairs"]
    max_epochs = 2 if arguments.smoke else vision["max_epochs"]
    patience = 2 if arguments.smoke else vision["patience"]
    permutation_lengths = [6] if arguments.smoke else vision["sequence_lengths"]
    control_lengths = [4] if arguments.smoke else vision["control_sequence_lengths"]
    covariance_config = vision["encoder_covariance"]
    covariance_sequences = 4 if arguments.smoke else covariance_config["test_sequences"]
    aggregator_train_sequences = 64 if arguments.smoke else aggregator_protocol["train_sequences"]
    aggregator_validation_sequences = (
        16 if arguments.smoke else aggregator_protocol["validation_sequences"]
    )
    aggregator_render_batch_size = (
        16 if arguments.smoke else aggregator_protocol["render_batch_size"]
    )
    aggregator_hidden_sizes = (
        [aggregator_protocol["hidden_sizes"][0]]
        if arguments.smoke
        else aggregator_protocol["hidden_sizes"]
    )
    aggregator_learning_rates = (
        [aggregator_protocol["learning_rates"][-1]]
        if arguments.smoke
        else aggregator_protocol["learning_rates"]
    )
    aggregator_max_epochs = 2 if arguments.smoke else aggregator_protocol["max_epochs"]
    aggregator_patience = 2 if arguments.smoke else aggregator_protocol["patience"]
    aggregator_candidates = candidate_grid(
        aggregator_hidden_sizes,
        aggregator_learning_rates,
        batch_size=aggregator_protocol["batch_size"],
        max_epochs=aggregator_max_epochs,
        patience=aggregator_patience,
    )
    velocity_regimes = {
        "mnist_train": VelocityRegime(
            tuple(vision["sequence_train_rotation_degrees"]),
            tuple(vision["sequence_train_translation"]),
        ),
        "mnist_interior": VelocityRegime(
            tuple(vision["sequence_interpolation_rotation_degrees"]),
            tuple(vision["sequence_interpolation_translation"]),
        ),
        "mnist_extrapolation": VelocityRegime(
            tuple(vision["sequence_extrapolation_rotation_degrees"]),
            tuple(vision["sequence_extrapolation_translation"]),
        ),
    }

    if arguments.smoke:
        calibration_binding: dict[str, object] = {
            "bypassed_for_smoke": True,
            "path": None,
            "complete_sha256": None,
            "git_revision": None,
        }
    else:
        if arguments.calibration is None:
            raise ValueError("non-smoke vision runs require --calibration")
        calibration_report = validate_calibration_artifact(
            arguments.calibration,
            config_path=arguments.config,
            require_clean_worktree=True,
        )
        calibration_root = Path(str(calibration_report["root"]))
        try:
            recorded_calibration_path = str(calibration_root.relative_to(repository))
        except ValueError:
            recorded_calibration_path = str(calibration_root)
        calibration_binding = {
            "bypassed_for_smoke": False,
            "path": recorded_calibration_path,
            "complete_sha256": calibration_report["complete_sha256"],
            "git_revision": calibration_report["git_revision"],
        }

    manifest = environment_manifest(repository=repository, config_path=arguments.config)
    manifest["calibration_path"] = calibration_binding["path"]
    manifest["calibration_complete_sha256"] = calibration_binding["complete_sha256"]
    manifest["calibration_git_revision"] = calibration_binding["git_revision"]
    splits = load_mnist_splits(arguments.data_root, download=arguments.download)
    arguments.output.mkdir(parents=True)
    write_json(
        arguments.output / "resolved_config.json",
        {
            "source_config": config,
            "runtime": {
                "smoke": arguments.smoke,
                "device": device,
                "seeds": list(seeds),
                "train_pairs_per_epoch": train_pairs,
                "validation_pairs": validation_pairs,
                "test_sequences_per_condition": test_sequences,
                "permutation_lengths": list(permutation_lengths),
                "control_lengths": list(control_lengths),
                "encoder_covariance_sequences_per_condition": covariance_sequences,
                "encoder_covariance_conditions": covariance_config["conditions"],
                "encoder_covariance_frame_change_rotation_range_degrees": covariance_config[
                    "frame_change_rotation_range_degrees"
                ],
                "encoder_covariance_frame_change_translation_range": covariance_config[
                    "frame_change_translation_range"
                ],
                "max_epochs": max_epochs,
                "patience": patience,
                "aggregator_train_sequences": aggregator_train_sequences,
                "aggregator_validation_sequences": aggregator_validation_sequences,
                "aggregator_sequence_lengths": list(aggregator_protocol["sequence_lengths"]),
                "aggregator_render_batch_size": aggregator_render_batch_size,
                "aggregator_encoder_batch_size": vision["batch_size"],
                "aggregator_candidate_configs": [
                    asdict(candidate) for candidate in aggregator_candidates
                ],
                "calibration": calibration_binding,
                "velocity_regimes": {
                    name: asdict(regime) for name, regime in velocity_regimes.items()
                },
            },
        },
    )
    write_dataframe(
        arguments.output / "mnist_split_indices.csv.gz",
        pd.concat(
            (
                _partition_records(splits.train, "train"),
                _partition_records(splits.validation, "validation"),
                _partition_records(splits.test, "test"),
            ),
            ignore_index=True,
        ),
    )
    raw_root = arguments.data_root / "MNIST" / "raw"
    write_json(
        arguments.output / "dataset_manifest.json",
        {
            "dataset": "torchvision.datasets.MNIST",
            "split_seed": 0,
            "train_base_indices_sha256": _tensor_sha256(splits.train.base_indices),
            "validation_base_indices_sha256": _tensor_sha256(splits.validation.base_indices),
            "test_base_indices_sha256": _tensor_sha256(splits.test.base_indices),
            "raw_files": [
                {
                    "path": str(path.relative_to(arguments.data_root)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
                for path in sorted(raw_root.glob("*"))
                if path.is_file() and not path.name.startswith("._")
            ],
        },
    )
    # Keep fitted weights inside the immutable run so COMPLETE.json covers them.
    checkpoint_root = arguments.output / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    ledger = repository / "artifacts" / "compute_ledger.csv"
    histories: list[pd.DataFrame] = []
    record_frames: list[pd.DataFrame] = []
    adjacent_frames: list[pd.DataFrame] = []
    diagnostic_frames: list[pd.DataFrame] = []
    covariance_frames: list[pd.DataFrame] = []
    aggregator_provenance_frames: list[pd.DataFrame] = []
    aggregator_metadata_frames: list[pd.DataFrame] = []
    aggregator_history_frames: list[pd.DataFrame] = []
    aggregator_selected_configs: list[dict[str, object]] = []

    for seed in seeds:
        with ComputeInterval(
            ledger,
            "mnist_encoder_smoke" if arguments.smoke else "mnist_encoder_final",
            str(device),
            seed=seed,
        ):
            fitted = train_pair_transition_encoder(
                splits.train.images,
                splits.validation.images,
                seed=seed,
                canvas_size=vision["canvas_size"],
                train_pairs_per_epoch=train_pairs,
                validation_pairs=validation_pairs,
                batch_size=vision["batch_size"],
                max_epochs=max_epochs,
                patience=patience,
                learning_rate=vision["learning_rate"],
                rotation_range=tuple(
                    math.radians(value) for value in vision["pair_train_rotation_range_degrees"]
                ),
                translation_range=tuple(vision["pair_train_translation_range"]),
                initial_translation_range=tuple(vision["encoder_initial_translation"]),
                rotation_scale=math.radians(vision["rotation_loss_scale_degrees"]),
                translation_scale=vision["translation_loss_scale"],
                device=device,
            )
        history = fitted.history.copy()
        history.insert(0, "seed", seed)
        histories.append(history)
        torch.save(
            _encoder_checkpoint_envelope(fitted, seed=seed),
            checkpoint_root / f"seed-{seed}_encoder.pt",
        )

        with ComputeInterval(
            ledger,
            (
                "mnist_aggregator_selection_smoke"
                if arguments.smoke
                else "mnist_aggregator_selection_final"
            ),
            str(device),
            seed=seed,
        ):
            aggregator_data = prepare_visual_aggregator_data(
                fitted.encoder,
                splits.train,
                splits.validation,
                seed=seed,
                training_sequences=aggregator_train_sequences,
                validation_sequences=aggregator_validation_sequences,
                sequence_lengths=aggregator_protocol["sequence_lengths"],
                render_batch_size=aggregator_render_batch_size,
                encoder_batch_size=vision["batch_size"],
                canvas_size=vision["canvas_size"],
                initial_translation_range=tuple(vision["sequence_initial_translation"]),
                velocity_regime=velocity_regimes["mnist_train"],
                device=device,
            )
            aggregator_selection = tune_visual_aggregators(
                training_batches=aggregator_data.training_batches,
                validation_batches=aggregator_data.validation_batches,
                candidate_configs=aggregator_candidates,
                seed=seed,
                device=device,
                dtype=config["dtype"],
            )
        aggregator_provenance_frames.append(aggregator_data.provenance)
        aggregator_metadata_frames.append(aggregator_selection.metadata)
        aggregator_history_frames.append(aggregator_selection.history)
        for model_name, selected_config in aggregator_selection.selected_configs.items():
            aggregator_selected_configs.append(
                {"seed": seed, "model": model_name, **asdict(selected_config)}
            )
        for model_name, model in aggregator_selection.models.items():
            torch.save(
                _aggregator_checkpoint_envelope(
                    model,
                    model_name=model_name,
                    seed=seed,
                    selected_config=aggregator_selection.selected_configs[model_name],
                    metadata=aggregator_selection.metadata,
                ),
                checkpoint_root / f"seed-{seed}_{model_name}.pt",
            )

        schedules = [
            (name, condition, regime, length)
            for name, condition, regime in PERMUTATION_CONDITIONS
            for length in permutation_lengths
        ] + [
            (name, condition, regime, length)
            for name, condition, regime in CONTROL_CONDITIONS
            for length in control_lengths
        ]
        with ComputeInterval(
            ledger,
            "mnist_evaluation_smoke" if arguments.smoke else "mnist_evaluation_final",
            str(device),
            seed=seed,
        ):
            for schedule_index, (name, condition, regime, length) in enumerate(schedules):
                block_size = 6 if condition in {"even", "odd"} else 4
                sample_seed = seed * 1_000_003 + schedule_index * 10_007 + length
                sequences = sample_rendered_sequences(
                    splits.test.images,
                    splits.test.labels,
                    condition=condition,
                    batch_size=test_sequences,
                    num_blocks=length // block_size,
                    velocity_regime=regime,
                    seed=sample_seed,
                    canvas_size=vision["canvas_size"],
                    initial_translation_range=tuple(vision["sequence_initial_translation"]),
                    base_indices=splits.test.base_indices,
                    velocity_regimes=velocity_regimes,
                )
                records = evaluate_vision_sequences(
                    sequences,
                    encoder=fitted.encoder,
                    learned_aggregators=aggregator_selection.models,
                    batch_size=vision["batch_size"],
                    device=device,
                    include_oracle=True,
                )
                record_frames.append(
                    tag_evaluation_records(
                        records,
                        encoder_seed=seed,
                        evaluation_condition=name,
                        sample_seed=sample_seed,
                    )
                )
            adjacent_frames.append(
                evaluate_adjacent_swaps(
                    fitted.encoder,
                    splits.test,
                    learned_aggregators=aggregator_selection.models,
                    seed=seed,
                    sequence_lengths=permutation_lengths,
                    sequences_per_condition=test_sequences,
                    canvas_size=vision["canvas_size"],
                    initial_translation_range=tuple(vision["sequence_initial_translation"]),
                    batch_size=vision["batch_size"],
                    device=device,
                    velocity_regimes=velocity_regimes,
                )
            )
            diagnostic_frames.append(
                evaluate_link_diagnostics(
                    fitted.encoder,
                    splits.test,
                    seed=seed,
                    pair_count=min(32 if arguments.smoke else 5_000, len(splits.test)),
                    canvas_size=vision["canvas_size"],
                    initial_translation_range=tuple(vision["encoder_initial_translation"]),
                    train_rotation_degrees=tuple(vision["pair_train_rotation_range_degrees"]),
                    train_translation=tuple(vision["pair_train_translation_range"]),
                    extrap_rotation_degrees=(
                        velocity_regimes["mnist_extrapolation"].rotation_degrees[0],
                        velocity_regimes["mnist_extrapolation"].rotation_degrees[-1],
                    ),
                    extrap_translation=(
                        velocity_regimes["mnist_extrapolation"].translation_magnitudes[0],
                        velocity_regimes["mnist_extrapolation"].translation_magnitudes[-1],
                    ),
                    batch_size=vision["batch_size"],
                    device=device,
                )
            )
            covariance_frames.append(
                evaluate_encoder_covariance(
                    fitted.encoder,
                    splits.test,
                    seed=seed,
                    conditions=covariance_config["conditions"],
                    sequences_per_condition=covariance_sequences,
                    frame_change_rotation_range_degrees=tuple(
                        covariance_config["frame_change_rotation_range_degrees"]
                    ),
                    frame_change_translation_range=tuple(
                        covariance_config["frame_change_translation_range"]
                    ),
                    canvas_size=vision["canvas_size"],
                    initial_translation_range=tuple(vision["sequence_initial_translation"]),
                    batch_size=vision["batch_size"],
                    device=device,
                    velocity_regimes=velocity_regimes,
                )
            )

    all_records = pd.concat(record_frames, ignore_index=True)
    all_histories = pd.concat(histories, ignore_index=True)
    all_adjacent = pd.concat(adjacent_frames, ignore_index=True)
    all_diagnostics = pd.concat(diagnostic_frames, ignore_index=True)
    all_covariance = pd.concat(covariance_frames, ignore_index=True)
    all_aggregator_provenance = pd.concat(aggregator_provenance_frames, ignore_index=True)
    all_aggregator_metadata = pd.concat(aggregator_metadata_frames, ignore_index=True)
    all_aggregator_history = pd.concat(aggregator_history_frames, ignore_index=True)
    write_dataframe(arguments.output / "per_sequence.csv.gz", all_records)
    write_dataframe(arguments.output / "adjacent_swap.csv.gz", all_adjacent)
    write_dataframe(arguments.output / "link_diagnostics.csv.gz", all_diagnostics)
    write_dataframe(arguments.output / "encoder_covariance.csv.gz", all_covariance)
    write_dataframe(arguments.output / "encoder_history.csv", all_histories)
    write_dataframe(
        arguments.output / "aggregator_dataset_provenance.csv.gz",
        all_aggregator_provenance,
    )
    write_dataframe(
        arguments.output / "aggregator_training_metadata.csv",
        all_aggregator_metadata,
    )
    write_dataframe(
        arguments.output / "aggregator_training_history.csv.gz",
        all_aggregator_history,
    )
    write_json(
        arguments.output / "aggregator_selected_configs.json",
        sorted(aggregator_selected_configs, key=lambda row: (row["seed"], row["model"])),
    )
    write_json(arguments.output / "environment.json", manifest)
    write_json(
        arguments.output / "COMPLETE.json",
        {
            "status": "complete",
            "files": integrity_inventory([arguments.output], relative_to=arguments.output),
        },
    )

    primary = all_records.loc[
        (all_records["evaluation_condition"] == "odd_magnitude_extrapolation")
        & (all_records["sequence_length"] == 24)
        & (all_records["link_tier"] == "learned_link")
    ]
    if not primary.empty:
        print(
            primary.groupby(["seed", "method"])["final_landmark_rmse"]
            .mean()
            .unstack("method")
            .to_string()
        )


def evaluate_adjacent_swaps(
    encoder: torch.nn.Module,
    test_partition: ImagePartition,
    *,
    learned_aggregators: dict[str, torch.nn.Module],
    seed: int,
    sequence_lengths: list[int] | tuple[int, ...],
    sequences_per_condition: int,
    canvas_size: int,
    initial_translation_range: tuple[float, float],
    batch_size: int,
    device: str,
    velocity_regimes: dict[str, VelocityRegime],
) -> pd.DataFrame:
    """Measure recovery of the endpoint contrast induced by local order swaps."""

    frames: list[pd.DataFrame] = []
    for length in sequence_lengths:
        if length % 6:
            continue
        for regime_index, regime in enumerate(("mnist_train", "mnist_extrapolation")):
            sample_seed = seed * 2_000_003 + length * 20_011 + regime_index
            original = sample_rendered_sequences(
                test_partition.images,
                test_partition.labels,
                condition="even",
                batch_size=sequences_per_condition,
                num_blocks=length // 6,
                velocity_regime=regime,
                seed=sample_seed,
                canvas_size=canvas_size,
                initial_translation_range=initial_translation_range,
                base_indices=test_partition.base_indices,
                velocity_regimes=velocity_regimes,
            )
            original_program = SyntheticBatch(
                token_ids=original.token_ids.cpu(),
                twists=se2_log(original.links.cpu()),
                links=original.links.cpu(),
                targets=original.target_prefixes.cpu(),
                rotation_degrees=original.rotation_degrees.cpu(),
                translation_magnitudes=original.translation_magnitudes.cpu(),
            )
            swapped_program, _ = adjacent_rotation_translation_swap(
                original_program,
                seed=sample_seed + 1,
            )
            swapped = build_rendered_sequences(
                original.source_images.cpu(),
                original.digit_labels,
                swapped_program,
                seed=sample_seed,
                canvas_size=canvas_size,
                initial_translation_range=initial_translation_range,
                base_indices=original.base_indices,
                condition="adjacent_swap",
                velocity_regime=regime,
                initial_pose_seed=sample_seed + 2,
            )
            torch.testing.assert_close(swapped.initial_poses, original.initial_poses)

            original_estimates = estimate_adjacent_links(
                encoder,
                original.frames,
                batch_size=batch_size,
                device=device,
            )
            swapped_estimates = estimate_adjacent_links(
                encoder,
                swapped.frames,
                batch_size=batch_size,
                device=device,
            )
            tiers = (
                ("oracle_link", original.links, swapped.links),
                ("learned_link", original_estimates, swapped_estimates),
            )
            for link_tier, original_links, swapped_links in tiers:
                with torch.inference_mode():
                    original_predictions = _prefix_predictions(
                        original_links,
                        link_tier=link_tier,
                        learned_aggregators=learned_aggregators,
                    )
                    swapped_predictions = _prefix_predictions(
                        swapped_links,
                        link_tier=link_tier,
                        learned_aggregators=learned_aggregators,
                    )
                    for method, original_prefixes in original_predictions.items():
                        swapped_prefixes = swapped_predictions[method]
                        initial_poses = original.initial_poses.to(
                            device=original_prefixes.device,
                            dtype=original_prefixes.dtype,
                        )
                        original_absolute = compose(
                            original_prefixes,
                            initial_poses[:, None],
                        )
                        swapped_absolute = compose(
                            swapped_prefixes,
                            initial_poses[:, None],
                        )
                        target_original = original.absolute_target_poses.to(
                            device=original_prefixes.device,
                            dtype=original_prefixes.dtype,
                        )
                        target_swapped = swapped.absolute_target_poses.to(
                            device=original_prefixes.device,
                            dtype=original_prefixes.dtype,
                        )
                        target_gap = landmark_rmse(
                            target_original[:, -1],
                            target_swapped[:, -1],
                        )
                        predicted_gap = landmark_rmse(
                            original_absolute[:, -1],
                            swapped_absolute[:, -1],
                        )
                        frames.append(
                            pd.DataFrame(
                                {
                                    "seed": seed,
                                    "sample_seed": sample_seed,
                                    "sequence_id": range(sequences_per_condition),
                                    "sequence_length": length,
                                    "velocity_regime": regime,
                                    "link_tier": link_tier,
                                    "method": method,
                                    "device": str(original_prefixes.device),
                                    "pose_dtype": str(original_prefixes.dtype).removeprefix(
                                        "torch."
                                    ),
                                    "target_pair_gap": target_gap.cpu().numpy(),
                                    "predicted_pair_gap": predicted_gap.cpu().numpy(),
                                    "pair_gap_abs_error": (predicted_gap - target_gap)
                                    .abs()
                                    .cpu()
                                    .numpy(),
                                    "original_final_landmark_rmse": landmark_rmse(
                                        original_absolute[:, -1],
                                        target_original[:, -1],
                                    )
                                    .cpu()
                                    .numpy(),
                                    "swapped_final_landmark_rmse": landmark_rmse(
                                        swapped_absolute[:, -1],
                                        target_swapped[:, -1],
                                    )
                                    .cpu()
                                    .numpy(),
                                }
                            )
                        )
    return pd.concat(frames, ignore_index=True)


def _prefix_predictions(
    links: torch.Tensor,
    *,
    link_tier: str,
    learned_aggregators: dict[str, torch.nn.Module],
) -> dict[str, torch.Tensor]:
    """Apply learned models only to frozen encoder links, never to oracle links."""

    if link_tier not in {"oracle_link", "learned_link"}:
        raise ValueError(f"unknown visual link tier: {link_tier!r}")
    if set(learned_aggregators) != set(LEARNED_METHODS):
        raise ValueError("visual evaluation requires exactly the three learned aggregators")
    predictions = {method: operation(links) for method, operation in STANDARD_AGGREGATORS.items()}
    if link_tier == "learned_link":
        for method in LEARNED_METHODS:
            model = learned_aggregators[method]
            parameter = next(model.parameters())
            model_links = links.to(device=parameter.device, dtype=parameter.dtype)
            predictions[method] = model(model_links)
    return predictions


def evaluate_encoder_covariance(
    encoder: torch.nn.Module,
    test_partition: ImagePartition,
    *,
    seed: int,
    conditions: list[dict[str, str | int]],
    sequences_per_condition: int,
    frame_change_rotation_range_degrees: tuple[float, float],
    frame_change_translation_range: tuple[float, float],
    canvas_size: int,
    initial_translation_range: tuple[float, float],
    batch_size: int,
    device: str,
    velocity_regimes: dict[str, VelocityRegime],
) -> pd.DataFrame:
    """Run prespecified dynamic-frame covariance checks on official-test digits."""

    frames: list[pd.DataFrame] = []
    for condition_index, specification in enumerate(conditions):
        name = str(specification["name"])
        program = str(specification["program"])
        velocity_regime = str(specification["velocity_regime"])
        sequence_length = int(specification["sequence_length"])
        if program not in {"even", "odd"} or sequence_length % 6:
            raise ValueError(
                "encoder covariance conditions must use even/odd programs with lengths "
                f"divisible by six, got {specification!r}"
            )
        sample_seed = seed * 3_000_017 + condition_index * 30_013 + sequence_length
        frame_seed = seed * 4_000_037 + condition_index * 40_009 + sequence_length
        sequences = sample_rendered_sequences(
            test_partition.images,
            test_partition.labels,
            condition=program,
            batch_size=sequences_per_condition,
            num_blocks=sequence_length // 6,
            velocity_regime=velocity_regime,
            seed=sample_seed,
            canvas_size=canvas_size,
            initial_translation_range=initial_translation_range,
            base_indices=test_partition.base_indices,
            velocity_regimes=velocity_regimes,
        )
        frame_changes = sample_time_varying_frame_changes(
            batch_size=sequences_per_condition,
            num_frames=sequence_length + 1,
            rotation_range=tuple(
                math.radians(value) for value in frame_change_rotation_range_degrees
            ),
            translation_range=frame_change_translation_range,
            seed=frame_seed,
            dtype=sequences.links.dtype,
            device=sequences.links.device,
        )
        records = evaluate_dynamic_frame_covariance(
            sequences,
            frame_changes,
            encoder=encoder,
            batch_size=batch_size,
            device=device,
            include_oracle=True,
        )
        records = tag_evaluation_records(
            records,
            encoder_seed=seed,
            evaluation_condition=name,
            sample_seed=sample_seed,
        )
        records.insert(records.columns.get_loc("sample_seed") + 1, "frame_seed", frame_seed)
        frames.append(records)
    return pd.concat(frames, ignore_index=True)


def _partition_records(partition: ImagePartition, subset: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "subset": subset,
            "official_partition": partition.official_partition,
            "official_index": partition.base_indices.cpu().numpy(),
            "digit_label": partition.labels.cpu().numpy(),
        }
    )


def evaluate_link_diagnostics(
    encoder: torch.nn.Module,
    test_partition: ImagePartition,
    *,
    seed: int,
    pair_count: int,
    canvas_size: int,
    initial_translation_range: tuple[float, float],
    train_rotation_degrees: tuple[float, float],
    train_translation: tuple[float, float],
    extrap_rotation_degrees: tuple[float, float],
    extrap_translation: tuple[float, float],
    batch_size: int,
    device: str,
) -> pd.DataFrame:
    """Evaluate fixed test-image links and expose position/visibility covariates."""

    index_generator = torch.Generator(device="cpu").manual_seed(seed + 700_001)
    selected = torch.randperm(len(test_partition), generator=index_generator)[:pair_count]
    source_images = test_partition.images.index_select(0, selected)
    source_labels = test_partition.labels.index_select(0, selected)
    source_indices = test_partition.base_indices.index_select(0, selected)
    frames: list[pd.DataFrame] = []
    regimes = (
        ("mnist_train", train_rotation_degrees, train_translation),
        ("mnist_extrapolation", extrap_rotation_degrees, extrap_translation),
    )
    for regime_index, (regime, rotation_degrees, translation_range) in enumerate(regimes):
        pairs = sample_frame_pairs(
            source_images,
            canvas_size=canvas_size,
            rotation_range=tuple(math.radians(value) for value in rotation_degrees),
            translation_range=translation_range,
            initial_translation_range=initial_translation_range,
            generator=torch.Generator(device="cpu").manual_seed(seed + 710_001 + regime_index),
        )
        predictions: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, pair_count, batch_size):
                stop = min(start + batch_size, pair_count)
                predictions.append(
                    encoder(
                        pairs.previous_frames[start:stop].to(device),
                        pairs.next_frames[start:stop].to(device),
                    ).cpu()
                )
        predicted_links = torch.cat(predictions)
        diagnostics = local_link_diagnostics(
            predicted_links,
            pairs.target_links,
            pairs.initial_poses,
            is_rotation=pairs.is_rotation,
        )
        padded_sources = pad_to_canvas(source_images, canvas_size)
        source_mass = padded_sources.sum(dim=(-3, -2, -1)).clamp_min(1e-12)
        diagnostics.insert(0, "seed", seed)
        diagnostics.insert(1, "velocity_regime", regime)
        diagnostics.insert(3, "base_index", source_indices.numpy())
        diagnostics.insert(4, "digit_label", source_labels.numpy())
        diagnostics["previous_retained_mass"] = (
            pairs.previous_frames.sum(dim=(-3, -2, -1)) / source_mass
        ).numpy()
        diagnostics["next_retained_mass"] = (
            pairs.next_frames.sum(dim=(-3, -2, -1)) / source_mass
        ).numpy()
        frames.append(diagnostics)
    return pd.concat(frames, ignore_index=True)


def _tensor_sha256(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _encoder_checkpoint_envelope(
    fitted: EncoderTrainingResult,
    *,
    seed: int,
) -> dict[str, object]:
    """Build a portable encoder checkpoint tied to its recorded validation minimum."""

    history = fitted.history
    required_columns = {"epoch", "validation_loss"}
    missing_columns = required_columns - set(history)
    if missing_columns or history.empty:
        raise ValueError("encoder history must be nonempty and contain epoch and validation_loss")
    validation_losses = pd.to_numeric(history["validation_loss"], errors="coerce")
    if not validation_losses.map(math.isfinite).all():
        raise ValueError("encoder history validation losses must be finite")
    minimum_position = int(validation_losses.to_numpy().argmin())
    minimum_row = history.iloc[minimum_position]
    history_best_epoch = int(minimum_row["epoch"])
    history_best_loss = float(minimum_row["validation_loss"])
    if int(fitted.best_epoch) != history_best_epoch or not math.isclose(
        float(fitted.best_validation_loss),
        history_best_loss,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError("encoder report disagrees with its history minimum")
    model_type = type(fitted.encoder).__name__
    if model_type != "PairTransitionEncoder":
        raise ValueError(f"unexpected encoder model type: {model_type}")
    return {
        "schema_version": VISION_CHECKPOINT_SCHEMA_VERSION,
        "model_type": model_type,
        "seed": int(seed),
        "best_epoch": history_best_epoch,
        "best_validation_loss": history_best_loss,
        "history_minimum": {
            "epoch": history_best_epoch,
            "validation_loss": history_best_loss,
        },
        "epochs_trained": int(len(history)),
        "state_dict": _portable_state_dict(fitted.encoder),
    }


def _aggregator_checkpoint_envelope(
    model: torch.nn.Module,
    *,
    model_name: str,
    seed: int,
    selected_config: TrainingConfig,
    metadata: pd.DataFrame,
) -> dict[str, object]:
    """Build an aggregator checkpoint from its unique selected metadata row."""

    expected_model_type = _AGGREGATOR_MODEL_TYPES.get(model_name)
    if expected_model_type is None:
        raise ValueError(f"unknown visual aggregator model: {model_name}")
    model_type = type(model).__name__
    if model_type != expected_model_type:
        raise ValueError(
            f"visual aggregator {model_name!r} has model type {model_type!r}, "
            f"expected {expected_model_type!r}"
        )
    required_columns = {
        "seed",
        "model",
        "candidate_index",
        "selected",
        "best_epoch",
        "best_validation_loss",
    }
    expected_config = asdict(selected_config)
    missing_columns = (required_columns | set(expected_config)) - set(metadata)
    if missing_columns:
        raise ValueError(
            f"visual aggregator metadata is missing columns: {sorted(missing_columns)}"
        )
    selected_rows = metadata.loc[
        (metadata["seed"] == seed)
        & (metadata["model"] == model_name)
        & metadata["selected"].astype(bool)
    ]
    if len(selected_rows) != 1:
        raise ValueError(
            f"expected one selected metadata row for seed={seed}, model={model_name!r}"
        )
    selected_row = selected_rows.iloc[0]
    recorded_config = {
        field: _config_metadata_value(selected_row[field], expected_value)
        for field, expected_value in expected_config.items()
    }
    if recorded_config != expected_config:
        raise ValueError("aggregator selected config disagrees with selected metadata")
    best_epoch = int(selected_row["best_epoch"])
    best_validation_loss = float(selected_row["best_validation_loss"])
    if best_epoch < 0 or not math.isfinite(best_validation_loss):
        raise ValueError("aggregator selected metadata contains an invalid validation minimum")
    return {
        "schema_version": VISION_CHECKPOINT_SCHEMA_VERSION,
        "model_type": model_type,
        "model": model_name,
        "seed": int(seed),
        "candidate_index": int(selected_row["candidate_index"]),
        "selected_config": recorded_config,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "state_dict": _portable_state_dict(model),
    }


def _config_metadata_value(value: object, expected_value: object) -> object:
    """Recover a JSON-like config value from a pandas metadata scalar."""

    if expected_value is None:
        if value is None or bool(pd.isna(value)):
            return None
        return value
    if isinstance(expected_value, bool):
        return bool(value)
    if isinstance(expected_value, int):
        return int(value)
    if isinstance(expected_value, float):
        return float(value)
    return value.item() if hasattr(value, "item") else value


def _portable_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Detach and copy model weights to CPU for portable immutable checkpoints."""

    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


if __name__ == "__main__":
    main()
