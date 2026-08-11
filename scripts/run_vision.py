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
from lie_scan.synthetic import SyntheticBatch, VelocityRegime, adjacent_rotation_translation_swap
from lie_scan.synthetic_experiment import resolve_device
from lie_scan.vision import pad_to_canvas, sample_frame_pairs
from lie_scan.vision_experiment import (
    STANDARD_AGGREGATORS,
    ImagePartition,
    build_rendered_sequences,
    estimate_adjacent_links,
    evaluate_dynamic_frame_covariance,
    evaluate_vision_sequences,
    load_mnist_splits,
    local_link_diagnostics,
    sample_rendered_sequences,
    sample_time_varying_frame_changes,
    tag_evaluation_records,
    train_pair_transition_encoder,
)

PERMUTATION_CONDITIONS = (
    ("in_support", "even", "mnist_train"),
    ("odd_order_path", "odd", "mnist_train"),
    ("interior_magnitude", "even", "mnist_interpolation"),
    ("odd_interior_path", "odd", "mnist_interpolation"),
    ("magnitude_extrapolation", "even", "mnist_extrapolation"),
    ("odd_magnitude_extrapolation", "odd", "mnist_extrapolation"),
)
CONTROL_CONDITIONS = (
    ("commutator", "commutator", "mnist_train"),
    ("rotation_control", "rotation", "mnist_train"),
    ("translation_control", "translation", "mnist_train"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()

    if arguments.output.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {arguments.output}")
    repository = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(arguments.config.read_text(encoding="utf-8"))
    vision = config["mnist"]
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
    velocity_regimes = {
        "mnist_train": VelocityRegime(
            tuple(vision["sequence_train_rotation_degrees"]),
            tuple(vision["sequence_train_translation"]),
        ),
        "mnist_interpolation": VelocityRegime(
            tuple(vision["sequence_interpolation_rotation_degrees"]),
            tuple(vision["sequence_interpolation_translation"]),
        ),
        "mnist_extrapolation": VelocityRegime(
            tuple(vision["sequence_extrapolation_rotation_degrees"]),
            tuple(vision["sequence_extrapolation_translation"]),
        ),
    }

    manifest = environment_manifest(repository=repository, config_path=arguments.config)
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
        torch.save(fitted.encoder.state_dict(), checkpoint_root / f"seed-{seed}_encoder.pt")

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
    write_dataframe(arguments.output / "per_sequence.csv.gz", all_records)
    write_dataframe(arguments.output / "adjacent_swap.csv.gz", all_adjacent)
    write_dataframe(arguments.output / "link_diagnostics.csv.gz", all_diagnostics)
    write_dataframe(arguments.output / "encoder_covariance.csv.gz", all_covariance)
    write_dataframe(arguments.output / "encoder_history.csv", all_histories)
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
                    for method, operation in STANDARD_AGGREGATORS.items():
                        original_prefixes = operation(original_links)
                        swapped_prefixes = operation(swapped_links)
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


if __name__ == "__main__":
    main()
