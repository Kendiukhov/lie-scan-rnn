#!/usr/bin/env python3
"""Run the prespecified validation-only calibration for the MNIST pair encoder."""

from __future__ import annotations

import argparse
import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from lie_scan.calibration import (
    GATE_SPECIFICATION,
    evaluate_calibration_gates,
    summarize_calibration,
)
from lie_scan.groups import angle_translation
from lie_scan.provenance import (
    ComputeInterval,
    environment_manifest,
    integrity_inventory,
    write_dataframe,
    write_json,
)
from lie_scan.synthetic_experiment import resolve_device
from lie_scan.vision import PairTransitionEncoder, pad_to_canvas, sample_frame_pairs
from lie_scan.vision_experiment import (
    EncoderTrainingResult,
    MNISTTrainValidation,
    load_mnist_train_validation,
    train_pair_transition_encoder,
)

CALIBRATION_SEED = 904
DIAGNOSTIC_PAIRS_PER_PRIMITIVE = 2_048
SPLIT_SEED = 0
TRAIN_SIZE = 50_000
VALIDATION_SIZE = 10_000

# Seed 903 reached its 40-epoch limit with a materially improving validation curve and missed the
# prespecified translation edge/central gate.  Seed 904 is a fresh, disjoint, one-shot follow-up
# that changes only the maximum epoch ceiling.  Patience never bound seed 903 and remains fixed.
# This is the single final calibration: a no-go stops the visual study without further seed or
# threshold changes.
FOLLOW_UP_AMENDMENT: dict[str, Any] = {
    "status": "prespecified_single_final_follow_up_after_no_go",
    "predecessor_seed": 903,
    "follow_up_seed": CALIBRATION_SEED,
    "follow_up_design": "fresh_disjoint_one_shot_seed",
    "is_single_final_calibration": True,
    "failure_policy": "stop_without_further_seed_or_threshold_changes",
    "predecessor_decision": "no_go",
    "predecessor_failed_gates": [
        "training_not_still_improving_at_limit",
        "translation_edge_position_degradation",
    ],
    "changed_fields": {
        "max_epochs": {"before": 40, "after": 80},
    },
}

# These values were frozen in docs/research_plan.md before executing the calibration.  Failing on
# drift prevents an edited pilot file from silently changing the model-selection experiment.
FROZEN_MNIST_TRAINING_CONFIG: dict[str, Any] = {
    "canvas_size": 64,
    "train_pairs_per_epoch": 30_000,
    "validation_pairs": 5_000,
    "pair_train_rotation_range_degrees": [4.0, 12.0],
    "pair_train_translation_range": [0.03, 0.08],
    "encoder_initial_translation": [-0.45, 0.45],
    "rotation_loss_scale_degrees": 12.0,
    "translation_loss_scale": 0.08,
    "batch_size": 128,
    "max_epochs": 80,
    "patience": 6,
    "learning_rate": 0.001,
}

DIAGNOSTIC_COLUMNS = (
    "primitive",
    "pair_id",
    "validation_index",
    "official_validation_index",
    "initial_tx",
    "initial_ty",
    "initial_radius",
    "target_angle_rad",
    "target_tx",
    "target_ty",
    "predicted_angle_rad",
    "predicted_tx",
    "predicted_ty",
    "rotation_normalized_squared_error",
    "translation_normalized_squared_error",
    "main_normalized_squared_error",
    "cross_talk_normalized_squared_error",
    "identity_main_normalized_squared_error",
    "direction_score",
    "previous_retained_mass",
    "next_retained_mass",
    "minimum_retained_mass",
    "saturated",
)


def resolve_calibration_config(
    source_config: Mapping[str, Any],
    *,
    seed: int,
    device: str,
    diagnostic_pairs_per_primitive: int,
) -> dict[str, Any]:
    """Validate the frozen inputs and return their complete resolved snapshot."""

    if seed != CALIBRATION_SEED:
        raise ValueError(f"this prespecified calibration must use seed {CALIBRATION_SEED}")
    if diagnostic_pairs_per_primitive != DIAGNOSTIC_PAIRS_PER_PRIMITIVE:
        raise ValueError(
            "this prespecified calibration must use exactly "
            f"{DIAGNOSTIC_PAIRS_PER_PRIMITIVE} diagnostic pairs per primitive"
        )
    try:
        vision = source_config["mnist"]
        final_seeds = source_config["seeds"]
        configured_dtype = source_config["dtype"]
    except KeyError as error:
        raise ValueError(f"source config is missing required key {error.args[0]!r}") from error
    if not isinstance(vision, Mapping):
        raise ValueError("source config mnist section must be a mapping")

    mismatches = {
        key: {"expected": expected, "observed": vision.get(key)}
        for key, expected in FROZEN_MNIST_TRAINING_CONFIG.items()
        if vision.get(key) != expected
    }
    if configured_dtype != "float32":
        mismatches["dtype"] = {"expected": "float32", "observed": configured_dtype}
    if mismatches:
        raise ValueError(
            "frozen MNIST calibration configuration does not match the prespecification: "
            f"{mismatches}"
        )
    if seed in final_seeds:
        raise ValueError("calibration seed must remain disjoint from final experiment seeds")

    runtime = {
        "seed": seed,
        "device": device,
        "dtype": "float32",
        "split_seed": SPLIT_SEED,
        "train_size": TRAIN_SIZE,
        "validation_size": VALIDATION_SIZE,
        "diagnostic_pairs_per_primitive": diagnostic_pairs_per_primitive,
        **{key: vision[key] for key in FROZEN_MNIST_TRAINING_CONFIG},
        "initial_angle_range_radians": [-math.pi, math.pi],
        "weight_decay": 0.0,
        "min_delta": 0.0,
    }
    return {
        "source_config": dict(source_config),
        "runtime": runtime,
        "gate_specification": GATE_SPECIFICATION,
        "follow_up_amendment": FOLLOW_UP_AMENDMENT,
    }


def collect_primitive_diagnostics(
    encoder: PairTransitionEncoder,
    validation_images: torch.Tensor,
    *,
    validation_base_indices: torch.Tensor,
    seed: int,
    device: torch.device | str,
    pairs_per_primitive: int,
    batch_size: int,
    canvas_size: int,
    rotation_range: tuple[float, float],
    translation_range: tuple[float, float],
    initial_translation_range: tuple[float, float],
    rotation_scale: float,
    translation_scale: float,
) -> pd.DataFrame:
    """Measure primitive learning, cross-talk, visibility, and position on validation images."""

    if pairs_per_primitive <= 0:
        raise ValueError("pairs_per_primitive must be positive")
    if validation_images.ndim != 4 or validation_images.shape[0] == 0:
        raise ValueError("validation_images must have non-empty shape (N, C, H, W)")
    if validation_base_indices.shape != (validation_images.shape[0],):
        raise ValueError(
            "validation_base_indices must map every validation image to its official index"
        )
    validation_base_indices = validation_base_indices.detach().cpu()

    compute_device = torch.device(device)
    encoder.eval()
    frames: list[pd.DataFrame] = []
    for primitive_index, primitive in enumerate(("rotation", "translation")):
        index_generator = torch.Generator(device="cpu").manual_seed(seed + 10_001 + primitive_index)
        if pairs_per_primitive <= validation_images.shape[0]:
            selected = torch.randperm(
                validation_images.shape[0],
                generator=index_generator,
            )[:pairs_per_primitive]
        else:
            selected = torch.randint(
                validation_images.shape[0],
                (pairs_per_primitive,),
                generator=index_generator,
            )
        source_images = validation_images.index_select(0, selected)
        official_validation_indices = validation_base_indices.index_select(0, selected)
        motion_generator = torch.Generator(device="cpu").manual_seed(
            seed + 20_001 + primitive_index
        )
        pairs = sample_frame_pairs(
            source_images,
            canvas_size=canvas_size,
            rotation_range=rotation_range,
            translation_range=translation_range,
            initial_angle_range=(-math.pi, math.pi),
            initial_translation_range=initial_translation_range,
            primitive=primitive,
            generator=motion_generator,
        )

        prediction_batches: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, pairs_per_primitive, batch_size):
                stop = min(start + batch_size, pairs_per_primitive)
                prediction_batches.append(
                    encoder(
                        pairs.previous_frames[start:stop].to(compute_device),
                        pairs.next_frames[start:stop].to(compute_device),
                    ).cpu()
                )
        predictions = torch.cat(prediction_batches)
        frames.append(
            _primitive_diagnostic_frame(
                primitive,
                selected,
                official_validation_indices,
                source_images,
                pairs.previous_frames,
                pairs.next_frames,
                pairs.target_links,
                pairs.initial_poses,
                predictions,
                canvas_size=canvas_size,
                rotation_scale=rotation_scale,
                translation_scale=translation_scale,
                max_angle=encoder.max_angle,
                max_translation=encoder.max_translation,
            )
        )
    return pd.concat(frames, ignore_index=True)[list(DIAGNOSTIC_COLUMNS)]


def write_completed_artifact(
    output: Path,
    *,
    resolved_config: Mapping[str, Any],
    environment: Mapping[str, Any],
    dataset_manifest: Mapping[str, Any],
    split_indices: pd.DataFrame,
    fitted: EncoderTrainingResult,
    diagnostics: pd.DataFrame,
    metrics: Mapping[str, Any],
    gate_report: Mapping[str, Any],
) -> None:
    """Write one immutable calibration artifact, with ``COMPLETE.json`` strictly last."""

    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing calibration: {output}")
    runtime = resolved_config.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ValueError("resolved calibration config has no runtime mapping")
    calibration_seed = runtime.get("seed")
    max_epochs = runtime.get("max_epochs")
    patience = runtime.get("patience")
    if calibration_seed != CALIBRATION_SEED:
        raise ValueError(f"resolved calibration seed must equal {CALIBRATION_SEED}")
    if max_epochs != 80 or patience != 6:
        raise ValueError("resolved follow-up training horizon must be 80 epochs with patience 6")
    if resolved_config.get("follow_up_amendment") != FOLLOW_UP_AMENDMENT:
        raise ValueError("resolved config omits the exact seed-904 follow-up amendment")
    if metrics.get("reported_best_epoch") != fitted.best_epoch or not math.isclose(
        float(metrics.get("reported_best_validation_loss", math.nan)),
        fitted.best_validation_loss,
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        raise ValueError("checkpoint selection metadata differs from calibration metrics")

    output.mkdir(parents=True)
    write_json(output / "resolved_config.json", dict(resolved_config))
    write_json(output / "environment.json", dict(environment))
    write_json(output / "dataset_manifest.json", dict(dataset_manifest))
    write_dataframe(output / "mnist_split_indices.csv.gz", split_indices)
    write_dataframe(output / "encoder_history.csv", fitted.history)
    write_dataframe(output / "primitive_diagnostics.csv.gz", diagnostics)
    write_json(output / "calibration_metrics.json", dict(metrics))
    write_json(output / "gate_report.json", dict(gate_report))

    checkpoint_root = output / "checkpoints"
    checkpoint_root.mkdir()
    checkpoint_path = checkpoint_root / f"seed-{calibration_seed}_encoder.pt"
    torch.save(
        {
            "model_type": "PairTransitionEncoder",
            "calibration_seed": calibration_seed,
            "training_horizon": {
                "max_epochs": max_epochs,
                "patience": patience,
            },
            "architecture": {
                "in_channels": fitted.encoder.in_channels,
                "max_angle": fitted.encoder.max_angle,
                "max_translation": fitted.encoder.max_translation,
            },
            "state_dict": {
                name: value.detach().cpu() for name, value in fitted.encoder.state_dict().items()
            },
            "best_epoch": fitted.best_epoch,
            "best_validation_loss": fitted.best_validation_loss,
        },
        checkpoint_path,
    )

    # Nothing may be written inside output after this inventory and sentinel.
    write_json(
        output / "COMPLETE.json",
        {
            "status": "complete",
            "gate_decision": gate_report["decision"],
            "calibration_seed": calibration_seed,
            "follow_up_amendment": FOLLOW_UP_AMENDMENT,
            "checkpoint": {
                "path": checkpoint_path.relative_to(output).as_posix(),
                "best_epoch": fitted.best_epoch,
                "best_validation_loss": fitted.best_validation_loss,
            },
            "files": integrity_inventory([output], relative_to=output),
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--seed", type=int, default=CALIBRATION_SEED)
    parser.add_argument("--device", default=None)
    parser.add_argument("--diagnostic-pairs-per-primitive", type=int, default=2_048)
    parser.add_argument("--download", action="store_true")
    arguments = parser.parse_args(argv)

    if arguments.output.exists():
        raise FileExistsError(f"refusing to overwrite existing calibration: {arguments.output}")
    repository = Path(__file__).resolve().parents[1]
    source_config = yaml.safe_load(arguments.config.read_text(encoding="utf-8"))
    requested_device = arguments.device or source_config["device"]
    device = resolve_device(requested_device)
    resolved_config = resolve_calibration_config(
        source_config,
        seed=arguments.seed,
        device=str(device),
        diagnostic_pairs_per_primitive=arguments.diagnostic_pairs_per_primitive,
    )
    environment = environment_manifest(repository=repository, config_path=arguments.config)
    validate_clean_calibration_environment(environment)

    # This loader instantiates torchvision MNIST with train=True exactly once and has no test field.
    partitions = load_mnist_train_validation(
        arguments.data_root,
        split_seed=SPLIT_SEED,
        train_size=TRAIN_SIZE,
        validation_size=VALIDATION_SIZE,
        download=arguments.download,
    )
    dataset_manifest = _dataset_manifest(partitions)
    split_indices = _split_index_table(partitions)
    vision = source_config["mnist"]
    rotation_range = tuple(
        math.radians(value) for value in vision["pair_train_rotation_range_degrees"]
    )
    translation_range = tuple(vision["pair_train_translation_range"])
    initial_translation_range = tuple(vision["encoder_initial_translation"])
    rotation_scale = math.radians(vision["rotation_loss_scale_degrees"])
    translation_scale = float(vision["translation_loss_scale"])

    ledger = repository / "artifacts" / "compute_ledger.csv"
    with ComputeInterval(
        ledger,
        "mnist_encoder_calibration",
        str(device),
        seed=arguments.seed,
        notes="validation-only gate; official MNIST test dataset not instantiated",
    ):
        fitted = train_pair_transition_encoder(
            partitions.train.images,
            partitions.validation.images,
            seed=arguments.seed,
            canvas_size=vision["canvas_size"],
            train_pairs_per_epoch=vision["train_pairs_per_epoch"],
            validation_pairs=vision["validation_pairs"],
            batch_size=vision["batch_size"],
            max_epochs=vision["max_epochs"],
            patience=vision["patience"],
            learning_rate=vision["learning_rate"],
            weight_decay=0.0,
            min_delta=0.0,
            rotation_range=rotation_range,
            translation_range=translation_range,
            initial_angle_range=(-math.pi, math.pi),
            initial_translation_range=initial_translation_range,
            rotation_scale=rotation_scale,
            translation_scale=translation_scale,
            device=device,
        )
        diagnostics = collect_primitive_diagnostics(
            fitted.encoder,
            partitions.validation.images,
            validation_base_indices=partitions.validation.base_indices,
            seed=arguments.seed,
            device=device,
            pairs_per_primitive=arguments.diagnostic_pairs_per_primitive,
            batch_size=vision["batch_size"],
            canvas_size=vision["canvas_size"],
            rotation_range=rotation_range,
            translation_range=translation_range,
            initial_translation_range=initial_translation_range,
            rotation_scale=rotation_scale,
            translation_scale=translation_scale,
        )

    metrics = summarize_calibration(
        fitted.history,
        diagnostics,
        reported_best_epoch=fitted.best_epoch,
        reported_best_validation_loss=fitted.best_validation_loss,
        max_epochs=vision["max_epochs"],
    )
    gate_report = evaluate_calibration_gates(metrics)
    write_completed_artifact(
        arguments.output,
        resolved_config=resolved_config,
        environment=environment,
        dataset_manifest=dataset_manifest,
        split_indices=split_indices,
        fitted=fitted,
        diagnostics=diagnostics,
        metrics=metrics,
        gate_report=gate_report,
    )
    print(f"calibration decision: {gate_report['decision']}")
    print(f"artifact: {arguments.output.resolve()}")
    return 0 if gate_report["passed"] else 2


def _primitive_diagnostic_frame(
    primitive: str,
    validation_indices: torch.Tensor,
    official_validation_indices: torch.Tensor,
    source_images: torch.Tensor,
    previous_frames: torch.Tensor,
    next_frames: torch.Tensor,
    targets: torch.Tensor,
    initial_poses: torch.Tensor,
    predictions: torch.Tensor,
    *,
    canvas_size: int,
    rotation_scale: float,
    translation_scale: float,
    max_angle: float,
    max_translation: float,
) -> pd.DataFrame:
    target_angles, target_translations = angle_translation(targets)
    predicted_angles, predicted_translations = angle_translation(predictions)
    angle_residual = torch.atan2(
        torch.sin(predicted_angles - target_angles),
        torch.cos(predicted_angles - target_angles),
    )
    rotation_error = angle_residual.square() / rotation_scale**2
    translation_error = (predicted_translations - target_translations).square().sum(
        dim=-1
    ) / translation_scale**2
    initial_translations = initial_poses[:, 2:4]
    initial_radius = torch.linalg.vector_norm(initial_translations, dim=-1)

    if primitive == "rotation":
        main_error = rotation_error
        cross_talk = predicted_translations.square().sum(dim=-1) / translation_scale**2
        identity_error = target_angles.square() / rotation_scale**2
        direction_score = (torch.sign(predicted_angles) == torch.sign(target_angles)).to(
            torch.float32
        )
    elif primitive == "translation":
        main_error = translation_error
        cross_talk = predicted_angles.square() / rotation_scale**2
        identity_error = target_translations.square().sum(dim=-1) / translation_scale**2
        target_norm = torch.linalg.vector_norm(target_translations, dim=-1)
        predicted_norm = torch.linalg.vector_norm(predicted_translations, dim=-1)
        direction_score = (predicted_translations * target_translations).sum(dim=-1) / (
            predicted_norm * target_norm
        ).clamp_min(1e-12)
    else:
        raise ValueError(f"unsupported primitive {primitive!r}")

    source_mass = pad_to_canvas(source_images, canvas_size).sum(dim=(-3, -2, -1)).clamp_min(1e-12)
    previous_mass = previous_frames.sum(dim=(-3, -2, -1)) / source_mass
    next_mass = next_frames.sum(dim=(-3, -2, -1)) / source_mass
    saturation_bound = GATE_SPECIFICATION["output_saturation_fraction"]["bound_fraction"]
    saturated = (predicted_angles.abs() > saturation_bound * max_angle) | (
        predicted_translations.abs() > saturation_bound * max_translation
    ).any(dim=-1)

    return pd.DataFrame(
        {
            "primitive": primitive,
            "pair_id": np.arange(len(targets), dtype=np.int64),
            "validation_index": validation_indices.numpy(),
            "official_validation_index": official_validation_indices.numpy(),
            "initial_tx": initial_translations[:, 0].numpy(),
            "initial_ty": initial_translations[:, 1].numpy(),
            "initial_radius": initial_radius.numpy(),
            "target_angle_rad": target_angles.numpy(),
            "target_tx": target_translations[:, 0].numpy(),
            "target_ty": target_translations[:, 1].numpy(),
            "predicted_angle_rad": predicted_angles.numpy(),
            "predicted_tx": predicted_translations[:, 0].numpy(),
            "predicted_ty": predicted_translations[:, 1].numpy(),
            "rotation_normalized_squared_error": rotation_error.numpy(),
            "translation_normalized_squared_error": translation_error.numpy(),
            "main_normalized_squared_error": main_error.numpy(),
            "cross_talk_normalized_squared_error": cross_talk.numpy(),
            "identity_main_normalized_squared_error": identity_error.numpy(),
            "direction_score": direction_score.numpy(),
            "previous_retained_mass": previous_mass.numpy(),
            "next_retained_mass": next_mass.numpy(),
            "minimum_retained_mass": torch.minimum(previous_mass, next_mass).numpy(),
            "saturated": saturated.numpy(),
        }
    )


def _dataset_manifest(partitions: MNISTTrainValidation) -> dict[str, Any]:
    return {
        "dataset": "torchvision.datasets.MNIST",
        "official_partitions_instantiated": ["train"],
        "split_seed": SPLIT_SEED,
        "train_examples": len(partitions.train),
        "validation_examples": len(partitions.validation),
        "train_base_indices_sha256": _tensor_sha256(partitions.train.base_indices),
        "validation_base_indices_sha256": _tensor_sha256(partitions.validation.base_indices),
        "train_labels_sha256": _tensor_sha256(partitions.train.labels),
        "validation_labels_sha256": _tensor_sha256(partitions.validation.labels),
        "train_images_sha256": _tensor_sha256(partitions.train.images),
        "validation_images_sha256": _tensor_sha256(partitions.validation.images),
        "train_images_shape": list(partitions.train.images.shape),
        "validation_images_shape": list(partitions.validation.images.shape),
        "train_images_dtype": str(partitions.train.images.dtype),
        "validation_images_dtype": str(partitions.validation.images.dtype),
    }


def _split_index_table(partitions: MNISTTrainValidation) -> pd.DataFrame:
    """Bind every calibration subset position to its official MNIST train example."""

    frames = []
    for subset, partition in (
        ("train", partitions.train),
        ("validation", partitions.validation),
    ):
        frames.append(
            pd.DataFrame(
                {
                    "subset": subset,
                    "subset_index": np.arange(len(partition), dtype=np.int64),
                    "official_partition": partition.official_partition,
                    "official_index": partition.base_indices.detach().cpu().numpy(),
                    "digit_label": partition.labels.detach().cpu().numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def validate_clean_calibration_environment(environment: Mapping[str, Any]) -> None:
    """Reject uncommitted changes to software or configuration used by calibration."""

    status = environment.get("git_status_porcelain")
    if not isinstance(status, str):
        raise ValueError("cannot verify clean calibration inputs: git status is unavailable")

    protected_paths: set[str] = set()
    protected_prefixes = ("configs/", "scripts/", "src/", "tests/")
    for line in status.splitlines():
        if len(line) < 4:
            raise ValueError(f"cannot parse git status entry: {line!r}")
        status_path = line[3:]
        for candidate in status_path.split(" -> "):
            normalized = candidate.strip().strip('"').removeprefix("./")
            if normalized == "pyproject.toml" or normalized.startswith(protected_prefixes):
                protected_paths.add(normalized)

    if protected_paths:
        formatted_paths = ", ".join(sorted(protected_paths))
        raise ValueError(f"uncommitted calibration inputs: {formatted_paths}")


def _tensor_sha256(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
