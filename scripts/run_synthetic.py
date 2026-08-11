#!/usr/bin/env python3
"""Run the frozen synthetic SE(2) study and write immutable, auditable artifacts."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch
import yaml

from lie_scan.metrics import landmark_rmse, per_sequence_pose_metrics
from lie_scan.provenance import (
    ComputeInterval,
    environment_manifest,
    integrity_inventory,
    write_dataframe,
    write_json,
)
from lie_scan.scan import (
    bch2_prefix,
    factorized_prefix,
    lie_additive_prefix,
    parallel_prefix,
    serial_prefix,
)
from lie_scan.synthetic import (
    VelocityRegime,
    adjacent_rotation_translation_swap,
    sample_repeated_word_batch,
)
from lie_scan.synthetic_experiment import (
    LEARNED_METHODS,
    candidate_grid,
    resolve_device,
    run_synthetic_experiment,
)

ANALYTIC_AGGREGATORS = {
    "lie_scan": parallel_prefix,
    "serial": serial_prefix,
    "factorized": factorized_prefix,
    "lie_additive": lie_additive_prefix,
    "bch2": bch2_prefix,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()

    if arguments.output.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {arguments.output}")
    repository = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(arguments.config.read_text(encoding="utf-8"))
    synthetic = config["synthetic"]
    gru = synthetic["gru"]
    device = str(resolve_device(arguments.device or config["device"]))

    train_sequences = 256 if arguments.smoke else synthetic["train_sequences"]
    validation_sequences = 64 if arguments.smoke else synthetic["validation_sequences"]
    test_sequences = 32 if arguments.smoke else synthetic["test_sequences"]
    max_epochs = 2 if arguments.smoke else gru["max_epochs"]
    patience = 2 if arguments.smoke else gru["patience"]
    hidden_sizes = [32] if arguments.smoke else gru["hidden_sizes"]
    learning_rates = [gru["learning_rates"][-1]] if arguments.smoke else gru["learning_rates"]
    seeds = [config["seeds"][0]] if arguments.smoke else config["seeds"]
    evaluation_lengths = [6, 12] if arguments.smoke else synthetic["test_lengths"]

    candidates = candidate_grid(
        hidden_sizes,
        learning_rates,
        batch_size=gru["batch_size"],
        max_epochs=max_epochs,
        patience=patience,
    )
    velocity_regimes = {
        "train": VelocityRegime(
            tuple(synthetic["train_rotation_degrees"]),
            tuple(synthetic["train_translation"]),
        ),
        "interpolation": VelocityRegime(
            tuple(synthetic["interpolation_rotation_degrees"]),
            tuple(synthetic["interpolation_translation"]),
        ),
        "extrapolation": VelocityRegime(
            tuple(synthetic["extrapolation_rotation_degrees"]),
            tuple(synthetic["extrapolation_translation"]),
        ),
    }
    manifest = environment_manifest(repository=repository, config_path=arguments.config)
    arguments.output.mkdir(parents=True)
    write_json(
        arguments.output / "resolved_config.json",
        {
            "source_config": config,
            "runtime": {
                "smoke": arguments.smoke,
                "device": device,
                "dtype": config["dtype"],
                "seeds": list(seeds),
                "train_sequences": train_sequences,
                "validation_sequences": validation_sequences,
                "test_sequences_per_condition": test_sequences,
                "evaluation_sequence_lengths": list(evaluation_lengths),
                "candidate_configs": [asdict(candidate) for candidate in candidates],
                "velocity_regimes": {
                    name: asdict(regime) for name, regime in velocity_regimes.items()
                },
            },
        },
    )
    ledger = repository / "artifacts" / "compute_ledger.csv"
    with ComputeInterval(
        ledger,
        "synthetic_smoke" if arguments.smoke else "synthetic_final",
        str(device),
        notes=f"seeds={list(seeds)}",
    ):
        experiment = run_synthetic_experiment(
            candidate_configs=candidates,
            seeds=seeds,
            train_sequences=train_sequences,
            validation_sequences=validation_sequences,
            test_sequences=test_sequences,
            train_num_words=tuple(length // 6 for length in synthetic["train_lengths"]),
            evaluation_sequence_lengths=evaluation_lengths,
            device=device,
            dtype=config["dtype"],
            evaluation_batch_size=gru["batch_size"],
            training_magnitude_jitter_fraction=synthetic["training_magnitude_jitter_fraction"],
            velocity_regimes=velocity_regimes,
        )
        adjacent_swap = evaluate_adjacent_swaps(
            experiment.models,
            seeds=seeds,
            sequence_lengths=evaluation_lengths,
            sequences_per_condition=test_sequences,
            velocity_regimes=velocity_regimes,
        )

    write_dataframe(arguments.output / "per_sequence.csv.gz", experiment.records)
    write_dataframe(arguments.output / "adjacent_swap.csv.gz", adjacent_swap)
    write_dataframe(arguments.output / "training_metadata.csv", experiment.training_metadata)
    write_dataframe(arguments.output / "training_history.csv.gz", experiment.history)
    write_json(
        arguments.output / "selected_configs.json",
        [
            {"seed": seed, "model": model, **asdict(selected)}
            for (seed, model), selected in sorted(experiment.selected_configs.items())
        ],
    )
    write_json(arguments.output / "environment.json", manifest)

    # Keep fitted weights inside the immutable run so COMPLETE.json covers them.
    checkpoint_root = arguments.output / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    for (seed, model_name), model in experiment.models.items():
        torch.save(model.state_dict(), checkpoint_root / f"seed-{seed}_{model_name}.pt")

    write_json(
        arguments.output / "COMPLETE.json",
        {
            "status": "complete",
            "files": integrity_inventory([arguments.output], relative_to=arguments.output),
        },
    )

    primary = experiment.records.loc[
        (experiment.records["condition"] == "joint") & (experiment.records["sequence_length"] == 24)
    ]
    if not primary.empty:
        print(
            primary.groupby(["seed", "method"])["final_landmark_rmse"]
            .mean()
            .unstack("method")
            .to_string()
        )


def evaluate_adjacent_swaps(
    models: dict[tuple[int, str], torch.nn.Module],
    *,
    seeds: list[int] | tuple[int, ...],
    sequence_lengths: list[int] | tuple[int, ...],
    sequences_per_condition: int,
    velocity_regimes: dict[str, VelocityRegime],
) -> pd.DataFrame:
    """Evaluate paired programs that differ by one local mixed-generator swap per word."""

    frames: list[pd.DataFrame] = []
    for seed in seeds:
        learned = {name: models[(seed, name)] for name in LEARNED_METHODS}
        model_device = next(next(iter(learned.values())).parameters()).device
        for length in sequence_lengths:
            if length % 6:
                continue
            for regime_index, regime in enumerate(("train", "extrapolation")):
                sample_seed = seed * 1_000_003 + length * 10_007 + regime_index
                original = sample_repeated_word_batch(
                    sequences_per_condition,
                    length // 6,
                    parity="even",
                    velocity_regime=velocity_regimes[regime],
                    seed=sample_seed,
                )
                swapped, _ = adjacent_rotation_translation_swap(
                    original,
                    seed=sample_seed + 1,
                )
                links = original.links.to(device=model_device, dtype=torch.float32)
                swapped_links = swapped.links.to(device=model_device, dtype=torch.float32)
                targets = original.targets.to(device=model_device, dtype=torch.float32)
                swapped_targets = swapped.targets.to(device=model_device, dtype=torch.float32)
                with torch.inference_mode():
                    predictions = {
                        **{
                            name: (operation(links), operation(swapped_links))
                            for name, operation in ANALYTIC_AGGREGATORS.items()
                        },
                        **{
                            name: (model(links), model(swapped_links))
                            for name, model in learned.items()
                        },
                    }
                    target_gap = landmark_rmse(targets[:, -1], swapped_targets[:, -1])
                    for method, (prediction, swapped_prediction) in predictions.items():
                        original_error = per_sequence_pose_metrics(prediction, targets)[
                            "final_landmark_rmse"
                        ]
                        swapped_error = per_sequence_pose_metrics(
                            swapped_prediction,
                            swapped_targets,
                        )["final_landmark_rmse"]
                        predicted_gap = landmark_rmse(
                            prediction[:, -1],
                            swapped_prediction[:, -1],
                        )
                        frames.append(
                            pd.DataFrame(
                                {
                                    "seed": seed,
                                    "sample_seed": sample_seed,
                                    "sequence_id": range(sequences_per_condition),
                                    "sequence_length": length,
                                    "velocity_regime": regime,
                                    "method": method,
                                    "target_pair_gap": target_gap.cpu().numpy(),
                                    "predicted_pair_gap": predicted_gap.cpu().numpy(),
                                    "pair_gap_abs_error": (predicted_gap - target_gap)
                                    .abs()
                                    .cpu()
                                    .numpy(),
                                    "original_final_landmark_rmse": (original_error.cpu().numpy()),
                                    "swapped_final_landmark_rmse": (swapped_error.cpu().numpy()),
                                }
                            )
                        )
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    main()
