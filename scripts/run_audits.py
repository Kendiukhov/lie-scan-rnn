#!/usr/bin/env python3
"""Run the pre-specified algebraic and rasterization audits."""

from __future__ import annotations

import argparse
from pathlib import Path

from lie_scan.audits import (
    order_swap_gap,
    rasterization_composition_audit,
    run_numerical_audit,
)
from lie_scan.provenance import ComputeInterval, environment_manifest, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--length", type=int, default=1024)
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {arguments.output}")
    arguments.output.mkdir(parents=True)
    repository = Path(__file__).resolve().parents[1]
    ledger = repository / "artifacts" / "compute_ledger.csv"
    with ComputeInterval(ledger, "algebra_and_raster_audits", "cpu", seed=arguments.seed):
        numerical = run_numerical_audit(
            seed=arguments.seed,
            batch_size=arguments.batch_size,
            length=arguments.length,
        )
        raster = rasterization_composition_audit(seed=arguments.seed)
        order_gap = order_swap_gap()
    write_json(arguments.output / "numerical_audit.json", numerical)
    write_json(arguments.output / "rasterization_audit.json", raster)
    write_json(arguments.output / "order_swap.json", {"rt_tr_translation_gap": order_gap})
    write_json(
        arguments.output / "environment.json",
        environment_manifest(repository=repository, config_path=arguments.config),
    )


if __name__ == "__main__":
    main()
