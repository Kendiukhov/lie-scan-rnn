#!/usr/bin/env python3
"""Benchmark serial and tree-structured `SE(2)` prefix implementations."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from lie_scan.benchmark import benchmark_scans, resolve_device, summarize_benchmarks
from lie_scan.provenance import (
    ComputeInterval,
    environment_manifest,
    integrity_inventory,
    write_dataframe,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[8, 16, 32, 64, 128, 256, 512, 1024, 2048],
    )
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {arguments.output}")
    repository = Path(__file__).resolve().parents[1]
    resolved_device = resolve_device(arguments.device)
    config = yaml.safe_load(arguments.config.read_text(encoding="utf-8"))
    manifest = environment_manifest(repository=repository, config_path=arguments.config)
    arguments.output.mkdir(parents=True)
    write_json(
        arguments.output / "resolved_config.json",
        {
            "source_config": config,
            "runtime": {
                "device": str(resolved_device),
                "dtype": "float32",
                "batch_size": arguments.batch_size,
                "repeats": arguments.repeats,
                "warmup": arguments.warmup,
                "lengths": arguments.lengths,
            },
        },
    )
    ledger = repository / "artifacts" / "compute_ledger.csv"
    with ComputeInterval(ledger, "scan_benchmark", str(resolved_device)):
        records = benchmark_scans(
            arguments.lengths,
            batch_size=arguments.batch_size,
            repeats=arguments.repeats,
            warmup=arguments.warmup,
            device=str(resolved_device),
            dtype=torch.float32,
        )
    write_dataframe(arguments.output / "timing_blocks.csv", records)
    write_dataframe(arguments.output / "timing_summary.csv", summarize_benchmarks(records))
    write_json(
        arguments.output / "environment.json",
        manifest,
    )
    write_json(
        arguments.output / "COMPLETE.json",
        {
            "status": "complete",
            "files": integrity_inventory([arguments.output], relative_to=arguments.output),
        },
    )


if __name__ == "__main__":
    main()
