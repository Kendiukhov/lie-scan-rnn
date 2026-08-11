"""Transparent timing harness for serial and tree-scan pose integration."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch

from lie_scan.audits import random_links
from lie_scan.scan import parallel_prefix, serial_prefix


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve ``auto`` to MPS, CUDA, or CPU in that order."""

    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def benchmark_scans(
    lengths: Sequence[int],
    *,
    batch_size: int = 128,
    repeats: int = 20,
    warmup: int = 3,
    device: str = "auto",
    dtype: torch.dtype = torch.float32,
    include_backward: bool = True,
    seed: int = 11,
) -> pd.DataFrame:
    """Benchmark matched scan/loop workloads and return one tidy row per timing block.

    Times include operation launch and synchronization but exclude input generation.  Each row is
    an independent timing block.  Medians and interquartile ranges should be computed downstream;
    individual measurements are retained to make the summary auditable.
    """

    if not lengths or any(length < 1 for length in lengths):
        raise ValueError("lengths must contain positive integers")
    if batch_size < 1 or repeats < 1 or warmup < 0:
        raise ValueError("batch_size/repeats must be positive and warmup nonnegative")
    target_device = resolve_device(device)
    if target_device.type == "mps" and dtype == torch.float64:
        raise ValueError("MPS does not support float64 tensors")

    records: list[dict[str, object]] = []
    implementations = {"serial": serial_prefix, "hillis_steele": parallel_prefix}
    directions = ("forward", "forward_backward") if include_backward else ("forward",)
    for length_index, length in enumerate(lengths):
        links = random_links(
            batch_size,
            int(length),
            seed=seed + length_index,
            dtype=dtype,
            device=target_device,
        )
        for implementation_name, operation in implementations.items():
            for direction in directions:
                for _ in range(warmup):
                    _timed_call(operation, links, backward=direction == "forward_backward")
                    _synchronize(target_device)
                for repeat in range(repeats):
                    _synchronize(target_device)
                    start = time.perf_counter_ns()
                    output = _timed_call(
                        operation,
                        links,
                        backward=direction == "forward_backward",
                    )
                    _synchronize(target_device)
                    elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000.0
                    # Materializing one scalar prevents a lazy backend from dropping the output.
                    checksum = float(output[..., -1, :].detach().sum().cpu())
                    records.append(
                        {
                            "implementation": implementation_name,
                            "direction": direction,
                            "length": int(length),
                            "batch_size": batch_size,
                            "repeat": repeat,
                            "elapsed_ms": elapsed_ms,
                            "checksum": checksum,
                            "device": str(target_device),
                            "dtype": str(dtype).removeprefix("torch."),
                            "parallel_depth": (
                                int(math.ceil(math.log2(length)))
                                if implementation_name == "hillis_steele"
                                else int(length)
                            ),
                            "work_factor": (
                                int(math.ceil(math.log2(length)))
                                if implementation_name == "hillis_steele"
                                else 1
                            ),
                        }
                    )
    return pd.DataFrame.from_records(records)


def summarize_benchmarks(records: pd.DataFrame) -> pd.DataFrame:
    """Return median and interquartile timing summaries for every matched condition."""

    required = {"implementation", "direction", "length", "batch_size", "elapsed_ms"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"benchmark records are missing columns: {sorted(missing)}")
    grouping = ["implementation", "direction", "length", "batch_size", "device", "dtype"]
    summary = (
        records.groupby(grouping, dropna=False)["elapsed_ms"]
        .agg(
            median_ms="median",
            q1_ms=lambda values: np.quantile(values, 0.25),
            q3_ms=lambda values: np.quantile(values, 0.75),
            blocks="count",
        )
        .reset_index()
    )
    return summary


def _timed_call(
    operation: object,
    links: torch.Tensor,
    *,
    backward: bool,
) -> torch.Tensor:
    if not callable(operation):
        raise TypeError("operation must be callable")
    if not backward:
        with torch.no_grad():
            return operation(links)
    differentiable_links = links.detach().clone().requires_grad_(True)
    output = operation(differentiable_links)
    output[..., -1, :].square().mean().backward()
    return output


def _synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
