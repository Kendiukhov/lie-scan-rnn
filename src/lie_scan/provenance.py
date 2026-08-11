"""Small provenance and integrity helpers for immutable experiment artifacts."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import pandas as pd
import torch


def sha256_file(path: str | Path) -> str:
    """Return the hexadecimal SHA-256 digest of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def environment_manifest(
    *,
    repository: str | Path,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Capture the software, hardware, configuration, and revision used by a run."""

    repository_path = Path(repository).resolve()
    packages = {}
    for name in ("torch", "torchvision", "numpy", "scipy", "pandas", "matplotlib", "pyyaml"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    manifest: dict[str, Any] = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "torch_mps_available": torch.backends.mps.is_available(),
        "torch_cuda_available": torch.cuda.is_available(),
        "git_revision": _git_output(repository_path, "rev-parse", "HEAD"),
        "git_status_porcelain": _git_output(repository_path, "status", "--porcelain"),
        "command": sys.argv,
    }
    if config_path is not None:
        resolved_config = Path(config_path).resolve()
        manifest["config_path"] = str(resolved_config)
        manifest["config_sha256"] = sha256_file(resolved_config)
    return manifest


def write_json(path: str | Path, value: Mapping[str, Any] | list[Any]) -> None:
    """Atomically write stable, indented JSON."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _atomic_text_write(destination, json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_dataframe(path: str | Path, frame: pd.DataFrame) -> None:
    """Atomically write a CSV or gzip-compressed CSV according to the suffix."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    suffix = ".csv.gz" if destination.name.endswith(".csv.gz") else ".csv"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=suffix,
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def integrity_inventory(
    roots: Iterable[str | Path],
    *,
    relative_to: str | Path,
) -> list[dict[str, str | int]]:
    """Return sorted sizes and hashes for all regular files under the requested roots."""

    base = Path(relative_to).resolve()
    files: set[Path] = set()
    for root in roots:
        resolved = Path(root).resolve()
        if resolved.is_file():
            files.add(resolved)
        elif resolved.is_dir():
            files.update(path for path in resolved.rglob("*") if path.is_file())
    records = []
    for path in sorted(files):
        records.append(
            {
                "path": str(path.relative_to(base)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return records


@dataclass
class ComputeInterval(AbstractContextManager["ComputeInterval"]):
    """Append one accelerator-assigned wall-clock interval to a CSV ledger."""

    ledger_path: Path
    task: str
    device: str
    seed: int | None = None
    notes: str = ""

    def __enter__(self) -> Self:
        self._started_wall = time.perf_counter()
        self._started_utc = datetime.now(UTC)
        self._status = "running"
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        del exc_value, traceback
        ended = datetime.now(UTC)
        elapsed = time.perf_counter() - self._started_wall
        status = "completed" if exc_type is None else "failed"
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        exists = self.ledger_path.exists()
        with self.ledger_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "task",
                    "seed",
                    "device",
                    "started_at_utc",
                    "ended_at_utc",
                    "wall_seconds",
                    "status",
                    "notes",
                ],
                lineterminator="\n",
            )
            if not exists:
                writer.writeheader()
            writer.writerow(
                {
                    "task": self.task,
                    "seed": "" if self.seed is None else self.seed,
                    "device": self.device,
                    "started_at_utc": self._started_utc.isoformat(),
                    "ended_at_utc": ended.isoformat(),
                    "wall_seconds": f"{elapsed:.6f}",
                    "status": status,
                    "notes": self.notes,
                }
            )
        return False


def _atomic_text_write(destination: Path, content: str) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _git_output(repository: Path, *arguments: str) -> str | None:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None
