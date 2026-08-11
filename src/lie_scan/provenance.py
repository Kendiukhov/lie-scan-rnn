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
from collections.abc import Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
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
            files.update(
                path
                for path in resolved.rglob("*")
                if path.is_file() and not _is_platform_metadata(path)
            )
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


def validate_complete_artifact(
    root: str | Path,
    *,
    required_files: Sequence[str],
) -> dict[str, Any]:
    """Verify a completion sentinel and every file digest before analysis."""

    artifact_root = Path(root)
    sentinel = artifact_root / "COMPLETE.json"
    if not sentinel.is_file():
        raise ValueError(f"artifact has no completion sentinel: {sentinel}")
    try:
        report = json.loads(sentinel.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid completion sentinel: {sentinel}") from error
    if report.get("status") != "complete" or not isinstance(report.get("files"), list):
        raise ValueError("completion sentinel must have status='complete' and a file inventory")
    declared_records = report["files"]
    if any(
        not isinstance(record, dict)
        or not isinstance(record.get("path"), str)
        or not isinstance(record.get("bytes"), int)
        or not isinstance(record.get("sha256"), str)
        for record in declared_records
    ):
        raise ValueError("completion sentinel contains malformed file records")
    declared = {record["path"]: record for record in declared_records}
    if len(declared) != len(declared_records):
        raise ValueError("completion sentinel contains duplicate file paths")
    missing_required = set(required_files) - set(declared)
    if missing_required:
        raise ValueError(f"completion sentinel omits required files: {sorted(missing_required)}")

    actual_paths = {
        str(path.relative_to(artifact_root))
        for path in artifact_root.rglob("*")
        if path.is_file() and path != sentinel and not _is_platform_metadata(path)
    }
    if actual_paths != set(declared):
        raise ValueError(
            "artifact files differ from completion sentinel; "
            f"missing={sorted(set(declared) - actual_paths)}, "
            f"extra={sorted(actual_paths - set(declared))}"
        )
    for relative_path, record in declared.items():
        path = artifact_root / relative_path
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"file size mismatch for {relative_path}")
        if sha256_file(path) != record["sha256"]:
            raise ValueError(f"file digest mismatch for {relative_path}")
    return report


def validate_result_table(
    frame: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    expected_groups: Iterable[tuple[Any, ...]],
    rows_per_group: int,
    key_columns: Sequence[str],
    finite_columns: Sequence[str],
    pairing_columns: Sequence[str] = (),
    pair_member_columns: Sequence[str] = (),
    expected_pair_members: Iterable[tuple[Any, ...]] = (),
    shared_columns: Sequence[str] = (),
) -> dict[str, int]:
    """Fail closed when a tidy result table is incomplete, duplicated, or unpaired.

    ``expected_groups`` encodes every protocol cell, while ``key_columns`` identifies one unique
    observation.  ``shared_columns`` must be constant inside each ``pairing_columns`` group; this
    catches comparisons that silently use different sampled sequences or metadata across methods.
    """

    if (
        isinstance(rows_per_group, bool)
        or not isinstance(rows_per_group, int)
        or rows_per_group < 1
    ):
        raise ValueError("rows_per_group must be a positive integer")
    expected = set(expected_groups)
    if not expected:
        raise ValueError("expected_groups must not be empty")
    if any(len(group) != len(group_columns) for group in expected):
        raise ValueError("every expected group must match group_columns")
    required = {
        *group_columns,
        *key_columns,
        *finite_columns,
        *pairing_columns,
        *pair_member_columns,
        *shared_columns,
    }
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f"result table is missing columns: {sorted(missing_columns)}")
    if frame.empty:
        raise ValueError("result table must not be empty")
    if frame[list(key_columns)].isna().any().any():
        raise ValueError("result keys must not contain null values")
    duplicate_mask = frame.duplicated(list(key_columns), keep=False)
    if duplicate_mask.any():
        raise ValueError(f"duplicate result keys: {int(duplicate_mask.sum())} rows")

    actual = set(frame[list(group_columns)].itertuples(index=False, name=None))
    missing_groups = expected - actual
    extra_groups = actual - expected
    if missing_groups or extra_groups:
        raise ValueError(
            f"result groups differ from protocol; missing groups={sorted(missing_groups)!r}, "
            f"extra groups={sorted(extra_groups)!r}"
        )
    group_sizes = frame.groupby(list(group_columns), dropna=False, observed=True).size()
    bad_sizes = group_sizes[group_sizes != rows_per_group]
    if not bad_sizes.empty:
        raise ValueError(
            "result groups have incorrect row counts: "
            f"{bad_sizes.head(10).to_dict()} (expected {rows_per_group})"
        )

    try:
        numeric_values = frame[list(finite_columns)].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("finite metric columns must be numeric") from error
    if not np.isfinite(numeric_values).all():
        raise ValueError("result metric columns contain null or non-finite values")

    paired_units = 0
    if pairing_columns:
        paired = frame.groupby(list(pairing_columns), dropna=False, observed=True)
        paired_units = paired.ngroups
        expected_members = set(expected_pair_members)
        if bool(pair_member_columns) != bool(expected_members):
            raise ValueError(
                "pair_member_columns and expected_pair_members must be supplied together"
            )
        if expected_members:
            if any(len(member) != len(pair_member_columns) for member in expected_members):
                raise ValueError("every expected pair member must match pair_member_columns")
            actual_members = set(
                frame[list(pair_member_columns)].itertuples(index=False, name=None)
            )
            if actual_members != expected_members:
                raise ValueError(
                    "global paired member set differs from protocol; "
                    f"expected={sorted(expected_members)!r}, actual={sorted(actual_members)!r}"
                )
            pair_member_keys = [*pairing_columns, *pair_member_columns]
            if frame.duplicated(pair_member_keys, keep=False).any():
                raise ValueError("duplicate paired members within a pairing unit")
            member_counts = paired.size()
            if not member_counts.eq(len(expected_members)).all():
                raise ValueError(
                    "paired member set is incomplete for "
                    f"{int(member_counts.ne(len(expected_members)).sum())} pairing units"
                )
        if shared_columns:
            uniqueness = paired[list(shared_columns)].nunique(dropna=False)
            mismatched = uniqueness.gt(1).any(axis=1)
            if mismatched.any():
                raise ValueError(
                    f"paired metadata are not shared in {int(mismatched.sum())} paired units"
                )
    elif shared_columns:
        raise ValueError("shared_columns require pairing_columns")

    return {
        "rows": len(frame),
        "groups": len(actual),
        "paired_units": paired_units,
    }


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


def _is_platform_metadata(path: Path) -> bool:
    return path.name.startswith("._") or path.name == ".DS_Store"


def _git_output(repository: Path, *arguments: str) -> str | None:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None
