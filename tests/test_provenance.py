from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lie_scan.provenance import (
    ComputeInterval,
    integrity_inventory,
    sha256_file,
    validate_complete_artifact,
    validate_result_table,
    write_dataframe,
    write_json,
)


def test_atomic_writers_and_inventory(tmp_path: Path) -> None:
    write_json(tmp_path / "record.json", {"b": 2, "a": 1})
    write_dataframe(tmp_path / "values.csv.gz", pd.DataFrame({"x": [1, 2]}))
    assert json.loads((tmp_path / "record.json").read_text()) == {"a": 1, "b": 2}
    assert pd.read_csv(tmp_path / "values.csv.gz")["x"].tolist() == [1, 2]
    records = integrity_inventory([tmp_path], relative_to=tmp_path)
    assert {record["path"] for record in records} == {"record.json", "values.csv.gz"}
    assert all(len(str(record["sha256"])) == 64 for record in records)
    assert sha256_file(tmp_path / "record.json") == next(
        record["sha256"] for record in records if record["path"] == "record.json"
    )


def test_compute_interval_records_success_and_failure(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.csv"
    with ComputeInterval(ledger, "first", "cpu", seed=11):
        pass
    try:
        with ComputeInterval(ledger, "second", "mps"):
            raise RuntimeError("expected")
    except RuntimeError:
        pass
    records = pd.read_csv(ledger)
    assert records["status"].tolist() == ["completed", "failed"]
    assert (records["wall_seconds"] >= 0).all()


def test_result_validation_fails_closed_on_missing_duplicate_or_nonfinite_rows() -> None:
    valid = pd.DataFrame(
        {
            "seed": [11, 11, 11, 11],
            "condition": ["odd"] * 4,
            "method": ["scan", "scan", "baseline", "baseline"],
            "sequence_id": [0, 1, 0, 1],
            "sample_seed": [101] * 4,
            "metric": [0.0, 0.1, 1.0, 1.1],
        }
    )
    options = {
        "group_columns": ("seed", "condition", "method"),
        "expected_groups": {(11, "odd", "scan"), (11, "odd", "baseline")},
        "rows_per_group": 2,
        "key_columns": ("seed", "condition", "method", "sequence_id"),
        "finite_columns": ("metric",),
        "pairing_columns": ("seed", "condition", "sequence_id"),
        "pair_member_columns": ("method",),
        "expected_pair_members": {("scan",), ("baseline",)},
        "shared_columns": ("sample_seed",),
    }

    summary = validate_result_table(valid, **options)
    assert summary == {"rows": 4, "groups": 2, "paired_units": 2}

    with pytest.raises(ValueError, match="missing groups"):
        validate_result_table(valid.query("method == 'scan'"), **options)
    with pytest.raises(ValueError, match="duplicate result keys"):
        validate_result_table(pd.concat((valid, valid.iloc[[0]]), ignore_index=True), **options)
    nonfinite = valid.copy()
    nonfinite.loc[0, "metric"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        validate_result_table(nonfinite, **options)
    mismatched = valid.copy()
    mismatched.loc[0, "sample_seed"] = 999
    with pytest.raises(ValueError, match="not shared"):
        validate_result_table(mismatched, **options)
    disjoint = valid.copy()
    disjoint.loc[disjoint["method"] == "baseline", "sequence_id"] += 2
    with pytest.raises(ValueError, match="paired member set"):
        validate_result_table(disjoint, **options)


def test_complete_artifact_verifies_declared_files_and_hashes(tmp_path: Path) -> None:
    write_json(tmp_path / "resolved_config.json", {"runtime": {"smoke": False}})
    write_dataframe(tmp_path / "records.csv", pd.DataFrame({"value": [1.0]}))
    write_json(
        tmp_path / "COMPLETE.json",
        {
            "status": "complete",
            "files": integrity_inventory([tmp_path], relative_to=tmp_path),
        },
    )

    report = validate_complete_artifact(
        tmp_path,
        required_files=("resolved_config.json", "records.csv"),
    )
    assert report["status"] == "complete"

    (tmp_path / "records.csv").write_text("value\n2.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        validate_complete_artifact(
            tmp_path,
            required_files=("resolved_config.json", "records.csv"),
        )
