from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from lie_scan.provenance import (
    ComputeInterval,
    integrity_inventory,
    sha256_file,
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
