from __future__ import annotations

import csv
import importlib.util
from pathlib import Path


def _load_verifier():
    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_references.py"
    spec = importlib.util.spec_from_file_location("verify_references", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_audit(path: Path, *, key: str, url: str = "https://example.org/source") -> None:
    fields = (
        "key",
        "title",
        "authors",
        "year",
        "venue",
        "identifier",
        "verification_url",
        "verification_authority",
        "verified_on",
        "notes",
    )
    with path.open("w", encoding="utf-8", newline="") as audit_file:
        writer = csv.DictWriter(audit_file, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "key": key,
                "title": "A checked source",
                "authors": "A. Author",
                "year": "2026",
                "venue": "Test venue",
                "identifier": "test:1",
                "verification_url": url,
                "verification_authority": "Publisher",
                "verified_on": "2026-08-11",
                "notes": "Metadata checked manually.",
            }
        )


def test_accepts_matching_complete_https_records(tmp_path: Path) -> None:
    verifier = _load_verifier()
    bib_path = tmp_path / "refs.bib"
    audit_path = tmp_path / "audit.csv"
    bib_path.write_text(
        "@article{checked,\n  title={A checked source},\n  url={https://example.org/source}\n}\n",
        encoding="utf-8",
    )
    _write_audit(audit_path, key="checked")

    assert verifier.verify_references(bib_path, audit_path, minimum=1) == []


def test_reports_key_mismatch_and_insecure_urls(tmp_path: Path) -> None:
    verifier = _load_verifier()
    bib_path = tmp_path / "refs.bib"
    audit_path = tmp_path / "audit.csv"
    bib_path.write_text(
        "@article{bib_only,\n  title={A checked source},\n  url={http://example.org/source}\n}\n",
        encoding="utf-8",
    )
    _write_audit(audit_path, key="audit_only", url="http://example.org/source")

    failures = verifier.verify_references(bib_path, audit_path, minimum=1)

    assert any("does not use an HTTPS URL" in failure for failure in failures)
    assert any(failure == "keys present only in BibTeX: bib_only" for failure in failures)
    assert any(failure == "keys present only in audit CSV: audit_only" for failure in failures)
