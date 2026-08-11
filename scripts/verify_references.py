#!/usr/bin/env python3
"""Validate the one-to-one audited bibliography used by the manuscript."""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

BIB_ENTRY_PATTERN = re.compile(r"(?m)^@\w+\s*\{\s*([^,\s]+)\s*,")
BIB_URL_PATTERN = re.compile(r"(?mi)^\s*url\s*=\s*\{([^}]*)\}")
REQUIRED_AUDIT_FIELDS = (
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


def _is_https_url(value: str) -> bool:
    parsed = urlsplit(value)
    return parsed.scheme == "https" and bool(parsed.netloc)


def _duplicates(values: list[str]) -> list[str]:
    return sorted(value for value, count in Counter(values).items() if count > 1)


def verify_references(bib_path: Path, audit_path: Path, minimum: int = 30) -> list[str]:
    """Return human-readable validation failures, or an empty list when valid."""
    failures: list[str] = []
    bib_text = bib_path.read_text(encoding="utf-8")
    entry_matches = list(BIB_ENTRY_PATTERN.finditer(bib_text))
    bib_keys = [match.group(1) for match in entry_matches]

    if len(bib_keys) < minimum:
        failures.append(f"BibTeX contains {len(bib_keys)} entries; at least {minimum} are required")
    if duplicate_bib_keys := _duplicates(bib_keys):
        failures.append(f"duplicate BibTeX keys: {', '.join(duplicate_bib_keys)}")

    for index, match in enumerate(entry_matches):
        block_end = entry_matches[index + 1].start() if index + 1 < len(entry_matches) else None
        entry_block = bib_text[match.start() : block_end]
        url_match = BIB_URL_PATTERN.search(entry_block)
        if url_match is None:
            failures.append(f"BibTeX entry {match.group(1)!r} has no URL field")
        elif not _is_https_url(url_match.group(1).strip()):
            failures.append(f"BibTeX entry {match.group(1)!r} does not use an HTTPS URL")

    with audit_path.open(encoding="utf-8", newline="") as audit_file:
        reader = csv.DictReader(audit_file)
        fieldnames = reader.fieldnames or []
        missing_columns = [field for field in REQUIRED_AUDIT_FIELDS if field not in fieldnames]
        if missing_columns:
            failures.append(f"audit CSV is missing columns: {', '.join(missing_columns)}")
        rows = list(reader)

    audit_keys: list[str] = []
    for row_number, row in enumerate(rows, start=2):
        empty_fields = [
            field for field in REQUIRED_AUDIT_FIELDS if not (row.get(field) or "").strip()
        ]
        if empty_fields:
            failures.append(f"audit row {row_number} has empty fields: {', '.join(empty_fields)}")
        key = (row.get("key") or "").strip()
        if key:
            audit_keys.append(key)
        verification_url = (row.get("verification_url") or "").strip()
        if verification_url and not _is_https_url(verification_url):
            failures.append(f"audit row {row_number} does not use an HTTPS verification URL")

    if len(rows) < minimum:
        failures.append(f"audit CSV contains {len(rows)} rows; at least {minimum} are required")
    if duplicate_audit_keys := _duplicates(audit_keys):
        failures.append(f"duplicate audit keys: {', '.join(duplicate_audit_keys)}")

    only_in_bib = sorted(set(bib_keys) - set(audit_keys))
    only_in_audit = sorted(set(audit_keys) - set(bib_keys))
    if only_in_bib:
        failures.append(f"keys present only in BibTeX: {', '.join(only_in_bib)}")
    if only_in_audit:
        failures.append(f"keys present only in audit CSV: {', '.join(only_in_audit)}")
    return failures


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bib", type=Path, default=repository / "paper" / "refs.bib")
    parser.add_argument(
        "--audit",
        type=Path,
        default=repository / "references" / "reference_audit.csv",
    )
    parser.add_argument("--minimum", type=int, default=30)
    arguments = parser.parse_args()

    failures = verify_references(arguments.bib, arguments.audit, arguments.minimum)
    if failures:
        for failure in failures:
            print(f"ERROR: {failure}")
        raise SystemExit(1)

    with arguments.audit.open(encoding="utf-8", newline="") as audit_file:
        reference_count = sum(1 for _ in csv.DictReader(audit_file))
    print(f"Verified {reference_count} one-to-one audited references.")


if __name__ == "__main__":
    main()
