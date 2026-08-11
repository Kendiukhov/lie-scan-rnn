# Contributing

Contributions that improve correctness, reproducibility, or clarity are welcome. Please keep
changes narrow: this repository is a controlled research artifact, and unplanned changes to the
experimental protocol can invalidate comparisons.

## Set up a development environment

Python 3.11--3.13 is supported. Python 3.12 is the reference development version.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Before opening a pull request

Run the same checks as continuous integration:

```bash
ruff check src tests scripts
python scripts/verify_references.py
pytest -q
```

New numerical logic should include a focused test that fails before the implementation is added.
Tests must be deterministic and should run on CPU. Do not require a dataset download in the unit
test suite.

## Experimental changes

- Amend `docs/research_plan.md` before inspecting outcomes affected by a protocol change.
- Record seeds, hyperparameters, hardware, and elapsed accelerator time.
- Write each run to a new output directory. Experiment commands refuse to overwrite an existing
  run so that evidence is not silently replaced.
- Keep raw measurements separate from plotting and aggregation code.
- Report failed and negative-result runs; do not select seeds after seeing test performance.

## References

Every BibTeX entry in `paper/refs.bib` must have exactly one row in
`references/reference_audit.csv`. Use an authoritative HTTPS verification URL and populate every
audit field. Run `python scripts/verify_references.py` after editing either file.

## Code style and scope

Follow the existing plain PyTorch style, use descriptive names, and avoid abstractions that serve
only one call site. Do not reformat or refactor unrelated modules in the same change. Document the
scientific convention behind non-obvious mathematical code, especially multiplication order and
coordinate frames.
