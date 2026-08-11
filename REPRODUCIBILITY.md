# Reproducibility

This repository separates algebraic guarantees, numerical audits, learned-model experiments, and
figure generation. Exact statements concern the group law; image interpolation and learned motion
estimation introduce additional error and must be evaluated separately.

## Reference environment

- Python 3.12 (supported range: 3.11--3.13)
- PyTorch 2.5 or newer
- CPU for correctness tests and float64 numerical audits
- Apple Metal, CUDA, or CPU for learned-model experiments and timing measurements

Create an isolated environment from the declared dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Record the Python and package versions used for an evidential run:

```bash
python --version
python -m pip freeze > artifacts/environment-lock.txt
```

The generated run manifests additionally record platform, package, configuration, and Git revision
metadata. `artifacts/environment-lock.txt` is a local provenance aid; only add it to a release when
the environment is the one used for the reported results.

## Validate the artifact

The following commands require no downloaded dataset:

```bash
ruff check src tests scripts
python scripts/verify_references.py
pytest -q
```

The reference check verifies that the audited bibliography has at least 30 unique sources, that
BibTeX and audit keys agree exactly, and that all recorded source links use HTTPS.

## Re-run algebraic and rasterization audits

Each command writes to a fresh directory and records its interval in
`artifacts/compute_ledger.csv`:

```bash
python scripts/run_audits.py \
  --output artifacts/runs/algebra_audit_reproduction \
  --config configs/pilot.yaml \
  --seed 11 \
  --batch-size 8 \
  --length 1024
```

The output contains separate JSON files for floating-point scan agreement, dynamic-frame
covariance, order sensitivity, and rasterized image composition. A nonzero rasterization residual
does not contradict the exact continuous group identity.

## Re-run scan timing measurements

Use `--device auto` to prefer an available accelerator, or select `cpu`, `mps`, or `cuda`
explicitly:

```bash
python scripts/run_benchmark.py \
  --output artifacts/runs/scan_benchmark_reproduction \
  --config configs/pilot.yaml \
  --device auto \
  --batch-size 128 \
  --repeats 20 \
  --warmup 3 \
  --lengths 8 16 32 64 128 256 512 1024 2048
```

Timing results are hardware- and implementation-dependent. The included Hillis--Steele scan has
logarithmic dependency depth and `O(T log T)` work; it is not a claim of wall-clock superiority to
a fused serial kernel.

## Data and learned experiments

MNIST is downloaded at reproduction time and is not redistributed. Follow the frozen splits,
seeds, metrics, and selection rules in `configs/pilot.yaml` and `docs/research_plan.md`. Model
selection must use validation data only; the test partitions are for final reporting. Retain all
seed-level measurements and the compute ledger, including unsuccessful runs.

For an exact comparison, use the Git commit recorded in each run's `environment.json`. If that
field is null, the run predates the repository's first commit and should be regenerated for a
release artifact.

## Expected sources of variation

- GPU and Metal kernels can be nondeterministic even with fixed random seeds.
- Bilinear image resampling, padding, and cropping change pixel-space errors.
- Accelerator startup and synchronization affect short timing measurements.
- Dependency upgrades within the permitted version ranges can change numerical results.

Consequently, reproduce qualitative comparisons and uncertainty intervals rather than expecting
bitwise-identical learned-model metrics across hardware.
