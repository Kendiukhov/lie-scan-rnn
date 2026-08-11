# Reproducibility

This release contains a complete exact-link synthetic study, numerical and rasterization audits,
a scan benchmark, and two validation-only MNIST encoder calibrations. It does **not** contain an
official-test MNIST sequence result: the final seed-904 calibration returned `no_go`, so the visual
study stopped before its final/evidential runner loaded the official test split.

Exact statements concern the group law. Learned motion estimation, floating-point arithmetic, and
image interpolation introduce distinct errors and are reported separately.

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

Run the release checks:

```bash
ruff check src tests scripts
python scripts/verify_references.py
pytest -q
```

The reference checker verifies that the bibliography has at least 30 unique entries, that BibTeX
and audit keys agree exactly, and that the recorded source links use HTTPS. It does not perform live
HTTP requests; the checked-in audit records document the separate source-by-source web review.

## Definitive artifact locations

| Component | Directory | Completion evidence |
|---|---|---|
| Synthetic study | `artifacts/runs/synthetic_final/` | `COMPLETE.json` hashes every table and checkpoint |
| Seed-903 calibration | `artifacts/calibrations/mnist_encoder_seed903/` | `COMPLETE.json`; decision `no_go` |
| Seed-904 calibration | `artifacts/calibrations/mnist_encoder_seed904/` | `COMPLETE.json`; decision `no_go` |
| Algebra/raster audits | `artifacts/runs/algebra_audit_v3_final/` | `COMPLETE.json` |
| Scan benchmark | `artifacts/runs/scan_benchmark_v2_final/` | `COMPLETE.json` |
| Final no-go analysis | `artifacts/analysis/final_no_go/` | `COMPLETE.json` hashes all generated summaries |
| Publication figures | `paper/figures/` | Five matching PDF/PNG figure pairs |

Every non-smoke run records its resolved configuration, package and platform metadata, Git
revision, and wall-clock interval. The compute ledger retains successful, failed, and debugging
intervals rather than reporting only successful runs.

## Re-run the synthetic study

The following reproduces the frozen three-seed experiment in a fresh directory:

```bash
python scripts/run_synthetic.py \
  --output artifacts/runs/synthetic_reproduction \
  --config configs/pilot.yaml \
  --device auto
```

The reported run used MPS and took 2,588 seconds. It writes raw per-sequence results, adjacent-swap
records, all learned-baseline selection histories, selected configurations, run-local checkpoints,
and a last-written `COMPLETE.json` inventory. Do not write a reproduction over
`artifacts/runs/synthetic_final/`; evidential directories are treated as immutable.

The primary cell is `condition == "joint"` and `sequence_length == 24` in
`per_sequence.csv.gz`. It combines unseen odd motion orderings with velocity extrapolation. The
reported Lie-Scan result is `2.8179478e-7 ± 7.3620e-9` final landmark RMSE across seeds 11, 23,
and 47. The serial exact-product reference is `2.5487605e-7 ± 5.0913e-10`; BCH-2 is
`0.1795756 ± 0.0053949`. These are mean ± across-seed standard deviation, not standard error.

## Re-run algebraic and rasterization audits

```bash
python scripts/run_audits.py \
  --output artifacts/runs/algebra_audit_reproduction \
  --config configs/pilot.yaml \
  --seed 11 \
  --batch-size 8 \
  --length 1024
```

The output separates floating-point scan agreement, dynamic-frame covariance, order sensitivity,
and rasterized image composition. A nonzero rasterization residual does not contradict the exact
continuous group identity.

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
logarithmic dependency depth and `O(T log T)` work; its measured advantage over the Python-level
serial reference is not a claim of superiority to every serial or fused implementation.

## Reproduce the validation-only MNIST calibration

MNIST is downloaded at reproduction time and is not redistributed. This command repeats the
amended one-shot seed-904 development calibration in a fresh directory:

```bash
python scripts/calibrate_vision_encoder.py \
  --output artifacts/calibrations/mnist_encoder_seed904_reproduction \
  --config configs/pilot.yaml \
  --data-root data \
  --seed 904 \
  --device auto \
  --diagnostic-pairs-per-primitive 2048 \
  --download
```

The calibration path instantiates the official MNIST training partition only and deterministically
splits it into 50,000 training and 10,000 validation images. In the reported artifact, seed 904
trained for 47 epochs and selected epoch 41. It passed 21 of 22 gates. The sole failed gate was
`translation_edge_position_degradation`: edge normalized MSE `0.0111193601`, central normalized MSE
`0.0032920940`, ratio `3.3775949762`, with a frozen maximum of `2.0`.

That `no_go` decision is part of the result. The protocol forbids another calibration seed,
threshold adjustment, or inspection of official-test sequence metrics. Accordingly,
`scripts/run_vision.py` is not a reproduction step for this release, and no official-test visual
sequence evaluation should be inferred from the presence of implementation and smoke-test code.
Earlier non-evidential development work had exposed transformed official-test examples, as the
frozen plan discloses; those examples produced no final-seed or official-test endpoint result.

## Build the fail-closed analysis and figures

The checked-in final analysis is `artifacts/analysis/final_no_go/`. To reproduce it without
overwriting evidential files, generate a fresh analysis directory:

```bash
python scripts/analyze_results.py \
  --synthetic artifacts/runs/synthetic_final \
  --calibration-no-go artifacts/calibrations/mnist_encoder_seed904 \
  --output artifacts/analysis/reproduction_no_go \
  --config configs/pilot.yaml
```

In no-go mode, the analyzer validates the completion inventories and provenance of the synthetic
and calibration inputs; validates the full synthetic table and learned-baseline selection records;
recomputes the calibration metrics and all 22 gates from its history and raw diagnostics; and
requires the sole failure to remain `translation_edge_position_degradation`. It writes synthetic
summaries, adjacent-swap and landmark-radius summaries, primary paired effects, the calibration
stop record, a validation report, and a last-written `COMPLETE.json` with file hashes. The command
fails if its output path already exists, so it cannot silently replace either the committed final
analysis or a previous reproduction.

Generate the five no-go publication figures from that fresh analysis:

```bash
python scripts/make_figures.py \
  --synthetic-run artifacts/runs/synthetic_final \
  --calibration-no-go artifacts/calibrations/mnist_encoder_seed904 \
  --analysis artifacts/analysis/reproduction_no_go \
  --benchmark artifacts/runs/scan_benchmark_v2_final \
  --audit artifacts/runs/algebra_audit_v3_final \
  --output paper/figures_reproduction_no_go
```

Before creating the output directory, figure generation validates the analysis completion
inventory and its binding to the exact synthetic and calibration sentinels. It then emits both PDF
and 300-dpi PNG versions of `architecture`, `synthetic_results`,
`synthetic_all_conditions`, `calibration_no_go`, and `numerical_parallelism`. The output directory
must not already exist; there is no overwrite or force mode. The committed versions are in
`paper/figures/` and should not be used as a reproduction target.

## Provenance and compute

For exact comparison, use the Git commit recorded in each artifact's `environment.json`, because
later protocol amendments can leave unrelated final artifacts valid. The definitive synthetic run
is bound to revision `e219a835297972b91a913e389b6da0d15b693e35`; the final seed-904 calibration is
bound to revision `bc59fc8117c950a9c6e3222c994d1397535709ba`.

`artifacts/compute_ledger.csv` records 5,548.79 seconds (1.54 hours) of MPS-assigned wall time in
total, including failed runs, smoke tests, and both calibrations. This is well below the stated
one-device-day budget.

## Expected sources of variation

- GPU and Metal kernels can be nondeterministic even with fixed random seeds.
- Bilinear image resampling, padding, and cropping change pixel-space errors.
- Accelerator startup and synchronization affect short timing measurements.
- Dependency upgrades within the permitted version ranges can change numerical results.

Reproductions should therefore target the qualitative comparisons and reported uncertainty, not
bitwise-identical learned-model metrics across hardware. Immutable manifests and raw seed-level
records remain the authoritative evidence.
