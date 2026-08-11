# Lie-Scan: Auditing Parallel Ordered Integration of Noncommuting Motions

This repository contains the code, immutable artifacts, and manuscript for a controlled study of
ordered motion integration in `SE(2)`. Lie-Scan represents every local transition as a group
element and computes cumulative poses with an associative parallel prefix scan.

The central conclusion has two parts:

- With exact local links, ordered group composition retains numerical-precision trajectory error
  on unseen motion orderings, velocities, and lengths. Additive, factorized, and learned
  unconstrained aggregators do not.
- The proposed MNIST pair encoder did **not** pass its prespecified validation-only calibration.
  The prespecified full-scale/evidential visual sequence study was therefore stopped before its
  runner loaded the official MNIST test split. The learned-link hypothesis remains unresolved.
  A retained non-evidential `--smoke` run did load official-test images; its tiny endpoint rows are
  software checks and were never used as evidence.

Ordered products and parallel scans are standard mathematical machinery. The contribution here is
the controlled comparison, two-endpoint frame-change audit, error decomposition, and fail-closed
visual protocol—not a claim to have invented group integration.

## Method in one equation

For a local transition `a_t` and pose state `p_t`, Lie-Scan uses

```text
p_t = a_t p_{t-1} = a_t a_{t-1} ... a_1 p_0.
```

Temporal concatenation of two trajectory segments is associative even though matrix
multiplication is not commutative. All prefixes can therefore be evaluated by a parallel scan.

## Main results

The primary synthetic endpoint is final-step unit-radius landmark RMSE on length-24 programs that
combine unseen odd motion orderings with velocity extrapolation. Values below are means and
across-seed standard deviations for seeds 11, 23, and 47; every method is evaluated on the same
1,000 sequences per seed.

| Aggregator | Landmark RMSE, mean ± seed SD |
|---|---:|
| Lie-Scan | `2.818e-7 ± 0.074e-7` |
| Serial exact product | `2.549e-7 ± 0.005e-7` |
| BCH-2 | `0.1796 ± 0.0054` |
| Learned pose composer | `0.2893 ± 0.0155` |
| GRU | `0.2899 ± 0.0029` |
| Factorized / Lie-additive (identical on this endpoint) | `1.2561 ± 0.0501` |
| Independent-flow GRU | `1.2680 ± 0.0510` |

The paired Lie-Scan-minus-BCH-2 difference is `-0.1796`, with a descriptive 95% hierarchical
bootstrap interval of `[-0.1860, -0.1738]`. Commuting rotation-only and translation-only controls
remove the structural advantage, as expected. The exact-product result is conditional on supplied
links and should not be read as evidence that an image encoder estimates those links accurately.

The one-shot seed-904 MNIST calibration passed 21 of 22 frozen gates. Its sole failure was the
translation edge-to-central normalized position-error ratio: `3.377594976`, above the maximum
allowed value of `2.0` (`0.0111194` edge MSE versus `0.00329209` central MSE). Per the frozen rule,
we did not try another seed, alter a threshold, or run the prespecified full-scale/evidential
official-test visual sequence study. The calibration loader instantiated only the official MNIST
training partition.

For completeness, `artifacts/runs/vision_checkpoint_smoke_v2/` is a `COMPLETE` seed-11 integration
smoke run that predates the final calibration. It explicitly bypassed the calibration gate, trained
the encoder and aggregators for only two epochs, and loaded official `t10k` images for 16 sequences
in each of nine reduced evaluation cells. It contains 1,872 method/link-tier endpoint rows and 16
encoder-covariance rows. These deliberately tiny smoke metrics were never used or promoted as
scientific evidence. No full-scale/evidential official-test endpoint was produced or promoted.

Numerical audits at length 1,024 found a maximum float64 scan-versus-serial difference of
`7.11e-14` and a maximum dynamic-frame covariance residual of `2.10e-13`. A separate bilinear
rasterization stress test had mean relative residual `0.306`; image resampling is therefore not
described as an exact group action. On the reported MPS benchmark (batch 128, float32, length
2,048), the reference Hillis--Steele implementation took `6.81 ms` forward versus `167.14 ms` for
the Python-level serial reference. This is an implementation-specific measurement, not a general
complexity claim: Hillis--Steele has `O(T log T)` work despite logarithmic dependency depth.

## Install and verify

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
ruff check src tests scripts
python scripts/verify_references.py
pytest -q
```

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for exact experiment commands and artifact paths.
The frozen protocol and its amendments are in
[`docs/research_plan.md`](docs/research_plan.md), and the mathematical conventions are in
[`docs/theory.md`](docs/theory.md).

## Regenerate final summaries and figures

Use fresh output directories so the committed evidence remains immutable:

```bash
python scripts/analyze_results.py \
  --synthetic artifacts/runs/synthetic_final \
  --calibration-no-go artifacts/calibrations/mnist_encoder_seed904 \
  --output artifacts/analysis/reproduction_no_go \
  --config configs/pilot.yaml

python scripts/make_figures.py \
  --synthetic-run artifacts/runs/synthetic_final \
  --calibration-no-go artifacts/calibrations/mnist_encoder_seed904 \
  --analysis artifacts/analysis/reproduction_no_go \
  --benchmark artifacts/runs/scan_benchmark_v2_final \
  --audit artifacts/runs/algebra_audit_v3_final \
  --output paper/figures_reproduction_no_go
```

The analyzer validates the complete synthetic artifact, recomputes and confirms the exact
seed-904 no-go, and writes a hashed completion inventory. It refuses to overwrite any existing
analysis path. Figure generation verifies that the analysis is bound to the supplied synthetic and
calibration completion sentinels before creating output, and also refuses an existing output
directory. The no-go analysis does not read or summarize the retained vision smoke rows. See the
reproducibility guide for the generated file set and provenance details.

## Artifact map

- `artifacts/runs/synthetic_final/`: definitive synthetic records, selected models, and checkpoints.
- `artifacts/calibrations/mnist_encoder_seed903/`: first validation-only calibration (`no_go`).
- `artifacts/calibrations/mnist_encoder_seed904/`: amended one-shot calibration (`no_go`).
- `artifacts/runs/vision_checkpoint_smoke_v2/`: retained completed seed-11 vision integration smoke;
  calibration-bypassed, official-test-accessing, and excluded from all evidential analysis.
- `artifacts/runs/algebra_audit_v3_final/`: numerical, frame-change, order, and raster audits.
- `artifacts/runs/scan_benchmark_v2_final/`: device-specific scan timings.
- `artifacts/analysis/final_no_go/`: fail-closed summaries, primary synthetic effects, calibration
  stop record, validation report, and hashed completion inventory.
- `paper/figures/`: six publication figures in matching PDF and PNG forms, generated from the
  completed no-go analysis, benchmark, and audits.
- `artifacts/compute_ledger.csv`: successful, failed, smoke, and calibration intervals. The complete
  ledger records 1.54 hours of MPS-assigned wall time, well below the one-device-day budget; the
  definitive synthetic run itself took 2,588 seconds (43.1 minutes).
- `references/reference_audit.csv`: source-by-source bibliography audit records.

## Scientific scope

- The group product and its frame-change identity are algebraically exact; floating-point
  evaluation agrees only to numerical precision.
- A learned image encoder is not automatically equivariant. The validation failure prevents a
  visual generalization claim in this release.
- Bilinear rasterization with cropping and zero padding is not an exact representation of `SE(2)`.
- The included Hillis--Steele scan exposes logarithmic dependency depth but performs
  `O(T log T)` work.
- This is a study of compositional inductive bias, not a state-of-the-art video or visual-odometry
  system.

## License

Code is released under the MIT License. MNIST remains subject to its original terms and is
downloaded at reproduction time rather than redistributed.
