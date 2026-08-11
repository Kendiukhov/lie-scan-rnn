# Artifact status

The manuscript and release scripts use only the completed artifacts listed below. A completed
artifact has a last-written `COMPLETE.json` inventory whose sizes and SHA-256 digests are validated
before analysis.

## Definitive evidence

- `runs/synthetic_final/`: exact-link synthetic experiment.
- `calibrations/mnist_encoder_seed903/`: first development calibration and recorded no-go.
- `calibrations/mnist_encoder_seed904/`: single amended final development calibration and recorded
  no-go.
- `runs/algebra_audit_v3_final/`: numerical, frame-law, finite-group, and raster audits.
- `runs/scan_benchmark_v2_final/`: reported MPS timing benchmark.
- `analysis/final_no_go/`: release summaries bound to the definitive synthetic and seed-904
  calibration sentinels.

`runs/vision_checkpoint_smoke_v2/` is a completed but explicitly non-evidential integration smoke.
It bypassed calibration, loaded official-test images, and is excluded from every reported analysis
and scientific claim.

## Development-only material

Directories under `checkpoints/`, plus `runs/algebra_audit_final/`,
`runs/algebra_audit_v2_final/`, and `runs/scan_benchmark_final/`, are retained development history.
They lack completion sentinels and are not eligible inputs to the release analysis. The analysis and
figure entry points fail closed on missing or inconsistent definitive inventories.

See the repository `README.md`, `REPRODUCIBILITY.md`, and `docs/research_plan.md` for the frozen
protocol, commands, and disclosure history.
