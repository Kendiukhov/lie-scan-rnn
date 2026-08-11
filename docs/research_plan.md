# Pre-outcome research plan

**Frozen before outcome inspection:** 2026-08-11 (Europe/London)

This document fixes the main claims, comparisons, splits, and endpoints before evidential metrics
are opened. Pilot runs may be used to debug code and choose training hyperparameters, but their
test metrics are non-evidential. Any protocol change is recorded in the amendment table before the
affected final metrics are inspected.

## Research question and claims

The study tests whether an ordered Lie-group recurrence is the right structural bias for sequences
whose local transformations vary with time and do not commute. Lie-group scans themselves are
established machinery: MapFormer and recent geometric-dynamics models also use group-valued or
semidirect scans. The intended contribution is the narrower connection to causal time-varying
visual symmetry, its explicit two-endpoint frame-change law, and a controlled error decomposition.

1. **Algebraic claim.** For links `a_1, ..., a_T` in any group, the temporal composition operator
   `a ⊙ b = b a` is associative. An inclusive parallel prefix scan therefore returns the same
   ordered prefixes `a_t ... a_1` as serial recurrence, up to floating-point roundoff. Under a
   time-varying change of frame `q_t`, links transform as
   `a'_t = q_t a_t q_{t-1}^{-1}` and prefixes telescope as
   `p'_t = q_t p_t q_0^{-1}`.
2. **Controlled composition claim.** With oracle local `SE(2)` links, ordered composition should
   retain numerical-precision trajectory error under unseen orderings, velocities, and lengths.
   Factorized rotation/translation channels and additive Lie-algebra accumulation should fail when
   commutator terms are material. A second-order Baker-Campbell-Hausdorff (BCH-2) baseline should
   reduce, but not eliminate, this error.
3. **Learned-link claim.** When every aggregator receives the same local links estimated from
   MNIST frame pairs, ordered composition should accumulate less *additional* error than the
   factorized and additive alternatives on held-out motion orderings and longer sequences. This
   claim concerns the aggregator conditional on the encoder; it does not claim the encoder is
   exactly equivariant.
4. **Parallelism claim.** The scan has logarithmic dependency depth. The reference Hillis-Steele
   implementation has `O(T log T)` work and may be slower than serial recurrence at pilot sizes;
   no wall-clock speedup is claimed without measurement.

## Methods fixed before final runs

All group-valued methods receive identical local transitions.

- **Lie-Scan:** analytic `SE(2)` group elements and an ordered associative prefix scan.
- **Serial product:** the identical group recurrence evaluated serially; this is a numerical
  equivalence check, not a competing model.
- **Factorized flows:** angles and world-frame translations are accumulated independently, making
  the result invariant to step ordering.
- **Lie-additive:** transition logarithms are summed and exponentiated, also discarding ordering.
- **BCH-2:** a serial second-order BCH recurrence that includes the leading commutator.
- **GRU:** a learned recurrent baseline for synthetic integration, selected on validation loss from
  hidden sizes `{32, 64, 128}` and learning rates `{3e-4, 1e-3}` with parameter counts reported.

## Synthetic `SE(2)` integration

Each transition is either a pure world-frame rotation or translation. Ground truth follows
`p_t = a_t p_{t-1}` from identity and is generated independently in float64. The primary ordering
split uses the six inverse-paired primitives
`{R(+a), R(-a), Tx(+b), Tx(-b), Ty(+b), Ty(-b)}`. All 720 length-six words contain exactly the
same multiset and have zero additive displacement. Even permutations form the training/in-support
templates and odd permutations form the order-OOD templates. An automated audit must verify that
token-position and contiguous n-gram counts through order four match across the split. Longer
programs concatenate independently selected words. GRU training uses lengths 6 and 12. Training
rotation magnitudes are centred on 5, 10, or 15 degrees and translation magnitudes are centred on
0.5, 1.0, or 1.5 simulation units. Every training and validation block receives independent
continuous multiplicative jitter in `[0.95, 1.05]`; final tests use the exact nominal magnitudes.
This retains the intended velocity bands while making exact train/validation/test duplicates
negligibly likely. Exact transition-byte fingerprints audit residual overlap.

Final test families use independently generated sequences:

- held-out even templates at exact nominal training magnitudes (in-support composition);
- odd templates with exactly matched primitive multisets (order OOD);
- paired words that differ by one adjacent rotation/translation swap;
- held-out commutator loops `R T R^{-1} T^{-1}`;
- velocity interpolation at 7.5/12.5 degrees and 0.75/1.25 translation units;
- velocity extrapolation at 20/25 degrees and 2.0/2.5 translation units;
- concatenated-word length extrapolation through length 96; and
- commuting controls containing rotations only or translations only.

Each family contains 1,000 fixed test sequences for each of seeds 11, 23, and 47. Permutation
families use horizons 6, 12, 24, 48, and 96; commuting and commutator controls use the compatible,
horizon-matched subset 12, 24, 48, and 96. The primary
synthetic endpoint is final-step root-mean-square error over eight fixed body landmarks on the joint
odd-template plus velocity-extrapolation split at length 24. Translation error, wrapped rotation
error, path-averaged landmark error, and the other families are secondary endpoints.

Learned baselines are trained on 20,000 sequences and selected on 3,000 validation sequences.
The fixed candidate grid remains hidden sizes `{32, 64, 128}` and learning rates
`{3e-4, 1e-3}`, with at most 60 epochs and patience 8. These counts were selected after
non-evidential runtime calibration, before final test metrics, to keep the raw artifact publishable
and the accelerator budget comfortably below one day.

## MNIST pose tracking

Official MNIST train and test partitions remain separated by image identity. A small shared CNN is
trained with supervised labels to estimate one primitive relative transformation from two 64 by 64
frames. Training pairs contain a single rotation or translation, random digit, and random starting
pose. Validation images are a fixed held-out subset of the official training partition. Final
sequence tests use only the official test partition.

The pair loss normalizes circular rotation error by the 12-degree training bound and translation
error by the 0.08 normalized-coordinate bound, so neither primitive type dominates selection.
Validation rotation and translation errors are recorded separately. Pair starting translations are
sampled over `[-0.45, 0.45]^2`, which covers the observed reachable support of the specified
length-24 programs; test trajectories start in `[-0.10, 0.10]^2`. Local-link error is stratified by
absolute position and retained foreground to expose any remaining cropping or visibility shift.

The encoder is trained independently for seeds 11, 23, and 47. In-range primitive rotations have
magnitude 4--12 degrees and translations 0.03--0.08 normalized units. Interior in-range magnitude
probes use 6/10 degrees and 0.04/0.07 units, while magnitude-extrapolation probes use 16/24 degrees
and 0.10/0.16 units. Every aggregation method receives the exact same frozen estimated links.
Programs use the same even/odd permutation construction. The visual conditions are `in_support`,
`odd_order_path`, `interior_magnitude`, `odd_interior_path`, `magnitude_extrapolation`, and
`odd_magnitude_extrapolation`, plus adjacent-swap, commutator, and commuting controls. These names
describe the constructed path and magnitude probe; they do not imply that a sequence-training
distribution exists for the non-learned aggregators. Permutation horizons are 6, 12, and 24, and
four-step controls use compatible horizons 4, 12, and 24. There are 500 sequences per condition
and encoder seed. Cumulative poses are computed in float64, then cast to the float32 image dtype
for direct rendering from the original digit; the previous rasterized frame is never warped
recursively.

The primary MNIST endpoint is final-step landmark RMSE between predicted and target *absolute*
poses on length-24 programs combining an odd path with magnitude extrapolation
(`odd_magnitude_extrapolation`). The initial pose is supplied to all methods, so this is
oracle-initialized visual odometry rather than global relocalization.
Secondary endpoints are path landmark RMSE, translation error, wrapped rotation error, frame MSE,
and foreground intersection-over-union. Oracle-link evaluations on the identical sequences isolate
algebraic from perceptual and bilinear-rasterization error.

### Prespecified encoder covariance diagnostic

Before the final MNIST run, we prespecified a direct test of the frozen pair encoder under the
time-varying frame law rather than inferring encoder behavior from end-to-end tracking error.
Earlier development runs had already used transformed official-test examples, so this is explicitly
a development-set diagnostic rather than a held-out endpoint. It uses official-test source digits
in two conditions: `in_support` even-path programs at length 12 and
`odd_magnitude_extrapolation` odd-path plus magnitude-extrapolation programs at length 24, with 500
sequences per condition and encoder seed. These
observations are descriptive secondary diagnostics and do not alter training, early stopping, or
the primary endpoint.

For every sequence and every absolute time index, including index zero, an independent frame
change `q_t` is sampled. Its angle is uniform in `[-4, 4]` degrees and each normalized-coordinate
translation component is independently uniform in `[-0.02, 0.02]`. If `p_t` is the original
absolute canvas pose, the counterfactual frame is rendered once from the original padded digit at
`q_t p_t`; transformed images are never generated recursively. The same frozen encoder is then
applied once to all adjacent original pairs and once to all adjacent counterfactual pairs.

For the learned tier, the local discrepancy compares the transformed-pair estimate `ahat'_t` with
`q_t ahat_t q_{t-1}^{-1}`. Ordered estimated prefixes `Phat_t = ahat_t ... ahat_1` are separately
compared with `q_t Phat_t q_0^{-1}`. The oracle tier substitutes exact links and reports the
floating-point composition floor. For both local links and prefixes, each sequence records path
mean and final wrapped-rotation error, translation error, and RMSE over the same eight fixed
unit-radius body landmarks used elsewhere. These are covariance discrepancies conditional on the
chosen coordinates; no bi-invariant Euclidean metric on `SE(2)` is assumed.

Bilinear image resampling is not an exact group action. A separate raster diagnostic compares the
direct counterfactual rendering at `q_t p_t` with a single rewarp `q_t` of the already rendered
original frame. Path and final pixel MSE and target-normalized L2 residual are reported for indices
1 through `T`, never labeled as latent equivariance error, and duplicated across link tiers only so
each result row is self-contained.

## Equivariance and numerical audits

- Compare parallel and serial products for random float64 paths through length 1,024.
- Test gradients from both implementations against each other.
- Apply random dynamic gauges `q_0, ..., q_T` and report the maximum residual in
  `p'_t = q_t p_t q_0^{-1}`.
- Run an exact discrete control on `C4` semidirect `Z_N^2`, where quarter rotations and modular
  integer translations act as pixel permutations; report exact integer/group equality separately
  from continuous-image interpolation residuals.
- Verify noncommutativity on paired `RT` and `TR` programs and verify that commuting controls do
  not manufacture an advantage.
- Separate latent group error from rendered pixel error; rasterization uses bilinear interpolation
  and zero padding and is not described as exactly equivariant.

## Statistics and reporting

All comparisons are paired on the same sequences and local-link estimates. Report each encoder
seed, the across-seed mean and standard deviation, and a 95% percentile interval from a hierarchical
bootstrap that resamples encoder seeds and then sequences. Deterministic oracle-link results receive
paired sequence bootstrap intervals. Report effect sizes and raw units; p-values are not a primary
decision criterion. Figures show all conditions, not selected examples. Qualitative examples are
chosen by fixed sequence index before rendering.

The main learned-link claim is supported only if Lie-Scan improves the primary MNIST endpoint over
both factorized flows and Lie-additive accumulation for all three encoder seeds. Any exception is
reported prominently. The method is not called faster unless measured wall time is lower at the
same device, dtype, batch size, and sequence length.

### Prespecified MNIST encoder calibration gate

Before any final-seed MNIST training, run one non-final calibration at seed 903 using exactly the
pair-training settings in `configs/pilot.yaml` (30,000 fresh training pairs per epoch, 5,000 fixed
validation pairs, batch size 128, at most 40 epochs, patience 6, and learning rate 0.001). The
calibration loader instantiates only the official MNIST training partition and makes the same
deterministic 50,000/10,000 train/validation split used for model selection; it neither instantiates
nor reads the official test partition. Diagnostics use 2,048 newly sampled validation pairs for
each primitive, with the frozen 4--12 degree, 0.03--0.08 translation, and `[-0.45, 0.45]^2`
starting-position ranges. This calibration is a go/no-go implementation check, not reported test
evidence and not a source of endpoint tuning.

Proceed without changing the protocol only if every check passes: (1) the identity predictor's
mean normalized rotation/translation loss ratio is in `[0.80, 1.25]`; (2) learned main normalized
MSE is at most 0.75 times its primitive-specific identity MSE for both rotations and translations;
(3) spurious translation MSE on rotation pairs and spurious rotation MSE on translation pairs are
each at most 0.10 in the corresponding fixed loss units; (4) rotation-sign accuracy is at least
0.75 and mean translation-direction cosine is at least 0.50; (5) at most 0.001 of predictions reach
more than 95% of either bounded output range; (6) the first percentile and minimum of the smaller
pre/post retained-mass fraction are at least 0.98 and 0.90; (7) there are at least 200 central
examples (initial radius at most 0.20) and 200 edge examples (radius at least 0.45), edge main MSE is
at most twice central main MSE, and edge performance beats the edge identity baseline; and (8) all
history and diagnostic values are finite, the reported checkpoint equals the history minimum, the
best-epoch validation/train loss ratio is at most 2, and training is not still materially improving
at the epoch limit. The last condition fails only when epoch 40 is reached, the best epoch is among
38--40, and the least-squares slope over the last five validation losses is more negative than
0.5% of the best validation loss per epoch. A no-go requires a written amendment and a new
non-final calibration; it cannot be repaired by inspecting official-test results.

## Leakage, provenance, and compute

- Dataset indices, random seeds, resolved configs, package versions, Git revision, device, and wall
  time are stored with every run.
- Test metrics are not used for early stopping or hyperparameter selection.
- Final run directories are immutable; reruns use new directories.
- Accelerator-assigned wall time is appended to `artifacts/compute_ledger.csv` and must remain
  below 24 hours.
- Final tables are generated from raw per-sequence records, and an integrity inventory records file
  sizes and SHA-256 digests.

## Amendments

| Time | Change | Reason | Metrics seen? |
|---|---|---|---|
| 2026-08-11 | Initial protocol frozen. | Pre-outcome specification. | No |
| 2026-08-11 | Replaced simple block/random primary splits with parity-split inverse-paired words; added exact finite-group and commutator controls; narrowed novelty against 2025--2026 Lie-group scan work. | Independent literature and reviewer audits identified stronger overlap and a lower-confound ordering split. | No experimental metrics; unit tests only. |
| 2026-08-11 | Added 5% continuous train/validation magnitude jitter; reduced synthetic train/validation/test counts to 20,000/3,000/1,000; capped tuning at 60 epochs with patience 8; matched control horizons by actual step count. | A code audit found exact duplicates in the original finite training support; runtime and artifact-size calibration showed the smaller counts remain ample while keeping the public raw table manageable. | Non-evidential synthetic calibration only; no final-seed test metrics. |
| 2026-08-11 | Balanced the MNIST pair loss by fixed rotation/translation scales; widened pair-position support; named MNIST magnitude grids; changed the primary pose endpoint from relative prefixes to absolute oracle-initialized poses; made control horizons compatible. | A blinded runner audit and a debug seed exposed loss imbalance, device coupling, and position-support confounds before final evaluation. | Two non-final seeds (901/902) were inspected for debugging; no final seeds or final metrics. |
| 2026-08-11 | Made the frozen YAML the authoritative source for every synthetic and MNIST sequence-magnitude grid; separated continuous pair-training ranges from discrete sequence grids; added resolved-config snapshots and distinct encoder/sample seed columns; restarted the incomplete synthetic job. | A pre-outcome provenance audit found that numerically matching module defaults, rather than the YAML values, drove sequence sampling, and that the vision record's `seed` field held the schedule seed. | No final metric had been written or inspected. The aborted 2,064-second MPS interval remains in the compute ledger. |
| 2026-08-11 | Added a last-written completion sentinel with file hashes and fail-closed table validation; restarted the synthetic job a second time. | A pre-outcome artifact audit showed that a crashed directory could otherwise be mistaken for a complete run and that the analysis needed exact protocol-cell and pairing checks. | No final metric had been written or inspected. The second aborted 162-second MPS interval also remains in the ledger. |
| 2026-08-11 | Added a prespecified development-set dynamic-frame covariance diagnostic for the frozen MNIST link encoder, with small frame changes, an oracle tier, and a separate raster-action residual. | An adversarial pre-run review noted that the algebraic frame law had only been audited with oracle links; this diagnostic directly tests how much of that law survives learned visual link estimation. Earlier debug work had already exposed transformed official-test examples, so it is not labeled held out. | No final-seed MNIST model had been trained and no final MNIST metric had been written or inspected. |
| 2026-08-11 | Corrected the prose describing image-rendering precision: cumulative poses are computed in float64 and cast to the float32 image dtype at the renderer. | The earlier wording incorrectly implied that the rasterizer itself consumed float64 poses; the sampling procedure and endpoints are unchanged. | No final-seed MNIST model had been trained and no final MNIST metric had been written or inspected. |
| 2026-08-11 | Bound every run to its recorded Git revision and resolved configuration rather than requiring equality with a later working-tree YAML.  The active synthetic run remains bound to revision `e219a83`; the only subsequent YAML change adds the MNIST-only covariance block, while all shared and `synthetic` fields are byte-identical. | A whole-file comparison against a later, domain-specific amendment would incorrectly invalidate an unaffected in-flight experiment.  Validation must reconstruct the recorded revision and separately reject any later change to fields consumed by that run. | No synthetic result file had been written or inspected; the run directory contained only its resolved configuration. |
| 2026-08-11 | Stored fitted checkpoints inside each immutable run directory so the last-written completion inventory hashes model weights as well as tables and manifests. | The prior external checkpoint path was reproducible but fell outside the run's integrity boundary.  For the already active synthetic process, the legacy path was redirected into its still-empty run-local checkpoint directory before any checkpoint or result file was written. | No synthetic result file or fitted checkpoint had been written or inspected. |
| 2026-08-11 | Renamed the nominal MNIST evaluation condition from `iid` to `in_support` and applied the same terminology to the synthetic protocol prose. | Exact nominal sequence grids are within the training support but are not independent draws from the continuous pair-training or jittered synthetic distributions. | No final-seed MNIST model had been trained and no final MNIST metric had been written or inspected. |
| 2026-08-11 | Prespecified a validation-only seed-903 MNIST encoder calibration, including primitive learning, cross-talk, direction, saturation, visibility, position, and training-integrity gates. | The failed debug seeds did not establish whether the frozen encoder settings can learn both primitives without positional or output-bound pathologies; a fail-closed calibration prevents spending the final-seed budget on an invalid measurement system. | No calibration was executed, no final-seed MNIST model was trained, and the official MNIST test dataset was not instantiated for this amendment. |
| 2026-08-11 | Renamed only the visual evaluation labels to describe odd paths, interior in-range magnitudes, and magnitude extrapolation; the primary and covariance condition is `odd_magnitude_extrapolation`. Synthetic order-OOD terminology is unchanged. | The prior OOD/interpolation wording could incorrectly imply a sequence-training distribution for visual aggregators that never receive sequence training. | No final-seed MNIST model had been trained and no final MNIST metric had been written or inspected. |
