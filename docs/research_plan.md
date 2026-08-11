# Frozen research plan and recorded outcomes

**Frozen before outcome inspection:** 2026-08-11 (Europe/London)

**Final status:** The synthetic study, numerical audits, and timing benchmark are complete. The
amended one-shot seed-904 MNIST encoder calibration returned `no_go`: 21 of 22 gates passed, but
the translation edge-to-central normalized position-error ratio was `3.377594976`, above the
prespecified limit of `2.0`. Following the frozen stopping rule, no further calibration seed or
threshold change was attempted, neither calibration nor a final/evidential visual runner loaded
the official MNIST test partition, and no full-scale/evidential official-test visual sequence
evaluation was run. The exact-link synthetic claim is evaluated; the learned-link claim remains
unresolved. Earlier non-evidential debug exposure and a retained calibration-bypassing seed-11
`--smoke` run that wrote tiny official-test endpoint tables remain disclosed below.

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
   ordered prefixes `P_t = a_t ... a_1` as serial recurrence, up to floating-point roundoff. Under a
   time-varying change of frame `q_t`, links transform as
   `a'_t = q_t a_t q_{t-1}^{-1}` and prefixes telescope as
   `P'_t = q_t P_t q_0^{-1}`. Absolute poses obey `p_t = P_t p_0`.
2. **Controlled composition claim.** With oracle local `SE(2)` links, ordered composition should
   retain numerical-precision trajectory error under unseen orderings, velocities, and lengths.
   Factorized rotation/translation channels and additive Lie-algebra accumulation should fail when
   commutator terms are material. A second-order Baker-Campbell-Hausdorff (BCH-2) baseline should
   reduce, but not eliminate, this error.
3. **Learned-link claim.** When every aggregator receives the same local links estimated from
   MNIST frame pairs, ordered composition should accumulate less *additional* error than the
   independently learned flow channels on held-out motion orderings, velocities, and longer
   sequences. This claim concerns the aggregator conditional on the encoder; it does not claim the
   encoder is exactly equivariant. A positive result requires Lie-Scan to beat the independently
   learned flow baseline on the primary endpoint for every final encoder seed.
4. **Parallelism claim.** The scan has logarithmic dependency depth. The reference Hillis-Steele
   implementation has `O(T log T)` work and may be slower than serial recurrence at pilot sizes;
   no wall-clock speedup is claimed without measurement.

The final evidence supports Claim 2 conditional on exact input links: at the primary joint
odd-ordering plus velocity-extrapolation endpoint (length 24), Lie-Scan obtained
`2.8179478e-7 ± 7.3620e-9` landmark RMSE across three seeds, versus
`0.1795756 ± 0.0053949` for BCH-2. Claim 3 was not evaluated because the measurement system
failed calibration before any final/evidential official-test access. The algebraic part of Claims
1 and 4 follows from the group operator; the release reports finite-precision and
implementation-specific timing audits separately.

## Methods fixed before final runs

All group-valued methods receive identical local transitions.

- **Lie-Scan:** analytic `SE(2)` group elements and an ordered associative prefix scan.
- **Serial product:** the identical group recurrence evaluated serially; this is a numerical
  equivalence check, not a competing model.
- **Factorized flows:** angles and world-frame translations are accumulated independently, making
  the result invariant to step ordering.
- **Lie-additive:** transition logarithms are summed and exponentiated, also discarding ordering.
- **BCH-2:** a serial second-order BCH recurrence that includes the leading commutator.
- **GRU:** a generic learned recurrent pose integrator.
- **Independent-flow GRU:** disjoint recurrent states over rotation and two-dimensional
  log-translation coordinates, the learned baseline most directly corresponding to independently
  learned motion-family channels.
- **Learned pose composer:** a sequential multilayer perceptron that maps the current predicted pose
  and next link directly to the next pose, without enforcing the `SE(2)` product. This tests whether
  learning a general binary state update, rather than using the fixed associative product, is
  sufficient for generalization.

All three learned baselines are selected by validation loss from hidden sizes `{32, 64, 128}` and
learning rates `{3e-4, 1e-3}`; parameter counts are reported.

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

- held-out sequences sampled from the in-support even template set at exact nominal training
  magnitudes;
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

This experiment is oracle-initialized planar image-pose tracking. It is VO-like only in using
adjacent image pairs; it is not camera visual odometry. All transformations are active canvas/world
motions. Each new link left-multiplies the current canvas pose, and rotations are about the fixed
canvas origin, not about the digit's current centre.

The pair loss normalizes circular rotation error by the 12-degree training bound and translation
error by the 0.08 normalized-coordinate bound, so neither primitive type dominates selection.
Validation rotation and translation errors are recorded separately. Pair starting translations are
sampled over `[-0.45, 0.45]^2`, which covers pilot-observed typical positions and includes explicit
edge strata but is not the strict reachable support of every length-24 path; test trajectories start
in `[-0.10, 0.10]^2`. Local-link error is stratified by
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

After each pair encoder is frozen, the three learned pose aggregators are trained only on its
estimated links. For each encoder seed, 20,000 training and 3,000 validation sequences are drawn
from the disjoint 50,000/10,000 image subsets of the official MNIST training partition. Each split
is divided equally between even-path lengths 6 and 12 and uses only the `mnist_train` magnitude
grid. Sequences are rendered once from the source digit in deterministic chunks, with initial
translations in the same `[-0.10, 0.10]^2` range as sequence evaluation. Every adjacent pair is
encoded exactly once; only the resulting frozen links and exact prefix targets are retained for
aggregator fitting. The training target is the exact relative canvas/world prefix
`P_t = a_t ... a_1`, where the current link left-multiplies the earlier prefix. It is relative to
the supplied oracle initial pose, not an absolute-pose target; evaluation applies that same initial
pose afterward for every method. The official test partition is not accepted by the selection API.

For each of GRU, independent-flow GRU, and learned pose composer, validation loss selects among the
six hidden-size/learning-rate combinations `{32, 64, 128}` by `{3e-4, 1e-3}`, using batch size 256,
at most 60 epochs, and patience 8. Complete candidate histories, initialization and minibatch seeds,
selected configurations, split provenance, and all nine selected aggregator checkpoints are stored
with the three encoder checkpoints. Learned aggregators are evaluated only on the learned-link tier;
the oracle-link tier remains an analytic composition diagnostic.

The primary MNIST endpoint is final-step landmark RMSE between predicted and target *absolute*
poses on length-24 programs combining an odd path with magnitude extrapolation
(`odd_magnitude_extrapolation`). The initial pose is supplied to all methods, so this is
oracle-initialized planar image-pose tracking, not camera odometry or global relocalization.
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
  `P'_t = q_t P_t q_0^{-1}`.
- Run an exact discrete control on `C4` semidirect `Z_31^2`, where quarter rotations and modular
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
the independent-flow GRU for all three encoder seeds. Factorized flows, Lie-additive accumulation,
BCH-2, the generic GRU, and the learned pose composer are all reported, but no win over the generic
GRU or composer is required by the decision rule. Any failed seed is reported prominently. The
method is not called faster unless measured wall time is lower at the same device, dtype, batch
size, and sequence length.

### Prespecified MNIST encoder calibration gate

Before any final-seed MNIST training, run the amended non-final calibration once at the fresh seed
904 using exactly the pair-training settings in `configs/pilot.yaml` (30,000 fresh training pairs
per epoch, 5,000 fixed validation pairs, batch size 128, at most 80 epochs, patience 6, and learning
rate 0.001). The longer horizon is the only training change after the seed-903 calibration reached
its 40-epoch limit while still materially improving; all data, architecture, loss, optimizer, and
gate thresholds remain fixed. The calibration loader instantiates only the official MNIST training
partition and makes the same deterministic 50,000/10,000 train/validation split used for model
selection; it neither instantiates nor reads the official test partition. Diagnostics use 2,048
newly sampled validation pairs for each primitive, with the frozen 4--12 degree, 0.03--0.08
translation, and `[-0.45, 0.45]^2` starting-position ranges. This calibration is a go/no-go
development check, not test evidence; neither its loss nor its gates select an endpoint result.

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
at the epoch limit. The last condition fails only when epoch 80 is reached, the best epoch is among
78--80, and the least-squares slope over the last five validation losses is more negative than
0.5% of the best validation loss per epoch. Seed 904 is the single final calibration: if it returns
`no_go`, the visual study stops or is reframed without another seed or threshold change. A failed
gate cannot be repaired by inspecting official-test results.

**Recorded outcome.** Seed 904 trained for 47 epochs, selected epoch 41, and passed the convergence
gate that seed 903 failed. Because the fresh run also changed the model, pair-sampling, and
diagnostic random draws, this observation does not causally isolate the longer epoch ceiling. Seed
904 passed 21 of 22 gates. The only failed
gate was translation position degradation: edge normalized MSE was `0.0111193601`, central
normalized MSE was `0.0032920940`, and their ratio was `3.3775949762`, above the frozen maximum
`2.0`. The edge estimate still beat the edge identity baseline (`0.4937744737`), but that did not
waive the ratio gate. The decision was therefore `no_go`. No additional calibration seed or
threshold change was attempted; neither calibration nor a final/evidential visual runner
instantiated or read the official MNIST test partition, and no official-test visual sequence
evaluation was run at full/evidential scale. A separate seed-11 smoke runner had already accessed
the official test partition under an explicit calibration bypass, as recorded below.

Every non-smoke MNIST run must receive the completed calibration artifact explicitly before the
dataset loader is called. The runner verifies its complete file inventory, all-gates `go` decision,
seed and frozen runtime, recorded configuration and clean Git revision, and byte-identical relevant
pair-training code. The final run records the calibration `COMPLETE.json` SHA-256 in both its
resolved configuration and environment manifest; analysis revalidates that external artifact and
the exact binding. Smoke runs may bypass the gate only by recording that bypass explicitly.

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
| 2026-08-11 | Added a validation-selected visual learned-aggregator phase after each frozen pair encoder: 20,000/3,000 even-path train/validation sequences at lengths 6 and 12, the full six-candidate grid for GRU, independent-flow GRU, and learned pose composer, learned-link-only evaluation including adjacent swaps, and an all-seed decision rule against independent-flow GRU. Bound every non-smoke run to the hashed, all-gates-`go` seed-903 calibration and byte-compatible pair-training code. Also clarified that the task is oracle-initialized planar image-pose tracking with active links that left-multiply canvas/world poses and rotations about the canvas origin. | An adversarial pre-run baseline audit found that analytic-only visual comparisons could not test the stated hypothesis against independently learned flow channels, that the calibration gate was not enforced by the final runner, and that “visual odometry” overstated the rendered-object task. | No final-seed MNIST model had been trained and no final MNIST metric had been written or inspected. |
| 2026-08-11 | Corrected two learned-baseline descriptions: the independent-flow model has disjoint recurrent states for rotation and 2-D log-translation, while the pose composer is a sequential multilayer perceptron that directly predicts the next pose rather than a residual around exact `SE(2)` composition. | An independent pre-run audit found that the previous protocol wording misstated the unchanged implementations; the manuscript and code already described both architectures correctly. | No calibration or final-seed MNIST run had started, and no result was changed or inspected. |
| 2026-08-11 | After the seed-903 calibration returned `no_go`, increased only pair-encoder `max_epochs` from 40 to 80 and reserved fresh seed 904 for one final calibration. The identical MNIST train/validation split is reused, so seed 904 is a disjoint model, pair-sampling, and diagnostic RNG draw—not an independent dataset. All data, architecture, optimizer, learning rate, patience, loss, diagnostic sample sizes, and numerical gate thresholds remain unchanged; final-seed training will use the same longer horizon only if seed 904 passes every gate. If it fails, no further calibration seed or threshold will be tried. | Seed 903 passed 20 of 22 gates but selected epoch 40 while the last-five validation slope was still materially negative. Translation edge MSE was 0.01294 versus 0.00479 centrally (ratio 2.70, above the frozen 2.0 limit) while still beating the edge identity MSE 0.49027. The longer horizon tests the under-convergence explanation without relaxing or claiming to fix the failed position gate. Patience remains 6 because the largest seed-903 non-improvement streak was only two epochs and therefore did not bind. | The validation-derived seed-903 gate report, history, aggregate metrics, and raw primitive diagnostics were inspected, including a post-hoc bootstrap and direction-quadrant check of the edge ratio. The calibration loader recorded that it instantiated the official training partition only; no official-test image or final-seed model had been loaded. |
| 2026-08-11 | Retained a seed-11 `--smoke` execution of the complete visual runner before seed 904. It explicitly bypassed calibration, capped encoder and aggregator training at two epochs, and used 16 official-test sequences in each of nine reduced cells plus four covariance sequences in each of two conditions. | This was a software integration check for the final runner, checkpoint envelopes, learned aggregators, and output schema, not an eligible experiment. | The run wrote 1,872 method/link-tier endpoint rows and 16 covariance rows. They were available as non-evidential plumbing output but did not enter threshold setting, final analysis, figures, or scientific conclusions. |
| 2026-08-11 | Recorded the final seed-904 `no_go` and stopped the visual experiment without another seed or threshold change. | Seed 904 passed 21 of 22 gates. Its sole failure was translation edge-to-central position degradation: 0.0111194 edge MSE versus 0.00329209 central MSE, ratio 3.377594976 above the frozen 2.0 maximum. Seed 904 also passed the convergence gate that seed 903 failed, but the fresh model and fresh pair/diagnostic draws prevent attributing that change solely to the longer horizon. | Validation-only seed-904 history, diagnostics, and gate report were inspected. The calibration manifest records use of the official training partition only; neither calibration nor a final/evidential visual runner loaded the official test partition, and no full-scale/evidential official-test visual sequence metric was produced. Earlier non-evidential transformed-example exposure and the retained smoke artifact are disclosed above. |
