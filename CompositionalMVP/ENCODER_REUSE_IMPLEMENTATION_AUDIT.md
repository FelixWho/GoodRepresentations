# Independent audit of the encoder reuse implementation

Status: **ACCEPTED — no unresolved blocking implementation issues.**

The reference is the approved proposal with SHA-256
`071cbd71392650f4dc130318b179945bae8a42e82cda3c24ccbe2a0b8e4a9ef6`.
This audit concerns the new implementation, not the old frozen-encoder run.
The user authorized implementation, independent checks, and experiments after
those checks. Small implementation fixtures are permitted; full training must
wait for resolution of blocking findings.

## Acceptance checklist

All areas below have been checked against the implemented code. The critical
gradient, routing, leakage, unit-norm, predictor, scratch, serialization and
grading behaviors have also been exercised with independent small software
fixtures. The scientific success criteria are implemented gates, not measured
outcomes: full experiment results are still pending.

| Area | Required evidence |
|---|---|
| Data worlds | Three private dimensions 3/4/5; prescribed renderer/data seeds, compact overlapping masks, coefficient norms, distinct-footprint and injectivity checks. No method score chooses a renderer. |
| Variable boundary | Pixel-only rank estimate uses first 8,192 training images, 48 anchors, scales 32/64/128, cap eight, seed 149; selected width is retained even if wrong. Private count, factors, masks, derivatives, formulas and bindings never enter learners. |
| Splits and counts | 16,384 paired train, 2,048 paired validation, 4,096 unlabeled calibration, 2,048 grading test; each source 1,024 train/512 validation; each target 1,024. Source/calibration/target rows are disjoint. |
| Source tasks | Exact six private bindings for each dimension; globally standardized outcomes using the pooled source-training mean/standard deviation. No per-task outcome units. |
| Withheld tasks | All unordered cubic triples, repeated sum triples, exact lexicographic six held-out bindings per mixed family at dimensions 4/5; polynomial canonicalization excludes duplicate source functions. |
| Encoder | One 96-96 tanh whole-image MLP, no task channel, crops, oracle inputs, BatchNorm, skip bypass or batch/support/query-dependent state. Identical initial weights and streams within each paired seed. |
| Image loss | Exact alignment and per-view CF Gaussian terms, 64 directions, 17 quadrature points, batch 256; independent views not pooled. |
| Warm-up | Shared 2,000 image-only updates, fixed post-warm-up per-coordinate affine units from calibration images, same checkpoint/units for all arms. No DSReg initialization. |
| Main training | 8,000 source updates; final checkpoint mandatory. Encoder/base LR 0.0003 in source stage, mechanism LR 0.025, lambda one, gradient clipping ten, no forward input/intermediate clipping. |
| Episodes | Disjoint 64-support/128-query source rows per task per five-update block; refreshed each block, fixed routes within block; fresh base batch each update; streams paired across arms. |
| Routing | Finite zero/one/two-call grammar, squares allowed as one-call competitors, distinct coordinate triples for two calls; support-only choice; exact ties favor fewer calls then canonical index. Soft detached top-eight for first 35%, hard afterward. |
| Mechanisms | Two exchangeably initialized binary bilinear bodies, normalized nonconstant coefficient norm one, specified bias/global scale bounds, float32 scalar interfaces, one shared output calibration. |
| Gradient path | Actual reuse-only backward reaches every encoder layer with finite nonzero gradient and update. Holding a selected nondegenerate program fixed, changing source query labels changes encoder gradients. Detached control has neither reuse gradient nor reuse-only encoder update. Optimizer includes all encoder parameters. |
| Training controls | Blocked-gradient shared head; separate two-body libraries per source task; differentiable support-fitted quadratic ridge predictors, including support feature gradients; same images, rows, outcomes, encoder capacity and update counts. |
| Diagnostics | Hard source-validation/base losses at 2k/4k/8k; separate per-layer image/task gradient norms, cosine and ratio over first/last 1k source updates; loss/gradient scales and nonfinite failures retained. |
| Post-training bases | Distinct training output, axis standardization, full whitening and DSReg; calibration only, floor recorded; DSReg anchors/neighbor pool/k/ridge/restarts/steps match; no oracle Jacobians. |
| Common encoder assay | Discard original heads; new common readout for standardized/whitened/DSReg bases, same initialization/row streams, 600 updates, three restarts, source-only fixed validation 64/128 every 50, no extra feature normalization; warm-up reference also evaluated. |
| Actual-library assay | Use jointly trained treatment library with exactly its training-output units and global calibration; never silently rotate its inputs. |
| Targets | One fixed permutation per task/seed, first 32/128 nested supports, rows 128:640 common query; supports select one frozen program, no continuous adaptation in tested method. Committed routes/predictions precede query grading. |
| Target leakage | Changing target query outcomes changes metrics only, never weights, normalization, route or predictions. Source query changes are expected to change training. |
| Shortcut probes | Constant, affine per-coordinate, 16-knot per-coordinate spline from calibration quantiles, dense linear, zero/one-call including squares, coordinate deletion and module deletion with full support rerouting. No query-based model selection. |
| Necessity checks | Cubics same body twice; remove it increases NMSE by at least .20, unused-body removal changes at most .01; mixed families use both and lose at least .10; shortcut advantage at least .20 per dataset mean in both primary and actual-library assays. |
| Scaling and interpretation | Effective coefficients, units, code moments and covariance spectra reported; physical module naming uses specified thresholds only in a valid basis; no post-DSReg assignment applied to raw library. |
| Noise | Independent .002 pixel noise on query/grading images; clean supports and fixed transforms; cubic NMSE increase at most .01 and mean factor R² drop at most .01 per dataset. |
| Scratch | Treatment encoder frozen; per-target fresh two-body library, support split into equal inner halves, 600 updates/three restarts; support-only selection; save all scratch weights and partitions. Equal updates are not called equal FLOPs/data. |
| Shuffle | Permanently shuffled source train outcomes and independently shuffled source validation, seed 90000+s. Original shuffled-trained library is negative body-learning control; clean fresh readout of its encoder is descriptive and allowed to succeed. |
| Oracle validity | After primary models/predictions freeze, isolated true-factor positive diagnostic with same readout budget/units/tasks/splits; no main-process factor inputs or tuning. Failure marks bounded-reader assay inconclusive rather than negative encoder result. |
| Grading and gates | Train-only signed Hungarian/1D affine matching, frozen test grading; report every dataset/seed/factor, raw and transformed bases, full linear separately. Equal task-then-dataset weighting; exact advantage/accuracy/recovery/necessity gates, all failures retained. |
| Provenance | Approved proposal, source snapshots and hashes, configs, splits, checkpoint hashes, predictions and controls saved before interpreting novel outcomes. No change to pinned old learners/results. |

## Resolved findings

The prior frozen-code engine cannot be reused wholesale: task conversion
detaches tensors, standardization adds feature normalization and clipping,
the library clips intermediates, source episodes stay fixed, target splits
differ from the nested protocol, and top-k routing does not implement the
specified deterministic tie rule. Reusing its program syntax is compatible;
the new implementation reuses its grammar only and replaces those behaviors.

The following findings were fixed before acceptance:

- Distinct source-head and fresh-probe initialization streams prevent accidental
  reuse of the source head's initialization in the common encoder assay.
- The final grader includes the noise criteria and a conservative same-run
  conjunction: two of three paired seeds in every dataset must jointly pass
  both accuracy tests and beat every encoder control in direction. These
  details were recorded before data generation in the implementation notes.
- Shuffled-library matching requires both accuracy and functional necessity;
  its encoder's clean fresh readout remains a separate descriptive diagnostic.
- Physical cubic signs account for input/root signs and the signed affine
  factor matching. Raw libraries do not inherit a post-DSReg assignment.
- Loss/gradient scale and convergence flags are computed from the fixed
  training milestones and gradient windows, without choosing new checkpoints.
- The initial epsilon-based coefficient normalization permitted arbitrarily
  small effective mechanism norms. It now normalizes in float64 and rejects
  zero/nonfinite directions; tiny nonzero vectors retain norm one.
- Encoding initially duplicated the `mean` keyword from DSReg state and would
  fail at serialization. Axis statistics and DSReg state are now distinct.
- Encoding, probe, and actual-library completion markers validate dependency,
  checkpoint and prediction hashes. A partially written code archive is not
  mistaken for a completed encoding job.
- Exceptions have durable traceback/source records, finish the other jobs in
  the stage, stop later campaign stages, and cannot trigger silent retries.

## Independent checks and measured gradient proof

The independent test module is `test_encoder_reuse_independent.py`; the
reproducible audit driver is `audit_encoder_reuse_acceptance.py`.

`../.venv/bin/python -m unittest test_encoder_reuse_independent -v` passed
23 of 23 checks. Complete discovery passed 53 of 53 checks. The final audit
driver repeated the complete suite successfully in 4.035 seconds, verified all
30 pinned upstream source hashes, and wrote the machine-readable acceptance.

The following uses the actual `source_task_loss` and `CalibratedEncoder`
implementation, a fixed nondegenerate route, and the source task loss alone.
No base image loss contributes to these gradients or updates.

| Encoder parameter | Reuse gradient norm | Adam update norm |
|---|---:|---:|
| First layer weight | 2.471567 | 0.07054149 |
| First layer bias | 0.063633 | 0.00293935 |
| Second layer weight | 0.947379 | 0.02879934 |
| Second layer bias | 0.151949 | 0.00293938 |
| Output layer weight | 0.969933 | 0.00509111 |
| Output layer bias | 0.280876 | 0.00051961 |

All gradients are finite. Changing source query labels with the selected route
fixed changes the concatenated encoder gradient by norm 8.147057. The
blocked-gradient condition has no encoder task gradient and leaves encoder
parameters bit-for-bit unchanged after the corresponding task-only update.

A separate two-update fixture exercises the real `train_job` optimizer loop
with the base loss set to zero. It likewise changes all encoder layers in the
reuse arm and none in the detached arm. This is a software acceptance fixture,
not a run of the scientific protocol. Actual source-stage experiments will
also save per-layer task/base gradient measurements.

The independent target-query perturbation check preserves weights, routes,
predictions, baseline selections, and normalization while changing errors.
The scratch control passes the same query-label invariance check and its saved
weights replay the measured prediction error. Quadratic-control checks verify
gradients through both support and query features. Other checks cover exact
source/target definitions, generator formulas/norms, tie rules, no forward
clipping, mechanism bounds, deletion gates, single-coordinate shortcut rejection,
and actual encoding completion/resume behavior.

## Operational interpretations fixed before results

The notes in `ENCODER_REUSE_IMPLEMENTATION_NOTES.md` resolve unspecified details
conservatively without changing the approved proposal or weakening its gates.
The same-run condition is intentionally stronger than accepting two pooled
averages from different successful seeds. Fresh source-readout selection uses
mean task validation NMSE consistently for every encoder and basis. Readout
metrics and stored predictions use the single global source outcome units;
NMSE is affine-unit invariant, and the source mean/scale are saved.

The main representation and actual-library scores remain distinct. A positive
outcome requires more than correct software or good factor recovery. Source
fit failures, dimension failures, invalid oracle-probe diagnostics, failure of
new-computation accuracy, and failure of necessity/shortcut/noise gates remain
possible and must be reported.

## Verdict

The implementation matches the approved encoder-learning experiment and the
recorded pre-run interpretations. The reuse loss actually reaches and updates
the encoder. The scientific campaign may begin using the accepted hashes in
`encoder_reuse_implementation_acceptance.json`. Any learner-source change
invalidates that acceptance until re-reviewed. No full experiment was run by
this reviewer, and this approval does not predict scientific success.
