# Stages 0–1: order and held-out labeled combinations

The [supplied protocol](../../resources/order_supplied_protocol.md) and
[handoff](../../resources/order_handoff.md) define the experiment. Only Stages 0 and 1
are authorized here. No neural interaction head or encoder adaptation is run.

Resolved repository choices, fixed before smoke outcomes:

- Use the dimension-generic two-layer cubic renderer, generalized to five
  coordinates through `OrderWorld`. Keep the four previous correlations
  .9, .7, .4, .15 and insert .55: rho=(.9,.7,.55,.4,.15). Keep warp strength .2,
  the observed anchor family, and the exact previous JEPA training settings
  (5,000 updates, width 64, batch 256, logdet + SIGReg weight .1).
  This is one fixed renderer across seeds. The separate supplied exact-factor
  pilot used a different correlation vector; it remains a control.
- Hash namespace/stream/index with SHA-256, taking eight bytes big-endian.
  Namespaces `order_front_v1/smoke` and `order_front_v1/confirm` are disjoint.
  The renderer uses a common fixed `order_front_v1/renderer/0` seed. The reused
  training routine derives its initializer/minibatch/direction seeds from the
  namespaced encoder seed; each nested stream is deterministic and independent
  of evaluation streams. Save resolved configurations and checkpoint hashes.
- Reuse label-free residual-joint recovery and its original 4,096 normalization,
  10,000 fitting, 4,096 selection and 4,096 diagnostic sample budgets. The
  designated observed anchor is supplied benchmark structure. Compare frozen
  whitened JEPA coordinates against their recovered rotation; never use an
  oracle rotation as method input. No factor labels select either base.
- Follow all supplied head banks, widths 30/10, lambda values, validation
  selection, source/target test counts, label budgets, five noise repetitions,
  and coefficient bound 2. Include raw pair/triple expansions as transparent
  small references alongside full 90-function Hermite pairs, the 360/370 banks,
  hard order-two, random pair projections, ten tanh2 products and compressed
  640-function bounded pair banks. Retain all lambda candidates in evaluation.
- The finite Gaussian-reference banks are analytically centered and orthonormal.
  Their covariance with the retained primitive coordinates is zero. The full
  exposed reference covariance is therefore exactly identity for orthonormal
  head projections; use this exact normalization, without jitter or empirical
  re-standardization. The bounded one-dimensional basis uses adaptive Gaussian
  quadrature, separate odd/even blocks and its full eight-dimensional rank.
  Save its transforms and Gram eigenvalues. The optimizer uses the actual
  empirical difference Gram, including both within-view terms. Its objective
  is the supplied **trace** penalty; report the entire-span operator leakage
  analytically and use it for the prescribed eligibility rule.
- Head selection receives only full-support unlabeled fitting/validation pairs.
  Fit and save both bases' heads before evaluator targets are opened. For every
  seed all methods use the same source/target inputs, tasks and noise. Sign-pair
  and complementary-triple source labels use exactly the same noise, since the
  noiseless source labels coincide. Ridge is constrained in the full analytic
  reference frame; its scalar trust-region multiplier enforces the norm bound.
- Use 32,768 independent actual-world reference samples for covariance and
  dependence diagnostics. Actual-world contrasts are a separate evaluation-only
  Monte Carlo diagnostic: 2,048 independent pairs, all ten coordinate triples,
  the exact 1/8 sum normalization. This new diagnostic budget is fixed before
  smoke outcomes; the supplied protocol does not set a separate world-contrast
  sample count. Recompute the renderer, frozen encoder and complete head at
  every corner. Save matrices/spectra and report estimates, not certificates.
  Rank-invalid world diagnostics are explicitly flagged; no hidden truncation
  changes a representation or readout.
- Primary comparison is recovered-base 360-bank selected order control versus
  its lambda-zero control, width 30, smooth targets, 128+128 labels. Report paired
  Student-t intervals, one-sided source noninferiority upper bound against .02,
  and target gain relative to the .02 practical threshold. Comparisons to hard
  Hermite and bounded pairwise controls are essential evidence and are reported
  regardless of direction. Width 10, original coordinates, all remaining task
  families, and lambda curves are secondary. Average tasks/noise within seed.

Three smoke encoders precede twenty new confirmatory encoders. Stage 0 must
pass before either launch. A configuration change needed for a numerical smoke
failure must be documented here before confirmatory submission. Outcomes that
are poor on both source and target must be reported as coverage/base limitations,
not as successful transfer from a small gap. Stage 2 remains unrun regardless of
whether a numerical gate would allow it.

## Smoke decision

Stage-0 job 4661733 and six additional unit checks passed. Training array
4661772 completed all three seeds. Evaluation 4661793 failed before opening
labels because the base-only empty head had no largest eigenvalue; the corrected
4661801 completed all three evaluations. Failed artifacts/logs are preserved.
This was an implementation correction, not a model or budget change.

The recovered base supports smooth tasks through the fixed tanh-pair reference
(about .10 source/target MSE). Spectral heads remain near unit risk on both
splits. Their low empirical alignment can reflect reduced feature variance
under learned codes rather than useful task coverage: the declared Gaussian
reference does not match all moments of a learned base. Keep the exact supplied
solver and reference frame. Do not fix this negative outcome by silently
whitening on learned-code data or tuning against task labels. Report actual
head variance alongside leakage and covariance diagnostics. Proceed to the
20 prespecified fresh confirmatory seeds with all configurations unchanged;
no Stage-2 experiment is authorized by this decision.
