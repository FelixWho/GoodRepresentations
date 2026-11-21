# Final independent review of the encoder reuse proposal

Verdict: **LOOKS GOOD — no unresolved blocking issues for the stated empirical
question.**

Approved proposal SHA256:
`071cbd71392650f4dc130318b179945bae8a42e82cda3c24ccbe2a0b8e4a9ef6`.

I read the complete v3 proposal, including its objective, controls, tasks,
decision rules, shortcut checks, diagnostic interpretations, and implementation
acceptance requirements. I verified that the main proposal and its immutable
v3 snapshot have this same hash. No experiments, training, tests, numerical
sweeps, or learner code were run.

## Why the proposal answers the intended question

The source query loss updates the entire image encoder through the composed
mechanisms. The encoder is frozen only for its subsequent representation
assays and new-task evaluation. The required backward-path check, source-label
gradient check, optimizer audit, and training-time gradient logs directly
address the mistake in the previous experiment.

The primary comparison discards the jointly trained heads and fits the same
fresh bounded readout to every frozen encoder. It therefore measures a
property of the learned representation rather than giving the treatment
credit merely for better-trained head weights. Fixed-final encoder checkpoints
avoid arm-specific checkpoint selection as an alternative explanation.

The blocked-gradient control tests the effect beyond base image learning.
Independent per-task mechanisms and support-fitted quadratic predictors
control for meaningful outcome supervision and local arithmetic prediction
without cross-task mechanism sharing. Their deliberately different head
capacity and adaptation rules are disclosed. The closest structural contrast
is shared versus independent mechanisms; the conclusion concerns this
specified training procedure, not a universally effective scalar regularizer.

The new cubic targets are absent from source tasks, require several independent
physical factors, and cannot be solved by a quadratic function of ideal factors.
The actual-code affine, spline, linear, and one-call competitors test whether
the encoder has already moved the whole answer into a simpler readout.
Body-identity and removal/rerouting gates establish useful functional reuse
separately from factor recovery. The one-factor counterexample now explains
why several coordinate indices and cross-products alone are insufficient.

No variables, masks, formulas, factor assignments, or true count enter the
main learner. Pixel-only width estimation and its failure rule are explicit.
Scalar source outcomes still provide task supervision, correctly preventing a
fully unsupervised claim. No controlled world interventions or next-step
prediction targets are required.

DSReg is applied identically after encoder training; it cannot interrupt the
reuse gradient. Raw, standardized, whitened, and DSReg bases have separate
interpretations. The proposal does not inherit DSReg's conditional theorem for
the modified encoder objective. The main physical-variable gate is explicitly
post-DSReg; direct physical-axis discovery by the reuse loss alone is a
separate, narrower claim.

## Resolution of the remaining second-review blocker

The shuffled-source diagnostic now distinguishes two legitimate questions:

- Its original frozen shuffled-trained library is the negative control for
  learning mechanism bodies from meaningful source outcomes.
- Its frozen encoder under a clean fresh readout may legitimately succeed
  through base image learning and DSReg. It is descriptive, not a required
  fourth primary comparator, and is not required to fail.

The matching criterion and consequences for attribution are stated. Unexpected
success prompts investigation instead of an automatic allegation of leakage.
This resolves the final blocker without adding another experiment during
proposal review.

## Approved conclusion and limits

A result passing the fixed criteria would support that, for these synthetic
image worlds, task family, initialization, capacity, loss weight, and compute
budgets, shared-mechanism training improves the encoder's utility for withheld
nonlinear compositions beyond the stated controls. The separate actual-library
assay would establish reuse of the trained frozen bodies on new compositions.

The proposal can also produce a negative fixed-budget result, an invalid
bounded-readout assay, a dimension-discovery failure, or a representation-only
improvement without successful reuse. Those outcomes are distinguished rather
than relabeled as success.

Approval is of the protocol, not a prediction that it will pass. It does not
establish universal exclusion of entangled solutions, arbitrary mechanism
discovery, natural-image success, causal identification, or a theorem about
every optimum. Future implementation must still satisfy the documented
acceptance checks before any full training is authorized.
