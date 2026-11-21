# Independent review of the encoder composition proposal, revision 1

Verdict: **NEEDS REVISION.** The scientific direction is sound for the narrow
unit test it states. Three protocol details still block an unambiguous positive
verdict; they do not require experiments to fix.

Reviewed proposal SHA-256:
`bdee99984638f21f0b77e76b5a9fef0e868a013d62907fbf6b252bad72341416`.
I read the complete proposal and verified that its main file and immutable
revision-one snapshot have this hash. I did not run experiments, learner code,
tests, numerical sweeps, or optimization. This is an independent conceptual and
protocol review.

## Why this addresses the new question

The proposed representation contains states for actual visible compounds before
any downstream query. Those states are consumed by higher nodes in the same
encoding computation, using the same learned finite-state bodies. An external
solver cannot create missing states during grading. Independent semantic
grading, unseen nesting, and replacement diagnostics make this stronger than
factor recovery or showing that a prediction head can reuse a function.

The proposal also avoids the old boundary mistake: a nominal decoder that
actually builds this input-intrinsic reusable hierarchy would qualify. Merely
renaming the old task-conditioned program would not. The root-only cache and
perfect-primitive/external-solver examples test that distinction.

The meta-objective explicitly differentiates query error through the source
body updates into the visual reader. Its matched ordinary-loss control has the
same hierarchy, shared bodies, source data access, and outer updates. This
separates the existence of learned encoder compositions from any incremental
benefit of the transfer objective. Success of all conditions would support the
architecture plus supervision, not a new loss advantage.

## Blocking revisions

### 1. Make structural value erasure exact in the implemented representation

The critical no-shortcut argument currently depends on floating-point pooling
and zero-sum noise being exactly invariant. Mathematical zero-sum augmentation
does not ensure bit-identical floating-point structural inputs. Any residual
value information also defeats canonical structural hashing and can create
more than eight source groups. This safeguard needs an exact data format,
not a tolerance-based numerical assertion.

Use integer pixels, bounded integer zero-sum block augmentation, and exact
integer block sums for the structure view. Specify foreground/background sums
and demonstrate analytically that every value pattern and augmentation has
the same structural array. Require an implementation audit of all routes into
the parser and operation gate. The parent's proposed integer-format revision
would resolve this blocker if included precisely.

### 2. Fully define the five coarse templates and parsing tie rules

Widths and the description "distinct connected coarse shapes" do not define
five recoverable classes after pooling. In particular, the two four-pixel-wide
parentheses each occupy only one coarse column; their distinction requires an
explicit vertical pattern or other specified coarse difference. Blank-column
segmentation also requires no internal empty column in a glyph.

Give concrete coarse arrays, alignment, and padding. With exactly five coarse
arrays, use equality classes rather than an unspecified clustering optimizer.
Define which glyph dimensions/vertical positions are retained during
normalization and how ties between grammar-role assignments are broken. Every
crop must remain derived from pixels. This is a fixed easy visual front-end,
not learned unrestricted part discovery; the draft already acknowledges that
limit appropriately.

### 3. Make passing novelty strata explicit, and define the donor endpoints

The primary thresholds currently require aggregate same-size and six-to-eight
leaf compound accuracy, while merely reporting every operation-pair/depth
stratum. Many shallow, familiar compounds can dominate those aggregates. A
model can therefore meet the stated aggregate gate while failing the new
same-body-on-compound context that motivates this experiment.

Predefine gates for the actual novelty cases: at minimum unseen \(S/S\) and
\(P/P\) parent-child pairs, and the six-, seven-, and eight-leaf root compounds,
with value-balanced scores. Define the source of each denominator rather than
silently omitting absent classes or spans. Equivalent tolerances are fine, but
reporting without a gate is insufficient for the central positive claim.

Similarly, "parent/root states" leaves the donor assay's scored endpoint
unclear. Define immediate-parent correctness and propagated-root correctness
as separate scores, specify which gates use each, and choose donor/context
triples deterministically across the promised shape/depth strata. Table
correctness and immediate-port consistency alone cannot substitute for testing
the complete frozen hierarchy on new nesting.

## Other details to fix or clarify

- State nonzero random table initialization and the local-reader initializer.
  Symmetric or zero tables can eliminate the intended starting gradient to the
  reader. A future gradient-path acceptance check is necessary but is not an
  initialization rule.
- The global-recoding reference must transport the fixed root-ID-to-label
  naming map as well as reader codes and bodies. Conjugating the bodies alone
  changes root predictions under an unchanged naming map. Clarify this rather
  than demanding two incompatible invariances.
- Define the necessity subset precisely. Choose the constant/projection on
  source root loss, then use the independent algebra with that same semantic
  replacement to identify affected target compound nodes. Do not choose the
  subset from the learned model's observed target errors. The phrase
  "source-selected sensitive target stratum" currently obscures this.
- The local CNN's global pooling may alias some microtexture arrangements.
  Retaining local within-glyph spatial information, or an independently
  specified future perception-capacity check, would make a negative result
  easier to interpret. Do not select glyph codebooks using target performance.

## Analytic attacks and their interpretation

A constant seven-state code cannot name all seven source outcomes. A projection
body can occasionally predict correctly, especially on multiplication by zero,
but fails exhaustive two-input semantic tables and sensitive-context tests.
Source-frequency weighting and value-balanced grading prevent zeros from
dominating the result.

Perfectly disentangled leaf values plus an external solver can have perfect
root predictions and still lack the required compound representation. Conversely,
a globally permuted, semantically faithful algebra is a valid positive and must
remain so after transporting its root naming convention. A depth-dependent code
language may be compositional under a broader definition; rejecting it here is
appropriate only for the explicitly stated common-interface hypothesis.

Hard finite ports and a value-erased controller block common continuous side
channels and whole-image precomputation routes. They do not constitute a
universal identifiability theorem. The independent truth tables, intermediate
meanings, frozen novel-context execution, and necessity checks still have work
to do; the proposal correctly refuses to equate nominal weight sharing with
learning semantic reuse.

## Scope assessment

The grammar, finite semantic cardinality, two-body budget, simple segmentation,
and value-erasing renderer are substantial supplied priors. The experiment
does not provide individual value labels, a true variable count, per-image
trees, masks, or world interventions to the learner. Model-state substitutions
are grader-only diagnostics. This is a feasible structured visual-algebra unit
test, not yet a general-purpose objective for discovering mechanisms in natural
images or a JEPA world model. The draft states that distinction clearly.

Once the three blocking items are resolved, the proposal can provide a solid
test of its narrow claim even if prediction accuracy does not beat the controls.
Approval must wait for review of the revised complete document.
