# Independent review of the encoder reuse proposal

Verdict: **NEEDS REVISION**.

The central design now asks the correct question. The reuse loss updates the
whole-image encoder during source training, and a common fresh-readout assay
separates representation quality from the jointly trained library. The
independent-mechanism and ordinary-prediction controls are meaningful. The
proposal also correctly declines to inherit DSReg's theorem after modifying
the encoder objective.

I have not run training, tests, numerical checks, or learner code. The blockers
below concern the protocol and the meaning of its conclusions.

## Blocking issues

1. **Different encoder checkpoint selection can confound the primary contrast.**
   In “Checkpoints and implementation acceptance before future training,” the
   treatment and supervised controls select encoders using prediction plus
   base loss, while the image-only encoder uses base loss alone. This changes
   both the gradient treatment and the rule for choosing its encoder. Make the
   fixed final 8,000-source-update encoder the primary checkpoint for every
   arm. Source-selected checkpoints can be secondary, explicitly labeled as
   the effect of training plus selection. This also avoids calling prediction
   losses from different head classes a common selection criterion.

2. **The data and source episodes are not fixed well enough to reproduce the
   comparison.** In “Source tasks and genuinely withheld compositions,”
   “a fixed generator-only rule” is unspecified, as are the selected target
   bindings. Specify the exact six source bindings for each private dimension,
   all target bindings, and the data counts/splits. Specify source support and
   query counts, whether episodes resample each update, base batch size,
   route-refresh cadence/tie breaking, and how the quadratic arm consumes the
   exact same labeled rows. In particular, “source outcomes standardized” must
   name a single source-training-only global mean and scale. Per-task
   standardization changes task output units and can break the shared fixed
   mechanism composition. The protocol should also distinguish estimated
   encoder width from the private dimension used only by the generator.

3. **The query-label invariance check contradicts source training as written.**
   The failure table says perturbing query labels must leave trained weights
   unchanged. Source query labels are precisely what should train the encoder.
   State that invariance applies to held-out target queries only. Add the
   complementary positive requirement that changing source query labels changes
   the reuse gradient into the encoder on a nondegenerate test fixture, while
   holding the support-selected route fixed. It should change source training
   and must not change target routing.

4. **Several shortcut checks have no defined comparison or rejection rule.**
   “Product-like,” “mixed trees must require both,” “conditional prediction,”
   “gains that depend on active clipping,” and “source-answer probes” do not yet
   specify what is measured or fails. Add a support-fit affine single-coordinate
   target predictor, not just copies under the library's fixed output scale:
   otherwise an encoder can store a scaled answer and escape the copy test.
   State that fitting a source-answer probe successfully is not itself a
   shortcut—legitimate factor codes also predict source outcomes. Define the
   grading-only mechanism classification or functional test, necessity margins
   for mixed tasks, and which basis/assay must satisfy these gates. Prefer no
   forward clipping at all, or specify an unclipped replay and a numerical
   tolerance; logging clipping without a rule is insufficient.

5. **The primary encoder assay can fail because the common readout did not fit,
   but there is no prespecified validity diagnostic.** “If source fitting has
   not converged” is not operationally defined. The fixed 600-by-three fresh
   probe budget may be adequate in dimension four and fail on a larger grammar
   or a different code basis. Plan a separately isolated true-factor positive
   diagnostic using exactly the same task family, source labels, grammar, and
   probe budgets for each dataset. It is not image evidence and must not tune
   the main runs. Define what diagnostic failure means: an invalid/inconclusive
   assay at the stated budget, rather than a negative result for representation
   learning. Also define a source validation error/learning-curve criterion for
   “optimization-limited,” and report loss/gradient scale so a single
   overwhelming auxiliary-loss weight is not treated as a verdict on every
   possible reuse objective. No extra training is required for this proposal.

6. **The representation transformations and grading bases need exact separation.**
   “Original basis” versus “Whitening and DSReg” does not say whether the former
   is raw encoder coordinates, per-coordinate standardization, or full
   symmetric whitening. Full whitening can mix axes and cannot support a direct
   axis-discovery claim. Define the input of every head and grader, the
   calibration data used for every mean/scale/covariance, and which frozen
   library is valid in each basis. State explicitly that the factor-recovery
   gates for the primary combined-recipe endpoint are post-DSReg; report raw
   coordinates separately. A gain only after DSReg supports usefulness of the
   learned representation in that pipeline, rather than proving the reuse loss
   itself discovered physical axes. The current high-level caution is right;
   the readout and metric definitions must follow it.

## Nonblocking improvements

- The treatment's threshold of 0.02 absolute and 20% relative NMSE versus every
  control is stringent but legitimate if fixed in advance. Treat it as a
  practical decision rule, not a significance test. Three datasets do not
  establish broad generality; the proposal already says so.
- Shared versus independent libraries intentionally change source-head
  parameter sharing and total parameter count. The proposal discloses this
  correctly. The supported conclusion is the effect of the specified shared
  mechanism training procedure, not a universally architecture-independent
  property of a scalar regularizer.
- Dimension-estimation failure is a pipeline failure. It does not establish
  that the reuse objective fails at a sufficient representation capacity.
- The common fresh-head assay intentionally measures utility for this bounded
  learner. Poor results do not prove the information is absent from the code.

## Claim I would approve after resolving the blockers

For the specified synthetic image/task family and fixed training procedure,
allowing a shared-mechanism source loss to update the encoder improves that
encoder's utility for withheld nonlinear compositions relative to both
blocked-gradient and same-outcome supervision controls, as measured through
the same fresh readout. Separately, the jointly trained library demonstrably
reuses the same learned computation on new arguments with frozen weights.

This would not prove causal recovery, universal avoidance of entangled
solutions, natural-image success, arbitrary unknown mechanism discovery, or
fully unsupervised learning. Those stronger claims are not necessary to answer
the user's target question empirically.
