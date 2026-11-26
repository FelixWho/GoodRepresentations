# Independent implementation audit of encoder composition

**Verdict: ACCEPTED. No unresolved blocking issues in the implementation of
the approved protocol. The scientific learner campaign may start.**

Auditor: separate agent `/root/composition_implementation_auditor`. The approved
proposal is unchanged, SHA-256
`38b496c2ac874202894d4e87a3c1d690ea7527d93c9795493d60b836742ea6f3`.
Acceptance applies to the exact five source hashes in the accompanying
[audit record](../../../../results/encoder_composition_20261103/sources/ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json). Changes require
another acceptance. The auditor did not implement the learner, generator,
training worker, grader, or campaign driver.

## Code matches the intended experiment

The private generator implements the specified three renderers, eight source
layouts and counts, independent validation data, and the pinned 456 target
patterns. Each world contains 12,974 training and 58,368 target images. The
target manifest is disjoint from source expression patterns, with 64 larger
patterns at each of six, seven, and eight leaves and equal root-operation
counts. Exact integer pixels, integer balanced noise and block sums preserve
the value-erased structural channel.

The source-only worker imports no generator or private grading module and
reads only public source pixels/root outcomes. It fits equality classes and
grammar roles from structural pixels, verifies the source arrays' structural
equality, and orders groups by their pixel-derived hashes. Local patches are
cached only after that image-derived parsing. Fresh patch noise is the exact
observable marginal of whole-image noise; ignored operator noise cannot enter
the visual reader or change structural sums.

The encoder has the specified two 16-channel convolutions, ReLU, spatially
retained linear seven-logit leaf output, two free seven-by-seven-by-seven
tables, hard semantic ports and fixed root naming. It returns the existing
complete hierarchy. The final readout cannot create a missing compound.
Global image features, continuous confidences and true trees cannot reach
semantic routing. Root logits terminate at cross-entropy.

All four temporary table updates use SGD at 0.1 with higher-order graphs.
The combined loss, ordinary condition, and blocked-reader condition match the
proposal. The same five image/outcome batches are used across conditions,
with one outer update. The frozen parser/cache and shared numerical CNN
weights during inner steps justify sharing the CNN graph across those steps.

The 27-run driver fixes three renderer seeds, three learner seeds and three
conditions, with 1,000 warmup, 3,000 main and 250 final updates. Sampling details
left open in the proposal are documented in the implementation notes. Each run
has 1,104,000 image presentations and 4,250 outer optimizer steps. Additional
inner and diagnostic work is counted separately. The campaign gate checks
approved proposal/code hashes, complete current reference identities and data
hashes, and executes frozen source snapshots. Resume checks bind source data,
implementation, configuration, proposal and checkpoint identity.

## Reuse loss actually updates the visual encoder

An independent test used five valid source batches of 64 images each, with
ordinary root loss disabled, four differentiated inner steps, and the actual
reuse-only Adam update at learning rate 0.001. Every visual parameter block
received a finite nonzero gradient and changed: both convolution weights and
biases and the local output weights and bias. Gradient norms ranged from
\(1.7730\times10^{-4}\) to \(3.8804\times10^{-3}\); update norms ranged from
\(2.6446\times10^{-3}\) to \(1.1679\times10^{-1}\). Both operation tables
also received nonzero gradients, with separate norms 0.09894 and 0.005620.

The matched detached reuse path had no visual gradients (`grad is None`) and
exactly zero visual parameter movement under fresh Adam moments. The numerical
reuse losses agree between active and detached paths. Existing optimizer
momentum therefore cannot account for the positive update test.

A stronger test detached the query image features while preserving support
dependence through inner updates. Every visual parameter block still received
nonzero gradients, ranging from \(5.7905\times10^{-6}\) to
\(1.3190\times10^{-4}\). Full-inner and first-order visual gradients differ.
This verifies the support-update path as well as direct query gradients.

Independent analytic-Jacobian and double-backward checks agree with the stated
softmax surrogate. The forward states remain bit-exact one-hot, and all 49
one-hot input pairs select precisely the intended table row. This verifies the
approved biased estimator; it is not a derivative proof for the discontinuous
hard forward computation.

Runtime will repeat fresh-Adam probes after warmup and at the middle and end
of main training. These are saved without changing deployed weights. An
ordinary or blocked condition's structural verdict does not depend on an
unused counterfactual reuse gradient being nonzero. Incremental objective
attribution requires observed active reuse updates in each passing transfer
run. Zero gradients at convergence are reported rather than automatically
misclassified as a broken computational graph.

## Grading checks and independent evidence

Nineteen independent tests passed with:

```sh
../.venv/bin/python -m unittest -v test_composition_audit_independent
```

They cover generator semantics/spans and erasure, parser spans across sampled
three-to-eight-leaf shapes, cache equivalence, integer noise, exact forward
ports, first and higher derivatives, actual optimizer updates, source-only
sampling/budgets, missing-state denominators, global semantic recoding,
exhaustive three-leaf replacement/eligibility calculations, and synthetic
reporting cases. Generator nuisance tests use sampled assignments; the exact
integer construction supplies the corresponding analytic invariance argument.

All seven full-corpus references completed with expected verdicts in each of
the three worlds: symbolic and transported global recoding pass; leaf-only
with external solver, root cache, random bodies, projection bodies, and
depth-dependent code languages fail the compound criteria. These calibrate
the grader, not learned perception or optimization.

The auditor separately replayed **75,264 symbolic donor cases** covering all
9,408 cells across the three worlds. An independent recursive evaluator
recomputed immediate-parent and propagated-root semantics and sensitivity,
checked donor values and distinct image pairs, and checked lexicographic
receiver/donor selection in 64 cells per world. All passed. The record is
`results/encoder_composition_20261103/independent_reference_replay.json`.

The semantic grader uses one source-fitted code bijection and one source-fitted
operator swap. Missing nodes stay wrong. Novel same-body parents, larger roots,
full truth tables, donor endpoints and necessity have separate gates. The
necessity subset and eligible classes come from independent algebra, with
source-only replacement selection and root naming respected. Target weights
remain frozen, with before/after digests and saved predictions for later replay.

Synthetic aggregation tests ensure that update evidence belongs to the actual
passing reuse runs and that ordinary-training structural success is preserved
when transfer training fails. Summary medians cannot override individual gates.

## Limits of acceptance

No scientific learner result is claimed by this pre-run audit. One-step
gradient checks, reference calculations and runtime benchmarks are acceptance
tests. Learned semantic recovery, source optimization, unseen composition
performance and any incremental objective benefit remain to be measured.

The supplied grammar, easy pixel-derived segmentation, two-body budget,
seven-state interface and value-erasing renderer remain major priors. A
positive campaign would concern this controlled visual algebra. It would not
establish arbitrary relational wiring discovery or a general JEPA objective.
