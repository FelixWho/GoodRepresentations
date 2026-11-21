# Independent implementation acceptance checklist

This checklist concerns the approved encoder-composition proposal, SHA-256
`38b496c2ac874202894d4e87a3c1d690ea7527d93c9795493d60b836742ea6f3`.
It is not an implementation acceptance or an experimental result. The separate
auditor must verify the completed code before the scientific campaign starts.

## Data and perception

- Seven independently drawn balanced microtextures; exact specified five coarse
  shapes, integer pixels, aligned gaps, and integer zero-sum augmentation.
- Integer block sums are bit-identical under value replacement and nuisance;
  source layout grouping cannot read floating-point residuals or values.
- Five pixel-derived equality classes; source-only grammar-role enumeration,
  deterministic ties, fixed vertical coordinates, exact span definitions.
- Count and atom crops derive from image pixels. Invalid or missing parses
  remain failures. No generator coordinates, leaf IDs, private trees or counts
  enter learner inputs or caches.
- The local reader is the specified two-layer 16-channel CNN, with flattened
  spatial map and seven outputs. It sees exactly one inferred atom patch,
  without position, context, outcome, batch statistics or sample identity.
- The structure reader/gate receive only exact value-erased structural pixels.

## Semantic computation and objective

- Two free seven-by-seven-by-seven tables, fixed output naming, and exact hard
  seven-state forward ports. Root pre-quantization logits terminate at CE.
- Hard one-hot forward and temperature-one softmax surrogate derivatives,
  including higher derivatives through all four SGD steps. No ordinary
  integer gather replacing the child-gradient path.
- Four table-only inner steps at learning rate 0.1 on other source layouts;
  heldout source query loss depends on the local reader both directly and
  through those updates. No numerical reader updates in the inner loop.
- Outer objective is half ordinary root loss plus half reuse loss. Ordinary
  condition aggregates the same five batches with one outer update. Detached
  condition blocks every reuse path to the reader while retaining ordinary
  root gradients and reuse gradients into the tables.
- Source-only inverse class weights, fixed initialization, Adam learning rate,
  gradient clipping, seed pairing, noise and image-exposure schedule.

## Independent gradient acceptance

- With ordinary root loss disabled, the actual reuse-only optimizer step has
  finite nonzero gradients and parameter changes in both convolutions, the
  local linear layer, and used tables.
- Equivalent detached reuse has no reader gradient and no reader movement
  under a fresh matched optimizer; old Adam momentum must not imitate learning.
- A support-dependence diagnostic distinguishes full inner differentiation
  from a first-order/detached-inner substitute.
- Forward ports are bit-exact one-hot even when surrogate gradients are active.
  Higher-order differentiation must preserve this value constraint.
- Runtime records cover actual main-training states after warmup, rather than
  relying exclusively on a random-initialization check.

## Protocol and grading

- All specified eight source templates and counts, independent validation
  assignments, pre-recorded target patterns and all target value assignments.
- Three renderer seeds, three learner seeds, three learned conditions; 1,000
  warmup, 3,000 outer and 250 final updates. No target-driven tuning or selection.
- Source-derived parser and all model parameters frozen before any target
  grading. Private grading cannot change the chosen checkpoint or weights.
- One source-fitted global bijection and source-only global operator alignment;
  compatibility with fixed root naming. No depth-specific or nonlinear probe.
- Denominators include all private visible nodes; direct novelty-parent,
  six/seven/eight-leaf root, truth-table and per-depth metrics are distinct.
- Donor cells are selected from private true nodes in deterministic order,
  preserving missing-model-state failures; immediate parent and propagated root
  scores are separate, including oracle-root-sensitive cases and all coverage.
- Best constant/projection replacement chosen by source hard root error only;
  oracle-sensitive target nodes and exact reachable-pair eligibility computed
  independently. Rare eligible classes cannot be silently dropped.
- Necessary-body and actual compound-input usage checks; all fixed thresholds,
  per-run gates, robust-positive and incremental-objective verdicts implemented.
- Before learner experiments: symbolic positive, factor-only/external-solver,
  root-only cache, random/projection, transported global recoding and depth-gauge
  reference cases produce their expected verdicts. The oracle references stay
  separate from the learner. Actual corpus coverage is checked on the reference.

The final audit will identify code locations, test commands and outputs,
remaining deviations, and an explicit accept/revise verdict. Neither acceptance
nor passing numerical reference checks predicts success of learned models.
