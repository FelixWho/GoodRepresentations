# Final independent review of the encoder composition proposal

Verdict: **LOOKS GOOD — no unresolved blocking issues for the stated
controlled visual-algebra proposal.**

Approved proposal SHA-256:
`38b496c2ac874202894d4e87a3c1d690ea7527d93c9795493d60b836742ea6f3`.

I reviewed the complete final artifact, including its changes from revision
two, and verified that the main proposal and immutable revision-three snapshot
have this hash. No experiments, training, numerical sweeps, learner tests, or
learner-code execution were performed. Reading documents and checking their
identity do not establish implementation correctness or predict a positive
experimental result.

## Final clarifications are resolved

The proposal now specifies an exact one-hot forward state, its softmax
surrogate backward Jacobian, and the table contraction that propagates learning
signals into both children. It explicitly requires higher derivatives through
the four inner updates and rejects integer indexing without a reader gradient
path. It correctly calls this a biased discrete-gradient estimator rather than
the derivative of the hard-state computation. The bit-exact forward requirement
preserves the finite information interface.

The necessity score now distinguishes algebraically ineligible classes from
missing coverage. Pair-set propagation is exact here because the leaves of
different subtrees are independently sampled; it combines original and ablated
semantic evaluations for every possible assignment without needing exponential
enumeration. Only oracle-ineligible classes are omitted. Every eligible class
still requires sufficient observed sensitive nodes, all counts are published,
and an empty eligible set cannot pass. The ordinary seven-class semantic
coverage requirements remain intact.

## Why the proposal is solid within its stated scope

The encoder produces part and compound states from a complete image before
any target query or fitting. The actual lower states feed higher nodes through
the same learned bodies. A direct permutation readout cannot perform a missing
composition. Independent intermediate semantics, complete operation tables,
unseen same-body nesting, larger root compounds, propagated state replacement,
and source-selected body removal must all support the claim. Separate primitive
recovery, root prediction, compression, and nominal weight sharing cannot
substitute for those gates.

The exact value-erased structural channel, local value reader, hard ports,
fixed root naming, source-only meta-updates, fixed final checkpoint, and
grader-only private information address the important shortcut routes.
Global code recoding transports the naming map correctly. Alternative
depth-dependent code languages and semantically equivalent parses receive
appropriately narrower interpretations rather than being declared universally
noncompositional.

The same-architecture ordinary prediction control is essential. A positive
representation result can coexist with no added benefit from the transfer
loss, and the document says so. The detached-reader control and future gradient
audit address whether that loss actually trains visual perception. Lower
accuracy than a flexible predictor is permitted, while compound-state semantics
remain mandatory.

## Scope of this approval

This is an implementable unit test of a learned shared semantic algebra inside
an image encoder. Its grammar and simple value-erasing renderer make the
hierarchy recoverable by a fixed pixel-derived parser. It does **not** test
discovering arbitrary relational wiring from unstructured images, nor does it
give a general JEPA regularizer. The seven-state cardinality and two-body budget
are supplied priors; individual values, per-image parts, counts, and trees are
not supplied annotations. These limitations are explicit in the proposal and
must remain explicit in any presentation of its results.

The protocol can now be handed to a future implementer and independent code
auditor. Approval concerns the experimental question, comparison, safeguards,
and conclusions. Implementation acceptance checks, optimization success,
semantic recovery, and any incremental objective benefit remain untested.
