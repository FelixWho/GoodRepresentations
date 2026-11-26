# Independent review of the encoder composition proposal, revision 2

Verdict: **LOOKS GOOD — no unresolved blocking issues for the stated controlled
visual-algebra experiment.** Two implementation clarifications below should
be carried into the final artifact and checked again if the document changes.

Reviewed proposal SHA-256:
`8d6909ad7b590815f0e4e75e2760d795191c12dbbae62907bdc62837808310bf`.
I read the complete revised proposal and verified that the main file and
immutable revision-two snapshot share this hash. I reviewed the changes against
the full scientific question and my first review, rather than only checking
that the prior headings were addressed. No experiments, model training,
numerical sweeps, learner tests, or learner-code execution were performed.

## Resolution of the blocking issues

**The value-blind structure channel is now exact.** Integer source pixels,
integer zero-sum noise, and integer block sums preserve precisely the same
structural input for every primitive-value assignment at a fixed layout.
No floating-point comparison is needed for either parsing or the source-layout
hash. The value reader receives high-resolution pixels only after the
pixel-derived atom span is selected. The proposal explicitly forbids value
features or confidence from entering the parser or operation gate.

**The visual parser is now implementable without private parts.** Five
explicit coarse arrays, retained vertical placement, blank-column boundaries,
equality classes, and finite grammar-role enumeration define its behavior.
The two delimiters remain distinct after pooling. No glyph contains an
internal completely blank column. The resulting local atom patch cannot
contain another primitive. The parser is openly a fixed easy front-end, not
an unsupported claim of learned natural-image segmentation. Failed spans
remain in the grading denominator.

**The primary gates now test the novel compositions themselves.** The revised
protocol scores the parent of an unseen same-body edge, rather than its
familiar children, and gates both operation types at each larger image size.
Larger root compounds also have their own threshold. The donor assay separates
immediate-parent meaning from propagation through the whole receiving tree,
uses independent algebraic answers, and defines coverage and deterministic
selection. Overall shallow accuracy cannot replace these tests.

## Why a positive result would go beyond disentanglement and decoder reuse

Only an already-existing hierarchy of states is graded. A perfect list of
primitive values cannot pass by fitting a solver after encoding. The compound
states must share one semantic code system, agree with the independent
two-input operation tables, and be actually consumed by higher nodes. Frozen
state replacement and body removal check their execution role. Root accuracy,
nominal weight sharing, and the identity that a parent equals the body that
created it are each explicitly insufficient.

The meaningful boundary is the image-intrinsic representation, not whether
the programmer names a component encoder or decoder. A different architecture
that exposes the same genuinely reused compound hierarchy could qualify.
This avoids claiming a scientific distinction from a software rename.

The local finite interface rules out several obvious shortcuts: no leaf code
can contain all variables, no continuous confidence channel crosses semantic
edges, and the value-erased controller cannot compute an instance-specific
answer. Constants, projections, hashes, and invalid hierarchies can still be
learned, but the independent semantic and novel-context gates reject them.
Optimization collapse remains a possible empirical outcome, not something the
proposal claims to have proved impossible.

## Objective attribution and practical scope

The reuse loss updates the local visual reader through source-only body
optimization, while the deployed encoder is frozen before all target tests.
The ordinary-loss control shares the architecture, source images/outcomes,
initialization, outer-update schedule, and final fitting phase. The detached
control isolates extra pressure on the reader. Additional inner optimization
cost is disclosed, so this is not a claim of compute-matched superiority.

The representation question and the incremental-objective question are
separate. All conditions may learn reusable encoder compositions; that would
not establish a benefit from the additional transfer term. Conversely, lower
prediction accuracy does not defeat the structural claim if the direct
semantic gates pass. These interpretations match the user's stated priority.

Supplied grammar, seven semantic states, two bodies, local perception, and
value-erasing rendering are major priors. They are not supplied per-image
variables or trees, but they substantially simplify the discovery problem.
The proposal is an informative finite visual-algebra unit test, not an
identified general-purpose JEPA regularizer or a natural-world mechanism
discovery result. Model-state interventions are frozen-model diagnostics;
no controlled world-intervention data are required for learning.

## Two final clarifications

1. Give the explicit hard-one-hot/soft-backward table contraction. Integer
   indexing and argmax by themselves kill gradients into the child reader.
   The stated straight-through estimator needs a differentiable contraction
   with exact one-hot forward values and softmax surrogate derivatives,
   including double-backward through inner updates. This is consistent with
   the proposal's existing estimator requirement, rather than a new method.
2. Distinguish structural semantic-coverage gates from oracle-sensitive
   necessity subsets. Some semantic classes can be ineligible for a particular
   constant/projection replacement by algebraic necessity. Macro-average the
   necessity difference over explicitly oracle-eligible original classes and
   report eligibility/counts; do not count ineligible classes as errors or
   silently discard rare eligible classes. The sensitivity set must remain
   independent of learned-model target predictions.

The fixed root naming map is now correctly transported in the global-recoding
reference, and the local CNN retains within-glyph spatial information. The
donor tests are correctly described as execution/interface audits related to
the full truth tables, not independent statistical replications.

Approval concerns this protocol and its limited conclusions. It predicts no
positive result and establishes no universal exclusion of entangled minima.
If the document changes to incorporate the two clarifications, the final
revision should be read and identity-checked before being called the approved
artifact.
