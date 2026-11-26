# Shared program encoder proposal: revision and review history

Proposal work only. No implementation, training, evaluation or old-job restart occurred during this refinement.

## Revision 1: bounded program execution

[Archived draft](../history/SHARED_PROGRAM_ENCODER_PROPOSAL_REVISION_1.md).

Replaced continuous image-derived argument vectors with discrete choices from a fixed learned dictionary. Shared variable-arity programs execute those arguments to produce the exposed encoder states. Added explicit accounting of argument and graph costs, finite inference and global graph proposals, and tests for functional reuse in existing consumers.

Self-review and discussion with the separate reviewer exposed a mismatch: marginalizing over equivalent descriptions could offset their prior cost through posterior entropy, while the deployed encoder still emits one hard description. This was not the intended per-image cost.

## Revision 2: charge the selected hard explanation

[Archived draft](../history/SHARED_PROGRAM_ENCODER_PROPOSAL_REVISION_2.md) · [separate-agent review](SHARED_PROGRAM_ENCODER_REVIEW_1.md).

Changed to reconstruction plus the explicit bit length of one selected complete explanation. Distinguished this training explanation from the reader's actual greedy output and required both to be reported. Acknowledged that block quantization and compact entangled programs remain possible.

The reviewer judged the central hypothesis coherent but required four changes before acceptance:

1. Specify cache validity and parser handling after template argument changes.
2. Fix the reader distribution and the graph-selection endpoint.
3. Write the argument-rate ablation as an explicit objective.
4. Define donor insertion, recomputation and missing coverage for learned directed acyclic graphs.

## Revision 3: specify training and functional evaluation

[Current proposal](../history/SHARED_PROGRAM_ENCODER_PROPOSAL.md) · [second separate-agent review](SHARED_PROGRAM_ENCODER_REVIEW_2.md).

Added a fixed-capacity autoregressive reader, argument-signature cache invalidation, greedy validation-based graph selection with the training-set amortization denominator, and an explicit no-argument-rate control. Donor tests now use four distinct antichain operands, independently encoded donor programs, recomputation of every affected descendant, and coverage failures for unsupported templates.

Strengthened the tests with predeclared fine and coarse composition motifs, actual root consumption, a bounded change-of-coordinates positive fixture, and interface-matched negative fixtures. Included a concrete block-quantization counterexample. The learning-credit audit distinguishes ordinary cross-entropy updates to the actual reader from nonexistent gradients through hard selection.

The second review found all four blockers resolved and no remaining blocking methodological issue at the proposal stage. Its final wording correction was applied: the prior is uniform over template IDs and conditionally uniform over argument IDs, rather than uniform over all complete programs of different arities. The displayed prior and code objective were already correct.

Acceptance concerns whether the proposal is a coherent, falsifiable study; it cannot establish empirical success or semantic identification. Numerical thresholds, schedules and total execution budgets must still be frozen before any separately requested implementation and experiments. No old jobs have resumed.
