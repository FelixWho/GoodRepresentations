# Final review of joint code and rule learning proposal

Reviewed revision 3, SHA256 `9dacc8e8772d09bb46a4d783fd9c0629645c570545a0b07490a2cd0e8b2f2b1c`.

**Verdict: no remaining proposal issues; ready to implement, empirical success unproven.**

The final revision resolves the outstanding interpretation and baseline details. An iterative win over the one-pass condition is explicitly attributed to the combined iteration and constraint curriculum, rather than to feedback alone. The paired gradient baseline includes the fixed, logged normalization-tie repair from the preceding diagnosis. The total-cost comparison, solver encoding and fallback behavior, real-versus-integer cost distinction, and correctness controls from review 1 remain intact.

The proposal addresses the diagnosed coupling problem directly: unknown primitive assignments and shared composition-rule entries can be revised together. Actual CNN fitting then realizes those inferred assignments from images, and only the frozen image encoder's own hard primitive and compound states count toward the composition result. The auxiliary symbolic interpretation is graded separately. Learned rules remain inside the deployed encoder, with actual compound outputs reused as inputs.

The supplied grammar, seven-state capacity, repeated canonical visual patterns and two shared rules are explicit assumptions. Primitive values, operation formulas and controlled world interventions are not supplied. Constant or merged solutions, context-specific meanings, confidence side channels, test-time search and target fitting are either structurally excluded or rejected by the stated checks. The proposal does not confuse primitive separation with reusable composition.

The changed learning criterion is disclosed: this is structured latent inference plus direct CNN fitting, not an unchanged implementation of the old reuse objective. The proposal therefore makes no unsupported claim that reuse gradients trained perception or that the old reuse term caused composition. The uniform-prior and one-pass controls distinguish several narrower explanations of success. The linked encoder-layer paper is used for the intended general inspiration about structural information paths, not presented as an architecture being reproduced or as a primitive-recovery theorem.

Generic search may still be too expensive, inferred targets may be hard for the CNN to realize, and repeated neural guidance may provide no benefit. Those are empirical outcomes the bounded protocol can report, not unresolved design defects. If the method becomes one-pass symbolic induction followed by CNN fitting, the proposal requires that narrower interpretation. It makes no claim of a general JEPA learner or variable discovery from unrestricted natural images.

This approval applies to the exact revision and hash above. It is a proposal review only; no implementation or experiments were performed by this reviewer.
