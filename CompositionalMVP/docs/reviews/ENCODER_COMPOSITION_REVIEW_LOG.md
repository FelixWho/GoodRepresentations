# Review history for reusable compounds in the encoder

The [proposal](../../ENCODER_COMPOSITION_PROPOSAL.md) directly trains and grades an
image encoder's existing compound states. The user requested an independent
review and revisions until the reviewer found no unresolved blocking issues.
This task produced documents only: no experiments, model training, learner
tests, numerical sweeps, or learner-code execution were performed.

The reviewer was the separate agent `/root/encoder_composition_reviewer`.

| Revision | Independent verdict | Changes |
|---|---|---|
| [1](../../proposal_reviews/encoder_composition/v1.md) | [Needs revision](ENCODER_COMPOSITION_REVIEW_1.md) | Require exact integer value erasure, a fully specified pixel-derived parser, and gates on unseen nesting and propagated compound-state reuse. |
| [2](../../proposal_reviews/encoder_composition/v2.md) | [Looks good](ENCODER_COMPOSITION_REVIEW_2.md) | Resolved all three blockers. Reviewer recommended explicit discrete surrogate gradients and eligible-class denominators for necessity tests. |
| [3](../../proposal_reviews/encoder_composition/v3.md) | [Looks good](ENCODER_COMPOSITION_REVIEW_3.md) | Added the hard-one-hot contraction with higher-order surrogate derivatives, and exact algebraic eligibility for necessity scores. Full final artifact reviewed; no unresolved blocking issues. |

The approved proposal and immutable revision-three snapshot share SHA-256:

`38b496c2ac874202894d4e87a3c1d690ea7527d93c9795493d60b836742ea6f3`.

The proposal separates two conclusions: whether an encoder learns reusable
semantic compound states, and whether the transfer loss adds a benefit over
ordinary prediction using the same architecture. A positive structural result
does not require superior prediction accuracy. A good final answer, factor
recovery, nominal weight sharing, or an external solver cannot independently
pass the compound-state criteria.

Approval covers a controlled visual-algebra unit test with supplied binary
grammar, finite-state interface, local perception, and easy pixel-derived
segmentation. It does not establish arbitrary relational wiring discovery,
a general JEPA objective, natural-image mechanism identification, or a
guarantee of successful optimization. The prior experiment and its approved
proposal remain separate and unchanged.
