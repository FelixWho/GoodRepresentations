# General image composition proposal review history

The user requested a generally applicable method that learns reusable compositions from images without known variables or intervention supervision, with separate-agent review and revision until no proposal issues remained. The user also clarified that an objective may encourage composition indirectly. Four revisions were reviewed by the separate `general_composition_reviewer` agent. No implementation or experiments were run.

| Revision | Verdict | Changes required |
|---|---|---|
| 1 | Revise the assessment and interface definitions | Specify nonadditive interaction tests, actual native-node transfer, semantic matching and coverage, fixed target/probe/noise protocols, gradient checks, and the randomly initialized encoder reference. |
| 2 | Revise the architecture and nested-reuse test | Prevent a later cell from recomputing a child's internal nonlinear relationship from packed primitive coordinates. Use a separately affine cell with cross-input products and nested actual-consumer tests. Clarify nuisance changes and noise scoring. |
| 3 | One final interaction criterion | Require the nonlinear cross-effect in the information actually consumed by both inputs at both successive merges. Require identical complete relative geometry and resulting mixture weights in a repeated-merge subset. |
| 4 | No remaining proposal issues | Ready to implement as a falsifiable empirical hypothesis; success remains unproven. |

The approved [proposal](../history/GENERAL_IMAGE_COMPOSITION_PROPOSAL.md) has SHA256 `0b7d64012706f4d63e5dc33821b2d2176f7f39dfe53a5e316aabcc4ea91bdc06`.

Reviews: [first review](GENERAL_IMAGE_COMPOSITION_REVIEW_1.md), [second review](GENERAL_IMAGE_COMPOSITION_REVIEW_2.md), [third review](GENERAL_IMAGE_COMPOSITION_REVIEW_3.md), [final approval](GENERAL_IMAGE_COMPOSITION_REVIEW_4.md).

Approval concerns coherence and falsifiability. It does not assert that image prediction and grouping agreement will discover semantic compositions, recover unique physical variables, or generalize to arbitrary natural images. The immutable pre-execution manifest specified in the proposal is still required before any future campaign. This proposal replaces the finite symbolic learner as the general-image research direction; the earlier finite proposal remains a scoped benchmark baseline.
