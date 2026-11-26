# Numerical correction to Matryoshka evaluation

The first model completed its prescribed 50,000 training updates. Evaluation then stopped during source-only probe fitting, before producing held-out composition results. The constrained probe solver exhausted its 20,000-iteration allowance with residual \(1.0300634\times10^{-7}\), narrowly exceeding its unchanged \(10^{-7}\) acceptance tolerance. The trained checkpoint and original campaign remain intact.

The correction raises the maximum allowance to 200,000 iterations and recomputes the convergence residual at the actual returned iterate. Previously the reported residual could be up to 19 iterations old. The algorithm, constrained regression objective, ridge penalty, coefficient and bias bounds, strict \(10^{-8}\) stopping tolerance, and \(10^{-7}\) acceptance tolerance are unchanged. The manifest now describes those numerical details accurately. Continuing the same updates on the exact captured source moments reaches the strict stopping tolerance after 33,621 iterations, with residual \(8.7293\times10^{-9}\). The new regression test reproduces both the original failure and the correction.

This is an evaluation-only revision. No encoder, composition rule, training loss, training budget, data, augmentation policy, semantic threshold, or held-out test has changed. The initial trained model is imported into the revised campaign rather than retrained. Every non-provenance checkpoint field is exactly equal, including 52 tensor fields, optimizer state, CPU/GPU random state, data-generator state and recorded training time. The training log is copied byte-for-byte. Only the destination manifest identifier and explicit import provenance are added or changed.

| Artifact | Immutable SHA256 |
|---|---|
| Original manifest | `7716a086b1ddb4dae2ae7aacad3410cbd66c94c1dd0b32673029c4bf94a07828` |
| Revised manifest | `1b1a8f4ae6f24813090978ce7c71b63e2b332e6d8a6684a33b8db6b3c1f9cf8c` |
| Original checkpoint | `b1e59409cba02acef57cede227a0b0452baaaa90161d4ddbfe3b191625be4daf` |
| Imported checkpoint | `36cf06dd503bf498c761a126ece40af029cbbf6ea7576ead10844d80ffd1347b` |

The [original campaign](../evidence/matryoshka_20261104/manifest.json) is retained as an incomplete archival run. The [revised campaign](../evidence/matryoshka_20261104_solver_v2/manifest.json) received its own [independent admission](MATRYOSHKA_SOLVER_V2_AUDIT.md) before resuming. Its [import record](../evidence/matryoshka_20261104_solver_v2/training_import_verification.json) and [archived regression evidence](../evidence/matryoshka_20261104_solver_v2/numerical_amendment/artifact_hashes.json) make the correction reproducible. The independent reviewer checked the numerical change and recursively compared the original and imported states. Solver convergence establishes numerical correctness, not learned compositionality.
