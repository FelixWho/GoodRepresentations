# Independent audit of the Matryoshka implementation

**Accepted for the frozen campaign.** The implementation and evaluator match the approved proposal after the corrections recorded below. Final software checks pass on CPU and the campaign's Mac GPU runtime. The exact-manifest acceptance record passes the runner's admission check.

The approved proposal is revision 2, SHA256 `3fdd1acdde6015a0133cae9524e74aa1495a60815606b679c64497f29d7c8ecc`. The user's subsequent instruction authorizes implementation, verification, and experiments after the audit. The independent reviewer is `/root/matryoshka_implementation_auditor`, separate from the implementation and data/evaluation authors.

| Area | Independently verified evidence | Status |
|---|---|---|
| Whole-observation reader | Complete image or vector input; no patches, masks, factor/count labels, or decoder target skips; 16 ports of width 64 | Pass |
| Genuine prefixes | Packed triangular parameters; all 31 node prefixes agree exactly under paired noise; omitted base-coordinate gradients are exactly zero | Pass |
| Composition algebra | Separate affinity, analytic bilinear cross effects, additive and anchored zero effects, cell sharing, rank/parameter controls | Pass |
| Bounds | Euclidean L1 projections satisfy KKT and idempotence checks; forced infeasible rows are corrected; ports and affine heads obey their bounds | Pass |
| Matryoshka optimization | Actual loss equals the average of four tied affine prefix reconstruction losses; reader and cell parameters change after the actual projected AdamW step | Pass |
| Gradient boundaries | Short-prefix and product-contribution gradients reach every reader layer; detached-base, frozen-cell and detached-root controls behave as specified | Pass |
| Data | All four families, training-only statistics, disjoint source configurations, fixed held-out combinations, context shift and count-12 coverage | Pass |
| Calibration | Distinct source fit/assignment/compound splits, exactly 256 assignments, constrained affine probe optimization, original semantic units restored | Pass |
| Computation assays | All seven compounds and four consumed quantities, both native and built donors, changed-semantic counterparts, local and downstream anchored tests, both-child necessity | Pass |
| Coverage and uncertainty | Explicit inventory of 408 gates, all three strata, 256 independent families per stratum, 16 noise repeats and 8 donor contexts; missing coverage cannot pass | Pass |
| Evaluator controls | Full-coverage algebra oracle passes all 408 gates; duplicate embedding/additive and missing-assay fixtures reject false positives | Pass |
| Runner and reporting | Immutable source/data/runtime manifest, full budgets and five paired seeds, separate update/compute comparisons, checkpoint identity/digest checks, paired bootstrap and actual costs | Pass |

The final verification uses Python 3.13 and PyTorch 2.8.0 from `.venv-matryoshka`. Fifteen regression tests pass. The audit additionally exercises the actual training function on complete rendered images, checkpoint continuation, gradient boundaries, data supports, projections and architecture algebra on both CPU and MPS. The actual checkpoint continuation has maximum parameter error zero, with matching data and noise generator states. Periodic diagnostics preserve training gradients and random-generator state.

For the paired GPU gradient fixture, the reader gradient norms are \(0.0140961\) for the full Matryoshka loss, \(0.00925729\) for the eight-coordinate loss alone, and \(4.11714\times10^{-5}\) for the contribution involving products. Corresponding reader parameter changes beyond a matched zero-gradient AdamW-and-projection control are \(0.272808\), \(0.183243\), and \(0.135715\). These are disposable software checks, not learned-representation results. Every reader weight and bias changes under the actual complete-image training step as well. Weight decay is explicitly excluded as evidence of learning.

The product-contribution check subtracts the gradient of the identical forward computation with each product branch stopped from the ordinary loss gradient. This retains paths involving both linear and product edges; requiring an all-product path through every depth would artificially suppress the measured gradient. The normal campaign objective is unchanged. Detached-base and detached-root fixtures have zero reader change beyond the matched control; frozen cells likewise have zero gradient-driven change.

The full positive evaluator fixture uses an explicit test-only inverse of the image renderer and a shared multiplication cell. It passes all 408 required gates across 534 recorded quantities using full source calibration of 4096/2048/4096 observations, width 64, 16 noise repeats, 8 donor contexts and 256 families in each of three strata. This establishes that the grader can recognize the specified computation. It does not establish that training discovers that computation. Test-only primitive knowledge never enters the training model or training API.

Corrections made before acceptance include explicit non-vacuous coverage checks; actual use of the frozen noise-seed schedule; primary width-64 reconstruction and constant-baseline reporting; one-child anchoring consistent with its effective cell; frozen data/statistics checks; checkpoint identity and digest checks; complete runtime diagnostics; and comparison/report validation. The final leaf-only evaluation optimization was checked for exact output equality under the unchanged full noise draw. Direct-control primitive and compound probes use their distinct source calibration splits.

Remaining scientific limitations are those of the approved proposal: the reader may broadcast a compact embedding and bypass useful composition; Matryoshka reconstruction is not a guarantee of reusable mechanisms; fixed port capacity and the computation tree are architectural assumptions; and the synthetic worlds test specified functional reuse, not universal causal identification. The pass criteria require actual learned computation and transfer, beyond reconstruction, compression, or primitive recoverability alone.

Evidence: `matryoshka_audit.py`, `matryoshka_core_audit_cpu.json`, `matryoshka_core_audit_mps.json`, `matryoshka_oracle_audit.json`, and the 15 tests in `test_matryoshka*.py`. The acceptance record binds these checks to the immutable campaign manifest and scientific source hashes. No scientific campaign training was performed by this reviewer.

Final admission was issued using the frozen MPS runtime, after re-running the independent audit. The manifest SHA256 is `7716a086b1ddb4dae2ae7aacad3410cbd66c94c1dd0b32673029c4bf94a07828`. The accepted campaign fixes four families, five seeds, nine conditions, 50,000 updates for the equal-update comparisons, and full-only continuations to 52,205 updates for image families or 50,334 for the vector family. It freezes all training data/statistics, exact evaluation coverage, source-only calibration and the paired comparison policy.

Acceptance record: `results/matryoshka_20261104/audit_acceptance.json` (SHA256 `ec83c3261a6b771a04e7a70aa8d1786c49d5029047085457a3a8ca0f7d5c8187`). The runner verified this exact record with `require_audit=True`. All implementation snapshots match their live source hashes.

| Frozen scientific source | SHA256 |
|---|---|
| `matryoshka_audit.py` | `a06758424f32dc6042890dab1479b84b518a1151c0e0e0c7ba775bd2583b564c` |
| `matryoshka_core.py` | `bdc53fd0d561277212462e4b144d0a62071e5911d6dbe7ff464ed91fcaa73f28` |
| `matryoshka_data.py` | `100d3ed2d91477dbd744e47074e8879a2959e38bafc67ddf70492400b6535ba8` |
| `matryoshka_evaluate.py` | `e146a8b3102a21bda4f5174b7356033cc932de9c3e4903301b041b07448c92be` |
| `matryoshka_report.py` | `634efd82b7ba885f60f867a381412406f208bdbac3970e0be433b27ccb08bfec` |
| `matryoshka_train.py` | `95e59580476c4eb212fe689d2306aa57a823352458ca58c15f631afcb3883564` |

The full positive oracle evidence has SHA256 `ff985526089d263b90503de624f4f5231016513f83f8cda05e1e7a7c913914e9`. No scientific success is asserted by this acceptance; primitive recovery and reusable composition remain experimental outcomes.
