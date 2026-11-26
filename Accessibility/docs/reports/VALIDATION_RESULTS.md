# Twenty-seed reliability and recovery validation — 22 November 2026

**Higher-order recovery reliably helps sparse interaction readouts, but this
experiment does not establish a JEPA advantage over ICA. Automatic anchors
recover much of the benefit when the engineered coordinate is available;
removing it leaves a substantial recovery gap. The structural controls confirm
complementary assumptions for DSReg and third-order recovery.**

All 20 fresh seeds (100–119) completed: 80 neural training runs, 20 ICA fits,
and **480 final evaluations** across A/D, B and C. Each Deep CCA training run
fits two networks. [Protocol](../protocols/VALIDATION_PROTOCOL.md),
[configuration](../../configs/validation.json), [raw results](../../results/validation_4653057),
[complete tables](../../results/validation_4653057/report/tables.json).

## A/D: reliability and interaction accessibility

Entries are means across 20 independent training/data seeds. The downstream
endpoint is one-term prediction of an unknown factor interaction, with **48
training + 48 validation labels**, tested against the noiseless target. Encoder,
recovery and supervised splits are disjoint; examples, tasks and noise are paired
across methods. Five tasks are averaged within each seed before inference.

| Representation / recovery | Pair-product reconstruction MSE | One-term excess MSE |
|---|---:|---:|
| JEPA, unrecovered | 1.0178 | 0.8625 |
| JEPA + residual joint recovery | **0.2503** | **0.2950** |
| ICA + Gaussianization + same recovery | 0.2696 | 0.3057 |
| Shuffled JEPA + same recovery | 0.9942 | 0.8320 |
| Deep CCA + same recovery | 3.8074 | 7.6413 |

Paired differences below are recovered JEPA minus the comparator. Negative
values favor recovered JEPA. The 98.75% intervals apply Bonferroni correction
to the four primary downstream comparisons; other reported intervals are pointwise.

| Comparator | Downstream difference [95% CI] | Family-adjusted interval | Seeds favoring JEPA |
|---|---:|---:|---:|
| ICA + recovery | −0.0107 [−0.1388, 0.1175] | [−0.1796, 0.1582] | 14/20 |
| JEPA unrecovered | **−0.5675 [−0.6774, −0.4576]** | **[−0.7124, −0.4227]** | 19/20 |
| Shuffled JEPA + recovery | **−0.5370 [−0.7095, −0.3644]** | **[−0.7644, −0.3095]** | 19/20 |
| Deep CCA + recovery | −7.3463 [−14.4519, −0.2406] | [−16.7114, 2.0189] | 20/20 |

The original three-seed JEPA/ICA separation does **not** become a reliable
advantage in the fresh larger sample. The mean recovered JEPA error is also
higher than the earlier pilot's 0.153; unsuccessful seeds have been retained.
Recovery and genuine pairing remain beneficial after the primary-family correction.
JEPA/shuffled held-out Gaussianity discrepancies are about 0.000664/0.000999,
while evaluation-only orthogonal factor MSE is 0.0603/0.2518. This supports the
paired-view ablation, without asserting identical marginal distributions.

At 48+48 labels, recovery changes JEPA error by **−0.5675** for one-term and
**−0.3845 [−0.4737, −0.2953]** for up-to-three-term predictors. Dense ridge and
the spectral bilinear control are unchanged to rounding. Across all A/B rotations,
the maximum scaled dense-risk drift is **7.9×10⁻¹²**, with identical ridge choices.
This supports accessibility for restricted sparse readouts, not an increase in
information caused by an invertible rotation.

![Label-efficiency curves](../../results/validation_4653057/report/learning_curves.png)

Deep CCA uses comparable per-view encoder capacity, the same update/sample
budget, and twice the training parameters. Its mean final held-out canonical
correlation is 0.7474, yet its orthogonal factor MSE is 0.9542 and Gaussianity
discrepancy is 0.0537. Its codes do not satisfy the recovery premise well; its
large downstream outliers also make mean-risk intervals wide.

A post-run analytic diagnostic explains why a strong CCA score need not preserve
all factors. The whitened features `(Z1, H2(Z1)/sqrt(2), H3(Z1)/sqrt(6), Z2)`
have paired correlations `(0.9, 0.81, 0.729, 0.7)`, averaging **0.78475**. Keeping
all four factors averages only **0.5375**. Gaussian quadrature verifies this
counterexample. It illustrates a limitation of the [CCA correlation objective](https://proceedings.mlr.press/v28/andrew13.html);
it does not identify the features these particular networks learned, establish
novelty, or show that this baseline was globally optimized or fully tuned.

## B: automatic and removed anchors

The available condition hides the engineered coordinate's identity from the
selector. The removed condition retrains JEPA without that coordinate and
excludes it throughout recovery and prediction. Both use the same latent draws.
Selection considers observed coordinates and 32 random linear projections,
using only unlabeled fits and held-out diagonal-signature separation.

| Clean recovery condition | No recovery | Random anchor + residual recovery | Automatic anchor | Designated anchor | Evaluation-only rotation |
|---|---:|---:|---:|---:|---:|
| Anchor available, unidentified | 0.8625 | 0.7871 | **0.4179** | 0.2950 | 0.2216 |
| Engineered anchor removed | 0.8872 | 0.8488 | **0.7458** | unavailable | 0.2233 |

Entries are one-term excess MSE at 48+48 labels. Automatic selection retains
**78.3% of the designated anchor's mean downstream improvement** in the available
condition (ratio of mean gains). It selects the engineered coordinate directly
in 10/20 seeds; other winners are mixtures. It remains worse than the designated
control by **0.1229 [0.0254, 0.2204]**.

After removal, automatic selection improves over no recovery by
**−0.1413 [−0.2326, −0.0500]** and over the random-anchor control by
**−0.1029 [−0.1909, −0.0149]**. These are pointwise paired intervals. The gain is
partial: automatic pair-product MSE is **0.7714**, versus **0.2150** under the
evaluation-only rotation. Orthogonal factor MSE before choosing a recovery is
0.0687 after removal, close to 0.0603 with the anchor available.

The remaining noiseless observation map is invertible. Under the stated smooth
invertible Gaussian-channel model, its paired distribution identifies factors
up to signed permutation; the [argument and limitations](ANCHOR_REMOVAL_IDENTIFIABILITY.md)
are explicit. Thus this is not a benchmark made impossible by discarding latent
information. It also does not imply our finite encoder or linear-anchor procedure
must solve the identifiable model.

Fixed noise tests perturb **recovery observations only**, leaving encoders and
clean prediction inputs frozen. Below is automatic pair-product reconstruction MSE:

| Signal amplitude | Noise SD | Anchor available | Anchor removed |
|---|---:|---:|---:|
| 1 | 0 | 0.3665 | 0.7714 |
| 1 | 0.2 | 0.3720 | 0.7601 |
| 0.25 | 0.2 | 0.3993 | 0.8409 |
| 0 | 0.2 | 1.0219 | 1.0766 |

Amplitude 0.25 without noise gives exactly the same results as amplitude 1,
as expected from scaling. With zero amplitude and no noise, the automatic selector
returns the unrecovered basis. Pure-noise anchors provide no useful recovery here. Small nonmonotonic
changes under mild noise are retained; no monotonicity or noise threshold is claimed.

![Anchor label-efficiency curves](../../results/validation_4653057/report/anchor_learning_curves.png)
![Fixed-noise anchor stress test](../../results/validation_4653057/report/anchor_stress.png)

## C: complementary structural assumptions

Exact rotated factors isolate recovery from encoder training. The injective
observation maps use either `z+0.1 H3(z)` or `z+0.02 H5(z)`, with variance
normalization and sparse/private versus dense/identical dependency footprints.
The H5 condition has **zero population third-order Hermite signal in every
linear observation projection**, verified by exact polynomial Gaussian quadrature.
It retains higher-order information; zero H3 is not an impossibility result for
all conceivable algorithms.

Mean pair-product MSE with 10,000 recovery-fit samples:

| Dependencies / H3 signal | Random raw joint | Random residual joint | Automatic anchor | DSReg 150×2 | DSReg 1,000×8 |
|---|---:|---:|---:|---:|---:|
| Sparse / present | 0.1191 | 0.0225 | **0.00424** | **0.000004** | **0.000004** |
| Sparse / absent | 0.8200 | 0.6925 | 0.7903 | **0.000002** | **0.000003** |
| Dense / present | 0.0642 | 0.00769 | **0.00411** | 0.8421 | 0.6908 |
| Dense / absent | 0.8087 | 0.6277 | 0.6304 | 0.8566 | 0.7002 |

No recovery gives 1.0445 in all four settings; the evaluation-only rotation is
numerically exact. In dense/present, automatic minus extended DSReg is
**−0.6867 [−0.6964, −0.6770]**. In dense/absent, the difference is
−0.0697 [−0.2306, 0.0912]: neither method accurately recovers the factors.
DSReg remains decisively strong in the sparse conditions.

Increasing fit samples to 50,000 reduces automatic error to **0.000917**
(sparse/present) and **0.001020** (dense/present), but leaves **0.8718** and
**0.7134** in the corresponding absent-signal settings. Some partial finite-sample
alignment remains in null controls, but increased data does not rescue accurate
automatic recovery. These useful failures were retained without retuning.

DSReg uses its pinned official L1 optimizer and local-ridge Jacobians, 128 anchors
and 128 neighbors, with both fixed restart/step budgets. Dense/present held-out
L1 improves from 0.24009 to 0.23923 under the larger budget without accurate axes.
Held-out Jacobian relative error is about 0.184 in both footprint layouts. This
particular diagnostic uses the fixed held-out pool, not the growing training
pool. [Detailed diagnostics](../../results/validation_4653057/report/C_diagnostics.csv)
include estimated/exact sparsity at fitted and oracle rotations. The two budgets
and losses are optimization diagnostics, not convergence certificates.

![Four structural regimes](../../results/validation_4653057/report/structural_regimes.png)

## Reproducibility and interpretation

Final Slurm arrays **4653057**, **4653286**, and **4653287** completed. All **25
tests** pass. The audit verifies all 480 result records, source snapshots, model
and rotation hashes, paired samples/tasks, noiseless scaling invariance and dense
rotation invariance. [Audit](../../results/validation_4653057/report/audit.json),
[accounting](../../results/validation_4653057/scheduler.txt),
[per-seed tables](../../results/validation_4653057/report/per_seed.json).

An implementation audit identified that the first automatic-anchor score could
favor strong signal confined to one factor. Before aggregated outcome analysis,
it was amended to score the weakest pairwise diagonal-signature separation.
All B/C results were rerun; the original stages are preserved separately under
`results/validation_4653057/superseded_energy_score/` and excluded in full from
these tables. The [protocol amendment](../protocols/VALIDATION_PROTOCOL.md) and regression
test document this correction. No null-condition tuning or seed exclusion followed.

The findings are conditional on a fixed synthetic renderer, known dimension,
finite optimization and linear anchor candidates. Deep CCA and the recovery
method have different objectives and assumptions. ICA retains its supplied block
boundary. Gaussianity diagnostics are finite checks, and the encoder/recovery
procedures have not been proved optimal. These are **IID interaction-accessibility
results**, not unseen-combination generalization, reusable internal computation,
a universal DSReg replacement, or a JEPA-specific advantage over preprocessing.

Raw results, checkpoints, figures, logs and ZIPs remain gitignored. Regenerate:

```bash
python Accessibility/scripts/report_validation.py --input Accessibility/results/validation_4653057
```

The [complete final-campaign audit bundle](../../exports/Accessibility_validation_20seeds.zip)
includes all final per-seed inputs to the report, checkpoints, source snapshots,
configs, logs and both repository dependencies. Superseded runs remain available
separately on disk; the bundle records the amendment and their scheduler history.
