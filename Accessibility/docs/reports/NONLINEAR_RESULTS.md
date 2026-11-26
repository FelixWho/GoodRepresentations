# Nonlinear-world pilot — 21 November 2026

**Paired-view training helps in this world, but three seeds do not establish
superiority over the strongest observation-only baseline.** JEPA plus the same
higher-order recovery has lower error in all three seeds than ICA plus marginal
Gaussianization. Its paired confidence interval against ICA nevertheless includes
zero. The shuffled-pair ablation gives much clearer evidence that correspondence
between views matters.

The [protocol](../protocols/NONLINEAR_PROTOCOL.md) and [configuration](../../configs/nonlinear_pilot.json)
were fixed before training and preserved in the source snapshot. Slurm
**4650609** ran 12 neural fits and 18 observation-only fits: one world, three
seeds, 5,000 neural updates each, and one GPU. All 30 frozen evaluations finished.
All **19 tests** passed. No larger campaign or adaptive retuning was run.

## Main comparison

All rows use the same residual-joint recovery, sample splits, task pairs and
label noise. Reconstruction is signed-permutation-calibrated pair-product MSE;
downstream risk is one-term excess MSE with **48 training + 48 validation labels**.
Both target the view-specific factors. Tests are IID from the same full-support
Gaussian latent distribution, not held-out combinations or a distribution shift.

| Representation | Reconstruction MSE | One-term excess MSE |
|---|---:|---:|
| **Paired JEPA** | **0.1096** | **0.1528** |
| ICA + marginal Gaussianization | 0.2958 | 0.3089 |
| Gaussian-regularized autoencoder | 0.5669 | 0.4900 |
| Shuffled-pair JEPA | 1.2137 | 0.9618 |
| Kernel PCA, inverse-bandwidth multiplier 0.25 | 1.5516 | 1.2091 |
| Kernel PCA, multiplier 1 | 1.4091 | 1.1124 |
| Kernel PCA, multiplier 4 | 1.6948 | 1.1188 |
| PCA, all standardized observations | 26.2224 | 114.3182 |
| PCA, known warped block | 44.7037 | 794.5245 |
| Unregularized autoencoder | 27.8343 | 89.9644 |

These are means over three independent seeds. The large PCA/autoencoder errors
and their high variability are retained: composing cubics creates long-tailed
observations, and quadratic readouts can amplify rare large codes. They are not
good evidence by themselves for a general JEPA advantage. The Gaussianized ICA
and Gaussian-autoencoder comparisons are more informative. All ICA restarts
converged; the selected restart used unlabeled contrast, not evaluation labels.

| Seed | JEPA reconstruction | ICA + Gaussianization reconstruction |
|---|---:|---:|
| 0 | 0.1099 | 0.3010 |
| 1 | 0.0999 | 0.1510 |
| 2 | 0.1191 | 0.4353 |

Pointwise Student-t 95% intervals use three seeds, averaging five downstream
tasks within each seed first. Differences below are **JEPA minus comparator**:

| Comparator | Reconstruction difference [95% CI] | Downstream difference [95% CI] |
|---|---:|---:|
| ICA + Gaussianization | −0.1861 **[−0.5156, +0.1434]** | −0.1561 **[−0.5732, +0.2610]** |
| Gaussian autoencoder | −0.4573 [−1.6720, +0.7574] | −0.3372 [−1.1409, +0.4665] |
| Shuffled JEPA | **−1.1040 [−1.4760, −0.7320]** | **−0.8090 [−1.0843, −0.5337]** |

Intervals are not multiplicity-adjusted and are imprecise with three seeds.
There is a positive empirical signal against the best baseline, not a settled
ranking. All bandwidths and failed runs remain in the tables; no best seed was
selected. [Complete tables](../../results/nonlinear_4650609/report/tables.json).

![Nonlinear-world comparison](../../results/nonlinear_4650609/report/nonlinear_comparison.png)

## What changed scientifically

The observation block is a composition of two invertible cubic maps and dense
rotations. Its degree-nine terms rule out **any exact affine latent readout**,
not just selecting a coordinate block; the protocol gives the proof. An
evaluation-only affine decoder of all observations has mean factor MSE **0.542**.
The earlier full-rank `AZ` shortcut is absent.

Paired and shuffled JEPA share initialization, marginal batches, architecture,
loss and training budgets. Their whitened held-out covariance errors are similar
(0.0392 versus 0.0316), as are fresh-slice Gaussianity discrepancies
(0.000607 versus 0.000583). Yet the best evaluation-only orthogonal alignment
has factor MSE **0.0196 versus 0.3964**. Marginal covariance/Gaussianity alone do
not explain this observed ablation difference. These are finite diagnostics,
not equality of population distributions or proof of global optimization.

Recovery still contributes: paired JEPA without recovery gives reconstruction
MSE **0.7902** and one-term risk **0.7040**, falling to **0.1096** and **0.1528**
after recovery. The best rotation's reconstruction MSE is 0.0911; for nonlinear
codes this rotation is only an evaluation diagnostic, not a general upper bound
on recoverable information.

DSReg was also evaluated at both budgets for every representation. At the
larger budget its reconstruction MSE is 1.293 on JEPA codes and 1.096 on ICA
codes. This remains a dense-dependency setting; it does not overturn DSReg's
success in the previous sparse controls or justify replacing it universally.

## Scope and reproducibility

The benchmark still supplies dimension four and a designated scalar cubic
anchor. ICA and block PCA additionally know the warped block boundary. All
methods see the same 16,384 observation pairs per seed; unpaired methods use
both marginal views. ICA fits in about 0.20 seconds per seed, whereas JEPA takes
27 seconds on the GPU. Encoder update counts/capacity are matched across neural
methods; total compute and the autoencoders' additional decoder capacity differ.

Validation losses are still changing in some runs, including JEPA and Gaussian
autoencoders. This is not a convergence study. Poor axis recovery does not prove
information loss; flexible nonlinear recovery might succeed. The pilot does
not isolate a unique benefit over other multiview methods, resolve the previous
objective-choice confound, demonstrate natural-image transfer, or establish
compositional computation or a novel identifiability theorem.

Slurm's training/evaluation phase finished in **5 minutes 37 seconds**, but the
job was recorded as failed because its final report used an absolute-only dense
rotation tolerance. The largest drift was **1.60×10⁻⁷** for a failed PCA probe
with MSE approximately 8,795: relative drift **1.82×10⁻¹¹**, with unchanged ridge
selection. An independent SVD solver reproduced the rotated/unrotated predictions
within **1.0×10⁻¹¹**. The report now uses `atol=1e-8, rtol=1e-9`; it was regenerated
without changing any model, fit, raw result or experiment budget. The original
failed accounting record and pre-fix source snapshot are retained.

[Numerical check](../../results/nonlinear_4650609/report/numerical_check.json) ·
[Audit](../../results/nonlinear_4650609/report/audit.json) ·
[Raw results](../../results/nonlinear_4650609) ·
[Slurm accounting](../../results/nonlinear_4650609/scheduler.txt)

To regenerate the report without training:

```bash
python Accessibility/scripts/report_nonlinear.py --input Accessibility/results/nonlinear_4650609
```

The completed earlier follow-up now also has a **4.9 MB compact archive**,
`exports/Accessibility_followup_compact.zip`. Its 491 payload files pass hash
verification; all 15 historical tests pass after extraction and the full
follow-up tables regenerate exactly. The original local 21 MB ZIP also passes
its integrity check; this cannot verify the copy received through an upload.
