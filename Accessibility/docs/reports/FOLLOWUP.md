# Paired PCA and dependency audit — 21 November 2026

**The current benchmark does not establish that JEPA helps factor recovery.
PCA on its known linear observation block followed by the same higher-order
recovery beats every tested learned-encoder configuration in mean reconstruction
error. DSReg succeeds when its structural assumptions hold.** These results
support studying the recovery assumptions, not claiming a JEPA contribution or
general superiority over DSReg.

Slurm **4650252** completed 27 recovery/evaluation runs in **66 seconds**, using
four CPUs and no GPU. No encoders were trained. All **15 tests** passed, including
direct checks of DSReg's affine Jacobian estimator and recovery on private
linear observation coordinates. [Protocol](../../configs/followup.json),
[implementation and assumptions](../HISTORY.md),
[raw follow-up](../../results/followup_4650252),
[tables](../../results/followup_4650252/report/tables.json),
[audit](../../results/followup_4650252/report/audit.json).

## Paired preprocessing baseline

For the original d=8 nonlinear observation model and logdet MLP, all rows below
use the same normalization/recovery/evaluation split definitions, seeds and
recovery sample budgets. Downstream tasks also share examples, task pairs and
noise. Higher-order recovery means the unchanged cross-fitted residual joint
method. Intervals are pointwise Student-t 95% intervals over three seeds;
downstream results first average the five tasks within each seed.

| Representation and recovery | Pair-product reconstruction MSE | One-term excess MSE at 48+48 labels |
|---|---:|---:|
| PCA on linear block + higher-order recovery | **0.0133 [0.0063, 0.0204]** | **0.0596 [0.0285, 0.0907]** |
| Learned logdet MLP + higher-order recovery | 0.1162 [0.0977, 0.1346] | 0.1735 [0.1419, 0.2050] |
| Learned logdet MLP without recovery | 1.2234 [1.0466, 1.4001] | 1.0480 [0.9149, 1.1812] |
| PCA on all coordinates + higher-order recovery | 1.1485 [0.9978, 1.2993] | 1.0150 [0.2865, 1.7435] |

The paired **learned-minus-linear-block-PCA** reconstruction difference is
**0.1028 [0.0827, 0.1230]**. The corresponding one-term risk difference is
**0.1139 [0.0689, 0.1588]**. Positive differences favor PCA. The audit verifies
36 original nonlinear-input checkpoints, and paired tables cover both encoder
architectures, all three objectives and every original downstream label budget.
At d=2, linear-block PCA plus recovery gives mean reconstruction MSE **0.00288**;
full-observation PCA gives **3.035**. Three seeds do not support a broad ranking.

PCA uses known dimension `d`, and the strong baseline additionally knows which
coordinates form `AZ`. It fits only the 4,096 normalization examples, whereas
the encoders also used their original pretraining data. These are matched
recovery/evaluation budgets, not equal total pretraining exposure or compute.
Full-observation PCA shows that an arbitrary unstructured PCA compression is
not sufficient here: it does much worse than the learned encoder. Therefore the
result is **not** that learning is universally unnecessary. It is that this
benchmark's exposed, full-rank linear block already makes the claimed factor
recovery possible with simple preprocessing.

![Paired PCA comparison](../../results/followup_4650252/report/paired_pca.png)

## Sparse versus dense dependencies

These separate d=8 controls supply exact orthogonal codes `h=ZQ`, with no
encoder learning. Observations are `(A f(Z),t(Z))`, where
`f_i(z)=0.7z+0.1z³`. Sparse `A` gives each factor two private coordinates; dense
`A` mixes every factor into every block coordinate. Both have `AᵀA=I`, identical
block norms, injective observation maps and functionally independent active
derivatives. Sparse footprints are distinct, satisfying the structural
assumptions; dense footprints coincide. This is a controlled test of footprint
structure, not a sparse version of the previously trained encoder benchmark.

| Dependency model / chosen anchor | Higher-order recovery | DSReg, 150×2 | DSReg, 1,000×8 |
|---|---:|---:|---:|
| Sparse / cubic | 0.01457 | **0.000041** | 0.000041 |
| Dense / cubic | **0.01457** | 1.07871 | 1.14241 |
| Sparse / quadratic | 1.36365 | **0.000219** | 0.000218 |
| Dense / quadratic | 1.36365 | 1.22916 | 1.19649 |

Entries are mean pair-product reconstruction MSE over three paired seeds.
The quadratic anchor has zero population Hermite-3 signal; higher-order recovery
is deliberately restricted to the designated scalar anchor and does not search
the other nonlinear coordinates. Its failure establishes that limitation,
not that the full observations lack identifying information.

Increasing DSReg's budget from 150 steps × 2 restarts to 1,000 × 8 costs roughly
**0.29 versus 7.4 seconds** per constructed fit. The same 128 anchors, 128 neighbors,
local-ridge estimator and observation units are used throughout. Held-out L1
improves on dense cubic observations (0.2043 → 0.2023) while factor recovery does
not. On sparse observations, even the smaller budget works. Thus insufficient
optimization alone does not explain the original comparison. On the original
learned logdet codes, the larger budget changes DSReg reconstruction MSE from
1.313 to 1.267, still poor. These finite runs do not certify an optimum of the
L1 surrogate or the theorem's distinct support-count objective.

## What survives the audit

Recovering a useful basis can improve sparse interaction readouts. The original
learned-code improvement is real: all recovery metrics and downstream probe
errors in the three replayed logdet runs match the saved results exactly
(maximum absolute difference **0**). This does not establish that learning the
representation was necessary, that the method discovers arbitrary primitives,
or that it implements reusable compositional computation.

The objective comparison remains confounded by covariance/Gaussianity differences;
this follow-up does not resolve it. Before another training campaign, the useful
question is which explicit observation assumptions make axis recovery possible
and when that recovery improves a specified restricted readout. A claim about
JEPA's added value needs a benchmark without the exposed linear shortcut and
with competitive observation-only baselines. No such advantage is claimed here.

Raw results remain gitignored. The local audit exporter includes all original
GPU checkpoints/results, this follow-up, source snapshots, Slurm logs, the DSReg
adapter and pinned vendor package, and both SIGReg dependency modules:

```bash
python Accessibility/scripts/export_audit.py \
  --followup Accessibility/results/followup_4650252 \
  --output Accessibility/exports/Accessibility_audit_4650252.zip
```

The ZIP includes file hashes and independent audit commands. It is a local
artifact, not a Git payload or an upload to another service.
