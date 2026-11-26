# JEPA accessibility pilot — completed 21 November 2026

**Axis recovery improves sparse interaction readout, but this benchmark does
not show that JEPA contributes to factor recovery.** The completed
[paired audit follow-up](FOLLOWUP.md) obtains reconstruction MSE **0.0133** using
linear-block PCA plus the same recovery, versus **0.1162** for the learned logdet
MLP. DSReg succeeds on sparse-dependency controls, so its poor result on the
original dense benchmark is not evidence of general inferiority. The original
results below remain valid as conditional accessibility measurements, not
compositional computation or a novelty claim.

Detailed tables, figures and audit links below are local generated artifacts;
they are gitignored. This summary and the reproduction code are versioned.

Slurm job **4647432** completed 108 encoder/recovery/probe pipelines on one H100
in **18 minutes**: six worlds, two architectures, three objectives, three seeds,
2,000 updates each. CPU job **4647454** checked the complete smoke pipeline and
analytic evaluator; **4647487/4647718** generated and finalized tables and figures. All nine contract
tests passed. [Config](../../configs/gpu_pilot.json), [audit](../../results/slurm_4647432/report/audit.json),
[tables](../../results/slurm_4647432/report/tables.json), [run instructions](../HISTORY.md).

**Existing reproduction.** All eight supplied numerical scripts ran unaltered.
Numerical fields match the archive within `atol=1e-8, rtol=1e-6`; one NumPy-version
metadata difference is retained. These constructed-representation results are
[separate](../../reproduction/comparison.json) from the new learned runs. The new
evaluator also detects the analytic warp: at flow time 0.1, trace rises from
1.0010 to 1.0072, logdet falls from 0.8388 to 0.8040, and product quadratic MSE
rises from approximately zero to 0.0761.

**A — limited empirical support, mechanism unresolved.** For d=2 anisotropic
Gaussian inputs and MLPs, product quadratic MSE is **0.0615** with alignment,
**0.0442** with linear prediction and **0.0417** with logdet. The paired
logdet-minus-alignment difference is **−0.0198**, 95% CI **[−0.0241, −0.0155]**.
All three pairs pass the predefined quality tolerances, but marginal quality
still systematically differs: mean worst-view covariance error is 0.140 versus
0.096. Thus these gates support approximate comparability, not a clean isolation
of the objective's population mechanism. Flexible-probe product MSEs are closer
(0.0152 versus 0.0139), consistent with an accessibility difference. Across all
runs, 100/108 pass individual gates and 56/72 objective pairs match. The large
d=8 nonlinear-input MLP difference has **zero** matched pairs and cannot establish
the claimed objective effect. Linear prediction performs similarly to logdet;
this pilot does not establish a unique logdet advantage.

**B — supported for restricted readouts.** At d=64 and 48 training labels plus
48 validation labels, the new constructed known-first-factor experiment gives
one-term excess MSE **0.046 aligned versus 1.376 rotated** (100 repetitions).
Dense ridge gives **0.858 in both bases**. For an unknown pair, the corresponding
one-term errors are **0.063 versus 1.531** (12 repetitions); dense ridge is
**1.005 in both bases**. New intercepts, validation and seeds differ from the
original archive and are documented.

The fully frozen learned pipeline also works. For d=8 nonlinear inputs, logdet
MLPs and unknown-pair one-term probes at 48+48 labels:

| Recovery | Excess MSE, mean [95% CI] |
|---|---:|
| None | 1.048 [0.915, 1.181] |
| Cross-fitted residual joint moments | **0.173 [0.142, 0.205]** |

The paired reduction is **0.875 [0.768, 0.981]**, averaging five tasks within
each encoder seed before inference. Dense learned-code risks change by at most
**2.1×10⁻¹⁴** under the double-precision orthogonal recovery maps. The official
float32 DSReg adapter has small orthogonality error and up to **2.3×10⁻⁵** risk
drift; that is recorded, not treated as a dense-readout benefit.

**C — supported conditionally.** In that learned logdet-MLP setting, pair-product
reconstruction MSE falls from **1.223** without recovery to **0.116** with residual
joint recovery, near the evaluation-only best rotation's **0.101**. Raw joint
recovery gives 0.868 and DSReg 1.313 at the tested budget. Constructed residual-joint
errors are 0.016 (cubic), 0.010 (nonpolynomial), 1.341 (no cubic signal), and 0.450
(quartic contamination). The exact cubic diagnostic is blind to the mixed
quartic term. Weakening a noiseless cubic anchor leaves residualized recovery
unchanged because the residual signal and its sampling noise scale together;
this control does **not** establish robustness to fixed measurement noise.

The original dense observation block gives every factor the same dependency
footprint and also permits cancellation between constant derivatives. It does
not satisfy DSReg's structural assumptions. The follow-up varies footprints
while preventing functional cancellation, compares both methods at fixed data
budgets, and reports a larger DSReg optimization budget separately. Its results
reverse the ranking on sparse dependencies and expose the higher-order method's
reliance on the chosen anchor's cubic signal.

**Limits.** Three encoder seeds, finite Gaussianity, known dimension, an observable
anchor, approximate DSReg Jacobians and finite probe training limit interpretation.
Convergence plots are diagnostics, not global-optimality certificates. Confidence
intervals are pointwise Student-t intervals, without multiple-comparison correction.
No natural-image, held-out-combination or 100,000-update experiment was run.
The useful next theoretical target is a quantitative bridge from approximate
axis recovery to restricted-readout risk, while keeping objective guarantees separate.

[Objective/accessibility figure](../../results/slurm_4647432/report/objective_accessibility.png) ·
[Learned label-efficiency curves](../../results/slurm_4647432/report/learned_label_efficiency.png) ·
[Recovery controls](../../results/slurm_4647432/report/axis_recovery.png) ·
[Convergence](../../results/slurm_4647432/report/training_curves.png)
