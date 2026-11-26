# Downstream costs of linear near-collapse

Existing checkpoints are evaluated without retraining. All reported errors are **mean squared error (MSE) for predicting unit-variance shared latent factors**. Lower is better. The population optimal MSE from the original input before added representation noise is 0.4 for stronger factors and 0.8 for weaker factors; always predicting zero gives 1.

## Figure

![Downstream cost of linear near-collapse](downstream_cost.png)

[Download PDF](downstream_cost.pdf). Left: population-optimal weak-factor MSE
against independent Gaussian noise added to the representation. The noise axis
is a percentage of representation RMS; error bars are 95% t intervals over the
ten paired checkpoint seeds, and the annotation gives the paired method-gap
interval at 3% noise. Right: held-out weak-factor MSE of validation-tuned ridge
probes with no added noise. Whitening uses only the fitting features. The
512/2,048 fitting labels are additional to 4,096 validation labels; testing uses
8,192 independent labeled objects. Dashed and dotted lines mark the original
input's population Bayes MSE (0.8) and always predicting the known mean (1).

## Protocol

- 10 paired anchor seeds, two training methods; all requested seeds included.
- Independent downstream data, matched across methods within each seed.
- Label budgets: [128, 512, 2048]; validation objects: 4096; test objects: 8192.
- Centering, global scaling, coordinate standardization, and empirical whitening use only the probe training features.
- Ridge strength minimizes validation MSE separately for the strong and weak target groups. Test labels are never used for selection.
- The label budgets count regression fitting labels. Validation additionally uses the separately stated number of labeled objects.
- Representation noise is independent Gaussian noise added **before** preprocessing. Its per-coordinate standard deviation is the stated fraction of population representation RMS. It is a specified robustness scenario, not noise measured in the original training runs.
- Summary uncertainty is sample SD and paired 95% t intervals over checkpoint/downstream-data seeds, not uncertainty over independent deployments.

## Population-optimal prediction under representation noise

| Noise std / representation RMS | Random: weak MSE | Spectral: weak MSE | Paired difference (95% CI) |
|---|---:|---:|---|
| 0 | 0.800000 | 0.800000 | 0.000000 (0.000000, 0.000000) |
| 0.001 | 0.803806 | 0.800000 | 0.003806 (0.003044, 0.004567) |
| 0.01 | 0.833573 | 0.800023 | 0.033549 (0.032862, 0.034237) |
| 0.03 | 0.883217 | 0.800209 | 0.083008 (0.082240, 0.083775) |
| 0.1 | 0.960004 | 0.802303 | 0.157701 (0.157333, 0.158069) |

## Learned downstream probes

| Noise ratio | Fit labels | Preprocessing | Random: weak test MSE | Spectral: weak test MSE | Paired difference (95% CI) |
|---|---:|---|---:|---:|---|
| 0 | 128 | raw | 1.006455 | 0.980179 | 0.026277 (0.025292, 0.027262) |
| 0 | 128 | standardized | 1.006456 | 0.980303 | 0.026153 (0.025137, 0.027168) |
| 0 | 128 | whitened | 1.006133 | 1.005829 | 0.000304 (0.000102, 0.000506) |
| 0 | 512 | raw | 1.001525 | 0.915812 | 0.085713 (0.084231, 0.087196) |
| 0 | 512 | standardized | 1.001525 | 0.915791 | 0.085734 (0.084256, 0.087213) |
| 0 | 512 | whitened | 0.917323 | 0.917323 | 0.000000 (-0.000000, 0.000000) |
| 0 | 2048 | raw | 0.852860 | 0.843202 | 0.009658 (0.009368, 0.009948) |
| 0 | 2048 | standardized | 0.852858 | 0.843181 | 0.009677 (0.009397, 0.009958) |
| 0 | 2048 | whitened | 0.841937 | 0.841937 | -0.000000 (-0.000000, 0.000000) |
| 0.03 | 128 | raw | 1.006455 | 0.980242 | 0.026213 (0.025237, 0.027189) |
| 0.03 | 128 | standardized | 1.006455 | 0.980369 | 0.026087 (0.025080, 0.027094) |
| 0.03 | 128 | whitened | 1.006346 | 1.005863 | 0.000483 (0.000184, 0.000782) |
| 0.03 | 512 | raw | 1.001525 | 0.916008 | 0.085517 (0.084031, 0.087004) |
| 0.03 | 512 | standardized | 1.001525 | 0.915989 | 0.085536 (0.084053, 0.087019) |
| 0.03 | 512 | whitened | 0.969141 | 0.917509 | 0.051633 (0.050118, 0.053147) |
| 0.03 | 2048 | raw | 0.934303 | 0.843440 | 0.090863 (0.089915, 0.091810) |
| 0.03 | 2048 | standardized | 0.934311 | 0.843419 | 0.090891 (0.089927, 0.091856) |
| 0.03 | 2048 | whitened | 0.922363 | 0.842166 | 0.080197 (0.079226, 0.081168) |

## Interpretation and limits

Every main checkpoint is numerically full rank. In exact noiseless arithmetic, an invertible linear encoder preserves all input information, so both methods have the same population-optimal error. Empirical whitening is an explicit control for conditioning: without representation noise and with more fitting objects than dimensions, whitened ridge predictions should agree across invertible encoders up to numerical precision.

A raw/standardized ridge gap therefore measures the cost of geometry under that probe protocol, not irreversible information loss. A positive population Bayes-MSE gap after added noise shows that suppressed directions are more fragile to that specified perturbation; no decoder can recover the resulting lost signal. Neither finding by itself establishes the cost for arbitrary nonlinear downstream tasks or natural-image models.

The exact population calculation uses W = U diag(s) V-transpose. With noise variance sigma-squared, direction j retains a fraction s_j-squared / (s_j-squared + sigma-squared) of its linear observation signal. Factor i has MSE 1 minus rho_i times the sum of those fractions weighted by V_ij-squared. The implementation uses an SVD rather than inverting an ill-conditioned covariance.

## Reproduction

From the repository root:

```bash
.venv/bin/python SIGReg/linear_downstream.py --self-test
.venv/bin/python SIGReg/linear_downstream.py --output SIGReg/results/linear_downstream_20261101
.venv/bin/python SIGReg/results/linear_downstream_20261101/plot_results.py
```

Use a fresh output directory for a different configuration. Existing completed runs are resumed only after exact manifest and source-hash checks. [plan.json](../../../results/linear_downstream_20261101/plan.json) records settings, source hashes, checkpoint hashes, and versions. [summary.json](../../../results/linear_downstream_20261101/summary.json) includes strong-factor errors, per-seed values, and all confidence intervals. Each run JSON records per-factor errors and selected hyperparameters.
