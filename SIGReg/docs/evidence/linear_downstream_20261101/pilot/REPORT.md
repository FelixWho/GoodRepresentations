# Downstream costs of linear near-collapse

Existing checkpoints are evaluated without retraining. All reported errors are **mean squared error (MSE) for predicting unit-variance shared latent factors**. Lower is better. The population optimal MSE from the original noiseless input is 0.4 for stronger factors and 0.8 for weaker factors; always predicting zero gives 1.

## Protocol

- 1 paired anchor seeds, two training methods; all requested seeds included.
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
| 0 | 0.800000 | 0.800000 | 0.000000 |
| 0.001 | 0.804666 | 0.800000 | 0.004666 |
| 0.01 | 0.831960 | 0.800023 | 0.031937 |
| 0.03 | 0.881489 | 0.800209 | 0.081280 |
| 0.1 | 0.959621 | 0.802300 | 0.157321 |

## Learned downstream probes

| Noise ratio | Fit labels | Preprocessing | Random: weak test MSE | Spectral: weak test MSE | Paired difference (95% CI) |
|---|---:|---|---:|---:|---|
| 0 | 128 | raw | 1.006311 | 0.980357 | 0.025954 |
| 0 | 128 | standardized | 1.006311 | 0.980828 | 0.025483 |
| 0 | 128 | whitened | 1.006018 | 1.005988 | 0.000030 |
| 0 | 512 | raw | 1.001186 | 0.917010 | 0.084176 |
| 0 | 512 | standardized | 1.001188 | 0.917057 | 0.084130 |
| 0 | 512 | whitened | 0.918407 | 0.918407 | 0.000000 |
| 0 | 2048 | raw | 0.853775 | 0.843852 | 0.009923 |
| 0 | 2048 | standardized | 0.853776 | 0.843835 | 0.009941 |
| 0 | 2048 | whitened | 0.842467 | 0.842467 | -0.000000 |
| 0.03 | 128 | raw | 1.006311 | 0.980451 | 0.025860 |
| 0.03 | 128 | standardized | 1.006311 | 0.980911 | 0.025399 |
| 0.03 | 128 | whitened | 1.006331 | 1.006054 | 0.000277 |
| 0.03 | 512 | raw | 1.001187 | 0.917088 | 0.084099 |
| 0.03 | 512 | standardized | 1.001188 | 0.917142 | 0.084046 |
| 0.03 | 512 | whitened | 0.968911 | 0.918561 | 0.050351 |
| 0.03 | 2048 | raw | 0.934016 | 0.844083 | 0.089933 |
| 0.03 | 2048 | standardized | 0.933963 | 0.844066 | 0.089896 |
| 0.03 | 2048 | whitened | 0.921789 | 0.842691 | 0.079098 |

## Interpretation and limits

Every main checkpoint is numerically full rank. In exact noiseless arithmetic, an invertible linear encoder preserves all input information, so both methods have the same population-optimal error. Empirical whitening is an explicit control for conditioning: without representation noise and with more fitting objects than dimensions, whitened ridge predictions should agree across invertible encoders up to numerical precision.

A raw/standardized ridge gap therefore measures the cost of geometry under that probe protocol, not irreversible information loss. A positive population Bayes-MSE gap after added noise shows that suppressed directions are more fragile to that specified perturbation; no decoder can recover the resulting lost signal. Neither finding by itself establishes the cost for arbitrary nonlinear downstream tasks or natural-image models.

The exact population calculation uses W = U diag(s) V-transpose. With noise variance sigma-squared, direction j retains a fraction s_j-squared / (s_j-squared + sigma-squared) of its linear observation signal. Factor i has MSE 1 minus rho_i times the sum of those fractions weighted by V_ij-squared. The implementation uses an SVD rather than inverting an ill-conditioned covariance.

## Reproduction

From the repository root:

```bash
.venv/bin/python SIGReg/linear_downstream.py --self-test
.venv/bin/python SIGReg/linear_downstream.py --output SIGReg/results/linear_downstream_20261101
```

Use a fresh output directory for a different configuration. Existing completed runs are resumed only after exact manifest and source-hash checks. [plan.json](../../../../results/linear_downstream_20261101/pilot/plan.json) records settings, source hashes, checkpoint hashes, and versions. [summary.json](../../../../results/linear_downstream_20261101/pilot/summary.json) includes strong-factor errors, per-seed values, and all confidence intervals. Each run JSON records per-factor errors and selected hyperparameters.
