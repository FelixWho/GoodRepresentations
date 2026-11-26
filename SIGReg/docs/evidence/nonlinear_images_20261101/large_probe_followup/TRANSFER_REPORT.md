# Recovering shared factors through an observed-coordinate decoder

**This diagnostic demonstrates additional recoverable signal.** The already-trained observed-coordinate MLP predicts X from the frozen representation. Multiplying each output by the known square root of its cross-view correlation gives a shared-factor S prediction. No new training or test-based checkpoint selection occurs.

**Privileged supervision:** these decoders use X labels, not only S labels, during fitting; transfer also uses the known generator correlations. This is a recoverability diagnostic, not an equivalent label-budget comparison against a downstream task that supplies only S labels.

The Gaussian generator gives $\mathbb{E}[S_i\mid X]=\sqrt{\rho_i}X_i$. For any fixed decoder $\widehat X_i(Z)$, independence of the conditional residual implies the population identity

$$
\mathbb{E}(S_i-\sqrt{\rho_i}\widehat X_i)^2
=1-\rho_i+\rho_i\,\mathbb{E}(X_i-\widehat X_i)^2.
$$

The table uses **directly measured shared-factor test MSE**, not substitution of finite-test X errors into that identity. Finite-test cross terms need not vanish exactly. All methods share the same 8,192 test objects per seed and the original 16,384-fitting / 4,096-validation protocol.

| Frozen encoder | Strong S test MSE | Weak S test MSE |
|---|---:|---:|
| random | 0.626326 | 0.945605 |
| reference | 0.426660 | 0.871409 |
| supervised | 0.403677 | 0.803440 |
| warm_random | 0.410550 | 0.972858 |

| Paired comparison | Weak S MSE difference | 95% paired t CI |
|---|---:|---|
| random_minus_reference | 0.074196 | [-0.030934, 0.179326] |
| warm_random_minus_supervised | 0.169419 | [0.161084, 0.177754] |

Lower MSE is better. The original-coordinate Bayes references are 0.4 (strong) and 0.8 (weak); predicting the known mean gives population MSE 1. Results average three paired seeds, so intervals have only two degrees of freedom. The learned X probes often selected late training epochs; their capacity and convergence are not exhausted. A remaining gap does not prove irreversible information loss.

[transfer_plan.json](../../../../results/nonlinear_images_20261101/large_probe_followup/transfer_plan.json) was saved before evaluating this diagnostic. [transfer_results.json](../../../../results/nonlinear_images_20261101/large_probe_followup/transfer_results.json) contains all per-factor test errors and exact reproduction checks against the original X-decoder test errors. Reproduce from the repository root:

```bash
.venv/bin/python SIGReg/results/nonlinear_images_20261101/large_probe_followup/transfer_view_decoder.py
```
