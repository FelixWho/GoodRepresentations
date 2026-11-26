# Larger-probe follow-up on frozen image encoders

**Exploratory sensitivity analysis.** This follow-up was designed after seeing weak-factor recovery gaps with smaller probes. All nine existing CNNs remain frozen; only downstream decoders are fitted.

## Protocol

- Three paired encoder seeds (1, 2, 3), methods: uniform random slices, empirical reference-eigendirection slices, and supervised-coordinate control.
- Fresh 16,384 fitting objects, 4,096 validation objects, and 8,192 test objects; data are matched across the three methods within each seed.
- Targets are the 32 shared Gaussian factors S and, separately, the 32 observed coordinates X that were rendered into each input image. The first 16 are stronger and the last 16 weaker across views.
- Raw/global-scaled and train-only-whitened ridge: one validation-selected penalty per target coordinate.
- Nonlinear probes: two hidden layers of 128 SiLU units, whitened features, 200 epochs, batch 512, Adam with learning rate 0.001 decaying to 0.0001, weight decay 0.0001, gradient clipping at 10. Separate networks predict S and X.
- MLP weights are selected by overall validation MSE every five epochs. Test labels are used only after the checkpoint has been selected.
- All preprocessing uses fitting features only. No representation noise is added.

**Metric:** MSE averages squared prediction error over held-out objects and factors in the stated group. Lower is better. Predicting the known zero mean has population MSE 1 for either target. Given the original observed X, the Bayes MSE for S is 0.4 (strong) and 0.8 (weak); predicting X from X has MSE 0. These are coordinate-information references, not claims that a given image encoder or probe attains them.

## Weak-factor test MSE

| Target | Probe | Uniform slices | Reference slices | Supervised control | Paired uniform − reference (95% CI) |
|---|---|---:|---:|---:|---|
| shared | ridge_raw | 0.982622 | 0.906460 | 0.805065 | 0.076162 [-0.021936, 0.174259] |
| shared | ridge_whitened | 0.982305 | 0.906426 | 0.805066 | 0.075879 [-0.021867, 0.173624] |
| shared | mlp_whitened | 0.969363 | 0.896971 | 0.814379 | 0.072392 [-0.026646, 0.171429] |
| view | ridge_raw | 0.898591 | 0.513961 | 0.003420 | 0.384630 [-0.117426, 0.886686] |
| view | ridge_whitened | 0.898522 | 0.513954 | 0.003420 | 0.384567 [-0.117548, 0.886682] |
| view | mlp_whitened | 0.718356 | 0.349516 | 0.003949 | 0.368840 [-0.163346, 0.901027] |

Values are means over three paired encoder/data seeds. Intervals are 95% paired t intervals over those seeds (two degrees of freedom), so they are exploratory and should not be treated as broad generalization guarantees.

A remaining probe gap means these specified, more data-rich decoders recover less of the target. Failure of ridge or an MLP does not prove that the representation contains no recoverable information; a different decoder might still succeed. The supervised control changes the training objective and uses coordinate labels, so it is a capacity check, not a fair SSL method.

## Reproduction and provenance

From the repository root:

```bash
.venv/bin/python SIGReg/image_probe_followup.py
```

[plan.json](../../../../results/nonlinear_images_20261101/large_probe_followup/plan.json) was written before the follow-up results and records all settings and source/checkpoint hashes. Source snapshots, selected MLP weights, train-only transforms, per-factor metrics, validation histories, and every run result are saved. [summary.json](../../../../results/nonlinear_images_20261101/large_probe_followup/summary.json) includes strong-factor errors and all paired values. No pretrained encoder file is modified.

[Warm-start extension](EXTENSION_REPORT.md) evaluates the three supervised-to-uniform-slice CNNs with the identical larger-probe protocol and compares the original smaller probes with these larger decoders.

[Transferred X decoder](TRANSFER_REPORT.md) uses privileged X labels and known correlations to measure additional shared-factor recoverability without any new training.
