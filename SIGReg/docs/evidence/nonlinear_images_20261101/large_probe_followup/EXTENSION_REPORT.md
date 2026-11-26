# Warm-start extension: larger downstream decoders

This extension was recorded in [extension_plan.json](../../../../results/nonlinear_images_20261101/large_probe_followup/extension_plan.json) before evaluating the three warm-start CNNs. The original nine-model plan remains unchanged. These CNNs began from the supervised-coordinate models and then continued training with uniform-slice SIGReg. All encoders are frozen during this follow-up.

The [larger-probe protocol](REPORT.md) is reused exactly: 16,384 fitting objects, 4,096 validation, 8,192 test; raw/whitened ridge and separate 128–128 SiLU MLPs for shared factors S and observed coordinates X. Fresh data and probe initialization seeds are matched to the supervised baseline within each seed. No hyperparameter is retuned for this extension.

All values below are **weak-factor test mean squared error (MSE)**. Lower is better. The coordinate-information Bayes references are 0.8 for S and 0 for X; predicting the known zero mean gives population MSE 1.

| Target | Probe | Supervised before continuation | After uniform-slice continuation | Paired MSE increase (95% CI) |
|---|---|---:|---:|---|
| shared | ridge_raw | 0.805065 | 0.989711 | 0.184646 [0.177887, 0.191406] |
| shared | ridge_whitened | 0.805066 | 0.989423 | 0.184357 [0.177580, 0.191134] |
| shared | mlp_whitened | 0.814379 | 0.989164 | 0.174785 [0.166205, 0.183365] |
| view | ridge_raw | 0.003420 | 0.935352 | 0.931932 [0.918737, 0.945128] |
| view | ridge_whitened | 0.003420 | 0.935321 | 0.931901 [0.918375, 0.945428] |
| view | mlp_whitened | 0.003949 | 0.857750 | 0.853801 [0.815631, 0.891972] |

Means and paired 95% t intervals use three seeds. This remains an exploratory protocol with only two degrees of freedom for the intervals. Poor prediction by these probes does not prove irreversible information loss.

## What larger probes recover

| Frozen encoder | Original 2,048-label whitened ridge, weak S MSE | Larger 16,384-label whitened ridge | Larger nonlinear probe |
|---|---:|---:|---:|
| random | 0.986935 | 0.982305 | 0.969363 |
| reference | 0.914890 | 0.906426 | 0.896971 |
| supervised | 0.810303 | 0.805066 | 0.814379 |
| warm_random | 0.994304 | 0.989423 | 0.989164 |

This comparison is descriptive: the follow-up uses fresh evaluation objects and changes both the label budget and nonlinear probe architecture. Any improvement demonstrates additional recoverable signal; a remaining gap cannot establish that still stronger decoders would fail.

Reproduce from the repository root after the main larger-probe run:

```bash
.venv/bin/python SIGReg/results/nonlinear_images_20261101/large_probe_followup/run_warm_extension.py
```

[Transferred X decoder](TRANSFER_REPORT.md) uses privileged X labels and known correlations to measure additional shared-factor recoverability without any new training.
