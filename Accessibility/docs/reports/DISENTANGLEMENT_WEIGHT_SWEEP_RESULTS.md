# Disentanglement regularization strength sweep

Status: three-seed sweep completed. All 12 training groups and all 12 evaluation groups finished successfully; the report was generated with zero failed cases.

[Protocol](../protocols/DISENTANGLEMENT_WEIGHT_SWEEP_PROTOCOL.md) · [Detailed report and plots](../../results/weight_sweep_v1/DISENTANGLEMENT_WEIGHT_SWEEP_RESULTS.md) · [Submission record](../../results/weight_sweep_v1/submission.json).

The automated screen found no unlabeled-selected candidate meeting the prespecified combined factor-recovery and unseen-interaction improvement criteria. No 20-seed confirmation has been submitted. The detailed report includes all weights, paired uncertainty, and validity checks; this screen does not establish that either regularizer is universally ineffective.

- prepare: `4664994`
- plan: `4664995`
- train: `4664996`
- select: `4664997`
- evaluate: `4664998`
- report: `4664999`

Raw weights 0, 0.01, 0.1, 1, 10, 100; any additional gradient-calibrated weights will be recorded before training. Historical/original worlds and sparse/dense controls use three matched seeds. Confirmatory runs are conditional on valid smoke improvements.
