# Interaction order: Stages 0 and 1

**Completed on 22 November 2026: exact controls, three smoke seeds and twenty
fresh confirmatory seeds. The proposed order-controlled spectral heads did not
provide useful smooth-pair prediction or beat strong fixed pairwise features.**
The neural-head campaign (Stage 2) and encoder adaptation (Stage 3) were not run.

The [frozen protocol](../protocols/ORDER_GENERALIZATION_PROTOCOL.md) implements the
[user handoff](../../resources/order_handoff.md) and
[supplied implementation protocol](../../resources/order_supplied_protocol.md).
This study concerns bounded affine-readout accessibility and generalization to
combinations absent from **downstream labels**. Unlabeled pretraining covers
both parity halves. It does not establish compositional computation or a
JEPA-specific advantage over observation-only methods.

## Primary result

The primary comparison uses the recovered five-dimensional base, 30 head
coordinates from the 360-function Hermite bank, smooth pair targets, and 128
source training plus 128 source validation labels. All ten targets and five
noise repetitions are averaged within each independent seed before inference.
Lower MSE is better; targets have unit population variance and test risks use
noiseless targets. Both source and target are fresh test samples.

| Method | Head width | Source MSE | Target MSE |
|---|---:|---:|---:|
| Base only | 0 | 1.0107 | 1.0120 |
| Raw pairs | 10 | 0.3459 | 0.3488 |
| Raw pairs and triples | 20 | 0.3192 | 0.5332 |
| Full Hermite pair bank | 90 | 0.3073 | 0.3208 |
| Fixed tanh2 pairs | 10 | **0.1379** | **0.1401** |
| Unpenalized spectral Hermite | 30 | 1.0133 | 1.0146 |
| Selected order-controlled spectral Hermite | 30 | 1.0119 | 1.0141 |
| Hard order-two spectral Hermite | 30 | 1.0114 | 1.0136 |
| Random Hermite pair projection | 30 | 0.7403 | 0.7512 |
| Bounded spectral pair bank | 30 | 1.0121 | 1.0136 |
| Random bounded pair projection | 30 | 1.0062 | 1.0093 |
| Univariate-permitting spectral Hermite, unpenalized | 30 | 1.0140 | 1.0152 |
| Univariate-permitting spectral Hermite, selected | 30 | 1.0135 | 1.0158 |

Selected minus unpenalized target MSE is **−0.00050**, paired 95% Student-t CI
**[−0.00408, 0.00308]**. The one-sided source noninferiority upper bound is
0.00132, below the prespecified 0.02 margin. However, the target comparison
neither excludes zero nor reaches the 0.02 practical improvement threshold.
Passing source noninferiority against another poorly fitting method is not
sufficient evidence of utility.

The selected head is worse than fixed tanh pairs by **0.87406** target MSE,
paired 95% CI **[0.80133, 0.94679]**, and worse than full Hermite pairs by
**0.69337**, CI **[0.63256, 0.75418]**. Tanh2 pairs deliberately match the smooth
target family; they are a disclosed strong reference, not a task-agnostic
learning claim. The 90-function reference is wider than the selected head.
At matched width 30, order control also does not beat the hard or bounded
spectral pairwise controls; all three fit the primary tasks poorly.

## What the diagnostics explain

The exact spectral solver minimizes the prescribed alignment-plus-trace
objective globally within each finite bank. Gaussian-reference normalization
assigns every exposed head coordinate variance one, but the learned codes do
not obey that reference at all relevant moments. Mean **actual** per-coordinate
head variance is 0.0090 for the unpenalized spectral head, 0.1746 for the selected
head, and 1.0095 for fixed tanh pairs. Low empirical alignment can therefore
reward low-variance features on learned codes without providing task coverage.
This is evidence of a coverage/reference-mismatch problem, not a failure of the
finite eigensolver. Replacing the reference with empirical whitening would
change the objective and readout geometry; that experiment was not substituted.

Reference entire-span order leakage drops from 0.9998 to 0.00114, but the
true-factor Monte Carlo diagnostic drops only from 4.3281 to 1.0285. Hard pair
features have reference leakage zero yet true-factor diagnostic 1.0358. Thus
low order in learned coordinates is not a certificate of low order in true
factors. The world diagnostic weights orders 3/4/5 by 1/4/10 and can exceed one;
it is not a fraction of high-order variance. It uses 2,048 independent contrast
pairs and 32,768 covariance samples and is an estimate, not a population bound.

All reference selections succeeded. Both bases and both Hermite banks selected
lambda 10 at width 30 and lambda 1 at width 10 in every confirmatory seed.
All candidate lambda paths remain in the raw results. All world covariance
diagnostics were full rank at the declared tolerance; the maximum condition
number was 1,210.5. Every downstream coefficient norm satisfied the bound 2 to
floating-point tolerance.

Recovery improves evaluation-only signed-permutation axis MSE from 0.5727 to
0.0705 and pair-product MSE from 1.1081 to 0.1849 on average. One seed has poor
recovery (axis MSE 0.7079); it remains included in every aggregate and interval.
For original, unrecovered coordinates, fixed tanh target MSE is 0.5903 and the
selected spectral target MSE is 1.0295. No true-factor rotation is supplied to
any method. Recovery uses a designated observed anchor, an explicit benchmark
advantage; these runs do not demonstrate automatic anchor discovery.

## Secondary results and boundaries

With recovered coordinates, selected width-30 target MSE at label budgets
32/128/512 is 1.0540/1.0141/1.0024; fixed tanh pairs achieve
0.2781/0.1401/0.1188 and full Hermite pairs 0.5969/0.3208/0.2097.
Width 10 remains near unit risk. More source labels do not resolve this
spectral coverage limitation within the tested budgets.

The raw-pair reference illustrates the intended transfer distinction more
clearly: adding raw triples lowers smooth source MSE from 0.3459 to 0.3192
but raises target MSE from 0.3488 to 0.5332. This secondary comparison changes
feature width and source fit, so it is not the primary matched-width test.

The target family matters. Raw pair features achieve 0.1637 target MSE on raw
pair tasks; the same tanh reference that wins on smooth tasks reaches 0.4343.
On higher-polynomial tasks the selected spectral head reaches 0.9483 versus
1.0036 unpenalized, but both remain poorly fitted. This secondary outcome does
not replace the prespecified smooth-task result.

Sign pairs and complementary sign triples agree on every source example and
share identical source noise. Fixed tanh pairs have identical source risk
0.3984 for both extensions, but target risk is 0.4029 for pairs and 2.8464 for
triples. Source data cannot identify which extension was intended. The maximum
numerical disagreement across all methods in source risk, coefficient norm,
and effective ridge penalty is 6.5e−13. Raw ridge-grid choices can differ when
the active norm constraint makes them mathematically equivalent.

## Stage 0 and implementation checks

All five supplied check scripts passed and all five supplied numerical result
files reproduced within 1e−8 relative/absolute comparison tolerance. The
five-factor sign witness gives (source,target) risks (1,1), (0,0), (0,1) at
maximum orders one, two, three. The four-factor boundary exhibits aliasing.
The ReLU counterexample, Gaussian-preserving warp, entire-span cancellation,
operator normalization and output-scaling controls passed. Complete polynomial
kernel rotation predictions agree to 1.69e−14. These conditional controls do
not establish the corresponding guarantees for approximately recovered codes.

All **35 repository tests** passed, including six new tests of known ANOVA
coefficients, the global spectral solution, bounded-bank normalization,
cancellation, capped ridge, sufficient-statistic risks and parity sampling.
Every head is saved and hashed before evaluator factors or downstream labels
are opened. The audit verifies checkpoints, fitted heads, result hashes, frozen
source snapshots, 140 distinct evaluation splits and 100 distinct noise streams.

The first smoke evaluation failed on the empty base-only head's largest
eigenvalue lookup before head selection or label evaluation. The implementation
was corrected to report zero reference leakage for that head and regression
tested. The three smoke evaluations then passed. No model, budget or selection
rule changed after viewing smoke outcomes; failures and logs are retained.

## Execution and audit artifacts

Stage-0 job 4661733, smoke training 4661772, failed smoke evaluation 4661793,
corrected smoke evaluation 4661801, confirmatory GPU training 4661845 and CPU
evaluation 4661846 are recorded in the results. All 20 confirmatory training
and evaluation tasks exited successfully. Training plus recovery averaged
about 29.5 seconds per seed; CPU head fitting and evaluation averaged 17.0
seconds per seed, including 5.9 seconds for fitting. Queue time is excluded.
One fixed renderer was used: uncertainty reflects encoder/data seeds, not
variation across observation worlds. Secondary intervals are descriptive and
not corrected for multiple comparisons.

Local, gitignored artifacts:

- `results/order_confirm/report/tables.json`: all means, seed uncertainty and
  paired comparisons, including both bases, widths, task families and budgets.
- `results/order_confirm/report/per_seed.csv`: every seed/method summary.
- `results/order_confirm/report/`: source/target, leakage and label-budget plots.
- `results/order_confirm/seed_*/`: encoders, recovery states, fitted heads,
  matrices, normalization, lambda paths, raw task/noise results and fingerprints.
- `exports/Accessibility_order_stages01.zip`: compact audit bundle with all
  checkpoints, head projections, raw task results, projected world matrices,
  source, tests, protocols, controls and logs. Large unprojected bank matrices
  remain local and can be regenerated; this omission is explicit in its README.

The 165,927,569-byte archive passed ZIP CRC and all 851 manifest checks.
From its extracted copy, all 35 tests and five supplied controls passed, and
regenerated tables were byte-identical. Independent Slurm job 4662033 reran
seed 0 using only the extracted checkpoint and source: both bases' fitted
heads, raw task results, alignment matrices and world matrices reproduced
exactly (maximum absolute difference zero). Post-export verification is saved
in `exports/Accessibility_order_stages01.verification.json`.

For a fresh campaign, use a new output directory and the supplied Slurm scripts:

```bash
mkdir -p Accessibility/slurm/logs
sbatch --export=ALL,OUTPUT=Accessibility/results/order_new,PHASE=confirm Accessibility/slurm/order_train.slurm
# Replace TRAIN_JOB_ID with the returned array ID.
sbatch --dependency=aftercorr:TRAIN_JOB_ID --export=ALL,OUTPUT=Accessibility/results/order_new Accessibility/slurm/order_evaluate.slurm
python Accessibility/scripts/report_order.py --input Accessibility/results/order_new
```

A future change should first address useful feature coverage under the actual
learned-code distribution while preserving a well-defined readout norm and
order diagnostic. These results do not justify scaling the present spectral
objective into a neural-head campaign. Stages 2 and 3 remain unrun.
