# Why the static encoder still generalizes poorly

**More training helps, but the present objective does not reliably produce
separate physical variables.** The original training budget contributed to the
poor results. The encoders also retain substantially more information than
single-coordinate scores suggest. Redundant coding and a square-recovery
loophole are present, but the tests do not establish one shortcut as the cause
of the remaining errors.

These are diagnostics of the [stronger-teacher static experiment](BETTER_TEACHER_REPORT.md).
Every target describes another augmentation of the same snapshot. There is no
next-step prediction. The two observation maps measure three independent
physical variables; students do not see combinations where the first two are
both positive. Teacher pretraining covers the full range, so the missing
combinations are held out from students only.

## What more training changes

All 48 students were replayed from their original initialization. The
validation-selected weights after 4,000 updates matched the original saved
weights exactly in every run. Training then continued from the terminal model,
Adam state, and minibatch-generator state, rather than restarting from a
selected checkpoint. The original learning rate of 0.002 continued through
12,000 updates, followed by 4,000 updates at 0.0005.

The teachers, cached examples, reconstruction rules, architecture, shared
normalization, and objective stayed fixed. At 4,000, 8,000, 12,000, and 16,000
updates, reporting used the checkpoint with the lowest original ID validation
objective so far. Test scores never selected checkpoints. Terminal train and
validation losses are also recorded every 200 updates.

The tables show means over all three paired seeds, with five learned outputs
for three physical variables. Each cell is **4,000 → 16,000 updates**. ID means
new examples from the familiar combinations; held-out means the missing
combination. Lower reconstruction error is better. Higher \(R^2\) is better;
negative values mean worse than predicting the test-set mean.

### Linear observations

| Reconstruction rule | ID reconstruction NMSE | Held-out reconstruction NMSE | Held-out separate-variable \(R^2\) | Held-out decoded-variable \(R^2\) |
|---|---:|---:|---:|---:|
| Sums | 0.372 → 0.370 | 0.694 → 0.679 | −1.693 → −0.611 | 0.677 → 0.344 |
| Cross-products | 0.0028 → 0.0014 | 0.0112 → 0.0093 | 0.035 → 0.194 | 0.945 → 0.982 |
| Products and squares | 0.0020 → 0.0011 | 0.0133 → 0.0109 | −0.452 → −1.226 | 0.956 → 0.974 |
| Small neural rule | 0.0012 → 0.0004 | 0.0582 → 0.0307 | −2.711 → −2.233 | 0.960 → 0.980 |

### Nonlinear observations

| Reconstruction rule | ID reconstruction NMSE | Held-out reconstruction NMSE | Held-out separate-variable \(R^2\) | Held-out decoded-variable \(R^2\) |
|---|---:|---:|---:|---:|
| Sums | 0.369 → 0.370 | 0.537 → 0.480 | −1.156 → −1.447 | −0.769 → −1.096 |
| Cross-products | 0.0194 → 0.0072 | 0.2746 → 0.1737 | −2.754 → −1.752 | −0.235 → 0.428 |
| Products and squares | 0.0122 → 0.0061 | 0.2939 → 0.2070 | −2.436 → −1.492 | 0.282 → 0.741 |
| Small neural rule | 0.0025 → 0.0009 | 0.1373 → 0.0967 | −0.945 → −1.545 | 0.329 → 0.692 |

“Separate-variable” uses the original training-fitted assignment and affine
reader from one encoder output per physical variable. “Decoded-variable” passes
the student's reconstructed teacher representation through the frozen teacher
decoder and then the known simulator inverse. That diagnostic receives no raw
sensor shortcut and fits no new student parameters. Success demonstrates
retention; failure through this particular decoder does not prove information
loss.

Across all 48 runs, held-out reconstruction improved in 33, worsened in 12,
and was unchanged in three. Separate-variable recovery improved in 25,
worsened in 20, and was unchanged in three. The three-output runs are also in
the numerical archive; they do not show a general recovery of separate
variables with longer training. The sums controls already approach their
training rank floors, 0.625 for three outputs and 0.375 for five outputs against
eight whitened targets. Optimization cannot remove that capacity limit.

The five-output cross-product models select checkpoints at 15,800–16,000
updates. Thus the original budget was insufficient for some metrics, and these
runs do not establish that optimization has been exhausted. Better target
reconstruction still does not consistently improve the intended representation.
For example, the original train-fitted linear reader of the composed output
for the physical product becomes worse: its held-out \(R^2\) changes from
0.463 to 0.388 for linear observations and from −9.868 to −12.816 for nonlinear
observations. This is a specific reader's transfer score, not an information
loss test.

![Longer training and held-out recovery](../evidence/training_diagnosis_20261102/training_comparison.png)

## Much of the information remains in the encoder

For the main five-output cross-product candidate, additional diagnostic neural
readers predict the three physical variables from the **frozen** encoder
outputs. Both reader conditions use 4,096 calibration examples, 1,024 validation
examples, the same architecture, and 3,000 training updates. One condition uses
the original student train/validation support. The other uses independent
teacher-pretraining examples covering the full range, including the missing
combination. Student weights and normalization never change.

| Observations | Student updates | Held-out \(R^2\), reader calibrated on familiar combinations | Held-out \(R^2\), reader calibrated across the full range |
|---|---:|---:|---:|
| Linear | 4,000 | 0.978 | 0.999 |
| Linear | 16,000 | 0.979 | 0.999 |
| Nonlinear | 4,000 | −0.190 | 0.940 |
| Nonlinear | 16,000 | 0.801 | 0.991 |

The easy setting largely retains the variables already. In the harder setting,
more training substantially improves a nonlinear reader's transfer, and a
reader calibrated across the full range recovers nearly all factors. This
supports an entangled or difficult-to-decode representation rather than wholesale
loss of the variables in these audited cases. The full-range readers use labels
and see the missing region during calibration: their scores measure
recoverability, not the original unsupervised system's generalization.

A labeled linear reader of the raw sensors, fitted only on the original
training support, reaches held-out \(R^2>0.9996\) in every dataset. The
observations themselves therefore contain an easily recoverable factor signal;
this supervised diagnostic does not supply that solution to a student.

## What the shortcut checks establish

The shared unit-variance normalization remains intact. Across the 96 original
and extended checkpoints, the smallest training-code covariance eigenvalue is
0.0169 and the largest absolute readout weight is 4.13. Fresh augmentations give
primitive disagreements below 0.00076 on ID examples and 0.00138 on held-out
examples. Changing only the two nuisance channels gives disagreement below
0.00047. These checks show no severe scale or near-collinearity attack and no
large reliance on the supplied augmentation noise.

There is nevertheless a real algebraic loophole. Different output coordinates
need not represent different underlying variables. For example, if outputs
include \(a,b,c,d=a+b+c\), then allowed cross-products express

\[
a^2=ad-ab-ac.
\]

Shared centering and unit-variance normalization do not remove that identity;
the readout can absorb their affine coefficients. The numerical oracle recovers
all three squares to maximum error below \(1.1\times10^{-14}\) using redundant
mixtures and cross-products, on training and held-out examples.

The actual fitted five-output cross-product codes also become more redundant.
On independent ID examples, predicting each output from quadratic functions of
the other outputs gives mean \(R^2\) of 0.954 → 0.965 for linear observations
and 0.723 → 0.872 for nonlinear observations. Predicting individual output
squares from the permitted cross-product dictionary gives 0.944 → 0.954 and
0.784 → 0.892, respectively.

**The stronger test does not show that the fitted solution is merely
self-squares.** A training-fitted surrogate predicting the model's own outputs
using only individual coordinates and their squares cannot closely reproduce
the actual predictions. At 16,000 updates its ID discrepancy is about 99 times
the original teacher-reconstruction MSE for linear observations and 36 times
for nonlinear observations, averaging seedwise ratios. Held-out ratios are
about 19 and five. The fitted cross-products therefore matter beyond this
particular additive quadratic surrogate. Accessible squares and redundancy do
not prove that this loophole causes the generalization errors.

## The teacher objective does not identify the intended variables

The better teachers retain factors and ignore noise, but their eight coordinates
are arbitrary learned functions. Reconstructing those coordinates rewards a
different feature dictionary from simply retaining the exact physical axes.
Matched comparisons quantify this:

| Observations | Three true factors with cross-products, train MSE | Learned three-output cross model, train MSE | Five normalized linear mixtures of true factors with cross-products, train MSE | Learned five-output cross model, train MSE |
|---|---:|---:|---:|---:|
| Linear | 0.3166 | 0.2604 | 0.1069 | 0.0028 |
| Nonlinear | 0.4832 | 0.3075 | 0.3206 | 0.0187 |

Learned-model values are from the original 4,000-update selected checkpoints.
The five-output oracle contains the three factors and two redundant linear
mixtures. Its cross-products span the full quadratic dictionary of the three
factors. These comparisons match output budgets; the three-output dictionary
also has a rank floor of 0.25. Oracle factors are noiseless, making their
comparison favorable to the exact physical coordinates.

This establishes a mismatch with the specified physical-coordinate polynomial
dictionary, not that every useful per-factor nonlinear reparameterization must
fail. The objective rewards reconstructing the teacher while remaining stable
under augmentation. It does not require different encoder outputs to carry
distinct sources of variation. More training can improve that objective while
leaving this ambiguity intact.

## Scope and reproducibility

These are exploratory diagnostics prompted by earlier test results, rather than
a fresh confirmatory benchmark. Three paired seeds do not establish a general
law. The additional nonlinear information readers audit only the five-output
cross-product candidate. No new encoder objective was trained, and no specific
shortcut has been causally isolated as the remaining failure's sole cause.

The [result archive](../../results/training_diagnosis_20261102) contains all 48 extended
histories, selected checkpoints at four budgets, terminal weights and optimizer
states, exact replay and frozen-input integrity checks, per-seed metrics,
teacher-coordinate oracles, and 96 checkpoint audits. Final matched-size reader
results are in `information.json`. Earlier exploratory readers with larger
full-range calibration sets remain recorded separately and are not used in the
tables above. Their original source is archived separately.

Code: [training continuation](../../diagnose_training.py), [frozen-code audits](../../diagnose_codes.py),
[information readers](../../diagnose_information.py), and [numerical summary](../../summarize_training_diagnosis.py).
Source snapshots and hashes accompany the results. All 26 existing experiment
tests passed, all 48 baseline replays were exact, and the original teacher/data
files remained unchanged. An independent agent reviewed the continuation and
diagnostic interpretation; its reader sample-count concern was resolved by
rerunning both reader conditions with equal sample counts.
