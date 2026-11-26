# Nonlinear images and the cost of near-collapse

**We now observe the failure in a fully trainable nonlinear image encoder, and
we have measured downstream prediction costs.** The strongest image experiment
starts with an encoder that already represents every factor. Subsequent
uniform-slice SIGReg training makes weaker shared factors much harder to predict
while improving the training objective.

The image evidence concerns synthetic rendered images and one small CNN
architecture. It is not yet evidence about natural photographs or all image
encoders, and it does not extend our linear global-minimizer theorem.

## What the images contain

Each image is a grid of 16 small blobs. Every blob has a horizontal and vertical
position, giving 32 known factors. Two views of an object contain noisy
measurements of those factors. Half agree strongly across views (correlation
0.6); half agree weakly (correlation 0.2). A shuffled layout spreads both groups
across positions and axes.

![Paired controlled images](evidence/nonlinear_images_20261101/example_views.png)

The mapping from coordinates to pixels is nonlinear. The encoder has two
convolutional layers and a fully connected hidden layer, with ReLU nonlinearities
and 136,576 trainable parameters. Its output has 32 coordinates; there is no
separate projector or smaller imposed bottleneck.

We checked that the rendered pixels retain the input coordinates: an analytic
inverse recovers them with MSE around 7 × 10⁻¹⁴. A supervised version of the
same CNN also learns to recover every group accurately. Missing input information
or insufficient output dimension therefore does not explain the observed failure.

## The clearest experiment: start with the information already present

First train the CNN to recover the coordinates from each image. Then continue
training all its layers using agreement plus SIGReg, with no coordinate labels.
The supervised starting point is a privileged diagnostic, not an unsupervised
competitor.

| Stage, mean over three paired seeds | Weak shared-factor MSE | Uniform-slice training objective |
|---|---:|---:|
| Supervised starting representation | 0.8103 | 0.3551 |
| After uniform-slice SIGReg training | 0.9943 | 0.2218 |
| After covariance-adapted SIGReg training | 0.8503 | 0.2565 |

**MSE is mean squared prediction error on new objects; lower is better.** Each
shared factor has variance 1. Always predicting its mean gives expected MSE 1.
The original noisy coordinates allow optimal weak-factor MSE 0.8. Thus the
starting representation is close to the available-information reference, while
the final one is much harder for this decoder to use.

These errors use a linear ridge decoder after train-only empirical whitening,
with 2,048 fitting labels, 1,024 additional validation labels, and 4,096 test
objects. Whitening rescales covariance directions so a small numerical amplitude
alone is not enough to explain the gap. Strong-factor prediction remains good.

The second column of numbers is a **composite training objective**, not MSE. It
combines one quarter of the view-agreement MSE with weighted SIGReg. The same
nominal weight, $\lambda=0.05$, is used when comparing checkpoints; the
coefficient on SIGReg is $\lambda/(1-\lambda)$. Uniform-slice training improves
this score while worsening weak-factor prediction. The adaptive branch starts
from the same supervised checkpoints and uses matching fresh training views.

## The effect also appears from random initialization

All eight paired seeds show higher weak-factor prediction error with uniform
slices than with covariance-adapted directions. Both methods train the full CNN
from the same random initialization within each pair.

| Metric, mean over eight paired seeds | Uniform slices | Covariance-adapted slices |
|---|---:|---:|
| Weak shared-factor test MSE, whitened ridge | 0.9873 | 0.8972 |
| Strong shared-factor test MSE, whitened ridge | 0.6876 | 0.4335 |
| Participation ratio, maximum 32 | 8.18 | 30.53 |
| Uniform-slice objective at the common weight | 0.2430 | 0.2549 |

The weak-factor MSE difference is **0.0901**, with a paired 95% t interval of
**[0.0622, 0.1180]** across eight seeds. These are the same 2,048-fitting-label
probes described above. The first three pairs were in the original fixed plan;
the additional five pairs were planned after inspecting those results. The
report gives both stages separately, so the combined interval should not be
read as a wholly prespecified confirmatory test.

Participation ratio describes how many directions carry substantial output
variance. Here, uniform-slice representations concentrate their variance in
roughly eight effective directions out of 32. This is evidence of empirical
near-collapse, not a count of exactly missing dimensions. The separate
prediction measurements connect that geometry to a downstream cost.

## Does the result survive controls?

The original fixed study includes three seeds for each setting. A separately
planned replication adds five fresh pairs to the primary uniform-versus-adaptive
comparison, with the same architecture and hyperparameters. All planned runs
are included: **34 CNN runs and 381,000 training updates**, plus four development
pilots kept separately. The controls below have three seeds each.

The controls ask different questions:

- **Independent covariance directions:** estimate directions from 1,024 separate
  images every 100 updates, then apply the same one-dimensional statistic on
  fresh training images. This improves factor recovery in the measured runs,
  but full covariance rank does not guarantee all factors are retained. It is
  an empirical adaptive algorithm, not the population oracle or a proved cure.
  It also uses extra images and computation, so this is not a matched-cost
  efficiency comparison.
- **Swapped layout:** exchange where stronger and weaker factors appear in the
  image. This checks whether one particular region or axis causes the result.
- **Equal view correlations:** make both groups equally consistent. This checks
  selective preference separately from general compression or optimization failure.
- **Stronger regularization:** increase its weight with the other training
  settings fixed. This is a control, not a fully tuned competing method.
- **Larger downstream probes:** keep the trained CNNs frozen and increase both
  fitting data and decoder capacity.

The [image report](evidence/nonlinear_images_20261101/REPORT.md) gives all MSEs,
paired seed differences, confidence intervals, spectra, runtimes, and completion
counts. Original and added replication seeds are identified separately.

## Better decoders recover additional information

The larger-probe follow-up uses 16,384 fitting labels, 4,096 validation labels,
and 8,192 independent test objects. Its nonlinear decoder has two hidden layers
of 128 units. CNN parameters remain frozen throughout this evaluation.

More labels and nonlinear decoding recover additional weak-factor signal.
For the warm-start experiment, however, the deterioration remains large:

| Weak shared-factor test MSE, three paired seeds | Before continuation | After uniform-slice continuation |
|---|---:|---:|
| Larger-data whitened ridge | 0.8051 | 0.9894 |
| Two-hidden-layer nonlinear decoder | 0.8144 | 0.9892 |

The nonlinear-decoder MSE increase is 0.1748, with a paired 95% t interval of
[0.1662, 0.1834]. These intervals describe three seeds in an exploratory
follow-up; they do not cover uncertainty from changing architectures or data.

A further diagnostic trains a decoder for the observed coordinates, then
converts its outputs into shared-factor predictions using the known data
generator. It achieves weak-factor MSE 0.8034 before continuation and 0.9729
afterward. This uses **privileged coordinate labels and known correlations**,
so it is a recoverability check rather than the same downstream supervision
protocol. It demonstrates additional signal beyond the direct probes.

This is a crucial qualification:
**poor prediction by a chosen decoder does not prove that the representation
contains no recoverable information.** Larger decoders have not exhausted all
possible capacity or training schedules.

Predicting the shared latent factor and predicting the observed coordinate are
also different tasks. The former has irreducible view noise; the latter does
not. We report both rather than calling every error a reconstruction loss.
See the [larger-probe report](evidence/nonlinear_images_20261101/large_probe_followup/REPORT.md),
[warm-start extension](evidence/nonlinear_images_20261101/large_probe_followup/EXTENSION_REPORT.md),
and [transferred-coordinate decoder](evidence/nonlinear_images_20261101/large_probe_followup/TRANSFER_REPORT.md).

## The existing linear checkpoints tell a different, useful story

We evaluated all ten original random/spectral checkpoint pairs without retraining.
All are numerically full rank. In exact noiseless arithmetic, the original
information is still recoverable.

| Evaluation of weak shared factors | Uniform-slice training | Spectral-control training |
|---|---:|---:|
| Ridge probe, 512 fitting labels, global scaling | 1.0015 | 0.9158 |
| Same label budget, train-only whitening | 0.9173 | 0.9173 |
| Population-optimal decoder after 3% RMS representation noise | 0.8832 | 0.8002 |

Every value is prediction MSE, averaged over ten seeds. The learned probes use
4,096 additional validation labels and 8,192 test objects. The first two rows
have no added representation noise.

Whitening removes the noiseless linear decoding gap at 512 and 2,048 fitting
labels. The 128-label case is rank-limited after centering and retains a small
gap, documented in the full report. This identifies a
**conditioning cost**: the information is present, but an ordinary finite-data
probe has trouble using directions with very different scales.

The last row tests a different cost. We deliberately add independent Gaussian
noise with standard deviation equal to 3% of the representation's RMS, its
typical coordinate magnitude. After that perturbation, even the optimal decoder
has higher error for the near-collapsed representation. The paired MSE gap is
0.0830, with a 95% interval of [0.0822, 0.0838]. This is a specified robustness
scenario, not noise measured during the original training.

The [linear downstream report](evidence/linear_downstream_20261101/REPORT.md)
contains the full noise curve, label budgets, uncertainty, and mathematical
checks.

## What this establishes

The synthetic CNN experiments show a practical loss of access to weaker shared
factors under the tested downstream decoders. Warm starts show training moving
away from an already informative representation while improving its own score.
The linear experiments isolate conditioning and sensitivity to added noise.

We have not proved complete information erasure in the empirical CNNs, global
optimality of their training outcomes, a natural-image effect, or a generally
reliable adaptive sampler. Larger-probe results reinforce the need to distinguish
measured decoding difficulty from an impossibility theorem.

## Reproduce or inspect the evidence

The saved plans, configurations, source snapshots, checkpoints, and evaluation
features are under the two dated result directories linked above. Within each
recorded protocol, image probes fit preprocessing on training data and select
hyperparameters on validation data; test labels do not select encoder
checkpoints, transforms, or hyperparameters. Later exploratory protocols were
informed by earlier results and are identified separately.

From the repository root:

```bash
make test
.venv/bin/python SIGReg/linear_downstream.py --self-test
.venv/bin/python SIGReg/linear_downstream.py
.venv/bin/python SIGReg/nonlinear_campaign.py --workers 2
.venv/bin/python SIGReg/nonlinear_replication.py --workers 2
.venv/bin/python SIGReg/validate_nonlinear_images.py
.venv/bin/python SIGReg/nonlinear_report.py
```

Completed training runs are reused only when their recorded configurations and
source hashes match. Use a fresh output directory after changing code or
settings. The larger-probe report records its separate reproduction commands.
