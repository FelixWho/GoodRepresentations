# First empirical pilot: an encouraging recovery signal, with clear limits

**Scope correction:** These runs are a next-step forecasting variant. The
original encoder proposal matched a frozen teacher's representation of another
augmented view of the same input. Here that target was changed to whitened
future sensor readings. These results should not be treated as a direct test
of the original encoder-training objective.

The square-free objective is worth a more controlled follow-up on **variable
recovery**. It has not demonstrated superior forecasting or general causal
discovery. This pilot tests the no-masking, frozen-target candidate B adapted to
next-step dynamics prediction; it does not test the masked residual candidate A
or a jointly learned JEPA target.

All runs are CPU-only and require no dataset download. There were 45 initial
fits, nine longer fits, and nine fits with an oversized latent budget: 63 fits
in about 135 seconds of recorded fit time, excluding setup, plotting, and tests.
Each group uses three initialization/training seeds and one fixed dataset.

See [README.md](../../README.md) for the objective, data generation, split, metrics,
limitations, reproduction commands, and original Lorenz source.

## Most useful result: four learned coordinates, three true variables

After the initial pilot showed seed-sensitive recovery, we increased training
from 1,500 to 6,000 steps. An additional follow-up increased the primitive budget
from three to four, to avoid relying only on supplying the exact true dimension.
All three decoder methods received the same budget and training duration.
Checkpoint selection used in-distribution validation data only.

The following numbers are means ± sample standard deviations over three seeds:

| Decoder | ID next-step NMSE ↓ | Held-out combination NMSE ↓ | Factor alignment \(R^2\) ↑ | 20-step OOD sensor NMSE ↓ |
|---|---:|---:|---:|---:|
| Cross-products, excluding squares | 0.0007 ± 0.0002 | 0.0352 ± 0.0284 | **0.9681 ± 0.0187** | 0.5420 ± 0.0486 |
| Full quadratic, including squares | 0.0004 ± 0.0001 | 0.0323 ± 0.0089 | 0.8289 ± 0.0308 | 0.5590 ± 0.1977 |
| Small neural decoder | 0.0008 ± 0.0002 | 0.0477 ± 0.0095 | 0.6723 ± 0.0223 | 0.5233 ± 0.1673 |

**What this suggests:** restricting the available operations may favor
coordinates aligned with the underlying variables, even when all models fit
the target well. Cross-product alignment is higher than both controls for each
of the three paired seeds. There is no consistent forecasting/rollout win.

Factor alignment is the best one-to-one assignment of the three true
**next-step** variables to three of the four learned coordinates, scored by
squared linear correlation. It is an evaluation diagnostic using known factors;
the factor labels are not used by the optimizer. It does not establish that the
fourth coordinate is unused, that the model inferred the number of variables,
or that the coordinates support correct causal interventions.

The encoder is identical across methods; decoder parameter counts differ:
486 total parameters for cross-products, 510 for full quadratic, and 602 for the
neural decoder. This is not a parameter-matched comparison.

| Full-sensor control, without the latent bottleneck | ID NMSE | OOD NMSE |
|---|---:|---:|
| Persistence | 0.2106 | 0.0199 |
| Direct linear regression | 0.0232 | 0.0335 |

These controls are competitive on OOD next-step prediction. The main evidence
here is a distinction in **recovered coordinates**, not an advantage over simple
forecasting baselines. ID and OOD have different target-energy denominators;
their NMSE values should not be interpreted as errors on the same physical scale.

Removing cross-products after fitting raises OOD NMSE from 0.0131–0.0672 to
0.3906–0.5265 across seeds. This verifies that the fitted predictor uses its
nonlinear features. Ablation is not a guarantee that those features correspond
to the true causal mechanisms.

[Exact aggregate table](../evidence/overcomplete_20261102/table.md) ·
[All metrics and curves](../evidence/overcomplete_20261102/results.json) ·
[Figure](../evidence/overcomplete_20261102/summary.png)

## What failed or remained unreliable

### Exact-size bottleneck: one good seed was not the overall result

With three coordinates and 6,000 steps, cross-product factor alignment was
0.198, 0.601, and 0.999 across seeds. Its mean OOD NMSE was 0.1918, compared with
0.0983 for the neural decoder. Supplying the correct latent dimension did not
make training reliably recover the factors. Longer training alone did not
remove the failures. Local optimization, the bounded encoder, and the objective
itself have not yet been disentangled as explanations.

[Longer exact-size comparison](../evidence/convergence_20261102/table.md)

### The tested sparsity penalty did not improve the short pilot

On the favorable Lorenz sensor, the short cross-product fit had mean OOD NMSE
0.3631; adding the tested group penalty gave 0.3652. Its factor alignment was
also essentially unchanged. This tests **one penalty weight**, not whether all
sparse formulations can help. There is no reason to add this penalty to the
minimal objective on the present evidence.

### Changing the target family can defeat the cross-only bottleneck

For `lorenz_dense`, the physical dynamics are unchanged, but the target sensor
also exposes squared state features. The short cross-only fit has mean ID NMSE
0.4037, versus 0.1602 for full quadratic and 0.0482 for the neural decoder.

There are nine whitened target coordinates, while three primitive coordinates
and their three cross-products provide only six nonconstant decoder features.
The cross-only training error therefore has a rank floor of one third per
target coordinate. This illustrates why results depend on the chosen teacher
representation; the world having cross-variable dynamics does not force every
useful observation embedding to have a square-free representation.

### The one-factor shortcut survives the algebra restriction

For a scalar state \(a\), three coordinates

\[
u=(a,a^2,a^4)
\]

and their square-free products span the six features
\(a,a^2,a^3,a^4,a^5,a^6\). A capacity oracle reconstructs the whitened sensor to
numerical precision on both train and held-out data. This oracle uses the true
future scalar; it is a representability check, not a forecasting result.

The learned cross-product fits also beat the affine bottleneck's 0.5 training
error floor despite there being only one true factor. Therefore, beating that
floor **cannot certify that several separate variables have been discovered**.

[All three-world pilot results](../evidence/pilot_20261102/table.md) ·
[Decoder-capacity controls](../evidence/pilot_20261102/results.json)

## Limits of the positive signal

- The favorable sensor is deliberately a random mixture of state coordinates
  and their cross-products. The frozen target is train-whitened sensor data,
  not an independently learned representation. This is a mechanism/optimization
  test with known target structure, not validation on images or a pretrained JEPA.
- The physical model is Lorenz's reduced convection system; we sample reset
  states rather than a natural long-run trajectory. The experiment does not
  demonstrate natural-image perception, intervention identifiability, or graph
  recovery.
- The oversized run uses a fixed capacity of four. It does not learn the number
  of variables. Three model seeds on one sensor/dataset are a pilot, not a robust
  estimate over environments.
- The longer run and oversized run were motivated by initial seed sensitivity.
  They are exploratory follow-ups. No OOD checkpoint tuning or seed selection
  was performed, but these are not preregistered confirmatory results.
- There are no stochastic information constraints; bounded continuous
  coordinates can still carry redundant nonlinear functions of other factors.

## The next small experiment

Freeze this setup and repeat the four-coordinate comparison over independent
sensor rotations and data seeds. Keep the full-quadratic and neural controls,
match their parameter counts where practical, and report all seeds. Include a
fixed target family with mixed/self terms rather than only favorable cross terms.
The immediate question is whether the recovery difference survives these
changes, not whether every prediction metric improves.

If it survives, add a tiny image encoder on rendered states with nuisance
augmentations and the same held-out combination split. Then replace the
whitening proxy with a teacher trained without factor labels. A full natural
image campaign should wait until these two added difficulties are separable.

## Verification and saved evidence

Six control tests pass: split isolation and whitening, the tight affine rank
floor, the Lorenz equilibrium, favorable/mismatched sensor capacity, the exact
one-factor shortcut, and feature construction for an oversized bottleneck.
All 63 research fits completed; configs, source snapshots/hashes, datasets,
checkpoints, validation curves, per-seed metrics, tables, and plots are saved.
The earlier three-coordinate runs retain the exact earlier source snapshot.
