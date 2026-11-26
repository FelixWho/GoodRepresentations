# Controlled nonlinear image study

Written before the confirmatory runs on 1 November 2026. Seed-0 pilots are
development checks and will be reported separately. No confirmatory run will
be selected or excluded based on test performance.

## Questions

1. Does empirical SIGReg with alignment selectively suppress weak shared factors
   when all layers of a nonlinear image encoder are trained?
2. Does that suppression increase held-out factor-prediction MSE after controlling
   for representation scale and conditioning?
3. Can an independent-batch covariance-direction control or stronger regularization
   improve retention? This is not a test of a proven nonlinear spectral objective.

## Data and encoder

Each 32×32 grayscale image is a 4×4 grid of Gaussian blobs. The 32 horizontal
and vertical positions are smooth, injective functions of Gaussian coordinates.
Sixteen coordinates have cross-view correlation 0.6 and sixteen have correlation
0.2. A fixed shuffled layout spreads both groups across axes and locations.
The coordinates and shared latent variables are known for evaluation; SSL never
receives them as labels. Tests verify that the pixels retain all coordinates.

The encoder has two convolution/ReLU layers and a fully connected ReLU layer,
followed by a 32-dimensional representation. All 136,576 parameters train.
There is no projector, bottleneck below the 32-factor input, teacher, batch
normalization, or weight decay. This is a synthetic image benchmark, not a
natural-image study.

## Fixed confirmatory protocol

- Three fresh seeds: 1, 2, 3. Seed 0 is reserved for pilots.
- 12,000 updates, batch size 32, 64 directions, Adam learning rate 0.001 with
  cosine decay to 0.00001. Initializations and view streams are paired by seed.
- Primary comparison: uniform random directions vs independent-reference
  covariance directions, both with regularization weight 0.05.
- Reference directions: estimate covariance from 1,024 independent images every
  100 steps, detach eigenvectors, and sample them with replacement. Reference
  images never overlap the training stream or evaluation streams by construction.
- Controls: uniform directions with weight 0.6; equal correlations 0.6/0.6;
  swapped spatial assignment of strong/weak groups.
- Supervised accessibility reference: train the same CNN to recover view
  coordinates for 3,000 updates. This uses labels and is not an SSL competitor.
- Warm starts: continue each supervised encoder for 12,000 SSL updates with
  either random or reference directions. Both branches receive matching fresh
  view streams, distinct from pretraining streams.

## Evaluation

Fixed final checkpoints, independent of downstream labels. Use independent
training/validation/test sets of 2,048/1,024/4,096 objects for probes, with nested
512- and 2,048-object fitting subsets. The validation labels are additional to
the fitting-label counts. Measure per-factor and group MSE for both shared
latents and observed view coordinates; zero predictions have expected MSE 1.
For shared latents, observing exact view coordinates gives Bayes MSE 0.4/0.8
(0.4/0.4 in the equal-correlation control).

Use validation-selected ridge with raw global scaling, coordinate standardization,
and train-only empirical whitening. Also run a validation-selected nonlinear
MLP probe on whitened features to test whether linear decodability is the issue.
No preprocessing uses validation/test data. Report population-factor reference
floors separately from finite-probe errors.

Evaluate covariance on 4,096 independent images and the per-view SIGReg objective
on 128 fresh batches with 256 fresh directions per batch. Compare objectives
using common regularization weight 0.05. Covariance rank does not establish
factor retention for nonlinear encoders. Finite probes cannot certify absence
of all recoverable information.

Keep every configuration, source hash/snapshot, initial/final checkpoint, feature
array, metric, and elapsed runtime. Report seed means and paired differences;
three seeds provide limited precision. Follow-ups must be labeled exploratory
and preserved separately, rather than replacing the planned results.
