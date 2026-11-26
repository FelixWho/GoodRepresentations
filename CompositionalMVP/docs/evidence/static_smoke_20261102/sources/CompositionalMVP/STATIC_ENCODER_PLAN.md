# Original encoder experiment: fixed specification

This run implements the original SAME-EXAMPLE encoder objective. No temporal
transition, future state, next-step target, or forecasting evaluation is used.
It is separate from the earlier forecasting runs.

## Objective and scale

A separately trained, frozen LeJEPA-style teacher describes another augmented
view of the SAME snapshot. A trainable student produces K continuous primitives.
We normalize each primitive using the mean and standard deviation of a fixed
training-only reference set (512 examples, both views). Statistics are shared
across views, differentiable during training, and have no learnable gain.
The exact normalization has NO additive epsilon. A raw standard deviation below
1e-8 is an explicit error, not silently replaced by epsilon. Final reference
statistics are frozen for evaluation. This fixes scale on the reference set;
variance on the whole training set and on tests is separately reported.

The objective is the symmetric mean squared error to the teacher's other-view
embedding plus 0.1 times the mean squared difference between normalized
primitives across views. Both losses use the same normalized primitives.
The teacher's features are centered/whitened using training views only. This
balances the target and permits the affine rank-floor diagnostic. There is no
discrete code, information-bottleneck claim, sparsity penalty, or temporal loss.

## Four reconstruction rules

1. Weighted sums of primitives plus an intercept.
2. Weighted sums of primitives and products of DISTINCT primitives.
3. The same, with individual primitive squares also available.
4. A small two-layer neural readout (32 hidden units).

All four train the student encoder. They share the same teacher, examples,
reference views, encoder architecture/initial weights, minibatch sequence,
optimizer, and step budget within each paired comparison. The full quadratic
readout starts with the same cross/linear weights and zero square weights.
Parameter counts differ and are reported. A full quadratic model contains the
cross model, so poor training fit can reflect optimization; conclusions must
also examine reconstruction quality, not simply rank all encoders by one score.

## Data and teacher

Three independent continuous hidden factors are sampled from [-1,1]. Training,
validation, and ordinary testing exclude the joint region with factor 1 > 0
and factor 2 > 0; that region is reserved for unseen-combination testing. Each
split contains independent examples: 4,096 train and 1,024 each for validation,
ordinary test, and held-out combinations.

Two maps present the same underlying examples differently:

- A random linear embedding into 12 measurement channels.
- A random rotation of the three factor coordinates and nine fixed random
  sine features. The map is nonlinear but retains all factor information.

There is no hand-designed cross-product teacher in the main comparison.
Views add small measurement noise (0.01 normalized units) and resample two
nuisance channels independently, preserving the same snapshot's factors.
Factor labels are never inputs to teacher/student training or their checkpoint
selection. They are used for evaluation probes only.

The teacher is a 64-64-unit tanh MLP with eight outputs, trained for 3,000 steps
with paired-view alignment and the existing empirical SIGReg implementation.
Batch size is 256, 16 random slices per update, lambda 0.05, learning rate 0.002.
Teacher checkpoints use a fixed unlabeled validation alignment/SIGReg score.
All three predeclared seeds (0,1,2) are retained for both maps. Label-based
teacher-quality checks occur after freezing; they do not select teacher seeds.
Numerically singular whitening aborts the run instead of silently dropping
features or selecting a different teacher.

Students use a 32-unit tanh backbone, a linear primitive layer, and the fixed
normalization above. Budgets K=3 and K=5 are both tested against the eight-output
teacher. Each fit has 4,000 Adam updates at learning rate 0.002, batch size 256.
Checkpoints use the complete unlabeled validation objective, not factor recovery
or held-out-combination performance. Total: six teachers and 48 student fits.

## Checks required before the main student runs

- Same-example paired views; no temporal target construction or simulation.
- Teacher parameters stay frozen, while student gradients reach the encoder.
- Shared reference normalization has zero mean/unit variance and rejects a
  constant coordinate. Shrinking all raw outputs leaves both normalized
  reconstruction and consistency unchanged. Extreme shrinkage is rejected.
- A known square-free polynomial target is exactly reconstructible by the
  intended features, and the affine rank floor is recovered. This is an
  implementation check, not the main empirical teacher.
- Pairing of encoder initializations and full-quadratic nested initialization.
- Reference/calibration/probe fitting use training examples only.

## Evaluation and interpretation

Report teacher reconstruction, current-factor recovery from individual
primitives, information accessible from all primitives together, and linear
factor recovery from the composed representation. Fit probe coefficients and
coordinate assignments once on training examples and hold them fixed on tests.
Report a nonlinear teacher probe after freezing to assess whether the teacher
retained the information the student is asked to recover.

Evaluate a held-out factor-product readout on unseen combinations as a concrete
reuse diagnostic. Measure nonlinear redundancy between primitives; this is a
warning signal, not a complete redundancy/causality test. Include all seeds,
raw/normalized primitive variances, parameter counts, convergence histories,
teacher view consistency, target whitening condition, and an interaction
ablation. Good reconstruction alone is NOT a success criterion.

A result worth pursuing would improve current-variable recovery and transfer
across maps/seeds without merely accepting a large reconstruction loss. No
general identifiability or causal-discovery guarantee is claimed. Square-free
products can still exploit redundant encodings of one underlying factor.
