# Original encoder objective: completed static comparison

**This run uses two views of the same snapshot. There are no temporal targets
or forecasting evaluations.** The student encoder and its reconstruction rule
are trained to match a separately learned, frozen teacher.

The result is not a clear endorsement of the cross-product restriction.
Cross-products improved reconstruction over sums alone, but did not reliably
recover the original quantities better than the other rules. Transfer to unseen
factor combinations was generally weak. Teacher limitations also make parts
of the comparison inconclusive.

## What was run

- Two observation maps of the same three-factor snapshot dataset: one linear,
  one nonlinear. Neither main teacher was constructed from cross-products.
- Six independently learned LeJEPA-style teachers: three predeclared seeds for
  each map. All teachers were retained and frozen before student training.
- Four student reconstruction rules: sums only, sums/cross-products, those
  features plus individual squares, and a small neural reconstruction network.
- Three or five student quantities, against eight balanced teacher outputs.
- The same teacher, data, encoder initial weights, reference normalization,
  minibatches, and optimizer budget within each paired comparison.
- **48 student fits**, each with 4,000 updates; six teachers with 3,000 updates.
  Recorded fitting time was about 227 seconds, excluding evaluation-probe
  training, setup, audit, and plotting.

The [fixed specification](../../STATIC_ENCODER_PLAN.md) records the complete setup.
The main implementation is [static_encoder.py](../../static_encoder.py).

## The scaling fix was applied to both losses

The encoder's raw quantities are centered and divided by their standard
deviation on a fixed, training-only reference set containing both views of
512 snapshots. The SAME statistics normalize both views, both for teacher
reconstruction and for the consistency penalty. Gradients pass through the
normalization statistics during training. There is no learned gain and no
epsilon that could permit small outputs to evade normalization. A nearly
constant quantity is rejected explicitly. The final reference statistics are
frozen for evaluation.

Checks confirmed that multiplying raw quantities by 0.01, 0.0001, or 0.000001
does not reduce either normalized loss. On all 48 selected checkpoints, the
largest reference-variance discrepancy from one was 1.2e-7. On all training
examples rather than just the reference, individual variances ranged from
0.886 to 1.162. Thus exact unit variance is enforced on the reference set;
it is an empirical estimate on the rest of the distribution.

This closes the specified coordinatewise shrinking attack, not every possible
coding trick. A separate analytic control demonstrates that nearly duplicate
unit-variance coordinates can hide a quantity in a small difference recovered
by large weights. We therefore audited correlations, covariance eigenvalues,
and reconstruction-weight norms. In the fitted models, the smallest normalized
training covariance eigenvalue was 0.0196, the largest absolute pairwise
correlation was 0.885, and the largest reconstruction parameter magnitude was
2.89. Those numbers do not suggest an extreme version of that attack in these
fits; they are not a guarantee that the coordinates are nonredundant.

## What the encoder comparison found

The following scores assess how well individual learned quantities explain
the original CURRENT factors on independent examples. Higher is better;
one is perfect, zero matches the test-set mean, and negative is possible.
Assignments and readout coefficients are fitted on training examples only.
Numbers are means of all three paired seeds.

| Observations | Learned quantities | Sums only | Cross-products | Products plus squares | Neural rule |
|---|---:|---:|---:|---:|---:|
| Linear | 3 | **0.684** | 0.518 | 0.412 | 0.577 |
| Linear | 5 | 0.612 | 0.689 | **0.740** | 0.726 |
| Nonlinear | 3 | 0.160 | 0.228 | **0.339** | 0.332 |
| Nonlinear | 5 | 0.223 | **0.492** | 0.399 | 0.403 |

There is one favorable ordinary-test case for the restriction: five quantities
under nonlinear observations. However, the cross-product model reconstructs
the teacher less accurately there (error 0.074 versus 0.043 for squares and
0.031 for the neural rule). Its higher factor score could reflect a
reconstruction/representation trade-off; it is not an isolated demonstration
that excluding squares recovers the right variables.

A more closely matched reconstruction comparison is the five-quantity linear
case. Cross-products, squares, and the neural rule all have reconstruction
error about 0.483–0.484. Cross-products do not have the highest current-factor
score in that case.

## Unseen combinations and reuse

For cross-products, the mean single-quantity recovery scores on the held-out
joint factor combination were:

| Observations | Learned quantities | Held-out factor recovery |
|---|---:|---:|
| Linear | 3 | -1.472 |
| Linear | 5 | 0.112 |
| Nonlinear | 3 | -2.667 |
| Nonlinear | 5 | -2.462 |

The positive linear five-quantity result is small and does not establish robust
recovery. The diagnostic asking a fixed linear readout of the composed
representation to predict the product of two true factors also failed on
held-out combinations for all four rules. The corresponding teacher product
readouts failed too, with held-out scores from -3.58 to -13.59. This limits what
can be inferred about the student: the fixed teacher does not itself make this
particular unseen product accessible to the same readout class.

Scores for the composed representation, multivariate factor probes, nonlinear
redundancy, and interaction ablations are in the full table/JSON. Available
factor information, a single meaningful coordinate per factor, and a useful
composed representation are kept separate. A good nonlinear probe is not
counted as proof of disentanglement or compositionality.

## Teacher quality matters

All teacher labels/probes below are evaluated AFTER freezing. They do not
select teacher checkpoints, teachers, or seeds.

- Under linear observations, nonlinear probes recover factors well on ordinary
  examples (mean score 0.993) and reasonably on held-out combinations (0.807).
  However, after balancing the teacher outputs, view disagreement is high:
  0.92–1.04 mean squared units. Whitening amplifies weak/noisy directions in
  teacher covariances with condition numbers about 4,300–8,000. Therefore,
  high reconstruction error partly reflects target information that changes
  independently across views.
- Under nonlinear observations, ordinary-test teacher probes score 0.965–0.988,
  but held-out probes score -2.081, 0.566, and -0.294. The teacher outputs are
  stable across views (disagreement 0.0018–0.0029), yet the probes often fail
  to generalize. This does not prove the teacher lost all factor information;
  it does mean held-out student results lack a consistently strong teacher
  baseline.

These are disclosed limitations of this pilot, not reasons to discard seeds or
declare the original idea impossible. The run faithfully tests the approved
objective under these settings; it does not establish a universal negative.

## Verification and independent review

Before the main student run, an independent review of the implementation found
no blocker and confirmed the same-example targets, frozen cached teachers,
absence of factor/test leakage, differentiable shared normalization, and
paired controls. The reviewer recommended the covariance/weight audit and
teacher product-readout baseline, both included in post-run analysis.

Seven static-objective tests pass: scale invariance, constant-output rejection,
gradient flow into the student with a frozen teacher, the exact symmetric loss,
paired/nested initialization, a known-polynomial implementation control and
affine rank floor, and snapshot split/measurement pairing.

The post-run audit reloaded all six teachers and reproduced every cached target
from its paired snapshot view (maximum difference <1e-8). It verified all 48
student checkpoints, encoder initialization pairing, teacher hashes, reference
variances, applicable finite-sample feature-rank error floors, and pinned source
hashes. No temporal simulator is imported by this experiment.

The small neural reconstruction rule has more parameters. For three quantities,
the total student counts are 611/635/659/971 for sums/cross/squares/neural; for
five quantities they are 693/773/813/1,101. This is a paired encoder comparison,
not an exactly parameter-matched decoder comparison. Histories and the
reconstruction-versus-recovery figure allow the trade-off to be inspected.

## Saved results and reproduction

- [Numerical table with variability](../evidence/static_encoder_20261102/TABLE.md)
- [Reconstruction versus recovered quantities](../evidence/static_encoder_20261102/comparison.png)
- [Per-fit CSV](../evidence/static_encoder_20261102/metrics.csv)
- [All student metrics and training curves](../evidence/static_encoder_20261102/students.json)
- [Teacher quality and training curves](../evidence/static_encoder_20261102/teachers.json)
- [Scale/coding, checkpoint, and target audit](../evidence/static_encoder_20261102/audit.json)
- [Configuration and source hashes](../evidence/static_encoder_20261102/config.json)

From the repository root, using a fresh output directory:

```sh
.venv/bin/python CompositionalMVP/static_encoder.py \
  --output CompositionalMVP/results/my_static_encoder_run
.venv/bin/python CompositionalMVP/summarize_static.py \
  CompositionalMVP/results/my_static_encoder_run
.venv/bin/python CompositionalMVP/audit_static.py \
  CompositionalMVP/results/my_static_encoder_run
```

The recorded run used the same defaults in two phases: `--phase prepare`, then
`--phase students`. The student phase checks that the data, settings, and pinned
source match preparation and refuses to overwrite results.
