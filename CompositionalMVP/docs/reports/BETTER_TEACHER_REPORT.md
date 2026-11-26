# Verified denoising teachers and the unchanged encoder experiment

**All six new teachers passed the information-retention and augmentation-noise
checks before any student was trained. The original same-snapshot objective
was then rerun with all four reconstruction rules. No next-step prediction or
forecasting evaluation was used.**

There is a limited positive result: with five quantities under the simpler
observation map, cross-products improved individual-variable recovery across
all three paired seeds. The effect did not consistently extend to nonlinear
observations or to individual quantities on student-held-out combinations.
Good teacher reconstruction still does not guarantee meaningful primitives.

## What changed, and what stayed fixed

The teacher is now an independently trained denoising autoencoder: it learns to
restore clean observed measurements from corrupted views. Its eight internal
features, not its restored observations or the true factors, become the student
targets. No cross-product algebra is prescribed to the teacher. It sees no
factor labels during optimization or checkpoint selection.

The teacher encoder and reconstruction network each have two 96-unit hidden
layers. Training uses reconstruction, agreement between normalized features
across views, and a small covariance penalty against duplicate channels.
Each teacher receives 8,000 updates on 32,768 independent pretraining snapshots.
All six predeclared teachers (two observation maps, seeds 0/1/2) were retained.

Teacher pretraining covers the full factor range, including combinations held
out from the student. Pretraining examples are separate from student examples.
**The held-out-combination result therefore tests student transfer from a
pretrained teacher; those combinations are not unseen by the entire pipeline.**

Student training is imported directly from the prior static implementation:

- The same three-factor observations, splits, examples, and augmentations.
- The same 32-unit student backbone, three/five-quantity budgets, shared
  reference normalization, consistency weight, and 4,000 updates.
- The same four rules: sums only; cross-products; products plus squares; and
  a small neural reconstruction rule.
- The same teacher/data/backbone initialization/minibatches within each paired
  comparison. Cross-product and full-quadratic models start with identical
  predictions, with square weights initialized to zero.
- The same symmetric reconstruction of the teacher's OTHER VIEW OF THE SAME
  SNAPSHOT. Factor labels enter evaluation only.

The [fixed specification](../../BETTER_TEACHER_PLAN.md) records the teacher, gates,
coverage, and unchanged student protocol. The runner is
[better_teacher.py](../../better_teacher.py), which calls
[`static_encoder.fit_student`](../../static_encoder.py) unchanged.

## Teacher checks: all passed

Before student training, each teacher was graded on 4,096 broad-range validation
examples and a separate 2,048-example corner-validation set. The broad-range
set also selected checkpoints through the unlabeled training criterion; these
are validation scores, not a claim of untouched final-test performance. The
corner set was not used for checkpoint selection. Student test examples were
not used for these gates.

To verify factor retention, the teacher's learned reconstruction network
restores the measured channels FROM ITS LATENT FEATURES ONLY. The known
simulator observation inverse then converts that reconstruction back to the
true factors for grading. There is no raw-input bypass and no factor-label
training. This checks that information is retained, not that the teacher's
individual coordinates already equal the factors.

| Teacher | Factor retention, validation | Factor retention, corner | Balanced view disagreement, validation | Balanced view disagreement, corner |
|---|---:|---:|---:|---:|
| Linear 0 | 0.999924 | 0.999660 | 0.000137 | 0.000171 |
| Linear 1 | 0.999922 | 0.999719 | 0.000189 | 0.000327 |
| Linear 2 | 0.999908 | 0.999812 | 0.000165 | 0.000254 |
| Nonlinear 0 | 0.999834 | 0.999517 | 0.000223 | 0.000251 |
| Nonlinear 1 | 0.999845 | 0.999406 | 0.000183 | 0.000222 |
| Nonlinear 2 | 0.999840 | 0.999582 | 0.000180 | 0.000186 |

Factor retention is mean R² over three factors; every individual factor also
passed the minimum-0.95 requirement. The lowest individual corner score was
0.99876. Observation reconstruction errors were 0.000047–0.000165, well below
the 0.01 gate. Nuisance-only disagreement was 0.0000016–0.0000126, below 0.005.
Actual balanced target disagreement was below the 0.01 gate for every teacher
on both sets. No failed attempt or seed was excluded; the first fixed recipe
passed all six teachers.

Teacher target covariance condition numbers are now 4.36–12.60. Unlike the
previous teachers, target balancing does not substantially amplify weak noisy
directions. Supplementary checks on actual student ID/held-out examples found
maximum single-coordinate disagreement 0.000513 and maximum noise-direction
second moment 0.001713. Passing these checks means small average contamination,
not exact invariance to every corruption.

Independent nonlinear probes trained only on the student's training support
also improved: teacher factor scores are 0.998–1.000 on ordinary test examples
and 0.913–0.953 on student-held-out combinations. These post-freezing probes
did not select teacher checkpoints or seeds.

## Student results

There were 48 fits: two observation maps, two quantity budgets, four rules,
three paired seeds. Teacher fitting took about 150 seconds; student fits about
200 seconds on CPU, excluding teacher probes, setup, and supplementary analysis.

The following numbers grade CURRENT-factor recovery from individual learned
quantities on ordinary independent examples. Higher is better; one is perfect.
Assignments and probe coefficients are fitted on training examples only.
Numbers are means over all three seeds.

| Observations | Quantities | Sums only | Cross-products | Products plus squares | Neural rule |
|---|---:|---:|---:|---:|---:|
| Linear | 3 | 0.592 | 0.580 | 0.476 | **0.710** |
| Linear | 5 | 0.628 | **0.806** | 0.694 | 0.632 |
| Nonlinear | 3 | 0.263 | **0.470** | 0.295 | 0.352 |
| Nonlinear | 5 | 0.435 | 0.504 | 0.505 | **0.632** |

The clearest positive case is five quantities with linear observations:
cross-products score 0.787/0.847/0.785 across seeds, above both squares and the
neural rule in each paired run. Reconstruction is good for all three rules:
errors 0.003/0.002/0.001 for cross/squares/neural. This is a useful representation
signal at similarly small absolute reconstruction error.

The nonlinear three-quantity result has a reconstruction trade-off:
cross-products score higher on individual-factor recovery but reconstruct the
teacher less accurately (0.308 versus 0.209 for squares and 0.075 for the neural
rule). That comparison does not isolate a pure recovery benefit at matched fit.

The full quadratic and neural models often reconstruct better. This is expected
from their extra expressiveness, and does not alone settle which learned
representation is preferable. Parameter counts and convergence histories are
retained; the neural rule has more parameters, as in the previous static run.

## Unseen combinations remain difficult

For cross-products, individual-factor scores on student-held-out combinations
were -1.005 (linear, three quantities), 0.035 (linear, five), -1.644 (nonlinear,
three), and -2.754 (nonlinear, five). A negative score is worse than predicting
the test-set mean. The five-quantity linear mean is small and seed-sensitive:
0.439, -0.663, and 0.329.

This does not mean all information was discarded. In the five-quantity linear
case, a linear readout of the composed representation recovers factors at 0.948
on the held-out region. The composed representation's factor-product score is
0.463 (versus 0.218 for squares and -0.733 for the neural rule). Thus the full
representation can support useful transfer while its individual primitives do
not consistently correspond to stable factors. These are different outcomes.

Nonlinear-observation transfer is substantially weaker even with the verified
teachers. The strongest teacher has not resolved the student's representation
and generalization problem under this fixed small encoder and update budget.
This is evidence about this implementation, not a universal impossibility result.

## Additional audits and limitations

The scale fix is unchanged. All selected checkpoints passed zero-mean/unit
reference-variance checks and applicable finite-sample affine feature-rank
floors. Whole-training covariance audits found a minimum eigenvalue of 0.0188,
maximum absolute coordinate correlation 0.792, and maximum absolute readout
parameter 2.89. No extreme shrinking/large-weight instance was apparent.

Nonlinear redundancy remains substantial: for example, the five-quantity linear
cross-product model's mean quadratic redundancy score is 0.954. There are only
three underlying factors, so five normalized, nonconstant quantities need not
be five distinct factors. Extra quantities and their products can represent
self-effects indirectly. Neither standardization nor excluding explicit squares
eliminates this loophole.

A supplementary POST-RUN analysis applied the SAME cross-product feature probe
to every encoder, rather than probing only raw quantities or the composed output.
The probe was fit on training examples only. It did not establish robust product
transfer either: in the five-quantity linear case, its mean held-out scores were
-0.885/-0.105/-0.324/0.279 for sums/cross/squares/neural. These results are an
additional diagnostic, not a retrospectively chosen primary success criterion.

Teacher product-readout baselines are included in the audit. Linear-observation
teachers score 0.104–0.465 on the held-out product; nonlinear-observation teachers
retain the factors but do not expose this product to a linearly fitted readout
that extrapolates well from the student's training support. Retention, linear
accessibility, and compositional reuse are not interchangeable.

## Verification and saved evidence

An independent read-only implementation review found no default blocker and
verified: no teacher raw-input bypass; evaluation-only factor inverse; noise
checks on actual whitened targets; frozen caches; unchanged student fitting;
and all-six gate enforcement. It did not independently run the numerical checks.

The post-run audit DID reproduce every teacher target from saved weights and
same-snapshot inputs, recheck all six gates, and verify all 48 student checkpoints,
paired initialization, teacher hashes, reference variance, rank floors, and
source snapshots. The five stronger-teacher tests and seven original-static
tests pass. The student stage could not start with a failed or missing teacher.

- [Teacher verification and quality](../evidence/better_teacher_20261102/teachers.json)
- [Complete numerical table and variability](../evidence/better_teacher_20261102/TABLE.md)
- [Reconstruction/recovery figure](../evidence/better_teacher_20261102/comparison.png)
- [All student metrics and histories](../evidence/better_teacher_20261102/students.json)
- [Audit and teacher product baselines](../evidence/better_teacher_20261102/audit.json)
- [Per-coordinate noise diagnostics](../evidence/better_teacher_20261102/target_noise_diagnostics.json)
- [Supplementary common-composition probe](../evidence/better_teacher_20261102/common_composition_probe.json)
- [Configuration and source hashes](../evidence/better_teacher_20261102/config.json)

Reproduce from the repository root with a fresh output directory:

```sh
.venv/bin/python CompositionalMVP/better_teacher.py \
  --output CompositionalMVP/results/my_better_teacher_run
.venv/bin/python CompositionalMVP/summarize_static.py \
  CompositionalMVP/results/my_better_teacher_run
.venv/bin/python CompositionalMVP/audit_better_teacher.py \
  CompositionalMVP/results/my_better_teacher_run
.venv/bin/python CompositionalMVP/probe_static_compositions.py \
  CompositionalMVP/results/my_better_teacher_run
```

The recorded run used `--phase prepare`, then `--phase students` after every
gate passed. The preparation and student phases are source-hash pinned, and
existing results cannot be overwritten. The supplementary probe has its own
recorded source hash and does not alter the training implementation.
