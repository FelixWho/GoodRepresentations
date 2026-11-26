# Seven different worlds: where the proposed restriction helps

**Scope correction:** This suite extends a next-step forecasting variant, not
the original encoder objective that matched a frozen teacher's representation
of another view of the same input. Its target is whitened future sensor data.
The numerical results remain valid for the implemented variant; they do not
directly establish how the original encoder-training proposal performs.

**The broad test narrows the encouraging first result.** Allowing products
between different learned quantities, while excluding their squares, helped
uncover the physical quantities in the spring and pendulum worlds when the
measurements were deliberately favorable. With more general nonlinear
measurements, that advantage mostly disappeared.

There were **126 fits**, covering seven worlds, two measurement types, three
decoder types, and three repetitions. Recorded fitting time was about **7.7
minutes on CPU**. Every model had five learned quantities, even though the
worlds have three or four true quantities. The target was a frozen whitening
of the next sensor reading; no pretrained JEPA or image encoder was used.

## The sample of worlds

| World | What changes | Recovery result with favorable measurements | With general nonlinear measurements |
|---|---|---|---|
| Linear rotation | Three quantities rotate/decay | No clear advantage | No advantage |
| Coupled springs | Two moving masses pull on each other | Strongest positive signal | No advantage |
| Three-species food chain | Populations affect one another | No clear overall advantage | Modest signal; weak recovery on unseen combinations |
| Cubic springs | Restoring force also depends nonlinearly on each displacement | Strong positive signal | No advantage |
| Coupled pendulums | Swinging angles and velocities interact | Positive signal | No clear advantage |
| Elastic collisions | Two particles collide with each other and box walls | Mixed | No clear advantage |
| Lorenz dynamics | Three coupled, chaotic quantities | Mixed | No advantage |

These are descriptive pilot judgments about recovery of the chosen hidden
quantities, not significance tests or forecasts of performance on natural data.
The seven cases represent different mechanism families; they are not an
exhaustive or random sample of all possible worlds.

## What “favorable” means

Both measurement types retain all the state information, and both scramble it
with a random rotation before the learner sees it.

- **Favorable measurements:** expose state quantities and products between
  different quantities. This deliberately matches the proposed operations.
- **General nonlinear measurements:** expose state quantities and a fixed set
  of random sine features before scrambling them. They are not restricted to
  products. These are still synthetic sensors, not natural images.

The same initial states are used for both observation types within a repetition.
Each repetition changes the sensor, sampled data, and training seed. The large
change in behavior therefore cannot be attributed simply to choosing a different
physical world. It points to sensitivity to the observation/target family.

## The clearest positive cases

Recovery is measured by fitting one learned coordinate to each true **future**
quantity using a linear readout. The assignment and coefficients are fixed using
training data, then evaluated on independent data. A score of one is perfect;
zero is equivalent to predicting the test-set mean; negative means worse than
that constant prediction. Values below are means of three repetitions.

| Favorable measurements | Different-variable products | Products plus squares | Small neural decoder |
|---|---:|---:|---:|
| Coupled springs: ordinary test recovery | **0.940** | 0.660 | 0.613 |
| Coupled springs: unseen-combination recovery | **0.840** | 0.199 | -1.129 |
| Cubic springs: ordinary test recovery | **0.942** | 0.709 | 0.606 |
| Cubic springs: unseen-combination recovery | **0.844** | 0.261 | -0.733 |
| Pendulums: ordinary test recovery | **0.823** | 0.638 | 0.658 |
| Pendulums: unseen-combination recovery | **0.353** | -0.404 | -0.352 |

For these three worlds, the ordinary-test recovery mean exceeds both controls
by more than the plan's descriptive 0.02 threshold. The constrained model also
has higher ordinary-test recovery than both controls in each paired repetition
for these worlds. This is a repeatable signal within this small experiment.

Under general nonlinear measurements, their ordinary-test recovery scores fall
to 0.440, 0.436, and 0.488 respectively. Across all seven worlds, mean ordinary-test
recovery changes as follows:

| Measurements | Different-variable products | Products plus squares | Neural decoder |
|---|---:|---:|---:|
| Favorable | **0.789** | 0.690 | 0.640 |
| General nonlinear | 0.497 | 0.521 | **0.534** |

The food-chain case is a small exception under general measurements: its
constrained recovery is 0.605 versus 0.564 and 0.535, and unseen-combination
recovery is 0.125 versus -0.698 and -0.795. The absolute unseen-combination score
is still weak. For the other general-measurement worlds, unseen-combination
recovery is negative for the constrained model. Improved average ranking is not
the same as successfully recovering usable coordinates.

## Predicting well and discovering variables remain different outcomes

The restriction does not consistently improve future prediction relative to
allowing squares. For example, on favorable Lorenz measurements, unseen-case
prediction errors are 0.191 for different-variable products and 0.188 when
squares are allowed. On favorable collisions they are 0.260 and 0.226.

Cubic springs are the clearest joint positive case: unseen-combination
prediction error is 0.021 for the restriction, 0.035 when squares are allowed,
and 0.336 for the neural decoder. For general nonlinear measurements of the
same world, the errors are 0.433, 0.390, and 0.404, so the advantage reverses.

Full-sensor persistence and direct linear regression controls are included in
the complete table. They sometimes outperform the compressed models. Error is
normalized by target magnitude separately on each split; it is not error in
physical units, and ID/OOD numerical values use different denominators.

All models were also evaluated by feeding predictions back for 20 steps. These
numbers, physical-coordinate errors, and every per-seed result are retained;
the interpretation does not depend on selecting the best seed or rollout.

## What this experiment does and does not establish

This is evidence that a restricted algebra can help select useful coordinates
when the observation representation suits that algebra. It is not broad
evidence that excluding squares discovers physical mechanisms automatically.

An important architectural limitation remains: **the encoder can compute the
nonlinear time evolution before the restricted decoder sees its output**. That
is why evaluation uses future quantities. The success on cubic springs does
not show that cross-products implement cubic forces; those forces can be
handled inside the flexible encoder. A mechanism-discovery claim would need
to constrain and inspect the actual transition between current and future
variables separately.

Additional limitations:

- Five is a fixed capacity budget, not an inferred number of variables. Extra
  coordinates can encode redundant functions, as the earlier one-factor
  shortcut already demonstrates.
- The worlds use independently reset starting states, not natural time-series
  datasets. No causal interventions are supplied or evaluated.
- Known physical coordinates need not be the unique valid basis for a linear
  or symmetric system. A low coordinate-recovery score is not proof of lost
  state information; multivariate probe scores are also saved.
- The encoder is shared in form and width across decoder comparisons. The
  neural decoder approximately matches the product decoder's parameter budget;
  the full quadratic decoder has extra coefficients. This tests these small
  architectures and one training budget, not every possible neural baseline.
- There are only three paired repetitions per case. Data, sensor, and
  initialization variability are changed together, not independently crossed.
- The metric is stricter than the first pilot's separately rematched squared
  correlations. This suite also has a longer forecast interval and different
  latent budget; its numbers are not directly comparable with the earlier run.

The practical next step is to separate two questions: can the objective recover
current-state variables under varied observations, and can a restricted
transition model learn reusable relations once those variables are available?
The present result does not justify a large natural-image campaign yet.

## Protocol, checks, and saved evidence

The [fixed test plan](../history/WORLD_SUITE_PLAN.md) specifies the worlds, splits, model
budgets, and interpretation before the main run. Each fit uses 4,096 training
transitions and 4,000 optimizer steps. There are 1,024 examples each for validation,
ordinary testing, and testing a held-out joint positive-sign combination.
Input normalization, whitening, variable assignment, and linear probe fitting
all use training data only. Checkpoints use ordinary validation prediction loss.
OOD cases are not used for checkpoint selection or hyperparameter tuning.

The collision data actually contains contact events: about 19.5% of training
transitions and 12.4–14.1% of OOD transitions change velocities through a particle
or wall collision. The simulator conserves energy and respects particle/wall
boundaries in its tests. ODE integrations agree with smaller-step integration;
the linear world agrees with its exact solution.

Fourteen control tests pass. All 126 fits and their checkpoints are present;
the 42 datasets, finite evaluation metrics, and source snapshot hashes were
verified. The simulator definitions and exact parameters are in
[worlds.py](../../worlds.py); the experiment runner is [world_suite.py](../../world_suite.py).

- [Full numerical table with variability](../evidence/world_suite_20261102/TABLE.md)
- [Comparison figure](../evidence/world_suite_20261102/comparison.png)
- [Per-fit CSV](../evidence/world_suite_20261102/metrics.csv)
- [All metrics and training curves](../evidence/world_suite_20261102/results.json)
- [Configuration and source hashes](../evidence/world_suite_20261102/config.json)

To reproduce from the repository root with a fresh output directory:

```sh
.venv/bin/python CompositionalMVP/world_suite.py \
  --output CompositionalMVP/results/my_world_suite
.venv/bin/python CompositionalMVP/summarize_suite.py \
  CompositionalMVP/results/my_world_suite
```
