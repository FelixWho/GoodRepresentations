# Frozen JEPA interaction heads: twenty-seed results

**Full-covariance grouping improves prediction over random grouping while
preserving coverage within the prespecified tolerance. Its advantage over
sorted grouping remains unresolved.** The main hypothesis is therefore only
partially supported; these results do not justify replacing the simpler sorted
baseline on this benchmark.

All 20 saved JEPA encoders and label-free recovered bases stayed fixed. Nine
methods shared fresh fitting, selection and test samples, all four coordinates,
and the same six product targets. Every compressed head had three extra
dimensions. The [protocol](../protocols/INTERACTION_PROTOCOL.md) was unchanged after the
three-seed smoke test. Slurm array **4660932** completed all 20 tasks successfully.

## Held-out comparison

EV is explained variance, higher better; product MSE is lower better. **H→H**
is the primary dense affine cross-view predictor. **R→H** additionally reads the
retained primitive base, with `R=[U,H]`. **R→six** predicts the same six products
for every method. Accessibility uses a separate same-view affine readout from R.
Product targets are standardized using fitting data only. Entries average seeds;
worst error and P90 are computed within each seed before averaging.

| Method | H→H EV | R→H EV | R→six EV | Mean product MSE | Worst MSE | P90 |
|---|---:|---:|---:|---:|---:|---:|
| Base only | — | — | 0.0013 | 0.9990 | 1.0169 | 1.0127 |
| Full expansion, six extra features | 0.0998 | 0.1007 | 0.1008 | <1e−12 | <1e−12 | <1e−12 |
| Top-three products | 0.1814 | 0.1819 | 0.0929 | 0.4979 | 1.0064 | 1.0024 |
| Random products | 0.0957 | 0.0964 | 0.0501 | 0.4983 | 1.0082 | 1.0022 |
| Random projection | 0.0930 | 0.0938 | 0.0552 | 0.4951 | 0.8434 | 0.7620 |
| Random balanced grouping | 0.0799 | 0.0804 | 0.0516 | 0.4988 | 0.5122 | 0.5122 |
| Sorted balanced grouping | 0.0934 | 0.0942 | 0.0514 | 0.4983 | 0.5104 | 0.5104 |
| Full-covariance grouping | **0.0973** | **0.0980** | **0.0547** | **0.4955** | **0.5091** | **0.5091** |
| Coverage-constrained full covariance | 0.0966 | 0.0973 | 0.0540 | 0.4955 | 0.5085 | 0.5085 |

Top-three obtains high prediction by leaving some products essentially
inaccessible. Full expansion is a larger-capacity reference, not a fair
three-dimensional competitor. H→H and R→H have method-specific target subspaces;
R→six supplies the common-target comparison.

![Prediction versus coverage](../../results/interactions_4660932/report/prediction_coverage.png)

## Paired uncertainty and coverage

Independent encoder/data seeds are the statistical units. These are the primary
H→H differences; positive favors the first method.

| Comparison | EV difference | Paired 95% CI | Two-comparison adjusted 97.5% CI |
|---|---:|---:|---:|
| Full covariance − sorted | +0.00392 | [−0.00094, +0.00878] | [−0.00173, +0.00957] |
| Full covariance − random balanced | +0.01743 | [+0.01138, +0.02348] | [+0.01039, +0.02446] |
| Coverage-constrained − sorted | +0.00325 | [−0.00153, +0.00804] | Diagnostic comparison |

Full covariance selects a different partition from sorting in 12/20 seeds:
nine prediction improvements, three decreases and eight identical selections.
Effects vary substantially; seed 111 contributes a +0.04522 difference and is
retained. The coverage-constrained selector differs from sorting in 8/20 seeds.

Coverage was not assumed from equal coefficients. For full covariance minus
sorted, mean-error difference is −0.00285 (95% CI [−0.00770, +0.00201]); worst-error
difference is −0.00127 [−0.00750, +0.00496]. Simultaneous one-sided 95% upper
bounds on the **six mean product-error differences** are all below **0.00934**,
within the prespecified 0.02 noninferiority margin. Against random balanced
grouping the largest such bound is **0.01448**. The coverage-constrained method's
largest bound against sorted is **0.00790**. These protect average per-product
coverage across seeds within a tolerance; they do not prove exact equality or
guarantee every seed's coverage.

The companion R→six endpoint favors full covariance over sorted by +0.00331
(95% CI [+0.00057, +0.00606]). This exploratory common-target result is distinct
from the unresolved primary H→H comparison and must not replace it.

All six product errors, their intervals and raw per-seed values are in
[product_errors.csv](../../results/interactions_4660932/report/product_errors.csv),
[per_seed.csv](../../results/interactions_4660932/report/per_seed.csv), and
[tables.json](../../results/interactions_4660932/report/tables.json). Coordinate indices
refer to each seed's saved recovery frame, not label-aligned latent identities.
Original-unit errors are also saved in each seed's `complete.json`.

## Off-diagonal structure is measurable but usually small

Two independent covariance estimates give noise-corrected off-diagonal energy
**0.02059**, 95% CI **[0.00352, 0.03767]**. The corresponding observed squared
energy is 0.02285; estimated noise contribution is 0.00226. The mean per-seed
off-diagonal fraction of total cross-covariance energy is **3.42%**, CI
**[0.62%, 6.22%]**. Estimates were not clipped or used to select heads.

This world uses a jointly Gaussian latent paired channel. With exact recovered
factors its product cross-covariance would be diagonal; the measured departures
occur in the imperfect learned/recovered coordinates. The supplied positive toy
control instead uses a non-Gaussian paired-view mixture. The two experiments
therefore do not test identical population assumptions. Results cover 20 seeds
of one fixed renderer, not 20 different observation worlds.

## Evaluation-only latent products

Heads were saved and hashed before opening true factors. Curves use 16, 32, 64,
128 and 512 training labels plus an equally sized validation set, six common
latent-product tasks and five common noise repetitions (variance 0.1). Test
targets are noiseless; tasks and repetitions are averaged before seed inference.

At 512+512 labels, dense linear MSE is 0.9951 for base only, 0.5932 for sorted,
0.5845 for full covariance and 0.1740 for the six-feature expansion. The paired
full-covariance minus sorted difference is **−0.00874**, CI **[−0.02180, +0.00432]**.
One-coordinate MSE is 0.5981 versus 0.5952, difference −0.00291
[−0.00994, +0.00413]. Neither establishes a latent-task advantage over sorting.
Appending products does help restricted linear readers access interactions;
this is not evidence of new information, reusable computation or OOD composition.

![Latent-product learning curves](../../results/interactions_4660932/report/latent_learning_curves.png)

## Controls, cost and reproduction

The supplied bundle's six unchanged checks passed on Slurm **4660912**; all
six generated JSON results matched the supplied versions within `1e-10*(1+abs(x))`.
The earlier mixture study's 20/20 optimum selections at 2,000 pairs were
reproduced, not counted as new learned-JEPA evidence. Our exact Gaussian
quadrature test gives mean MSE **0.5** for every rank-three head and all six
errors **0.5** for balanced heads. General-covariance regression matches direct
least squares. All **29 repository tests** pass.

The three-seed smoke job **4660923** passed; its results reproduce exactly in
the final campaign. All 80 unlabeled split fingerprints are distinct, saved
checkpoint/head hashes are verified, and head covariance condition numbers range
from 1.013 to 1.776. No encoder or recovery method was retrained. Head fitting
takes **0.362 CPU seconds per seed**, including all candidate partitions. The
20 final Slurm tasks each used one CPU for three seconds; measured work inside
Python totals 29.6 seconds, excluding imports and queue time. Compression still
constructs all six products; it does not automatically save feature computation.

Runtime: Python 3.9.21, NumPy 2.0.2, SciPy 1.13.1, PyTorch 2.8.0+cu128 and
Matplotlib 3.9.4. The supplied controls pin newer NumPy/SciPy versions; their
requirements were preserved, but checks ran with this existing compatible
research environment instead. This is a disclosed reproduction deviation.

From the repository root, with the saved validation inputs present:

```bash
python -m unittest discover -s Accessibility/tests -v
sbatch Accessibility/slurm/interactions.slurm
# Replace JOB_ID with the new array ID after completion:
python Accessibility/scripts/report_interactions.py \
  --input Accessibility/results/interactions_JOB_ID
python Accessibility/scripts/export_interactions.py \
  --input Accessibility/results/interactions_4660932 \
  --output Accessibility/exports/Accessibility_interactions_20seeds.zip
```

The [configuration](../../configs/interactions.json), [head implementation](../../src/interaction_heads.py),
[runner](../../scripts/evaluate_interactions.py) and [reporter](../../scripts/report_interactions.py)
are versionable. Raw outputs, plots, checkpoints and audit archives are gitignored.
The portable archive includes all final results, fitted heads, source snapshots,
logs, supplied controls, and the 20 fixed encoder/recovery inputs needed to rerun
this experiment. The prior full validation campaign is not repackaged.
