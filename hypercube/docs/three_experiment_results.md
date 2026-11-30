# Does hypercube regularization put one factor in each coordinate?

**Three experiments on binary and continuous factors · Five paired seeds · November 30, 2026**

**Yes, in this synthetic setting.** When a readout could use only one distinct coordinate per factor, the vertex hypercube raised binary accuracy from **88.69% to 96.25%**. Flipping a binary factor put **87.80%** of the embedding change in its assigned coordinate on average, versus **49.34%** with full SIGReg. On continuous factors, single-coordinate \(R^2\) averaged **0.970** with the vertex loss and **0.968** with either uniform-target loss, versus **0.633** with SIGReg. A probe using all coordinates achieved about **0.97** with every continuous method. The main gain was in *where the factors could be read*, with little change in how well a full linear readout could recover them.

| Experiment | What changed? | What was measured? |
|---|---|---|
| 1 · Binary recovery | Train two objectives on the same 16 binary configurations | Can a distinct coordinate's sign predict each factor on a fresh noisy view? |
| 2 · Binary flips | Freeze the ten encoders from Experiment 1. Flip one input factor at a time. | How much of the resulting change goes to a single, uniquely assigned coordinate? |
| 3 · Continuous recovery | Train four objectives on continuously sampled factors, five seeds each | Can one coordinate recover a factor's value? How does the embedding respond as that factor varies? |

Each seed is one replicate. Tables give the mean ± sample standard deviation across seeds unless specified. Factor labels and interventions were used in evaluation. Training used paired noisy views and a four-dimensional embedding, so the embedding width equaled the known number of factors.

## 1. Can each binary factor be read from one coordinate?

Four independent factors \(s_i\) take values \(-1\) or \(+1\). For each seed, the clean observation is \(x_0(s)=As+0.15B\phi(s)\), where \(\phi(s)\) contains all six distinct pairwise products. The ten columns of \([A\ B]\) are orthonormal in 32 dimensions. Two views of the same state add independent Gaussian noise with standard deviation \(0.1\) in each input dimension. Both methods use the same 32→64→4 GELU encoder, Adam at \(0.003\), batch size 128, and 600 updates. Losses are specified below.

A coordinate can represent a binary factor in either direction. On calibration examples, we tried all 24 one-to-one pairings of four coordinates with four factors. For each pairing, we chose the better sign for each coordinate and counted correct predictions. We kept the best pairing and signs fixed for testing. The full linear probe could use all four coordinates for each prediction. The quadratic probe also used the six pairwise products. Both full probes used ridge regression with penalty \(0.001\) on standardized features. Calibration and test each contained 64 independent noise draws per state, or 1,024 examples. Accuracy averages across factors and test examples. Occupancy counts distinct four-sign patterns on the test panel.

| Method | Assigned coordinate accuracy | Full linear accuracy | Quadratic accuracy | Patterns occupied out of 16 |
|---|---:|---:|---:|---:|
| Full SIGReg | 88.69% ± 7.64 pp | 100.00% ± 0.00 pp | 100.00% ± 0.00 pp | 15.4 ± 1.34 |
| Vertex + moments | 96.25% ± 5.59 pp | 98.62% ± 2.74 pp | 99.11% ± 1.81 pp | 13.6 ± 3.58 |

The vertex loss gained **7.56 percentage points** on the single-coordinate test and won four of five paired seeds. Seed 1 went the other way. Vertex reached 87.50% on that seed and occupied 8 of 16 patterns, while SIGReg reached 98.44% and occupied all 16. SIGReg achieved perfect full linear accuracy on every seed. All 16 states were seen during training. The test measures robustness to fresh noise on those states.

![Binary test accuracy. Each line joins methods trained with the same seed. Diamonds show the five-seed mean. Both panels use the same vertical scale.](../results/three_experiment_report/binary_recovery.png)

[Per-seed results and run IDs](../results/exp2_factorization/per_seed.csv) · [Training loss and diagnostics at steps 150, 300, 450 and 600](../results/exp2_factorization/checkpoints.csv) · [Sign-pattern and flip histograms](../results/exp2_factorization/distributions.csv)

## 2. Which coordinates change when one binary factor flips?

We used the same ten frozen encoders and all 16 **clean** states. For each factor \(i\) and coordinate \(j\), \(R_{ij}\) is the average absolute change in coordinate \(j\) after flipping factor \(i\) alone. Each row of \(P\) expresses those changes as shares of their total. We tried all 24 one-to-one assignments and took the one that put the largest average share on the diagonal.

\[
R_{ij}=\frac{1}{16}\sum_s |f_j(x_0(s))-f_j(x_0(s^{\oplus i}))|,\qquad
P_{ij}=\frac{R_{ij}}{\sum_k R_{ik}},\qquad
C_{\mathrm{match}}=\max_\pi\frac14\sum_i P_{i,\pi(i)}.
\]

A score of \(1\) means each flip changes only its own assigned coordinate. If every flip changes all four coordinates equally, the score is \(0.25\). This assignment comes from flip responses. Experiment 1 selected its assignment using predictive accuracy.

| Share of response in assigned coordinate | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean ± SD |
|---|---:|---:|---:|---:|---:|---:|
| Full SIGReg | 0.4155 | 0.6088 | 0.4871 | 0.4361 | 0.5195 | 0.4934 ± 0.0765 |
| Vertex + moments | 0.9532 | 0.7524 | 0.9610 | 0.7687 | 0.9549 | 0.8780 ± 0.1074 |

Vertex scored higher on all five seeds. A selective response can still be weak. For vertex seed 1, flipping factor A changed the four outputs by only **0.099** native units in total, compared with **1.96–3.25** for the other factors. All 40 rows exceeded the negligible-response cutoff of \(10^{-6}\). The raw table preserves absolute magnitudes and the original coordinate order.

![Mean share of the response for each flipped factor. For each seed and method, columns were ordered by the optimal assignment before averaging. The color scale is shared.](../results/three_experiment_report/flip_shares.png)

[All five pairs of heatmaps](../results/factor_response/factor_response.png) · [Raw 4-by-4 matrices, row totals and assignments](../results/factor_response/raw_responses.csv) · [Selectivity by seed](../results/three_experiment_report/flip_selectivity_by_seed.csv)

## 3. Does specialization survive with continuous factors?

We drew four independent factors uniformly from \([-1,1]\), using the same per-seed mixing directions, interaction coefficient and noise level as Experiment 1. We trained four new encoders per seed. Methods shared initialization, training examples, architecture and optimizer settings within a seed, with an output `tanh` for the bounded method. The single-coordinate probe fits a slope and intercept for each coordinate–factor pair on 4,096 calibration states, then chooses distinct coordinates to maximize summed calibration \(R^2\). The full probe fits an affine least-squares regression using all four coordinates. Both are scored on 4,096 independent test states using one noisy view per state. The reported \(R^2\) averages the four factor scores.

| Method | Assigned coordinate \(R^2\) | Full linear \(R^2\) | Raw alignment ↓ | Variance-scaled alignment ↓ |
|---|---:|---:|---:|---:|
| Full SIGReg | 0.6326 ± 0.1167 | 0.9707 ± 0.0006 | 0.1890 ± 0.0038 | 0.1890 ± 0.0038 |
| Vertex + moments | 0.9699 ± 0.0011 | 0.9709 ± 0.0006 | 0.1463 ± 0.0024 | 0.1463 ± 0.0024 |
| Uniform + moments | 0.9684 ± 0.0010 | 0.9705 ± 0.0005 | 0.0584 ± 0.0012 | 0.1753 ± 0.0035 |
| Bounded uniform + covariance | 0.9679 ± 0.0012 | 0.9698 ± 0.0008 | 0.0453 ± 0.0006 | 0.1359 ± 0.0018 |

**Both uniform-target methods recovered continuous factors from single coordinates almost as accurately as the vertex method.** All three beat SIGReg on that metric on each paired seed. The vertex method had the highest mean single-coordinate score. The continuous losses gave no observed recovery gain over it. The bounded method had the smallest variance-scaled alignment loss, meaning the smallest mean squared distance between two noisy views after adjusting for target scale. Raw alignment was used throughout training. Evaluation divides it by target variance, \(1\) for the baselines and \(1/3\) for uniform targets. This is equivalent to evaluating the uniform-target embeddings at \(\sqrt{3}z\).

![Continuous-factor recovery. Each line joins one seed across methods, and diamonds show the mean. The vertical axis is the fraction of test factor variance explained by the readout.](../results/three_experiment_report/continuous_recovery.png)

**Factor-response curves.** We swept each factor over 41 values while holding the others at each of 64 fixed backgrounds. The vertical axis measures absolute change from setting that factor to zero, averaged over clean inputs. The solid curve follows the factor's calibration-assigned coordinate. The dashed curve averages the other three. The figure then averages over four factors and five seeds. The coordinate-resolved curves for every individual run are also bundled. Heights use native embedding units, so compare the separation of the two curves within each method.

![Continuous factor sweeps. Under the hypercube objectives, movement concentrates in the coordinate assigned to the factor being swept.](../results/three_experiment_report/continuous_curves.png)

| Distribution diagnostic, averaged over coordinates and seeds | Full SIGReg | Vertex + moments | Uniform + moments | Bounded uniform + covariance |
|---|---:|---:|---:|---:|
| Coordinate standard deviation | 0.903 | 0.800 | 0.502 | 0.472 |
| Outputs outside \([-1,1]\) | 29.77% | 26.77% | 0.28% | 0.00% |
| Mean distance to nearer endpoint | 0.487 | 0.417 | 0.567 | 0.582 |

The uniform-target outputs were farther from the endpoints on average and still achieved strong single-coordinate recovery. This supports specialization without an explicit vertex-attraction term on this dataset. The bounded variant changes both the output parameterization and the covariance penalty, so the experiment cannot isolate which change explains its alignment result. Marginal uniform matching and covariance penalties also do not establish joint independence.

[Per-seed recovery and alignment](../results/continuous-13edf5e/per_seed.csv) · [Summary with sample SDs](../results/continuous-13edf5e/summary.csv) · [Distribution diagnostics by seed](../results/three_experiment_report/continuous_diagnostics_by_seed.csv) · [Data behind the averaged curves](../results/three_experiment_report/continuous_matched_curves.csv) · [Example of the original four-coordinate curves](../results/continuous-13edf5e/bounded_uniform_cov/seed-0/response_curves.png)

## Training losses as implemented

Let \(z_n^{(1)},z_n^{(2)}\) be the embeddings of the two noisy views of state \(n\). Write \(Z^{(v)}\) for a batch of one view, \(N=128\) and \(d=4\). Every training run minimized

\[
L=\frac1N\sum_{n=1}^{N}\|z_n^{(1)}-z_n^{(2)}\|_2^2
+\frac12\big[\mathcal R(Z^{(1)})+\mathcal R(Z^{(2)})\big].
\]

For a batch \(Z\), let \(\mu=N^{-1}\sum_n z_n\) and \(C=N^{-1}\sum_n(z_n-\mu)(z_n-\mu)^\top\). Define \(M_v=\|\mu\|_2^2/d+\|C-vI\|_F^2/d^2\).

| Method ID in raw files | Per-view regularizer \(\mathcal R(Z)\) | Output |
|---|---|---|
| `sigreg` | \(0.08\,G(Z)\), the full projected Gaussian characteristic-function loss below | Unbounded |
| `moments` | \(\frac{1}{Nd}\sum_{n,i}(z_{ni}^2-1)^2+4M_1\) | Unbounded |
| `uniform_moments` | \(U(Z)+4M_{1/3}\) | Unbounded |
| `bounded_uniform_cov` | \(U(Z)+\frac{4}{d(d-1)}\sum_{i\ne j}C_{ij}^2\) | \(z=\tanh(h)\), used in every term |

**Full SIGReg.** For \(K=32\) random unit directions \(u_k\), the projected empirical characteristic function is \(\hat\varphi_k(t)=N^{-1}\sum_n \exp(it\,u_k^\top z_n)\). The Gaussian target is \(g(t)=\exp(-t^2/2)\). The implementation approximates the following integral by the trapezoidal rule at 17 equally spaced points from 0 to 3, sharing projection directions across the two views.

\[
G(Z)=\frac{2N}{K}\sum_{k=1}^{K}\int_0^3|\hat\varphi_k(t)-g(t)|^2 g(t)\,dt.
\]

**Uniform matching.** \(U(Z)\) averages the squared one-dimensional Wasserstein distance to the continuous uniform target separately over coordinates. For sorted coordinate samples \(z_{(k)i}\) and midpoint quantiles \(q_k=(2k-1)/N-1\), the exact empirical-to-uniform expression is

\[
U(Z)=\frac1d\sum_{i=1}^{d}\left[\frac1N\sum_{k=1}^{N}(z_{(k)i}-q_k)^2+\frac{1}{3N^2}\right].
\]

[Full SIGReg loss](../../common/sigreg.py) · [Binary generator and vertex loss](../shared/model.py) · [Continuous objectives](../exp3_continuous/objective.py) · [Continuous training loop](../exp3_continuous/train.py)

## How to use the handoff

- **Pair methods by seed, 0 through 4.** Experiment 2 is a second measurement on the ten Experiment 1 models. Experiment 3 contains 20 separately trained encoders. There are 30 unique final checkpoints. The two recovery metrics use different units across datasets, percent correct for binary factors and variance explained for continuous factors.
- **Binary files.** `exp2_factorization` is the *historical folder name* for Experiment 1's runs. In the ZIP, its four CSVs are restricted to the ten runs in this report. Join `per_seed.csv` to `runs/<run>/result.json` and `encoder.pt` on `run`. The JSON includes the evaluation metrics, sign correlation matrix measured on test views, and sign-pattern counts expressed as frequencies. It stores scalar training snapshots in `history`. Seeds were trained at commit `3711c3f`.
- **Flip files.** `factor_response/raw_responses.csv` has one row per seed, method and flipped factor. Columns `coord_1` through `coord_4` are absolute responses in original coordinate order. `assigned_coordinate` is one-based. The five clean binary input panels were reconstructed by deterministic replay with the original generator and PyTorch 2.8.0+cu129. The replay audit records exact matches to archived metrics and details for all ten checkpoints, plus hashes of the inputs and weights. [Replay audit](../results/exp2_factorization/inputs/replay_verification.json) · [Flip evaluator](../exp2_factorization/factor_response.py)
- **Continuous files.** `continuous-13edf5e/<method>/seed-<n>/` holds `encoder.pt`, `metrics.json`, `response_curves.csv` and `response_curves.png` for each run. The JSON holds per-factor scores and assignments, coordinate means and standard deviations, covariance, alignment, diagnostics and training settings. Each curve CSV has 164 rows (four factors × 41 sweep values) and four coordinate response columns. The original `checkpoint` field records the pod path. The corresponding weights are beside that JSON in the bundle. [Example metrics JSON](../results/continuous-13edf5e/moments/seed-0/metrics.json) · [Example raw curves](../results/continuous-13edf5e/moments/seed-0/response_curves.csv) · [Continuous evaluator](../exp3_continuous/evaluation.py)
- **Raw-data boundary.** The archive contains the saved measurements, model weights, clean binary inputs and code to regenerate synthetic observations. Per-example noisy training streams, probe predictions and per-background continuous sweep outputs were never archived. The released curve measurements are already averaged over the 64 backgrounds. The continuous mixing coefficients were recovered from the verified binary inputs and checked against all 16 corners.
- **Scope.** These five seeds cover one synthetic observation family and an embedding with exactly four coordinates. The binary tests exhaust the 16 configurations used in training. Continuous test states are fresh draws from the training distribution. The results support coordinate specialization under these settings. Recovery on held-out combinations, recovery under distribution shift, and guarantees at the population optimum remain open.

The ZIP retains the source tree and relative data paths. It includes the experiment code at commit `13edf5e`. The archived binary training and flip evaluation sources match the versions used for those runs. `MANIFEST.sha256` records the digest of every other bundled file.
