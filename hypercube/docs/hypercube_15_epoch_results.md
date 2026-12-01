# Hypercube regularization across synthetic factors, CIFAR-10 and Shapes3D

**Analysis handoff · 1 December 2026.** The latest campaign contains 27 completed training runs and 54 frozen evaluations. Earlier experiments, including the diffusion and locality controls, are packaged with their original reports or measurements.

## What held up

| Question | Result |
| --- | --- |
| Which objective gave the best CIFAR-10 classifier? | Continuous hypercube reached **59.50%** frozen-backbone linear accuracy at epoch 15. Full SIGReg reached **43.64%** and vertex hypercube **42.59%**. Continuous won on each of the three seeds. |
| Did synthetic factor specialization carry over to images? | On the simple continuous generator, one coordinate per factor explained about **97%** of the variance with either hypercube objective. On full-support Shapes3D the analogous average test \(R^2\) was **0.041** for vertex, **0.018** for continuous, and **0.019** for full SIGReg. Vertex had the highest mean, with substantial seed variation. |
| Which model best composed two known attributes into an unseen combination? | Full SIGReg retrieved the exact target by vector arithmetic on **28.45%** of trials, ahead of continuous (**10.61%**) and vertex (**9.57%**) in every seed. Each gallery had 40 candidates. Copying the single coordinate assigned to hue gave **1.27–3.30%** across the three methods. |

These results distinguish three different abilities. A classifier reads the 512 backbone features to identify an object. The factor probe tries to read, for example, object hue from one number in the six-dimensional Shapes3D output. The composition test asks whether an edit to that output lands nearest the correct image. Success on one of these tests did not predict the winner on the others.

## Training and losses

Each of three objectives trained with seeds 0, 1 and 2 on CIFAR-10, Shapes3D with full support, and Shapes3D with eight object-hue/shape pairs held out. Each run saved its encoder and received an evaluation at 7.5 and 15 epochs. The 18 proposed long runs using diffusion (M3 and M4) were cancelled before training. Hardware was shared across two RTX 4090s and two RTX PRO 6000 Blackwell servers. The hardware and recorded training seconds for each checkpoint are included. [Run index](../results/coupled/images_15_epochs/handoff/tables/run_index.csv) · [Queue](../results/coupled/images_15_epochs/handoff/raw/queue.json) · [Final scope](../results/coupled/images_15_epochs/handoff/raw/scope.json)

All image models used a ResNet-18 with a \(3\times3\), stride-1 stem, a 512-feature backbone and a \(512\to512\to d\) ReLU projector. Adam used a learning rate of \(10^{-3}\) with batch size 128. CIFAR-10 used \(d=128\) and two independently augmented views (random resized crop to \(32\times32\), horizontal flip, color jitter, grayscale and normalization). Shapes3D used \(d=6\) and the same \(64\times64\) image twice with independent brightness multipliers uniform on \([0.9,1.0)\). Training did not use downstream labels as prediction targets. [Image model](../results/coupled/images_15_epochs/handoff/source/blockwise/exp2_cifar/data.py) · [View generation](../results/coupled/images_15_epochs/handoff/source/hypercube/coupled/images.py) · [Training loop](../results/coupled/images_15_epochs/handoff/source/hypercube/coupled/long_images.py)

For two views of image \(i\), let \(z_i,z'_i\) be their projector outputs. All three losses added the average per-view regularizer to the same alignment term,
\[
A=\frac1n\sum_i\lVert z_i-z'_i\rVert_2^2 .
\]
For a single view let \(\mu\) be the batch mean and \(C\) its centered covariance using divisor \(n\). Define \(Q(T)=\lVert\mu\rVert_2^2/d+\lVert C-T\rVert_F^2/d^2\).

| Method | Regularizer on each view |
| --- | --- |
| M0 · Full SIGReg | \(0.08\,\mathrm{SIGReg}(Z)\). On 32 random unit directions, compare the empirical characteristic function with that of a standard Gaussian at 17 frequencies from 0 to 3. The implementation weights squared errors by the Gaussian characteristic function, integrates by the trapezoidal rule and scales by \(2n\). |
| M1 · Vertex hypercube | \(\frac{1}{nd}\sum_{i,j}(z_{ij}^2-1)^2+4Q(I)\). The first term attracts each number to either \(-1\) or \(+1\). The second penalizes deviations of batch means, variances and cross-coordinate covariances from their targets. |
| M2 · Continuous hypercube | \(\frac1d\sum_j W_2^2(\widehat P_{Z_j},\mathrm{Uniform}[-1,1])+4Q(I/3)\). The empirical transport cost sorts each coordinate and includes the exact within-quantile-bin term \(1/(3n^2)\). This image campaign used an unconstrained projector. The bounded \(\tanh\) variant appears in the earlier synthetic study. |

The training loss uses native coordinates. The saved diagnostic `alignment_unit_variance` multiplies M2's squared alignment distance by three to account for the uniform target variance \(1/3\). M0 and M1 target unit variance. Both native and scaled alignment, as well as the final minibatch coordinate spread and regularizer, are in the raw table. [SIGReg](../results/coupled/images_15_epochs/handoff/source/common/sigreg.py) · [Vertex loss](../results/coupled/images_15_epochs/handoff/source/hypercube/shared/model.py) · [Continuous loss](../results/coupled/images_15_epochs/handoff/source/hypercube/exp3_continuous/objective.py) · [Checkpoint metrics](../results/coupled/images_15_epochs/handoff/raw/per_checkpoint.csv)

| Dataset | Meaning of an epoch | Updates at 7.5 / 15 | Images processed at 7.5 / 15 |
| --- | --- | ---: | ---: |
| CIFAR-10 | Shuffle the 50,000 training images without replacement | 2,933 / 5,865 | 375,088 / 750,000 |
| Shapes3D full (A) | 480,000 draws from all 40 hue/shape pairs | 28,125 / 56,250 | 3,600,000 / 7,200,000 |
| Shapes3D restricted (B) | 384,000 draws from the 32 allowed pairs | 22,500 / 45,000 | 2,880,000 / 5,760,000 |

“Gaussian Shapes3D” refers to the sampler. It draws six independent standard normals, applies the normal CDF, then bins each result to an official Shapes3D factor level. This samples grid states uniformly before filtering, with replacement. Protocol B rejects the eight zero-indexed (object hue, shape) pairs \((0,0),(1,1),(2,2),(3,3),(4,0),(5,1),(6,2),(7,3)\). Comparing A with B changes both support and updates per epoch. [Sampler and evaluation plan](../results/coupled/images_15_epochs/handoff/source/hypercube/coupled/shapes.py)

## CIFAR-10 classification

Each entry is mean ± sample standard deviation across three seeds, in percent. The linear readouts are standardized ridge least-squares classifiers, using all 50,000 labeled training examples and ridge \(0.001\). The frozen backbone and projector are tested separately on the official 10,000 test examples. kNN uses a 20-neighbor unweighted vote with cosine similarity on backbone features. Chance accuracy is 10%. [Probe implementation](../results/coupled/images_15_epochs/handoff/source/blockwise/exp2_cifar/probes.py)

| Epoch | Method | Backbone linear (%) | Backbone kNN@20 (%) | Projector linear (%) |
| --- | --- | --- | --- | --- |
| 7.5 | Full SIGReg | 43.73 ± 0.81 | 38.43 ± 1.03 | 10.35 ± 0.61 |
| 7.5 | Vertex hypercube | 42.70 ± 0.26 | 33.51 ± 1.55 | 19.24 ± 1.85 |
| 7.5 | Continuous hypercube | 54.85 ± 0.89 | 46.43 ± 1.14 | 30.06 ± 1.01 |
| 15 | Full SIGReg | 43.64 ± 0.77 | 38.32 ± 0.84 | 10.07 ± 0.13 |
| 15 | Vertex hypercube | 42.59 ± 0.14 | 31.90 ± 1.11 | 19.22 ± 2.40 |
| 15 | Continuous hypercube | 59.50 ± 0.37 | 49.69 ± 0.55 | 28.88 ± 1.22 |

Continuous hypercube gained **4.64 percentage points** in backbone accuracy between checkpoints, improving in all three seeds. Its projector accuracy fell from 30.06% to 28.88%. Full SIGReg's projector scored 10.00% in seeds 1 and 2, and the recorded final minibatch had zero coordinate spread in both. Its backbone retained class information in those runs.

![CIFAR-10 accuracy at both checkpoints. Each thin line follows one seed; thick lines show three-seed means.](../results/coupled/images_15_epochs/handoff/figures/cifar10.png)

## Shapes3D factor recovery

Imagine changing only the object's hue and watching the six output numbers. For each factor, calibration measures how much each number moves, then divides by total movement for that factor. A one-to-one assignment picks the six pairings with the highest total response share. The assignments are fixed before testing. The one-coordinate probe predicts each factor using its assigned number. The all-coordinate probe can use all six. Selectivity is the mean share of test movement in the assigned coordinate, with \(1/6\) as the equal-share reference. [Assignment and probes](../results/coupled/images_15_epochs/handoff/source/hypercube/coupled/geometry.py) · [Assignments and response matrices for all runs](../results/coupled/images_15_epochs/handoff/tables/response_matrices.csv)

The reported \(R^2\) averages five regressions on physical factor values (floor, wall and object hue, scale and orientation). Zero corresponds to predicting the test mean, and negative scores are possible. Shape identity has four categories and is evaluated separately with a logistic classifier. Calibration and test use disjoint panels of 12 sweeps per factor. The frozen probes use 2,048 fit and 2,048 disjoint query images. Restricted-support factor probes and sweeps use eligible pairs. The unseen-combination test appears in the composition section.

| Training support | Epoch | Method | One-coordinate \(R^2\) | All-six \(R^2\) | Selectivity | Shape, all six (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Full | 7.5 | Full SIGReg | 0.020 ± 0.011 | 0.129 ± 0.037 | 0.193 ± 0.004 | 26.14 ± 2.15 |
| Full | 7.5 | Vertex hypercube | 0.023 ± 0.011 | 0.076 ± 0.033 | 0.203 ± 0.014 | 27.00 ± 0.59 |
| Full | 7.5 | Continuous hypercube | 0.011 ± 0.006 | 0.084 ± 0.026 | 0.168 ± 0.009 | 28.47 ± 0.77 |
| Full | 15 | Full SIGReg | 0.019 ± 0.016 | 0.107 ± 0.060 | 0.189 ± 0.013 | 26.06 ± 0.85 |
| Full | 15 | Vertex hypercube | 0.041 ± 0.027 | 0.095 ± 0.055 | 0.211 ± 0.062 | 27.13 ± 1.17 |
| Full | 15 | Continuous hypercube | 0.018 ± 0.019 | 0.098 ± 0.023 | 0.173 ± 0.010 | 28.89 ± 0.70 |
| Restricted | 7.5 | Full SIGReg | 0.045 ± 0.028 | 0.150 ± 0.027 | 0.173 ± 0.008 | 29.67 ± 0.41 |
| Restricted | 7.5 | Vertex hypercube | 0.048 ± 0.031 | 0.147 ± 0.117 | 0.187 ± 0.024 | 26.53 ± 2.46 |
| Restricted | 7.5 | Continuous hypercube | 0.010 ± 0.013 | 0.099 ± 0.039 | 0.169 ± 0.002 | 26.76 ± 0.73 |
| Restricted | 15 | Full SIGReg | 0.027 ± 0.017 | 0.148 ± 0.028 | 0.176 ± 0.009 | 28.99 ± 0.90 |
| Restricted | 15 | Vertex hypercube | 0.038 ± 0.028 | 0.180 ± 0.125 | 0.187 ± 0.001 | 25.91 ± 2.33 |
| Restricted | 15 | Continuous hypercube | 0.017 ± 0.016 | 0.114 ± 0.031 | 0.178 ± 0.002 | 26.19 ± 2.47 |

At epoch 15, vertex hypercube had the highest mean one-coordinate \(R^2\) on both supports. With all combinations available, it won on seeds 1 and 2, while full SIGReg edged it out on seed 0. Even the best three-seed mean explained only about 4% of the variance. [Per-factor results, including the single-coordinate shape classifier](../results/coupled/images_15_epochs/handoff/tables/factor_recovery.csv)

![Ordered-factor recovery and categorical shape accuracy at both checkpoints. Thin lines are individual seeds.](../results/coupled/images_15_epochs/handoff/figures/factor_recovery.png)

## Shapes3D interpolation

For each ordered factor, change it through its observed levels while keeping the other five fixed. **Straightness error** is the mean distance from an interior embedding to the nearest point on the segment joining the two endpoint embeddings, divided by endpoint distance. **Parameterization error** measures distance from the position on that segment predicted by the physical factor value, with the same denominator. Both are lower for a straight, proportionally spaced trajectory. Short endpoint distances can produce large ratios. All 2,160 paths cleared the implementation's \(10^{-6}\) minimum endpoint distance.

| Training support | Epoch-15 straightness error | Full SIGReg | Vertex | Continuous |
| --- | --- | --- | --- | --- |
| Full | Scale | 0.119 ± 0.005 | 0.394 ± 0.189 | 0.236 ± 0.208 |
| Full | Orientation | 1.043 ± 0.355 | 0.787 ± 0.062 | 3.186 ± 1.500 |
| Restricted | Scale | 0.135 ± 0.025 | 0.368 ± 0.041 | 0.109 ± 0.042 |
| Restricted | Orientation | 0.756 ± 0.210 | 0.756 ± 0.323 | 2.000 ± 0.747 |

Scale changed relatively smoothly with full SIGReg on full support and with continuous hypercube on restricted support. Vertex hypercube had especially large normalized hue errors. The figure uses a log axis. Endpoint distances and the underlying paths are supplied to distinguish a curved path from a near-return to its starting point. [Path metrics](../results/coupled/images_15_epochs/handoff/tables/interpolation.csv) · [Example images and six response curves](../results/coupled/images_15_epochs/handoff/raw/results/shapes-A/M1/seed-0/epoch-15/factor_sweeps.png) · [Corresponding trajectories](../results/coupled/images_15_epochs/handoff/raw/results/shapes-A/M1/seed-0/epoch-15/trajectories.png)

![Straightness and parameterization error by factor and support at epoch 15. Each marker averages three seeds.](../results/coupled/images_15_epochs/handoff/figures/interpolation.png)

## Shapes3D composition and unseen combinations

Suppose the gallery contains a red cube, a blue sphere and a blue cube. Can the model use those three images to pick the red sphere? The arithmetic edit is \(z_{\text{red cube}}+z_{\text{blue sphere}}-z_{\text{blue cube}}\). The hue swap copies only the red cube's assigned object-hue coordinate into the blue sphere. The wrong-edit control copies the coordinate assigned to floor hue, and the no-edit control keeps the blue sphere. This is a nearest-image retrieval test on frozen embeddings.

Each of 12 galleries has a fixed background and all 40 hue/shape candidates. For protocol B, all three source pairs are available during training, even when the target pair was held out. Retrieval uses Euclidean distance with fractional credit for ties. Each target gets equal weight across its eligible triples. Uniform random retrieval is 2.5%. The last column is arithmetic distance to target divided by the unedited source's distance to target (lower is better). [Exact trial construction and scoring](../results/coupled/images_15_epochs/handoff/source/hypercube/coupled/composition.py)

| Epoch-15 targets | Method | Arithmetic (%) | Hue swap (%) | Wrong edit (%) | No edit (%) | Arithmetic relative error |
| --- | --- | --- | --- | --- | --- | --- |
| Full · all | Full SIGReg | 28.25 ± 3.18 | 1.51 ± 0.53 | 1.12 ± 0.84 | 0.00 ± 0.00 | 0.354 ± 0.064 |
| Full · all | Vertex hypercube | 9.04 ± 0.77 | 2.39 ± 0.22 | 2.66 ± 0.33 | 0.00 ± 0.00 | 7.446 ± 7.007 |
| Full · all | Continuous hypercube | 10.55 ± 2.44 | 2.16 ± 0.14 | 2.45 ± 0.32 | 0.00 ± 0.00 | 1.420 ± 0.105 |
| Restricted · seen | Full SIGReg | 27.77 ± 2.22 | 1.00 ± 0.39 | 1.37 ± 0.24 | 0.00 ± 0.00 | 0.319 ± 0.040 |
| Restricted · seen | Vertex hypercube | 10.41 ± 1.38 | 3.33 ± 0.24 | 2.94 ± 0.11 | 0.00 ± 0.00 | 0.860 ± 0.041 |
| Restricted · seen | Continuous hypercube | 12.05 ± 0.94 | 2.55 ± 0.38 | 2.64 ± 0.79 | 0.00 ± 0.00 | 1.624 ± 0.722 |
| Restricted · unseen | Full SIGReg | 28.45 ± 2.38 | 1.27 ± 0.70 | 0.91 ± 0.29 | 0.00 ± 0.00 | 0.317 ± 0.041 |
| Restricted · unseen | Vertex hypercube | 9.57 ± 1.03 | 3.20 ± 0.91 | 3.59 ± 0.15 | 0.00 ± 0.00 | 0.939 ± 0.120 |
| Restricted · unseen | Continuous hypercube | 10.61 ± 2.35 | 3.30 ± 0.83 | 3.24 ± 0.82 | 0.00 ± 0.00 | 1.394 ± 0.473 |

Full SIGReg led exact arithmetic retrieval on all three target sets at epoch 15. On unseen targets its lead over continuous hypercube averaged **17.84 percentage points**. Copying the calibrated hue coordinate produced scores close to those from copying the control coordinate. An unseen target could therefore be recoverable by editing the whole vector even when a single-coordinate edit rarely retrieved it. [All operators at both checkpoints, with counts](../results/coupled/images_15_epochs/handoff/tables/composition.csv)

![Exact composition retrieval at epoch 15. Dots are seeds, short bars are means, and the dashed line is the 2.5% random-gallery reference.](../results/coupled/images_15_epochs/handoff/figures/composition.png)

## Paired seeds at both checkpoints

Each cell lists seeds **0 / 1 / 2**. Treat the training seed as the replicate. Within a seed, the two checkpoints share one training trajectory. The evaluation panel is fixed within each Shapes3D protocol.

| Metric | Epoch | Full SIGReg | Vertex | Continuous |
| --- | --- | --- | --- | --- |
| CIFAR backbone linear (%) | 7.5 | 44.51 / 43.78 / 42.89 | 42.89 / 42.80 / 42.40 | 55.45 / 53.83 / 55.28 |
| CIFAR backbone linear (%) | 15 | 44.46 / 43.53 / 42.94 | 42.44 / 42.72 / 42.60 | 59.65 / 59.07 / 59.77 |
| Full Shapes3D one-coordinate \(R^2\) | 7.5 | 0.030 / 0.008 / 0.023 | 0.010 / 0.029 / 0.030 | 0.016 / 0.013 / 0.004 |
| Full Shapes3D one-coordinate \(R^2\) | 15 | 0.016 / 0.004 / 0.036 | 0.015 / 0.069 / 0.040 | 0.011 / 0.039 / 0.003 |
| Restricted Shapes3D one-coordinate \(R^2\) | 7.5 | 0.073 / 0.017 / 0.047 | 0.080 / 0.047 / 0.018 | 0.024 / -0.000 / 0.007 |
| Restricted Shapes3D one-coordinate \(R^2\) | 15 | 0.035 / 0.007 / 0.037 | 0.068 / 0.033 / 0.013 | 0.011 / 0.035 / 0.006 |
| Unseen arithmetic retrieval (%) | 7.5 | 31.77 / 29.28 / 26.39 | 11.98 / 12.09 / 6.66 | 9.49 / 16.15 / 13.08 |
| Unseen arithmetic retrieval (%) | 15 | 26.33 / 31.02 / 28.01 | 10.01 / 10.30 / 8.39 | 9.03 / 13.31 / 9.49 |

Seed-level differences for **every saved scalar** are provided separately. The method table uses comparison minus base. The checkpoint table uses epoch 15 minus epoch 7.5. CIFAR accuracy columns in these files are measured in percent; Shapes3D accuracy columns are fractions. [Paired method differences](../results/coupled/images_15_epochs/handoff/tables/paired_method_differences.csv) · [Paired checkpoint changes](../results/coupled/images_15_epochs/handoff/tables/paired_checkpoint_changes.csv) · [Means and sample SDs](../results/coupled/images_15_epochs/handoff/tables/method_summary.csv)

## Earlier hypercube experiments

| Study | Result and scope | Included evidence |
| --- | --- | --- |
| Original binary cube and locality tests | On 16 equiprobable binary states, the reported occupancy means were 3.0/16 for vertex alone and 14.4/16 with moments in the contract test. On easy geometry, adding the primary kNN locality term to the parity baseline changed coordinate recovery from 92.5% to 90.0%. On hard geometry it stayed at 71.6%. | [Protocol](../results/coupled/images_15_epochs/handoff/history/original_binary_suite/protocol.md), [occupancy](../results/coupled/images_15_epochs/handoff/history/original_binary_suite/exp1_contract/per_seed.csv), [factorization](../results/coupled/images_15_epochs/handoff/history/original_binary_suite/exp2_factorization/per_seed.csv), [locality](../results/coupled/images_15_epochs/handoff/history/original_binary_suite/exp3_locality/per_seed.csv) |
| Synthetic recovery, single-factor flips and continuous factors | Vertex gave 96.25% binary single-coordinate accuracy versus 88.69% for SIGReg. A flip concentrated 87.80% versus 49.34% of the response in the assigned coordinate. Continuous-factor single-coordinate \(R^2\) reached 0.970 for vertex and 0.968 for the uniform-target variants versus 0.633 for SIGReg. All-coordinate scores clustered near 0.97. | [Three-experiment handoff](../results/coupled/images_15_epochs/handoff/history/Hypercube-three-experiments.zip) |
| Coupled diffusion on synthetic factors | Adding diffusion raised binary vertex recovery from 96.25% to 97.50%, driven by one of five seeds. Continuous-factor recovery changed from 0.96987 to 0.96949 for vertex and from 0.96843 to 0.95710 for continuous hypercube. The latter declined in all five seeds. | [Five-seed diffusion handoff](../results/coupled/images_15_epochs/handoff/history/Hypercube-Experiment-1-Synthetic-Diffusion.zip) |
| Earlier CIFAR-10 and Shapes3D runs, 2,000 updates | CIFAR backbone accuracy for M0/M1/M2/M3/M4 was 43.50/42.72/51.27/43.56/51.68%. Exact arithmetic retrieval of unseen Shapes3D combinations was 31.19/14.33/25.56/12.48/26.83%. M3 is vertex + diffusion and M4 is continuous + diffusion. | [All 45 image runs](../results/coupled/images_15_epochs/handoff/history/Hypercube-Experiments-2-4-Image-Results.zip) |

The longer campaign preserved the CIFAR ranking for the three retained objectives. Continuous hypercube rose from 51.27% in the shorter study to 59.50%. Its held-out Shapes3D arithmetic retrieval fell from 25.56% to 10.61%. These are separate training runs with different data streams. Use the paired 7.5-to-15 measurements for changes along a single trajectory. Several historical reports reuse archived baselines, so pooling them as independent replications would double-count models. Three image seeds and a fixed evaluation panel support a descriptive comparison for these encoders, datasets and readouts. [Earlier seed-level data](../results/coupled/images_15_epochs/handoff/history/short_run_seed_metrics.csv) · [15-epoch minus 2,000-step results](../results/coupled/images_15_epochs/handoff/tables/final_minus_2000_steps.csv)

## Files for the next analyst

- **Start with the joined table.** [Raw checkpoint metrics](../results/coupled/images_15_epochs/handoff/raw/per_checkpoint.csv) contains 54 rows keyed by `domain, method, seed, epoch`. Inapplicable metrics are blank. [Run index](../results/coupled/images_15_epochs/handoff/tables/run_index.csv) gives exact steps, sample counts, seconds, hardware, source revision, raw folder and weight path.
- **For measurements behind a Shapes3D score,** open the folder in the run index. Every Shapes3D checkpoint includes the assignments, response matrices, panel and gallery IDs, all factor sweeps, individual interpolation paths, and each composition trial with source, target, retrieved image, ties and distances. Example files from one held-out run are its [evaluation plan](../results/coupled/images_15_epochs/handoff/raw/results/shapes-B/M0/seed-0/epoch-15/evaluation_plan.json), [sweeps](../results/coupled/images_15_epochs/handoff/raw/results/shapes-B/M0/seed-0/epoch-15/sweeps.csv), [retrieval trials](../results/coupled/images_15_epochs/handoff/raw/results/shapes-B/M0/seed-0/epoch-15/composition.csv) and [training log](../results/coupled/images_15_epochs/handoff/raw/results/shapes-B/M0/seed-0/epoch-15/training.json).
- **For training provenance,** the bundle contains per-run configurations and loss logs, the deployed Python sources, scheduler files, and the Shapes3D image digest. The recorded base revision is `6c442d62976e689dee256298e397720cc46e530a`. [Dataset manifest](../results/coupled/images_15_epochs/handoff/raw/shapes_manifest.json) · [Deployed scheduler](../results/coupled/images_15_epochs/handoff/raw/scheduler-m0-m2/worker.py)
- **For reanalysis,** run `python3 analysis.py` in the extracted folder with NumPy and Matplotlib installed. It verifies 54 metrics files against the original joined table, recomputes Shapes3D interpolation and composition summaries from individual trials, and regenerates the derived tables and figures on CPU. [Analysis script](../results/coupled/images_15_epochs/handoff/analysis.py) · [Package checksums](../results/coupled/images_15_epochs/handoff/SHA256SUMS)
- **For inference requiring weights,** the 54 long-run encoder files live on the persistent Runpod network volume `h4xerrjlp7` (EU-RO-1) under `/workspace/hypercube-images-15e-20261130/results/`. The archive supplies each path, byte size and SHA-256. The original CIFAR-10 and Shapes3D training datasets are also external. All comparisons printed here can be reproduced using the packaged measurements. [Weight manifest](../results/coupled/images_15_epochs/handoff/tables/checkpoint_locations.csv)
