# Hypercube regularization and coupled diffusion on CIFAR-10 and Shapes3D

**Experiments 2–4 · 45 completed training runs · three matched seeds**

Continuous hypercube regularization gave the best CIFAR-10 backbone features. Adding diffusion raised its linear-probe accuracy by 0.41 percentage points across three seeds. On Shapes3D, full SIGReg had the best arithmetic retrieval of unseen color–shape combinations. Copying a single hue coordinate was ineffective across all five methods, including those that scored highest on factor selectivity.

Each table reports the mean ± sample standard deviation across seeds 0, 1 and 2 unless marked otherwise. A percentage-point difference is an absolute change in accuracy. The same seed uses matched initialization and training streams within a domain. The seed is the unit of replication. The many retrieval trials within a trained model share that model and its evaluation panels.

## Experiment 2 · CIFAR-10 classification

The main question was whether a frozen encoder retained class information after self-supervised training. The backbone gives 512 features per image. The projector maps those features to the 128 numbers used by the training loss. A linear classifier was fit separately to each. All three accuracy columns use the same 10,000 official test images.

| Method | Backbone linear (%) | Backbone kNN@20 (%) | Projector linear (%) | Train time (s) |
| --- | --- | --- | --- | --- |
| M0 · Full SIGReg | 43.50 ± 0.76 | 38.51 ± 0.78 | 11.07 ± 1.85 | 60.0 ± 1.6 |
| M1 · Vertex | 42.72 ± 0.25 | 33.95 ± 1.14 | 19.71 ± 2.02 | 59.9 ± 0.9 |
| M2 · Continuous | 51.27 ± 1.22 | 43.99 ± 2.41 | 28.92 ± 1.62 | 59.5 ± 0.6 |
| M3 · Vertex + diffusion | 43.56 ± 0.32 | 38.02 ± 0.54 | 10.00 ± 0.00 | 68.2 ± 4.0 |
| M4 · Continuous + diffusion | 51.68 ± 1.18 | 44.67 ± 2.35 | 26.62 ± 2.75 | 69.4 ± 3.9 |

![CIFAR-10 accuracy by method and seed. Horizontal bars show means.](../results/coupled/image_diffusion_report/figures/cifar10.png)

The continuous objective without diffusion beat full SIGReg on backbone accuracy in every seed, averaging 51.27% versus 43.50%. Diffusion added 0.16, 0.25 and 0.82 points to the continuous model. Its projector accuracy fell in all three seeds. The vertex-plus-diffusion projector scored 10.00% on every seed, exactly the balanced-class chance level within rounding. Its logged final minibatch had zero coordinate spread and zero alignment loss on all three seeds. Full SIGReg had zero final spread on seeds 1 and 2. The backbone still classified CIFAR-10 images above chance in those runs.

**Per-seed test accuracy.** Every cell lists seeds 0 / 1 / 2 in that order.

| Method | Backbone linear (%) | Backbone kNN@20 (%) | Projector linear (%) |
| --- | --- | --- | --- |
| M0 · Full SIGReg | 44.36 / 43.23 / 42.92 | 38.32 / 37.84 / 39.36 | 13.21 / 10.00 / 10.00 |
| M1 · Vertex | 42.69 / 42.98 / 42.49 | 32.64 / 34.49 / 34.73 | 21.95 / 18.04 / 19.13 |
| M2 · Continuous | 52.57 / 50.15 / 51.10 | 46.46 / 41.65 / 43.87 | 30.23 / 29.41 / 27.11 |
| M3 · Vertex + diffusion | 43.54 / 43.88 / 43.25 | 38.33 / 37.40 / 38.34 | 10.00 / 10.00 / 10.00 |
| M4 · Continuous + diffusion | 52.73 / 50.40 / 51.92 | 46.71 / 42.10 / 45.21 | 28.60 / 27.79 / 23.48 |

## Experiment 3 · Shapes3D factor recovery and interpolation

Each image has six known rendering factors. To test recovery, the evaluator changes one factor at a time on calibration images, measures how much each of the six output coordinates moves, and assigns a distinct coordinate to each factor. It freezes the assignment before testing. An affine probe predicts the physical value of each ordered factor, first from its assigned coordinate and then from all six. Their mean test \(R^2\) covers floor hue, wall hue, object hue, scale and orientation. Zero is the constant-mean reference, and negative values are possible. A separate four-class logistic probe predicts shape.

Selectivity is the fraction of a factor’s total absolute coordinate response carried by its assigned coordinate, averaged across factors on test sweeps. Equal response on all six coordinates gives \(1/6\). A large share can coexist with a small absolute response or a nonlinear response that predicts the factor poorly.

### Full training support

| Method | Assigned-coordinate \(R^2\) | All-coordinate \(R^2\) | Selectivity | Assigned shape (%) | All-coordinate shape (%) |
| --- | --- | --- | --- | --- | --- |
| M0 · Full SIGReg | 0.019 ± 0.013 | 0.093 ± 0.012 | 0.163 ± 0.010 | 25.0 ± 0.1 | 25.6 ± 1.4 |
| M1 · Vertex | 0.087 ± 0.077 | 0.153 ± 0.102 | 0.201 ± 0.063 | 28.7 ± 4.5 | 29.2 ± 4.8 |
| M2 · Continuous | 0.040 ± 0.020 | 0.176 ± 0.035 | 0.174 ± 0.012 | 27.1 ± 0.2 | 26.2 ± 0.8 |
| M3 · Vertex + diffusion | 0.035 ± 0.036 | 0.122 ± 0.075 | 0.227 ± 0.032 | 27.5 ± 2.3 | 26.9 ± 1.9 |
| M4 · Continuous + diffusion | 0.062 ± 0.053 | 0.152 ± 0.036 | 0.173 ± 0.013 | 25.6 ± 0.3 | 25.5 ± 1.0 |

### Restricted training, evaluated on eligible combinations

| Method | Assigned-coordinate \(R^2\) | All-coordinate \(R^2\) | Selectivity | Assigned shape (%) | All-coordinate shape (%) |
| --- | --- | --- | --- | --- | --- |
| M0 · Full SIGReg | 0.045 ± 0.044 | 0.149 ± 0.070 | 0.188 ± 0.007 | 25.6 ± 0.5 | 27.2 ± 1.0 |
| M1 · Vertex | 0.061 ± 0.063 | 0.171 ± 0.128 | 0.219 ± 0.034 | 26.1 ± 2.0 | 28.0 ± 1.4 |
| M2 · Continuous | 0.011 ± 0.013 | 0.173 ± 0.045 | 0.164 ± 0.006 | 24.5 ± 1.8 | 25.9 ± 2.0 |
| M3 · Vertex + diffusion | 0.026 ± 0.037 | 0.095 ± 0.097 | 0.217 ± 0.052 | 27.5 ± 2.0 | 30.6 ± 4.1 |
| M4 · Continuous + diffusion | 0.025 ± 0.017 | 0.170 ± 0.069 | 0.186 ± 0.006 | 24.5 ± 1.5 | 26.5 ± 0.4 |

![Shapes3D recovery by method and seed, with full training support above and restricted training below.](../results/coupled/image_diffusion_report/figures/recovery.png)

Under full support, vertex had the best assigned-coordinate result (0.087), continuous had the best all-coordinate result (0.176), and vertex + diffusion had the highest selectivity (0.227). Adding diffusion to vertex reduced mean assigned-coordinate recovery to 0.035 even as selectivity rose. Across methods, most assigned-coordinate signal came from the hues. Scale and orientation had mean assigned-coordinate \(R^2\) within 0.004 of zero in both training protocols. Factor-level scores and the actual assignments are included. [Factor probes](../results/coupled/image_diffusion_report/tables/shape_factor_probes.csv) · [Response matrices and assignments](../results/coupled/image_diffusion_report/tables/response_matrices.csv)

**Per-seed recovery.** The three entries in each cell are seeds 0 / 1 / 2.

**Full support**

| Method | Assigned-coordinate \(R^2\) | All-coordinate \(R^2\) |
| --- | --- | --- |
| M0 · Full SIGReg | 0.034 / 0.011 / 0.013 | 0.105 / 0.081 / 0.093 |
| M1 · Vertex | 0.111 / 0.001 / 0.149 | 0.227 / 0.037 / 0.196 |
| M2 · Continuous | 0.061 / 0.023 / 0.036 | 0.216 / 0.161 / 0.151 |
| M3 · Vertex + diffusion | 0.014 / 0.077 / 0.014 | 0.145 / 0.183 / 0.039 |
| M4 · Continuous + diffusion | 0.118 / 0.012 / 0.056 | 0.190 / 0.145 / 0.120 |

**Restricted support, seen combinations**

| Method | Assigned-coordinate \(R^2\) | All-coordinate \(R^2\) |
| --- | --- | --- |
| M0 · Full SIGReg | 0.037 / 0.006 / 0.093 | 0.179 / 0.069 / 0.199 |
| M1 · Vertex | 0.131 / 0.043 / 0.009 | 0.291 / 0.186 / 0.036 |
| M2 · Continuous | 0.008 / 0.000 / 0.025 | 0.212 / 0.182 / 0.124 |
| M3 · Vertex + diffusion | 0.010 / 0.068 / -0.000 | 0.062 / 0.204 / 0.019 |
| M4 · Continuous + diffusion | 0.041 / 0.006 / 0.027 | 0.245 / 0.156 / 0.108 |

### How straight were the factor trajectories?

For each ordered factor, the evaluator holds the other five fixed and encodes the available factor levels. Straightness error is the mean distance of interior embeddings to the line segment joining the endpoints, divided by endpoint distance. Parameterization error instead measures distance to the position expected from the physical factor value. Lower is better for both. Scores use all six coordinates. The logarithmic axis shows the wide range of positive errors.

![Straightness and parameterization error, averaged across seeds for each ordered factor.](../results/coupled/image_diffusion_report/figures/interpolation.png)

Scale produced relatively straight paths under SIGReg and continuous regularization. With full support, scale straightness error was 0.086 for SIGReg, 0.061 for continuous, 0.088 for continuous + diffusion and 0.458 for vertex + diffusion. Straight paths alone did little for decoding scale from a single coordinate. Vertex hue paths sometimes returned very close to their starting point. In restricted-training vertex seed 2, one object-hue sweep had endpoints only 0.000405 embedding units apart and a normalized error of 5,860. All 1,800 paths had defined errors. The endpoint distances and individual sweeps make the large ratios auditable. [Interpolation results and counts](../results/coupled/image_diffusion_report/tables/interpolation.csv) · [Seed-0 hue sweeps](../results/coupled/image_diffusion_report/raw/campaign_figures/figure3.png) · [Seed-0 scale and orientation trajectories](../results/coupled/image_diffusion_report/raw/campaign_figures/figure4.png)

**Per-seed interpolation.** Scale and object hue illustrate the difference in path behavior. Cells list straightness error for seeds 0 / 1 / 2. The underlying path table covers all five ordered factors.

| Method | Full, scale | Full, object hue | Restricted, scale | Restricted, object hue |
| --- | --- | --- | --- | --- |
| M0 · Full SIGReg | 0.085 / 0.073 / 0.100 | 1.601 / 1.300 / 1.924 | 0.093 / 0.071 / 0.077 | 0.673 / 1.062 / 0.846 |
| M1 · Vertex | 0.248 / 0.133 / 0.426 | 0.219 / 320.815 / 79.360 | 0.370 / 0.237 / 0.224 | 0.154 / 0.306 / 875.245 |
| M2 · Continuous | 0.067 / 0.051 / 0.064 | 0.700 / 0.929 / 1.342 | 0.042 / 0.081 / 0.077 | 0.371 / 0.623 / 1.723 |
| M3 · Vertex + diffusion | 0.258 / 0.739 / 0.377 | 0.586 / 2.958 / 273.866 | 0.212 / 0.453 / 0.444 | 51.984 / 0.281 / 810.804 |
| M4 · Continuous + diffusion | 0.081 / 0.105 / 0.077 | 0.541 / 2.621 / 2.716 | 0.063 / 0.076 / 0.043 | 0.499 / 1.250 / 2.729 |

## Experiment 4 · Composing color and shape

The test asks whether a simple edit retrieves the image with a specified object hue and shape. For example, to request a red cube, take A as a red sphere, B as a blue cube and C as a blue sphere, all on the same background. Arithmetic predicts \(z_A+z_B-z_C\). The swap copies only the calibrated object-hue coordinate from A into B. Controls use B unchanged or copy the coordinate assigned to floor hue. The closest embedding in a gallery of 40 candidates wins. A uniform random pick succeeds 2.5% of the time.

Under full training support, all 40 hue–shape pairs were eligible. Restricted training excluded eight pairs. On those models, seen and unseen target scores use the same gallery of 40 candidates and only training-eligible source images. “Unseen” means the target hue–shape pair was withheld throughout training. Exact retrieval tests a latent edit against rendered images. The encoder does not synthesize an image.

### Full support, all targets

| Method | Arithmetic (%) | Hue swap (%) | Wrong edit (%) | No edit (%) | Arithmetic relative error |
| --- | --- | --- | --- | --- | --- |
| M0 · Full SIGReg | 33.11 ± 2.90 | 1.66 ± 0.48 | 1.43 ± 0.55 | 0.00 ± 0.00 | 0.271 ± 0.031 |
| M1 · Vertex | 12.69 ± 2.30 | 3.03 ± 0.32 | 2.86 ± 0.20 | 0.00 ± 0.00 | 6.504 ± 5.257 |
| M2 · Continuous | 25.20 ± 2.36 | 1.64 ± 0.10 | 1.83 ± 0.27 | 0.00 ± 0.00 | 0.500 ± 0.054 |
| M3 · Vertex + diffusion | 12.17 ± 1.27 | 3.06 ± 0.38 | 2.67 ± 0.23 | 0.00 ± 0.00 | 4.361 ± 3.645 |
| M4 · Continuous + diffusion | 23.41 ± 4.33 | 1.65 ± 0.16 | 1.93 ± 1.11 | 0.00 ± 0.00 | 0.506 ± 0.078 |

### Restricted support, seen targets

| Method | Arithmetic (%) | Hue swap (%) | Wrong edit (%) | No edit (%) | Arithmetic relative error |
| --- | --- | --- | --- | --- | --- |
| M0 · Full SIGReg | 30.88 ± 5.24 | 1.91 ± 0.36 | 1.24 ± 0.47 | 0.00 ± 0.00 | 0.288 ± 0.043 |
| M1 · Vertex | 14.71 ± 2.50 | 2.92 ± 0.21 | 3.01 ± 0.46 | 0.00 ± 0.00 | 2.921 ± 2.599 |
| M2 · Continuous | 23.82 ± 1.90 | 1.95 ± 0.76 | 1.93 ± 0.31 | 0.00 ± 0.00 | 0.543 ± 0.017 |
| M3 · Vertex + diffusion | 13.46 ± 1.57 | 2.30 ± 0.70 | 3.30 ± 1.06 | 0.00 ± 0.00 | 1.912 ± 0.608 |
| M4 · Continuous + diffusion | 25.65 ± 0.28 | 1.90 ± 0.22 | 2.28 ± 0.20 | 0.00 ± 0.00 | 0.451 ± 0.019 |

### Restricted support, unseen targets

| Method | Arithmetic (%) | Hue swap (%) | Wrong edit (%) | No edit (%) | Arithmetic relative error |
| --- | --- | --- | --- | --- | --- |
| M0 · Full SIGReg | 31.19 ± 3.58 | 1.47 ± 0.64 | 2.12 ± 0.94 | 0.00 ± 0.00 | 0.287 ± 0.042 |
| M1 · Vertex | 14.33 ± 1.43 | 2.82 ± 0.34 | 3.49 ± 0.62 | 0.00 ± 0.00 | 2.923 ± 2.718 |
| M2 · Continuous | 25.56 ± 4.06 | 1.72 ± 0.72 | 2.39 ± 0.59 | 0.00 ± 0.00 | 0.516 ± 0.002 |
| M3 · Vertex + diffusion | 12.48 ± 2.36 | 2.62 ± 0.63 | 3.53 ± 1.98 | 0.00 ± 0.00 | 2.343 ± 1.487 |
| M4 · Continuous + diffusion | 26.83 ± 1.52 | 1.56 ± 0.41 | 2.45 ± 0.50 | 0.00 ± 0.00 | 0.460 ± 0.017 |

![Exact retrieval for both composition operators and both controls. Dashed line is 2.5%.](../results/coupled/image_diffusion_report/figures/composition.png)

Full SIGReg led arithmetic retrieval on every held-out seed, followed in the mean by continuous + diffusion and continuous. For every method, the hue swap scored below its corresponding wrong-coordinate control on unseen targets in the three-seed mean. The strongest evidence for composition here comes from arithmetic across the whole representation. The coordinate assignment did not produce a reliable single-coordinate hue edit.

**Per-seed arithmetic retrieval (%).** Each entry lists seeds 0 / 1 / 2.

| Method | Full, all targets | Restricted, seen | Restricted, unseen |
| --- | --- | --- | --- |
| M0 · Full SIGReg | 31.34 / 36.45 / 31.53 | 24.93 / 32.91 / 34.80 | 27.14 / 32.52 / 33.91 |
| M1 · Vertex | 14.91 / 12.84 / 10.32 | 15.94 / 16.36 / 11.83 | 15.91 / 13.95 / 13.14 |
| M2 · Continuous | 22.75 / 27.45 / 25.41 | 25.95 / 23.19 / 22.32 | 25.29 / 21.64 / 29.75 |
| M3 · Vertex + diffusion | 12.56 / 13.19 / 10.75 | 15.21 / 13.01 / 12.17 | 13.02 / 14.53 / 9.90 |
| M4 · Continuous + diffusion | 19.24 / 27.89 / 23.11 | 25.89 / 25.71 / 25.34 | 25.12 / 27.37 / 28.01 |

Trial-level files record target distance, reference distance, retrieved image, tie count and fractional hit. Relative error divides prediction-to-target distance by the B-to-target distance. The score averages within target image first, then weights target images equally. Across all recorded trials, all reference distances exceeded \(10^{-6}\). Qualitative examples were fixed to seed 0 and the first gallery. [All operators, errors and trial counts](../results/coupled/image_diffusion_report/tables/composition.csv) · [Retrieved images for all methods](../results/coupled/image_diffusion_report/raw/campaign_figures/figure5.png)

## What changed when diffusion was added?

Each row compares a diffusion model with its own base on the same seed. Positive accuracy differences favor diffusion. Changes in selectivity and \(R^2\) use their native scales.

| Base | Measure | Seed 0 | Seed 1 | Seed 2 | Mean change |
| --- | --- | --- | --- | --- | --- |
| Vertex | CIFAR backbone (pp) | +0.850 | +0.900 | +0.760 | +0.837 |
| Vertex | CIFAR projector (pp) | -11.950 | -8.040 | -9.130 | -9.707 |
| Vertex | Full-support selectivity | -0.021 | +0.134 | -0.037 | +0.025 |
| Vertex | Full-support assigned-coordinate R² | -0.097 | +0.076 | -0.135 | -0.052 |
| Vertex | Unseen arithmetic (pp) | -2.894 | +0.579 | -3.241 | -1.852 |
| Continuous | CIFAR backbone (pp) | +0.160 | +0.250 | +0.820 | +0.410 |
| Continuous | CIFAR projector (pp) | -1.630 | -1.620 | -3.630 | -2.293 |
| Continuous | Full-support selectivity | +0.005 | -0.003 | -0.004 | -0.001 |
| Continuous | Full-support assigned-coordinate R² | +0.057 | -0.010 | +0.020 | +0.022 |
| Continuous | Unseen arithmetic (pp) | -0.174 | +5.729 | -1.736 | +1.273 |

![Within-seed changes after adding diffusion. Dashed line shows the mean.](../results/coupled/image_diffusion_report/figures/paired_effects.png)

Diffusion improved the CIFAR backbone linear probe in all three seeds for both hypercube objectives. For continuous hypercube on unseen Shapes3D arithmetic retrieval, the mean gain was 1.27 points with mixed signs. For vertex the mean change was −1.85 points, also with mixed signs. The three paired seeds support a descriptive comparison at these settings. They leave appreciable uncertainty about the effect of diffusion on new training seeds. [All 90 paired method comparisons](../results/coupled/image_diffusion_report/tables/all_pairwise_deltas.csv) · [Paired diffusion summaries](../results/coupled/image_diffusion_report/tables/diffusion_paired_summary.csv)

## Data, objectives and evaluation details

**Matched training.** All 45 models used a CIFAR-stem ResNet-18 (3×3 stride-one first convolution, no max pooling), a 512 → 512 → output MLP with ReLU, 2,000 Adam steps, learning rate 0.001, batch size 128 and two views. The outputs had dimension 128 on CIFAR-10 and six on Shapes3D. Labels entered only after training for readouts and evaluation. Dataset construction used known rendering factors to enforce the Shapes3D sampling protocols. Each configuration records the model, optimizer, data and noise seeds, source revision, PyTorch version and dataset identity.

**Losses.** For a view, let \(\mu\) be its batch mean, \(C\) its centered covariance with denominator \(n\), and \(Q(T)=\|\mu\|_2^2/d+\|C-T\|_F^2/d^2\). Base regularizers are evaluated per view and averaged. All methods add the common alignment loss \(n^{-1}\sum_i\|z_i-z_i^\prime\|_2^2\).

| Method | Regularizer added to alignment |
| --- | --- |
| M0 · Full SIGReg | 0.08 times full SIGReg, with 32 random unit projections per update. Empirical sine and cosine moments are compared to a standard normal on 17 frequencies between 0 and 3. |
| M1 · Vertex | Mean of \((z_j^2-1)^2\) over samples and coordinates, plus \(4Q(I)\). |
| M2 · Continuous | Mean coordinate-wise squared Wasserstein distance to Uniform\([-1,1]\), plus \(4Q(I/3)\). The empirical-to-uniform distance uses sorted sample quantiles and includes the exact within-bin correction. Outputs are unbounded. |
| M3 · Vertex + diffusion | M1 plus the paired diffusion surrogate below. |
| M4 · Continuous + diffusion | M2 plus the paired diffusion surrogate below. |

The additional term is \(-\sigma(2n)^{-1}\sum_i\langle \xi_i,z_i+z_i^\prime\rangle\). For each coordinate the vector of noises across observations is a Gaussian draw with covariance \(K_{ij}=\exp[-\|a_i-a_j\|^2/(2h^2)]\), with detached anchors \(a_i=(z_i+z_i^\prime)/2\). Both views receive the same direct perturbation. Each image domain used a training-only pilot (seed 17) to fix bandwidth \(h\) and noise scale \(\sigma\). The native alignment and a variance-adjusted diagnostic are saved. For the uniform target, the diagnostic multiplies native alignment by three to account for coordinate variance \(1/3\). Training used native alignment.

| Pilot domain | Base | Bandwidth | Noise scale |
| --- | --- | --- | --- |
| cifar10 | Vertex | 0.048763 | 0.0022731 |
| cifar10 | Continuous | 0.041232 | 0.001374 |
| shapes-A | Vertex | 2.8507 | 0.022746 |
| shapes-A | Continuous | 1.5913 | 0.0060182 |
| shapes-B | Vertex | 2.725 | 0.018563 |
| shapes-B | Continuous | 1.7021 | 0.0062544 |

**CIFAR-10 data and readouts.** All 50,000 official training images were eligible. Each view used a random resized crop (scale 0.2–1), horizontal flip, color jitter and random grayscale. Frozen evaluation used clean, normalized images. Both linear probes used training-feature standardization and a ridge least-squares classifier with an unpenalized intercept (penalty 0.001). kNN used cosine similarity and unweighted votes among 20 training neighbors. Per-image CIFAR predictions were not saved by the original evaluator. Per-seed metrics, configurations and weights are available for reevaluation.

**Gaussian Shapes3D.** The source contains 480,000 RGB images at 64×64 resolution on a grid of 10 floor hues, 10 wall hues, 10 object hues, 8 scales, 4 shapes and 15 orientations. Six independent standard Gaussian draws pass through the normal CDF and are quantized into factor levels, giving uniform discrete marginals before restriction. Training samples with replacement. Each paired view multiplies the same RGB image by an independent achromatic gain from 0.9 to 1.0. Restricted training rejects the zero-based (object hue, shape) pairs (0,0), (1,1), (2,2), (3,3), (4,0), (5,1), (6,2) and (7,3). Full support describes eligibility across combinations.

**Evaluation controls.** A fixed plan per Shapes3D protocol (seed 706) specifies 12 calibration and 12 separate test sweeps per factor. Maximum-weight one-to-one matching uses row-normalized mean absolute coordinate changes over pairs of levels. The probes fit 2,048 configurations and test on 2,048 disjoint configurations. On restricted models, probes and interpolation use only eligible combinations. Only composition directly evaluates withheld targets. For each of 12 fixed backgrounds the gallery spans all 40 hue–shape pairs. A distance tie within \(10^{-9}\) shares credit. The same final Shapes3D weights supply the geometry and composition evaluations.

## Handoff files

The main ZIP includes this offline HTML report, Markdown, tables, plots, raw measurements, evaluation plans and source. The companion checkpoint ZIP contains the 45 final model states. Its paths match the checkpoint column of the run index. The original CIFAR-10 and Shapes3D image datasets are required only to run the frozen models on images.

| Start here | Contents |
| --- | --- |
| [Per-seed measurements](../results/coupled/image_diffusion_report/tables/per_seed.csv) | One row per training run. CIFAR accuracy is in percentage units. Shapes3D accuracies and retrieval rates are fractions in source files. Blank cells denote inapplicable or undefined metrics. |
| [Method summaries](../results/coupled/image_diffusion_report/tables/method_summary.csv) · [All paired differences](../results/coupled/image_diffusion_report/tables/all_pairwise_deltas.csv) | Mean, sample SD and contributing seed count for every metric. In the paired file each value is comparison minus base, within domain and seed. |
| [Training curves](../results/coupled/image_diffusion_report/tables/training.csv) · [Run index](../results/coupled/image_diffusion_report/tables/runs.csv) · [Checkpoint checksums](../results/coupled/image_diffusion_report/tables/checkpoints.csv) | Steps, native alignment, regularizer, diffusion, spread, cumulative training seconds and available kernel diagnostics. Checkpoint file names, sizes and SHA-256 hashes. |
| [Interpolation](../results/coupled/image_diffusion_report/tables/interpolation.csv) · [Factor scores](../results/coupled/image_diffusion_report/tables/shape_factor_probes.csv) · [Response matrices](../results/coupled/image_diffusion_report/tables/response_matrices.csv) · [Composition](../results/coupled/image_diffusion_report/tables/composition.csv) | Per-factor, per-operator and per-coordinate quantities with counts and assignments. |
| [Example CIFAR raw evaluation](../results/coupled/image_diffusion_report/raw/runs/cifar10/M2/seed-0/metrics.json) · [Example Shapes3D raw evaluation](../results/coupled/image_diffusion_report/raw/runs/shapes-B/M0/seed-0/metrics.json) | Under `raw/runs/<domain>/<method>/seed-<seed>/` each run has `config.json`, `metrics.json` and `training.json`. Shapes3D also has assignment, response and split JSON, per-level `sweeps.csv`, per-path `interpolation.csv`, individual `composition.csv` trials, images and NumPy examples. |
| [Analysis script](../results/coupled/image_diffusion_report/analysis.py) | From the unpacked main folder, run `python analysis.py` with NumPy and Matplotlib. It verifies all 45 configurations, common evaluation plans and pilot settings, recomputes per-factor path and per-target retrieval summaries from raw rows, and regenerates tables and analysis figures on CPU. |
| [Initial source](../results/coupled/image_diffusion_report/source/5d37e09.tar.gz) · [CPU fallback revision](../results/coupled/image_diffusion_report/source/eff955e.tar.gz) · [Safeguarded revision](../results/coupled/image_diffusion_report/source/166922f.tar.gz) | Source snapshots for the three recorded commits. Their counts are 15, 12 and 18 runs. All 18 diffusion runs used the safeguarded solver. Elapsed times include the implementation used for that run and exclude frozen evaluation. |
