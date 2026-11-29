# Experimental protocol

## Design

Each step uses two noisy or augmented views. The objective is mean squared deviation from the views' per-sample mean plus the weighted regularizer. Full and blockwise SIGReg share the sliced characteristic-function implementation and split **256 total directions** evenly among blocks. The covariance variant adds `mu` times the average squared sample covariance over ordered cross-block coordinate pairs, with denominator `B(B-1)b²`. The moments baseline uses mean squared coordinate means and mean squared entries of the covariance error, each with its own coefficient. Statistics are computed separately per view.

All configurations use Adam with constant learning rate 0.001 and batches of 256 by default. Model initialization, minibatches, evaluation and projections use paired seeds across methods. A separate fixed split seed controls the data-generating matrix, validation split, held-out samples, metric directions and label subsampling. Each dataset uses a fixed evaluation sample throughout training so changes over time reflect changes to the encoder.

Experiment 1 uses a single fixed-step training grid. Experiments 2 and 4 support separate step and time budgets. Step budgets use 2,000 synthetic updates or 100 CIFAR epochs. The time-budget settings for Experiments 2 and 4 are 60 seconds for synthetic data and 3,600 seconds for CIFAR. Each run records the realized step count, elapsed training time including data delivery and device synchronization, training-only peak allocated GPU memory, and four validation checkpoints. Evaluation and reporting time are excluded.

## Experiment 1

Train each model for 2,000 steps. At steps 500, 1,000, 1,500 and 2,000 record elapsed training seconds, within-block Gaussianity errors and held-out view-alignment loss. Use these same observations for both horizontal axes. The time plots show measured durations at each checkpoint; compare methods only over the time range both reached.

Inspect alignment alongside Gaussianity at each dimension and regularizer strength. The paired-checkpoint table reports both methods for the same seed, strength and step. It flags alignment as comparable when the larger held-out loss is within 5% of the smaller. This is a descriptive tolerance for interpreting the curves. Report the actual losses and describe the trade-off where they differ. A shared upper bound on alignment during model selection alone does not establish a matched comparison.

The 128-dimensional synthetic source is a vector of independent, unit-variance Laplace draws. A fixed orthogonal mixer rotates scales linearly spaced from 0.5 to 2. Each view adds independent Gaussian noise with standard deviation 0.1. A two-layer GELU MLP maps observations to 16, 32, 64 or 128 dimensions. Validation and test use separate random streams from the same source. The first noisy view supplies held-out embeddings; both views supply held-out alignment.

All models are evaluated using the same partition of width eight. The sliced Wasserstein-2 estimate uses standard normal midpoint quantiles, independent evaluation directions and the root mean squared transport error over directions and quantiles within each block. Gaussian-kernel MMD² uses an empirical, biased estimator at bandwidths of 0.5, 1 and 2 times the square root of block width. The covariance error is the Frobenius norm of the sample covariance minus identity divided by the square root of block width. Errors are averaged over blocks. Independent Gaussian samples of identical size go through the same metrics and reference draws to estimate each error floor. For covariance heatmaps the report uses the first paired seed and a common signed color scale.

## Experiment 2

CIFAR-100 uses a fixed stratified split of 45,000 training and 5,000 validation images. The official 10,000 test images are scored in the test stage. Pretraining uses the 45,000-image split, with random resized crops, horizontal flips, color jitter and grayscale applied independently to each view. Labels are used for splitting and downstream probes. The encoder is a CIFAR-stem ResNet-18 with a two-layer projection MLP and output width 128.

Frozen features from clean images are evaluated at the backbone and projection head, separately. The primary probe is a multiclass ridge least-squares linear classifier trained on standardized training features with an unpenalized intercept. The fixed ridge coefficient is 0.01 for the mean loss. kNN uses cosine similarity, 20 neighbors and unweighted votes. Few-label probes use 450, 4,500 and 45,000 labels. The smaller budgets have three seeded stratified draws each; raw repeat scores and their within-run means are saved. The full-label probe is evaluated at intermediate checkpoints. All probes and projection-space Gaussianity diagnostics are evaluated at the final checkpoint. The training images, labels and preprocessing for the feature bank remain identical across methods.

## Selection and ablations

Each method has three candidate settings. SIGReg weights are 0.01, 0.05 and 0.2. The four-method comparison uses covariance strength 1 for the covariance variant. The moment baseline tests three (mean, covariance) coefficient pairs: (0.5, 25), (1, 100), (2, 400). Selection averages validation scores across all requested seeds, separately per dataset, dimension and budget. CIFAR selection maximizes final backbone full-label linear accuracy. Synthetic selection minimizes final within-block SW2 subject to mean held-out alignment at most 0.01. If all candidates exceed the cap, the smallest excess takes priority. The full validation grid includes alignment and Gaussianity for inspecting this choice.

Experiment 4 reuses both pipelines at width 128. The four-method comparison tunes each method. In the block-size and covariance-strength curves, the Gaussianity weight is held at the value selected for pure blockwise training at width eight. A single run can therefore serve several comparisons. Block sizes are 4, 8, 16, 32, 64 and 128. Covariance strengths are 0, 0.1, 0.3, 1 and 3. Native-block and fixed-width-eight Gaussianity errors are both reported. Cross-block covariance and covariance-spectrum entropy effective rank describe the representation and do not enter model selection.

## Artifacts

Each run saves its full configuration, commit, relevant library versions, source snapshot and fingerprint, timestamps, training/validation metrics and final encoder weights. Checkpoint selection uses the final training state for every candidate. The test stage fixes the validation-selected configurations before evaluating them. Each report includes the validation grid, selection, per-seed test scores, a comparison table and plots. Intervals are two-sided 95% Student-t intervals across independently trained seeds, using one value per seed. A single-seed run has no interval. Few-label repetition scores are nested within a training seed.

Use the same grid flags for training, testing and reporting. `--dataset` can restrict Experiment 4 to one dataset. A completed training run is reused with the same configuration and source fingerprint. Move an interrupted run directory aside before retrying that entry. The synthetic benchmark generates samples locally. CIFAR data is downloaded to `data/` on first use.
