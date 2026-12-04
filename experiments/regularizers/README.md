# Five regularizers on CIFAR-10 and Gaussian Shapes3D

The current campaign has 19 seed-0 runs, seven on CIFAR-10 and twelve on Gaussian Shapes3D. All runs use 10 epochs, batch size 128, the archived ResNet-18 image encoder, a 512-unit ReLU projector, and Adam at a constant learning rate of 0.001.

| Dataset | Images per epoch | Output coordinates | Updates in 10 epochs | Training views |
| --- | ---: | ---: | ---: | --- |
| CIFAR-10 | 50,000 | 32 | 3,910 | Two independent archived crops and color transforms of each source image. The last batch of each epoch has 80 images. |
| Gaussian Shapes3D | 480,000 draws with replacement | 64 for blockwise Gaussian, 6 for all other scheduled runs | 37,500 | Draw a Gaussian latent and its OU partner with correlation 0.95. Map each through the CDF to the full factor grid and load the two original 64×64 renders. |

The [factor-sweep experiment](../shapes3d_sweeps/README.md) uses the same OU pairs, training budget and evaluation sweeps. Both sample the whole 480,000-scene grid with replacement. Discretization can map the two views to the same render. Factor labels and CIFAR classes enter only the evaluations.

| CLI method | Regularizer | CIFAR-10 / Shapes3D settings |
| --- | --- | --- |
| [sigreg_full](../../common/sigreg.py) | Full-vector SIGReg | 256 directions on either dataset |
| [kwise2](../../kwise2/loss.py) | Overlapping pairs of original coordinates | 32 fresh pairs × 8 directions / all 15 pairs × 16 directions |
| [interaction](../../interaction/loss.py) | Raw moments of four coordinates and their six pair products | 64 fresh groups / all 15 groups |
| [energy](../../energy/loss.py) | Squared radius, joint block-energy fractions and within-block moments | 4 blocks of 8 / 3 blocks of 2, with 32 allocation directions |
| [conditional](../../conditional/loss.py) | Full SIGReg on learned triangular quadratic innovations, plus marginal raw-coordinate moments | 256 directions, conditional variance in `[0.25, 1]` |
| [block_local_proxy](../../block_local_proxy/loss.py) | One next-view predictor per block and SIGReg within each block | 4 blocks × 64 directions / 3 blocks × 85 directions, `action_dim=0` |

The loss is the base term plus 0.05 times the regularizer. The base term is view-to-centroid MSE for the first five rows. The block-local proxy uses one quarter of the view-2 prediction MSE and trains on static views. Each predictor sees only its own block. Random directions are shared across views. Sampling uses separate generators for data (seed 1000, increased by 10,000 per epoch), coordinate groups (2000), projections (3000), and energy references (3000).

The four blockwise Gaussian runs use view-to-centroid MSE plus 0.05 times blockwise SIGReg. Each run splits 256 random directions equally across its blocks. For CIFAR-10, `blockwise_b4` uses 8 blocks with 32 directions each and `blockwise_b8` uses 4 blocks with 64 directions each. For Shapes3D, block sizes 4 and 8 give 16 and 8 blocks with 16 and 32 directions each, respectively.

Both datasets accept `dsr` (order 2), `dsr3` and `dsr4` with the same
view-to-centroid alignment. The order selects how many Gaussian moments to
match. All three average over projection directions analytically.
See the [standalone loss](../../dsr/loss.py).

## Prepare the data

Run from the repository root with PyTorch and matching torchvision installed. The evaluation and conversion dependencies are NumPy, SciPy, scikit-learn, matplotlib, and h5py.

```bash
python -c 'from torchvision.datasets import CIFAR10; CIFAR10("data", download=True)'
python -m common.datasets.shapes3d /path/to/3dshapes.h5
```

The Shapes3D conversion is needed only once. It uses the [official HDF5](https://storage.googleapis.com/3d-shapes/3dshapes.h5). To use an existing cache, pass `--data` with the CIFAR root or the directory containing Shapes3D's `images.npy` and `manifest.json`.

## Run the 19 experiments

```bash
reg_out=experiments/regularizers/results/10-epochs-ou-full-grid
sweep_out=experiments/shapes3d_sweeps/results/10-epochs-ou-full-grid

for dataset in cifar10 shapes3d; do
  for method in kwise2 interaction energy conditional block_local_proxy; do
    python -m experiments.regularizers.run "$dataset" "$method" --output "$reg_out"
  done
done
python -m experiments.regularizers.run shapes3d sigreg_full --output "$reg_out"

python -m experiments.regularizers.run cifar10 blockwise_b4 --output "$reg_out"
python -m experiments.regularizers.run cifar10 blockwise_b8 --output "$reg_out"
python -m experiments.shapes3d_sweeps.run --method blockwise --dim 64 --block-size 4 --output "$sweep_out"
python -m experiments.shapes3d_sweeps.run --method blockwise --dim 64 --block-size 8 --output "$sweep_out"

for method in vertex continuous; do
  python -m experiments.shapes3d_sweeps.run --method "$method" --dim 6 --output "$sweep_out"
  python -m experiments.shapes3d_sweeps.run --method "$method" --dim 6 --sigreg-alignment --output "$sweep_out"
done
```

Each invocation runs one configuration on a single GPU. For example, `python -m experiments.regularizers.run shapes3d conditional` trains just that model. Use `--output DIR` to choose a results root and `--workers 0` for single-process loading. Keep the worker count fixed across methods to match augmentation streams.

## Outputs

The regularizer runner writes under `<output>/<dataset>/<method>/seed-0/`. The Shapes3D sweep runner writes under `$sweep_out` as described in the factor-sweep handoff. Use a fresh output root for the OU Shapes3D runs. The regularizer runner checks protocol metadata before reusing a checkpoint. Its final `epoch-10.pt` contains the encoder, the method's learned parameters, the configuration and final training diagnostics. Repeating a completed command loads that checkpoint and runs the evaluation. Every Shapes3D reader validates the cached array against the expected 480,000 × 64 × 64 × 3 shape and uint8 dtype when opening it.

`training.json` records sample-weighted mean base and unweighted regularizer losses per epoch. It also records each coordinate's standard deviation on that epoch's last training batch, computed within each view and averaged across views.

For a completed run, `metrics.json` records population standard deviation per coordinate on frozen projector outputs in evaluation mode. It uses the 10,000 clean CIFAR-10 test images or the 2,048 Shapes3D probe-test scenes. All-zero spread gives status `collapsed`. If the largest coordinate standard deviation is positive and at most `0.001`, status is `near_collapse`. This threshold is a diagnostic relative to unit standard deviation. The full vector is available for inspecting individual coordinates.

`<output>/summary.csv` gives one row per run with completed epochs, losses, mean coordinate standard deviation, its source, and the main downstream scores. A nonfinite loss, gradient, parameter, or Adam moment stops training before checkpoint creation. A failure row records the one-based `failed_epoch` and global `failed_step`, plus the losses and training-batch spread from the last completed epoch. If the first epoch failed, completed epochs is zero and the diagnostic fields are empty.

CIFAR-10 reports frozen-backbone and frozen-projector linear top-1 and cosine kNN@20 accuracy in percent. Shapes3D uses the same 32 calibration and 32 test backgrounds per factor as the block and hypercube sweeps. Movement is the mean squared coordinate change over all distinct level pairs, averaged over backgrounds. Calibration and test use disjoint scene IDs; both sets are eligible for unsupervised training.

`selected_blocks.csv` reports each factor’s independently chosen coordinate and its share of that factor’s movement on test sweeps. Each factor picks the coordinate with the largest mean squared movement on calibration sweeps. Several factors can pick the same coordinate. A tied or zero maximum leaves the factor unassigned. `selectivity` averages the test shares when all six are defined. The raw test movements are in `test_response.csv`.

Single-coordinate probes and composition swaps use those same assignments. When object hue has an assigned coordinate, the swap copies that coordinate from the hue source. The floor-hue control is available when floor hue picks a different coordinate.
