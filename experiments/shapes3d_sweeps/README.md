# Shapes3D factor sweeps for blocks and coordinates

Train a projector on correlated Shapes3D pairs. Freeze it, sweep one factor at a time, and measure how far each block moves. The main result is `test_response.csv`, with one row per trained block and one column per factor. The PNG shows the same raw values.

## Run on a pod

Run from the root of the `GoodRepresentations` checkout in a CUDA-enabled PyTorch environment with matching torchvision. Install the data and plotting dependencies if needed.

```bash
python -m pip install numpy scipy h5py matplotlib
```

Prepare the [official Shapes3D data](https://github.com/google-deepmind/3d-shapes) once. The default cache, `common/datasets/shapes3d/data/`, needs about 5.5 GiB for the prepared pixels. If you already have a converted dataset, skip preparation and pass its directory with `--data`.

```bash
curl -fL --retry 3 https://storage.googleapis.com/3d-shapes/3dshapes.h5 -o /tmp/3dshapes.h5
python -m common.datasets.shapes3d /tmp/3dshapes.h5
```

### Train all five configurations

The five runs use the same seed-0 training pairs and evaluation sweeps, with 2,000 Adam updates, learning rate 0.001, and batch size 128.

```bash
python -m experiments.shapes3d_sweeps.run --method blockwise --dim 128 --block-size 8 --seed 0
python -m experiments.shapes3d_sweeps.run --method blockwise --dim 128 --block-size 16 --seed 0
python -m experiments.shapes3d_sweeps.run --method vertex --dim 6 --seed 0
python -m experiments.shapes3d_sweeps.run --method vertex --dim 24 --seed 0
python -m experiments.shapes3d_sweeps.run --method continuous --dim 6 --seed 0
```

Both blockwise runs use 128 projector coordinates and 256 random slices per update. Width 8 gives 16 blocks with 16 slices each. Width 16 gives 8 blocks with 32 slices each. Training uses view-to-centroid MSE plus 0.05 times blockwise SIGReg. Use `--seed` for another training replicate. If the pod has limited DataLoader shared memory, use `--workers 0`.

Each hypercube coordinate is scored separately. The 24-coordinate vertex run tests whether several bits specialize in different levels of one factor. Its alignment loss uses the usual sum over coordinates, so equal per-coordinate movement gives four times the alignment penalty of the 6-coordinate run.

## Measurement

- The sampler uses full-support protocol A with OU correlation `0.95`, conditioned on both views falling outside the evaluation panels. The model receives only pixels. Known factors define the held-out evaluation interventions.
- For each of six factors, 32 calibration sweeps and 32 test sweeps cover all its levels while holding the other five factors fixed. The exact scene IDs are saved in `sweeps.json`. Both panels are fixed across methods and training seeds.
- Within each sweep, average the squared Euclidean distance between block vectors over every distinct unordered pair of levels. Average those distances equally across backgrounds. The metric includes changes of direction within a block and is invariant to rotations inside that block.
- Read across a row to see which factor moves the block most. Read down a column to see where the movement goes. `test_factor_share.csv` divides each entry by its column total. Inspect the raw magnitude alongside the share, especially for a weak response. A zero-total column has undefined shares.
- `selected_blocks.csv` picks a block independently for each factor on calibration scenes and reports that block's raw movement and share on test scenes. A tied or zero calibration maximum is left unassigned. Several factors can choose the same block. Concentrated movement measures sensitivity; recovering a factor's value from the block is a separate question.

Results go to `experiments/shapes3d_sweeps/results/<method>-d<dim>-b<width>/seed-<seed>/`, including the encoder and configuration. Rerunning the same command re-evaluates the completed checkpoint. For a quick pipeline check use `--steps 2 --batch-size 8 --output /tmp/shapes3d-smoke`. Use a separate output root when changing the training budget.
