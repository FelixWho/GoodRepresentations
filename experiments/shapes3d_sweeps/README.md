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

### Original seven configurations

Each run uses **37,500 Adam updates at batch size 128**, or 4.8 million OU training pairs. This is 10 epochs of 480,000 pairs each. Pairs are sampled with replacement. All seven runs use seed 0, identical pairs and evaluation sweeps, and learning rate 0.001.

```bash
out=experiments/shapes3d_sweeps/results/10-epochs-ou-full-grid
python -m experiments.shapes3d_sweeps.run --method sigreg --dim 6 --seed 0 --steps 37500 --output "$out"
python -m experiments.shapes3d_sweeps.run --method sigreg --dim 128 --seed 0 --steps 37500 --output "$out"
python -m experiments.shapes3d_sweeps.run --method blockwise --dim 128 --block-size 8 --seed 0 --steps 37500 --output "$out"
python -m experiments.shapes3d_sweeps.run --method blockwise --dim 128 --block-size 16 --seed 0 --steps 37500 --output "$out"
python -m experiments.shapes3d_sweeps.run --method vertex --dim 6 --seed 0 --steps 37500 --output "$out"
python -m experiments.shapes3d_sweeps.run --method vertex --dim 24 --seed 0 --steps 37500 --output "$out"
python -m experiments.shapes3d_sweeps.run --method continuous --dim 6 --seed 0 --steps 37500 --output "$out"
```

Full SIGReg with 6 coordinates matches the embedding width of both 6-coordinate hypercube runs. Full SIGReg with 128 coordinates matches the two blockwise runs. All four Gaussian runs use view-to-centroid MSE plus 0.05 times the SIGReg penalty, with 256 random slices per update. Full SIGReg draws every direction in the entire embedding. Block width 8 gives 16 blocks with 16 slices each. Width 16 gives 8 blocks with 32 slices each. Use `--seed` for another training replicate. If the pod has limited DataLoader shared memory, use `--workers 0`.

Full SIGReg's sweep table reports one row per coordinate. For the 128-coordinate run, squared displacements add across coordinates, so summing consecutive groups of 8 or 16 rows of `test_response.csv` gives the same measurement used for a block of that width. The `b1` in the output directory denotes the evaluation width.

Each hypercube coordinate is scored separately. The 24-coordinate vertex run tests whether several bits specialize in different levels of one factor. Its alignment loss uses the usual sum over coordinates, so equal per-coordinate movement gives four times the alignment penalty of the 6-coordinate run.

### Six-coordinate hypercubes with lower alignment

These two runs use the same seed, OU pairs, 10-epoch budget, regularizer weights and evaluation panels as their original six-coordinate counterparts. The alignment weight is `1/24`. For two views in six dimensions, this gives the same alignment loss and gradient as full SIGReg's view-to-centroid MSE.

```bash
out=experiments/shapes3d_sweeps/results/10-epochs-ou-full-grid
python -m experiments.shapes3d_sweeps.run --method vertex --dim 6 --sigreg-alignment --seed 0 --output "$out"
python -m experiments.shapes3d_sweeps.run --method continuous --dim 6 --sigreg-alignment --seed 0 --output "$out"
```

Compare each method's `<method>-d6-b1-sigreg-alignment/seed-0/` results with its `<method>-d6-b1/seed-0/` results. The new checkpoints record the multiplier in `config.alignment_weight`.

## Measurement

- The sampler uses full-grid protocol A with OU correlation `0.95`. Every scene is eligible for either view, including calibration and test scenes. The model receives only pixels. Known factors define the evaluation sweeps.
- For each of six factors, 32 calibration sweeps and 32 test sweeps cover all its levels while holding the other five factors fixed. The exact scene IDs are saved in `sweeps.json`. Both panels are fixed across methods and training seeds.
- Within each sweep, average the squared Euclidean distance between block vectors over every distinct unordered pair of levels. Average those distances equally across backgrounds. The metric includes changes of direction within a block and is invariant to rotations inside that block.
- Read across a row to see which factor moves the block most. Read down a column to see where the movement goes. `test_factor_share.csv` divides each entry by its column total. Inspect the raw magnitude alongside the share, especially for a weak response. A zero-total column has undefined shares.
- `selected_blocks.csv` reports each factor's independently chosen block or coordinate and its movement and share on test scenes. Each factor picks the block or coordinate with the largest mean squared movement on calibration sweeps. Several factors can pick the same one. A tied or zero maximum leaves the factor unassigned.

Each run directory under `experiments/shapes3d_sweeps/results/10-epochs-ou-full-grid/` includes the encoder and configuration. The current protocol uses a separate output root from the earlier 15-epoch runs that excluded evaluation scenes. Rerunning a matching command re-evaluates the completed checkpoint. For a quick pipeline check use `--steps 2 --batch-size 8 --output /tmp/shapes3d-smoke`. Use a separate output root when changing the training budget.

Hypercube checkpoints record their regularizer weights in `config.weights`. Older hypercube runs omitted those weights, so the runner rejects those checkpoints on reuse. Their existing CSVs remain available. Use a fresh `--output` directory when training a replacement.
