# Blockwise Gaussianization experiments

| Folder | Question |
| --- | --- |
| [exp1_contract](exp1_contract/) | Do representations of linearly mixed Laplace data satisfy the blockwise Gaussian contract more efficiently? |
| [exp2_cifar](exp2_cifar/) | How do four regularizers compare on frozen CIFAR-100 features? |
| [exp3_imagenet100](exp3_imagenet100/) | Does pure blockwise SIGReg preserve frozen-backbone accuracy on ImageNet-100? |
| [exp4_ablations](exp4_ablations/) | Which constraints, block widths and covariance strengths account for differences? |
| [exp5_imagenet100_blocks](exp5_imagenet100_blocks/) | How does ImageNet-100 accuracy vary across SIGReg block widths 4, 8, 16 and 128 at seed 0? |
| [CIFAR-10 block sizes](../experiments/regularizers/README.md#run-the-19-experiments) | How do block sizes 4 and 8 affect frozen probe accuracy with a 32-coordinate projector? |
| [Shapes3D factor sweeps](../experiments/shapes3d_sweeps/README.md) | Which factors move the learned 4- or 8-coordinate blocks in a 64-coordinate projector trained on the full grid? |

The [experiment protocol](docs/protocol.md) covers selection, evaluation and run artifacts.

The [ImageNet-100 block-size handoff](docs/imagenet100_block_sizes.md) specifies two new seed-0 runs and the accuracy curve they complete.

From the repository root, use a CUDA-enabled PyTorch environment with a matching torchvision build, SciPy and Matplotlib. List the configurations without training or downloading data:

```bash
python -m blockwise.exp1_contract.run plan
```

Experiment 1 trains each model once. The report uses the same checkpoints to plot Gaussianity and alignment against both steps and elapsed time.

```bash
set -e
study=blockwise.exp1_contract.run
for stage in train test report; do
    python -m "$study" "$stage"
done
```

Use `train --index N` to distribute entries from a plan. Use `--seeds 0 1 2` for exploration or supply ten or more distinct seeds for final estimates. Results default to each experiment's ignored `results/` folder. To reproduce a single run, use `train --config /path/to/config.json --output /new/results` from the recorded source revision.
