# Blockwise Gaussianization experiments

| Folder | Question |
| --- | --- |
| [exp1_contract](exp1_contract/) | Do representations of linearly mixed Laplace data satisfy the blockwise Gaussian contract more efficiently? |
| [exp2_cifar](exp2_cifar/) | How do four regularizers compare on frozen CIFAR-100 features? |
| [exp4_ablations](exp4_ablations/) | Which constraints, block widths and covariance strengths account for differences? |

The [experiment protocol](docs/protocol.md) covers selection, evaluation and run artifacts.

From the repository root, use a CUDA-enabled PyTorch environment with a matching torchvision build, SciPy and Matplotlib. List the configurations without training or downloading data:

```bash
python -m blockwise.exp1_contract.run plan
```

To run a complete study later, choose one of the three module names above (for example, `blockwise.exp2_cifar.run`). Use the same arguments at each stage:

```bash
set -e
study=blockwise.exp1_contract.run
for budget in steps time; do
    python -m "$study" train  --budget "$budget"
    python -m "$study" test   --budget "$budget"
    python -m "$study" report --budget "$budget"
done
```

Use `train --index N` to distribute entries from a plan. Use `--seeds 0 1 2` for exploration or supply ten or more distinct seeds for final estimates. Results default to each experiment's ignored `results/` folder. To reproduce a single run, use `train --config /path/to/config.json --output /new/results` from the recorded source revision.
