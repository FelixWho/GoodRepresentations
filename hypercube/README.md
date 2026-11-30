# Hypercube regularization

The [three-experiment handoff](docs/three_experiments.md) summarizes the completed binary factorization and factor-response experiments and describes the [continuous-factor training and evaluation](exp3_continuous/).

## Original synthetic suite

| Experiment | Question |
| --- | --- |
| [1 · Contract](exp1_contract/) | Do all 16 sign patterns have similar occupancy? |
| [2 · Factorization](exp2_factorization/) | Does each coordinate recover an individual latent factor? |
| [3 · Locality](exp3_locality/) | How does that recovery change with the accuracy of the neighborhood graph? |

[Experimental protocol](docs/protocol.md) · [Factor-response evaluation of the frozen Experiment 2 encoders](docs/factor_response.md)

From the repository root, use `python -m hypercube.exp1_contract.run plan` to see the configurations. Substitute `run` for `plan` to train and report. The other two experiment modules have the same interface. The default suite shares identical runs across studies under `hypercube/results/runs/`. Each experiment has its own report directory under `hypercube/results/`. Use a separate `--output` directory for a different protocol.
