# Hypercube regularization

The [three-experiment results report](docs/three_experiment_results.md) covers binary factor recovery, factor flips on the same frozen encoders, and continuous factor recovery across four objectives. It includes losses, paired-seed results, figures, and links to raw measurements. The [protocol handoff](docs/three_experiments.md) records the experiment design.

The [coupled-diffusion suite](coupled/README.md) extends these comparisons to CIFAR-10 and Shapes3D, including controlled interpolation and seen/unseen composition. [Protocol and Phase 0 results](docs/coupled_diffusion.md)

[Experiment 1 results: Synthetic Factor Recovery with Diffusion](docs/synthetic_diffusion_results.md) covers all 40 synthetic runs and the five-seed paired comparisons.

[Experiments 2–4 results on CIFAR-10 and Shapes3D](docs/image_diffusion_results.md) covers all 45 image runs, with per-seed classification, factor recovery, interpolation and seen/unseen composition.

The [15-epoch hypercube handoff](docs/hypercube_15_epoch_results.md) compares full SIGReg, vertex hypercube and continuous hypercube across 27 image runs. It includes both checkpoints, paired seed results, raw evaluations and the earlier synthetic, locality and diffusion studies.

The [Shapes3D factor-sweep handoff](../experiments/shapes3d_sweeps/README.md) compares the response of individual hypercube coordinates and Gaussian blocks to the same factor changes.

## Original synthetic suite

| Experiment | Question |
| --- | --- |
| [1 · Contract](exp1_contract/) | Do all 16 sign patterns have similar occupancy? |
| [2 · Factorization](exp2_factorization/) | Does each coordinate recover an individual latent factor? |
| [3 · Locality](exp3_locality/) | How does that recovery change with the accuracy of the neighborhood graph? |

[Experimental protocol](docs/protocol.md) · [Factor-response evaluation of the frozen Experiment 2 encoders](docs/factor_response.md)

From the repository root, use `python -m hypercube.exp1_contract.run plan` to see the configurations. Substitute `run` for `plan` to train and report. The other two experiment modules have the same interface. The default suite shares identical runs across studies under `hypercube/results/runs/`. Each experiment has its own report directory under `hypercube/results/`. Use a separate `--output` directory for a different protocol.
