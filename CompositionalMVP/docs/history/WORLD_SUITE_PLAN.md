# Fixed plan for a representative small-world pilot

This suite covers seven qualitatively different dynamics families. It is a
stratified pilot, not an exhaustive or random sample of physical systems.

| World | What it tests | Hidden state size |
|---|---|---:|
| Linear rotation and decay | Linear control; preferred coordinates may be ambiguous | 3 |
| Two coupled springs | Smooth linear interactions | 4 |
| Three-species food chain | Multiplication between distinct populations | 3 |
| Cubic springs | Nonlinear self-effects as well as interactions | 4 |
| Coupled pendulums | Sine forces beyond polynomial operations | 4 |
| Two elastic particles in a box | Abrupt contact events | 4 |
| Lorenz dynamics | Chaotic, cross-variable dynamics | 3 |

The exact equations/parameters and state normalizations are in `worlds.py`.
Smooth systems use RK4; collisions use event times with energy conservation
checks. Each forecast spans 0.15 time units. This interval is longer than the
original Lorenz pilot's 0.02; these results are not a direct replication.

Two observation families are tested for every world:

- **Favorable (`cross`):** a random rotation of the hidden state coordinates and
  their pairwise cross-products. This deliberately suits the proposed algebra.
- **General nonlinear (`fourier`):** a random rotation of the state coordinates
  plus fixed sine features with random frequencies and phases (12 channels).
  The map retains all state information but is not restricted to the proposed
  polynomial algebra. This is still an artificial sensor, not natural imagery.

The target is a train-whitened next sensor reading, not a pretrained JEPA. No
factor labels are supplied to training. All methods use **five learned
coordinates for every world**, irrespective of the true state size. This is a
fixed capacity budget, not a learned variable count or exact-dimension oracle.

The fixed campaign is 7 worlds × 2 observation families × 3 methods × 3 paired
replicates = **126 fits**, at 4,000 optimizer steps each. Each replicate changes
the data, sensor mapping, and training initialization together. These sources
of variability are not separated in a full factorial design.

Methods: affine readouts of primitives/cross-products; a full quadratic readout
including self-squares; and a small neural decoder. Encoder architecture,
primitive budget, augmentation, batch size, learning rate, and step budget are
shared. Neural decoder size approximately matches the cross-product readout;
the full quadratic readout has more coefficients. Counts are recorded.
The sparsity penalty is omitted because the original one-weight ablation did
not help. No hyperparameter tuning on the new worlds or OOD test is planned.

There are 4,096 training transitions and 1,024 each for validation, ID test, and
OOD test. Training excludes a joint positive-sign combination of two selected
variables. OOD uses that combination while retaining individual value ranges.
For collisions the held-out pair is the two velocities; for spring/pendulum
systems it is the two positions/angles. Splits are by sampled initial states,
not train/test fragments of one trajectory. Normalization and whitening are
fit on training data only. Checkpoints use ID validation prediction loss only.

Primary outcomes, kept separate:

1. **Variable recovery:** fit a one-coordinate linear probe for each true next
   variable. Choose the coordinate assignment and fit coefficients using
   training data only; keep them fixed for both tests. Report ordinary R²,
   which can be negative. This is stricter than the previous pilot's separately
   rematched squared correlation and should not be compared numerically with it.
2. **Prediction on held-out combinations:** target NMSE and 20-step rollouts.
   Include full-sensor persistence and linear regression baselines. Error is
   normalized separately within each split; it is not a physical-unit error.

Interpretation: record per-world outcomes and all replicates, not only winning
worlds/seeds. A mean advantage >0.02 R² over both controls is a descriptive
recovery signal to investigate; it is not a significance test. Strong recovery
on a linear or symmetric system need not identify a unique physical coordinate
system. Good prediction does not establish causal mechanisms. A result that
depends strongly on the favorable sensor is a limitation of the objective,
even if it repeats across multiple dynamical systems.

Background for system choices: [Brunton et al. (2016)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4839439/)
uses linear/nonlinear oscillators and Lorenz dynamics for discovery benchmarks;
[OpenStax's pendulum treatment](https://openstax.org/books/university-physics-volume-1/pages/15-4-pendulums)
and [elastic collisions](https://openstax.org/books/physics/pages/8-3-elastic-and-inelastic-collisions)
give the physical building blocks. The coupled-world parameters here are our
chosen toy settings, not reproductions of those sources' experiments.
