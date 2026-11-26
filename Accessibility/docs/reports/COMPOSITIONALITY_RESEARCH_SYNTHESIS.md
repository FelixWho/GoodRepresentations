# Compositionality research synthesis

Completed: D1/D2/D3/D5 each have 24 main seeds; D4 has three. All smoke checks and Slurm jobs succeeded.

This is a retained summary of the generated report. Detailed links require local artifacts.
Prespecified tracks use separate assumptions and statistical units.

- D1: [INFORMATION_PRESERVATION_RESULTS](../../results/parallel_tracks_v1/D1/confirmation/INFORMATION_PRESERVATION_RESULTS.md)
- D2: [FACTOR_FREE_COMPOSITIONALITY_RESULTS](../../results/parallel_tracks_v1/D2/confirmation/FACTOR_FREE_COMPOSITIONALITY_RESULTS.md)
- D3: [MULTIFUNCTION_COMPOSITIONALITY_RESULTS](../../results/parallel_tracks_v1/D3/confirmation/MULTIFUNCTION_COMPOSITIONALITY_RESULTS.md)
- D4: [REAL_DATA_COMPOSITIONALITY_RESULTS](../../results/parallel_tracks_v1/D4/confirmation/REAL_DATA_COMPOSITIONALITY_RESULTS.md)
- D5: [KERNEL_COMPOSITIONALITY_RESULTS](../../results/parallel_tracks_v1/D5/confirmation/KERNEL_COMPOSITIONALITY_RESULTS.md)

## 1. Does JEPA preserve the required information?

With 16,384 noiseless diagnostic examples, largest-network absent-pair MSE:

| Input | MSE [95% CI] |
|---|---|
| observations | 0.045368 [0.034651, 0.056085], n=24 |
| jepa_raw | 0.23486 [0.19021, 0.27951], n=24 |
| jepa_dsreg | 0.2352 [0.19037, 0.28003], n=24 |
| jepa_higher | 0.23448 [0.18979, 0.27917], n=24 |
| ica | 0.39458 [0.33163, 0.45753], n=24 |

Raw JEPA minus raw observations: 0.18949 [0.14658, 0.23241], n=24. Finite-reader performance gives attainable upper bounds on optimal risk. A remaining gap cannot distinguish irreversible loss from inadequate capacity/data/optimization. Consult factor/function curves and the validation-selected envelope before attributing the interaction gap to factor recovery.

## 2. Are disentangled coordinates necessary?

The full quadratic linear-mixing invariance control is enforced before each D2 worker completes. This establishes the intended algebraic accessibility control, conditional on invertible linear mixing. For nonlinear generating targets, projected-shared minus fixed-tanh MSE on raw JEPA at128 labels: 0.010222 [-0.086157, 0.1066], n=24. A learned projection may itself recover factor-aligned directions; a good result alone would not prove that its internal computation avoids disentanglement. Full quadratic spaces need not suffice under nonlinear mixing.

## 3. Does local multi-function coverage predict recovery?

Primary r=3 rank-deficient minus well-covered worst-target population risk: 5.7037e-05 [-0.001249, 0.0013631], n=24.
This compares function-space worst directions, separately from finite-label MSE. Coverage, dictionary approximation and quadrature sensitivity must be read together; the known conditional projection theorem does not guarantee that the finite moment estimator reaches the required optimum.

## 4. Does the approach transfer to established images?

Shapes3D projected-shared minus observation-selected fixed15, at128 labels: held-out combinations -0.021833 [-0.11461, 0.070946], n=3; IID -0.014641 [-0.082678, 0.053397], n=3. Three seeds describe one proof-of-concept dataset and fixed task family. They do not establish cross-dataset transfer or interactions absent from image generation. SmallNORB and MPI3D remain unrun.

## 5. Do learned kernels improve compact accessibility?

Learned RBF minus original shared moments at128 labels: oracle 0.040361 [0.028645, 0.052077], n=24; higher-order JEPA 0.032053 [0.012862, 0.051245], n=24. The oracle practical threshold is0.002 MSE; the paired upper endpoint must also be below zero. Matérn and large kernel-ridge references are secondary, and universal kernel approximation is not a new theorem.

The synthetic guarantees remain conditional on coordinate structure, function sharing, local coverage and bounded downstream readouts. These experiments test which assumptions can be weakened; they do not establish a general-purpose guarantee for self-supervised representations. Missing tracks or failures above remain incomplete rather than evidence for a negative scientific conclusion.
