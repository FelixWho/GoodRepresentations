# Factor responses in the original Experiment 2 encoders

Run from the repository root on CPU:

```bash
python -m hypercube.exp2_factorization.factor_response
```

The evaluator reads the Experiment 2 run IDs in `hypercube/results/exp2_factorization/per_seed.csv` and loads the matching `runs/<id>/encoder.pt` and `result.json` from `hypercube/results/`. It uses the two settings behind the original factor-recovery comparison, full SIGReg at 0.08 and vertex attraction plus moment matching at 4. The representation is the continuous four-dimensional output of the encoder’s last linear layer, the input to the original `factor_scores` evaluation.

Each seed requires a trusted original input snapshot in `hypercube/results/exp2_factorization/inputs/seed-N.pt` or a directory supplied via `--inputs`. Each snapshot is a PyTorch dictionary containing `seed`, `geometry="easy"`, and the training `commit`, plus one of:

- `states` of shape (16, 4) and their corresponding `clean` observations of shape (16, 32).
- Original `A` of shape (32, 4), `B` of shape (32, 6), and `alpha=0.15`. Columns of `B` correspond to factor pairs AB, AC, AD, BC, BD, CD.

The historical trainer archived the encoders and seeds. Its outputs contain no generator matrices or clean input tensors. Supply these only from a source with known provenance. The evaluator lists missing or unusable artifacts by seed and evaluates the remaining complete pairs.

For each clean state, flip one factor and take the absolute change in each continuous output. Average the 16 changes, then divide each row by its sum. Enumerating all 24 one-to-one coordinate assignments gives the maximum mean diagonal share. Ties use the first lexicographic assignment. A row sum at or below \(10^{-6}\) in embedding units is marked negligible and the run’s score is undefined.

The `hypercube/results/factor_response/` directory contains one figure with a side-by-side comparison for each seed, a CSV with raw responses, totals and assignments in original coordinate order, and a report with per-seed scores and their interpretation. Means and sample standard deviations use the same paired seeds for both methods.
