# Experiment 1 · Gaussianity contract

Does regularizing eight-dimensional blocks bring their held-out distributions closer to a standard Gaussian than regularizing the whole embedding? We train identical encoders on noisy views of linearly mixed Laplace data, vary embedding width from 16 to 128, and give both methods the same total number of projection directions.

Each model trains once for 2,000 steps. Every 500 steps we measure within-block Gaussianity, held-out alignment and elapsed training time. The same checkpoints supply the step and time plots. Compare Gaussianity where the two methods have similar alignment; the report includes both losses for every paired checkpoint. [Protocol](../docs/protocol.md#experiment-1)

To generate the revised plots from an existing report, run `python -m blockwise.exp1_contract.checkpoints REPORT_FOLDER` from the repository root. This reads the saved `validation_grid.csv`.
