# Experiment 1 · Gaussianity contract

Does regularizing eight-dimensional blocks bring their held-out distributions closer to a standard Gaussian than regularizing the whole embedding? We train identical encoders on noisy views of linearly mixed Laplace data, vary embedding width from 16 to 128, and give both methods the same total number of projection directions.

We compare sliced Wasserstein distance, kernel MMD and covariance error against Gaussian reference samples, alongside alignment and training time. [Protocol](../docs/protocol.md#experiment-1)
