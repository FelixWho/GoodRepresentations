# Experiment 2 · CIFAR-100 downstream performance

Does relaxing full Gaussianity improve the usefulness of image features? We pretrain the same ResNet-18 with full SIGReg, blockwise SIGReg, blockwise SIGReg plus a cross-block covariance penalty, and global moment matching.

The primary outcome is frozen-backbone linear-probe accuracy on CIFAR-100. We also compare kNN, few-label accuracy, projection-head features and training cost. Validation accuracy selects each method’s regularization strength before test evaluation. [Protocol](../docs/protocol.md#experiment-2)
