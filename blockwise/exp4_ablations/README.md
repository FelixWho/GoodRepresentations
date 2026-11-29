# Experiment 4 · Distributional constraint ablations

Which constraints contribute to Gaussianity on synthetic data and downstream accuracy on CIFAR-100? At embedding width 128, we compare four regularizers, sweep block widths from 4 to 128, and vary the cross-block covariance penalty from 0 to 3.

Each sweep holds the Gaussianity weight fixed. We report Gaussianity both at the trained block width and at a common width of eight. Cross-block covariance and effective rank describe the representations. [Protocol](../docs/protocol.md#selection-and-ablations)
