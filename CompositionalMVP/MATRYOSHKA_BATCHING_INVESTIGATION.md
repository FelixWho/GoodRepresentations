# Matryoshka seed batching performance check

Disposition: keep the canonical independent-seed campaign runner. The tested
batching alternatives did not achieve a useful throughput improvement on this
machine and are not admitted to the scientific campaign.

Only disposable synthetic inputs and freshly initialized models were used.
No campaign observations, semantic labels, trained checkpoints, or scientific
outcomes informed this decision. The source utility is
`matryoshka_batch.py`; neither the core model nor the campaign runner imports it.

Environment: isolated Python 3.13, PyTorch 2.8.0, macOS 14, two CPU threads.
Performance fixtures use five independent model parameter states, 32 observations
per model, input width 3,072, five warmup steps and 20 measured steps. These are
engineering fixtures, not the campaign's required profiling measurements.

| Implementation | Device | Seconds per five-seed step | Seconds per seed step |
|---|---|---:|---:|
| Canonical independent execution, parent measurement | MPS | 0.06736, estimated as five individual steps | 0.01347 |
| Functional call and vectorized gradients | MPS | 0.07841 | 0.01568 |
| Explicit batched forward and ordinary summed-loss autograd | MPS | 0.11402 | 0.02280 |
| Functional call and vectorized gradients | CPU | 0.06713 | 0.01343 |
| Canonical independent execution, parent measurement | CPU | 0.07754, estimated as five individual steps | 0.01551 |

Each seed has distinct parameters and optimizer moment coordinates. Losses are
summed across the seed axis for ordinary autograd, preserving each independent
model's gradient magnitude. Projection invokes the canonical per-model L1
projection. There is no gradient or parameter averaging across seeds.

Two-step numerical fixtures with matched explicit noise compare against
independent canonical execution. On MPS the functional variant had maximum loss
error zero, gradient error below 1.9e-9, and post-projection parameter error below
3.2e-7. The explicit batched variant had maximum loss error 1.2e-7, gradient error
below 5.6e-9, and parameter error below 3.8e-7. CPU functional comparisons had
gradient error below 3.8e-9 and parameter error below 6.0e-7. These small differences
are consistent with different floating-point matrix multiplication orders; the
checks do not establish bitwise trajectory identity.

The GPU variants were slower than independent execution. The CPU vectorization
gain over individual CPU steps was only about 1.15 times and did not improve on
the canonical GPU throughput. This does not justify adding a second checkpoint,
random-number-stream and optimizer-state implementation to the campaign.
