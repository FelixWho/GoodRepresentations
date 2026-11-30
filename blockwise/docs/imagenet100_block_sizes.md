# ImageNet-100 handoff: how does accuracy change with SIGReg block size?

Train two new **seed-0** models with block widths **4 and 16**. Reuse the completed seed-0 runs at widths 8 and 128. Width 4 doubles the current number of blocks from 16 to 32. Width 16 halves the current number of blocks to eight.

## Question and expected result

Does allowing a random projection to mix more coordinates during pretraining improve frozen-backbone classification accuracy? A projection at width 4 can see four coordinates of the 128-dimensional projector output. At width 128, it can see all of them and the objective is full SIGReg. Wider blocks can therefore detect dependencies that cross the narrower block boundaries.

Let \(A(b)\) be ImageNet-100 validation linear-probe top-1 accuracy after training at block width \(b\). The hypothesis is \(A(4)\leq A(8)\leq A(16)\leq A(128)\). Full SIGReg is the width-128 endpoint. Its downstream accuracy is an empirical reference, and a smaller block can outperform it.

| Coordinates per block | Number of blocks | Projections per block | Seed-0 action | Linear top-1 | kNN@20 top-1 | Training hours |
|---:|---:|---:|---|---:|---:|---:|
| 4 | 32 | 8 | Train | — | — | — |
| 8 | 16 | 16 | Reuse `blockwise-0` | 52.08% | 52.34% | 3.12 |
| 16 | 8 | 32 | Train | — | — | — |
| 128 | 1 | 256 | Reuse `full-0` | 57.60% | 59.72% | 2.85 |

## Fixed protocol

- **Data and training.** Use the existing CMC ImageNet-100 split, two independent 224-pixel crops, seed 0, 12 data workers, batch size 128 and 100 epochs (989 updates per epoch). Use the same ResNet-18 and \(512\to2048\to2048\to128\) projector, AdamW with learning rate and weight decay both \(0.0005\), one warmup epoch, then cosine decay. Match the original RTX 4090 environment for timing comparisons.
- **Loss.** Keep the existing view-to-centroid mean squared alignment loss plus \(0.05\) times SIGReg, averaged over fixed, contiguous blocks. Use 256 random projections per training step across all blocks, shared across the two views. With \(B=128/b\) blocks, draw \(256/B\) directions per block. Keeping this budget fixed changes directions per block along with width. Compare training time separately.
- **Evaluation.** Freeze the backbone and probe its **512-dimensional pooled features**. Use the existing deterministic evaluation crops and fixed stratified 10% training holdout to choose the ridge penalty, then refit on the full training split. Report top-1 on the same 5,000 validation images. Keep cosine kNN@20 as the secondary readout. [Baseline protocol](../exp3_imagenet100/README.md) · [Probe implementation](../exp3_imagenet100/evaluate.py)

## Running the two new settings

The baseline revision is `99c8d9d25bf29b332ee659949696271872be64c0`. The [ablation entry point](../exp5_imagenet100_blocks/run.py) calls the [original trainer](../exp3_imagenet100/run.py) for the two new widths. Each width gets its own checkpoint and metrics directory. [Run commands and output files](../exp5_imagenet100_blocks/README.md)

## Report to return

1. Combine the four seed-0 `metrics.json` files into one CSV. Record width, block count, projection allocation, seed, linear top-1, kNN@20 top-1, training hours, final-epoch alignment, seconds per step and peak GPU memory. Alignment is a diagnostic. The reference files are [width 8](../exp3_imagenet100/results/blockwise-0/metrics.json) and [width 128](../exp3_imagenet100/results/full-0/metrics.json).
2. Plot the four **observed** linear top-1 percentages against coordinates per block on a log-base-2 x-axis. Label the ticks 4, 8, 16 and 128. Connect the observations in width order and label width 128 “Full SIGReg”. Keep the y-axis high enough to show any point above full SIGReg.
3. Report the signed percentage-point change for each adjacent pair and the remaining gap \(A(128)-A(16)\). The known width-8-to-full gap is **5.52 percentage points**. Say whether accuracy rose at every step, plateaued or reversed. Each point comes from one seed, so the curve describes this paired run and cannot estimate between-seed variability.
