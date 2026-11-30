# ImageNet-100 block-size ablation

Does increasing the SIGReg block width improve frozen-backbone classification accuracy? Train widths 4 and 16 at seed 0 with the original ImageNet-100 trainer. The comparison reads the original seed-0 measurements for width 8 and full SIGReg (width 128). [Protocol and reference scores](../docs/imagenet100_block_sizes.md)

From the repository root with the original CUDA environment and prepared CMC subset:

```bash
python -m blockwise.exp5_imagenet100_blocks.run train --data /tmp/imagenet100
python -m blockwise.exp5_imagenet100_blocks.run report
```

Each new width gets a separate directory under `results/` containing `config.json`, the resumable `checkpoint.pt`, per-epoch `epochs.json`, and final probe `metrics.json`. Repeat the training command to resume. Use `--output` for an alternative ablation results directory and `--baselines` to point the report at the original ImageNet-100 results directory.

Once all four measurements are available, the report writes `comparison.csv`, `accuracy.png`, and `report.md`. Alignment is the mean training alignment over the final epoch. If the epoch log is missing or behind, the report restores it from the matching final checkpoint. For a metrics-only baseline export, alignment remains unavailable until the original log or the checkpoint and configuration are supplied.
