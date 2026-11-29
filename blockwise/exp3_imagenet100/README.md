# Full vs. blockwise SIGReg on ImageNet-100

Does enforcing Gaussianity within 8-dimensional blocks preserve frozen-backbone classification accuracy? Two 100-epoch runs share seed 0 and differ only in the regularizer. The original handoff specified three seeds. One seed gives a paired comparison without an estimate of between-seed variation.

Both runs use a standard ResNet-18, a 512→2048→2048→128 batch-normalized MLP projector, two independent 224-pixel crops, batch size 128, and bfloat16 encoder computation. The shared loss is view-to-centroid MSE plus 0.05 times SIGReg in float32. Full uses 256 random directions in 128 dimensions. Blockwise averages 16 block losses with 16 directions each. Both use AdamW (learning rate 0.0005, weight decay 0.0005), one warmup epoch and cosine decay.

The objective, projector and augmentation pipeline follow the [minimal LeJEPA implementation](https://github.com/galilai-group/lejepa/blob/main/MINIMAL.md). We use the handoff's backbone, resolution and additive objective, and evaluate offline. The repo's existing SIGReg implements the reference quadrature. Probes use the 512-dimensional pooled backbone output and a deterministic resize/center crop. We select a standardized ridge classifier from three penalties on a fixed stratified 10% of the training labels and refit on the full training set. The official validation set supplies final top-1 and unweighted cosine kNN@20 accuracy.

From the repository root, prepare the [CMC subset](https://github.com/HobbitLong/CMC/blob/master/imagenet100.txt) or supply an existing directory containing train/ and val/ synset folders.

```bash
bash blockwise/exp3_imagenet100/prepare.sh /workspace/imagenet100-shards /tmp/imagenet100
module=blockwise.exp3_imagenet100.run
python -m "$module" benchmark --data /tmp/imagenet100
python -m "$module" train --data /tmp/imagenet100
python -m "$module" report
```

The benchmark uses fresh models and 64 timed steps per method after eight warmup steps. Training saves the latest complete epoch, optimizer, source revision, configuration and diagnostics under results/. Repeat the train command with the same arguments to resume. Use --output to place outputs on persistent storage and --seeds to reproduce a multi-seed comparison. The report gives sample standard deviations when multiple seeds are supplied.
