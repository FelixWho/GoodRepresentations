"""Inspect the continuous dataset or evaluate an explicitly supplied continuous-data encoder."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import torch

from hypercube.exp3_continuous.data import DATASET, INPUTS, load_mixing, mixing_digest
from hypercube.exp3_continuous.evaluation import evaluate
from hypercube.exp3_continuous.objective import CONTINUOUS, make_encoder
from hypercube.shared.model import encoder


def read_checkpoint(path, seed):
    data = path.read_bytes()
    checkpoint = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("metadata"), dict):
        raise ValueError(f"{path}: checkpoint requires training metadata (dataset and seed)")
    metadata = checkpoint["metadata"]
    if metadata.get("dataset") != DATASET:
        raise ValueError(f"{path}: expected training dataset {DATASET!r}, got {metadata.get('dataset')!r}")
    training_seed = metadata.get("seed")
    if type(training_seed) is not int or training_seed != seed:
        raise ValueError(f"{path}: expected training seed {seed}, got {training_seed!r}")
    if not isinstance(checkpoint.get("model"), dict):
        raise ValueError(f"{path}: missing model state dictionary")
    model = make_encoder(metadata["method"]) if "method" in metadata else encoder(4)
    model.eval().requires_grad_(False)
    model.load_state_dict(checkpoint["model"])
    return model, metadata, hashlib.sha256(data).hexdigest()


def load_checkpoint(path, seed):
    model, _, digest = read_checkpoint(path, seed)
    return model, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--checkpoint", type=Path, help="Encoder checkpoint with training dataset and seed metadata")
    parser.add_argument("--output", type=Path, help="Output directory for this method and seed")
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.output):
        parser.error("Supply --checkpoint and --output together for evaluation")
    mixing = load_mixing(args.seed, args.inputs)
    if args.checkpoint is None:
        print(f"Verified seed {args.seed}: four linear and six interaction directions in 32 dimensions.")
        return

    try:
        score_checkpoint(args.checkpoint, args.seed, mixing, args.output)
    except ValueError as error:
        parser.error(str(error))


def score_checkpoint(path, seed, mixing, out):
    model, metadata, digest = read_checkpoint(path, seed)
    if "method" in metadata and metadata.get("mixing_sha256") != mixing_digest(mixing):
        raise ValueError(f"{path}: training mixing coefficients differ or have no recorded digest")

    from hypercube.shared.report import plt, save, table
    metrics, grid, curves = evaluate(model, mixing, seed)
    metrics.update(dataset=DATASET, seed=seed, checkpoint=str(path), checkpoint_sha256=digest)
    if "method" in metadata:
        metrics["method"] = metadata["method"]
        metrics["training"] = metadata
        target_variance = 1 / 3 if metadata["method"] in CONTINUOUS else 1.0
        metrics["target_variance"] = target_variance
        metrics["alignment_unit_variance"] = metrics["alignment"] / target_variance
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    rows = []
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(8, 6))
    for factor, curve, ax in zip("ABCD", curves, axes.flat):
        ax.set(title=f"Factor {factor}", xlabel="Factor value", ylabel="Mean absolute change")
        for j in range(4):
            ax.plot(grid, curve[:, j], label=f"Coordinate {j + 1}")
        for t, values in zip(grid.tolist(), curve.tolist()):
            rows.append(dict(factor=factor, value=t, **{f"coord_{j+1}": v for j, v in enumerate(values)}))
    axes[0, 0].legend()
    table(out / "response_curves.csv", rows)
    save(fig, out / "response_curves.png")
    return metrics


if __name__ == "__main__":
    main()
