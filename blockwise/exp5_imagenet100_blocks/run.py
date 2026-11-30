"""Seed-0 ImageNet-100 block-size ablation."""
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from blockwise.exp3_imagenet100.run import Config, epoch_history, run


NEW_WIDTHS = (4, 16)
BASELINES = {8: "blockwise-0", 128: "full-0"}
HERE = Path(__file__).resolve().parent


def config(width):
    if width == 128:
        # Full SIGReg uses the whole embedding and ignores the stored block field.
        return Config(method="full", seed=0, workers=12)
    return Config(method="blockwise", seed=0, workers=12, block=width)


def train(data, output):
    for width in NEW_WIDTHS:
        run(config(width), data, output / f"width-{width}-seed-0", benchmark=0)


def result_row(width, folder):
    cfg = config(width)
    config_path = folder / "config.json"
    metadata = None
    if config_path.exists() or width in NEW_WIDTHS:
        metadata = json.loads(config_path.read_text())
        if metadata["config"] != asdict(cfg):
            raise ValueError(f"Unexpected seed or training settings in {config_path}")
    metrics = json.loads((folder / "metrics.json").read_text())
    log = folder / "epochs.json"
    epochs = None
    if metadata is not None and (folder / "checkpoint.pt").exists():
        epochs = epoch_history(folder, metadata)
    elif log.exists() or width in NEW_WIDTHS:
        epochs = json.loads(log.read_text())
    alignment = None
    if epochs is not None:
        if not epochs or epochs[-1]["epoch"] != cfg.epochs:
            raise ValueError(f"Expected the final epoch in {log}")
        alignment = epochs[-1]["alignment"]
    blocks = cfg.dim // width
    return dict(block_size=width, blocks=blocks, total_projections=cfg.projections,
                projections_per_block=cfg.projections // blocks, seed=cfg.seed,
                linear_top1_pct=metrics["linear_top1_pct"], knn20_pct=metrics["knn20_pct"],
                training_hours=metrics["training_hours"], final_epoch_alignment=alignment,
                seconds_per_step=metrics["seconds_per_step"], peak_memory_gib=metrics["peak_memory_gib"])


def report(baselines, output):
    import matplotlib.pyplot as plt

    rows = []
    for width in sorted((*NEW_WIDTHS, *BASELINES)):
        folder = baselines / BASELINES[width] if width in BASELINES else output / f"width-{width}-seed-0"
        rows.append(result_row(width, folder))

    with (output / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    widths = [r["block_size"] for r in rows]
    scores = [r["linear_top1_pct"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(widths, scores, marker="o")
    ax.set_xscale("log", base=2)
    ax.set_xticks(widths, ["4", "8", "16", "128 (full SIGReg)"])
    ax.set(xlabel="Coordinates per block", ylabel="Validation linear top-1 accuracy (%)",
           title="ImageNet-100 · seed 0")
    fig.savefig(output / "accuracy.png", dpi=160)
    plt.close(fig)

    lines = ["# ImageNet-100 block-size ablation · seed 0", "",
             "| Block size | Linear top-1 (%) | kNN@20 (%) | Training (h) | Final epoch alignment |",
             "| ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        alignment = row["final_epoch_alignment"]
        align_text = "unavailable" if alignment is None else f"{alignment:.5f}"
        lines.append(f"| {row['block_size']} | {row['linear_top1_pct']:.2f} | {row['knn20_pct']:.2f} "
                     f"| {row['training_hours']:.2f} | {align_text} |")
    changes = [b - a for a, b in zip(scores, scores[1:])]
    steps = ", ".join(f"{a}→{b} ({delta:+.2f} pp)" for a, b, delta in zip(widths, widths[1:], changes))
    if min(changes) > 0:
        trend = "rose at every step"
    elif all(delta == 0 for delta in changes):
        trend = "was flat across all widths"
    elif min(changes) == 0:
        trend = "increased overall with a plateau"
    else:
        trend = "fell for at least one increase in block size"
    lines.extend(["", "![Seed-0 accuracy by block size](accuracy.png)", "",
                  f"Linear top-1 {trend}. The observed changes were {steps}.",
                  f"Full SIGReg minus width 16 was {scores[-1] - scores[-2]:+.2f} percentage points."])
    for row in rows[:-1]:
        lead = row["linear_top1_pct"] - scores[-1]
        if lead > 0:
            lines.append(f"Width {row['block_size']} exceeded full SIGReg by {lead:.2f} percentage points.")
    lines.extend(["This paired comparison describes one seed.", ""])
    (output / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "report"))
    parser.add_argument("--data", type=Path, default=Path("data/imagenet100"))
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--baselines", type=Path, default=HERE.parent / "exp3_imagenet100" / "results")
    args = parser.parse_args()
    if args.stage == "train":
        train(args.data, args.output)
    else:
        report(args.baselines, args.output)
