"""Single-GPU CIFAR-10 or Shapes3D training and frozen evaluation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import CIFAR10

from blockwise.exp2_cifar.data import ImageEncoder, TwoViews
from blockwise.exp2_cifar.probes import knn_accuracy, linear_accuracy
from common.datasets.shapes3d import ShapeImages, open_images
from common.datasets.shapes3d.sweeps import response_matrix
from experiments.shapes3d_sweeps.evaluate import write_sweep_tables
from hypercube.coupled import composition, geometry, shapes
from hypercube.coupled.core import (
    BASE,
    ROOT,
    kernel,
    load_model,
    losses,
    parameters,
    provenance,
    register,
    save_model,
    train_step,
    write_json,
)

DOMAINS = ("cifar10", "shapes-A", "shapes-B")
NORMALIZE = T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))


def cifar_training_data(root):
    transform = T.Compose([
        T.RandomResizedCrop(32, scale=(0.2, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.ToTensor(),
        NORMALIZE,
    ])
    return CIFAR10(root, train=True, transform=TwoViews(transform))


def batch_stream(domain, root, seed, steps, batch, workers, *, count=None):
    count = steps * batch if count is None else count
    rng = np.random.default_rng(seed + 1000)
    if domain == "cifar10":
        data = cifar_training_data(root)
        ids = np.concatenate(
            [rng.permutation(len(data)) for _ in range((count + len(data) - 1) // len(data))]
        )[:count]
    else:
        data = ShapeImages(root, shapes.gaussian_pair_ids(count, domain[-1], rng))
        ids = None
    loader = DataLoader(
        data,
        batch_size=batch,
        sampler=ids,
        num_workers=workers,
        generator=torch.Generator().manual_seed(seed + 1000),
    )
    for samples in loader:
        views = samples[0] if domain == "cifar10" else samples
        yield torch.stack(views)


def image_forward(model, views):
    return model(views.flatten(0, 1)).reshape(2, views.size(1), -1)


@torch.inference_mode()
def cifar_metrics(model, root, device, workers, *, projection_knn=False, include_coordinate_std=False):
    banks = []
    for train in (True, False):
        dataset = CIFAR10(root, train=train, transform=T.Compose([T.ToTensor(), NORMALIZE]))
        backbone, projection, labels = [], [], []
        for x, y in DataLoader(dataset, batch_size=256, num_workers=workers):
            b = model.backbone(x.to(device))
            backbone.append(b)
            projection.append(model.head(b))
            labels.append(y.to(device))
        banks.append((torch.cat(backbone), torch.cat(projection), torch.cat(labels)))
    (b, z, y), (q, p, t) = banks
    metrics = dict(
        linear_top1=100 * linear_accuracy(b, y, q, t, 0.001, classes=10),
        knn20=100 * knn_accuracy(b, y, q, t, 20, classes=10),
        projection_top1=100 * linear_accuracy(z, y, p, t, 0.001, classes=10),
    )
    if projection_knn:
        metrics["projection_knn20"] = 100 * knn_accuracy(z, y, p, t, 20, classes=10)
    if include_coordinate_std:
        metrics["coordinate_std"] = p.std(dim=0, unbiased=False).tolist()
    return metrics


@torch.inference_mode()
def shape_metrics(model, root, device, protocol, out, *, include_coordinate_std=False, squared_sweeps=False):
    manifest = shapes.dataset_manifest(root)
    plan = json.loads((out / "evaluation_plan.json").read_text())
    if plan != json.loads(json.dumps(shapes.evaluation_plan(protocol, shared_sweeps=squared_sweeps))):
        raise ValueError("Shapes3D evaluation plan differs from the predefined split")
    panels = plan["calibration_sweeps"] + plan["test_sweeps"]
    groups = [sweep for axis in panels for sweep in axis] + plan["galleries"]
    ids = np.unique(np.concatenate(groups + [plan["probe_fit"], plan["probe_test"]]))
    pixels = open_images(root)
    bank = []
    for start in range(0, len(ids), 128):
        images = torch.from_numpy(pixels[ids[start : start + 128]]).permute(0, 3, 1, 2).to(device)
        bank.append(model(images.float() / 255).double().cpu().numpy())
    bank = np.concatenate(bank)

    def encode(indices):
        return bank[np.searchsorted(ids, indices)]

    test = None
    extra_assignment = {}
    if squared_sweeps:
        cal_matrix = response_matrix(encode, plan["calibration_sweeps"], 1)
        test_matrix = response_matrix(encode, plan["test_sweeps"], 1)
        order = write_sweep_tables(cal_matrix, test_matrix, out)
        # The probe evaluator indexes factors by row; the common CSVs index them by column.
        calibration, test = cal_matrix.T, test_matrix.T
        extra_assignment = dict(primary="independent", movement="mean_squared_displacement")
    else:
        calibration, order = geometry.assignment(encode, plan["calibration_sweeps"])
    write_json(
        out / "assignment.json",
        dict(
            raw=calibration.tolist(),
            coordinates=order.tolist(),
            calibration_images=sum(len(s) for a in plan["calibration_sweeps"] for s in a),
            **extra_assignment,
        ),
    )
    example = plan["test_sweeps"][2][0]
    np.savez_compressed(
        out / "hue-sweep.npz",
        images=pixels[example],
        z=encode(example),
        hue=np.array(manifest["levels"][2])[shapes.factors(example)[:, 2]],
    )
    metrics = geometry.evaluate(encode, pixels, plan, manifest["levels"], order, out, squared_response=test)
    metrics.update(composition.evaluate(encode, pixels, plan, order, out))
    if include_coordinate_std:
        metrics["coordinate_std"] = encode(plan["probe_test"]).std(axis=0).tolist()
    return metrics


def run(stage, domain, method, seed, root, output, device, workers, pilot, smoke):
    dim = 128 if domain == "cifar10" else 6
    if smoke and seed != 0:
        raise ValueError("Smoke testing uses seed 0")
    steps, batch = (4, 16) if smoke else (2000, 128)
    out = output / ("smoke" if smoke else "runs") / domain / method / f"seed-{seed}"
    manifest = (
        dict(dataset="CIFAR10", train=50000, test=10000)
        if domain == "cifar10"
        else shapes.dataset_manifest(root)
    )
    if stage == "evaluate":
        cfg = json.loads((out / "config.json").read_text())
        if cfg["dataset"] != manifest:
            raise ValueError("Evaluation data manifest differs from the training data")
        if (cfg["domain"], cfg["method"], cfg["seed"], cfg["steps"], cfg["smoke"]) != (
            domain,
            method,
            seed,
            steps,
            smoke,
        ):
            raise ValueError("Requested evaluation differs from checkpoint protocol")
    else:
        diffusion = parameters(method, pilot, domain)
        cfg = dict(
            domain=domain,
            method=method,
            seed=seed,
            steps=steps,
            batch=batch,
            dim=dim,
            workers=workers,
            diffusion=diffusion,
            lr=0.001,
            optimizer="Adam",
            smoke=smoke,
            holdout=shapes.HOLDOUT if domain == "shapes-B" else (),
            dataset=manifest,
            data_seed=seed + 1000,
            projections_seed=seed + 2000,
            noise_seed=seed + 5000,
            device=device,
            **provenance(method),
        )
        if domain.startswith("shapes-"):
            cfg["training_pair"] = shapes.TRAINING_PAIR
        cfg = json.loads(json.dumps(cfg))
        register(out, cfg)
        if domain.startswith("shapes-"):
            write_json(out / "evaluation_plan.json", shapes.evaluation_plan(domain[-1]))
    torch.manual_seed(seed)
    model = ImageEncoder(dim).to(device)
    path = out / "encoder.pt"
    if stage == "evaluate" or path.exists():
        load_model(path, model, cfg)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        proj = torch.Generator(device=device).manual_seed(seed + 2000)
        noise = torch.Generator(device=device).manual_seed(seed + 5000)
        log = []
        start = perf_counter()
        for step, views in enumerate(batch_stream(domain, root, seed, steps, batch, workers), 1):
            z = image_forward(model, views.to(device))
            align, reg, diff = losses(z, method, proj, noise, diffusion)
            total = align + reg + diff
            train_step(total, model, opt, step)
            if step == 1 or step % 100 == 0 or step == steps:
                log.append(
                    dict(
                        step=step,
                        alignment=align.item(),
                        regularizer=reg.item(),
                        diffusion=diff.item(),
                        coordinate_std=z.detach().std(1).mean().item(),
                        seconds=perf_counter() - start,
                    )
                )
                if diffusion:
                    k = kernel(z, diffusion["h"])
                    log[-1]["offdiag_kernel_mean"] = (
                        (k.sum() - k.diagonal().sum()) / (len(k) * (len(k) - 1))
                    ).item()
                write_json(out / "training.json", log)
        save_model(path, model, cfg)
    if stage == "evaluate":
        evaluate_checkpoint(model, domain, method, root, device, workers, out,
                            json.loads((out / "training.json").read_text())[-1])


def evaluate_checkpoint(model, domain, method, root, device, workers, out, final):
    model.eval()
    metrics = (
        cifar_metrics(model, root, device, workers)
        if domain == "cifar10"
        else shape_metrics(model, root, device, domain[-1], out)
    )
    metrics.update(
        alignment=final["alignment"],
        training_seconds=final["seconds"],
        final_regularizer=final["regularizer"],
        final_coordinate_std=final["coordinate_std"],
        alignment_unit_variance=final["alignment"] * (3 if method in ("M2", "M4") else 1),
    )
    write_json(out / "metrics.json", metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "evaluate"))
    p.add_argument("domain", choices=DOMAINS)
    p.add_argument("method", choices=BASE)
    p.add_argument("seed", type=int, choices=range(3))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.stage, a.domain, a.method, a.seed, a.data, a.output, a.device, a.workers, a.pilot, a.smoke)
