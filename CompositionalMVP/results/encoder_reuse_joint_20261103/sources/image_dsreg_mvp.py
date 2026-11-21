"""Image-only perception -> official DSReg -> frozen compositional transfer.

The learner never opens grading_only files. Preparation is a private simulator;
the grader is a separate program. All selections use unlabeled/source data.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

import numpy as np
import torch
from torch import nn

from image_dsreg_adapter import fit_from_images
from image_reuse_engine import fit_reuse


SPLITS = ("train", "val", "test", "dsreg")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(model):
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        h.update(key.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def estimate_dimension(images, seed=149, cap=8):
    """Fixed multiscale tangent-rank heuristic on TRAINING PIXELS ONLY."""
    x = images.reshape(len(images), -1).astype(np.float64)
    rng = np.random.default_rng(seed)
    # Data-independent projection is used only to find nearby images.
    projection = rng.normal(size=(x.shape[1], 48))/np.sqrt(48)
    distances_x = (x-x.mean(0))@projection
    anchors = rng.choice(len(x), 48, replace=False)
    spectra, chosen = {}, {}
    for neighbors in (32, 64, 128):
        values, ranks = [], []
        for anchor in anchors:
            delta = distances_x-distances_x[anchor]
            ids = np.argsort(np.sum(delta*delta, 1))[1:neighbors+1]
            local = x[ids]-x[ids].mean(0)
            eig = np.linalg.eigvalsh(local@local.T/len(local))[::-1].clip(0)
            singular = np.sqrt(eig[:cap+1])
            ratios = singular[:cap]/np.maximum(singular[1:], 1e-12)
            values.append(singular.tolist())
            ranks.append(int(np.argmax(ratios)+1))
        spectra[str(neighbors)] = values
        chosen[str(neighbors)] = int(np.median(ranks))
    # Largest median geometric singular-value gap, using all scales/anchors.
    all_singular = np.array([v for values in spectra.values() for v in values])
    log_ratios = np.log(np.maximum(all_singular[:, :cap], 1e-12)/
                        np.maximum(all_singular[:, 1:], 1e-12))
    gaps = np.median(log_ratios, axis=0)
    dimension = int(np.argmax(gaps)+1)
    return dict(dimension=dimension, cap=cap, seed=seed,
                criterion="largest median log singular-value gap in local raw-image covariance",
                per_scale_median_rank=chosen, median_log_gaps=gaps.tolist(),
                agreement_fraction=float(np.mean(np.array(list(chosen.values())) == dimension)),
                boundary_selected=dimension == cap, spectra=spectra, anchors=anchors.tolist(),
                used_labels=False)


class ImageEncoder(nn.Module):
    def __init__(self, pixels, outputs, mean, std):
        super().__init__()
        self.register_buffer("image_mean", torch.tensor(float(mean)))
        self.register_buffer("image_std", torch.tensor(float(std)))
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(pixels, 96), nn.Tanh(),
                                 nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, outputs))

    def forward(self, x):
        return self.net((x-self.image_mean)/self.image_std)


class GaussianPenalty(nn.Module):
    def __init__(self):
        super().__init__()
        t = torch.linspace(0, 3, 17)
        weights = torch.full((17,), 2*3/16)
        weights[[0, -1]] /= 2
        self.register_buffer("t", t)
        self.register_buffer("phi", torch.exp(-t*t/2))
        self.register_buffer("weights", weights*torch.exp(-t*t/2))

    def forward(self, h, directions):
        # Independent samples per view; paired views are never pooled.
        phase = (h@directions).unsqueeze(-1)*self.t
        err = (phase.cos().mean(1)-self.phi).square()+phase.sin().mean(1).square()
        return h.shape[1]*(err@self.weights).mean()


@torch.no_grad()
def encode(model, images, batch=512):
    return torch.cat([model(torch.as_tensor(part, dtype=torch.float32))
                      for part in np.array_split(images, max(1, int(np.ceil(len(images)/batch))))]).numpy()


def objective(model, a, b, penalty, directions):
    h = torch.stack([model(a), model(b)])
    alignment = (h[0]-h[1]).square().mean()/4
    gaussian = penalty(h, directions)
    return .95*alignment+.05*gaussian, alignment, gaussian


def perception_one(path, seed):
    path = Path(path)
    name = f"perception_seed{seed}"
    if (path/f"{name}.json").exists():
        return json.loads((path/f"{name}.json").read_text())
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = json.loads((path/"config.json").read_text())
    rank = json.loads((path/"dimension.json").read_text())
    k = rank["dimension"]
    started = time.monotonic()
    with np.load(path/"observations.npz") as loaded:
        data = {key: loaded[key] for key in loaded.files if key.endswith(("_a", "_b"))}
    assert not any("factor" in key for key in data)
    mean, std = float(data["train_a"].mean()), float(data["train_a"].std())
    torch.manual_seed(seed+20000)
    model = ImageEncoder(int(np.prod(data["train_a"].shape[1:])), k, mean, std)
    initial_hash = digest(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0015)
    penalty = GaussianPenalty()
    generator = torch.Generator().manual_seed(seed+30000)
    tr_a, tr_b = [torch.tensor(data["train_"+key]) for key in ("a", "b")]
    va, vb = [torch.tensor(data["val_"+key]) for key in ("a", "b")]
    vg = torch.Generator().manual_seed(903)
    vd = torch.randn(k, 256, generator=vg); vd /= vd.norm(dim=0, keepdim=True)
    best, state, selected = float("inf"), None, None
    history = []
    for step in range(1, config["encoder_steps"]+1):
        if step > config["encoder_steps"]*.6:
            fraction = (step/config["encoder_steps"]-.6)/.4
            lr = .00005+.00145*.5*(1+np.cos(np.pi*fraction))
            for group in optimizer.param_groups: group["lr"] = float(lr)
        ids = torch.randint(len(tr_a), (256,), generator=generator)
        directions = torch.randn(k, 64, generator=generator)
        directions /= directions.norm(dim=0, keepdim=True)
        loss, alignment, gaussian = objective(model, tr_a[ids], tr_b[ids], penalty, directions)
        optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
        optimizer.step()
        if step % 250 == 0 or step == config["encoder_steps"]:
            with torch.no_grad():
                scores = [objective(model, va[i:i+256], vb[i:i+256], penalty, vd)
                          for i in range(0, len(va), 256)]
                values = [float(torch.stack([entry[i] for entry in scores]).mean()) for i in range(3)]
            history.append(dict(step=step, validation_objective=values[0], validation_alignment=values[1],
                                validation_gaussian=values[2]))
            if values[0] < best:
                best, selected, state = values[0], step, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    before_dsreg_hash = digest(model)
    h = {key: encode(model, value) for key, value in data.items()}
    fit = fit_from_images(h["dsreg_a"], data["dsreg_a"].reshape(len(data["dsreg_a"]), -1), seed=seed+40000,
                          n_anchors=256, k=128, steps=1000, restarts=8, num_threads=1)
    assert digest(model) == before_dsreg_hash
    fmean, fwhitening = fit.mean.numpy(), fit.whitening.numpy()
    codes = {}
    for key, value in h.items():
        codes[key+"_dsreg"] = fit.transform(value).numpy()
        codes[key+"_unrotated"] = (value-fmean)@fwhitening
    with np.load(path/"observations.npz") as source:
        for key in source.files:
            if key.endswith("_images"):
                value = encode(model, source[key])
                codes[key.removesuffix("_images")+"_dsreg"] = fit.transform(value).numpy()
                codes[key.removesuffix("_images")+"_unrotated"] = (value-fmean)@fwhitening
    # Fresh observation-noise audit, not used in fitting/checkpoint selection.
    rng = np.random.default_rng(seed+50000)
    noise = .002*rng.normal(size=data["test_a"].shape)
    noisy = encode(model, (data["test_a"]+noise).astype(np.float32))
    codes["test_fresh_noise_dsreg"] = fit.transform(noisy).numpy()
    checkpoint = dict(encoder=model.state_dict(), estimated_dimension=k,
                      image_shape=list(data["train_a"].shape[1:]),
                      dsreg_mean=fit.mean.clone(), dsreg_whitening=fit.whitening.clone(),
                      dsreg_rotation=fit.rotation.clone(),
                      dsreg_weight=fit.weight.clone(), dsreg_bias=fit.bias.clone())
    torch.save(checkpoint, path/f"{name}.pt")
    np.savez_compressed(path/f"codes_seed{seed}.npz", **codes)
    info = dict(seed=seed, estimated_dimension=k, selected_step=selected,
                encoder_initial_hash=initial_hash, encoder_frozen_hash=before_dsreg_hash,
                history=history, dsreg=fit.info,
                elapsed_seconds=time.monotonic()-started,
                checkpoint_sha256=sha(path/f"{name}.pt"), codes_sha256=sha(path/f"codes_seed{seed}.npz"),
                used_factor_labels=False, used_task_outcomes_for_perception=False)
    (path/f"{name}.json").write_text(json.dumps(info, indent=2))
    print(f"Perception seed{seed}: estimated d={k}, selected step={selected}, {info['elapsed_seconds']:.1f}s", flush=True)
    return info


def reuse_one(path, seed, basis):
    path = Path(path)
    name = f"reuse_seed{seed}_{basis}"
    if (path/f"{name}.json").exists():
        return json.loads((path/f"{name}.json").read_text())
    torch.set_num_threads(1)
    checkpoint_sha = sha(path/f"perception_seed{seed}.pt")
    code_sha = sha(path/f"codes_seed{seed}.npz")
    with np.load(path/f"codes_seed{seed}.npz") as c, np.load(path/"observations.npz") as d:
        tasks = []
        for split in ("train", "val"):
            tasks.append({f"task_{j:02d}": dict(x=c[f"source_{j:02d}_{split}_{basis}"],
                y=d[f"source_{j:02d}_{split}_outcomes"]) for j in range(6)})
        targets = {f"task_{j:02d}": dict(x=c[f"target_{j:02d}_evaluation_{basis}"],
                    y=d[f"target_{j:02d}_evaluation_outcomes"]) for j in range(6)}
    result = fit_reuse(*tasks, targets, capacity=2, rng=seed+60000,
                       steps=600, restarts=3, support_sizes=(32, 128), query_size=512,
                       fit_scratch=(basis == "dsreg"), fit_shuffled=(basis == "dsreg"),
                       scratch_steps=300, scratch_restarts=2, num_threads=1)
    assert checkpoint_sha == sha(path/f"perception_seed{seed}.pt")
    assert code_sha == sha(path/f"codes_seed{seed}.npz")
    result.update(seed=seed, basis=basis, perception_checkpoint_sha256=checkpoint_sha,
                  code_sha256=code_sha, frozen_perception_unchanged=True,
                  input_data="learned whole-image codes and scalar observed outcomes only")
    (path/f"{name}.json").write_text(json.dumps(result, indent=2))
    print(f"Reuse seed{seed} {basis}: complete", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "perception", "reuse", "all"), default="all")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder-steps", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.phase in ("prepare", "all"):
        if args.output.exists(): raise FileExistsError("Choose a fresh experiment directory")
        from image_mvp_world import HiddenImageWorld
        args.output.mkdir(parents=True)
        config = dict(encoder_steps=args.encoder_steps, seeds=[0, 1, 2], estimated_dimension_cap=8,
                      encoder="whole-image 96-96 tanh MLP; no variable-specific crops or heads",
                      objective=".95 paired-image alignment/4 + .05 per-view sliced CF Gaussian penalty",
                      model_selection="unlabeled validation objective only; source outcomes only for reuse",
                      python=platform.python_version(), torch=torch.__version__, numpy=np.__version__)
        files = ["image_dsreg_mvp.py", "image_mvp_world.py", "image_dsreg_adapter.py", "image_reuse_engine.py"]
        config["source_sha256"] = {f: sha(Path(__file__).parent/f) for f in files}
        (args.output/"sources").mkdir()
        for f in files: shutil.copy2(Path(__file__).parent/f, args.output/"sources"/f)
        (args.output/"config.json").write_text(json.dumps(config, indent=2))
        HiddenImageWorld().write(args.output)
        with np.load(args.output/"observations.npz") as ds:
            rank = estimate_dimension(ds["train_a"][:8192])
        (args.output/"dimension.json").write_text(json.dumps(rank, indent=2))
        print(f"Pixel-only dimension estimate: {rank['dimension']}; scales={rank['per_scale_median_rank']}", flush=True)
    cfg = json.loads((args.output/"config.json").read_text())
    for file, expected in cfg["source_sha256"].items():
        assert sha(Path(__file__).parent/file) == expected, f"Prepared source changed: {file}"
    if args.phase in ("perception", "all"):
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(perception_one, args.output, seed) for seed in cfg["seeds"]]
            for future in as_completed(jobs): future.result()
    if args.phase in ("reuse", "all"):
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(reuse_one, args.output, seed, basis)
                    for seed in cfg["seeds"] for basis in ("dsreg", "unrotated")]
            for future in as_completed(jobs): future.result()


if __name__ == "__main__":
    main()
