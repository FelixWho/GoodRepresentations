"""Same-example teacher reconstruction; NO temporal data or targets.

prepare: train/freeze teachers and save all paired snapshots and targets.
students: use exactly those teachers/data for four reconstruction conditions.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"SIGReg"))
from sigreg_full_matrix import empirical_sigreg, torch_quadrature

RULES = ("sums", "cross", "squares", "neural")
MIN_STD = 1e-8


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def digest_state(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def reference_stats(raw_reference):
    # Double-precision moments; retain gradients and the model's output dtype.
    r = raw_reference.double()
    mean = r.mean(0)
    std = (r-mean).square().mean(0).sqrt()
    if not torch.isfinite(std).all() or torch.any(std < MIN_STD):
        raise ValueError("Constant/numerically degenerate primitive: normalization rejected")
    return mean.to(raw_reference.dtype), std.to(raw_reference.dtype)


def normalize(raw, stats):
    mean, std = stats
    return (raw-mean)/std


class DenseEncoder(nn.Module):
    def __init__(self, inputs=14, outputs=8, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, width), nn.Tanh(),
                                 nn.Linear(width, width), nn.Tanh(), nn.Linear(width, outputs))

    def forward(self, x):
        return self.net(x)


class StructuredEncoder(nn.Module):
    def __init__(self, inputs, primitives, targets, rule, seed):
        super().__init__()
        self.rule, self.primitives = rule, primitives
        # Separate generators for backbone/readout preserve pairing across rules.
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.backbone = nn.Sequential(nn.Linear(inputs, 32), nn.Tanh(), nn.Linear(32, primitives))
            self.pairs = list(itertools.combinations(range(primitives), 2))
            torch.manual_seed(seed+30000)
            base = nn.Linear(primitives+len(self.pairs), targets)
            if rule == "sums":
                self.readout = nn.Linear(primitives, targets)
                with torch.no_grad():
                    self.readout.weight.copy_(base.weight[:, :primitives])
                    self.readout.bias.copy_(base.bias)
            elif rule == "cross":
                self.readout = base
            elif rule == "squares":
                self.readout = nn.Linear(2*primitives+len(self.pairs), targets)
                with torch.no_grad():
                    self.readout.weight[:, :base.in_features].copy_(base.weight)
                    self.readout.weight[:, base.in_features:].zero_()
                    self.readout.bias.copy_(base.bias)
            elif rule == "neural":
                self.readout = nn.Sequential(nn.Linear(primitives, 32), nn.Tanh(), nn.Linear(32, targets))
            else:
                raise ValueError(rule)

    def phi(self, u):
        if self.rule in ("sums", "neural"):
            return u
        parts = [u] + [u[:, i:i+1]*u[:, j:j+1] for i, j in self.pairs]
        if self.rule == "squares":
            parts.append(u*u)
        return torch.cat(parts, dim=1)

    def reconstruct(self, u):
        return self.readout(self.phi(u))


def student_objective(model, a, b, target_a, target_b, reference, consistency=.1):
    stats = reference_stats(model.backbone(reference))
    ua, ub = normalize(model.backbone(a), stats), normalize(model.backbone(b), stats)
    za, zb = model.reconstruct(ua), model.reconstruct(ub)
    fidelity = ((za-target_b).square().mean()+(zb-target_a).square().mean())/2
    agreement = (ua-ub).square().mean()
    return fidelity+consistency*agreement, dict(fidelity=fidelity, agreement=agreement, stats=stats)


def sample_factors(rng, n, split):
    values, count = [], 0
    while count < n:
        s = rng.uniform(-1, 1, (3*n, 3))
        heldout = (s[:, 0] > 0) & (s[:, 1] > 0)
        s = s[heldout if split == "heldout" else ~heldout]
        values.append(s)
        count += len(s)
    return np.concatenate(values)[:n]


def make_dataset(kind, seed, ntrain=4096, ntest=1024):
    rng = np.random.default_rng(20261102+seed*1000)
    sensor_rng = np.random.default_rng(80000+seed)
    rotation, _ = np.linalg.qr(sensor_rng.normal(size=(12, 12)))
    frequency = sensor_rng.normal(scale=1.75, size=(3, 9))
    phase = sensor_rng.uniform(-np.pi, np.pi, 9)
    def observe(s):
        if kind == "linear":
            return s@rotation[:3]
        return np.column_stack([s, np.sin(s@frequency+phase)])@rotation
    data = {}
    for split, n in [("train", ntrain), ("val", ntest), ("id", ntest), ("heldout", ntest)]:
        s = sample_factors(rng, n, split)
        data[split] = dict(factors=s, raw=observe(s), item_ids=np.arange(n))
    mean, std = data["train"]["raw"].mean(0), data["train"]["raw"].std(0)
    for i, ds in enumerate(data.values()):
        ds["base"] = (ds["raw"]-mean)/std
        v_rng = np.random.default_rng(90000+seed*100+i)
        for key in ("a", "b"):
            # Same snapshot; only measurement noise and nuisance channels vary.
            view = ds["base"]+.01*v_rng.normal(size=ds["base"].shape)
            ds[key] = np.column_stack([view, v_rng.normal(size=(len(view), 2))])
    meta = dict(input_mean=mean, input_std=std, rotation=rotation, frequency=frequency, phase=phase)
    return data, meta


def teacher_score(model, a, b, directions, quadrature):
    za, zb = model(a), model(b)
    alignment = (za-zb).square().mean()/4
    regularizer = empirical_sigreg(torch.stack([za, zb]), directions, quadrature)
    return alignment+(.05/.95)*regularizer


def fit_teacher(data, seed, args, output, stem):
    started = time.monotonic()
    torch.manual_seed(seed+1000)
    model = DenseEncoder(outputs=args.targets)
    opt = torch.optim.Adam(model.parameters(), lr=.002)
    base = tensor(data["train"]["base"])
    va, vb = tensor(data["val"]["a"]), tensor(data["val"]["b"])
    generator = torch.Generator().manual_seed(seed+20000)
    vg = torch.Generator().manual_seed(777)
    vd = torch.randn(args.targets, 64, generator=vg)
    vd = vd/vd.norm(dim=0, keepdim=True)
    q = torch_quadrature(256, torch.device("cpu"), torch.float32)
    history, best, state = [], float("inf"), None
    for iteration in range(1, args.teacher_steps+1):
        idx = torch.randint(len(base), (256,), generator=generator)
        views = []
        for _ in range(2):
            signal = base[idx]+.01*torch.randn(base[idx].shape, generator=generator)
            views.append(torch.cat([signal, torch.randn(256, 2, generator=generator)], dim=1))
        directions = torch.randn(args.targets, 16, generator=generator)
        directions = directions/directions.norm(dim=0, keepdim=True)
        loss = teacher_score(model, *views, directions, q)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if iteration % 200 == 0 or iteration == args.teacher_steps:
            with torch.no_grad():
                val = float(torch.stack([teacher_score(model, va[i:i+256], vb[i:i+256], vd, q)
                                         for i in range(0, len(va), 256)]).mean())
            history.append(dict(optimizer_step=iteration, validation_objective=val))
            if val < best:
                best, state = val, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    with torch.no_grad():
        raw = {split: {key: model(tensor(ds[key])).double().numpy() for key in ("a", "b")}
               for split, ds in data.items()}
    calibration = np.concatenate([raw["train"]["a"], raw["train"]["b"]])
    mu = calibration.mean(0)
    cov = (calibration-mu).T@(calibration-mu)/len(calibration)
    eig, vec = np.linalg.eigh(cov)
    if eig.min() < 1e-12 or eig.min()/eig.max() < 1e-10:
        raise ValueError(f"Teacher covariance cannot be whitened safely: {eig}")
    whitening = (vec/np.sqrt(eig))@vec.T
    for split, ds in data.items():
        for key in ("a", "b"):
            ds["target_"+key] = (raw[split][key]-mu)@whitening
    torch.save(dict(weights=model.state_dict(), mean=mu, whitening=whitening), output/f"{stem}_teacher.pt")
    info = dict(teacher_hash=digest_state(model), elapsed_seconds=time.monotonic()-started,
                covariance_eigenvalues=eig.tolist(), condition_number=float(eig.max()/eig.min()),
                history=history, parameters=sum(p.numel() for p in model.parameters()))
    print(f"Teacher {stem}: frozen after {info['elapsed_seconds']:.1f}s, condition={info['condition_number']:.1f}", flush=True)
    return info


def linear_fit(x, y):
    return np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=1e-6)[0]


def linear_predict(x, weights):
    return np.column_stack([np.ones(len(x)), x])@weights


def r2(y, prediction):
    return float(np.mean(1-((y-prediction)**2).mean(0)/np.maximum(y.var(0), 1e-12)))


def factor_probes(train_u, train_factors):
    uc, sc = train_u-train_u.mean(0), train_factors-train_factors.mean(0)
    corr = (uc.T@sc)/np.maximum(np.sqrt((uc*uc).sum(0)[:, None]*(sc*sc).sum(0)), 1e-15)
    rows, cols = linear_sum_assignment(-corr*corr)
    single = [(int(row), int(col), linear_fit(train_u[:, row:row+1], train_factors[:, col:col+1]))
              for row, col in zip(rows, cols)]
    return single, linear_fit(train_u, train_factors)


def single_r2(u, factors, single):
    values = []
    for row, col, weights in single:
        values.append(r2(factors[:, col:col+1], linear_predict(u[:, row:row+1], weights)))
    return float(np.mean(values))


def product_features(x):
    parts = [x, x*x]+[x[:, i:i+1]*x[:, j:j+1] for i, j in itertools.combinations(range(x.shape[1]), 2)]
    return np.column_stack(parts)


def redundancy_fit(u):
    return [linear_fit(product_features(np.delete(u, i, axis=1)), u[:, i:i+1]) for i in range(u.shape[1])]


def redundancy_score(u, probes):
    return float(np.mean([r2(u[:, i:i+1], linear_predict(product_features(np.delete(u, i, axis=1)), weights))
                          for i, weights in enumerate(probes)]))


def teacher_quality(data, seed):
    # These supervised models are evaluators, AFTER the teacher is frozen.
    x = {split: ds["target_a"] for split, ds in data.items()}
    w = linear_fit(x["train"], data["train"]["factors"])
    torch.manual_seed(seed+60000)
    probe = nn.Sequential(nn.Linear(x["train"].shape[1], 32), nn.Tanh(), nn.Linear(32, 3))
    opt = torch.optim.Adam(probe.parameters(), lr=.003)
    tx, ty = tensor(x["train"]), tensor(data["train"]["factors"])
    generator = torch.Generator().manual_seed(seed+70000)
    for _ in range(1500):
        idx = torch.randint(len(tx), (256,), generator=generator)
        loss = (probe(tx[idx])-ty[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    out = {}
    with torch.no_grad():
        for split, ds in data.items():
            out[split] = dict(linear_factor_r2=r2(ds["factors"], linear_predict(x[split], w)),
                              nonlinear_factor_r2=r2(ds["factors"], probe(tensor(x[split])).numpy()),
                              whitened_view_mse=float(np.mean((ds["target_a"]-ds["target_b"])**2)))
    return out


@torch.no_grad()
def evaluate_student(model, data, reference):
    raw_ref = model.backbone(reference)
    stats = reference_stats(raw_ref)
    arrays = {}
    for split, ds in data.items():
        ua = normalize(model.backbone(tensor(ds["a"])), stats).numpy()
        ub = normalize(model.backbone(tensor(ds["b"])), stats).numpy()
        # Probe a SINGLE view, not a noise-reduced mean of both views.
        arrays[split] = dict(u=ua, ub=ub, z=model.reconstruct(tensor(ua)).numpy(),
                             zb=model.reconstruct(tensor(ub)).numpy())
    train = arrays["train"]
    single, multi = factor_probes(train["u"], data["train"]["factors"])
    composed = linear_fit(train["z"], data["train"]["factors"])
    product_target = {split: ds["factors"][:, 0:1]*ds["factors"][:, 1:2] for split, ds in data.items()}
    product_u, product_z = linear_fit(train["u"], product_target["train"]), linear_fit(train["z"], product_target["train"])
    red = redundancy_fit(train["u"])
    scores = {}
    for split, ds in data.items():
        a = arrays[split]
        fidelity = (np.mean((a["z"]-ds["target_b"])**2)+np.mean((a["zb"]-ds["target_a"])**2))/2
        agreement = float(np.mean((a["u"]-a["ub"])**2))
        energy = (np.mean(ds["target_a"]**2)+np.mean(ds["target_b"]**2))/2
        out = dict(reconstruction_mse=float(fidelity), reconstruction_nmse=float(fidelity/energy),
                   primitive_consistency=agreement, objective=float(fidelity+.1*agreement),
                   single_factor_r2=single_r2(a["u"], ds["factors"], single),
                   all_primitive_factor_r2=r2(ds["factors"], linear_predict(a["u"], multi)),
                   composed_factor_r2=r2(ds["factors"], linear_predict(a["z"], composed)),
                   primitive_product_r2=r2(product_target[split], linear_predict(a["u"], product_u)),
                   composed_product_r2=r2(product_target[split], linear_predict(a["z"], product_z)),
                   nonlinear_redundancy_r2=redundancy_score(a["u"], red),
                   primitive_means=a["u"].mean(0).tolist(), primitive_variances=a["u"].var(0).tolist())
        if model.rule in ("cross", "squares"):
            phi = model.phi(tensor(a["u"]))
            phi[:, model.primitives:] = 0
            out["nonlinear_ablated_nmse"] = float(np.mean((model.readout(phi).numpy()-ds["target_b"])**2)/energy)
        scores[split] = out
    normalized_ref = normalize(raw_ref, stats)
    audit = dict(reference_mean_max=float(normalized_ref.mean(0).abs().max()),
                 reference_variance_max_error=float((normalized_ref.var(0, unbiased=False)-1).abs().max()),
                 raw_reference_std_min=float(stats[1].min()),
                 assignment=[dict(coordinate=i, factor=j, weights=w.tolist()) for i, j, w in single])
    return scores, audit, stats


def fit_student(data, kind, seed, k, rule, teacher_hash, args, output):
    started = time.monotonic()
    model = StructuredEncoder(14, k, args.targets, rule, seed+50000)
    initial_backbone_hash = digest_state(model.backbone)
    opt = torch.optim.Adam(model.parameters(), lr=.002)
    tr, val = data["train"], data["val"]
    reference = tensor(np.concatenate([tr["a"][:512], tr["b"][:512]]))
    tensors = {split: {key: tensor(ds[key]) for key in ("a", "b", "target_a", "target_b")}
               for split, ds in data.items() if split in ("train", "val")}
    train_t, val_t = tensors["train"], tensors["val"]
    generator = torch.Generator().manual_seed(seed+80000)
    history, best, state = [], float("inf"), None
    for iteration in range(1, args.student_steps+1):
        idx = torch.randint(len(tr["a"]), (256,), generator=generator)
        loss, parts = student_objective(model, **{key: value[idx] for key, value in train_t.items()}, reference=reference)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite student objective")
        opt.zero_grad()
        loss.backward()
        opt.step()
        if iteration % 200 == 0 or iteration == args.student_steps:
            with torch.no_grad():
                score, vparts = student_objective(model, **val_t, reference=reference)
            record = dict(optimizer_step=iteration, validation_objective=float(score),
                          validation_fidelity=float(vparts["fidelity"]), validation_consistency=float(vparts["agreement"]),
                          training_fidelity=float(parts["fidelity"].detach()),
                          raw_reference_std_min=float(vparts["stats"][1].min()))
            history.append(record)
            if float(score) < best:
                best, state = float(score), copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    model.eval()
    scores, audit, stats = evaluate_student(model, data, reference)
    result = dict(observation=kind, seed=seed, primitives=k, rule=rule, teacher_hash=teacher_hash,
                  initial_backbone_hash=initial_backbone_hash, scores=scores, normalization=audit,
                  parameters=sum(p.numel() for p in model.parameters()),
                  encoder_parameters=sum(p.numel() for p in model.backbone.parameters()),
                  elapsed_seconds=time.monotonic()-started, history=history,
                  task="same_snapshot_other_view_teacher_reconstruction")
    name = f"{kind}_{seed}_k{k}_{rule}"
    torch.save(dict(student=model.state_dict(), normalization_mean=stats[0], normalization_std=stats[1],
                    teacher_hash=teacher_hash), output/f"{name}.pt")
    (output/f"{name}.json").write_text(json.dumps(result, indent=2))
    print(f"Student {name}: reconstruction={scores['id']['reconstruction_nmse']:.3f}, "
          f"current-variable recovery={scores['id']['single_factor_r2']:.3f}, "
          f"held-out recovery={scores['heldout']['single_factor_r2']:.3f}, {result['elapsed_seconds']:.1f}s", flush=True)
    return result


def source_hashes():
    root = Path(__file__).parent
    names = ["static_encoder.py", "test_static_encoder.py", "summarize_static.py", "STATIC_ENCODER_PLAN.md"]
    paths = [root/name for name in names]+[root.parent/"SIGReg"/"sigreg_full_matrix.py", root.parent/"SIGReg"/"objective.py"]
    return {str(path.relative_to(root.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths if path.exists()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("prepare", "students", "all"), default="all")
    p.add_argument("--observations", nargs="+", choices=("linear", "nonlinear"), default=["linear", "nonlinear"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--budgets", nargs="+", type=int, default=[3, 5])
    p.add_argument("--targets", type=int, default=8)
    p.add_argument("--teacher-steps", type=int, default=3000)
    p.add_argument("--student-steps", type=int, default=4000)
    p.add_argument("--ntrain", type=int, default=4096)
    p.add_argument("--ntest", type=int, default=1024)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.ntrain < 512 or args.ntest % 256 or min(args.teacher_steps, args.student_steps) < 1:
        p.error("Require >=512 train, test divisible by 256, positive step counts")
    if not all(3 <= k < args.targets for k in args.budgets):
        p.error("Primitive budgets must be >=3 and smaller than target dimension")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = vars(args).copy()
    config["output"] = str(args.output)
    config.update(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                  source_hashes=source_hashes(), rules=RULES)
    if args.phase in ("prepare", "all"):
        if args.output.exists():
            p.error("Choose a fresh output directory")
        args.output.mkdir(parents=True)
        sources = args.output/"sources"
        sources.mkdir()
        for rel in config["source_hashes"]:
            source = Path(__file__).parent.parent/rel
            dest = sources/rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
        (args.output/"config.json").write_text(json.dumps(config, indent=2))
        teachers = {}
        for kind in args.observations:
            for seed in args.seeds:
                stem = f"{kind}_{seed}"
                data, meta = make_dataset(kind, seed, args.ntrain, args.ntest)
                info = fit_teacher(data, seed, args, args.output, stem)
                info["quality"] = teacher_quality(data, seed)
                np.savez_compressed(args.output/f"{stem}_data.npz",
                                    **{f"{split}_{key}": value for split, ds in data.items() for key, value in ds.items()}, **meta)
                teachers[stem] = info
                (args.output/"teachers.json").write_text(json.dumps(teachers, indent=2))
        if args.phase == "prepare":
            return
    else:
        saved = json.loads((args.output/"config.json").read_text())
        for key in ("observations", "seeds", "budgets", "targets", "teacher_steps", "student_steps", "ntrain", "ntest", "source_hashes"):
            if saved[key] != config[key]:
                raise ValueError(f"Prepared experiment mismatch: {key}")
    if (args.output/"students.json").exists():
        p.error("Student results already exist; do not overwrite")
    teachers = json.loads((args.output/"teachers.json").read_text())
    results = []
    for kind in args.observations:
        for seed in args.seeds:
            stem = f"{kind}_{seed}"
            loaded = np.load(args.output/f"{stem}_data.npz")
            keys = ("factors", "a", "b", "target_a", "target_b")
            data = {split: {key: loaded[f"{split}_{key}"] for key in keys} for split in ("train", "val", "id", "heldout")}
            teacher_file = args.output/f"{stem}_teacher.pt"
            teacher_file_hash = hashlib.sha256(teacher_file.read_bytes()).hexdigest()
            for k in args.budgets:
                for rule in RULES:
                    results.append(fit_student(data, kind, seed, k, rule, teachers[stem]["teacher_hash"], args, args.output))
                    if hashlib.sha256(teacher_file.read_bytes()).hexdigest() != teacher_file_hash:
                        raise AssertionError("Frozen teacher checkpoint changed")
                    (args.output/"students.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
