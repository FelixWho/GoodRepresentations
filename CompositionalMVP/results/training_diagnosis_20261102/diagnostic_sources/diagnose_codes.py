"""Post-hoc audits of frozen static encoders; no student training or selection.

Decode physical factors through the existing teacher decoder. Compare the
learned objective to true-factor oracle codes. Test whether distinct-coordinate
products can represent squares, both algebraically and in fitted encoders.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

import static_encoder as core
from better_teacher import DenoisingTeacher, inverse_observation


def cross(x):
    return np.column_stack([x]+[x[:, i]*x[:, j] for i, j in itertools.combinations(range(x.shape[1]), 2)])


def full_quadratic(x):
    return np.column_stack([cross(x), x*x])


def oracle_audit(data):
    # Labels are used ONLY to grade the objective's compatibility with correct
    # variables. These codes are never supplied to a student.
    tr = data["train_factors"]
    mean, std = tr.mean(0), tr.std(0)
    normalized = {sp: (data[f"{sp}_factors"]-mean)/std for sp in ("train", "id", "heldout")}
    # Two redundant linear mixtures, each train-standardized, keep K=5 while
    # preserving the three real factors. Their cross-products span all squares.
    mixes = {sp: np.column_stack([u, u.sum(1), u@np.array([1., -1., .5])]) for sp, u in normalized.items()}
    mu, sigma = mixes["train"].mean(0), mixes["train"].std(0)
    mixes = {sp: (u-mu)/sigma for sp, u in mixes.items()}
    features = {"true_factors_cross": {sp: cross(u) for sp, u in normalized.items()},
                "true_factors_quadratic": {sp: full_quadratic(u) for sp, u in normalized.items()},
                "redundant_mixtures_cross": {sp: cross(u) for sp, u in mixes.items()}}
    target = (data["train_target_a"]+data["train_target_b"])/2
    result = {}
    for name, phi in features.items():
        weights = core.linear_fit(phi["train"], target)
        result[name] = {}
        for split in phi:
            pred = core.linear_predict(phi[split], weights)
            ya, yb = [data[f"{split}_target_{key}"] for key in ("a", "b")]
            error = (np.mean((pred-ya)**2)+np.mean((pred-yb)**2))/2
            result[name][split] = dict(reconstruction_mse=float(error),
                reconstruction_nmse=float(error/((np.mean(ya*ya)+np.mean(yb*yb))/2)))
    # An exact representational loophole: independent variables + their sum
    # suffice to express every square using products of different coordinates.
    square_weights = core.linear_fit(cross(mixes["train"]), normalized["train"]**2)
    result["redundant_mixtures_square_max_error"] = max(float(np.abs(
        core.linear_predict(cross(mixes[sp]), square_weights)-normalized[sp]**2).max()) for sp in normalized)
    assert result["redundant_mixtures_square_max_error"] < 1e-10
    for sp in normalized:
        assert abs(result["true_factors_quadratic"][sp]["reconstruction_mse"]-
                   result["redundant_mixtures_cross"][sp]["reconstruction_mse"]) < 1e-8
    raw_weights = core.linear_fit(data["train_a"], tr)
    result["raw_sensor_factor_r2"] = {sp: core.r2(data[f"{sp}_factors"],
        core.linear_predict(data[f"{sp}_a"], raw_weights)) for sp in normalized}
    return result


@torch.no_grad()
def code_audit(model, checkpoint, data, teacher, teacher_checkpoint, meta):
    stats = checkpoint["normalization_mean"], checkpoint["normalization_std"]
    u = {sp: core.normalize(model.backbone(core.tensor(data[f"{sp}_a"])), stats).double().numpy()
         for sp in ("train", "id", "heldout")}
    linear_weights = core.linear_fit(u["train"], u["train"]**2)
    cross_weights = core.linear_fit(cross(u["train"]), u["train"]**2)
    redundancy_weights = core.redundancy_fit(u["train"])
    train_z = model.reconstruct(core.tensor(u["train"])).double().numpy()
    sums_surrogate = core.linear_fit(u["train"], train_z)
    self_surrogate = core.linear_fit(np.column_stack([u["train"], u["train"]**2]), train_z)
    inv_whitening = np.linalg.inv(teacher_checkpoint["whitening"].numpy())
    mean = teacher_checkpoint["mean"].numpy()
    out = {}
    for sp, values in u.items():
        z = model.reconstruct(core.tensor(values)).double().numpy()
        teacher_latent = z@inv_whitening+mean
        predicted_observation = teacher.decoder(core.tensor(teacher_latent)).double().numpy()
        factor_prediction = inverse_observation(predicted_observation, meta)
        y = data[f"{sp}_factors"]
        factor_r2 = 1-((factor_prediction-y)**2).mean(0)/y.var(0)
        actual_teacher = teacher.denoise(core.tensor(data[f"{sp}_a"])).double().numpy()
        teacher_factor_r2 = core.r2(y, inverse_observation(actual_teacher, meta))
        eig = np.linalg.eigvalsh(np.cov(values.T))
        sums_error = float(np.mean((core.linear_predict(values, sums_surrogate)-z)**2))
        self_error = float(np.mean((core.linear_predict(np.column_stack([values, values**2]), self_surrogate)-z)**2))
        teacher_error = float(np.mean((z-data[f"{sp}_target_b"])**2))
        out[sp] = dict(decoded_factor_r2=float(factor_r2.mean()), decoded_factor_r2_each=factor_r2.tolist(),
                       teacher_decoded_factor_r2=teacher_factor_r2,
                       square_from_linear_r2=core.r2(values**2, core.linear_predict(values, linear_weights)),
                       square_from_cross_r2=core.r2(values**2, core.linear_predict(cross(values), cross_weights)),
                       sums_surrogate_mse=sums_error, self_squares_surrogate_mse=self_error,
                       self_squares_surrogate_relative_to_teacher_error=self_error/max(teacher_error, 1e-15),
                       nonlinear_redundancy_r2=core.redundancy_score(values, redundancy_weights),
                       covariance_eigenvalues=eig.tolist())
    # Controlled nuisance intervention on the exact same clean snapshots.
    base = data["id_base"]
    rng = np.random.default_rng(45454)
    views = [np.column_stack([base, rng.normal(size=(len(base), 2))]) for _ in range(2)]
    codes = [core.normalize(model.backbone(core.tensor(view)), stats).double().numpy() for view in views]
    out["nuisance_only_mse"] = float(np.mean((codes[0]-codes[1])**2))
    for sp in ("id", "heldout"):
        base = data[f"{sp}_base"]
        fresh = [np.column_stack([base+.01*rng.normal(size=base.shape), rng.normal(size=(len(base), 2))])
                 for _ in range(2)]
        codes = [core.normalize(model.backbone(core.tensor(view)), stats).double().numpy() for view in fresh]
        out[sp]["fresh_view_primitive_mse"] = float(np.mean((codes[0]-codes[1])**2))
    weights = np.concatenate([p.numpy().ravel() for p in model.readout.parameters()])
    out["max_abs_readout_weight"] = float(np.abs(weights).max())
    return out


def audit(source, output, extended=None):
    torch.set_num_threads(1)
    baseline = json.loads((source/"students.json").read_text())
    rows, oracles = [], {}
    for kind in ("linear", "nonlinear"):
        for seed in (0, 1, 2):
            stem = f"{kind}_{seed}"
            with np.load(source/f"{stem}_data.npz") as loaded:
                data = {key: loaded[key] for key in loaded.files}
            meta = {key: data[key] for key in ("input_mean", "input_std", "rotation", "frequency", "phase")}
            oracles[stem] = oracle_audit(data)
            teacher_checkpoint = torch.load(source/f"{stem}_teacher.pt", map_location="cpu", weights_only=True)
            teacher = DenoisingTeacher(8).eval().requires_grad_(False)
            teacher.load_state_dict(teacher_checkpoint["weights"])
            matched = [row for row in baseline if row["observation"] == kind and row["seed"] == seed]
            for row in matched:
                name = f"{stem}_k{row['primitives']}_{row['rule']}"
                checkpoints = [(4000, source/f"{name}.pt")]
                if extended:
                    checkpoints.append((16000, extended/f"{name}_at16000.pt"))
                for step, file in checkpoints:
                    checkpoint = torch.load(file, map_location="cpu", weights_only=True)
                    assert checkpoint["teacher_hash"] == row["teacher_hash"]
                    model = core.StructuredEncoder(14, row["primitives"], 8, row["rule"], 0).eval().requires_grad_(False)
                    model.load_state_dict(checkpoint["student"])
                    result = {key: row[key] for key in ("observation", "seed", "primitives", "rule")}
                    result.update(training_budget=step, checkpoint_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                                  audit=code_audit(model, checkpoint, data, teacher, teacher_checkpoint, meta))
                    rows.append(result)
    assert len(rows) == (96 if extended else 48)
    result = dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  note="Factor labels and known sensor inverse are evaluation only; no fitted student changes.",
                  students=rows, true_factor_oracles=oracles)
    output.write_text(json.dumps(result, indent=2))
    print(f"Audited {len(rows)} frozen student checkpoints and {len(oracles)} teacher dictionaries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--extended", type=Path)
    args = parser.parse_args()
    audit(args.source, args.output, args.extended)
