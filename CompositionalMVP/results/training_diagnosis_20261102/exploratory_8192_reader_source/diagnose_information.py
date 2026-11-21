"""Can labeled diagnostic readers recover factors from FROZEN cross-rule codes?

ID readers see only the original student train/validation support. Full-range
readers see independent teacher-pretraining examples, including the missing
combination. The latter measure recoverability, NOT unsupervised generalization.
Neither reader updates or selects the student. Original tests remain untouched.
"""
from __future__ import annotations
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch
from torch import nn
import static_encoder as core


def run_one(source, extended, kind, seed, budget):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source, extended = Path(source), Path(extended)
    file = (source/f"{kind}_{seed}_k5_cross.pt" if budget == 4000 else
            extended/f"{kind}_{seed}_k5_cross_at16000.pt")
    checkpoint = torch.load(file, map_location="cpu", weights_only=True)
    model = core.StructuredEncoder(14, 5, 8, "cross", 0).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["student"])
    stats = checkpoint["normalization_mean"], checkpoint["normalization_std"]
    def codes(x):
        with torch.no_grad():
            return core.normalize(model.backbone(core.tensor(x)), stats).numpy()
    with np.load(source/f"{kind}_{seed}_data.npz") as data:
        values = {sp: dict(x=codes(data[f"{sp}_a"]), y=data[f"{sp}_factors"])
                  for sp in ("train", "val", "id", "heldout")}
    teacher_data_file = source/f"{kind}_{seed}_teacher_data.npz"
    with np.load(teacher_data_file) as data:
        broad_x, broad_y = codes(data["pretrain_a"][:10240]), data["pretrain_factors"][:10240]
    results = {}
    for support in ("id", "full_range"):
        calibration, validation = ((values["train"], values["val"]) if support == "id" else
            (dict(x=broad_x[:8192], y=broad_y[:8192]), dict(x=broad_x[8192:], y=broad_y[8192:])))
        mean, std = calibration["x"].mean(0), calibration["x"].std(0)
        tx, ty = core.tensor((calibration["x"]-mean)/std), core.tensor(calibration["y"])
        vx, vy = core.tensor((validation["x"]-mean)/std), core.tensor(validation["y"])
        with torch.random.fork_rng():
            torch.manual_seed(seed+445566)
            reader = nn.Sequential(nn.Linear(5, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 3))
        optimizer = torch.optim.Adam(reader.parameters(), lr=.002)
        generator = torch.Generator().manual_seed(seed+556677)
        best, state, selected = float("inf"), None, None
        for step in range(1, 3001):
            index = torch.randint(len(tx), (256,), generator=generator)
            loss = (reader(tx[index])-ty[index]).square().mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            if step % 250 == 0:
                with torch.no_grad():
                    val = float((reader(vx)-vy).square().mean())
                if val < best:
                    best, state, selected = val, copy.deepcopy(reader.state_dict()), step
        reader.load_state_dict(state)
        reader.eval()
        with torch.no_grad():
            scores = {sp: core.r2(ds["y"], reader(core.tensor((ds["x"]-mean)/std)).numpy())
                      for sp, ds in values.items()}
            scores["calibration"] = core.r2(calibration["y"], reader(tx).numpy())
            scores["reader_validation"] = core.r2(validation["y"], reader(vx).numpy())
        results[support] = dict(selected_reader_step=selected, scores=scores)
    return dict(observation=kind, seed=seed, rule="cross", primitives=5, training_budget=budget,
                checkpoint_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                calibration_file_sha256=hashlib.sha256(teacher_data_file.read_bytes()).hexdigest(), readers=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("extended", type=Path)
    parser.add_argument("--budgets", nargs="+", type=int, default=[4000, 16000])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    jobs = [(kind, seed, budget) for kind in ("linear", "nonlinear") for seed in (0, 1, 2) for budget in args.budgets]
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(run_one, args.source, args.extended, *job) for job in jobs]
        for future in as_completed(futures):
            r = future.result()
            results.append(r)
            print(r["observation"], r["seed"], r["training_budget"],
                  {name: round(values["scores"]["heldout"], 3) for name, values in r["readers"].items()}, flush=True)
    args.output.write_text(json.dumps(dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note="Full-range readers use supervised independent calibration that includes missing combinations; recoverability only.",
        results=results), indent=2))


if __name__ == "__main__":
    main()
