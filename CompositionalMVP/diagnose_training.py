"""Replay static students, then extend training; never select on held-out data.

The initial 4,000 updates must reproduce the original selected checkpoint
exactly. Teachers, observations, objective, normalization and architecture stay
fixed. All checkpoints are selected by the original ID validation objective.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
import time

import numpy as np
import torch

import static_encoder as core


MILESTONES = (4000, 8000, 12000, 16000)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_data(path, kind, seed):
    with np.load(Path(path)/f"{kind}_{seed}_data.npz") as source:
        return {split: {key: source[f"{split}_{key}"] for key in
                        ("factors", "a", "b", "target_a", "target_b")}
                for split in ("train", "val", "id", "heldout")}


def run_one(source, output, row):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source, output = Path(source), Path(output)
    kind, seed, k, rule = (row[key] for key in ("observation", "seed", "primitives", "rule"))
    name = f"{kind}_{seed}_k{k}_{rule}"
    if (output/f"{name}.json").exists():
        return json.loads((output/f"{name}.json").read_text())
    start = time.monotonic()
    data = load_data(source, kind, seed)
    model = core.StructuredEncoder(14, k, 8, rule, seed+50000)
    assert core.digest_state(model.backbone) == row["initial_backbone_hash"]
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    tr = data["train"]
    reference = core.tensor(np.concatenate([tr["a"][:512], tr["b"][:512]]))
    tensors = {sp: {key: core.tensor(data[sp][key]) for key in ("a", "b", "target_a", "target_b")}
               for sp in ("train", "val")}
    generator = torch.Generator().manual_seed(seed+80000)
    best, best_state, best_step = float("inf"), None, None
    history, milestones = [], {}
    for step in range(1, MILESTONES[-1]+1):
        if step == 12001:
            for group in optimizer.param_groups:
                group["lr"] = .0005
        index = torch.randint(len(tr["a"]), (256,), generator=generator)
        loss, _ = core.student_objective(model, **{key: value[index] for key, value in tensors["train"].items()},
                                         reference=reference)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name}: nonfinite loss at step {step}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 200 == 0:
            with torch.no_grad():
                val, parts = core.student_objective(model, **tensors["val"], reference=reference)
                train, train_parts = core.student_objective(model, **tensors["train"], reference=reference)
            history.append(dict(step=step, learning_rate=optimizer.param_groups[0]["lr"],
                                validation_objective=float(val), training_objective=float(train),
                                validation_fidelity=float(parts["fidelity"]),
                                validation_consistency=float(parts["agreement"]),
                                training_fidelity=float(train_parts["fidelity"])))
            if float(val) < best:
                best, best_step, best_state = float(val), step, copy.deepcopy(model.state_dict())
        if step in MILESTONES:
            last_state = copy.deepcopy(model.state_dict())
            model.load_state_dict(best_state)
            if step == 4000:
                original = torch.load(source/f"{name}.pt", map_location="cpu", weights_only=True)
                assert all(torch.equal(value, original["student"][key]) for key, value in best_state.items()), name
                replay_exact = True
            model.eval()
            scores, audit, stats = core.evaluate_student(model, data, reference)
            if step == 4000:
                assert abs(scores["heldout"]["single_factor_r2"]-row["scores"]["heldout"]["single_factor_r2"]) < 1e-10
            milestones[str(step)] = dict(selected_step=best_step, scores=scores, normalization=audit)
            torch.save(dict(student=best_state, normalization_mean=stats[0], normalization_std=stats[1],
                            selected_step=best_step, teacher_hash=row["teacher_hash"]), output/f"{name}_at{step}.pt")
            model.load_state_dict(last_state)
            model.train()
    torch.save(dict(student=model.state_dict(), optimizer=optimizer.state_dict(),
                    generator=generator.get_state(), step=step), output/f"{name}_last.pt")
    result = {key: row[key] for key in ("observation", "seed", "primitives", "rule", "teacher_hash", "initial_backbone_hash")}
    result.update(replay_exact=replay_exact, milestones=milestones, history=history,
                  elapsed_seconds=time.monotonic()-start)
    (output/f"{name}.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    baseline = json.loads((args.source/"students.json").read_text())
    files = sorted(args.source.glob("*_data.npz"))+sorted(args.source.glob("*_teacher.pt"))+sorted(args.source.glob("*_k*.pt"))
    inputs = {str(path.resolve()): sha(path) for path in files}
    spec = dict(source=str(args.source.resolve()), milestones=MILESTONES,
                learning_rates={"1_to_12000": .002, "12001_to_16000": .0005},
                selection="minimum original ID validation objective over prefix, including baseline",
                task="same_snapshot_other_view_teacher_reconstruction", input_sha256=inputs,
                code_sha256=sha(__file__), core_sha256=sha(core.__file__))
    if (args.output/"config.json").exists():
        assert json.loads((args.output/"config.json").read_text()) == json.loads(json.dumps(spec))
    else:
        (args.output/"config.json").write_text(json.dumps(spec, indent=2))
        shutil.copy2(__file__, args.output/Path(__file__).name)
        shutil.copy2(core.__file__, args.output/Path(core.__file__).name)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(run_one, args.source, args.output, row) for row in baseline]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            name = f"{result['observation']}_{result['seed']}_k{result['primitives']}_{result['rule']}"
            before, after = [result["milestones"][str(step)]["scores"]["heldout"] for step in (4000, 16000)]
            print(f"{len(results)}/48 {name}: heldout NMSE {before['reconstruction_nmse']:.4f} -> {after['reconstruction_nmse']:.4f}; "
                  f"separate-factor R2 {before['single_factor_r2']:.3f} -> {after['single_factor_r2']:.3f}", flush=True)
            (args.output/"students.json").write_text(json.dumps(sorted(results, key=lambda r:
                (r["observation"], r["seed"], r["primitives"], r["rule"])), indent=2))
    assert len(results) == 48 and all(result["replay_exact"] for result in results)
    assert all(sha(path) == value for path, value in inputs.items())
    (args.output/"integrity.json").write_text(json.dumps(dict(exact_baseline_replays=48,
                                                              frozen_inputs_unchanged=True), indent=2))


if __name__ == "__main__":
    main()
