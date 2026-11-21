"""Import the completed v1 training run after an evaluation-only numerical fix."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identical(a, b, trail="checkpoint"):
    if torch.is_tensor(a):
        if not (torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)):
            raise RuntimeError("Tensor differs: " + trail)
        return 1
    if isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            raise RuntimeError("Dictionary differs: " + trail)
        return sum(identical(a[k], b[k], trail + "/" + str(k)) for k in a)
    if isinstance(a, (tuple, list)):
        if type(a) is not type(b) or len(a) != len(b):
            raise RuntimeError("Sequence differs: " + trail)
        return sum(identical(x, y, trail + "/" + str(i)) for i, (x, y) in enumerate(zip(a, b)))
    if a != b:
        raise RuntimeError("Value differs: " + trail)
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    old, new = args.source.resolve(), args.out.resolve()
    if old == new:
        raise RuntimeError("Original campaign must remain untouched")
    manifests = [json.loads((p / "manifest.json").read_text()) for p in (old, new)]
    hashes = [sha(p / "manifest.json") for p in (old, new)]
    for path, expected in zip((old, new), hashes):
        if (path / "manifest.sha256").read_text().strip() != expected:
            raise RuntimeError("Manifest digest mismatch")
    a, b = manifests
    if a.keys() != b.keys():
        raise RuntimeError("Manifest schema changed")
    for key in a.keys() - {"created_utc", "code_hashes", "evaluation_spec"}:
        if a[key] != b[key]:
            raise RuntimeError("Scientific/runtime setting differs: " + key)
    old_evaluation, new_evaluation = dict(a["evaluation_spec"]), dict(b["evaluation_spec"])
    old_solver = old_evaluation.pop("probe_solver")
    new_solver = new_evaluation.pop("probe_solver")
    if old_evaluation != new_evaluation:
        raise RuntimeError("Evaluation settings changed beyond the solver allowance")
    if old_solver != "projected gradient with FISTA; stop projected-gradient infinity norm <1e-8; max20000":
        raise RuntimeError("Unexpected original solver specification")
    if new_solver != "projected gradient with FISTA; stop projected-gradient infinity norm <1e-8; max200000; recompute final residual before unchanged1e-7 acceptance":
        raise RuntimeError("Unexpected corrected solver specification")
    changed = {name for name in a["code_hashes"] if a["code_hashes"][name] != b["code_hashes"].get(name)}
    if changed != {"matryoshka_evaluate.py"} or a["code_hashes"].keys() != b["code_hashes"].keys():
        raise RuntimeError("Import permits the independently reviewed evaluator-only fix")
    relative = Path("runs/mixed_image/nested/seed_0")
    source, target = old / relative, new / relative
    original = source / "final.pt"
    expected = json.loads((source / "training_complete.json").read_text())
    original_hash = sha(original)
    if expected["final_sha256"] != original_hash:
        raise RuntimeError("Original checkpoint hash differs")
    state = torch.load(original, map_location="cpu", weights_only=False)
    identity = {"manifest_sha256": hashes[0], "family": "mixed_image", "condition": "nested",
                "seed": 0, "step": 50000, "budget": 50000}
    if any(state.get(k) != v or expected.get(k) != v for k, v in identity.items()):
        raise RuntimeError("Original run is not the completed approved training run")
    if (target / "final.pt").exists() or (target / "training_complete.json").exists():
        raise RuntimeError("Refusing to overwrite imported artifacts")
    target.mkdir(parents=True, exist_ok=True)
    provenance = {
        "reason": "Evaluation-only solver iteration allowance increased; training is unchanged.",
        "source_manifest": str(old / "manifest.json"), "source_manifest_sha256": hashes[0],
        "source_checkpoint": str(original), "source_checkpoint_sha256": original_hash,
        "source_training_log_sha256": sha(source / "training.jsonl"),
        "destination_manifest_sha256": hashes[1],
        "original_probe_solver": old_solver, "corrected_probe_solver": new_solver,
    }
    imported = state | {"manifest_sha256": hashes[1], "import_provenance": provenance}
    torch.save(imported, target / "final.pt")
    loaded = torch.load(target / "final.pt", map_location="cpu", weights_only=False)
    comparison = {k: v for k, v in loaded.items() if k != "import_provenance"}
    comparison["manifest_sha256"] = hashes[0]
    tensors = identical(state, comparison)
    if loaded["import_provenance"] != provenance:
        raise RuntimeError("Imported provenance differs")
    shutil.copyfile(source / "training.jsonl", target / "training.jsonl")
    if sha(target / "training.jsonl") != provenance["source_training_log_sha256"]:
        raise RuntimeError("Training log changed")
    imported_hash = sha(target / "final.pt")
    completion = expected | {"manifest_sha256": hashes[1], "final_sha256": imported_hash,
                             "import_provenance": provenance}
    (target / "training_complete.json").write_text(json.dumps(completion, indent=2) + "\n")
    record = provenance | {"destination_checkpoint_sha256": imported_hash,
                           "exactly_equal_tensor_fields": tensors,
                           "all_nonprovenance_fields_identical": True,
                           "training_log_identical": True, "changed_source_files": sorted(changed)}
    (new / "training_import_verification.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
