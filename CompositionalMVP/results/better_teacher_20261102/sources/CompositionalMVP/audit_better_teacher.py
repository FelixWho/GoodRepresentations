"""Verify stronger-teacher gates/caches and unchanged static student fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import static_encoder as core
from better_teacher import DenoisingTeacher, verify_teacher, require_verified_teachers


def audit(path):
    torch.set_num_threads(1)
    config=json.loads((path/"config.json").read_text())
    teachers=json.loads((path/"teachers.json").read_text())
    rows=json.loads((path/"students.json").read_text())
    require_verified_teachers(teachers,len(config["observations"])*len(config["seeds"]))
    assert len(rows)==len(teachers)*len(config["budgets"])*4
    root=Path(__file__).parent.parent
    for rel,sha in config["source_hashes"].items():
        assert hashlib.sha256((path/"sources"/rel).read_bytes()).hexdigest()==sha
        assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==sha
    teacher_audit,student_audit={},{}
    for kind in config["observations"]:
        for seed in config["seeds"]:
            stem=f"{kind}_{seed}"
            data=np.load(path/f"{stem}_data.npz")
            saved=torch.load(path/f"{stem}_teacher.pt",map_location="cpu",weights_only=True)
            teacher=DenoisingTeacher(config["targets"]).eval().requires_grad_(False)
            teacher.load_state_dict(saved["weights"])
            assert core.digest_state(teacher)==teachers[stem]["teacher_hash"]
            mean,whitening=saved["mean"].numpy(),saved["whitening"].numpy()
            largest=0.
            with torch.no_grad():
                for split in ("train","val","id","heldout"):
                    for key in ("a","b"):
                        z=(teacher(core.tensor(data[f"{split}_{key}"])).double().numpy()-mean)@whitening
                        largest=max(largest,float(np.abs(z-data[f"{split}_target_{key}"]).max()))
            assert largest<1e-8
            tv=np.load(path/f"{stem}_teacher_data.npz")
            values={split:{key:tv[f"{split}_{key}"] for key in ("base","factors","a","b","nuisance_a","nuisance_b")}
                    for split in ("validation","corner_validation")}
            meta={key:data[key] for key in ("input_mean","input_std","rotation","frequency","phase")}
            gates=verify_teacher(teacher,values,meta,mean,whitening)
            assert gates["passed"]
            target_product={split:data[f"{split}_factors"][:,0:1]*data[f"{split}_factors"][:,1:2]
                            for split in ("train","val","id","heldout")}
            product_probe=core.linear_fit(data["train_target_a"],target_product["train"])
            teacher_audit[stem]=dict(cached_target_max_difference=largest,verification=gates,
                product_r2={split:core.r2(target_product[split],core.linear_predict(data[f"{split}_target_a"],product_probe))
                            for split in target_product})
            for k in config["budgets"]:
                matched=[r for r in rows if r["observation"]==kind and r["seed"]==seed and r["primitives"]==k]
                assert len({r["initial_backbone_hash"] for r in matched})==1
                for r in matched:
                    name=f"{stem}_k{k}_{r['rule']}"
                    checkpoint=torch.load(path/f"{name}.pt",map_location="cpu",weights_only=True)
                    model=core.StructuredEncoder(14,k,config["targets"],r["rule"],0).eval().requires_grad_(False)
                    model.load_state_dict(checkpoint["student"])
                    assert checkpoint["teacher_hash"]==teachers[stem]["teacher_hash"]==r["teacher_hash"]
                    with torch.no_grad():
                        u=core.normalize(model.backbone(core.tensor(data["train_a"])),
                            (checkpoint["normalization_mean"],checkpoint["normalization_std"])).double().numpy()
                    eig=np.linalg.eigvalsh(np.cov(u.T))
                    corr=np.corrcoef(u.T); np.fill_diagonal(corr,0)
                    weights=np.concatenate([p.detach().numpy().ravel() for p in model.readout.parameters()])
                    floor=0.
                    if r["rule"]!="neural":
                        count=k if r["rule"]=="sums" else k+k*(k-1)//2+(k if r["rule"]=="squares" else 0)
                        floor=max(0.,1-count/config["targets"])
                        assert r["scores"]["train"]["reconstruction_mse"]>=floor-1e-5
                    assert r["normalization"]["reference_variance_max_error"]<1e-5
                    student_audit[name]=dict(min_covariance_eigenvalue=float(eig[0]),
                        max_abs_correlation=float(np.abs(corr).max()),largest_abs_readout_weight=float(np.abs(weights).max()),
                        readout_parameter_norm=float(np.linalg.norm(weights)),feature_rank_floor=floor)
    out=dict(teachers=teacher_audit,students=student_audit,
             source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (path/"audit.json").write_text(json.dumps(out,indent=2))
    print(f"Verified {len(teacher_audit)} teachers passing every gate, exact caches, source hashes, and {len(student_audit)} paired static student checkpoints.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    audit(parser.parse_args().path)
