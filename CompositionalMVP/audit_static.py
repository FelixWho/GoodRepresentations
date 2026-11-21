"""Post-run audit; does not change training, select seeds, or refit encoders."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from static_encoder import (DenseEncoder, StructuredEncoder, digest_state, tensor,
                            linear_fit, linear_predict, normalize, reference_stats, r2)


def correlated_coordinate_control():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(2, 4096))
    ba, bb = b+.1*rng.normal(size=len(b)), b+.1*rng.normal(size=len(b))
    records = []
    for eps in (1., .1, .01, .001):
        raw_a = np.column_stack([a, a+eps*ba])
        raw_b = np.column_stack([a, a+eps*bb])
        ref = torch.tensor(np.concatenate([raw_a, raw_b]), dtype=torch.float64)
        stats = reference_stats(ref)
        ua = normalize(torch.tensor(raw_a), stats).numpy()
        ub = normalize(torch.tensor(raw_b), stats).numpy()
        w = linear_fit(ua, ba[:, None])
        records.append(dict(epsilon=eps, consistency=float(np.mean((ua-ub)**2)),
                            cross_view_prediction_mse=float(np.mean((linear_predict(ua,w)-bb[:, None])**2)),
                            readout_norm=float(np.linalg.norm(w[1:])),
                            min_covariance_eigenvalue=float(np.linalg.eigvalsh(np.cov(ua.T))[0])))
    return records


def audit(path):
    torch.set_num_threads(1)
    cfg=json.loads((path/"config.json").read_text())
    teachers=json.loads((path/"teachers.json").read_text())
    rows=json.loads((path/"students.json").read_text())
    expected=len(cfg["observations"])*len(cfg["seeds"])*len(cfg["budgets"])*4
    if len(rows)!=expected:
        raise AssertionError(f"Expected {expected} complete fits")
    source_root=Path(__file__).parent.parent
    for rel, expected_hash in cfg["source_hashes"].items():
        assert hashlib.sha256((path/"sources"/rel).read_bytes()).hexdigest()==expected_hash
        assert hashlib.sha256((source_root/rel).read_bytes()).hexdigest()==expected_hash
    teacher_audit, student_audit={},{}
    for kind in cfg["observations"]:
        for seed in cfg["seeds"]:
            stem=f"{kind}_{seed}"
            ds=np.load(path/f"{stem}_data.npz")
            # Own generated checkpoint contains NumPy calibration arrays.
            saved=torch.load(path/f"{stem}_teacher.pt", map_location="cpu", weights_only=False)
            teacher=DenseEncoder(outputs=cfg["targets"]).eval().requires_grad_(False)
            teacher.load_state_dict(saved["weights"])
            assert digest_state(teacher)==teachers[stem]["teacher_hash"]
            maximum=0.
            with torch.no_grad():
                for split in ("train","val","id","heldout"):
                    for view in ("a","b"):
                        raw=teacher(tensor(ds[f"{split}_{view}"])).double().numpy()
                        target=(raw-saved["mean"])@saved["whitening"]
                        maximum=max(maximum,float(np.abs(target-ds[f"{split}_target_{view}"]).max()))
            assert maximum<1e-8, maximum
            train_target=ds["train_target_a"]
            product_train=ds["train_factors"][:,0:1]*ds["train_factors"][:,1:2]
            product_probe=linear_fit(train_target,product_train)
            teacher_audit[stem]=dict(cached_target_max_difference=maximum, teacher_hash_verified=True,
                product_r2={split:r2(ds[f"{split}_factors"][:,0:1]*ds[f"{split}_factors"][:,1:2],
                                      linear_predict(ds[f"{split}_target_a"],product_probe))
                            for split in ("train","val","id","heldout")})
            for k in cfg["budgets"]:
                paired=[r for r in rows if r["observation"]==kind and r["seed"]==seed and r["primitives"]==k]
                assert len({r["initial_backbone_hash"] for r in paired})==1
                assert all(r["teacher_hash"]==teachers[stem]["teacher_hash"] for r in paired)
                for row in paired:
                    rule=row["rule"]
                    name=f"{stem}_k{k}_{rule}"
                    state=torch.load(path/f"{name}.pt", map_location="cpu", weights_only=True)
                    model=StructuredEncoder(14,k,cfg["targets"],rule,0).eval().requires_grad_(False)
                    model.load_state_dict(state["student"])
                    stats=(state["normalization_mean"],state["normalization_std"])
                    with torch.no_grad():
                        u=normalize(model.backbone(tensor(ds["train_a"])),stats).double().numpy()
                    covariance=np.cov(u.T)
                    eigen=np.linalg.eigvalsh(covariance)
                    corr=np.corrcoef(u.T)
                    np.fill_diagonal(corr,0)
                    weights=np.concatenate([p.detach().numpy().ravel() for p in model.readout.parameters()])
                    floor=0.
                    if rule!="neural":
                        m=k if rule=="sums" else k+k*(k-1)//2+(k if rule=="squares" else 0)
                        floor=max(0.,1-m/cfg["targets"])
                        assert row["scores"]["train"]["reconstruction_mse"]>=floor-1e-5
                    assert row["normalization"]["reference_variance_max_error"]<1e-5
                    student_audit[name]=dict(min_covariance_eigenvalue=float(eigen[0]),
                        covariance_eigenvalues=eigen.tolist(), max_abs_coordinate_correlation=float(np.abs(corr).max()),
                        readout_parameter_norm=float(np.linalg.norm(weights)),
                        readout_parameter_rms=float(np.sqrt(np.mean(weights**2))),
                        largest_abs_readout_parameter=float(np.abs(weights).max()),
                        train_affine_feature_rank_floor=floor,
                        whole_train_primitive_variances=u.var(0).tolist())
    result=dict(teachers=teacher_audit,students=student_audit,
                correlated_coordinate_control=correlated_coordinate_control(),
                audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (path/"audit.json").write_text(json.dumps(result,indent=2))
    print(f"Verified {len(teacher_audit)} frozen teachers and cached targets; {len(student_audit)} student checkpoints, paired initializations, reference variances, rank floors, and source hashes.")
    print("Minimum normalized training covariance eigenvalue:",min(v["min_covariance_eigenvalue"] for v in student_audit.values()))
    print("Largest coordinate correlation:",max(v["max_abs_coordinate_correlation"] for v in student_audit.values()))
    print("Largest readout parameter magnitude:",max(v["largest_abs_readout_parameter"] for v in student_audit.values()))
    print("Remaining correlated-coordinate shortcut:",result["correlated_coordinate_control"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    audit(p.parse_args().path)
