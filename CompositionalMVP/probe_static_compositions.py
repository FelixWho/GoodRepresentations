"""Additional evaluation: the SAME cross-product feature probe for all rules.

No encoder training or test-time fitting. This supplements the original
raw-primitive/composed-output probes; its results are explicitly post-run.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import torch
import static_encoder as core


def cross_features(u):
    return np.column_stack([u]+[u[:,i:i+1]*u[:,j:j+1] for i,j in itertools.combinations(range(u.shape[1]),2)])


def probe(path):
    torch.set_num_threads(1)
    config=json.loads((path/"config.json").read_text())
    rows=json.loads((path/"students.json").read_text())
    result=[]
    for row in rows:
        stem=f"{row['observation']}_{row['seed']}"
        data=np.load(path/f"{stem}_data.npz")
        name=f"{stem}_k{row['primitives']}_{row['rule']}"
        state=torch.load(path/f"{name}.pt",map_location="cpu",weights_only=True)
        model=core.StructuredEncoder(14,row["primitives"],config["targets"],row["rule"],0).eval().requires_grad_(False)
        model.load_state_dict(state["student"])
        stats=(state["normalization_mean"],state["normalization_std"])
        with torch.no_grad():
            codes={split:core.normalize(model.backbone(core.tensor(data[f"{split}_a"])),stats).double().numpy()
                   for split in ("train","id","heldout")}
        train_factors=data["train_factors"]
        train_product=train_factors[:,0:1]*train_factors[:,1:2]
        weights=core.linear_fit(cross_features(codes["train"]),train_product)
        scores={}
        for split,u in codes.items():
            s=data[f"{split}_factors"]
            scores[split]=core.r2(s[:,0:1]*s[:,1:2],core.linear_predict(cross_features(u),weights))
        result.append(dict(observation=row["observation"],seed=row["seed"],primitives=row["primitives"],
                           rule=row["rule"],same_cross_feature_product_r2=scores))
    out=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             description="Post-run common cross-product linear probe, fitted on student training data only",runs=result)
    (path/"common_composition_probe.json").write_text(json.dumps(out,indent=2))
    for kind in config["observations"]:
        for k in config["budgets"]:
            print(kind,k,{rule:round(float(np.mean([r["same_cross_feature_product_r2"]["heldout"] for r in result
                if r["observation"]==kind and r["primitives"]==k and r["rule"]==rule])),3) for rule in core.RULES})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    probe(p.parse_args().path)
