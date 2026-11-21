"""Matched CPU continuations of completed runs with the identical loss/model class."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from matryoshka_core import load_model, noise_bank
from matryoshka_data import generate, stable_seed
from matryoshka_train import optimizer_for
from diagnose_matryoshka import save, sha, read_clean, from_clean

SPEC = {
    "steps": 2000, "batch_size": 32, "device": "cpu", "threads": 2,
    "arms": ["continue", "smaller_lr", "reset_optimizer", "desaturate_reset"],
    "objective": "Unchanged mean reconstruction MSE over widths8/16/32/64; unchanged noise0.05 and projections.",
    "continue": "Original AdamW state and learning rate0.0003.",
    "smaller_lr": "Original AdamW state, only learning rate changed to0.00003.",
    "reset_optimizer": "Same initial weights, fresh AdamW at0.0003; all other optimizer settings unchanged.",
    "desaturate_reset": "Same as optimizer reset plus one-time scaling of each final reader affine output by1/max(source-training RMS preactivation,1). Same model class, no new layer/penalty/target; scale measured on1024 training observations without labels.",
    "evaluation": "Fixed1024 independent source-distribution observations and4 paired noise draws, original input standardization.",
    "randomness": "Saved data-sampling state resumed; identical indices across all arms per seed. Fresh identical CPU port-noise banks across arms, not a claim of bitwise MPS continuation.",
    "selection": "After exactly2000 updates choose the non-continuation arm with smallest mean source loss across both seeds. Only if it lowers that loss by20percent for EACH seed, run the full frozen composition evaluator on that arm and matched continue arm for both seeds. Otherwise report this short continuation as inconclusive about rescue; no additional tuning.",
    "scope": "Posthoc optimization diagnosis. Original admitted campaign/checkpoints/objective remain unchanged.",
}


@torch.no_grad()
def evaluate_loss(model, x):
    clean = read_clean(model,x)
    values = np.zeros((len(x),4))
    for start in range(0,len(x),64):
        b=x[start:start+64]; c=clean[start:start+64]
        for repeat in range(4):
            bank=noise_bank(len(b),seed=stable_seed("optimization_eval",start,repeat))
            values[start:start+len(b)] += from_clean(model,c,b,bank).numpy()/4
    return {"nested_loss":float(values.mean()),
            "prefix_losses":{str(m):float(values[:,i].mean()) for i,m in enumerate((8,16,32,64))},
            "saturation_0_99":float((clean.abs()>.99).float().mean()),
            "mean_tanh_derivative":float((1-clean.square()).mean()),
            "per_configuration_loss":values.mean(1).tolist()}


def execute(campaign, out, source_record, arm, x, calibration_x, validation_x):
    seed=source_record["seed"]
    folder=out/f"seed_{seed}"/arm
    final=folder/"result.json"
    if final.exists():return json.loads(final.read_text())
    folder.mkdir(parents=True,exist_ok=True)
    source=Path(source_record["folder"])/"final.pt"
    if sha(source)!=source_record["checkpoint_sha256"]:raise RuntimeError("Original checkpoint changed")
    model,payload=load_model(source,"cpu")
    original={name:t.detach().clone() for name,t in model.state_dict().items()}
    optimizer=optimizer_for(model)
    if arm in ("continue","smaller_lr"):
        optimizer.load_state_dict(payload["optimizer"])
    if arm=="smaller_lr":
        for group in optimizer.param_groups:group["lr"]=.00003
    scales=None
    if arm=="desaturate_reset":
        with torch.no_grad():
            pre=torch.cat([model.reader[:-1](b) for b in calibration_x.split(64)])
            scale=1/pre.square().mean(0).sqrt().clamp(min=1)
            model.reader[-2].weight.mul_(scale[:,None]); model.reader[-2].bias.mul_(scale)
            scales={"min":float(scale.min()),"median":float(scale.median()),"max":float(scale.max())}
    else:
        if not all(torch.equal(original[k],v) for k,v in model.state_dict().items()):
            raise RuntimeError("Unexpected initial weight changes")
    changes=[name for name,t in model.state_dict().items() if not torch.equal(t,original[name])]
    if arm=="desaturate_reset" and set(changes)-{"reader.4.weight","reader.4.bias"}:
        raise RuntimeError("Desaturation changed more than the final reader affine parameters")
    rng=np.random.default_rng();rng.bit_generator.state=copy.deepcopy(payload["data_rng"])
    initial=evaluate_loss(model,validation_x)
    timeline=[{"step":0,"evaluation":initial}]
    digest=hashlib.sha256();started=time.perf_counter()
    for step in range(1,SPEC["steps"]+1):
        ids=rng.integers(0,len(x),size=SPEC["batch_size"])
        digest.update(ids.tobytes())
        b=x[ids]
        bank=noise_bank(len(b),seed=stable_seed("optimization_train",seed,step))
        optimizer.zero_grad(set_to_none=True)
        loss,_=model.loss(b,objective="nested",noise=bank)
        loss.backward();optimizer.step();model.project_()
        if step in (200,500,1000,2000):
            measured=evaluate_loss(model,validation_x)
            timeline.append({"step":step,"evaluation":measured})
            print(json.dumps({"seed":seed,"arm":arm,"step":step,"loss":measured["nested_loss"],
                              "saturation":measured["saturation_0_99"]}),flush=True)
    metadata={"family":source_record["family"],"condition":"diagnostic_"+arm,"seed":seed,
              "step":payload["step"]+SPEC["steps"],"source_step":payload["step"],
              "source_checkpoint_sha256":source_record["checkpoint_sha256"],
              "manifest_sha256":sha(out/"optimization_protocol.json"),
              "model_config":model.export_config(),"model":model.state_dict(),
              "optimizer":optimizer.state_dict(),"data_rng":rng.bit_generator.state}
    torch.save(metadata,folder/"final.pt")
    result={"seed":seed,"arm":arm,"source_record":source_record,"spec":SPEC,
            "initial_changed_fields":changes,"desaturation_scales":scales,
            "training_indices_sha256":digest.hexdigest(),"timeline":timeline,
            "final_checkpoint_sha256":sha(folder/"final.pt"),"training_seconds":time.perf_counter()-started}
    save(final,result)
    if sha(source)!=source_record["checkpoint_sha256"]:raise RuntimeError("Source checkpoint was modified")
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--diagnosis",type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(SPEC["threads"])
    frozen=json.loads((args.diagnosis/"diagnosis_manifest.json").read_text())
    campaign=Path(frozen["campaign"]);out=args.diagnosis/"optimization"
    out.mkdir(parents=True,exist_ok=True)
    cases=[r for r in frozen["runs"] if r["condition"]=="nested"]
    if len(cases)!=2 or any(r["family"]!="mixed_image" for r in cases):
        raise RuntimeError("This fixed diagnosis covers the two completed Matryoshka seeds in the first world")
    protocol={"spec":SPEC,"source_sha256":sha(__file__),"cases":cases,
              "diagnosis_manifest_sha256":sha(args.diagnosis/"diagnosis_manifest.json")}
    path=out/"optimization_protocol.json"
    if path.exists() and json.loads(path.read_text())!=protocol:raise RuntimeError("Protocol changed")
    if not path.exists():save(path,protocol)
    stats=np.load(campaign/"data/mixed_image/statistics.npz")
    raw=np.load(campaign/"data/mixed_image/observations.npy",mmap_mode="r")
    x=torch.from_numpy((raw-stats["mean"])/stats["std"])
    ids=np.random.default_rng(882392).choice(len(x),1024,replace=False)
    calibration_x=x[ids]
    batch=generate("mixed_image","diagnosis_eval_v1",1024,seed=20261104)
    validation_x=torch.from_numpy((batch.x-stats["mean"])/stats["std"])
    results=[]
    for case in cases:
        for arm in SPEC["arms"]:
            results.append(execute(campaign,out,case,arm,x,calibration_x,validation_x))
            save(out/"summary.json",{"complete":False,"results":results})
    grouped={arm:[r for r in results if r["arm"]==arm] for arm in SPEC["arms"]}
    for seed in (0,1):
        if len({r["training_indices_sha256"] for r in results if r["seed"]==seed})!=1:
            raise RuntimeError("Minibatch streams differ between diagnostic arms")
    best=min(SPEC["arms"][1:],key=lambda a:np.mean([r["timeline"][-1]["evaluation"]["nested_loss"] for r in grouped[a]]))
    comparisons=[]
    for i in range(2):
        a=grouped["continue"][i]["timeline"][-1]["evaluation"]["nested_loss"]
        b=grouped[best][i]["timeline"][-1]["evaluation"]["nested_loss"]
        comparisons.append({"seed":grouped[best][i]["seed"],"continue_loss":a,"selected_loss":b,"relative_reduction":(a-b)/a})
    evaluate=all(r["relative_reduction"]>=.2 for r in comparisons)
    save(out/"summary.json",{"complete":True,"results":results,"selected_by_source_loss":best,
                              "paired_comparisons":comparisons,"full_evaluation_triggered":evaluate})
    if evaluate:
        from matryoshka_evaluate import evaluate_checkpoint
        for seed in (0,1):
            for arm in ("continue",best):
                print(json.dumps({"full_diagnostic_evaluation":arm,"seed":seed}),flush=True)
                evaluate_checkpoint(out/f"seed_{seed}"/arm/"final.pt",stats["mean"],stats["std"],device="cpu")
    save(out/"finished.json",{"optimization_complete":True,"selected":best,
                              "full_evaluation_triggered":evaluate,"full_evaluations_complete":evaluate})


if __name__=="__main__":main()
