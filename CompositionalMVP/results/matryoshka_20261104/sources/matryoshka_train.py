"""Frozen, independently audited Matryoshka campaign with resumable training."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

from matryoshka_core import make_model, load_model, estimated_training_flops
from matryoshka_data import FAMILIES, SPEC, build_training, stable_seed

HERE = Path(__file__).resolve().parent
PROPOSAL_HASH = "3fdd1acdde6015a0133cae9524e74aa1495a60815606b679c64497f29d7c8ecc"
SOURCE_FILES = ("matryoshka_core.py", "matryoshka_data.py", "matryoshka_evaluate.py",
                "matryoshka_train.py", "matryoshka_audit.py", "matryoshka_report.py")
CONDITIONS = ("nested", "full", "full_compute", "additive", "untied_width",
              "untied_params", "direct", "one_child", "random")


def sha256(path):
    digest=hashlib.sha256()
    with open(path,"rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")
    os.replace(temporary,path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def freeze(out, device="mps"):
    from matryoshka_evaluate import EVALUATION_SPEC
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    path=out/"manifest.json"
    if path.exists():
        verify_manifest(out)
        return json.loads(path.read_text())
    if sha256(HERE/"MATRYOSHKA_COMPOSITION_PROPOSAL.md") != PROPOSAL_HASH:
        raise RuntimeError("Approved proposal differs")
    hashes={name:sha256(HERE/name) for name in SOURCE_FILES}
    data={}
    for family in FAMILIES:
        folder=out/"data"/family;folder.mkdir(parents=True,exist_ok=True)
        x,mean,std=build_training(family)
        np.save(folder/"observations.npy",x,allow_pickle=False)
        np.savez(folder/"statistics.npz",mean=mean,std=std)
        model=make_model(x.shape[1])
        fn=estimated_training_flops(model,objective="nested")
        ff=estimated_training_flops(model,objective="full")
        steps=int(math.floor(50000*fn["estimated_flops_per_step"]/ff["estimated_flops_per_step"]))
        data[family]={"input_dim":int(x.shape[1]),"training_size":len(x),
                      "observation_sha256":sha256(folder/"observations.npy"),
                      "statistics_sha256":sha256(folder/"statistics.npz"),
                      "nested_flops":fn,"full_flops":ff,"full_compute_steps":steps,
                      "constant_prediction_mse":float(np.mean(((x-mean)/std)**2))}
        print(json.dumps({"prepared_family":family,"full_compute_steps":steps}),flush=True)
        del x,mean,std,model;gc.collect()
    model_counts={}
    for dim in sorted(set(v["input_dim"] for v in data.values())):
        model_counts[str(dim)]={c:make_model(dim,c).norm_report() for c in CONDITIONS}
    manifest={"version":1,"created_utc":stamp(),"proposal_sha256":PROPOSAL_HASH,
              "code_hashes":hashes,"data_spec":SPEC,"evaluation_spec":EVALUATION_SPEC,"data":data,"device":device,
              "python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,
              "platform":platform.platform(),"float_dtype":"float32",
              "seeds":[0,1,2,3,4],"conditions":list(CONDITIONS),"families":list(FAMILIES),
              "training":{"steps":50000,"batch_size":32,"optimizer":"AdamW","lr":.0003,
                          "weight_decay":.01,"betas":[.9,.999],"eps":1e-8,
                          "sampling":"independent uniform source indices with replacement",
                          "noise":"one full32-node64-coordinate bank per step; paired stream across conditions",
                          "checkpoints_every":2500,"log_every":250,
                          "initialization":"PyTorch2.8 Linear reset_parameters; cell exact approved initialization",
                          "cpu_threads":2,"gradient_clipping":False},
              "profiling":{"warmup":100,"measured":200,"repeats":3,
                           "estimated_flop_accounting":"matmul2 operations; backward2x forward; AdamW16xparametercount; see source",
                           "full_compute_reuse":"resume exact full-only final state with optimizer/data/noise RNG intact"},
              "parameter_counts":model_counts,"evaluation_policy":"approved full protocol, no early semantic stopping",
              "comparison_policy":{"tests":"four consumed functions, three strata, both donor kinds, equally weighted",
                   "controls":["full","full_compute"],"minimum_advantage":.05,"paired_ci":"two-sided95% excludeszero",
                   "bootstrap_repetitions":2000,"bootstrap_seed":9341,
                   "resampling":"paired seeds and identical configuration indices per stratum across both methods/all functions",
                   "full_composition_requirement":"atleast4of5seedpasses perclaimedfamily; improvementaloneisnotsuccess"},
              "training_boundary":"model and optimizer receive standardized complete observations only"}
    atomic_json(path,manifest)
    (out/"manifest.sha256").write_text(sha256(path)+"\n")
    sources=out/"sources";sources.mkdir(exist_ok=True)
    for name in (*SOURCE_FILES,"MATRYOSHKA_COMPOSITION_PROPOSAL.md"):
        (sources/name).write_bytes((HERE/name).read_bytes())
    return manifest


def verify_manifest(out, require_audit=False):
    out=Path(out);path=out/"manifest.json"
    manifest=json.loads(path.read_text())
    digest=sha256(path)
    if (out/"manifest.sha256").read_text().strip()!=digest:
        raise RuntimeError("Manifest was modified after freezing")
    for name,expected in manifest["code_hashes"].items():
        if sha256(HERE/name)!=expected:
            raise RuntimeError(f"Frozen implementation changed: {name}")
    for family,record in manifest.get("data",{}).items():
        folder=out/"data"/family
        for filename,key in (("observations.npy","observation_sha256"),("statistics.npz","statistics_sha256")):
            if sha256(folder/filename)!=record[key]:
                raise RuntimeError(f"Frozen training observations/statistics changed: {family}/{filename}")
    if torch.__version__ != manifest["torch"] or np.__version__ != manifest["numpy"]:
        raise RuntimeError("Run with the frozen isolated runtime")
    if require_audit:
        admission=json.loads((out/"audit_acceptance.json").read_text())
        if admission.get("status")!="accepted" or admission.get("manifest_sha256")!=digest:
            raise RuntimeError("Separate-agent audit has not accepted this exact manifest")
        if admission.get("code_hashes")!=manifest["code_hashes"]:
            raise RuntimeError("Audit does not cover current implementation")
    return manifest


def synchronize(device):
    if str(device)=="mps":torch.mps.synchronize()


def training_tensor(out,family,device):
    folder=Path(out)/"data"/family
    raw=np.load(folder/"observations.npy",mmap_mode="r")
    stats=np.load(folder/"statistics.npz")
    mean,std=stats["mean"],stats["std"]
    value=torch.from_numpy((raw-mean)/std).to(device)
    return value,mean,std


def seed_noise(seed):
    torch.manual_seed(stable_seed("training_noise",seed))


def rng_state(device):
    result={"cpu":torch.get_rng_state()}
    if str(device)=="mps":result["mps"]=torch.mps.get_rng_state()
    return result


def restore_rng(state,device):
    torch.set_rng_state(state["cpu"])
    if str(device)=="mps":torch.mps.set_rng_state(state["mps"])


def optimizer_for(model):
    return torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01,betas=(.9,.999),eps=1e-8,foreach=False)


def train_step(model,optimizer,x,objective,record_projection=False):
    optimizer.zero_grad(set_to_none=True)
    loss,parts=model.loss(x,objective=objective)
    loss.backward()
    optimizer.step()
    projection=model.project_(record=record_projection)
    return loss,parts,projection


def checkpoint(path,model,optimizer,step,data_rng,device,metadata):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    synchronize(device)
    payload={**metadata,"step":step,"model_config":model.export_config(),
             "model":{k:v.detach().cpu() for k,v in model.state_dict().items()},
             "optimizer":None if optimizer is None else optimizer.state_dict(),
             "rng":rng_state(device),"data_rng":data_rng.bit_generator.state}
    tmp=path.with_suffix(".tmp")
    torch.save(payload,tmp);os.replace(tmp,path)


@torch.no_grad()
def diagnostics(model,x,step,objective="nested"):
    nodes=model.encode(x[:32],noise_seed=876543,return_nodes=True)
    root=nodes[1]
    sv=torch.linalg.svdvals(root.detach().cpu().double()-root.detach().cpu().double().mean(0))
    probabilities=sv.square()/sv.square().sum().clamp(min=1e-20)
    entropy=-(probabilities*probabilities.clamp(min=1e-20).log()).sum()
    clean=model.reader(x[:32])
    result={"step":step,"port_abs_max":max(float(t.abs().max()) for t in nodes.values()),
            "root_variance":float(root.var(0).mean()),"root_effective_rank":float(entropy.exp()),
            "reader_tanh_saturation_fraction":float((clean.abs()>.99).float().mean()),
            "norms":model.norm_report(),"reader_gradient_norm":float(sum(
                p.grad.square().sum() for p in model.reader.parameters() if p.grad is not None).sqrt()),
            "cell_gradient_norm":float(sum((p.grad.square().sum() for p in model.cells.parameters()
                                             if p.grad is not None),torch.tensor(0.,device=x.device)).sqrt())}
    if result["port_abs_max"]>1+2e-6:raise RuntimeError("Port bound violated")
    if any(c["combined_row_l1_max"]>1+2e-6 or c["product_row_l1_max"]>1+2e-6
           for c in result["norms"]["cells"]):raise RuntimeError("Cell parameter bound violated")
    if result["norms"]["head_row_l1_max"]>10+2e-5 or result["norms"]["head_bias_abs_max"]>5+1e-6:
        raise RuntimeError("Prediction head bound violated")
    prefix_errors={}
    for width in (8,16,32):
        truncated=model.encode(x[:32],width=width,noise_seed=876543,return_nodes=True)
        prefix_errors[str(width)]=max(float((truncated[n]-nodes[n][...,:width]).abs().max()) for n in nodes)
    if max(prefix_errors.values())>1e-6:raise RuntimeError("Trained prefix identity failed")
    result["prefix_errors"]=prefix_errors
    if model.recursive:
        depth=[]
        for start in (8,4,2,1):
            u=torch.stack([nodes[2*n] for n in range(start,2*start)],1)
            v=torch.stack([nodes[2*n+1] for n in range(start,2*start)],1)
            if model.config.condition=="one_child":v=torch.zeros_like(v)
            cell=model.cell_for_node(start)
            value=cell(u,v);cross=cell(u,v,mode="product")
            affinity=max(float((cell((u+u.roll(1,0))/2,v)-(cell(u,v)+cell(u.roll(1,0),v))/2).abs().max()),
                         float((cell(u,(v+v.roll(1,0))/2)-(cell(u,v)+cell(u,v.roll(1,0)))/2).abs().max()))
            if affinity>1e-6:raise RuntimeError("Trained separate affinity failed")
            depth.append({"heap_start":start,"product_rms":float(cross.square().mean().sqrt()),
                          "output_rms":float(value.square().mean().sqrt()),"affinity_error":affinity,
                          "left_zero_change_rms":float((value-cell(torch.zeros_like(u),v)).square().mean().sqrt()),
                          "right_zero_change_rms":float((value-cell(u,torch.zeros_like(v))).square().mean().sqrt())})
        result["by_depth"]=depth
        captured=[]
        hooks=[cell.register_forward_hook(lambda module,inputs,output:captured.append(output)) for cell in model.cells]
        try:
            with torch.enable_grad():
                measured_loss,_=model.loss(x[:32],objective=objective,noise_seed=876543)
                gradients=torch.autograd.grad(measured_loss,captured,allow_unused=False)
            result["port_gradient_norm_by_depth"]=[float(g.norm()) for g in gradients]
        finally:
            for hook in hooks:hook.remove()
    return result


def profile(out,manifest):
    device=manifest["device"]
    destination=Path(out)/"profile.json"
    if destination.exists():return json.loads(destination.read_text())
    result={"manifest_sha256":sha256(Path(out)/"manifest.json"),"families":{}}
    for family in manifest["families"]:
        x,_,_=training_tensor(out,family,device)
        result["families"][family]={}
        for objective in ("nested","full"):
            times=[]
            for repeat in range(3):
                model=make_model(x.shape[1],"nested",900+repeat,device)
                optimizer=optimizer_for(model);seed_noise(900+repeat)
                rng=np.random.default_rng(stable_seed("profile_data",repeat))
                begin=None
                for step in range(300):
                    if step==100:synchronize(device);begin=time.perf_counter()
                    ids=torch.from_numpy(rng.integers(0,len(x),size=32)).to(device)
                    train_step(model,optimizer,x[ids],objective)
                synchronize(device);times.append((time.perf_counter()-begin)/200)
                del model,optimizer;gc.collect()
            result["families"][family][objective]={"seconds_per_step":times,"median_seconds":float(np.median(times))}
            atomic_json(Path(out)/"profile_in_progress.json",result)
            print(json.dumps({"profile":family,"objective":objective,"median_seconds":float(np.median(times))}),flush=True)
        del x;gc.collect()
    atomic_json(destination,result)
    return result


def run_training(out,manifest,family,condition,seed,x):
    out=Path(out);device=manifest["device"]
    folder=out/"runs"/family/condition/f"seed_{seed}";folder.mkdir(parents=True,exist_ok=True)
    finished=folder/"final.pt"
    budget=0 if condition=="random" else (manifest["data"][family]["full_compute_steps"] if condition=="full_compute" else 50000)
    if finished.exists():
        state=torch.load(finished,map_location="cpu",weights_only=False)
        expected={"manifest_sha256":sha256(out/"manifest.json"),"family":family,"condition":condition,
                  "seed":seed,"step":budget,"budget":budget}
        if any(state.get(k)!=v for k,v in expected.items()):
            raise RuntimeError("Cached final checkpoint does not match its scheduled run")
        completion=folder/"training_complete.json"
        if completion.exists():
            if json.loads(completion.read_text())["final_sha256"]!=sha256(finished):
                raise RuntimeError("Cached final checkpoint hash differs")
        else:
            atomic_json(completion,{**expected,"final_sha256":sha256(finished),
                                    "training_seconds":state["training_seconds"],"recovered_completion_record":True})
        return finished
    objective="full" if condition in ("full","full_compute") else "nested"
    model=make_model(x.shape[1],condition,seed,device)
    optimizer=optimizer_for(model)
    data_rng=np.random.default_rng(stable_seed("training_indices",seed))
    seed_noise(seed);step=0;elapsed=0.;parent=None
    resume=folder/"last.pt"
    if not resume.exists() and condition=="full_compute":
        resume=out/"runs"/family/"full"/f"seed_{seed}"/"final.pt"
        if not resume.exists():raise RuntimeError("Full-only checkpoint must precede its exact continuation")
        parent={"path":str(resume),"sha256":sha256(resume)}
    if resume.exists():
        state=torch.load(resume,map_location="cpu",weights_only=False)
        if state["manifest_sha256"]!=sha256(out/"manifest.json"):raise RuntimeError("Checkpoint manifest differs")
        if state["family"]!=family or state["seed"]!=seed or state["condition"] not in (
                (condition,"full") if condition=="full_compute" else (condition,)):
            raise RuntimeError("Resume checkpoint identity differs")
        if state["step"]>budget:raise RuntimeError("Checkpoint exceeds fixed run budget")
        model.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"])
        for optstate in optimizer.state.values():
            for key,value in optstate.items():
                if isinstance(value,torch.Tensor):
                    optstate[key]=value.cpu() if key=="step" else value.to(device)
        data_rng.bit_generator.state=state["data_rng"];restore_rng(state["rng"],device)
        step=state["step"];elapsed=state["training_seconds"]
        if parent is None:parent=state.get("full_only_parent")
    metadata={"manifest_sha256":sha256(out/"manifest.json"),"family":family,"condition":condition,
              "seed":seed,"objective":objective,"budget":budget,"training_seconds":elapsed,
              "full_only_parent":parent}
    started=time.perf_counter();base_step=step
    log=open(folder/"training.jsonl","a",buffering=1)
    while step<budget:
        ids=torch.from_numpy(data_rng.integers(0,len(x),size=32)).to(device)
        record=(step+1)%2500==0
        loss,parts,projection=train_step(model,optimizer,x[ids],objective,record)
        step+=1
        if step%250==0 or step==budget:
            synchronize(device)
            numeric=float(loss)
            if not math.isfinite(numeric):raise RuntimeError("Nonfinite training loss")
            total_seconds=elapsed+time.perf_counter()-started
            entry={"step":step,"loss":numeric,"prefix_losses":{str(k):float(v) for k,v in parts.items()},
                   "training_seconds":total_seconds,"seconds_per_step_since_resume":(time.perf_counter()-started)/(step-base_step)}
            if record:
                entry["diagnostics"]=diagnostics(model,x,step,objective);entry["projection"]=projection
            log.write(json.dumps(entry,allow_nan=False)+"\n")
            atomic_json(out/"status.json",{"phase":"training","family":family,"condition":condition,
                        "seed":seed,"step":step,"budget":budget,"loss":numeric,"updated_utc":stamp()})
            if step%2500==0 or step==budget:
                metadata["training_seconds"]=total_seconds
                checkpoint(folder/"last.pt",model,optimizer,step,data_rng,device,metadata)
                print(json.dumps({"family":family,"condition":condition,"seed":seed,"step":step,"loss":numeric}),flush=True)
    log.close();metadata["training_seconds"]=elapsed+time.perf_counter()-started
    checkpoint(finished,model,optimizer,step,data_rng,device,metadata)
    atomic_json(folder/"training_complete.json",{**metadata,"final_sha256":sha256(finished),"step":step,
                                                "norms":model.norm_report(),"completed_utc":stamp()})
    # The final file contains the optimizer and both RNG states as well. Once
    # it is committed, retaining the identical last checkpoint only doubles disk use.
    (folder/"last.pt").unlink(missing_ok=True)
    del model,optimizer;gc.collect()
    if device=="mps":torch.mps.empty_cache()
    return finished


def campaign(out,manifest,selected_family=None,selected_condition=None,train_only=False):
    # All scheduled conditions must ultimately complete; selection is for
    # restartable work, never a scientific success based on a favorable subset.
    profile(out,manifest)
    for family in manifest["families"]:
        if selected_family and family!=selected_family:continue
        x,mean,std=training_tensor(out,family,manifest["device"])
        for seed in manifest["seeds"]:
            for condition in manifest["conditions"]:
                if selected_condition and condition!=selected_condition:continue
                final=run_training(out,manifest,family,condition,seed,x)
                if not train_only:
                    from matryoshka_evaluate import evaluate_checkpoint
                    evaluate_checkpoint(final,mean=mean,std=std,device=manifest["device"])
        del x;gc.collect()
    atomic_json(Path(out)/"runner_finished.json",{"updated_utc":stamp(),"selected_family":selected_family,
                 "selected_condition":selected_condition,"train_only":train_only,
                 "note":"Completion report must inventory every manifest run and evaluation before any full-campaign claim."})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("freeze","verify","profile","run"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",default="mps",choices=("cpu","mps"))
    parser.add_argument("--family",choices=FAMILIES)
    parser.add_argument("--condition",choices=CONDITIONS)
    parser.add_argument("--train-only",action="store_true")
    args=parser.parse_args();torch.set_num_threads(2)
    if args.action=="freeze":freeze(args.out,args.device);return
    manifest=verify_manifest(args.out,require_audit=args.action in ("profile","run"))
    if args.action=="verify":print(json.dumps({"manifest":"verified","sha256":sha256(args.out/"manifest.json")}));return
    if manifest["device"]=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Frozen campaign requires GPU access; no silent CPU fallback")
    if args.action=="profile":profile(args.out,manifest)
    elif args.action=="run":campaign(args.out,manifest,args.family,args.condition,args.train_only)


if __name__=="__main__":main()
