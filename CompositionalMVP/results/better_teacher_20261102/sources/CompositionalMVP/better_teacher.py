"""Independent denoising teacher; unchanged SAME-SNAPSHOT student objective."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time
import numpy as np
import torch
from torch import nn
import static_encoder as core


class DenoisingTeacher(nn.Module):
    def __init__(self, outputs=8):
        super().__init__()
        self.encoder=core.DenseEncoder(inputs=14,outputs=outputs,width=96)
        self.decoder=core.DenseEncoder(inputs=outputs,outputs=12,width=96)
        self.register_buffer("reference_mean",torch.zeros(outputs))
        self.register_buffer("reference_std",torch.ones(outputs))

    def forward(self,x):
        return (self.encoder(x)-self.reference_mean)/self.reference_std

    def denoise(self,x):
        return self.decoder(self(x))


def observe(factors,meta,kind):
    if kind=="linear":
        raw=factors@meta["rotation"][:3]
    else:
        raw=np.column_stack([factors,np.sin(factors@meta["frequency"]+meta["phase"])])@meta["rotation"]
    return (raw-meta["input_mean"])/meta["input_std"]


def inverse_observation(base,meta):
    raw=base*meta["input_std"]+meta["input_mean"]
    return (raw@meta["rotation"].T)[:,:3]


def teacher_data(kind,seed,meta,ntrain=32768):
    rng=np.random.default_rng(400000+seed)
    values={}
    for split,n in [("pretrain",ntrain),("validation",4096),("corner_validation",2048)]:
        factors=(core.sample_factors(rng,n,"heldout") if split=="corner_validation"
                 else rng.uniform(-1,1,(n,3)))
        base=observe(factors,meta,kind)
        ds=dict(base=base,factors=factors)
        for key in ("a","b"):
            ds[key]=np.column_stack([base+.01*rng.normal(size=base.shape),rng.normal(size=(n,2))])
        # Isolate changing only nuisance channels from changing measurement noise.
        ds["nuisance_a"]=np.column_stack([base,rng.normal(size=(n,2))])
        ds["nuisance_b"]=np.column_stack([base,rng.normal(size=(n,2))])
        values[split]=ds
    return values


def covariance_penalty(u):
    centered=u-u.mean(0)
    covariance=centered.T@centered/len(u)
    return (covariance-torch.eye(u.shape[1],device=u.device,dtype=u.dtype)).square().mean()


def teacher_loss(model,a,b,clean,reference):
    stats=core.reference_stats(model.encoder(reference))
    ua=core.normalize(model.encoder(a),stats)
    ub=core.normalize(model.encoder(b),stats)
    reconstruction=((model.decoder(ua)-clean).square().mean()+
                    (model.decoder(ub)-clean).square().mean())/2
    agreement=(ua-ub).square().mean()
    covariance=covariance_penalty(torch.cat([ua,ub]))
    return reconstruction+agreement+.02*covariance,dict(reconstruction=reconstruction,
        agreement=agreement,covariance=covariance,stats=stats)


def fit_teacher(values,seed,args,output,stem):
    start=time.monotonic()
    torch.manual_seed(seed+110000)
    model=DenoisingTeacher(args.targets)
    optimizer=torch.optim.Adam(model.parameters(),lr=.002)
    train=core.tensor(values["pretrain"]["base"])
    reference=core.tensor(np.concatenate([values["pretrain"]["a"][:512],values["pretrain"]["b"][:512]]))
    validation={key:core.tensor(values["validation"][key]) for key in ("a","b","base")}
    generator=torch.Generator().manual_seed(seed+120000)
    best,state=float("inf"),None
    history=[]
    for iteration in range(1,args.teacher_steps+1):
        idx=torch.randint(len(train),(256,),generator=generator)
        clean=train[idx]
        views=[]
        for _ in range(2):
            signal=clean+.01*torch.randn(clean.shape,generator=generator)
            views.append(torch.cat([signal,torch.randn(256,2,generator=generator)],dim=1))
        loss,parts=teacher_loss(model,*views,clean,reference)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite teacher objective")
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if iteration%500==0 or iteration==args.teacher_steps:
            with torch.no_grad():
                score,metrics=teacher_loss(model,validation["a"],validation["b"],validation["base"],reference)
            history.append(dict(optimizer_step=iteration,validation_objective=float(score),
                reconstruction_mse=float(metrics["reconstruction"]),agreement=float(metrics["agreement"]),
                covariance_penalty=float(metrics["covariance"])))
            if float(score)<best:
                best,state=float(score),copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    with torch.no_grad():
        mean,std=core.reference_stats(model.encoder(reference))
        model.reference_mean.copy_(mean); model.reference_std.copy_(std)
    model.eval().requires_grad_(False)
    info=dict(elapsed_seconds=time.monotonic()-start,history=history,
              selected_optimizer_step=min(history,key=lambda v:v["validation_objective"])["optimizer_step"],
              parameters=sum(p.numel() for p in model.parameters()),teacher_hash=core.digest_state(model))
    print(f"Denoising teacher {stem}: trained/frozen in {info['elapsed_seconds']:.1f}s",flush=True)
    return model,info


@torch.no_grad()
def balance_targets(model,data):
    raw={split:{key:model(core.tensor(ds[key])).double().numpy() for key in ("a","b")}
         for split,ds in data.items()}
    calibration=np.concatenate([raw["train"]["a"],raw["train"]["b"]])
    mean=calibration.mean(0)
    centered=calibration-mean
    covariance=centered.T@centered/len(centered)
    eigen,vectors=np.linalg.eigh(covariance)
    if eigen.min()<1e-12 or eigen.min()/eigen.max()<1e-10:
        raise ValueError(f"Unsafe teacher target whitening: {eigen}")
    whitening=(vectors/np.sqrt(eigen))@vectors.T
    for split,ds in data.items():
        for key in ("a","b"):
            ds["target_"+key]=(raw[split][key]-mean)@whitening
    return mean,whitening,eigen


@torch.no_grad()
def verify_teacher(model,values,meta,mean,whitening):
    result={}
    for split in ("validation","corner_validation"):
        ds=values[split]
        recon=model.denoise(core.tensor(ds["a"])).double().numpy()
        factor_prediction=inverse_observation(recon,meta)
        factor_scores=1-((factor_prediction-ds["factors"])**2).mean(0)/ds["factors"].var(0)
        target={key:(model(core.tensor(ds[key])).double().numpy()-mean)@whitening
                for key in ("a","b","nuisance_a","nuisance_b")}
        score=dict(reconstruction_nmse=float(np.mean((recon-ds["base"])**2)/np.mean(ds["base"]**2)),
                   decoded_factor_r2=float(factor_scores.mean()),decoded_factor_r2_each=factor_scores.tolist(),
                   balanced_view_mse=float(np.mean((target["a"]-target["b"])**2)),
                   balanced_nuisance_only_mse=float(np.mean((target["nuisance_a"]-target["nuisance_b"])**2)))
        score["passed"]=bool(score["reconstruction_nmse"]<=.01 and score["decoded_factor_r2"]>=.98
             and min(score["decoded_factor_r2_each"])>=.95 and score["balanced_view_mse"]<=.01
             and score["balanced_nuisance_only_mse"]<=.005)
        result[split]=score
    result["passed"]=all(result[split]["passed"] for split in ("validation","corner_validation"))
    return result


def hashes():
    root=Path(__file__).parent
    files=[root/name for name in ("better_teacher.py","test_better_teacher.py","static_encoder.py",
           "test_static_encoder.py","summarize_static.py","audit_better_teacher.py","BETTER_TEACHER_PLAN.md")]
    return {str(p.relative_to(root.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.exists()}


def require_verified_teachers(teachers,expected):
    if len(teachers)!=expected or not all(t["verification"]["passed"] for t in teachers.values()):
        raise RuntimeError("Teacher verification failed/incomplete. Student stage blocked; no failed seed is dropped.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("prepare","students","all"),default="all")
    p.add_argument("--observations",nargs="+",choices=("linear","nonlinear"),default=["linear","nonlinear"])
    p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    p.add_argument("--budgets",nargs="+",type=int,default=[3,5])
    p.add_argument("--targets",type=int,default=8)
    p.add_argument("--teacher-steps",type=int,default=8000)
    p.add_argument("--student-steps",type=int,default=4000)
    p.add_argument("--pretrain-size",type=int,default=32768)
    p.add_argument("--ntrain",type=int,default=4096)
    p.add_argument("--ntest",type=int,default=1024)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if min(args.teacher_steps,args.student_steps)<1 or args.ntrain<512:
        p.error("Positive update counts and >=512 student training examples required")
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    config=vars(args).copy(); config["output"]=str(args.output)
    config.update(rules=core.RULES,source_hashes=hashes(),python=platform.python_version(),
                  torch=torch.__version__,numpy=np.__version__,
                  teacher_type="independent_denoising_autoencoder",
                  pretraining_coverage="full factor range; combinations held out from students only")
    if args.phase in ("prepare","all"):
        if args.output.exists():
            p.error("Choose a fresh output directory")
        args.output.mkdir(parents=True)
        for rel in config["source_hashes"]:
            source=Path(__file__).parent.parent/rel
            dest=args.output/"sources"/rel
            dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,dest)
        (args.output/"config.json").write_text(json.dumps(config,indent=2))
        teachers={}
        for kind in args.observations:
            for seed in args.seeds:
                stem=f"{kind}_{seed}"
                data,meta=core.make_dataset(kind,seed,args.ntrain,args.ntest)
                values=teacher_data(kind,seed,meta,args.pretrain_size)
                model,info=fit_teacher(values,seed,args,args.output,stem)
                mean,whitening,eigen=balance_targets(model,data)
                info["covariance_eigenvalues"]=eigen.tolist()
                info["condition_number"]=float(eigen.max()/eigen.min())
                info["verification"]=verify_teacher(model,values,meta,mean,whitening)
                teachers[stem]=info
                torch.save(dict(weights=model.state_dict(),mean=torch.tensor(mean),whitening=torch.tensor(whitening)),args.output/f"{stem}_teacher.pt")
                np.savez_compressed(args.output/f"{stem}_data.npz",
                    **{f"{split}_{key}":value for split,ds in data.items() for key,value in ds.items()},**meta)
                np.savez_compressed(args.output/f"{stem}_teacher_data.npz",
                    **{f"{split}_{key}":value for split,ds in values.items() for key,value in ds.items()})
                (args.output/"teachers.json").write_text(json.dumps(teachers,indent=2))
                gate=info["verification"]
                print(f"Verification {stem}: pass={gate['passed']}, factor R²={gate['validation']['decoded_factor_r2']:.4f}/{gate['corner_validation']['decoded_factor_r2']:.4f}, "
                      f"view noise={gate['validation']['balanced_view_mse']:.5f}/{gate['corner_validation']['balanced_view_mse']:.5f}",flush=True)
        require_verified_teachers(teachers,len(args.observations)*len(args.seeds))
        # Main student-test probes are examined only AFTER teacher-only gates pass.
        for kind in args.observations:
            for seed in args.seeds:
                stem=f"{kind}_{seed}"
                loaded=np.load(args.output/f"{stem}_data.npz")
                probe_data={split:{key:loaded[f"{split}_{key}"] for key in ("factors","target_a","target_b")}
                            for split in ("train","val","id","heldout")}
                teachers[stem]["quality"]=core.teacher_quality(probe_data,seed)
        (args.output/"teachers.json").write_text(json.dumps(teachers,indent=2))
        if args.phase=="prepare":
            return
    else:
        saved=json.loads((args.output/"config.json").read_text())
        for key in ("observations","seeds","budgets","targets","teacher_steps","student_steps","pretrain_size","ntrain","ntest","source_hashes"):
            if saved[key]!=config[key]:
                raise ValueError(f"Prepared experiment mismatch: {key}")
    teachers=json.loads((args.output/"teachers.json").read_text())
    expected=len(args.observations)*len(args.seeds)
    require_verified_teachers(teachers,expected)
    if (args.output/"students.json").exists():
        p.error("Student results already exist")
    results=[]
    for kind in args.observations:
        for seed in args.seeds:
            stem=f"{kind}_{seed}"
            loaded=np.load(args.output/f"{stem}_data.npz")
            data={split:{key:loaded[f"{split}_{key}"] for key in ("factors","a","b","target_a","target_b")}
                  for split in ("train","val","id","heldout")}
            teacher_file=args.output/f"{stem}_teacher.pt"
            before=hashlib.sha256(teacher_file.read_bytes()).hexdigest()
            for k in args.budgets:
                for rule in core.RULES:
                    results.append(core.fit_student(data,kind,seed,k,rule,teachers[stem]["teacher_hash"],args,args.output))
                    assert hashlib.sha256(teacher_file.read_bytes()).hexdigest()==before
                    (args.output/"students.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
