"""CPU-only posthoc diagnosis; never modifies the admitted campaign or its objective."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch

from matryoshka_core import load_model, make_model, noise_bank
from matryoshka_data import generate, stable_seed
from matryoshka_evaluate import fit_from_moments

SPEC = {
    "version": 1, "device": "cpu", "threads": 2,
    "evaluation_observations": 1024, "probe_fit_observations": 1024,
    "noise_repeats": 4, "batch_size": 64, "bootstrap_repeats": 2000,
    "gradient_batches": 8, "gradient_batch_size": 32,
    "splits": ["diagnosis_fit_v1", "diagnosis_eval_v1"], "data_seed": 20261104,
    "scope": "Posthoc diagnosis on independent source-distribution observations, not additional primary composition passes.",
    "mutations": "None to original checkpoints, data, loss, optimizer, runner, or evaluator. Activation substitutions and an exact additive-to-rank8 witness run on disposable copies.",
    "copy_checks": ["centered pairwise coordinate cosine", "linear CKA", "same-image mean broadcast", "each individual port broadcast", "within-image port permutation", "independent-image port replacement"],
    "optimization_checks": ["logged objective trajectories", "tanh saturation and derivative attenuation", "prefix-gradient agreement", "same-class additive witness at unchanged nested loss"],
    "interpretation": "High similarity alone is not copying. Require functional interchangeability and compare source variation, collapse and random controls. Saturation alone is not proof of causality. A feasible lower-loss same-class witness establishes suboptimal fitting, not a complete account of the optimizer dynamics.",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8*1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def snapshot(campaign, out):
    destination = out/"diagnosis_manifest.json"
    if destination.exists():
        return json.loads(destination.read_text())
    manifest = json.loads((campaign/"manifest.json").read_text())
    records = []
    for family in manifest["families"]:
        for condition in manifest["conditions"]:
            for seed in manifest["seeds"]:
                folder = campaign/"runs"/family/condition/f"seed_{seed}"
                if not (folder/"evaluation.json").exists():
                    continue
                completion = json.loads((folder/"training_complete.json").read_text())
                digest = sha(folder/"final.pt")
                if digest != completion["final_sha256"]:
                    raise RuntimeError("Original checkpoint digest mismatch")
                evaluation = json.loads((folder/"evaluation.json").read_text())
                if evaluation["checkpoint_sha256"] != digest:
                    raise RuntimeError("Evaluation/checkpoint identity mismatch")
                records.append({"family": family, "condition": condition, "seed": seed,
                                "folder": str(folder.resolve()), "checkpoint_sha256": digest,
                                "evaluation_sha256": sha(folder/"evaluation.json"),
                                "log_sha256": sha(folder/"training.jsonl")})
    frozen = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "campaign": str(campaign.resolve()), "campaign_manifest_sha256": sha(campaign/"manifest.json"),
              "spec": SPEC, "runs": records, "diagnostic_source_sha256": sha(__file__)}
    save(destination, frozen)
    return frozen


def summary(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "min": float(a.min()), "max": float(a.max())}


def code_similarity(clean):
    x = clean.astype(np.float64)
    results = {}
    for width in (8,16,32,64):
        a = x[:,:,:width]
        centered = a-a.mean(0, keepdims=True)
        norms = np.sqrt((centered**2).sum((0,2)))
        covariance = [centered[:,i].T@centered[:,i] for i in range(16)]
        cosines, ckas, agreements = [], [], []
        for i in range(16):
            for j in range(i):
                cosines.append(float((centered[:,i]*centered[:,j]).sum()/max(norms[i]*norms[j],1e-20)))
                ckas.append(float(np.square(centered[:,i].T@centered[:,j]).sum()/
                                  max(np.linalg.norm(covariance[i])*np.linalg.norm(covariance[j]),1e-20)))
                agreements.append(float((np.abs(a[:,i]-a[:,j])<1e-4).mean()))
        results[str(width)] = {
            "centered_coordinate_cosine": summary(cosines), "linear_cka": summary(ckas),
            "almost_equal_coordinate_fraction": summary(agreements),
            "port_variance": float(np.var(a,axis=0).mean()),
            "centered_port_disagreement_relative_variance": float(
                np.square(centered-centered.mean(1,keepdims=True)).mean()/max(np.square(centered).mean(),1e-20)),
        }
    results["saturation"] = {str(t):float((np.abs(x)>t).mean()) for t in (.99,.999,.9999)}
    results["mean_tanh_derivative"] = float((1-x*x).mean())
    return results


@torch.no_grad()
def read_clean(model, x):
    return torch.cat([model.reader(batch) for batch in x.split(128)]).reshape(len(x), -1, 64)


def errors(model, root, x):
    return torch.stack([((p-x)**2).mean(1) for p in model.predictions(root).values()],1)


@torch.no_grad()
def from_clean(model, clean, x, bank, mode="full"):
    if model.recursive:
        base = (clean+bank[:,16:])/(1+model.eta)
        root = model.encode_from_base(base, noise=bank, mode=mode)
    else:
        root = (clean[:,0]+bank[:,1])/(1+model.eta)
    return errors(model,root,x)


def paired_report(all_errors):
    baseline = all_errors["native"]
    rng = np.random.default_rng(527)
    index = rng.integers(0,len(baseline),(SPEC["bootstrap_repeats"],len(baseline)))
    records = {}
    for name, values in all_errors.items():
        delta = values.mean(1)-baseline.mean(1)
        ci = np.quantile(delta[index].mean(1),[.025,.975])
        records[name] = {"nested_loss":float(values.mean()),
                         "prefix_losses":{str(m):float(values[:,i].mean()) for i,m in enumerate((8,16,32,64))},
                         "paired_nested_loss_change":float(delta.mean()),
                         "paired95":ci.tolist()}
    return records


@torch.no_grad()
def substitutions(model, x, clean):
    names = ["native"]
    if model.recursive:
        names += ["mean_broadcast", "port_permutation", "independent_images", "zero_ports", "products_removed"]
        names += [f"copy_port_{i}" for i in range(16)]
    out = {name:np.zeros((len(x),4),np.float64) for name in names}
    rng = np.random.default_rng(976)
    permutations = torch.from_numpy(np.stack([rng.permutation(16) for _ in range(len(x))])).long()
    independent = torch.stack([clean[torch.roll(torch.arange(len(x)),37*(i+1)),i] for i in range(16)],1) if model.recursive else None
    exact_error = 0.
    for start in range(0,len(x),SPEC["batch_size"]):
        stop = min(start+SPEC["batch_size"],len(x))
        b, target = clean[start:stop], x[start:stop]
        variants = {"native":b}
        if model.recursive:
            variants.update(mean_broadcast=b.mean(1,keepdim=True).expand_as(b),
                            port_permutation=b.gather(1,permutations[start:stop,:,None].expand_as(b)),
                            independent_images=independent[start:stop], zero_ports=torch.zeros_like(b))
            variants.update({f"copy_port_{i}":b[:,i:i+1].expand_as(b) for i in range(16)})
        for repeat in range(SPEC["noise_repeats"]):
            bank = noise_bank(len(b),seed=stable_seed("diagnostic_noise",start,repeat))
            for name, codes in variants.items():
                out[name][start:stop] += from_clean(model,codes,target,bank).numpy()/SPEC["noise_repeats"]
            if model.recursive:
                out["products_removed"][start:stop] += from_clean(model,b,target,bank,"additive").numpy()/SPEC["noise_repeats"]
            if start == 0 and repeat == 0:
                exact_error = float((from_clean(model,b,target,bank)-errors(model,model.encode(target,noise=bank),target)).abs().max())
                if exact_error > 1e-6:
                    raise RuntimeError("Diagnostic native path differs from original loss")
    return paired_report(out), exact_error


def bounded_primitive_probes(model, fit_x, fit_y, test_x, test_y):
    with torch.no_grad():
        fit = read_clean(model,fit_x).numpy()
        test = read_clean(model,test_x).numpy()
    outputs = []
    target_mean, target_std = fit_y.mean(0), fit_y.std(0)
    targets = (fit_y-target_mean)/target_std
    # One fixed noise draw per configuration; same schedule for every model.
    rng = np.random.default_rng(8821)
    fit = (fit+rng.uniform(-.05,.05,fit.shape))/(1.05)
    test = (test+rng.uniform(-.05,.05,test.shape))/(1.05)
    for port in range(fit.shape[1]):
        a = np.column_stack((fit[:,port],np.ones(len(fit))))
        probes = fit_from_moments(a.T@a/len(a),a.T@targets/len(a),target_mean,target_std)
        predicted = np.column_stack([p.predict(test[:,port]) for p in probes])
        nmse = np.square(predicted-test_y).mean(0)/(target_std**2)
        outputs.append({"port":port,"nmse":nmse.tolist(),"attributes_below_0_2":int((nmse<=.2).sum()),
                        "maximum_kkt_residual":max(p.kkt_residual for p in probes)})
    return {"scope":"Diagnostic bounded affine probes on a distinct source fit/eval split; no composition claim.",
            "fit_n":len(fit_x),"eval_n":len(test_x),"ridge":.001,"weight_l1_bound":10.,"bias_bound":5.,
            "per_port":outputs,"mean_nmse":float(np.mean([r["nmse"] for r in outputs]))}


def gradient_diagnostics(model, x):
    rows = []
    params = list(model.parameters())
    group_ids = {group:{id(p) for p in module.parameters()} for group,module in
                 (("reader",model.reader),("cell",model.cells),("head",model.head))}
    for i in range(SPEC["gradient_batches"]):
        b = x[i*32:(i+1)*32]
        pre = model.reader[:-1](b)
        clean = torch.tanh(pre)
        bank = noise_bank(len(b),seed=stable_seed("diagnosis_gradient",i))
        if model.recursive:
            root = model.encode_from_base((clean.reshape(-1,16,64)+bank[:,16:])/(1+model.eta),noise=bank)
        else:
            root = (clean+bank[:,1])/(1+model.eta)
        losses = [((p-b)**2).mean() for p in model.predictions(root).values()]
        gradients = [torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True) for loss in losses]
        leaf_grad, pre_grad = torch.autograd.grad(torch.stack(losses).mean(),(clean,pre))
        groups = {}
        for group, ids in group_ids.items():
            gram = np.zeros((4,4))
            for a in range(4):
                for c in range(a+1):
                    value = sum(float((ga.double()*gc.double()).sum()) for p,ga,gc in zip(params,gradients[a],gradients[c])
                                if id(p) in ids and ga is not None and gc is not None)
                    gram[a,c] = gram[c,a] = value
            norms = np.sqrt(np.diag(gram).clip(0))
            cosine = gram/np.maximum(norms[:,None]*norms[None,:],1e-30)
            groups[group] = {"prefix_gradient_norms":norms.tolist(),"prefix_cosine_matrix":cosine.tolist(),
                             "sum_gradient_over_sum_norms":float(np.sqrt(max(gram.sum(),0))/max(norms.sum(),1e-30))}
        rows.append({"groups":groups,"pre_tanh_gradient_over_code_gradient":float(pre_grad.norm()/leaf_grad.norm().clamp(min=1e-30)),
                     "gradient_chain_max_error":float((pre_grad-leaf_grad*(1-clean.detach()**2)).abs().max()),
                     "code_saturation_fraction":float((clean.abs()>.99).float().mean())})
    return {"scope":"Sensitivity of all four unchanged prefix losses, including at controls trained on a different subset.",
            "batches":rows,
            "mean_pre_tanh_gradient_over_code_gradient":float(np.mean([r["pre_tanh_gradient_over_code_gradient"] for r in rows])),
            "mean_reader_prefix_cosines":np.mean([r["groups"]["reader"]["prefix_cosine_matrix"] for r in rows],0).tolist(),
            "mean_reader_gradient_alignment":float(np.mean([r["groups"]["reader"]["sum_gradient_over_sum_norms"] for r in rows]))}


def logged_trajectory(folder):
    rows = [json.loads(line) for line in (folder/"training.jsonl").read_text().splitlines()]
    windows = []
    for end in range(10,len(rows)+1):
        window = rows[end-10:end]
        windows.append({"start":window[0]["step"],"end":window[-1]["step"],
                        "mean_loss":float(np.mean([r["loss"] for r in window]))})
    return {"best_logged_2500_update_window":min(windows,key=lambda r:r["mean_loss"]) if windows else None,
            "last_logged_2500_update_window":windows[-1] if windows else None,
            "diagnostics":[r for r in rows if "diagnostics" in r],
            "caution":"Logged minibatches vary; this is descriptive history, not reevaluation of an earlier checkpoint."}


def additive_witness(additive, x):
    witness = make_model(x.shape[1],"nested",0,"cpu")
    witness.reader.load_state_dict(additive.reader.state_dict())
    witness.head.load_state_dict(additive.head.state_dict())
    with torch.no_grad():
        witness.cells[0].linear.copy_(additive.cells[0].linear)
        witness.cells[0].bias.copy_(additive.cells[0].bias)
        witness.cells[0].products.zero_(); witness.cells[0].mix.zero_()
    differences, losses = [], []
    with torch.no_grad():
        for start in range(0,len(x),64):
            b = x[start:start+64]
            bank = noise_bank(len(b),seed=stable_seed("witness",start))
            a,_ = additive.loss(b,objective="nested",noise=bank)
            w,_ = witness.loss(b,objective="nested",noise=bank)
            differences.append(float((a-w).abs())); losses.append(float(w))
    if max(differences)>1e-7:
        raise RuntimeError("Embedded additive witness differs")
    return witness,{"exact_original_model_config":witness.export_config(),
                    "maximum_loss_difference":max(differences),"mean_nested_loss":float(np.mean(losses)),
                    "norms":witness.norm_report(),
                    "meaning":"Valid parameter setting of the original shared rank8 encoder with the same nested loss; all cross-products zero. It inherits the completed additive model exactly and is not a new trained run."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args(); torch.set_num_threads(SPEC["threads"])
    args.out.mkdir(parents=True,exist_ok=True)
    frozen = snapshot(args.campaign,args.out)
    if frozen["diagnostic_source_sha256"] != sha(__file__):
        raise RuntimeError("Frozen diagnostic script changed")
    datasets = {}
    results = []
    for record in frozen["runs"]:
        key = f'{record["family"]}/{record["condition"]}/seed_{record["seed"]}'
        destination = args.out/"runs"/key/"diagnosis.json"
        if destination.exists():
            results.append(json.loads(destination.read_text())); continue
        started = time.perf_counter()
        folder = Path(record["folder"])
        if sha(folder/"final.pt") != record["checkpoint_sha256"]:
            raise RuntimeError("Original checkpoint changed")
        family = record["family"]
        if family not in datasets:
            stats = np.load(args.campaign/"data"/family/"statistics.npz")
            fit = generate(family,"diagnosis_fit_v1",SPEC["probe_fit_observations"],seed=SPEC["data_seed"])
            test = generate(family,"diagnosis_eval_v1",SPEC["evaluation_observations"],seed=SPEC["data_seed"])
            datasets[family] = (torch.from_numpy((fit.x-stats["mean"])/stats["std"]),fit.factors[:,:8].astype(float),
                                torch.from_numpy((test.x-stats["mean"])/stats["std"]),test.factors[:,:8].astype(float))
        fit_x,fit_y,x,y = datasets[family]
        model,payload = load_model(folder/"final.pt","cpu")
        model.eval()
        clean = read_clean(model,x)
        print(json.dumps({"phase":"substitutions","run":key}),flush=True)
        replacements,exact = substitutions(model,x,clean)
        result = {"run":record,"recursive":model.recursive,"substitutions":replacements,
                  "native_path_max_error":exact,"trajectory":logged_trajectory(folder)}
        if model.recursive:
            result["similarity"] = code_similarity(clean.numpy())
        print(json.dumps({"phase":"bounded_probes","run":key}),flush=True)
        result["primitive_probes"] = bounded_primitive_probes(model,fit_x,fit_y,x,y)
        if record["condition"] in ("nested","full","additive","untied_width","direct"):
            print(json.dumps({"phase":"gradients","run":key}),flush=True)
            result["gradient_diagnostics"] = gradient_diagnostics(model,x)
        if record["condition"] == "additive":
            witness,verification = additive_witness(model,x)
            result["same_class_witness"] = verification
            target = args.out/"witnesses"/family/f'seed_{record["seed"]}.pt'
            target.parent.mkdir(parents=True,exist_ok=True)
            torch.save({"model_config":witness.export_config(),"model":witness.state_dict(),
                        "source_checkpoint_sha256":record["checkpoint_sha256"],
                        "purpose":"feasible same-objective counterexample, not a campaign training run"},target)
        result["elapsed_seconds"] = time.perf_counter()-started
        save(destination,result); results.append(result)
        save(args.out/"results.json",{"complete":False,"spec":SPEC,"runs":results})
        print(json.dumps({"completed":key,"nested_loss":replacements["native"]["nested_loss"],
                          "seconds":result["elapsed_seconds"]}),flush=True)
    unchanged = []
    for r in frozen["runs"]:
        p = Path(r["folder"])
        for file,key in (("final.pt","checkpoint_sha256"),("evaluation.json","evaluation_sha256"),("training.jsonl","log_sha256")):
            if sha(p/file) != r[key]:
                raise RuntimeError("Source artifact changed during diagnosis")
        unchanged.append(str(p))
    save(args.out/"results.json",{"complete":True,"spec":SPEC,"runs":results,"original_artifacts_unchanged":unchanged})
    print(json.dumps({"complete":True,"runs":len(results)}),flush=True)


if __name__ == "__main__":
    main()
