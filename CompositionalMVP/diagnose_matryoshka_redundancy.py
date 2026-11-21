"""Test linearly recoded copies using unlabelled source-fit/evaluation observations."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from matryoshka_core import load_model, noise_bank
from matryoshka_data import generate, stable_seed
from diagnose_matryoshka import sha, save, read_clean, from_clean, paired_report


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--diagnosis",type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(1)
    frozen=json.loads((args.diagnosis/"diagnosis_manifest.json").read_text())
    campaign=Path(frozen["campaign"]);out=args.diagnosis/"recoded_copy"
    selected=[r for r in frozen["runs"] if r["condition"] in ("nested","full","additive","random")]
    spec={"source_sha256":sha(__file__),"ridge":.001,"fit_n":1024,"eval_n":1024,
          "fit_split":"diagnosis_fit_v1","eval_split":"diagnosis_eval_v1","seed":20261104,
          "scope":"Unlabelled linear information overlap, not semantic recovery or a primary composition test.",
          "maps":"One centered ridge regression per source port predicts all16 clean codes. No per-coordinate variance normalization. Predictions clipped to[-1,1] before unchanged independent port noise.",
          "noise_repeats":4,"cases":selected,
          "limitations":"Failure rejects the fitted affine-recoding explanation; it cannot rule out arbitrary nonlinear redundant codes."}
    if (out/"protocol.json").exists() and json.loads((out/"protocol.json").read_text())!=spec:
        raise RuntimeError("Redundancy protocol differs")
    save(out/"protocol.json",spec)
    results=[]
    for record in selected:
        key=f'{record["family"]}/{record["condition"]}/seed_{record["seed"]}'
        destination=out/key/"result.json"
        if destination.exists():results.append(json.loads(destination.read_text()));continue
        source=Path(record["folder"])/"final.pt"
        if sha(source)!=record["checkpoint_sha256"]:raise RuntimeError("Source checkpoint changed")
        stats=np.load(campaign/"data"/record["family"]/"statistics.npz")
        batches=[generate(record["family"],split,1024,seed=20261104) for split in ("diagnosis_fit_v1","diagnosis_eval_v1")]
        fit_x,x=[torch.from_numpy((b.x-stats["mean"])/stats["std"]) for b in batches]
        model,_=load_model(source,"cpu")
        with torch.no_grad():fit=read_clean(model,fit_x).numpy().astype(float);test=read_clean(model,x).numpy()
        target=fit.reshape(len(fit),-1);target_mean=target.mean(0);centered_target=target-target_mean
        target_variance=np.square(test-test.mean(0,keepdims=True)).mean(0).sum(-1)
        raw_errors={"native":np.zeros((len(x),4))};maps=[]
        for port in range(16):
            source_fit=fit[:,port];source_mean=source_fit.mean(0);a=source_fit-source_mean
            weight=np.linalg.solve(a.T@a/len(a)+.001*np.eye(64),a.T@centered_target/len(a))
            predicted=((test[:,port]-source_mean)@weight+target_mean).reshape(len(test),16,64)
            fraction_clipped=float((np.abs(predicted)>1).mean())
            predicted=predicted.clip(-1,1).astype(np.float32)
            nmse=np.square(predicted-test).mean(0).sum(-1)/np.maximum(target_variance,1e-20)
            maps.append({"source_port":port,"target_port_variance_weighted_r2":(1-nmse).tolist(),
                         "median_other_port_r2":float(np.median(np.delete(1-nmse,port))),
                         "clipped_fraction":fraction_clipped,
                         "coefficient_l1_max":float(np.abs(weight).sum(0).max())})
            key_port=f"recoded_port_{port}";raw_errors[key_port]=np.zeros((len(x),4))
            with torch.no_grad():
                for start in range(0,len(x),64):
                    b=x[start:start+64];codes=torch.from_numpy(predicted[start:start+64])
                    for repeat in range(4):
                        bank=noise_bank(len(b),seed=stable_seed("diagnostic_noise",start,repeat))
                        raw_errors[key_port][start:start+len(b)] += from_clean(model,codes,b,bank).numpy()/4
                        if port==0:
                            actual=torch.from_numpy(test[start:start+len(b)])
                            raw_errors["native"][start:start+len(b)] += from_clean(model,actual,b,bank).numpy()/4
        result={"run":record,"maps":maps,"substitutions":paired_report(raw_errors)}
        save(destination,result);results.append(result)
        save(out/"results.json",{"complete":False,"spec":spec,"runs":results})
        print(json.dumps({"completed":key,"median_other_port_r2":float(np.median([m["median_other_port_r2"] for m in maps]))}),flush=True)
    for record in selected:
        if sha(Path(record["folder"])/"final.pt")!=record["checkpoint_sha256"]:
            raise RuntimeError("Original checkpoint changed")
    save(out/"results.json",{"complete":True,"spec":spec,"runs":results})


if __name__=="__main__":main()
