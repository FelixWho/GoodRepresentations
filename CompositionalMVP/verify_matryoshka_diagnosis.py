"""Preservation checks and independent arithmetic replay for the diagnosis."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch

from diagnose_matryoshka import save, sha
from matryoshka_core import load_model, noise_bank
from matryoshka_data import generate, stable_seed
from verify_matryoshka_outputs import verify_manifest, verify_evaluation, verify_norms


def preserve(out):
    inventory=json.loads((out/"diagnosis_manifest.json").read_text())
    campaign=Path(inventory["campaign"])
    manifest,digest=verify_manifest(campaign)
    assert digest==inventory["campaign_manifest_sha256"]
    for r in inventory["runs"]:
        for filename,key in (("final.pt","checkpoint_sha256"),("evaluation.json","evaluation_sha256"),("training.jsonl","log_sha256")):
            assert sha(Path(r["folder"])/filename)==r[key], (r,filename)
    for filename,key in (("observations.npy","observation_sha256"),("statistics.npz","statistics_sha256")):
        assert sha(campaign/"data/mixed_image"/filename)==manifest["data"]["mixed_image"][key]
    assert sha(Path(__file__).with_name("diagnose_matryoshka.py"))==inventory["diagnostic_source_sha256"]
    assert sha(Path(__file__).with_name("verify_matryoshka_outputs.py"))=="e2fcbd8eb516eff6782316b73b62b513987751d5bdd3c332640dc0abd7fcfd86"
    return inventory,campaign,manifest


def precheck(out):
    inventory,campaign,manifest=preserve(out)
    diagnosis=json.loads((out/"results.json").read_text())
    optimization=json.loads((out/"optimization/summary.json").read_text())
    assert diagnosis["complete"] and optimization["complete"]
    protocol=json.loads((out/"optimization/optimization_protocol.json").read_text())
    assert sha(Path(__file__).with_name("diagnose_matryoshka_optimization.py"))==protocol["source_sha256"]
    source_evaluations=[]
    for r in inventory["runs"]:
        evaluation=json.loads((Path(r["folder"])/"evaluation.json").read_text())
        expected={k:r[k] for k in ("family","condition","seed")}
        expected.update(step=0 if r["condition"]=="random" else 52205 if r["condition"]=="full_compute" else 50000,
                        manifest_sha256=inventory["campaign_manifest_sha256"])
        verified=verify_evaluation(evaluation,manifest,expected,r["checkpoint_sha256"])
        source_evaluations.append({"condition":r["condition"],"seed":r["seed"],"verification":verified})
        print(json.dumps({"verified_original":r["condition"],"seed":r["seed"]}),flush=True)
    stats=np.load(campaign/"data/mixed_image/statistics.npz")
    batch=generate("mixed_image","diagnosis_eval_v1",1024,seed=20261104)
    x=torch.from_numpy((batch.x-stats["mean"])/stats["std"])
    gradients=[]
    for r in inventory["runs"]:
        if r["condition"]!="nested":continue
        model,payload=load_model(Path(r["folder"])/"final.pt","cpu")
        reference=next(v for v in diagnosis["runs"] if v["run"]==r)["gradient_diagnostics"]
        values=[]
        for i in range(8):
            b=x[32*i:32*(i+1)]
            _,losses=model.loss(b,objective="nested",noise=noise_bank(len(b),seed=stable_seed("diagnosis_gradient",i)))
            grad=torch.autograd.grad(losses[8],tuple(model.reader.parameters()))
            norm=float(sum(g.double().square().sum() for g in grad).sqrt())
            recorded=reference["batches"][i]["groups"]["reader"]["prefix_gradient_norms"][0]
            assert np.isclose(norm,recorded,rtol=1e-5,atol=1e-12),(norm,recorded)
            values.append(norm)
        gradients.append({"seed":r["seed"],"original_loss_width8_reader_gradient_norms":values,
                          "zero_batches":sum(v==0 for v in values),"matches_diagnostic_manual_path":True})
    continuations=[]
    for seed in (0,1):
        rows=[r for r in optimization["results"] if r["seed"]==seed]
        assert len(rows)==4 and len({r["training_indices_sha256"] for r in rows})==1
        original=next(r for r in inventory["runs"] if r["condition"]=="nested" and r["seed"]==seed)
        source=torch.load(Path(original["folder"])/"final.pt",map_location="cpu",weights_only=False)
        for r in rows:
            checkpoint=out/"optimization"/f"seed_{seed}"/r["arm"]/"final.pt"
            assert sha(checkpoint)==r["final_checkpoint_sha256"]
            model,payload=load_model(checkpoint,"cpu")
            assert payload["model_config"]==source["model_config"]
            assert payload["step"]==52000 and payload["source_step"]==50000
            assert payload["source_checkpoint_sha256"]==original["checkpoint_sha256"]
            assert payload["manifest_sha256"]==sha(out/"optimization/optimization_protocol.json")
            groups=payload["optimizer"]["param_groups"]
            lr=.00003 if r["arm"]=="smaller_lr" else .0003
            for group,old in zip(groups,source["optimizer"]["param_groups"]):
                assert group["lr"]==lr
                assert {k:v for k,v in group.items() if k!="lr"}=={k:v for k,v in old.items() if k!="lr"}
            expected_step=52000 if r["arm"] in ("continue","smaller_lr") else 2000
            steps={int(s["step"].item()) for s in payload["optimizer"]["state"].values()}
            assert steps=={expected_step},steps
            verify_norms(model.norm_report())
            continuations.append({"seed":seed,"arm":r["arm"],"optimizer_step":expected_step,
                                  "learning_rate":lr,"model_config_unchanged":True,
                                  "training_indices_sha256":r["training_indices_sha256"],"checkpoint_sha256":sha(checkpoint)})
    witness=next(r for r in diagnosis["runs"] if r["run"]["condition"]=="additive")["same_class_witness"]
    assert witness["maximum_loss_difference"]==0 and witness["norms"]["parameter_count"]==2599040
    verify_norms(witness["norms"])
    result={"precheck_complete":True,"source_inventory_unchanged":True,"original_runs_checked":len(inventory["runs"]),
            "manifest_sha256":inventory["campaign_manifest_sha256"],"source_evaluations":source_evaluations,
            "direct_original_loss_gradient_replay":gradients,"continuations":continuations,
            "same_class_witness":witness,"verification_script_sha256":sha(__file__),
            "python":sys.version,"torch":torch.__version__,"numpy":np.__version__,
            "created_utc":datetime.now(timezone.utc).isoformat()}
    save(out/"preservation_precheck.json",result)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--precheck-only",action="store_true");args=parser.parse_args()
    torch.set_num_threads(2);out=args.out
    if args.precheck_only or not (out/"preservation_precheck.json").exists():precheck(out)
    if args.precheck_only:return
    inventory,campaign,manifest=preserve(out)
    previous=json.loads((out/"preservation_precheck.json").read_text())
    assert previous["verification_script_sha256"]==sha(__file__)
    result=json.loads((out/"optimization/composition_results.json").read_text())
    assert result["complete"] and len(result["results"])==8
    coverage=json.loads((out/"optimization/full_evaluation_coverage_v2.json").read_text())
    assert result["protocol"]==coverage
    assert coverage["source_sha256"]==sha(Path(__file__).with_name("evaluate_matryoshka_diagnosis.py"))
    assert coverage["supersedes_sha256"]==sha(out/"optimization/full_evaluation_coverage.json")
    rows=[]
    for r in result["results"]:
        path=Path(r["checkpoint"])
        assert sha(path)==r["sha256"]
        evaluation=json.loads((path.parent/"evaluation.json").read_text())
        expected={"family":"mixed_image","condition":"diagnostic_"+r["arm"],"seed":r["seed"],"step":52000,
                  "manifest_sha256":sha(out/"optimization/optimization_protocol.json")}
        verified=verify_evaluation(evaluation,manifest,expected,r["sha256"])
        assert verified==r["verification"]
        rows.append({"seed":r["seed"],"arm":r["arm"],"evaluation_sha256":sha(path.parent/"evaluation.json"),"verification":verified})
    output=previous|{"complete":True,"final_verified_utc":datetime.now(timezone.utc).isoformat(),
                     "continuation_evaluations":rows,"precheck_sha256":sha(out/"preservation_precheck.json"),
                     "scope":"Independent saved-metric arithmetic replay plus preservation and structural checks. Gradient replay calls the original model.loss; it is not an independent implementation of differentiation. No additional agent review is claimed."}
    save(out/"verification.json",output)
    print(json.dumps({"complete":True,"original_runs_verified":len(inventory["runs"]),"continuation_evaluations_verified":len(rows)}),flush=True)


if __name__=="__main__":main()
