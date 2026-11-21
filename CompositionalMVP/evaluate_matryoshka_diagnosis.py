"""Full composition coverage for every matched continuation, regardless of loss."""
import argparse
import json
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import torch
from matryoshka_evaluate import evaluate_checkpoint, EVALUATION_SPEC
from diagnose_matryoshka import sha, save
from verify_matryoshka_outputs import verify_evaluation


def evaluate_case(case, campaign, out, manifest):
    torch.set_num_threads(2)
    stats=np.load(campaign/"data/mixed_image/statistics.npz")
    path=Path(case["checkpoint"])
    if sha(path)!=case["sha256"]:raise RuntimeError("Diagnostic checkpoint changed")
    started=time.perf_counter()
    print(json.dumps({"phase":"full_composition_evaluation","seed":case["seed"],"arm":case["arm"]}),flush=True)
    evaluate_checkpoint(path,stats["mean"],stats["std"],device="cpu")
    # Verify the persisted representation, as the independent campaign verifier does.
    # The fresh evaluator return uses a tuple for calibration_sizes; JSON uses a list.
    result=json.loads((path.parent/"evaluation.json").read_text())
    expected={"family":"mixed_image","condition":"diagnostic_"+case["arm"],"seed":case["seed"],
              "step":52000,"manifest_sha256":sha(out/"optimization_protocol.json")}
    verification=verify_evaluation(result,manifest,expected,case["sha256"])
    metrics=result["primary"]["metrics"]
    primitive=[v["mean"] for k,v in metrics.items() if "/native/primitive_" in k]
    compound=[v["mean"] for k,v in metrics.items() if len(k.split("/"))==3 and k.split("/")[1]=="native" and k.split("/")[2] in ("A","B","C1","C2","C","P","G")]
    interactions={kind:float(np.mean([v["mean"] for k,v in metrics.items() if
                    f"/consumed_interaction/{kind}/" in k and k.endswith("/numerator")])) for kind in ("native","built")}
    entry=case|{"verification":verification,"primitive_nmse":float(np.mean(primitive)),
                "compound_nmse":float(np.mean(compound)),"consumed_interaction_errors":interactions,
                "evaluation_seconds":time.perf_counter()-started}
    print(json.dumps({"seed":case["seed"],"arm":case["arm"],"composition_pass":verification["composition_pass"],
                      "primitive_nmse":entry["primitive_nmse"],"consumed":interactions,
                      "seconds":entry["evaluation_seconds"]}),flush=True)
    return entry


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--diagnosis",type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(2)
    out=args.diagnosis/"optimization"
    if not (out/"finished.json").exists():raise RuntimeError("Matched continuations are not complete")
    original=json.loads((args.diagnosis/"diagnosis_manifest.json").read_text())
    campaign=Path(original["campaign"])
    manifest=json.loads((campaign/"manifest.json").read_text())
    optimization=json.loads((out/"optimization_protocol.json").read_text())
    cases=[]
    for seed in (0,1):
        for arm in optimization["spec"]["arms"]:
            path=out/f"seed_{seed}"/arm/"final.pt"
            cases.append({"seed":seed,"arm":arm,"checkpoint":str(path.resolve()),"sha256":sha(path)})
    protocol={"source_sha256":sha(__file__),"evaluation_spec":EVALUATION_SPEC,"cases":cases,
              "supersedes_sha256":sha(out/"full_evaluation_coverage.json"),
              "wrapper_revision":"Reload saved JSON before independent verification to normalize tuple/list representation. Run independent frozen-checkpoint evaluations in two CPU processes, each with two Torch threads. No change to scientific computation, data, thresholds or checkpoints. The first evaluation from v1 is reused unchanged.",
              "coverage_expansion":"Evaluate all eight fixed continuation arms, regardless of reconstruction loss. This expands the earlier source-loss-triggered coverage because useful composition could improve even with worse reconstruction. No new weights, training, thresholds, fitting rules, or outcome-based selection.",
              "main_campaign_manifest_sha256":sha(campaign/"manifest.json"),
              "optimization_protocol_sha256":sha(out/"optimization_protocol.json")}
    p=out/"full_evaluation_coverage_v2.json"
    if p.exists() and json.loads(p.read_text())!=protocol:raise RuntimeError("Evaluation coverage changed")
    if not p.exists():save(p,protocol)
    results=[]
    order={(case["seed"],case["arm"]):i for i,case in enumerate(cases)}
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending=[pool.submit(evaluate_case,case,campaign,out,manifest) for case in cases]
        for future in as_completed(pending):
            results.append(future.result())
            results.sort(key=lambda x:order[(x["seed"],x["arm"])])
            save(out/"composition_results.json",{"complete":False,"protocol":protocol,"results":results})
    save(out/"composition_results.json",{"complete":True,"protocol":protocol,"results":results})


if __name__=="__main__":main()
