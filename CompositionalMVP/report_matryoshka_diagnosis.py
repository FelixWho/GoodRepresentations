"""Render completed diagnostic evidence without changing scientific runs."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--figure-only",action="store_true")
    args=parser.parse_args();out=args.out
    d=json.loads((out/"results.json").read_text())
    o=json.loads((out/"optimization/summary.json").read_text())
    c=json.loads((out/"recoded_copy/results.json").read_text())
    semantic=json.loads((out/"optimization/composition_results.json").read_text())
    if not (d["complete"] and o["complete"] and c["complete"] and (semantic["complete"] or args.figure_only) and (out/"optimization/finished.json").exists()):
        raise RuntimeError("Diagnostic checks remain unfinished")
    rows={(r["run"]["condition"],r["run"]["seed"]):r for r in d["runs"]}
    copies={(r["run"]["condition"],r["run"]["seed"]):r for r in c["runs"]}
    arms={(r["arm"],r["seed"]):r for r in o["results"]}
    nested=[rows[("nested",s)] for s in (0,1)]
    lines=["# Diagnosis of Matryoshka copying and optimization", "",
        "The two completed Matryoshka runs show severe optimization degradation. Their codes are redundant but do not behave like interchangeable copies of one whole-image embedding. Short matched continuations do not rescue the original objective. Separately, the original model class admits a much lower-loss solution without the nonlinear reuse required by the composition test.","",
        "This diagnosis covers the first simulated image world and the 12 checkpoints completed when its inventory was frozen. The four-world campaign continues independently. Its objective, weights, data, evaluator and acceptance criteria were not modified.","",
        "## The copying explanation", "",
        "All losses below are the original mean of the four prefix reconstruction losses, evaluated on the same 1,024 fresh source-distribution observations with four paired noise draws. These differ from the main report's width-64 reconstruction scores on shifted test distributions. Lower is better.","",
        "| Diagnostic substitution | Seed 0 | Seed 1 |", "|---|---:|---:|",
    ]
    for key,label in (("native","Original codes"),("mean_broadcast","Repeat the within-image mean code"),
                      ("port_permutation","Shuffle the codes within each image"),("products_removed","Remove all product terms")):
        vals=[r["substitutions"][key]["nested_loss"] for r in nested]
        lines.append(f"| {label} | {vals[0]:.4f} | {vals[1]:.4f} |")
    direct=[];recoded=[]
    for seed,r in enumerate(nested):
        direct.append(min(v["nested_loss"] for k,v in r["substitutions"].items() if k.startswith("copy_port_")))
        recoded.append(min(v["nested_loss"] for k,v in copies[("nested",seed)]["substitutions"].items() if k.startswith("recoded_port_")))
    lines += [f"| Best of all 16 single-code broadcasts | {direct[0]:.4f} | {direct[1]:.4f} |",
              f"| Best of all 16 broadcasts after affine recoding | {recoded[0]:.4f} | {recoded[1]:.4f} |","",
        "Raw duplication, averaging and permutation damage reconstruction. Fitting source-only affine maps from one code to the remaining codes also leaves a substantial loss increase, even after reporting the most favorable of all 16 choices. This rejects the literal copy-and-average account as an exact explanation of these checkpoints. The affine check tests specific finite-data ridge fits; it is not a proof against every possible affine recoding. Neither check rules out arbitrary nonlinear redundancy or precomputation of relationships in the whole-image reader.","",
        "Removing products also damages reconstruction, so the trained models use the combining operations. That alone does not establish useful composition: their original independent-donor and downstream-use tests fail. High coordinate agreement is misleading here because many coordinates are saturated at the same constant signs; centered similarities and functional substitutions were checked separately. The random encoder further demonstrates that unchanged reconstruction can simply mean the reconstruction head is uninformative.","",
        "## Evidence of suboptimal fitting", "",
        "| Observation | Seed 0 | Seed 1 |", "|---|---:|---:|",
    ]
    sat=[r["similarity"]["saturation"]["0.99"] for r in nested]
    attenuation=[r["gradient_diagnostics"]["mean_pre_tanh_gradient_over_code_gradient"] for r in nested]
    zeros=[sum(b["groups"]["reader"]["prefix_gradient_norms"][0]==0 for b in r["gradient_diagnostics"]["batches"]) for r in nested]
    best=[r["trajectory"]["best_logged_2500_update_window"]["mean_loss"] for r in nested]
    last=[r["trajectory"]["last_logged_2500_update_window"]["mean_loss"] for r in nested]
    lines += [f"| Earlier best window of logged training loss | {best[0]:.4f} | {best[1]:.4f} |",
              f"| Final window of logged training loss | {last[0]:.4f} | {last[1]:.4f} |",
              f"| Code values with magnitude above 0.99 | {100*sat[0]:.3f}% | {100*sat[1]:.3f}% |",
              f"| Gradient norm surviving the tanh layer | {100*attenuation[0]:.3f}% | {100*attenuation[1]:.3f}% |",
              f"| Examined batches with zero width-8 reader gradient | {zeros[0]}/8 | {zeros[1]}/8 |","",
        "The loss first improves and then deteriorates as saturation grows. The logged windows contain ten sampled minibatches spanning approximately 2,500 updates; they are descriptive history, not a fresh evaluation of an earlier checkpoint. The gradient measurements use eight preselected batches of 32 observations. Rare inputs can still produce nonzero gradients, so this is not a claim that all encoder learning has stopped.","",
        "For the actual tanh layer, \\(\\partial h/\\partial a=1-\\tanh^2(a)\\). Saturated outputs suppress this factor; float32 outputs exactly at \\(\\pm1\\) have exactly zero derivative. Added noise occurs after tanh and cannot restore that derivative. The loss remains connected correctly; the learned parameter state makes much of the path ineffective.","",
    ]
    witness=rows[("additive",0)]["same_class_witness"]
    lines += [f"A completed additive control gives a stronger check than saturation alone. Its exact reader, head and linear combining coefficients were embedded into the original rank-8 model, setting the product parameters to zero. The parameter count remains {witness['norms']['parameter_count']:,}, all original bounds are satisfied, and the maximum loss difference from the additive model is {witness['maximum_loss_difference']:.1f}. This feasible original-model setting achieves loss {witness['mean_nested_loss']:.4f}, compared with {nested[0]['substitutions']['native']['nested_loss']:.4f} and {nested[1]['substitutions']['native']['nested_loss']:.4f} for the failing Matryoshka models. Their high loss is therefore not a necessary consequence of the original objective or model capacity.","",
        "The completed direct, additive and smaller-product-rank controls fit their nested losses substantially better. The wide model with separate combining weights at each depth also degrades. This pattern associates the difficulty with the expressive product-based recursive model under nested supervision; it does not isolate one precise cause or establish that weight sharing alone is responsible.","",
        "The surviving gradients from different prefixes do not show pervasive cancellation in these final checkpoints. The ratio of the norm of their sum to the sum of their norms averages 0.83 and 0.97 for the two readers. Zero-gradient prefixes contribute no direction, so these endpoint measurements cannot rule out earlier conflicts. They do not support persistent gradient opposition as the main current bottleneck.","",
        "## Matched continuations with the original objective", "",
        "Each arm starts from a copy of a completed checkpoint and receives exactly 2,000 additional updates with the same per-seed minibatches, paired fresh CPU noise, original four-prefix loss, code noise and parameter projections. CPU continuation is not claimed to reproduce the GPU trajectory bit-for-bit. Learning-rate and optimizer-state changes are diagnostic interventions, not changes to the loss or the admitted campaign.","",
        "| Continuation | Seed 0 final loss | Seed 1 final loss |", "|---|---:|---:|",
    ]
    names={"continue":"Original optimizer", "smaller_lr":"Ten-times smaller learning rate",
           "reset_optimizer":"Reset optimizer", "desaturate_reset":"Rescale final reader outputs once and reset optimizer"}
    for arm,label in names.items():
        v=[arms[(arm,s)]["timeline"][-1]["evaluation"]["nested_loss"] for s in (0,1)]
        lines.append(f"| {label} | {v[0]:.4f} | {v[1]:.4f} |")
    lines += ["", "The one-time rescaling uses only unlabelled training observations to bring each final reader preactivation RMS to at most one. It adds no layer, target or penalty. It changes the starting function and effective parameter scales, so it is a coarse optimization probe rather than an isolated proof of a single cause.","",
        "| Rescaled continuation | Seed 0 | Seed 1 |", "|---|---:|---:|",
    ]
    for step in (0,200,2000):
        vals=[next(t for t in arms[("desaturate_reset",s)]["timeline"] if t["step"]==step)["evaluation"]["saturation_0_99"] for s in (0,1)]
        lines.append(f"| Fraction saturated after {step:,} extra updates | {100*vals[0]:.3f}% | {100*vals[1]:.3f}% |")
    lines += ["",f"The predetermined source-only selection chose `{o['selected_by_source_loss']}`. The requirement of at least a 20% loss improvement over matched continuation in both seeds was {'met' if o['full_evaluation_triggered'] else 'not met'}. Coverage was then expanded to all eight fixed continuations before examining their new composition results, because useful composition could improve despite worse reconstruction. No further training or outcome-based model selection was performed.","",
        "Every continuation receives the complete original composition evaluator: source calibration on 4,096/2,048/4,096 observations, 256 configuration families in each of three strata, 16 noise repetitions, eight donor contexts and 408 required gates. The separate verifier independently recomputes all primary metrics and confidence bounds and checks the calibration and secondary curves.","",
        "| Continuation | Seed | Primitive NMSE | Consumed native interaction error | Consumed recombined interaction error | Full composition pass |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for seed,r in enumerate(nested):
        original=json.loads((Path(r["run"]["folder"])/"evaluation.json").read_text())
        metrics=original["primary"]["metrics"]
        primitive=np.mean([v["mean"] for k,v in metrics.items() if "/native/primitive_" in k])
        interactions={kind:np.mean([v["mean"] for k,v in metrics.items() if
                      f"/consumed_interaction/{kind}/" in k and k.endswith("/numerator")]) for kind in ("native","built")}
        lines.append(f"| Original 50,000-update checkpoint | {seed} | {primitive:.4f} | {interactions['native']:.4f} | {interactions['built']:.4f} | {'Yes' if original['primary']['composition_pass'] else 'No'} |")
    for r in semantic["results"]:
        lines.append(f"| {names[r['arm']]} | {r['seed']} | {r['primitive_nmse']:.4f} | {r['consumed_interaction_errors']['native']:.4f} | {r['consumed_interaction_errors']['built']:.4f} | {'Yes' if r['verification']['composition_pass'] else 'No'} |")
    passed=sum(r["verification"]["composition_pass"] for r in semantic["results"])
    local_checks=[];built_checks=[]
    for r in semantic["results"]:
        metrics=json.loads((Path(r["checkpoint"]).parent/"evaluation.json").read_text())["primary"]["metrics"]
        local_checks.extend(v for k,v in metrics.items() if "/local_interaction/" in k and k.endswith("/numerator"))
        built_checks.extend(v for k,v in metrics.items() if "/consumed_interaction/built/" in k and k.endswith("/numerator"))
    lines += ["", "Primitive NMSE is error in reading individual variables from the frozen assigned codes, normalized by source variance and averaged across variables and test strata. Consumed interaction error measures whether a compound code contributes the required nonlinear response when another learned combining stage uses it. For that error, zero is ideal and one is the no-response reference; the full criterion uses confidence bounds for each assay, not these pooled means. `Native` uses a compound code read from one observation; `recombined` constructs it from independently sourced operand codes. The latter tests actual reuse beyond variable recovery.","",
        f"{passed} of eight diagnostic continuations pass the full composition criterion. Across these continuations, {sum(v['passed'] for v in local_checks)} of {len(local_checks)} local nonlinear interaction checks and {sum(v['passed'] for v in built_checks)} of {len(built_checks)} recombined downstream interaction checks pass. The individual recombined downstream interaction errors range from {min(v['mean'] for v in built_checks):.6f} to {max(v['mean'] for v in built_checks):.6f}. These finer checks distinguish an absent interaction response from merely missing one strict overall gate.","",
        "These are two seeds from one world, not a five-seed or four-world conclusion. Two thousand extra updates cannot rule out recovery with a different optimization method or a much longer budget.","",
        "## What this establishes", "",
        "The evidence favors serious optimization degradation over the literal copying shortcut as the explanation for these two checkpoints' poor fit. Saturation sharply restricts useful gradients, and the simple continuation/reset probes do not recover the earlier quality. The exact mechanism driving the deterioration remains partly unresolved; saturation, parameter scaling and the constrained combining stages interact.","",
        "A separate limitation remains: the same-class additive witness has much lower loss while its cross-input nonlinear interactions are identically zero. It fails the required nonlinear reuse tests. Thus substantial reconstruction improvements are possible without the particular reusable computations being tested. This is not a proof about global optima or about whether a still lower-loss compositional solution exists. Repairing optimization would not, by itself, establish compositionality. Failure of these specified product tests also does not rule out every possible simpler composition.","",
        "## Evidence and reproduction", "",
        "![Training and diagnostic evidence](diagnosis.png)","",
        "- [Frozen diagnostic inventory and protocol](diagnosis_manifest.json)",
        "- [Source validation and activation substitutions](results.json)",
        "- [Affine recoding tests](recoded_copy/results.json)",
        "- [Matched continuation protocol](optimization/optimization_protocol.json)",
        "- [Matched continuation results](optimization/summary.json)",
        "- [Full composition evaluations and independent replay](optimization/composition_results.json)",
        "- [Preservation and independent arithmetic checks](verification.json)","",
        "Original checkpoint, evaluation and training-log hashes are rechecked after analysis. The exact additive embedding, a literal-copy positive control and a distinct-code negative control pass diagnostic regression tests. Fresh-source fitting never supplies variables to the encoder. CPU diagnosis ran alongside the GPU campaign; subsequent wall-clock timings may include that resource contention, while its update/FLOP budgets remain unchanged.",
    ]
    if not args.figure_only:
        (out/"REPORT.md").write_text("\n".join(lines)+"\n")
    save_summary={"diagnosis":"severe optimization degradation; literal/affine-recoded copy explanations insufficient",
                  "cases":len(d["runs"]),"nested_seeds":[0,1],"original_source_objective":[r["substitutions"]["native"]["nested_loss"] for r in nested],
                  "same_class_additive_objective":witness["mean_nested_loss"],"zero_short_prefix_batches":zeros,
                  "optimization_selection":o["selected_by_source_loss"],"rescue_triggered":o["full_evaluation_triggered"],
                  "diagnostic_composition_passes":passed,"diagnostic_composition_evaluations":len(semantic["results"])}
    if not args.figure_only:
        (out/"diagnostic_summary.json").write_text(json.dumps(save_summary,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axs=plt.subplots(2,2,figsize=(12,8.8),layout="constrained")
    colors={0:"#b83e38",1:"#dd8a2b"}
    for seed,r in enumerate(nested):
        history=r["trajectory"]["diagnostics"]
        steps=[z["step"]/1000 for z in history]
        axs[0,0].plot(steps,[z["loss"] for z in history],color=colors[seed],label=f"Matryoshka seed {seed}")
        axs[0,1].semilogy(steps,[max(1-z["diagnostics"]["reader_tanh_saturation_fraction"],1e-6) for z in history],color=colors[seed],label=f"Matryoshka seed {seed}")
    for condition,label,color in (("additive","Additive control","#28866c"),("untied_params","Smaller product rank","#6170ab")):
        history=rows[(condition,0)]["trajectory"]["diagnostics"]
        axs[0,0].plot([z["step"]/1000 for z in history],[z["loss"] for z in history],color=color,label=label)
        axs[0,1].semilogy([z["step"]/1000 for z in history],[max(1-z["diagnostics"]["reader_tanh_saturation_fraction"],1e-6) for z in history],color=color,label=label)
    axs[0,0].set(title="Original nested training loss",xlabel="Training updates (thousands)",ylabel="Four-prefix reconstruction loss")
    axs[0,0].legend(fontsize=8)
    axs[0,1].set(title="Fraction of code values not saturated",xlabel="Training updates (thousands)",ylabel="Fraction with absolute value at most 0.99")
    labels=["Original", "Mean\nbroadcast", "Shuffled\nports", "Best affine\nrecoding"]
    for seed,r in enumerate(nested):
        vals=[r["substitutions"][k]["nested_loss"] for k in ("native","mean_broadcast","port_permutation")]+[recoded[seed]]
        axs[1,0].bar(np.arange(4)+(seed-.5)*.34,vals,width=.34,color=colors[seed],label=f"Seed {seed}")
    axs[1,0].set_xticks(np.arange(4),labels);axs[1,0].set(title="Functional copying tests",ylabel="Same loss on fresh source observations")
    axs[1,0].legend(fontsize=8)
    armcolors={"continue":"#333333","smaller_lr":"#3984af","reset_optimizer":"#28866c","desaturate_reset":"#9b4b9a"}
    for arm in names:
        for seed in (0,1):
            timeline=arms[(arm,seed)]["timeline"]
            axs[1,1].plot([t["step"] for t in timeline],[t["evaluation"]["nested_loss"] for t in timeline],
                          color=armcolors[arm],linestyle="-" if seed==0 else "--",label=names[arm] if seed==0 else None)
    axs[1,1].set(title="Matched continuation: solid seed 0, dashed seed 1",xlabel="Additional updates",ylabel="Same loss on fresh source observations")
    axs[1,1].legend(fontsize=7)
    for ax in axs.flat:ax.grid(alpha=.15,axis="y")
    fig.savefig(out/"diagnosis.png",dpi=160)
    fig.savefig(out/"diagnosis.pdf")
    plt.close(fig)
    print(json.dumps({"figure_complete":True,"composition_evaluations_complete":semantic["complete"]} if args.figure_only else save_summary,indent=2))


if __name__=="__main__":main()
