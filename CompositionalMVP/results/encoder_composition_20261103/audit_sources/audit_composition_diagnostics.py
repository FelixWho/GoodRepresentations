"""Posthoc source-code diagnostics; never changes the primary calibration."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np


def entropy(probability):
    p=np.asarray(probability);p=p[p>0]
    return float(-(p*np.log2(p)).sum())


def collision_witness(codes,truth,nodes,outcomes,public_id):
    leaf_columns=sorted((j for j,n in enumerate(nodes) if n['op'] is None),key=lambda j:nodes[j]['leaf'])
    if len(leaf_columns)!=3:return None
    assert np.array_equal(truth[:,-1],outcomes)
    values=truth[:,leaf_columns]
    for position in range(3):
        seen={};other=[j for j in range(3) if j!=position]
        for row in range(len(codes)):
            key=(codes[row].tobytes(),tuple(values[row,other].tolist()))
            if key in seen:
                earlier=seen[key]
                if outcomes[earlier]!=outcomes[row]:
                    assert np.array_equal(codes[earlier],codes[row])
                    assert int((values[earlier]!=values[row]).sum())==1
                    return dict(public_source_id=public_id,rows=[earlier,row],same_visible_layout=True,
                        changed_leaf_index=position,true_leaf_values=values[[earlier,row]].tolist(),
                        public_root_outcomes=outcomes[[earlier,row]].tolist(),
                        complete_exposed_node_codes=codes[[earlier,row]].tolist(),
                        node_spans=[n['span'] for n in nodes])
            else:seen[key]=row
    return None


def diagnose(root):
    root=Path(root);rows=[]
    sys.path.insert(0,str((root/'sources').resolve()))
    import torch
    import composition_core as core
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    accepted=json.loads((root/'ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json').read_text())
    assert hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest()==accepted['files']['composition_core.py']
    def quantizer_stats(model,patches):
        model.eval()
        for p in model.parameters():p.requires_grad_(False)
        before=core.digest(model)
        with torch.no_grad():
            logits=model.local_logits(torch.from_numpy(patches).float().unsqueeze(1)/255)
            probability=logits.softmax(-1).double()
            peak=probability.max(-1).values
            entropy_nats=-(probability*probability.clamp_min(1e-300).log()).sum(-1)
            centered=logits.double()-logits.double().mean(-1,keepdim=True)
            norm=centered.norm(dim=-1)
        assert core.digest(model)==before
        summary=lambda value:dict(minimum=float(value.min()),median=float(value.median()),maximum=float(value.max()),mean=float(value.mean()))
        return dict(softmax_peak_probability=summary(peak),softmax_entropy_nats=summary(entropy_nats),
            centered_logit_norm=summary(norm),hard_states=logits.argmax(-1).tolist(),
            peak_probability_by_prototype=peak.tolist(),entropy_nats_by_prototype=entropy_nats.tolist(),
            centered_logit_norm_by_prototype=norm.tolist(),model_digest=before)
    for world_index in range(3):
        world=root/f'world_{world_index}'
        corpus=core.PublicCorpus(world/'public_source.npz')
        prototypes=np.unique(corpus.groups[0].patches.reshape(-1,24,8),axis=0)
        assert len(prototypes)==7
        prototype_hashes=[hashlib.sha256(p.tobytes()).hexdigest() for p in prototypes]
        metadata=json.loads((world/'private_source.json').read_text())
        with np.load(world/'private_source.npz') as values:
            truths={m['public_id']:values[f'v_{m["public_id"]}'] for m in metadata}
        with np.load(world/'public_source.npz') as public:
            outcomes={m['public_id']:public[f'y_{m["public_id"]}'] for m in metadata}
        for condition in ('reuse','ordinary','blocked'):
            for seed in (17,29,43):
                run=world/f'{condition}_seed{seed}'
                if not (run/'grading_complete.json').exists():continue
                grading=json.loads((run/'grading.json').read_text());pi=np.array(grading['pi'])
                checkpoint=torch.load(run/'final.pt',weights_only=False)
                initial=core.VisualEncoder(seed);initial_stats=quantizer_stats(initial,prototypes)
                training_manifest=json.loads((run/'training_manifest.json').read_text())
                assert initial_stats['model_digest']==training_manifest['initial_digest']
                pre_checkpoint=torch.load(run/'pre_final.pt',weights_only=False);assert pre_checkpoint['step']==4000
                pre_model=core.VisualEncoder(seed);pre_model.load_state_dict(pre_checkpoint['model'])
                pre_stats=quantizer_stats(pre_model,prototypes)
                assert pre_stats['model_digest']==pre_checkpoint['model_digest']
                final=core.VisualEncoder(seed);final.load_state_dict(checkpoint['model'])
                final_stats=quantizer_stats(final,prototypes)
                assert final_stats['model_digest']==grading['model_before']==checkpoint['model_digest']
                confusion=np.zeros((7,7),dtype=np.int64);compounds=np.zeros(7,dtype=np.int64);witness=None
                with np.load(run/'frozen_predictions.npz') as saved:
                    for m in metadata:
                        codes=saved[f'source_{m["public_id"]}'];truth=truths[m['public_id']]
                        if witness is None:witness=collision_witness(codes,truth,m['nodes'],outcomes[m['public_id']],m['public_id'])
                        for j,n in enumerate(m['nodes']):
                            good=codes[:,j]>=0
                            if n['op'] is None:
                                np.add.at(confusion,(truth[good,j],codes[good,j]),1)
                            else:compounds+=np.bincount(codes[good,j],minlength=7)
                total=confusion.sum();joint=confusion/total
                p_value=joint.sum(1);p_code=joint.sum(0);expected=p_value[:,None]*p_code[None,:]
                good=joint>0;mutual=float((joint[good]*np.log2(joint[good]/expected[good])).sum())
                value_entropy=entropy(p_value);code_entropy=entropy(p_code)
                normalization=float(np.sqrt(value_entropy*code_entropy))
                nmi=0. if normalization==0 else mutual/normalization
                denom=confusion.sum(1)
                def accuracy(mapping):return float(sum(confusion[mapping[c],c]/denom[mapping[c]] for c in range(7))/7)
                best=max(accuracy(perm) for perm in itertools.permutations(range(7)))
                trace=json.loads((run/'trace.json').read_text())
                rows.append(dict(world=world_index,condition=condition,seed=seed,
                    source_leaf_active_states=np.flatnonzero(confusion.sum(0)).tolist(),
                    source_leaf_true_by_code=confusion.tolist(),source_leaf_entropy_bits=code_entropy,
                    source_leaf_value_entropy_bits=value_entropy,source_leaf_mutual_information_bits=mutual,
                    source_leaf_normalized_mutual_information=nmi,
                    source_leaf_best_permutation_accuracy=best,source_leaf_primary_global_mapping_accuracy=accuracy(pi),
                    source_compound_active_states=np.flatnonzero(compounds).tolist(),
                    source_root_accuracy=float(np.mean(grading['source_root_training'])),
                    final_source_training_loss=trace[-1]['ordinary'],collision_witness=witness,
                    initial_digest=training_manifest['initial_digest'],config=checkpoint['config'],
                    source_sha256=checkpoint['identity']['source_sha256'],final_data_rng=checkpoint['rng'],
                    unlabeled_quantizer=dict(prototypes=7,selection='Seven unique raw pixel patches from the first pixel-hash source group; no private factor values used',
                        prototype_sha256=prototype_hashes,temperature=1,probability_precision='float32 softmax, float64 statistic accumulation',initial=initial_stats,final=final_stats)))
                rows[-1]['unlabeled_quantizer']['pre_final']=pre_stats
                rows[-1]['unlabeled_quantizer']['pre_final_step']=4000
                rows[-1]['unlabeled_quantizer']['final_step']=4250
                rows[-1]['unlabeled_quantizer']['pre_final_final_hard_states_equal']=pre_stats['hard_states']==final_stats['hard_states']
    metrics=('source_leaf_best_permutation_accuracy','source_leaf_primary_global_mapping_accuracy',
             'source_leaf_entropy_bits','source_leaf_mutual_information_bits','source_leaf_normalized_mutual_information','source_root_accuracy')
    grouped={}
    for condition in ('reuse','ordinary','blocked'):
        selected=[r for r in rows if r['condition']==condition]
        grouped[condition]=dict(runs=len(selected),certified_collision_runs=sum(r['collision_witness'] is not None for r in selected),median_active_leaf_states=None if not selected else float(np.median([len(r['source_leaf_active_states']) for r in selected])),
            **{key:None if not selected else float(np.median([r[key] for r in selected])) for key in metrics},
            final_quantizer_median_peak=None if not selected else float(np.median([r['unlabeled_quantizer']['final']['softmax_peak_probability']['median'] for r in selected])),
            final_quantizer_median_entropy_nats=None if not selected else float(np.median([r['unlabeled_quantizer']['final']['softmax_entropy_nats']['median'] for r in selected])),
            final_quantizer_median_centered_norm=None if not selected else float(np.median([r['unlabeled_quantizer']['final']['centered_logit_norm']['median'] for r in selected])))
        grouped[condition]['pre_final_prototype_collision_runs']=sum(len(set(r['unlabeled_quantizer']['pre_final']['hard_states']))<7 for r in selected)
        grouped[condition]['pre_final_final_prototype_codes_equal_runs']=sum(r['unlabeled_quantizer']['pre_final_final_hard_states_equal'] for r in selected)
    paired={}
    for control in ('ordinary','blocked'):
        differences=[]
        for world_index in range(3):
            for seed in (17,29,43):
                a=next((r for r in rows if r['world']==world_index and r['seed']==seed and r['condition']=='reuse'),None)
                b=next((r for r in rows if r['world']==world_index and r['seed']==seed and r['condition']==control),None)
                if a is not None and b is not None:
                    ca,cb=np.array(a['source_leaf_true_by_code']),np.array(b['source_leaf_true_by_code'])
                    ma,mb=ca.argmax(1),cb.argmax(1)
                    deterministic=bool(((ca>0).sum(1)==1).all() and ((cb>0).sum(1)==1).all())
                    differences.append(dict(world=world_index,seed=seed,source_leaf_code_map_equal=bool(np.array_equal(ca,cb)),
                        source_leaf_partition_equal_up_to_code_permutation=bool(deterministic and np.array_equal(ma[:,None]==ma[None,:],mb[:,None]==mb[None,:])),
                        **{key:a[key]-b[key] for key in metrics}))
                    if control=='blocked':
                        assert a['initial_digest']==b['initial_digest'] and a['config']==b['config']
                        assert a['source_sha256']==b['source_sha256'] and a['final_data_rng']==b['final_data_rng']
                        base=root/f'world_{world_index}'
                        active_checkpoint=torch.load(base/f'reuse_seed{seed}'/'final.pt',weights_only=False)
                        blocked_checkpoint=torch.load(base/f'blocked_seed{seed}'/'final.pt',weights_only=False)
                        delta={name:float((active_checkpoint['model'][name]-blocked_checkpoint['model'][name]).double().norm()) for name in active_checkpoint['model'] if name!='bodies'}
                        differences[-1]['actual_training_visual_parameter_difference_norms']=delta
                        differences[-1]['actual_training_all_visual_blocks_differ']=all(v>0 for v in delta.values())
                        differences[-1]['actual_training_body_parameter_difference_norm']=float((active_checkpoint['model']['bodies']-blocked_checkpoint['model']['bodies']).double().norm())
                        differences[-1]['matched_initial_config_source_rng']=True
        paired[control]=dict(pairs=len(differences),differences=differences,
            exact_leaf_code_map_matches=sum(d['source_leaf_code_map_equal'] for d in differences),
            leaf_partition_matches=sum(d['source_leaf_partition_equal_up_to_code_permutation'] for d in differences),
            medians={key:None if not differences else float(np.median([r[key] for r in differences])) for key in metrics})
    result=dict(posthoc=True,scope='Frozen source observations, exposed codes and local CNN logits only; no target calibration, learned probe, training or primary-gate changes',runs=len(rows),complete=len(rows)==27,conditions=grouped,paired=paired,rows=rows,
        collision_witness_rule='First existing complete three-leaf source in public ID order; first leaf position and first later row with identical full code vector/other true leaf values but a different public outcome. No image or world state is generated or intervened on.')
    (root/'posthoc_source_diagnostics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    lines=['# Posthoc source representation diagnostics','',result['scope']+'.','',
        'The leaf-only permutation is a diagnostic of retained primitive distinctions. It is not substituted for the single global permutation used by the primary compositionality test. NMI uses the geometric mean of value and code entropies.','',
        '| Condition | Completed | Median used leaf states | Best leaf-only accuracy | Primary global leaf accuracy | Leaf MI bits | NMI | Source root |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c,g in grouped.items():
        number=lambda key:'pending' if g[key] is None else f'{g[key]:.3f}'
        lines.append(f'| {c} | {g["runs"]}/9 | {number("median_active_leaf_states")} | {number("source_leaf_best_permutation_accuracy")} | {number("source_leaf_primary_global_mapping_accuracy")} | {number("source_leaf_mutual_information_bits")} | {number("source_leaf_normalized_mutual_information")} | {number("source_root_accuracy")} |')
    lines+=['','Paired differences below are transfer minus control, with source data and initialization paired; they are posthoc descriptive diagnostics.','',
        '| Control | Completed pairs | Median leaf accuracy difference | Median NMI difference | Median source root difference |',
        '|---|---:|---:|---:|---:|']
    for c,p in paired.items():
        number=lambda key:'pending' if p['medians'][key] is None else f'{p["medians"][key]:.3f}'
        lines.append(f'| {c} | {p["pairs"]}/9 | {number("source_leaf_best_permutation_accuracy")} | {number("source_leaf_normalized_mutual_information")} | {number("source_root_accuracy")} |')
    lines+=['',
        '| Renderer | Seed | Condition | Used leaf states | Best leaf-only accuracy | Primary global leaf accuracy | Leaf MI bits | NMI | Source root |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f'| {r["world"]} | {r["seed"]} | {r["condition"]} | {len(r["source_leaf_active_states"])}/7 | {r["source_leaf_best_permutation_accuracy"]:.3f} | {r["source_leaf_primary_global_mapping_accuracy"]:.3f} | {r["source_leaf_mutual_information_bits"]:.3f} | {r["source_leaf_normalized_mutual_information"]:.3f} | {r["source_root_accuracy"]:.3f} |')
    lines+=['','## Concrete information-loss witnesses','',
        'Each pair below consists of two already-observed source images with the same visible layout. Exactly one true primitive value differs; all exposed part and compound codes are identical, while the observed root outcomes differ. Any deterministic readout of that complete representation must give the same answer for both. This certificate is independent of code permutation, mutual information estimates, or readout capacity. No new world interventions or training pairs are constructed.','',
        '| Renderer | Seed | Condition | Public source | Rows | True leaf values | Public outcomes | Identical full code vector |',
        '|---|---:|---|---:|---|---|---|---|']
    for r in rows:
        w=r['collision_witness']
        if w is not None:lines.append(f'| {r["world"]} | {r["seed"]} | {r["condition"]} | {w["public_source_id"]} | {w["rows"]} | {w["true_leaf_values"]} | {w["public_root_outcomes"]} | {w["complete_exposed_node_codes"][0]} |')
    lines+=['','## Source quantizer concentration','',
        'For each frozen model and its seeded initialization, evaluate the same seven unique unlabeled source patches selected by raw pixels. No private factor labels are used for this calculation. The softmax is the temperature-one surrogate used in backward; its peak is not a calibrated probability that a primitive meaning is correct. Centered logit norms remove the irrelevant common offset.','',
        'Very concentrated softmax values are consistent with small straight-through surrogate gradients. These read-only statistics do not establish saturation as the sole cause of the failed training; no temperature or optimization intervention was run.','',
        '| Renderer | Seed | Condition | Initial peak median | Final peak median | Initial entropy median nats | Final entropy median nats | Initial centered norm median | Final centered norm median |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        a=r['unlabeled_quantizer']['initial'];b=r['unlabeled_quantizer']['final']
        lines.append(f'| {r["world"]} | {r["seed"]} | {r["condition"]} | {a["softmax_peak_probability"]["median"]:.6f} | {b["softmax_peak_probability"]["median"]:.9f} | {a["softmax_entropy_nats"]["median"]:.3g} | {b["softmax_entropy_nats"]["median"]:.3g} | {a["centered_logit_norm"]["median"]:.3f} | {b["centered_logit_norm"]["median"]:.3f} |')
    lines+=['','## Effect on the actual trained visual parameters','',
        'The transfer and gradient-blocked conditions share initialization, source data, configuration, warmup and batch schedule. Their final data RNG states are checked equal. Their intended training difference is the reuse-gradient path into the visual reader. The final frozen checkpoint differences below supplement the one-step gradient audit with evidence from the actual full training trajectories. Parameter differences do not establish compositional representations.','',
        '| Renderer | Seed | Conv1 weight delta | Conv1 bias delta | Conv2 weight delta | Conv2 bias delta | Output weight delta | Output bias delta |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for p in paired['blocked']['differences']:
        delta=p['actual_training_visual_parameter_difference_norms']
        values=' | '.join(f'{delta[name]:.6g}' for name in ('conv1.weight','conv1.bias','conv2.weight','conv2.bias','output.weight','output.bias'))
        lines.append(f'| {p["world"]} | {p["seed"]} | {values} |')
    lines+=['','## Before the final source fitting phase','',
        'The retained step-4,000 checkpoint is queried only on the same seven unlabeled source prototypes. No target evaluation, new calibration or checkpoint selection is performed. A prototype collision at step 4,000 shows that the final 250 ordinary updates were not the sole origin of missing primitive distinctions; it does not locate the earlier cause.','',
        '| Renderer | Seed | Condition | Initial used IDs | Step 4000 used IDs | Step 4250 used IDs | Source prototype IDs unchanged in final phase |',
        '|---|---:|---|---:|---:|---:|---|']
    for r in rows:
        q=r['unlabeled_quantizer']
        lines.append(f'| {r["world"]} | {r["seed"]} | {r["condition"]} | {len(set(q["initial"]["hard_states"]))}/7 | {len(set(q["pre_final"]["hard_states"]))}/7 | {len(set(q["final"]["hard_states"]))}/7 | {q["pre_final_final_hard_states_equal"]} |')
    (root/'posthoc_source_diagnostics.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'runs':len(rows),'rows':[{k:v for k,v in r.items() if k in ('world','condition','seed','source_leaf_active_states','source_leaf_best_permutation_accuracy','source_leaf_normalized_mutual_information','source_root_accuracy')} for r in rows]}))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('campaign',type=Path);args=parser.parse_args();diagnose(args.campaign)
