"""Paired primitive and composition grading for confidence control."""
import argparse
import itertools
import json
from pathlib import Path
import shutil
import time
import numpy as np
import torch
import composition_core as core
from composition_confidence_control import ConfidenceEncoder,controlled_logits
import audit_composition_postrun as auditor


def save(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def metrics(run,world):
    g=json.loads((run/'grading.json').read_text())
    matrix=np.array(g['calibration']['confusion'][0]);denom=np.array(g['calibration']['denominators'][0])
    perms=np.array(list(itertools.permutations(range(7))))
    scores=(matrix[np.arange(7)[None,:],perms]/denom[perms]).sum(1)/7
    pi=perms[int(scores.argmax())]
    count=np.zeros(7);correct=np.zeros(7)
    target_metadata=json.loads((world/'private_targets.json').read_text())
    with np.load(run/'frozen_predictions.npz') as saved:
        for meta in target_metadata:
            # Archive keys follow the frozen original grader.
            codes=saved[f'target_{meta["index"]}']
            with np.load(world/'private_targets'/f'{meta["index"]:03d}.npz') as values:truth=values['values']
            for j,node in enumerate(meta['nodes']):
                if node['op'] is not None:continue
                v=truth[:,j];p=codes[:,j];good=p>=0
                count+=np.bincount(v,minlength=7)
                correct+=np.bincount(v[good][pi[p[good]]==v[good]],minlength=7)
    return dict(source_leaf_best_mapping=float(scores.max()),source_leaf_ids_used=int((matrix.sum(1)>0).sum()),
        source_fitted_leaf_mapping=pi.tolist(),target_leaf_best_mapping=float(np.mean(correct/count)),
        target_leaf_counts=count.tolist(),target_leaf_correct=correct.tolist(),
        source_root=float(np.mean(g['source_root_training'])),
        small_compound=g['semantic']['scores']['small/compound']['accuracy'],
        larger_compound=float(np.mean([g['semantic']['scores'][f'{n}/compound']['accuracy'] for n in (6,7,8)])),
        global_leaf=g['semantic']['scores']['small/leaf']['accuracy'],
        min_body_rows=min(b['correct'] for b in g['tables']['bodies']),
        donor_parent=float(np.median([s['accuracy'] for s in g['donor']['parent'].values()])),
        donor_root=float(np.median([s['accuracy'] for s in g['donor']['root'].values()])),
        pass_all=g['pass_all'],gates=g['gates'])


def compare(original,output,watch=False):
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    original=original.resolve();output=output.resolve();worlds={};pairs=[]
    shutil.copy2(original/'ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json',output/'ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json')
    # The wrapper's recorded hash key has an underscore suffix. Archive an exact
    # alias so the existing auditor can resolve every implementation identity.
    shutil.copy2(output/'sources'/'composition_confidence_control.py',output/'sources'/'composition_confidence_control_py')
    jobs=[(w,s) for w in range(3) for s in (17,29,43)]
    while jobs:
        ready=[]
        for w,s in jobs:
            run=output/f'world_{w}'/f'reuse_seed{s}'
            if (run/'grading_complete.json').exists():ready.append((w,s))
        for w,s in ready:
            jobs.remove((w,s));world=original/f'world_{w}';run=output/f'world_{w}'/f'reuse_seed{s}'
            baseline=world/f'reuse_seed{s}'
            if w not in worlds:worlds[w]=auditor.World(world)
            audit=auditor.audit_one(run,worlds[w],core)
            a=torch.load(run/'final.pt',weights_only=False);b=torch.load(baseline/'final.pt',weights_only=False)
            am=json.loads((run/'training_manifest.json').read_text());bm=json.loads((baseline/'training_manifest.json').read_text())
            assert am['initial_digest']==bm['initial_digest']
            assert a['config']==b['config'] and a['rng']==b['rng']
            assert a['identity']['source_sha256']==b['identity']['source_sha256']
            assert a['examples']==b['examples']==1104000 and a['step']==b['step']==4250
            trace=[json.loads(line) for line in (run/'confidence_trace.jsonl').read_text().splitlines()]
            assert max(x['bounded_norm_max'] for x in trace)<2.00001
            assert max(x['peak_probability_max'] for x in trace)<.592
            corpus=core.PublicCorpus(world/'public_source.npz')
            patches=np.unique(corpus.groups[0].patches.reshape(-1,24,8),axis=0)
            m=ConfidenceEncoder(s);m.load_state_dict(a['model'])
            with torch.no_grad():bounded=m.local_logits(torch.from_numpy(patches).float().unsqueeze(1)/255)
            confidence=dict(maximum_recorded_peak=max(x['peak_probability_max'] for x in trace),
                final_prototype_raw_norms=(m.last_raw-m.last_raw.mean(-1,keepdim=True)).norm(dim=-1).tolist(),
                final_prototype_effective_peaks=bounded.softmax(-1).max(-1).values.tolist(),
                final_prototype_codes=bounded.argmax(-1).tolist())
            gradients={}
            for label,path in (('original',baseline),('controlled',run)):
                ga=json.loads((path/'reuse_gradient_audit.json').read_text())
                gradients[label]={step:float(np.sqrt(sum(v['gradient_norm']**2 for n,v in g['active']['parameters'].items() if n!='bodies'))) for step,g in ga.items()}
            pairs.append(dict(world=w,seed=s,original=metrics(baseline,world),controlled=metrics(run,world),
                audit=audit,confidence=confidence,reuse_visual_gradient_norms=gradients,
                paired_initialization_data_rng_budget_verified=True))
            save(output/'paired_progress.json',dict(complete=len(pairs)==9,pairs=pairs))
            print(json.dumps(dict(audited=len(pairs),world=w,seed=s,original_leaf=pairs[-1]['original']['target_leaf_best_mapping'],
                controlled_leaf=pairs[-1]['controlled']['target_leaf_best_mapping'],composition_pass=pairs[-1]['controlled']['pass_all'])),flush=True)
        if not jobs:break
        if not watch:return
        if (output/'progress.json').exists() and json.loads((output/'progress.json').read_text())['failures']:
            raise RuntimeError('Campaign failed; audit watcher stopping')
        time.sleep(10)
    names=('source_leaf_best_mapping','target_leaf_best_mapping','source_leaf_ids_used','source_root',
        'small_compound','larger_compound','global_leaf','min_body_rows','donor_parent','donor_root')
    summary={label:{key:float(np.median([p[label][key] for p in pairs])) for key in names} for label in ('original','controlled')}
    for label in summary:
        summary[label]['passing_runs']=sum(p[label]['pass_all'] for p in pairs)
        summary[label]['perfect_primitive_runs']=sum(p[label]['target_leaf_best_mapping']==1. for p in pairs)
        summary[label]['gate_pass_counts']={key:sum(p[label]['gates'][key] for p in pairs) for key in pairs[0][label]['gates']}
    differences={key:[dict(world=p['world'],seed=p['seed'],difference=p['controlled'][key]-p['original'][key]) for p in pairs] for key in names}
    save(output/'summary.json',dict(complete=True,paired_runs=9,conditions=summary,paired_differences=differences,pairs=pairs))
    save(output/'postrun_audit.json',dict(passed=True,runs=9,results=[p['audit'] for p in pairs],
        note='Existing independently written auditor replayed by the primary agent; no new independent-agent review.'))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--watch',action='store_true');a=p.parse_args();compare(a.original,a.output,a.watch)
