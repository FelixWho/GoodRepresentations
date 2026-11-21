"""Audit and aggregate the fixed longer-training and structure conditions."""
import argparse
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from dataclasses import asdict
import numpy as np
import torch
import composition_core as core
import audit_composition_postrun as oldaudit
from audit_composition_budget import audit_one
from composition_remaining_diagnosis import build
from compare_composition_confidence import metrics
from composition_train import Config
from composition_rounding_repair import StableConfidenceEncoder


def save(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def run(original,parent,output,watch):
    original=original.resolve();parent=parent.resolve();output=output.resolve()
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    modes=('long','free','bijective');pending=[(m,w,s) for m in modes for w in range(3) for s in (17,29,43)]
    rows=[];worlds={};baselines={}
    for mode in modes:
        root=output/mode;root.mkdir(exist_ok=True)
        if not (root/'sources').exists():(root/'sources').symlink_to('../sources',target_is_directory=True)
        shutil.copy2(original/'ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json',root/'ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json')
    while pending:
        for mode,wi,seed in list(pending):
            directory=output/mode/f'world_{wi}'/f'reuse_seed{seed}'
            if not (directory/'grading_complete.json').exists():continue
            pending.remove((mode,wi,seed));world=original/f'world_{wi}'
            state=torch.load(directory/'final.pt',weights_only=False)
            identity=json.loads((directory/'diagnostic_identity.json').read_text())
            assert identity['mode']==mode and identity['config']==state['config']
            assert identity['amendment_sha256']==oldaudit.sha(output/'sources'/'composition_remaining_diagnosis.py')
            if wi not in worlds:worlds[wi]=oldaudit.World(world)
            api=SimpleNamespace(**vars(core));api.VisualEncoder=lambda s:StableConfidenceEncoder(s) if (directory/'rounding_repair_origin.json').exists() else build(world,s,mode)
            expected_config=asdict(Config(main_steps=6000 if mode=='long' else 3000))
            assert state['config']==expected_config
            verification=audit_one(directory,worlds[wi],api,expected_config)
            baseline_path=parent/f'world_{wi}'/f'reuse_seed{seed}'
            baseline_state=torch.load(baseline_path/'final.pt',weights_only=False)
            if mode=='long':
                origin=json.loads((directory/'continuation_origin.json').read_text())
                assert origin['parent_sha256']==oldaudit.sha(baseline_path/'pre_final.pt')
                initial=json.loads((directory/'training_manifest.json').read_text())['initial_digest']
                expected=json.loads((baseline_path/'training_manifest.json').read_text())['initial_digest']
                assert initial==expected and state['step']==7250
                parent_state=torch.load(baseline_path/'pre_final.pt',weights_only=False)
                assert state['trace'][:len(parent_state['trace'])]==parent_state['trace']
                assert state['audits']['0']==parent_state['audits']['0']
            else:
                assert state['step']==4250 and state['rng']==baseline_state['rng']
            key=(wi,seed)
            if key not in baselines:baselines[key]=metrics(baseline_path,world)
            score=metrics(directory,world)
            row=dict(mode=mode,world=wi,seed=seed,metrics=score,baseline=baselines[key],audit=verification)
            if mode=='bijective':assert score['source_leaf_best_mapping']==score['target_leaf_best_mapping']==1.
            rows.append(row);save(output/'audited_progress.json',dict(complete=len(rows)==27,rows=rows))
            print(json.dumps(dict(audited=len(rows),mode=mode,world=wi,seed=seed,primitive=score['target_leaf_best_mapping'],source=score['source_root'],compound=score['small_compound'],composition_pass=score['pass_all'])),flush=True)
        if not pending:break
        if not watch:return
        # Failed historical attempts remain recorded while their explicit
        # numerical repair resumes finish. Never silently drop a planned run.
        time.sleep(10)
    keys=('source_leaf_best_mapping','target_leaf_best_mapping','source_leaf_ids_used','source_root','small_compound','larger_compound','min_body_rows','donor_parent','donor_root')
    groups={}
    for mode in ('baseline',)+modes:
        selected=list(baselines.values()) if mode=='baseline' else [r['metrics'] for r in rows if r['mode']==mode]
        groups[mode]={key:float(np.median([r[key] for r in selected])) for key in keys}
        groups[mode].update(passing_runs=sum(r['pass_all'] for r in selected),perfect_primitive_runs=sum(r['target_leaf_best_mapping']==1. for r in selected),
            gates={key:sum(r['gates'][key] for r in selected) for key in selected[0]['gates']})
    # Both prototype conditions share initial weights, optimizer budget and data.
    for wi in range(3):
        for seed in (17,29,43):
            dirs=[output/m/f'world_{wi}'/f'reuse_seed{seed}' for m in ('free','bijective')]
            ms=[json.loads((d/'training_manifest.json').read_text()) for d in dirs]
            assert ms[0]['initial_digest']==ms[1]['initial_digest'] and ms[0]['config']==ms[1]['config']
            states=[torch.load(d/'final.pt',weights_only=False) for d in dirs]
            assert states[0]['rng']==states[1]['rng']
    save(output/'summary.json',dict(complete=True,runs=27,groups=groups,rows=rows,matched_structure_pairs_verified=9))
    print(json.dumps(groups),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--parent',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--watch',action='store_true')
    a=p.parse_args();run(a.original,a.parent,a.output,a.watch)
