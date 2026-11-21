"""Audit-gated, resumable 27-run campaign and fixed-protocol report."""
from __future__ import annotations
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from composition_train import APPROVED_HASH,file_digest,save_json

HERE=Path(__file__).resolve().parent
CODE=('composition_world.py','composition_core.py','composition_train.py','composition_grade.py','composition_experiment.py')
CONDITIONS=('reuse','ordinary','blocked')

def jobs(root):
    return [dict(world=i,renderer_seed=911+i,seed=seed,condition=condition,
                 run=str(Path(root)/f'world_{i}'/f'{condition}_seed{seed}'))
            for condition in CONDITIONS for i in range(3) for seed in (17,29,43)]

def median(values):return float(np.median([x for x in values if x is not None])) if any(x is not None for x in values) else None

def report(root):
    root=Path(root);records=[]
    for job in jobs(root):
        r=json.loads((Path(job['run'])/'grading.json').read_text())
        train=json.loads((Path(job['run'])/'training_complete.json').read_text())
        records.append(dict(job=job,result=r,training=train))
    summary={}
    for condition in CONDITIONS:
        rows=[r for r in records if r['job']['condition']==condition]
        def semantic(key):return median([r['result']['semantic']['scores'][key]['accuracy'] for r in rows])
        passes=[r['result']['pass_all'] for r in rows]
        by_renderer=[sum(r['result']['pass_all'] for r in rows if r['job']['world']==i) for i in range(3)]
        summary[condition]=dict(passing_runs=sum(passes),total=9,by_renderer=by_renderer,
            robust_positive=sum(passes)>=8 and min(by_renderer)>=2,
            source_root_accuracy=median([np.mean(r['result']['source_root_training']) for r in rows]),
            small_compound=semantic('small/compound'),large_compound=median([semantic(f'{n}/compound') for n in (6,7,8)]),
            root8=semantic('8/root_outcome'),leaf=semantic('small/leaf'),
            minimum_body_rows=median([min(b['correct'] for b in r['result']['tables']['bodies']) for r in rows]),
            donor_parent=median([median([s['accuracy'] for s in r['result']['donor']['parent'].values()]) for r in rows]),
            donor_root=median([median([s['accuracy'] for s in r['result']['donor']['root'].values()]) for r in rows]),
            observed_active_reuse_updates=sum(r['result']['actual_reuse_visual_update_observed'] for r in rows),
            elapsed_worker_seconds=sum(r['training']['elapsed_seconds'] for r in rows))
    paired={}
    for control in ('ordinary','blocked'):
        differences=[]
        for i in range(3):
            for seed in (17,29,43):
                a=next(r['result'] for r in records if r['job']['world']==i and r['job']['seed']==seed and r['job']['condition']=='reuse')
                b=next(r['result'] for r in records if r['job']['world']==i and r['job']['seed']==seed and r['job']['condition']==control)
                comp=lambda r:np.mean([r['semantic']['scores'][f'{s}/compound']['accuracy'] for s in ('small','6','7','8')])
                donor=lambda r:np.mean([v['accuracy'] for v in r['donor']['parent'].values()])
                differences.append(dict(world=i,seed=seed,compound=float(comp(a)-comp(b)),donor=float(donor(a)-donor(b))))
        paired[control]=dict(pairs=differences,median_compound=median([d['compound'] for d in differences]),
                             median_donor=median([d['donor'] for d in differences]))
    benefit=(summary['reuse']['robust_positive'] and all(r['result']['actual_reuse_visual_update_observed'] for r in records if r['job']['condition']=='reuse' and r['result']['pass_all'])
        and all(summary['reuse']['passing_runs']>summary[c]['passing_runs'] and paired[c]['median_compound']>0 and paired[c]['median_donor']>0 for c in paired))
    result=dict(proposal_sha256=APPROVED_HASH,conditions=summary,paired=paired,incremental_objective_benefit=benefit,
        structural_positive=summary['reuse']['robust_positive'],all_run_gates=[dict(**r['job'],pass_all=r['result']['pass_all'],gates=r['result']['gates']) for r in records])
    result['any_condition_structural_positive']=any(s['robust_positive'] for s in summary.values())
    save_json(root/'summary.json',result)
    def pct(x):return 'uncovered' if x is None else f'{100*x:.1f}%'
    lines=['# Encoder composition experiment results','',
        'This is the approved structured visual-algebra experiment: full images, pixel-derived parsing, hard seven-state ports, and learned shared operation tables. No part values, true trees, or target labels enter training.','',
        '| Training | Passing runs | Source root | Unseen compounds 3–5 leaves | Compounds 6–8 leaves | Root outcome 8 leaves | Minimum correct body rows | Donor parent | Donor propagated root |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    names={'reuse':'Transfer loss','ordinary':'Ordinary root prediction','blocked':'Transfer gradient blocked to visual reader'}
    for c in CONDITIONS:
        s=summary[c];lines.append(f'| {names[c]} | {s["passing_runs"]}/9 | {pct(s["source_root_accuracy"])} | {pct(s["small_compound"])} | {pct(s["large_compound"])} | {pct(s["root8"])} | {s["minimum_body_rows"]:.0f}/49 | {pct(s["donor_parent"])} | {pct(s["donor_root"])} |')
    lines+=['','Values are medians across nine runs (three renderers × three initializations), with larger-size scores summarized across six, seven, and eight leaves. Full per-stratum counts, all gates, donor cases, and every run are saved; medians do not replace the individual pass criteria.','']
    if summary['reuse']['robust_positive']:
        lines+=['The transfer condition meets the prespecified robust structural criterion for reusable compound states inside the encoder.']
    else:
        lines+=['The transfer condition does not meet the prespecified robust structural criterion; this condition does not establish learned reusable compound representations.']
    positive_controls=[names[c] for c in ('ordinary','blocked') if summary[c]['robust_positive']]
    if positive_controls:lines+=['Other conditions meeting the robust structural criterion: '+', '.join(positive_controls)+'. This establishes structure under those training conditions independently of the transfer condition.']
    if benefit:lines+=['The paired controls also meet the prespecified evidence rule for an incremental benefit from the transfer objective.']
    else:lines+=['The prespecified evidence rule for an incremental benefit from the transfer objective is not met.']
    lines+=['','Lower prediction accuracy than a control is permitted by this protocol, but it cannot replace correct compound-state semantics, unseen nesting, frozen state transfer, and operation necessity. If source outcome fitting is poor, the result diagnoses a failure to learn the source algebra at this budget rather than an isolated failure of transfer.','',
        f'Active reuse-only visual updates were observed in {summary["reuse"]["observed_active_reuse_updates"]}/9 transfer runs at the audited training checkpoints. The blocked probes must have no visual gradients or updates. Detailed layer gradients and fresh-Adam parameter changes are in each run’s `reuse_gradient_audit.json`.','',
        'All runs use 1,000 warmup updates, 3,000 main updates, and 250 final all-source updates. Weights and parser are frozen for target grading. Temporary rule fitting uses source layouts only. Ordinary prediction has the same image/outcome batches and outer update counts; the transfer methods incur additional inner optimization, so this is not compute-matched superiority.','',
        'The grammar, two-body budget, finite-state cardinality, local perception, and value-erasing renderer are supplied priors. The result concerns this controlled visual algebra and does not establish arbitrary wiring discovery or a general JEPA objective.','',
        '[Machine-readable summary](summary.json) · [Campaign manifest](manifest.json) · [Independent implementation audit](ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.md) · [Approved proposal](ENCODER_COMPOSITION_PROPOSAL.md)']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    os.environ.setdefault('MPLCONFIGDIR',str(root/'plot_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    labels=['Transfer','Ordinary','Blocked'];colors=['#2864ad','#d28b29','#6c7c78']
    for ax,key,title in zip(axes,('small_compound','donor_root'),('Existing compound meaning','Transferred state at root')):
        for j,c in enumerate(CONDITIONS):
            vals=[]
            for r in records:
                if r['job']['condition']!=c:continue
                vals.append(r['result']['semantic']['scores']['small/compound']['accuracy'] if key=='small_compound' else median([v['accuracy'] for v in r['result']['donor']['root'].values()]))
            ax.scatter(np.full(len(vals),j)+np.linspace(-.12,.12,len(vals)),vals,color=colors[j],alpha=.8)
            ax.plot([j-.22,j+.22],[median(vals)]*2,color=colors[j],lw=3)
        ax.axhline(.9 if key=='small_compound' else .8,color='#999999',ls='--',lw=1)
        ax.set(xticks=range(3),xticklabels=labels,ylim=(0,1.03),title=title,ylabel='Class-balanced accuracy')
    fig.tight_layout();fig.savefig(root/'summary.png',dpi=170);plt.close(fig)
    return result

def campaign(root,workers):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    proposal=HERE/'ENCODER_COMPOSITION_PROPOSAL.md'
    if file_digest(proposal)!=APPROVED_HASH:raise ValueError('Approved proposal changed')
    audit_path=HERE/'ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json'
    audit=json.loads(audit_path.read_text())
    code_hashes={name:file_digest(HERE/name) for name in CODE}
    if not audit['accepted'] or any(audit['files'].get(name)!=sha for name,sha in code_hashes.items()):
        raise ValueError('Missing acceptance for current implementation')
    for i in range(3):
        world=root/f'world_{i}'
        world_meta=json.loads((world/'data_complete.json').read_text())
        if world_meta['proposal_sha256']!=APPROVED_HASH or world_meta['generator_sha256']!=code_hashes['composition_world.py']:
            raise ValueError('World identity does not match accepted generator')
        for name,sha in world_meta['files'].items():
            if file_digest(world/name)!=sha:raise ValueError(f'World file changed: {name}')
        ref=json.loads((world/'references'/'reference_complete.json').read_text())
        identity=dict(grader_sha256=code_hashes['composition_grade.py'],core_sha256=code_hashes['composition_core.py'],
                      world_sha256=file_digest(world/'data_complete.json'),proposal_sha256=APPROVED_HASH)
        if not ref['pass_all'] or ref['identity']!=identity:raise ValueError('Reference assay did not pass on current artifacts')
    manifest=dict(proposal_sha256=APPROVED_HASH,implementation=code_hashes,audit_sha256=file_digest(audit_path),
        patterns_sha256=file_digest(HERE/'composition_patterns.json'),jobs=jobs(root),workers=workers,
        source_version='approved-v3',worlds=[json.loads((root/f'world_{i}'/'data_complete.json').read_text()) for i in range(3)])
    if (root/'manifest.json').exists():
        old=json.loads((root/'manifest.json').read_text())
        if old!=manifest:raise ValueError('Campaign identity changed; do not mix versions')
    else:save_json(root/'manifest.json',manifest)
    (root/'sources').mkdir(exist_ok=True)
    for name in CODE+('composition_patterns.json','test_composition_audit_independent.py'):
        shutil.copy2(HERE/name,root/'sources'/name)
    for name in ('ENCODER_COMPOSITION_PROPOSAL.md','ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.md',
                 'ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json','ENCODER_COMPOSITION_IMPLEMENTATION_NOTES.md'):
        shutil.copy2(HERE/name,root/name)
    environment=os.environ.copy();environment.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    states={str(j['run']):dict(**j,status='queued') for j in jobs(root)};start=time.monotonic()
    def one(job):
        out=Path(job['run']);out.mkdir(parents=True,exist_ok=True)
        states[str(out)]['status']='training'
        with open(out/'worker.log','a') as stream:
            command=[sys.executable,str(root/'sources'/'composition_train.py'),'--world',str(root/f'world_{job["world"]}'),
                     '--output',str(out),'--seed',str(job['seed']),'--condition',job['condition']]
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=environment,check=True)
            states[str(out)]['status']='grading'
            subprocess.run([sys.executable,str(root/'sources'/'composition_grade.py'),'--world',str(root/f'world_{job["world"]}'),'--run',str(out)],
                           stdout=stream,stderr=subprocess.STDOUT,env=environment,check=True)
        states[str(out)]['status']='complete';return job
    failures=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(one,j):j for j in jobs(root)}
        while futures:
            done,_=concurrent.futures.wait(futures,timeout=15,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                job=futures.pop(future)
                try:future.result();print(json.dumps(dict(completed=job)),flush=True)
                except Exception as exc:
                    states[job['run']]['status']='failed';failures.append(dict(job=job,error=str(exc)))
                    print(json.dumps(failures[-1]),flush=True)
            save_json(root/'campaign_progress.json',dict(elapsed_seconds=time.monotonic()-start,
                complete=sum(v['status']=='complete' for v in states.values()),total=27,failures=failures,jobs=list(states.values())))
    if failures:raise RuntimeError(f'Campaign has {len(failures)} failed jobs; inspect worker logs')
    summary=report(root)
    save_json(root/'completion.json',dict(complete=True,runs=27,elapsed_seconds=time.monotonic()-start,
        structural_positive=summary['structural_positive'],incremental_objective_benefit=summary['incremental_objective_benefit']))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--report-only',action='store_true')
    a=p.parse_args()
    if a.report_only:report(a.root)
    else:campaign(a.root,a.workers)
