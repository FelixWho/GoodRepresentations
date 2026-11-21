"""Report only frozen campaign outputs; never choose checkpoints or protocols."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def average_metric(result,fragment):
    rows=[v['mean'] for k,v in result['primary']['metrics'].items()
          if fragment in k and not k.endswith('/denominator') and not k.endswith('/aligned_numerator')
          and (fragment!='/native/' or (len(k.split('/'))==3 and k.split('/')[1]=='native'
                                       and k.split('/')[2] in ('A','B','C1','C2','C','P','G')))]
    return float(np.mean(rows)) if rows else None


def comparison(nested,control,seed=9341):
    """Paired two-way bootstrap: seeds and shared held-out configuration families."""
    if len(nested)!=5 or len(control)!=5:return None
    if not all(r['primary'].get('coverage_complete',False) for r in nested+control):return None
    strata=('new_combinations','contexts','larger_count')
    functions=('A','B','P','C');kinds=('native','built')
    arrays=[]
    for ns,cs in zip(nested,control):
        by_stratum=[]
        for stratum in strata:
            parts=[]
            for name in functions:
                for kind in kinds:
                    base=f'{stratum}/consumed_interaction/{kind}/{name}'
                    nr=ns['primary']['family_records'];cr=cs['primary']['family_records']
                    parts.append([nr[base+'/numerator']['values'],nr[base+'/denominator']['values'],
                                  cr[base+'/numerator']['values'],cr[base+'/denominator']['values']])
            by_stratum.append(parts)
        arrays.append(by_stratum)
    data=np.asarray(arrays,dtype=float) # seed,stratum,test,quantity,family
    err=data.sum(-1)
    per_seed=(err[:,:,:,2]/err[:,:,:,3]-err[:,:,:,0]/err[:,:,:,1]).mean((1,2))
    point=float(per_seed.mean())
    rng=np.random.default_rng(seed);draws=[]
    for _ in range(2000):
        sampled_seeds=rng.integers(0,5,5)
        changes=[]
        for stratum in range(3):
            ids=rng.integers(0,data.shape[-1],data.shape[-1])
            sums=np.take(data[sampled_seeds,stratum],ids,axis=-1).sum(-1)
            changes.append((sums[:,:,2]/sums[:,:,3]-sums[:,:,0]/sums[:,:,1]).mean())
        draws.append(np.mean(changes))
    lower,upper=np.quantile(draws,[.025,.975])
    return {'mean_control_minus_nested':point,'paired95':[float(lower),float(upper)],
            'per_seed':per_seed.tolist(),'improvement_gate':bool(point>=.05 and lower>0),
            'bootstrap':'paired seeds and configuration families; identical stratum resamples across tests and methods',
            'nested_composition_passes':sum(r['primary']['composition_pass'] for r in nested),
            'control_composition_passes':sum(r['primary']['composition_pass'] for r in control)}


def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def check_identity(value,expected):
    for key,wanted in expected.items():
        if value.get(key)!=wanted:raise ValueError(f'{key} differs from frozen run identity')


def reconstruction_metric(record,key):
    rows=[v['mean'] for k,v in record.get('primary_native_diagnostics',{}).get('metrics',{}).items()
          if k.endswith('/'+key)]
    return float(np.mean(rows)) if rows else None


def direct_metric(record,primitive):
    rows=[]
    for k,v in record['primary']['metrics'].items():
        if '/direct_quantity/' in k:
            i=int(k.rsplit('/',1)[1])
            if (i<8)==primitive:rows.append(v['mean'])
    return float(np.mean(rows)) if rows else None


def median_defined(values):
    values=[v for v in values if v is not None]
    return float(np.median(values)) if values else None


def build_report(out):
    out=Path(out);manifest=json.loads((out/'manifest.json').read_text())
    manifest_hash=file_sha(out/'manifest.json')
    if (out/'manifest.sha256').read_text().strip()!=manifest_hash:raise ValueError('Manifest hash differs')
    rows=[];runs={};pending=[];trained=0;invalid=[]
    for family in manifest['families']:
        for condition in manifest['conditions']:
            records=[];completed=[]
            for seed in manifest['seeds']:
                folder=out/'runs'/family/condition/f'seed_{seed}'
                budget=(0 if condition=='random' else manifest['data'][family]['full_compute_steps']
                        if condition=='full_compute' else 50000)
                identity={'manifest_sha256':manifest_hash,'family':family,'condition':condition,'seed':seed,'step':budget}
                done=folder/'training_complete.json';final=folder/'final.pt'
                if not done.exists() or not final.exists():pending.append((family,condition,seed));continue
                try:
                    completion=json.loads(done.read_text());check_identity(completion,identity|{'budget':budget})
                    digest=file_sha(final)
                    if completion['final_sha256']!=digest:raise ValueError('Final checkpoint digest differs')
                except (ValueError,KeyError) as exc:
                    invalid.append({'run':[family,condition,seed],'error':str(exc)});continue
                trained+=1;completed.append(completion)
                path=folder/'evaluation.json'
                if not path.exists():pending.append((family,condition,seed));continue
                try:
                    r=json.loads(path.read_text());check_identity(r,identity|{'checkpoint_sha256':digest})
                    if r.get('evaluation_spec')!=manifest['evaluation_spec']:raise ValueError('Evaluation protocol differs')
                    if condition!='direct' and not r['primary']['coverage_complete']:raise ValueError('Required primary coverage incomplete')
                    if 'primary_native_diagnostics' not in r:raise ValueError('Primary reconstruction diagnostics missing')
                except (ValueError,KeyError) as exc:
                    invalid.append({'run':[family,condition,seed],'error':str(exc)});continue
                records.append(r)
                runs[(family,condition,seed)]=r
            rows.append({'family':family,'condition':condition,'evaluated':len(records),
                         'composition_passes':sum(r['primary']['composition_pass'] for r in records),
                         'primitive_nmse':(median_defined([direct_metric(r,True) for r in records])
                                           if condition=='direct' else _median(records,'/native/primitive_')),
                         'compound_nmse':(median_defined([direct_metric(r,False) for r in records])
                                          if condition=='direct' else _median(records,'/native/')),
                         'reconstruction_mse':median_defined([reconstruction_metric(r,'reconstruction') for r in records]),
                         'constant_reconstruction_mse':median_defined([reconstruction_metric(r,'constant_reconstruction') for r in records]),
                         'training_seconds_median':median_defined([r['training_seconds'] for r in completed]),
                         'local_interaction_error':_median(records,'/local_interaction/'),
                         'consumed_native_error':_median(records,'/consumed_interaction/native/'),
                         'consumed_built_error':_median(records,'/consumed_interaction/built/'),
                         'transfer_nmse':_median(records,'/transfer/')})
    comparisons={}
    for family in manifest['families']:
        nested=[runs[(family,'nested',s)] for s in manifest['seeds'] if (family,'nested',s) in runs]
        for control in ('full','full_compute'):
            controls=[runs[(family,control,s)] for s in manifest['seeds'] if (family,control,s) in runs]
            result=comparison(nested,controls)
            if result is not None:comparisons[family+'/'+control]=result
    expected=len(manifest['families'])*len(manifest['conditions'])*len(manifest['seeds'])
    summary={'expected_runs':expected,'trained':trained,'evaluated':len(runs),'pending':pending,'invalid':invalid,
             'complete':len(runs)==expected and trained==expected and not invalid,'rows':rows,'paired_comparisons':comparisons}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    text=['# Matryoshka composition experiment report','',
          f"Status: {'complete' if summary['complete'] else 'in progress'}. Run checkpoints {trained}/{expected}; evaluation {len(runs)}/{expected}. The inventory includes untrained random references.",'',
          'The encoder receives complete observations. Matryoshka prefixes, shared combining cells, five seeds, fixed training budgets, independent-source code combinations and actual-consumer tests follow the approved proposal. Ground-truth attributes are used only by the frozen evaluator.','',
          'A composition pass requires the complete full-width protocol. Secondary short-prefix and noise-shift curves assess native representations only. Lower reconstruction error or primitive recovery alone is not a composition pass.','',
          '| Family | Condition | Evaluated | Composition passes | Reconstruction / constant | Primitive NMSE | Compound NMSE | Consumed native error | Consumed recombined error | Transfer NMSE |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        if not row['evaluated']:continue
        values=[row[k] for k in ('primitive_nmse','compound_nmse','consumed_native_error','consumed_built_error','transfer_nmse')]
        formatted=['N/A' if v is None else f'{v:.4f}' for v in values]
        reconstruction=' / '.join('N/A' if row[k] is None else f'{row[k]:.4f}' for k in ('reconstruction_mse','constant_reconstruction_mse'))
        passes='N/A' if row['condition']=='direct' else f"{row['composition_passes']}/{row['evaluated']}"
        text.append(f"| {row['family']} | {row['condition']} | {row['evaluated']}/5 | {passes} | {reconstruction} | "+' | '.join(formatted)+' |')
    text+=['','Table entries are medians across available seeds of equally averaged metric means. The complete pass uses every preregistered gate and confidence bound, not these summaries. Direct embeddings have no native composition interface.','',
           '## Paired Matryoshka comparisons','']
    if not comparisons:text.append('Five paired seeds are not yet available; no aggregate benefit claim is made.')
    for key,value in comparisons.items():
        text.append(f"- {key}: mean error improvement {value['mean_control_minus_nested']:.4f}, paired 95% interval [{value['paired95'][0]:.4f}, {value['paired95'][1]:.4f}]; improvement criterion {'met' if value['improvement_gate'] else 'not met'}. Nested composition passes {value['nested_composition_passes']}/5; control {value['control_composition_passes']}/5.")
    text+=['','Equal-update and estimated-FLOP-matched comparisons are separate. A gain only at equal updates is not a compute-independent benefit. Positive findings apply only to the tested simulated observations, without causal identification or a guarantee for natural images.','',
           '## Training cost','',
           'Median recorded training seconds per completed run are listed below. Full-compute runs include their reused full-only training history; summing both columns would double-count that shared execution.','']
    for row in rows:
        if row['training_seconds_median'] is not None:
            text.append(f"- {row['family']} / {row['condition']}: {row['training_seconds_median']:.1f} seconds.")
    if invalid:text+=['',f"Invalid or incomplete output records: {len(invalid)}. See summary.json; they do not count as completed evidence."]
    text+=['',
           '## Reproducibility','',
           '- [Immutable manifest](manifest.json)','- [Independent audit admission](audit_acceptance.json)',
           '- [Timing profile](profile.json)','- [Machine-readable summary](summary.json)',
           '- Run directories contain final checkpoints, individual training logs, source-fitted probes, mapping search records, per-configuration errors, and evaluation coverage.']
    (out/'REPORT.md').write_text('\n'.join(text)+'\n')
    return summary


def _median(records,fragment):
    vals=[average_metric(r,fragment) for r in records]
    vals=[v for v in vals if v is not None]
    return float(np.median(vals)) if vals else None


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    result=build_report(parser.parse_args().out)
    print(json.dumps({k:result[k] for k in ('complete','trained','evaluated','expected_runs')}))
