"""Separate post-freeze private grader and explicitly isolated oracle diagnostic."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import numpy as np
import torch
from encoder_reuse_core import fit_probe, evaluate
from encoder_reuse_experiment import (sha,write_json,save_torch,config_for,verify_sources,ARMS,BASES)
from grade_image_dsreg_mvp import fit_grading_maps,predict_matched,scores,moments,grade_world


def verify_frozen(root):
    root=Path(root);verify_sources(root)
    frozen=json.loads((root/'main_frozen.json').read_text())
    assert frozen['main_models_and_predictions_complete']
    for name,expected in frozen['files'].items():assert sha(root/name)==expected,f'Frozen artifact changed: {name}'
    return frozen


def oracle_job(root,world,seed):
    torch.set_num_threads(1);root=Path(root);path=root/world;name=f'oracle_seed{seed}'
    if (path/f'{name}.json').exists():return
    assert (root/'main_frozen.json').exists()
    with np.load(path/'grading_only.npz') as factors,np.load(path/'observations.npz') as ds:
        cal=factors['calibration'];mu=cal.mean(0);std=np.sqrt(np.maximum(cal.var(0,ddof=1),1e-6))
        pooled=np.concatenate([ds[f'source_{j:02d}_train_outcomes'] for j in range(6)])
        ym,ys=float(pooled.mean()),float(pooled.std())
        src=[]
        for split in ('train','val'):
            src.append([(torch.tensor(((factors[f'source_{j:02d}_{split}']-mu)/std).astype(np.float32)),
                         (torch.tensor(ds[f'source_{j:02d}_{split}_outcomes'])-ym)/ys) for j in range(6)])
        keys=sorted(k for k in ds.files if k.startswith('target_') and k.endswith('_images'))
        target=[(torch.tensor(((factors[k.removesuffix('_images')]-mu)/std).astype(np.float32)),
                 (torch.tensor(ds[k.replace('_images','_outcomes')])-ym)/ys) for k in keys]
    model,fit=fit_probe(*src,80000+seed,config_for(root))
    result,pred=evaluate(model,target,((cal-mu)/std).astype(np.float32),70000+seed,controls=False,deletion=False)
    result.update(world=world,seed=seed,fit=fit,role='supplied-factor diagnostic only; not image method',
                  factors_supplied=True,encoder_used=False,main_frozen_sha256=sha(root/'main_frozen.json'))
    save_torch(path/f'{name}.pt',dict(model=model.state_dict(),fit=fit))
    np.savez_compressed(path/f'{name}_predictions.npz',**pred)
    write_json(path/f'{name}.json',result)
    print(f'{world}/{name} diagnostic complete',flush=True)


def grade_representations(path):
    path=Path(path);records=[]
    with np.load(path/'grading_only.npz') as f:
        world=grade_world(f)
        for seed in range(3):
            for arm in (*ARMS,'warm'):
                filename=path/f'{arm}_seed{seed}_codes.npz'
                with np.load(filename) as c:
                    row=dict(seed=seed,arm=arm,bases={},codes_sha256=sha(filename))
                    for basis in ('training',*BASES):
                        h=c['train_a_'+basis];z=f['train_a']
                        match,full=fit_grading_maps(h,z)
                        test=c['test_'+basis]
                        row['bases'][basis]=dict(matches=match,
                            matched=scores(predict_matched(test,match),f['test']),
                            full_linear=scores(np.column_stack((np.ones(len(test)),test))@full,f['test']),
                            moments=moments(test),
                            noisy_matched=scores(predict_matched(c['test_noisy_'+basis],match),f['test']))
                records.append(row)
    rank=json.loads((path/'dimension.json').read_text())
    return dict(world=world,dimension=rank,true_dimension=world['grading_only_true_dimension'],
                dimension_correct=rank['dimension']==world['grading_only_true_dimension'],records=records)


def category_records(result,specs,level,kind):
    return [r for r,(name,_) in zip(result['test'][str(level)],specs) if name==kind]


def mean_metric(rows,key='reuse',metric='normalized_mse'):
    return float(np.mean([r[key][metric] for r in rows])) if rows else None


def semantic_audit(result,specs,level,matches,coefficients,physical_basis_justified=False):
    inverse={m['coordinate']:m['factor'] for m in matches if m['coordinate'] is not None}
    slopes={m['coordinate']:m['slope'] for m in matches if m['coordinate'] is not None}
    rows=[]
    for r,(kind,coords) in zip(result['test'][str(level)],specs):
        p=r['program'];two=p['calls']==2;same=two and p['inner']==p['outer']
        k=p['outer'];other=1-k
        selected=[inverse.get(j) for j in p['coordinates']]
        correct=two and set(selected)==set(coords)
        names={}
        for j,c in enumerate(coefficients):
            names[str(j)]=('product_like' if abs(c[3])>=.9 and max(map(abs,c[:3]))<=.1 else
                'sum_like' if max(abs(c[3]),abs(c[0]))<=.1 and min(abs(c[1]),abs(c[2]))>=.6 else 'unnamed')
        row=dict(task=r['task'],kind=kind,same_body_twice=same,both_bodies=two and p['inner']!=p['outer'],
            physical_factor_set_correct=correct,selected_module_names=names,
            physical_basis_justified=physical_basis_justified,
            nmse=r['reuse']['normalized_mse'],
            noise_nmse=r.get('noisy_query',r['reuse'])['normalized_mse'])
        if correct and all(abs(slopes.get(j,0))>1e-12 for j in p['coordinates']):
            coefficient=(result['library']['output_scale']*p['root_sign']*np.prod(p['leaf_signs'])*
                         coefficients[p['inner']][3]*coefficients[p['outer']][3]/
                         np.prod([slopes[j] for j in p['coordinates']]))
            row['leading_physical_cubic_under_affine_grading_map']=float(coefficient)
            row['physical_cubic_sign_correct']=bool(physical_basis_justified and coefficient>0)
        else:row['physical_cubic_sign_correct']=False
        for j in range(2):
            if f'remove_{j}' in r:
                row[f'remove_{j}_increase']=r[f'remove_{j}']['normalized_mse']-row['nmse']
        if f'remove_{k}' in r:
            row.update(remove_repeated_body_increase=row[f'remove_{k}_increase'],
                       remove_other_change=abs(row[f'remove_{other}_increase']))
        rows.append(row)
    return rows


def gate_necessity(rows):
    cubic=[r for r in rows if r['kind']=='product_product']
    mixed={k:[r for r in rows if r['kind']==k] for k in ('sum_product','product_sum')}
    gate=dict(repeated_body_all=all(r['same_body_twice'] for r in cubic),
        repeated_body_removal_mean_increase=float(np.mean([r['remove_repeated_body_increase'] for r in cubic])),
        unused_body_removal_mean_change=float(np.mean([r['remove_other_change'] for r in cubic])))
    gate['cubic_passed']=gate['repeated_body_all'] and gate['repeated_body_removal_mean_increase']>=.2 and gate['unused_body_removal_mean_change']<=.01
    gate['mixed']={}
    for kind,rs in mixed.items():
        if not rs:continue
        means=[float(np.mean([r[f'remove_{j}_increase'] for r in rs])) for j in range(2)]
        gate['mixed'][kind]=dict(both_bodies_all=all(r['both_bodies'] for r in rs),removal_mean_increases=means,
                                 passed=all(r['both_bodies'] for r in rs) and min(means)>=.1)
    gate['passed']=gate['cubic_passed'] and all(v['passed'] for v in gate['mixed'].values())
    return gate


def shortcut_gate(results,specs):
    rows=[r for d in results for r in category_records(d,specs,128,'product_product')]
    keys=('constant','single_affine','single_spline','linear','one_call')
    means={k:mean_metric(rows,k) for k in keys}
    reused=mean_metric(rows)
    return dict(reuse_nmse=reused,baseline_nmse=means,best_baseline_nmse=min(means.values()),
                margin=min(means.values())-reused,passed=min(means.values())-reused>=.2)


def optimization_diagnostics(path):
    result=[]
    for arm in ARMS:
        for seed in range(3):
            data=json.loads((path/f'{arm}_seed{seed}_training.json').read_text())
            history={r['step']:r for r in data['history']}
            final=history[8000]['source_validation_nmse'];middle=history[4000]['source_validation_nmse']
            windows={}
            for name,selected in (('first',[r for r in data['gradient_records'] if r['step']<=1000]),
                                  ('last',[r for r in data['gradient_records'] if r['step']>7000])):
                ratios=[r['ratio'] for r in selected]
                windows[name]=dict(median_ratio=float(np.median(ratios)),min_ratio=min(ratios),max_ratio=max(ratios),
                    negligible_task_pressure=bool(np.median(ratios)<.01),task_dominance=bool(np.median(ratios)>100),
                    per_layer={layer:dict(
                        median_base_norm=float(np.median([r['layers'][layer]['base_norm'] for r in selected])),
                        median_task_norm=float(np.median([r['layers'][layer]['task_norm'] for r in selected])),
                        nonzero_task_gradient_fraction=float(np.mean([r['layers'][layer]['task_norm']>0 for r in selected])))
                        for layer in selected[0]['layers']})
            result.append(dict(arm=arm,seed=seed,final_source_validation_nmse=final,
                unresolved_source_fit=final>.10,relative_decline_4k_8k=(middle-final)/max(middle,1e-12),
                still_improving=(middle-final)/max(middle,1e-12)>.05,gradient_windows=windows,
                expected_task_gradient=arm!='image_only',elapsed_seconds=data['elapsed_seconds'],
                cpu_seconds=data['cpu_seconds'],estimated_accounted_flops=data['estimated_accounted_flops'],
                flop_estimate_scope=data['flop_estimate_scope']))
    return result


def grade(root):
    root=Path(root);verify_frozen(root)
    worlds={};all_per_run=[]
    for wi in range(3):
        w=f'world_{wi}';path=root/w
        specs=json.loads((path/'grading_only_programs.json').read_text())['target']
        perception=grade_representations(path)
        table={};loaded={}
        for arm in (*ARMS,'warm'):
            table[arm]={};loaded[arm]={}
            for basis in BASES:
                results=[json.loads((path/f'{arm}_seed{s}_{basis}_probe.json').read_text()) for s in range(3)]
                loaded[arm][basis]=results
                table[arm][basis]={str(level):{kind:dict(
                    per_seed_nmse=[mean_metric(category_records(d,specs,level,kind)) for d in results],
                    mean_nmse=float(np.mean([mean_metric(category_records(d,specs,level,kind)) for d in results])))
                    for kind in ('product_product','sum_sum','sum_product','product_sum') if any(k==kind for k,_ in specs)}
                    for level in (32,128)}
        factors=[r for r in perception['records'] if r['arm']=='reuse']
        factor_mean=float(np.mean([r['bases']['dsreg']['matched']['mean_r2'] for r in factors]))
        factor_worst=min(r['bases']['dsreg']['matched']['worst_r2'] for r in factors)
        factor_noise_drop=float(np.mean([r['bases']['dsreg']['matched']['mean_r2']-r['bases']['dsreg']['noisy_matched']['mean_r2'] for r in factors]))
        actual=[json.loads((path/f'reuse_seed{s}_actual.json').read_text()) for s in range(3)]
        shuffled=[json.loads((path/f'shuffled_seed{s}_actual.json').read_text()) for s in range(3)]
        semantic={};shortcuts={}
        for assay,basis,rs in (('common','dsreg',loaded['reuse']['dsreg']),('actual','training',actual)):
            sr=[]
            for s,d in enumerate(rs):
                factor=next(r for r in factors if r['seed']==s)['bases'][basis]
                matches=factor['matches']
                sr+=semantic_audit(d,specs,128,matches,d['library']['coefficients'],factor['matched']['worst_r2']>=.9)
            semantic[assay]=dict(records=sr,gates=gate_necessity(sr))
            shortcuts[assay]=shortcut_gate(rs,specs)
        actual_scores={str(level):dict(
            cubic_per_seed_nmse=[mean_metric(category_records(d,specs,level,'product_product')) for d in actual],
            cubic_mean_nmse=float(np.mean([mean_metric(category_records(d,specs,level,'product_product')) for d in actual])),
            scratch_mean_nmse=float(np.mean([mean_metric([r for r,(k,_) in zip(d['scratch'][str(level)],specs) if k=='product_product'],'scratch') for d in actual])))
            for level in (32,128)}
        oracle=[json.loads((path/f'oracle_seed{s}.json').read_text()) for s in range(3)]
        oracle_grading={str(level):dict(cubic_per_seed_nmse=[mean_metric(category_records(d,specs,level,'product_product')) for d in oracle],
            cubic_mean_nmse=float(np.mean([mean_metric(category_records(d,specs,level,'product_product')) for d in oracle]))) for level in (32,128)}
        oracle_val=[d['fit']['selected_source_validation_nmse'] for d in oracle]
        oracle_valid=all(v['cubic_mean_nmse']<=.01 for v in oracle_grading.values()) and np.mean(oracle_val)<=.01
        noise={}
        for assay,rs in (('common',loaded['reuse']['dsreg']),('actual',actual)):
            rows=[r for d in rs for r in category_records(d,specs,128,'product_product')]
            noise[assay]=dict(clean=mean_metric(rows),noisy=mean_metric(rows,'noisy_query'),
                              increase=mean_metric(rows,'noisy_query')-mean_metric(rows))
        cp=table['reuse']['dsreg']['128']['product_product']['per_seed_nmse']
        ap=actual_scores['128']['cubic_per_seed_nmse']
        per_run=[]
        for s in range(3):
            controls={a:table[a]['dsreg']['128']['product_product']['per_seed_nmse'][s] for a in ('image_only','independent','quadratic')}
            per_run.append(dict(seed=s,common_nmse=cp[s],actual_nmse=ap[s],
                common_accuracy_pass=cp[s]<=.05,actual_accuracy_pass=ap[s]<=.05,
                same_seed_both_accuracy=cp[s]<=.05 and ap[s]<=.05,
                beats_all_controls_direction=all(cp[s]<v for v in controls.values()),controls=controls))
            all_per_run.append(dict(world=w,**per_run[-1]))
        sh=float(np.mean([mean_metric(category_records(d,specs,128,'product_product')) for d in shuffled]))
        sh_semantic=[]
        for s,d in enumerate(shuffled):
            factor=next(r for r in perception['records'] if r['seed']==s and r['arm']=='shuffled')['bases']['training']
            sh_semantic+=semantic_audit(d,specs,128,factor['matches'],d['library']['coefficients'],factor['matched']['worst_r2']>=.9)
        sh_necessity=gate_necessity(sh_semantic)
        worlds[w]=dict(primary_table=table,perception=perception,
            factor_recovery=dict(mean_r2=factor_mean,worst_r2=factor_worst,passed=factor_mean>=.95 and factor_worst>=.9),
            semantics=semantic,shortcuts=shortcuts,actual=actual_scores,oracle=oracle_grading,
            oracle_source_validation_nmse=oracle_val,oracle_valid=bool(oracle_valid),per_run=per_run,
            shuffled_actual_cubic_nmse=sh,shuffled_actual_necessity=sh_necessity,
            shuffled_matches_clean=bool(sh_necessity['passed'] and semantic['actual']['gates']['passed'] and sh<=.05 and actual_scores['128']['cubic_mean_nmse']<=.05 and sh<=actual_scores['128']['cubic_mean_nmse']+.02),
            noise=noise,factor_noise_drop=factor_noise_drop,
            optimization=optimization_diagnostics(path),
            dimension_pipeline_pass=perception['dimension_correct'] and perception['dimension']['agreement_fraction']==1 and not perception['dimension']['boundary_selected'])
    macro={a:float(np.mean([v['primary_table'][a]['dsreg']['128']['product_product']['mean_nmse'] for v in worlds.values()])) for a in (*ARMS,'warm')}
    contrasts={}
    for a in ('image_only','independent','quadratic'):
        directions=[];seedcounts=[]
        for v in worlds.values():
            treatment=v['primary_table']['reuse']['dsreg']['128']['product_product']
            control=v['primary_table'][a]['dsreg']['128']['product_product']
            directions.append(treatment['mean_nmse']<control['mean_nmse'])
            seedcounts.append(sum(t<c for t,c in zip(treatment['per_seed_nmse'],control['per_seed_nmse'])))
        contrasts[a]=dict(control_nmse=macro[a],treatment_nmse=macro['reuse'],absolute_reduction=macro[a]-macro['reuse'],
            relative_reduction=(macro[a]-macro['reuse'])/max(macro[a],1e-12),per_dataset_direction=directions,
            per_dataset_positive_seeds=seedcounts,
            passed=macro[a]-macro['reuse']>=.02 and macro['reuse']<=.8*macro[a] and all(directions) and min(seedcounts)>=2)
    gates=dict(encoder_contrasts=all(c['passed'] for c in contrasts.values()),
        encoder_accuracy=macro['reuse']<=.05,improves_warmup=macro['reuse']<macro['warm'],
        physical_variables=all(v['factor_recovery']['passed'] for v in worlds.values()),
        dimension_discovery=all(v['dimension_pipeline_pass'] for v in worlds.values()),
        actual_library_accuracy=float(np.mean([v['actual']['128']['cubic_mean_nmse'] for v in worlds.values()]))<=.05,
        same_run_conjunction=all(sum(r['same_seed_both_accuracy'] and r['beats_all_controls_direction'] for r in v['per_run'])>=2 for v in worlds.values()),
        necessity=all(v['semantics'][a]['gates']['passed'] for v in worlds.values() for a in ('common','actual')),
        shortcut_margin=all(v['shortcuts'][a]['passed'] for v in worlds.values() for a in ('common','actual')),
        small_noise_robustness=all(v['factor_noise_drop']<=.01 and all(n['increase']<=.01 for n in v['noise'].values()) for v in worlds.values()),
        positive_probe_valid=all(v['oracle_valid'] for v in worlds.values()))
    report=dict(purpose='Post-freeze private grading; no metric selects main weights/budgets',worlds=worlds,
                macro_primary_nmse=macro,contrasts=contrasts,gates=gates,
                full_positive=all(gates.values()),per_run=all_per_run,
                main_frozen_sha256=sha(root/'main_frozen.json'),grader_sha256=sha(__file__))
    write_json(root/'grading.json',report)
    verify_frozen(root)
    print(json.dumps(dict(macro_primary_nmse=macro,gates=gates,full_positive=report['full_positive']),indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=('oracle','grade'),required=True)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args();torch.set_num_threads(1)
    verify_frozen(args.output)
    if args.phase=='oracle':
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            jobs=[pool.submit(oracle_job,args.output,f'world_{w}',s) for w in range(3) for s in range(3)]
            for j in as_completed(jobs):j.result()
        verify_frozen(args.output)
    else:grade(args.output)


if __name__=='__main__':main()
