"""Audit all prespecified replicates and report seed-level paired uncertainty."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.common import save,sha,interval
from report import aggregate,csv_save,line


def read(path): return json.loads(path.read_text())


def load_phase(root,phase,seeds,expected):
    result=[];core_hashes=[]
    for s in seeds:
        folder=root/phase/f's{s}'; manifest=read(folder/'manifest.json'); summary=read(folder/'summary.json')
        assert summary['complete'] and summary['seed']==s and len(summary['runs'])==expected
        for name,fingerprint in manifest['source_hashes'].items():
            assert sha(folder/'source_snapshot'/name)==fingerprint
        core='Accessibility/scripts/nonlinear_pilot.py' if phase=='A' else 'Accessibility/src/anchor_selection.py'
        core_hashes.append(manifest['source_hashes'][core])
        for item in summary['runs']:
            run=folder/item['run']; assert sha(run/'complete.json')==item['sha256']
            r=read(run/'complete.json'); assert r['seed']==s
            if phase=='A':
                fit='encoder.pt' if (run/'encoder.pt').exists() else 'observation_fit.npz'
                assert sha(run/fit)==r['representation_sha256']
                assert sha(run/'unlabeled_axes.npz')==r['unlabeled_axes_sha256']
            else:
                assert sha(run/'axes.npz')==r['axes_sha256']
                assert r['diagnostics']['automatic']['selection_score'].startswith('minimum paired diagonal-signature separation')
                if phase=='B':assert sha(root/r['source_checkpoint'])==r['representation_sha256']
            result.append(r)
        if phase=='A':assert sha(folder/'jepa_removed/encoder.pt')==summary['removed_checkpoint_sha256']
    assert len(set(core_hashes))==1, f'Mixed experimental implementations in {phase}'
    return result


def paired(values,comparison,family=False,**meta):
    a=np.array(values); stats=interval(a)
    stats['independent_seeds']=stats.pop('n')
    half=float(t.ppf(1-.05/(2*4),len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))) if len(a)>1 else 0.
    result=dict(comparison=comparison,**meta,**stats,wins=int(np.sum(a<0)))
    if family:result['family_ci98_75']=[float(a.mean()-half),float(a.mean()+half)]
    return result


def risk(r,recovery,readout='one_term',n=48):
    return float(np.mean([v['excess_mse'] for v in r['rows'] if v['recovery']==recovery and v['readout']==readout and v['n']==n]))


def dense_audit(runs):
    absolute=relative=0.
    for r in runs:
        base={(v['n'],v['rep']):v for v in r['rows'] if v['recovery']=='none' and v['readout']=='dense_ridge'}
        for v in r['rows']:
            if v['readout']!='dense_ridge':continue
            b=base[v['n'],v['rep']]; diff=abs(v['excess_mse']-b['excess_mse'])
            absolute=max(absolute,diff);relative=max(relative,diff/max(1.,abs(b['excess_mse'])))
            assert v['lambda_']==b['lambda_']
            assert np.isclose(v['excess_mse'],b['excess_mse'],rtol=1e-9,atol=1e-8)
    return dict(max_absolute=absolute,max_scaled=relative,rtol=1e-9,atol=1e-8)


def main(root):
    cfg=read(next((root/'A').glob('*/manifest.json')))['config']; seeds=cfg['seeds']
    structural_cfg=read(root/'C'/f's{seeds[0]}'/'manifest.json')['config']
    assert cfg['seeds']==structural_cfg['seeds']
    cfg['structural']=structural_cfg['structural']
    a=load_phase(root,'A',seeds,4);b=load_phase(root,'B',seeds,12);c=load_phase(root,'C',seeds,8)
    by={(r['method'],r['seed']):r for r in a}
    for s in seeds:
        rows=[by[m,s] for m in cfg['objectives']+cfg['observation_methods']]
        assert len({r['fit']['pool_observations_sha256'] for r in rows})==1
        assert len({tuple(r['downstream_fingerprints']) for r in rows})==1
        for condition in cfg['anchors']['conditions']:
            bs=[r for r in b if r['seed']==s and r['condition']==condition]
            assert len({tuple(r['data_hashes']) for r in bs})==1
            # Positive noiseless amplitudes must leave the recovered basis/risk invariant.
            one=next(r for r in bs if r['strength']==1 and r['noise']==0)
            quarter=next(r for r in bs if r['strength']==.25 and r['noise']==0)
            for k in one['metrics']:
                assert np.isclose(one['metrics'][k]['pair_product_mse'],quarter['metrics'][k]['pair_product_mse'],atol=1e-8,rtol=1e-8)
            if condition=='available':
                assert one['downstream_fingerprints']==by['jepa',s]['downstream_fingerprints']
        for n in cfg['structural']['budgets']:
            rows=[r for r in c if r['seed']==s and r['n']==n]
            assert len({tuple(r['code_hashes']) for r in rows})==1
    axes=[];probes=[];quality=[];primary=[];recovery_effect=[]
    for r in a:
        meta=dict(method=r['method'],seed=r['seed'])
        axes.extend(dict(**meta,recovery=k,axis_mse=v['axis_mse'],pair_product_mse=v['pair_product_mse']) for k,v in r['metrics'].items())
        probes.extend(dict(**meta,**v) for v in r['rows'])
        views=r['quality_after_whitening']['views']
        quality.append(dict(**meta,orthogonal_premise_mse=r['orthogonal_premise_mse'],
             covariance_rmse=max(v['covariance_rmse'] for v in views),gaussian_cf=max(v['gaussian_cf_unbiased'] for v in views),
             fit_seconds=r['fit']['seconds'],late_validation_change=(r['fit']['history'][-1]['validation']-r['fit']['history'][-2]['validation']) if 'history' in r['fit'] else None))
    comparisons=[('jepa_vs_ica','ica_gaussianized','residual_joint'),('recovery_vs_none','jepa','none'),
                 ('paired_vs_shuffled','shuffled_jepa','residual_joint'),('jepa_vs_deep_cca','deep_cca','residual_joint')]
    for name,method,recovery in comparisons:
        for endpoint in ['one_term_excess_mse','pair_product_mse']:
            values=[]
            for s in seeds:
                x,y=by['jepa',s],by[method,s]
                values.append(risk(x,'residual_joint')-risk(y,recovery) if endpoint=='one_term_excess_mse'
                              else x['metrics']['residual_joint']['pair_product_mse']-y['metrics'][recovery]['pair_product_mse'])
            primary.append(paired(values,name,family=endpoint=='one_term_excess_mse',endpoint=endpoint))
    for method in cfg['objectives']+cfg['observation_methods']:
        for readout in ['one_term','s_term','dense_ridge','rank_two_bilinear']:
            for n in cfg['probes']['budgets']:
                values=[risk(by[method,s],'residual_joint',readout,n)-risk(by[method,s],'none',readout,n) for s in seeds]
                recovery_effect.append(paired(values,method,readout=readout,n=n))
    ba=[];bp=[];selection=[];anchorpaired=[]
    for r in b:
        meta={k:r[k] for k in ['condition','strength','noise','seed']}
        ba.extend(dict(**meta,recovery=k,axis_mse=v['axis_mse'],pair_product_mse=v['pair_product_mse']) for k,v in r['metrics'].items())
        bp.extend(dict(**meta,**v) for v in r['rows'])
        info=r['diagnostics']['automatic']
        selection.append(dict(**meta,selected=info['selected'],selected_kind=info['selected_kind'],
            engineered_coordinate_selected=int(r['condition']=='available' and info['selected']==4),
            diagnostic_relative_offdiag=info['diagnostic_relative_offdiag'],orthogonal_premise_mse=r['orthogonal_premise_mse']))
    for condition in cfg['anchors']['conditions']:
        clean={r['seed']:r for r in b if r['condition']==condition and r['strength']==1 and r['noise']==0}
        for control in ['none','random_residual']+(['designated'] if condition=='available' else []):
            anchorpaired.append(paired([risk(clean[s],'automatic')-risk(clean[s],control) for s in seeds],
                                       'automatic_vs_'+control,condition=condition))
    ca=[];diagnostics=[];structural_paired=[]
    for r in c:
        meta={k:r[k] for k in ['layout','signal','n','seed']}
        ca.extend(dict(**meta,recovery=k,axis_mse=v['axis_mse'],pair_product_mse=v['pair_product_mse']) for k,v in r['metrics'].items())
        for method in ['dsreg','dsreg_extended']:
            di=r['diagnostics'][method]
            diagnostics.append(dict(**meta,method=method,train_l1=di['criterion_after'],before_l1=di['criterion_before'],heldout_l1=di['heldout_l1'],
                seconds=di['elapsed_seconds'],relative_jacobian_error=r['analytic_diagnostics']['relative_jacobian_error'],
                exact_l1=r['analytic_diagnostics']['exact_l1'][method],oracle_exact_l1=r['analytic_diagnostics']['exact_l1']['oracle_rotation']))
    for layout in cfg['structural']['layouts']:
        for signal in cfg['structural']['signals']:
            for n in cfg['structural']['budgets']:
                group={r['seed']:r for r in c if r['layout']==layout and r['signal']==signal and r['n']==n}
                for method in ['automatic','random_raw','random_residual']:
                    values=[group[s]['metrics'][method]['pair_product_mse']-group[s]['metrics']['dsreg_extended']['pair_product_mse'] for s in seeds]
                    structural_paired.append(paired(values,method+'_vs_dsreg_extended',layout=layout,signal=signal,n=n))
    tables=dict(A_axes=aggregate(axes,['method','recovery'],['axis_mse','pair_product_mse'],'seed'),
                A_probes=aggregate(probes,['method','recovery','readout','n'],['excess_mse'],'seed'),
                A_quality=aggregate(quality,['method'],['orthogonal_premise_mse','covariance_rmse','gaussian_cf','fit_seconds','late_validation_change'],'seed'),
                primary=primary,recovery_effect=recovery_effect,
                B_axes=aggregate(ba,['condition','strength','noise','recovery'],['axis_mse','pair_product_mse'],'seed'),
                B_probes=aggregate(bp,['condition','recovery','readout','n'],['excess_mse'],'seed'),
                B_selection=aggregate(selection,['condition','strength','noise'],['engineered_coordinate_selected','diagnostic_relative_offdiag','orthogonal_premise_mse'],'seed'),
                B_paired=anchorpaired,
                C_axes=aggregate(ca,['layout','signal','n','recovery'],['axis_mse','pair_product_mse'],'seed'),
                C_paired=structural_paired,
                C_diagnostics=aggregate(diagnostics,['layout','signal','n','method'],['train_l1','before_l1','heldout_l1','seconds','relative_jacobian_error','exact_l1','oracle_exact_l1'],'seed'))
    out=root/'report';out.mkdir(exist_ok=True)
    for k,rows in tables.items():csv_save(out/(k+'.csv'),rows)
    save(out/'tables.json',tables)
    save(out/'per_seed.json',dict(A_axes=axes,A_probes=probes,A_quality=quality,B_axes=ba,B_probes=bp,B_selection=selection,C_axes=ca,C_diagnostics=diagnostics))
    save(out/'audit.json',dict(runs=dict(A=len(a),B=len(b),C=len(c)),seeds=seeds,source_and_result_hashes_verified=True,
             paired_samples_verified=True,dense_invariance=dense_audit(a+b),report_sha256=sha(__file__),
             inference='Tasks averaged within independent seeds; primary family of four comparisons; other CIs pointwise'))
    fig,axs=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    for ax,readout in zip(axs,['one_term','s_term','dense_ridge']):
        for i,(method,recovery,label) in enumerate([('jepa','none','JEPA unrecovered'),('jepa','residual_joint','JEPA recovered'),
                ('ica_gaussianized','residual_joint','ICA recovered'),('deep_cca','residual_joint','Deep CCA recovered'),('shuffled_jepa','residual_joint','Shuffled JEPA recovered')]):
            rows=[r for r in tables['A_probes'] if r['method']==method and r['recovery']==recovery and r['readout']==readout]
            line(ax,rows,label,color=f'C{i}')
        ax.set_title(readout.replace('_',' '));ax.set_yscale('log')
    axs[-1].legend(fontsize=7);fig.savefig(out/'learning_curves.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True,sharey=True)
    for ax,condition in zip(axs,cfg['anchors']['conditions']):
        for i,recovery in enumerate(['none','random_residual','automatic']+(['designated'] if condition=='available' else [])):
            rows=[r for r in tables['B_probes'] if r['condition']==condition and r['recovery']==recovery and r['readout']=='one_term']
            line(ax,rows,recovery,color=f'C{i}')
        ax.set_title(condition);ax.legend(fontsize=8)
    fig.savefig(out/'anchor_learning_curves.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4),constrained_layout=True,sharey=True)
    methods=['none','random_raw','random_residual','automatic','dsreg','dsreg_extended']
    worlds=[(l,s) for l in cfg['structural']['layouts'] for s in cfg['structural']['signals']]
    for ax,n in zip(axs,cfg['structural']['budgets']):
        for i,method in enumerate(methods):
            vals=[next(r['mean'] for r in tables['C_axes'] if r['layout']==l and r['signal']==s and r['n']==n and r['recovery']==method and r['metric']=='pair_product_mse') for l,s in worlds]
            ax.plot(range(4),vals,'o-',label=method)
        ax.set_xticks(range(4),[f'{l}\nH3 {s}' for l,s in worlds]);ax.set_yscale('log');ax.set_title(f'{n:,} fit samples');ax.set_ylabel('Pair-product reconstruction MSE');ax.grid(alpha=.2)
    axs[-1].legend(fontsize=7);fig.savefig(out/'structural_regimes.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,condition in zip(axs,cfg['anchors']['conditions']):
        for recovery in ['automatic','random_residual']+(['designated'] if condition=='available' else []):
            for noise in cfg['anchors']['noise']:
                rows=sorted([r for r in tables['B_axes'] if r['condition']==condition and r['recovery']==recovery and r['noise']==noise and r['metric']=='pair_product_mse'],key=lambda r:r['strength'])
                ax.plot([r['strength'] for r in rows],[r['mean'] for r in rows],marker='o',linestyle='--' if noise else '-',label=f'{recovery}, noise {noise:g}')
        ax.set_title(condition);ax.set_xlabel('Recovery-observation amplitude');ax.set_ylabel('Pair-product reconstruction MSE');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(out/'anchor_stress.png',dpi=170);plt.close(fig)
    print(json.dumps(primary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    main(p.parse_args().input)
