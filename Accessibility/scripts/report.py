"""Summarize independent seeds, preserving paired comparisons and failed controls."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.common import ROOT,interval,save,sha

def read(path):return json.loads(Path(path).read_text())

def csv_save(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)

def aggregate(rows,keys,metrics,unit):
    groups=defaultdict(lambda:defaultdict(list))
    for row in rows:
        for metric in metrics:
            if row.get(metric) is not None:
                groups[tuple(row[k] for k in keys)+(metric,)][row[unit]].append(row[metric])
    result=[]
    for group,units in sorted(groups.items()):
        stats=interval([np.mean(a) for a in units.values()])
        result.append(dict(zip(keys,group[:-1]),metric=group[-1],independent_units=stats['n'],
                           mean=stats['mean'],sd=stats['sd'],lower95=stats['ci95'][0],upper95=stats['ci95'][1]))
    return result

def table(rows,**conditions):return [r for r in rows if all(r[k]==v for k,v in conditions.items())]

def line(ax,rows,label,**style):
    a=sorted(rows,key=lambda r:r['n']);x=[r['n'] for r in a];y=[r['mean'] for r in a]
    ax.plot(x,y,label=label,**style)
    ax.fill_between(x,[r['lower95'] for r in a],[r['upper95'] for r in a],alpha=.08,color=style.get('color'))
    ax.set_xscale('log',base=2);ax.set_xlabel('Training labels (+ equal validation labels)')
    ax.set_ylabel('Excess MSE');ax.grid(alpha=.2)

def main(root):
    out=root/'report';out.mkdir(exist_ok=True)
    manifest=read(root/'learned_jepa/manifest.json');cfg=manifest['config'];expected=manifest['jobs']
    training=read(root/'learned_jepa/summary.json')['runs']
    assert len(training)==expected
    assert read(root/'axis_recovery/summary.json')['complete'] and read(root/'probes/summary.json')['complete']
    objective=[];axis=[];probes=[];fingerprints={};byrun={};dsreg_orthogonality=[]
    for r in training:
        run=r['run'];meta={k:r[k] for k in ['world','architecture','method','seed']};byrun[run]=meta
        a=read(root/'axis_recovery'/run/'complete.json');p=read(root/'probes'/run/'complete.json')
        checkpoint=root/'learned_jepa'/run/'final.pt'
        assert r['checkpoint_sha256']==a['checkpoint_sha256']==p['checkpoint_sha256']==sha(checkpoint)
        assert a['axes_sha256']==p['axes_sha256']==sha(root/'axis_recovery'/run/'axes.npz')
        with np.load(root/'axis_recovery'/run/'axes.npz') as arrays:
            q=arrays['dsreg'];dsreg_orthogonality.append(float(np.linalg.norm(q.T@q-np.eye(len(q)))))
        fingerprints[run]=r['checkpoint_sha256'];d=len(r['metrics']['views'][0]['eigenvalues'])
        views=r['metrics']['views'];access=p['accessibility']
        row=dict(**meta,alignment_mse=r['metrics']['alignment_mse'],logdet=r['metrics']['logdet'],
                 covariance_rmse=max(v['covariance_rmse'] for v in views),gaussian_cf=max(v['gaussian_cf_unbiased'] for v in views),
                 mean_rms=max(v['mean_rms'] for v in views),min_eigenvalue=min(min(v['eigenvalues']) for v in views),
                 min_rank=min(v['rank'] for v in views),orthogonal_premise_mse=a['orthogonal_premise_mse'],
                 late_validation_change=r['history'][-1]['validation_loss']-r['history'][-2]['validation_loss'],
                 training_seconds=r['seconds'])
        for method in ['linear','quadratic','flexible_mlp']:
            row[method+'_primitive']=np.mean([np.mean(v['errors'][method][:d]) for v in access])
            row[method+'_product']=np.mean([np.mean(v['errors'][method][d:]) for v in access])
        m=cfg['matching'];row['quality_pass']=bool(row['covariance_rmse']<=m['max_covariance_rmse'] and row['gaussian_cf']<=m['max_gaussian_cf_unbiased'] and row['mean_rms']<=m['max_mean_rms'] and row['min_eigenvalue']>=m['min_eigenvalue'])
        objective.append(row)
        for method,metrics in a['metrics'].items():
            axis.append(dict(**meta,recovery=method,**{k:v for k,v in metrics.items() if k!='naming'},
                             heldout_relative_offdiag=a['diagnostics'].get(method,{}).get('heldout_relative_offdiag'),
                             heldout_moment_energy=a['diagnostics'].get(method,{}).get('heldout_energy')))
        probes.extend(dict(**meta,**row) for row in p['rows'])
    keys=['world','architecture','method']
    objective_summary=aggregate(objective,keys,[k for k in objective[0] if k not in keys+['seed','quality_pass']],'seed')
    axis_summary=aggregate(axis,keys+['recovery'],['axis_mse','pair_product_mse','heldout_relative_offdiag','heldout_moment_energy'],'seed')
    probe_summary=aggregate(probes,keys+['recovery','readout','n'],['excess_mse','coordinates','terms','parameters'],'seed')
    comparisons=[]
    for r in objective:
        if r['method']!='alignment':continue
        for method in ['logdet','linear_prediction']:
            other=next(x for x in objective if all(x[k]==r[k] for k in ['world','architecture','seed']) and x['method']==method)
            matched=bool(r['quality_pass'] and other['quality_pass'] and abs(r['covariance_rmse']-other['covariance_rmse'])<=m['max_pair_covariance_rmse_difference'] and abs(r['gaussian_cf']-other['gaussian_cf'])<=m['max_pair_gaussian_cf_difference'])
            comparisons.append(dict(world=r['world'],architecture=r['architecture'],method=method,seed=r['seed'],matched=matched,
                                    primitive_difference=other['linear_primitive']-r['linear_primitive'],product_difference=other['quadratic_product']-r['quadratic_product']))
    paired=aggregate(comparisons,keys,['primitive_difference','product_difference'],'seed')
    for row in paired:
        group=[r for r in comparisons if all(r[k]==row[k] for k in keys)]
        row.update(matched_seeds=sum(r['matched'] for r in group),total_seeds=len(group))
    # Pair tasks first, then average within SSL seed: five tasks are not five new encoders.
    base={(r['world'],r['architecture'],r['method'],r['seed'],r['rep'],r['readout'],r['n']):r['excess_mse'] for r in probes if r['recovery']=='none'}
    differences=[dict(**r,paired_risk_difference=r['excess_mse']-base[tuple(r[k] for k in ['world','architecture','method','seed','rep','readout','n'])]) for r in probes if r['recovery']!='none']
    downstream_paired=aggregate(differences,keys+['recovery','readout','n'],['paired_risk_difference'],'seed')
    dense_difference=max(abs(r['paired_risk_difference']) for r in differences if r['readout']=='dense_ridge' and r['recovery']!='dsreg')
    assert dense_difference<1e-8,'Dense readout changed under an orthogonal recovery map'
    bridge=[];bridge_scores=defaultdict(list);bridge_keys=keys+['seed','recovery']
    for p in probes:
        if p['n']==48 and p['readout']=='one_term':bridge_scores[tuple(p[k] for k in bridge_keys)].append(p['excess_mse'])
    for r in axis:
        scores=bridge_scores[tuple(r[k] for k in bridge_keys)]
        bridge.append(dict(**r,one_term_excess_mse_48=float(np.mean(scores))))
    outputs={'objective_per_seed':objective,'objective':objective_summary,'objective_paired_per_seed':comparisons,'objective_paired':paired,
             'axes':axis_summary,'probes':probe_summary,'probes_paired':downstream_paired,'axis_risk_bridge':bridge}
    controls={name:read(root/'controls'/f'{name}.json') for name in ['known_first','unknown_pair','recovery_controls','recovered_axis_probes','analytic']}
    for name in ['known_first','unknown_pair']:
        outputs[name]=aggregate(controls[name]['rows'],['basis','readout','n'],['excess_mse','coordinates','terms','parameters'],'rep')
    outputs['recovery_controls']=aggregate(controls['recovery_controls']['rows'],['mode','method'],['axis_mse','pair_product_mse','heldout_relative_offdiag'],'rep')
    outputs['recovered_axis_probes']=aggregate(controls['recovered_axis_probes']['rows'],['mode','recovery','readout','n'],['excess_mse','parameters'],'rep')
    analytic=[]
    for r in controls['analytic']['rows']:
        analytic.append(dict(rep=r['rep'],time=r['time'],trace=r['metrics']['cross_trace'],logdet=r['metrics']['logdet'],
                             primitive=np.mean([v['primitive_linear_mse'] for v in r['accessibility']]),product=np.mean([v['product_quadratic_mse'] for v in r['accessibility']])))
    outputs['analytic']=aggregate(analytic,['time'],['trace','logdet','primitive','product'],'rep')
    for name,rows in outputs.items():csv_save(out/f'{name}.csv',rows)
    save(out/'tables.json',outputs)
    save(out/'audit.json',dict(expected=expected,complete_encoders=len(training),complete_axes=len(byrun),complete_probe_runs=len(byrun),
                             checkpoint_hashes_verified=fingerprints,source_manifest=manifest,ci='Student-t 95%, independent seeds; task averages within seed; intervals not multiplicity-adjusted',
                             dense_known_prediction_difference=controls['known_first']['dense_invariance_max'],dense_unknown_risk_difference=controls['unknown_pair']['dense_invariance_risk_max'],
                             dense_learned_risk_difference=dense_difference,
                             dense_learned_dsreg_risk_difference=max(abs(r['paired_risk_difference']) for r in differences if r['readout']=='dense_ridge' and r['recovery']=='dsreg'),
                             dsreg_max_orthogonality_error=max(dsreg_orthogonality),
                             evaluation_covariance_floor_active=any(r['min_eigenvalue']<1e-8 for r in objective),
                             analysis_source_hashes={p.name:sha(p) for p in [Path(__file__),ROOT/'scripts/analytic_controls.py']},
                             quality_passes=sum(r['quality_pass'] for r in objective),matched_pairs=sum(r['matched'] for r in comparisons),total_objective_pairs=len(comparisons)))
    figures(out,cfg,objective,outputs,training)

def figures(out,cfg,objective,tables,training):
    colors={'alignment':'#c44e52','linear_prediction':'#55a868','logdet':'#4c72b0'}
    fig,axs=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for ax,world in zip(axs.flat,cfg['worlds']):
        for method,color in colors.items():
            for arch,marker in [('linear','o'),('mlp','^')]:
                rows=table(objective,world=world['name'],method=method,architecture=arch)
                ax.scatter([r['covariance_rmse'] for r in rows],[r['quadratic_product'] for r in rows],c=color,marker=marker,label=method+' '+arch,s=25)
        ax.set_title(world['name'].replace('_',' '),fontsize=10);ax.set_xlabel('Held-out covariance error');ax.set_ylabel('Product quadratic MSE');ax.grid(alpha=.2)
    axs.flat[0].legend(fontsize=6);fig.savefig(out/'objective_accessibility.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,key in zip(axs,['known_first','unknown_pair']):
        for basis,style in [('aligned','-'),('rotated','--')]:
            for readout,color in [('one_term','#c44e52'),('dense_ridge','#4c72b0'),('rank_two_bilinear','#55a868')]:
                line(ax,table(tables[key],basis=basis,readout=readout,metric='excess_mse'),basis+' '+readout,color=color,linestyle=style)
        ax.set_title('Constructed d=64: '+key);ax.legend(fontsize=7)
    fig.savefig(out/'constructed_label_efficiency.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for col,method in enumerate(colors):
        for row,arch in enumerate(['linear','mlp']):
            ax=axs[row,col]
            for recovery,color in [('none','#777777'),('raw_joint','#dd8452'),('residual_joint','#55a868'),('dsreg','#c44e52'),('oracle_rotation','#4c72b0')]:
                for readout,style in [('one_term','-'),('dense_ridge','--')]:
                    line(ax,table(tables['probes'],world='d8_anisotropic_nonlinear',architecture=arch,method=method,recovery=recovery,readout=readout,metric='excess_mse'),recovery+' '+readout,color=color,linestyle=style)
            ax.set_title(method+' / '+arch);ax.set_ylim(bottom=0)
    axs[0,0].legend(fontsize=6);fig.savefig(out/'learned_label_efficiency.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    modes=['cubic','nonpolynomial','none','repeated','quartic','weak'];methods=['none','raw_single','raw_joint','residual_single','residual_joint','dsreg','oracle_rotation','residual_log_contractions']
    data=np.array([[table(tables['recovery_controls'],mode=mode,method=method,metric='pair_product_mse')[0]['mean'] for method in methods] for mode in modes])
    im=axs[0].imshow(data,aspect='auto',vmin=0);axs[0].set_yticks(range(len(modes)),modes);axs[0].set_xticks(range(len(methods)),methods,rotation=55,ha='right');axs[0].set_title('Constructed: pair-product reconstruction MSE');fig.colorbar(im,ax=axs[0])
    for method,color in colors.items():
        for arch,marker in [('linear','o'),('mlp','^')]:
            rows=table(tables['axes'],world='d8_anisotropic_nonlinear',method=method,architecture=arch,metric='pair_product_mse')
            selected=[r for r in rows if r['recovery'] in methods[:-1]]
            axs[1].plot([methods.index(r['recovery']) for r in selected],[r['mean'] for r in selected],marker=marker,ls='',color=color,label=method+' '+arch)
    axs[1].set_xticks(range(7),methods[:-1],rotation=55,ha='right');axs[1].set_title('Learned d=8 nonlinear input: pair-product MSE');axs[1].legend(fontsize=7);fig.savefig(out/'axis_recovery.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
    for readout in ['one_term','s_term','coordinate_limited','dense_ridge','rank_two_bilinear']:
        rows=table(tables['unknown_pair'],basis='rotated',readout=readout,n=48)
        ax.bar(readout,next(r['mean'] for r in rows if r['metric']=='parameters'))
    ax.set_yscale('log');ax.set_ylabel('Readout parameters');ax.tick_params(axis='x',rotation=25);ax.set_title('Constructed d=64 unknown pair, 48 training labels');fig.savefig(out/'readout_complexity.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for ax,world in zip(axs.flat,cfg['worlds']):
        for method,color in colors.items():
            runs=table(training,world=world['name'],architecture='mlp',method=method)
            values=np.array([[h['validation_loss'] for h in r['history']] for r in runs])
            steps=[h['step'] for h in runs[0]['history']]
            ax.plot(steps,values.mean(0),label=method,color=color)
            ax.fill_between(steps,values.min(0),values.max(0),alpha=.1,color=color)
        ax.set_title(world['name'].replace('_',' '),fontsize=9);ax.set_xlabel('Update');ax.set_ylabel('Validation training objective');ax.set_ylim(-.3,1)
    axs.flat[0].legend(fontsize=7);fig.suptitle('MLP convergence diagnostics; band = seed range; objective scales differ')
    fig.savefig(out/'training_curves.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,arch in zip(axs,['linear','mlp']):
        for method,color in colors.items():
            rows=table(tables['axis_risk_bridge'],world='d8_anisotropic_nonlinear',architecture=arch,method=method)
            ax.scatter([r['pair_product_mse'] for r in rows],[r['one_term_excess_mse_48'] for r in rows],color=color,label=method,s=16)
        ax.set_title('Learned d=8 nonlinear input / '+arch);ax.set_xlabel('Pair-product reconstruction MSE');ax.set_ylabel('One-term excess MSE, 48 training labels');ax.legend(fontsize=7)
    fig.savefig(out/'axis_error_vs_probe_risk.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,metrics in zip(axs,[['trace','logdet'],['primitive','product']]):
        for metric in metrics:
            rows=table(tables['analytic'],metric=metric);x=[r['time'] for r in rows];y=[r['mean'] for r in rows]
            ax.errorbar(x,y,yerr=[[r['mean']-r['lower95'] for r in rows],[r['upper95']-r['mean'] for r in rows]],label=metric,marker='o',capsize=3)
        ax.set_xlabel('Untrained Gaussian-flow time');ax.legend();ax.grid(alpha=.2)
    axs[0].set_ylabel('Cross-view score');axs[1].set_ylabel('Probe MSE');fig.savefig(out/'analytic_warp.png',dpi=160);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);a=p.parse_args();main(a.input)
