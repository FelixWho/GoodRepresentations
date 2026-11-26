"""Seed-level paired inference for Stages 0–1; no selection on target labels."""
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.stats import t
from src.common import ROOT,save,sha,interval
from src.order_features import full_map

FAMILIES=dict(smooth=(0,10),raw=(10,20),higher_polynomial=(20,40),sign_pair=(40,50),sign_triple=(50,60))
DISPLAY=['base','raw_pairs','raw_pairs_triples','full_pairs90','tanh_pairs10',
         'h360_m30_lambda0','selected_h360_m30','hard_m30','pair_random_m30',
         'bounded_spectral_m30','bounded_random_m30','h370_m30_lambda0','selected_h370_m30']
LABELS=['Base only','Raw pairs (10)','Raw pairs + triples (20)','Full Hermite pairs (90)',
        'Tanh2 pairs (10)','Unpenalized Hermite (30)','Selected order control (30)',
        'Hard order two (30)','Random Hermite pairs (30)','Bounded spectral pairs (30)',
        'Random bounded pairs (30)','Univariate-permitting, unpenalized (30)',
        'Univariate-permitting, selected (30)']


def difference(values):
    d=interval(values);n=len(values)
    half=float(t.ppf(.95,n-1)*np.std(values,ddof=1)/np.sqrt(n)) if n>1 else 0.
    return dict(d,upper_one_sided_95=d['mean']+half)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--allow-smoke',action='store_true');a=p.parse_args()
    paths=sorted(a.input.glob('seed_*/heads/complete.json'))
    records=[json.loads(p.read_text()) for p in paths]
    assert len(records)==(3 if a.allow_smoke else 20),len(records)
    assert {r['index'] for r in records}==set(range(len(records)))
    report=a.input/'report';report.mkdir(exist_ok=True)
    rows=[];audit=[];selection_failures=[];diagnostics=[];alias_errors=[]
    for path,r in zip(paths,records):
        root=path.parent;frozen=json.loads((root/'frozen.json').read_text())
        assert sha(root.parent/'encoder.pt')==frozen['checkpoint_sha256']
        assert sha(root.parent/'recovery.npz')==frozen['recovery_sha256']
        for name,h in frozen['source_hashes'].items():assert sha(root/'source_snapshot'/name)==h
        for base in ('original','recovered'):
            folder=root/base;fit=json.loads((folder/'fit.json').read_text());diag=json.loads((folder/'diagnostics.json').read_text())
            assert sha(folder/'heads.npz')==frozen['frozen'][base]['heads_sha256']
            assert sha(folder/'fit.json')==frozen['frozen'][base]['fit_sha256']
            assert sha(folder/'readout_results.npz')==r['conditions'][base]['results_sha256']
            assert sha(folder/'diagnostics.json')==r['conditions'][base]['diagnostics_sha256']
            heads=np.load(folder/'heads.npz');results=np.load(folder/'readout_results.npz')
            projected_path=folder/'head_world_matrices.npz'
            if not projected_path.exists():
                moments=dict(np.load(folder/'evaluation_moments.npz'))
                projected={}
                for name,h in heads.items():
                    bank=fit['heads'][name]['bank'];mapping=full_map(h)
                    for kind in ('covariance','contrast'):
                        projected[name+'_'+kind]=mapping.T@moments[bank+'_'+kind]@mapping
                np.savez_compressed(projected_path,**projected)
            projected=dict(np.load(projected_path))
            for h in heads.values():np.testing.assert_allclose(h.T@h,np.eye(h.shape[1]),atol=1e-10)
            methods={name:name for name in results.files}
            for key,value in fit['selection'].items():
                if value is None:selection_failures.append(dict(index=r['index'],base=base,selection=key))
                else:methods['selected_'+key]=value
            for name,actual in methods.items():
                data=results[actual];meta=fit['heads'][actual];world=diag['world'][actual]
                # Aliases have identical source fits. Active norm constraints can
                # give equivalent ridge-grid ties; compare the effective penalty.
                pair,triple=data[:,:,40:50],data[:,:,50:60]
                alias_error=max(float(np.max(np.abs(pair[:,:,:,k]-triple[:,:,:,k]))) for k in (0,4))
                alias_error=max(alias_error,float(np.max(np.abs(pair[:,:,:,5:].sum(-1)-triple[:,:,:,5:].sum(-1)))))
                assert alias_error<1e-8, (r['index'],base,name,alias_error)
                alias_errors.append(alias_error)
                c_head=projected[actual+'_covariance'][5:,5:]
                actual_variance=float(np.trace(c_head)/meta['width']) if meta['width'] else 0.
                assert np.isfinite(data).all() and data[:,:,:,4].max()<=2+1e-8
                for i,budget in enumerate(r['config']['budgets']):
                    for family,(lo,hi) in FAMILIES.items():
                        means=data[i,:,lo:hi].mean(axis=(0,1))
                        rows.append(dict(index=r['index'],base=base,method=name,actual=actual,budget=budget,family=family,
                            source=means[0],target=means[1],gap=means[2],sqrt_gap=means[3],norm=means[4],
                            max_norm=float(data[i,:,lo:hi,4].max()),active_fraction=float(np.mean(data[i,:,lo:hi,6]>1e-8)),
                            worst_pair_source=float(data[i,:,lo:hi,0].mean(0).max()),
                            worst_pair_target=float(data[i,:,lo:hi,1].mean(0).max()),width=meta['width'],
                            reference_eta=meta['reference_leakage']['eta'],world_eta=world['eta'],world_valid=world['valid'],
                            world_condition=world['condition'],actual_head_variance=actual_variance))
            diagnostics.append(dict(index=r['index'],base=base,primitive=diag['primitive'],seconds=diag['seconds']))
        audit.append(dict(index=r['index'],sha256=sha(path),source_hashes=frozen['source_hashes']))
    with (report/'per_seed.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    keys=sorted({(v['base'],v['method'],v['budget'],v['family']) for v in rows})
    summary=[]
    for base,method,budget,family in keys:
        group=[v for v in rows if (v['base'],v['method'],v['budget'],v['family'])==(base,method,budget,family)]
        entry=dict(base=base,method=method,budget=budget,family=family,width=group[0]['width'])
        for key in ['source','target','gap','sqrt_gap','norm','max_norm','active_fraction','worst_pair_source',
                    'worst_pair_target','reference_eta','world_eta','world_condition','actual_head_variance']:
            values=[v[key] for v in group if v[key] is not None]
            entry[key]=interval(values) if values else None
        summary.append(entry)
    lookup={(v['index'],v['base'],v['method'],v['budget'],v['family']):v for v in rows}
    comparisons=[]
    for base in ('original','recovered'):
        for width in (30,10):
            first=f'selected_h360_m{width}'
            for second in [f'h360_m{width}_lambda0',f'hard_m{width}',f'bounded_spectral_m{width}','tanh_pairs10','full_pairs90']:
                for budget in records[0]['config']['budgets']:
                    for family in FAMILIES:
                        pairs=[(lookup.get((r['index'],base,first,budget,family)),lookup.get((r['index'],base,second,budget,family))) for r in records]
                        complete=all(x is not None and y is not None for x,y in pairs)
                        entry=dict(base=base,first=first,second=second,budget=budget,family=family,complete=complete)
                        if complete:
                            for key in ['source','target','gap','world_eta','reference_eta']:
                                vals=[x[key]-y[key] for x,y in pairs if x[key] is not None and y[key] is not None]
                                entry[key]=difference(vals) if vals else None
                            entry['source_noninferior']=entry['source']['upper_one_sided_95']<.02
                            entry['target_ci_below_zero']=entry['target']['ci95'][1]<0
                            entry['point_improvement_at_least_002']=entry['target']['mean']<=-.02
                        comparisons.append(entry)
    covariance_conditions=[v['world_condition'] for v in rows if v['world_condition'] is not None]
    hashes=[h for r in records for h in r['evaluation_hashes'].values()]
    assert len(hashes)==len(set(hashes))
    noise_hashes=[h for r in records for h in r['noise_hashes']]
    assert len(noise_hashes)==len(set(noise_hashes))
    assert all(v['source_hashes']==audit[0]['source_hashes'] for v in audit)
    save(report/'audit.json',dict(seeds=len(records),seed_records=audit,selection_failures=selection_failures,
         unique_evaluation_splits=len(hashes),maximum_readout_norm=max(v['max_norm'] for v in rows),
         invalid_world_diagnostic_rows=sum(not v['world_valid'] for v in rows),
         maximum_world_condition=max(covariance_conditions),unique_noise_streams=len(noise_hashes),
         maximum_source_alias_error=max(alias_errors),stage2_run=False))
    save(report/'tables.json',dict(summary=summary,comparisons=comparisons,primitive_diagnostics=diagnostics,
         fitting_seconds=interval([r['fit_seconds'] for r in records]),evaluation_seconds=interval([r['seconds'] for r in records]),
         univariate_basis=json.loads((paths[0].parent/'basis.json').read_text())))
    for base in ('original','recovered'):
        with (report/(base+'_primary.md')).open('w') as f:
            f.write('| Method | Source MSE | Target MSE | Gap | Reference eta | World eta |\n|---|---:|---:|---:|---:|---:|\n')
            for name,label in zip(DISPLAY,LABELS):
                found=[r for r in summary if r['base']==base and r['method']==name and r['budget']==128 and r['family']=='smooth']
                if not found:continue
                row=found[0]
                f.write('| '+label+' | '+' | '.join(f"{row[k]['mean']:.4f}" if row[k] else 'invalid' for k in ['source','target','gap','reference_eta','world_eta'])+' |\n')
    plot(report,summary,rows)
    print(json.dumps(dict(seeds=len(records),selection_failures=selection_failures,primary=[v for v in comparisons
        if v['base']=='recovered' and v['first']=='selected_h360_m30' and v['budget']==128 and v['family']=='smooth']),indent=2))


def plot(report,summary,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=plt.get_cmap('tab20').colors
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,base in zip(axes,('original','recovered')):
        max_value=0
        for i,(name,label) in enumerate(zip(DISPLAY,LABELS)):
            r=next((v for v in summary if v['base']==base and v['method']==name and v['budget']==128 and v['family']=='smooth'),None)
            if r is None:continue
            x,y=r['source'],r['target'];max_value=max(max_value,y['ci95'][1],x['ci95'][1])
            ax.errorbar(x['mean'],y['mean'],xerr=x['mean']-x['ci95'][0],yerr=y['mean']-y['ci95'][0],fmt='o',color=colors[i],label=label,capsize=2)
        ax.plot([0,max_value],[0,max_value],'k--',alpha=.4)
        ax.set(title=base.capitalize()+' JEPA base',xlabel='Fresh source MSE',ylabel='Held-out-combination MSE')
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=7,loc='upper left',bbox_to_anchor=(1,1))
    fig.suptitle('Smooth pair targets, 128 + 128 labels; seed means and 95% CI')
    fig.tight_layout();fig.savefig(report/'source_target.png',dpi=180,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,key,title in zip(axes,['reference_eta','world_eta'],['Declared learned-coordinate reference','True-factor diagnostic (Monte Carlo)']):
        for i,name in enumerate(DISPLAY):
            v=[r for r in rows if r['base']=='recovered' and r['method']==name and r['budget']==128 and r['family']=='smooth' and r[key] is not None]
            ax.scatter([r[key] for r in v],[r['gap'] for r in v],s=18,alpha=.7,color=colors[i],label=LABELS[i])
        ax.axhline(0,color='k',alpha=.3);ax.set(title=title,xlabel='Entire-span order leakage',ylabel='Target MSE − source MSE');ax.grid(alpha=.2)
    axes[1].legend(fontsize=7,loc='upper left',bbox_to_anchor=(1,1));fig.tight_layout()
    fig.savefig(report/'leakage_transfer.png',dpi=180,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    chosen=['base','h360_m30_lambda0','selected_h360_m30','hard_m30','bounded_spectral_m30','tanh_pairs10','full_pairs90']
    for ax,key in zip(axes,['source','target']):
        for i,name in enumerate(chosen):
            r=sorted([v for v in summary if v['base']=='recovered' and v['method']==name and v['family']=='smooth'],key=lambda v:v['budget'])
            if not r:continue
            ax.plot([v['budget'] for v in r],[v[key]['mean'] for v in r],'o-',label=LABELS[DISPLAY.index(name)],markersize=3)
        ax.set_xscale('log',base=2);ax.set(xlabel='Source training labels (+ equal validation)',ylabel=key.capitalize()+' MSE');ax.grid(alpha=.2)
    axes[1].legend(fontsize=7,loc='upper left',bbox_to_anchor=(1,1));fig.tight_layout()
    fig.savefig(report/'learning_curves.png',dpi=180,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':main()
