"""Describe already-frozen results; never select models or alter decision gates."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


LABELS={'image_only':'Image only','independent':'Independent mechanisms',
        'quadratic':'Ordinary quadratic prediction','reuse':'Shared reuse','warm':'Common warm-up'}
ARMS=('image_only','independent','quadratic','reuse','warm')
COLORS=('#8b929b','#d88b40','#68a28b','#286d9c','#bebebe')


def comparison_figure(path,data,worlds,counts):
    fig,grid=plt.subplots(2,2,figsize=(16,10))
    axes=list(grid.flat);x=np.arange(3);bw=.145
    for k,(arm,color) in enumerate(zip(ARMS,COLORS)):
        pos=x+(k-2)*bw
        for ax,basis in zip(axes[:2],('standardized','dsreg')):
            values=[data['worlds'][w]['primary_table'][arm][basis]['128']['product_product']['mean_nmse'] for w in worlds]
            ax.bar(pos,values,bw,color=color,label=LABELS[arm])
            for j,w in enumerate(worlds):
                vals=data['worlds'][w]['primary_table'][arm][basis]['128']['product_product']['per_seed_nmse']
                ax.scatter(pos[j]+np.linspace(-.025,.025,3),vals,s=12,c='#202020',alpha=.7,zorder=3)
        raw=[];post=[]
        for w in worlds:
            records=[r for r in data['worlds'][w]['perception']['records'] if r['arm']==arm]
            raw.extend(r['bases']['training']['matched']['mean_r2'] for r in records)
            post.extend(r['bases']['dsreg']['matched']['mean_r2'] for r in records)
        axes[2].bar(k-.17,np.mean(raw),.32,color='#7c858d')
        axes[2].bar(k+.17,np.mean(post),.32,color='#286d9c')
    for ax in axes[:2]:
        ax.set_yscale('log');ax.axhline(.05,c='#bd4848',ls='--',lw=1.2)
        ax.set_ylabel('Cubic query NMSE (lower is better)')
        ax.set_xticks(x,[f'{n} factors' for n in counts])
    axes[0].set_title('A  Encoder coordinates before DSReg — secondary comparison')
    axes[1].set_title('B  Same readout after DSReg — primary comparison')
    axes[2].set_title('C  Variable recovery in individual coordinates')
    axes[2].set_ylabel(r'Mean factor test $R^2$ (higher is better)')
    axes[2].set_xticks(range(5),['Image only','Independent','Ordinary','Reuse','Warm-up'])
    axes[2].set_ylim(0,1.04);axes[2].axhline(.95,c='#bd4848',ls='--',lw=1.2)
    axes[2].legend(handles=[plt.Rectangle((0,0),1,1,color='#7c858d',label='Encoder coordinates'),
                            plt.Rectangle((0,0),1,1,color='#286d9c',label='After DSReg')],fontsize=9,loc='lower right')
    for j,w in enumerate(worlds):
        v=data['worlds'][w]
        values=[v['actual']['128']['cubic_mean_nmse'],v['actual']['128']['scratch_mean_nmse'],v['oracle']['128']['cubic_mean_nmse']]
        axes[3].bar([j-.25,j,j+.25],values,.23,color=['#286d9c','#7c858d','#9574ac'])
    axes[3].set_yscale('log');axes[3].axhline(.05,c='#bd4848',ls='--',lw=1.2)
    axes[3].set_xticks(x,[f'{n} factors' for n in counts]);axes[3].set_ylabel('Cubic query NMSE (lower is better)')
    axes[3].set_title('D  Original trained library and separate controls')
    axes[3].legend(handles=[plt.Rectangle((0,0),1,1,color=c,label=l) for c,l in zip(
        ['#286d9c','#7c858d','#9574ac'],['Frozen trained library','Target-support scratch','Supplied-factor diagnostic'])],fontsize=9)
    for ax in axes:
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc='upper center',ncol=5,frameon=False,bbox_to_anchor=(.5,.946),fontsize=10)
    fig.suptitle('Direct encoder composition and the controlled DSReg comparison',fontsize=17,y=.989)
    fig.text(.055,.026,'128 support examples and 512 separate queries per task; all three seeds retained. Dashed lines show the 0.05 NMSE / 0.95 mean factor R² criteria.\n'
             'Panel B is the prespecified primary comparison. Supplied factors in D are a diagnostic, not image-based success.',fontsize=10,c='#555555')
    fig.subplots_adjust(top=.87,bottom=.11,left=.07,right=.98,hspace=.38,wspace=.25)
    fig.savefig(path/'summary.png',dpi=170);fig.savefig(path/'summary.pdf');plt.close(fig)


def report(path):
    path=Path(path)
    data=json.loads((path/'grading.json').read_text())
    worlds=list(data['worlds'])
    counts=[data['worlds'][w]['perception']['true_dimension'] for w in worlds]
    fig,axes=plt.subplots(1,3,figsize=(17.8,5.9),gridspec_kw={'width_ratios':[1.35,1.2,1]})
    x=np.arange(3);bw=.145
    for k,(arm,color) in enumerate(zip(ARMS,COLORS)):
        pos=x+(k-2)*bw
        means=[data['worlds'][w]['primary_table'][arm]['dsreg']['128']['product_product']['mean_nmse'] for w in worlds]
        axes[0].bar(pos,means,bw,color=color,label=LABELS[arm],alpha=.9)
        for j,w in enumerate(worlds):
            points=data['worlds'][w]['primary_table'][arm]['dsreg']['128']['product_product']['per_seed_nmse']
            axes[0].scatter(pos[j]+np.linspace(-.025,.025,3),points,s=13,color='#202020',alpha=.7,zorder=3)
        values=[]
        for w in worlds:
            records=[r for r in data['worlds'][w]['perception']['records'] if r['arm']==arm]
            values.append(np.mean([r['bases']['dsreg']['matched']['mean_r2'] for r in records]))
        axes[1].bar(pos,values,bw,color=color,alpha=.9)
    axes[0].set_yscale('log');axes[0].axhline(.05,color='#bd4848',ls='--',lw=1.2,label='0.05 accuracy criterion')
    axes[0].set_title('Encoder utility on new cubic computations')
    axes[0].set_ylabel('Query NMSE, logarithmic scale (lower is better)')
    axes[1].set_title('Variable recovery after DSReg')
    axes[1].set_ylabel(r'Mean factor test $R^2$ (higher is better)')
    axes[1].axhline(.95,color='#bd4848',ls='--',lw=1.2)
    for j,w in enumerate(worlds):
        v=data['worlds'][w]
        vals=[v['actual']['128']['cubic_mean_nmse'],v['oracle']['128']['cubic_mean_nmse']]
        axes[2].bar([j-.17,j+.17],vals,.31,color=['#286d9c','#9574ac'])
    axes[2].set_yscale('log');axes[2].axhline(.05,color='#bd4848',ls='--',lw=1.2)
    axes[2].set_title('Actual frozen library and factor diagnostic')
    axes[2].set_ylabel('Query NMSE, logarithmic scale')
    for ax in axes:
        ax.set_xticks(x,[f'{n} hidden factors' for n in counts])
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    axes[2].legend(handles=[plt.Rectangle((0,0),1,1,color='#286d9c',label='Actual image-trained library'),
                           plt.Rectangle((0,0),1,1,color='#9574ac',label='Supplied-factor diagnostic')],
                   loc='upper left',fontsize=8)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.91),fontsize=10)
    fig.suptitle('Does shared mechanism training improve the image encoder?',fontsize=17,y=.99)
    fig.text(.03,.035,'128 support examples; 512 independent queries per task. Primary readouts are freshly fitted to each frozen encoder.\n'
             'All three encoder seeds retained per dataset. Supplied factors are a separate diagnostic, not image-based success.',fontsize=10,color='#555555')
    fig.subplots_adjust(top=.76,bottom=.19,left=.055,right=.99,wspace=.33)
    fig.savefig(path/'primary_summary.png',dpi=180);fig.savefig(path/'primary_summary.pdf');plt.close(fig)
    comparison_figure(path,data,worlds,counts)
    rows=[]
    for w in worlds:
        for arm in ARMS:
            vals=data['worlds'][w]['primary_table'][arm]['dsreg']['128']['product_product']['per_seed_nmse']
            for s,val in enumerate(vals):rows.append(dict(world=w,arm=arm,seed=s,cubic_nmse=val))
    with (path/'primary_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    macro=data['macro_primary_nmse'];gates=data['gates']
    factor={}
    raw_factor={}
    for arm in ARMS:
        per_world=[];worst=[]
        for w in worlds:
            rs=[r for r in data['worlds'][w]['perception']['records'] if r['arm']==arm]
            per_world.append(np.mean([r['bases']['dsreg']['matched']['mean_r2'] for r in rs]))
            worst += [r['bases']['dsreg']['matched']['worst_r2'] for r in rs]
        factor[arm]=(float(np.mean(per_world)),min(worst))
        raw_factor[arm]=float(np.mean([r['bases']['training']['matched']['mean_r2']
            for w in worlds for r in data['worlds'][w]['perception']['records'] if r['arm']==arm]))
    raw_nmse={a:float(np.mean([data['worlds'][w]['primary_table'][a]['standardized']['128']['product_product']['mean_nmse'] for w in worlds])) for a in ARMS}
    actual_mean=float(np.mean([data['worlds'][w]['actual']['128']['cubic_mean_nmse'] for w in worlds]))
    removed_mean=float(np.mean([data['worlds'][w]['actual']['128']['cubic_mean_nmse']+
        data['worlds'][w]['semantics']['actual']['gates']['repeated_body_removal_mean_increase'] for w in worlds]))
    total_cubics=0;named_products=0;correct_cubics=0
    for w in worlds:
        cubic_ids={r['task'] for r in data['worlds'][w]['semantics']['actual']['records'] if r['kind']=='product_product'}
        correct_cubics+=sum(r['same_body_twice'] and r['physical_factor_set_correct'] and r['physical_cubic_sign_correct']
            for r in data['worlds'][w]['semantics']['actual']['records'] if r['kind']=='product_product')
        for s in range(3):
            actual=json.loads((path/w/f'reuse_seed{s}_actual.json').read_text())
            for r in actual['test']['128']:
                if r['task'] not in cubic_ids:continue
                c=actual['library']['coefficients'][r['program']['inner']]
                total_cubics+=1
                named_products+=int(abs(c[3])>=.9 and max(map(abs,c[:3]))<=.1)
    lines=['# Does reuse training improve the image encoder','',
        'The approved experiment trained the whole-image encoder through the reuse loss. '
        'The independent implementation review verified the actual optimizer path before full training. '
        'All three datasets and all three paired seeds are retained.','',
        '**The direct-code comparison and the post-DSReg primary comparison answer different questions.** '
        'In the prespecified secondary comparison before DSReg, shared reuse reaches cubic NMSE '
        f'{raw_nmse["reuse"]:.5f} versus {raw_nmse["quadratic"]:.5f} for ordinary prediction. '
        f'Raw coordinate factor recovery is \\(R^2={raw_factor["reuse"]:.5f}\\) versus {raw_factor["quadratic"]:.5f}. '
        f'After identical DSReg processing, ordinary prediction scores {macro["quadratic"]:.5f} '
        f'versus {macro["reuse"]:.5f} for shared reuse. '
        'This shows direct coordinate usability, while the primary test does not establish an added '
        'performance benefit over ordinary training plus DSReg. The primary decision below keeps its '
        'original criteria; the secondary result is not a replacement endpoint.','',
        '**Full prespecified positive result: '+('passed.' if data['full_positive'] else 'not established.')+'** '
        'The primary encoder comparison '+('passed' if gates['encoder_contrasts'] else 'did not pass')+
        ' the required margins against all three controls.','',
        '![Results](summary.png)','',
        '## Primary encoder comparison','',
        'Each encoder is frozen after its final source-training update. Its original head is discarded; '
        'the same fresh shared-mechanism readout is fitted in its post-DSReg basis. '
        'New cubic computations are absent from source tasks. The table averages task errors within each '
        'dataset and then weights the three datasets equally.','',
        '| Encoder training | Cubic query NMSE | Factor test \\(R^2\\), mean | Worst factor |',
        '|---|---:|---:|---:|']
    for arm in ARMS:lines.append(f'| {LABELS[arm]} | {macro[arm]:.5f} | {factor[arm][0]:.5f} | {factor[arm][1]:.5f} |')
    lines += ['', 'NMSE is MSE divided by query outcome variance; lower is better. '
        'The accuracy criterion is 0.05. Factor scores use grading-only training labels to fix matching '
        'and affine calibration, then evaluate separate test images. Neither those labels nor these '
        'target scores select a model.','',
        '| Control | Absolute NMSE reduction from reuse | Relative reduction | Prespecified comparison |',
        '|---|---:|---:|---|']
    for arm,c in data['contrasts'].items():
        lines.append(f'| {LABELS[arm]} | {c["absolute_reduction"]:.5f} | {100*c["relative_reduction"]:.1f}% | {"Pass" if c["passed"] else "Fail"} |')
    lines += ['', 'The improvement rule requires at least 0.02 absolute and 20% relative reduction, '
        'the same direction in every dataset, and at least two favorable paired seeds per dataset. '
        'A separate same-seed conjunction prevents different successful runs from satisfying the encoder '
        'and actual-library accuracy requirements.','',
        '## Effect of the representation basis','',
        'These are prespecified secondary comparisons using the same fresh readout. '
        'Standardizing coordinates changes units; whitening can mix their axes. '
        'An improvement only after DSReg supports the combined pipeline, not direct axis discovery '
        'from the reuse loss alone.','',
        '| Encoder training | Standardized axes NMSE | Whitened mixture NMSE | DSReg axes NMSE |',
        '|---|---:|---:|---:|']
    for arm in ARMS:
        values=[np.mean([data['worlds'][w]['primary_table'][arm][basis]['128']['product_product']['mean_nmse'] for w in worlds])
                for basis in ('standardized','whitened','dsreg')]
        lines.append(f'| {LABELS[arm]} | {values[0]:.5f} | {values[1]:.5f} | {values[2]:.5f} |')
    lines += ['', '## Actual reuse and readout validity','',
        '| Dataset | Estimated width | Primary reuse NMSE | Actual trained-library NMSE | Support-only scratch NMSE | True-factor diagnostic NMSE | Diagnostic valid |',
        '|---|---:|---:|---:|---:|---:|---|']
    for w in worlds:
        v=data['worlds'][w]
        lines.append(f'| {w} | {v["perception"]["dimension"]["dimension"]} | '
            f'{v["primary_table"]["reuse"]["dsreg"]["128"]["product_product"]["mean_nmse"]:.5f} | '
            f'{v["actual"]["128"]["cubic_mean_nmse"]:.5f} | {v["actual"]["128"]["scratch_mean_nmse"]:.5f} | '
            f'{v["oracle"]["128"]["cubic_mean_nmse"]:.6f} | '
            f'{"Yes" if v["oracle_valid"] else "No"} |')
    invalid=[w for w,v in data['worlds'].items() if not v['oracle_valid']]
    if invalid:lines+=['','The fixed-budget true-factor diagnostic failed in '+', '.join(invalid)+
        '. Those bounded-readout comparisons are inconclusive as tests of representation learning; '
        'their errors are retained rather than excluded or repaired with extra training.']
    lines += ['', 'The actual-library column retains the treatment’s jointly trained mechanisms and original '
        'coordinate system. Target support chooses a program only. The supplied-factor column is a separate '
        'post-freeze diagnostic with the same learner budget; it is not image-based success. '
        'The scratch control fits mechanism weights using target support only. Its update/restart '
        'budget matches the source probe, while its label experience and FLOPs differ. '
        'Verified use of frozen bodies does not by itself establish a sample-efficiency advantage over scratch.','',
        f'At 128 support examples, {correct_cubics} of {total_cubics} cubic cases reuse the same body twice '
        f'on the correct physical factor triple and with the correct sign; {named_products} use a body '
        f'that meets the fixed product-like coefficient criterion. Mean actual-library NMSE is {actual_mean:.5f}. '
        f'Removing the used body and rerouting raises mean error to {removed_mean:.5f}. '
        'The necessity and accuracy checks remain separate: useful reuse does not excuse missing '
        'the 0.05 prediction-error target.','',
        '### Smaller support budget','',
        '| Dataset | Common DSReg readout NMSE at 32 | Original frozen library NMSE at 32 | Support-only scratch NMSE at 32 |',
        '|---|---:|---:|---:|']
    for w in worlds:
        v=data['worlds'][w]
        lines.append(f'| {w} | {v["primary_table"]["reuse"]["dsreg"]["32"]["product_product"]["mean_nmse"]:.5f} | '
                     f'{v["actual"]["32"]["cubic_mean_nmse"]:.5f} | {v["actual"]["32"]["scratch_mean_nmse"]:.5f} |')
    lines += ['',
        '## Prespecified checks','', '| Requirement | Outcome |','|---|---|']
    for name,passed in gates.items():lines.append(f'| {name.replace("_"," ")} | {"Pass" if passed else "Fail"} |')
    lines += ['', 'Complete per-task traces, support/query indices, body-removal and coordinate-deletion '
        'controls, affine/spline/linear/one-call competitors, noise response, factor matching, and source '
        'optimization/gradient diagnostics are in [grading.json](grading.json). '
        'A factor score alone never establishes reuse.','',
        '## Source optimization and actual encoder gradients','',
        '| Dataset | Reuse source validation NMSE | Still improving seeds | Median task to image gradient ratio initially | Ratio finally |',
        '|---|---:|---:|---:|---:|']
    for w in worlds:
        rs=[r for r in data['worlds'][w]['optimization'] if r['arm']=='reuse']
        lines.append(f'| {w} | {np.mean([r["final_source_validation_nmse"] for r in rs]):.5f} | '
                     f'{sum(r["still_improving"] for r in rs)}/3 | '
                     f'{np.median([r["gradient_windows"]["first"]["median_ratio"] for r in rs]):.4f} | '
                     f'{np.median([r["gradient_windows"]["last"]["median_ratio"] for r in rs]):.4f} |')
    lines += ['', 'These gradients are measured before clipping in the real source-stage runs. '
        'The first and last 1,000 updates are recorded by layer. The independent pre-run tests also '
        'isolated the reuse loss with the image loss set to zero and verified actual weight changes '
        'in every encoder layer, with none in the detached control. A declining validation curve '
        'does not prove convergence; no extra training was added based on these curves.','',
        '## What was held fixed','',
        'The common warm-up is 2,000 paired-image updates. Each source condition then receives 8,000 '
        'updates with the same image and source-example streams. Encoders are selected at the fixed final '
        'update. Fresh readouts use 600 updates and three restarts, selected only on source validation. '
        'All main predictions are frozen and hashed before private grading or the true-factor diagnostic.','',
        'The encoder receives complete images, no factor values, masks, assignments, formulas, or true '
        'count. Its width is estimated from training pixels. Source outcomes supervise the task loss. '
        'There is no next-step prediction or controlled world intervention. The models have two binary '
        'bilinear mechanisms with fixed units; this is a supplied arithmetic class, not arbitrary '
        'operator or causal discovery.','',
        'The datasets are three favorable synthetic texture renderers with independently varying Gaussian '
        'factors. Perception covers the same full state law; withheld targets are new computations and '
        'bindings, not unseen visual layouts. Three datasets do not establish broad population generality. '
        'DSReg’s conditional theorem is not assumed to survive the auxiliary encoder objective.','',
        'Encoder capacity, update counts, and observed labels are controlled. Head parameter counts and '
        'arithmetic work differ; the saved training files contain CPU/wall time and explicitly scoped '
        'FLOP estimates. No equal-FLOP claim is made. No failed seed is dropped.','',
        '## Audit and artifacts','',
        '- [Approved proposal](approved_proposal.md) and [pre-run implementation details](implementation_notes.md).',
        '- [Independent code audit](ENCODER_REUSE_IMPLEMENTATION_AUDIT.md) and '
        '[acceptance with actual gradient evidence](encoder_reuse_implementation_acceptance.json).',
        '- [Read-only data and real training-gradient audit](runtime_audit.md).',
        '- [Independent replay and scientific-gate audit](postrun_audit.md).',
        '- [Pinned manifest](manifest.json), [main freeze record](main_frozen.json), '
        '[full grading](grading.json), and [paired primary results](primary_results.csv).',
        '- Every world directory contains the public/private data separately, final encoder/head '
        'checkpoints, warm-up reference, code bases, transformations, predictions, scratch checkpoints, '
        'and the separate oracle diagnostic.','']
    (path/'REPORT.md').write_text('\n'.join(lines))
    print(path/'REPORT.md')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    report(p.parse_args().output)
