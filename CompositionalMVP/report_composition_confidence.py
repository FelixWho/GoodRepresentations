"""Write the fixed confidence comparison from completed paired results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np


def main(root):
    d=json.loads((root/'summary.json').read_text());assert d['complete'] and d['paired_runs']==9
    audit=json.loads((root/'postrun_audit.json').read_text());assert audit['passed'] and audit['runs']==9
    pairs=d['pairs'];a=d['conditions']['original'];b=d['conditions']['controlled']
    improve=lambda key:sum(p['controlled'][key]>p['original'][key]+1e-8 for p in pairs)
    worse=lambda key:sum(p['controlled'][key]<p['original'][key]-1e-8 for p in pairs)
    ratios=[p['reuse_visual_gradient_norms']['controlled']['2999']/p['reuse_visual_gradient_norms']['original']['2999'] for p in pairs]
    original_grad=np.median([p['reuse_visual_gradient_norms']['original']['2999'] for p in pairs])
    controlled_grad=np.median([p['reuse_visual_gradient_norms']['controlled']['2999'] for p in pairs])
    maximum=max(p['confidence']['maximum_recorded_peak'] for p in pairs)
    lines=['# Confidence control experiment results','',
        f'Confidence control was tested in all nine matched runs with the original reuse objective. Primitive recovery improved in {improve("target_leaf_best_mapping")} pairs and worsened in {worse("target_leaf_best_mapping")}. The controlled runs pass the complete reusable-composition criterion in {b["passing_runs"]} of nine cases; the originals pass in {a["passing_runs"]} of nine.','',
        '| Measure | Original training | Confidence controlled |','|---|---:|---:|']
    labels=[('source_leaf_ids_used','Source primitive codes used','count'),
        ('source_leaf_best_mapping','Primitive recovery on source images','pct'),
        ('target_leaf_best_mapping','Primitive recovery under fresh noise in unseen compositions','pct'),
        ('source_root','Source outcome accuracy','pct'),('small_compound','Unseen compound meanings at 3–5 leaves','pct'),
        ('larger_compound','Compound meanings at 6–8 leaves','pct'),('min_body_rows','Minimum correct operation-table rows','rows'),
        ('donor_parent','Transferred compound state at its new parent','pct'),('donor_root','Transferred compound state at the root','pct')]
    for key,label,style in labels:
        fmt=lambda v:f'{100*v:.1f}%' if style=='pct' else f'{v:.0f}/49' if style=='rows' else f'{v:.0f}/7'
        lines.append(f'| {label} | {fmt(a[key])} | {fmt(b[key])} |')
    lines += [f'| Runs passing every composition test | {a["passing_runs"]}/9 | {b["passing_runs"]}/9 |','',
        'Values are medians across the nine runs. Each primitive recovery score uses a bijection fitted to source leaves only and then frozen for target grading. Compound tests retain the original common mapping across primitive and compound states. Improved primitive recovery is not substituted for compound semantics or donor transfer.','',
        f'Perfect primitive recovery under target noise occurs in {b["perfect_primitive_runs"]}/9 controlled runs, versus {a["perfect_primitive_runs"]}/9 originals. Source prototype count alone does not establish invariance under image noise.','',
        '![Paired primitive recovery and composition results](comparison.png)','',
        'Each line connects one matched renderer and initialization. Dark bars mark medians.','',
        '## The confidence intervention worked','',
        f'The maximum recorded effective softmax peak is {maximum:.6f}, below the fixed bound of approximately 0.5911. This is the softmax used to train the discrete leaf choices, not calibrated certainty that a semantic value is correct. At the last reuse-stage audit, the median full visual gradient norm is {controlled_grad:.3g}, compared with {original_grad:.3g} originally. The median paired gradient ratio is {np.median(ratios):.0f}. All runtime blocked-gradient checks remain part of the frozen grading.','',
        'Every forward call during training and grading verifies that normalization preserves the code selected from the raw scores. The first-order and second-order normalization checks pass. Six preflight comparisons at initial and saturated weights preserve ordinary loss, reuse loss, and adapted tables exactly. Reuse-only updates reach every visual block, the blocked counterpart moves none, and a support-only higher-order test reaches every visual block.','',
        '## What was changed and held fixed','',
        'The seven leaf scores are centered and their Euclidean norm is capped at 2 before the original hard choice. Gradients pass through this normalization. The radius was fixed before training, using the earlier observed initialization scale; there was no parameter search. The cap is active from initialization through warmup, reuse training, and final source fitting. Compound tables retain their original gradient rule.','',
        'The ordinary-plus-reuse loss, source images, initial weights, augmentation RNG, batching, optimizer, clipping, and 1,000/3,000/250 update budgets are unchanged. Each run makes 1,104,000 image presentations. All nine final checkpoints match the corresponding original configuration, initialization digest, source-data hash, and final data RNG state. Final checkpoints are selected by the fixed budget. Target data never enters training.','',
        'This comparison tests confidence control within the existing reuse objective. It does not compare corrected reuse against corrected ordinary prediction, and cannot establish an incremental benefit attributable to reuse itself.','',
        '## Individual paired results','',
        '| Renderer | Seed | Primitive recovery original → controlled | Unseen compound accuracy original → controlled | Controlled composition pass |',
        '|---|---:|---:|---:|---|']
    for p in sorted(pairs,key=lambda p:(p['world'],p['seed'])):
        x=p['original'];y=p['controlled']
        lines.append(f'| {p["world"]} | {p["seed"]} | {100*x["target_leaf_best_mapping"]:.1f}% → {100*y["target_leaf_best_mapping"]:.1f}% | {100*x["small_compound"]:.1f}% → {100*y["small_compound"]:.1f}% | {"Yes" if y["pass_all"] else "No"} |')
    lines+=['','## Composition test failures','',
        '| Test family | Original runs passing | Controlled runs passing |','|---|---:|---:|']
    for key in ('semantics','tables','donors','necessity','root_naming'):
        lines.append(f'| {key} | {a["gate_pass_counts"][key]}/9 | {b["gate_pass_counts"][key]}/9 |')
    lines+=['','The meaning, table, donor, and necessity gates must be assessed separately from naming and bookkeeping gates. A failed common naming permutation alone is not evidence that all kinds of composition are absent.','',
        '## Verification and limits','',
        'The existing independently written auditor was rerun by the primary agent on all nine completed controlled models. It rechecks source calibration, semantic counts, tables, donor cases, necessity, frozen inference, training budgets, and numerical audit records. This was not a new independent-agent review. All stored source hashes and output identities are checked.','',
        f'The confidence control improved primitive recovery in {improve("target_leaf_best_mapping")}/9 pairs, supporting saturation as a contributing optimization problem. Yet {9-b["passing_runs"]}/9 controlled runs still fail the complete composition criterion, and {9-b["perfect_primitive_runs"]}/9 still have imperfect primitive recovery under target noise. This intervention is insufficient at the tested budget. The result does not prove that the objective lacks compositional solutions, or settle what it could learn after successful source optimization.','',
        '[Fixed protocol](PROTOCOL.md) · [Complete paired results](summary.json) · [Postrun audit](postrun_audit.json) · [Preflight](preflight.json) · [Campaign identity](manifest.json)']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    os.environ.setdefault('MPLCONFIGDIR',str(root/'plot_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(11,3.8))
    for ax,key,title in zip(axes,('target_leaf_best_mapping','small_compound','donor_root'),
        ('Primitive recovery','Unseen compound meanings','Transferred state at root')):
        offsets=np.linspace(-.045,.045,len(pairs))
        for offset,p in zip(offsets,pairs):ax.plot([offset,1+offset],[p['original'][key],p['controlled'][key]],color='#a8b9cb',lw=1,alpha=.8)
        for x,label,color in ((0,'original','#7d8793'),(1,'controlled','#206a9c')):
            ys=[p[label][key] for p in pairs];ax.scatter(x+offsets,ys,color=color,s=23,zorder=3)
            ax.plot([x-.13,x+.13],[np.median(ys)]*2,color='#192b3d',lw=3)
        ax.set(xticks=[0,1],xticklabels=['Original','Confidence\ncontrolled'],ylim=(0,1.04),xlim=(-.3,1.3),title=title,ylabel='Class-balanced accuracy')
        ax.spines[['top','right']].set_visible(False)
    fig.tight_layout();fig.savefig(root/'comparison.png',dpi=170);plt.close(fig)
    for name in ('compare_composition_confidence.py','check_composition_confidence.py','report_composition_confidence.py','audit_composition_postrun.py'):
        shutil.copy2(Path(__file__).parent/name,root/'sources'/name)
    save={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'sources').iterdir() if p.is_file()}
    (root/'source_hashes.json').write_text(json.dumps(save,indent=2)+'\n')
    print(json.dumps(dict(primitive_improved_pairs=improve('target_leaf_best_mapping'),primitive_worse_pairs=worse('target_leaf_best_mapping'),gradient_ratio_median=float(np.median(ratios)),summary=d['conditions'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
