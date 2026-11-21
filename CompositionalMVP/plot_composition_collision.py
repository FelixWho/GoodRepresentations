"""Posthoc illustration of an existing-source collision; no model fitting."""
from pathlib import Path
import argparse
import json
import os
import numpy as np

def plot(root):
    root=Path(root)
    data=json.loads((root/'posthoc_source_diagnostics.json').read_text())
    row=next(r for r in data['rows'] if r['world']==0 and r['condition']=='reuse' and r['seed']==17)
    witness=row['collision_witness'];group=witness['public_source_id'];ids=witness['rows']
    world=root/'world_0';run=world/'reuse_seed17'
    with np.load(world/'public_source.npz') as public,np.load(run/'frozen_predictions.npz') as predictions:
        images=public[f'x_{group}'][ids];labels=public[f'y_{group}'][ids]
        codes=predictions[f'source_{group}'][ids]
    assert np.array_equal(codes[0],codes[1]) and labels[0]!=labels[1]
    assert not np.array_equal(images[0],images[1])
    changed=np.argwhere(images[0]!=images[1]);lo=changed.min(0);hi=changed.max(0)
    os.environ.setdefault('MPLCONFIGDIR',str(root/'plot_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig,axes=plt.subplots(2,1,figsize=(9,4.2))
    for ax,image,label,index in zip(axes,images,labels,ids):
        ax.imshow(image,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
        ax.add_patch(Rectangle((lo[1]-.75,lo[0]-.75),hi[1]-lo[1]+1.5,hi[0]-lo[0]+1.5,
                               fill=False,edgecolor='#efb13c',linewidth=1.8))
        ax.set_title(f'Existing source image {index}: observed outcome {label}',fontsize=11,loc='left')
        ax.set_axis_off()
    fig.suptitle('Different observations, identical exposed representations',fontsize=13)
    fig.text(.5,.035,'Same full node-code vector: '+str(codes[0].tolist()),ha='center',family='monospace',fontsize=11)
    fig.tight_layout(rect=(0,.08,1,.94));fig.savefig(root/'source_collision.png',dpi=170);plt.close(fig)
    (root/'source_collision_figure.json').write_text(json.dumps(dict(posthoc=True,world=0,condition='reuse',seed=17,
        public_source_id=group,rows=ids,observed_outcomes=labels.tolist(),complete_exposed_codes=codes.tolist(),
        same_visible_layout=True,purpose='Illustration only; unchanged primary criteria and no new training'),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();plot(a.root)
