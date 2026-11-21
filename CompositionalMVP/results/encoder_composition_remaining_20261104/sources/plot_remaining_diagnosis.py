"""Render frozen comparison metrics; no model fitting."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent/'results/encoder_composition_remaining_20261104'
d=json.loads((ROOT/'summary.json').read_text())
exact=json.loads((ROOT/'exact_audit.json').read_text())['rows']
modes=('baseline','long','free','bijective','exact')
labels=('Baseline\nCNN','Longer\ntraining','Merging\nallowed','Merging\nforbidden','Finite\nsource fit')
colors=('#4b6175','#377dac','#aa7354','#7958a4','#2d8870')
fig,axes=plt.subplots(1,3,figsize=(15,5.9),sharey=True)
for ax,key,title in zip(axes,('target_leaf_best_mapping','small_compound','donor_root'),
                        ('Primitive recovery','Unseen compound meanings','Transferred-state root accuracy')):
    for x,mode,color in zip(range(5),modes,colors):
        if mode=='baseline':
            rows=sorted((r for r in d['rows'] if r['mode']=='long'),key=lambda r:(r['world'],r['seed']))
            values=[r['baseline'][key]*100 for r in rows]
        elif mode=='exact':values=[r['metrics'][key]*100 for r in exact]
        else:
            rows=sorted((r for r in d['rows'] if r['mode']==mode),key=lambda r:(r['world'],r['seed']))
            values=[r['metrics'][key]*100 for r in rows]
        offsets=np.linspace(-.14,.14,len(values))
        ax.scatter(x+offsets,values,color=color,s=28,alpha=.65,marker='*' if mode=='exact' else 'o',zorder=3)
        median=np.median(values)
        ax.plot([x-.23,x+.23],[median,median],color=color,lw=3,zorder=4)
        ax.text(x,median+4,f'{median:.1f}%',ha='center',fontsize=10,color=color,fontweight='bold')
    ax.axvline(3.5,color='#a8afb6',lw=.8,ls='--')
    ax.set_xticks(range(5),labels,fontsize=9)
    ax.set_ylim(0,112);ax.set_xlim(-.5,4.5)
    ax.set_yticks(range(0,101,20));ax.grid(axis='y',alpha=.17)
    ax.set_title(title,fontsize=12,pad=14)
    for side in ('top','right'):ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#d1d5da');ax.spines['left'].set_color('#d1d5da')
axes[0].set_ylabel('Balanced accuracy (%)',fontsize=11)
fig.suptitle('Preserving primitives alone does not produce reusable compositions',fontsize=16,y=.98)
fig.text(.5,.91,'Dots: individual runs. Lines: medians. The finite source fits are a separate diagnostic.',ha='center',fontsize=10,color='#47515b')
fig.text(.045,.07,'Four gradient conditions: nine runs each. Full composition passes: 0/9 in each condition. Finite source fits: 3/3 passes.',fontsize=10)
fig.text(.045,.025,'The two merging controls use anonymous glyph prototypes. The finite solver uses the same CNN; no primitive labels or operation formulas are supplied.',fontsize=9,color='#47515b')
fig.subplots_adjust(left=.055,right=.985,top=.81,bottom=.22,wspace=.10)
fig.savefig(ROOT/'comparison.png',dpi=170,facecolor='white')
fig.savefig(ROOT/'comparison.pdf',facecolor='white')
plt.close(fig)
