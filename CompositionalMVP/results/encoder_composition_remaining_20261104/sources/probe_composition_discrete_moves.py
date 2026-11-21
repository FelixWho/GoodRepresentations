"""Check discrete code changes against the surrogate, on source episodes only."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import composition_core as core
from composition_confidence_control import ConfidenceEncoder,controlled_logits
from composition_train import Config,training_batches


def run(original,parent,output):
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False;rows=[]
    for wi in range(3):
        world=original/f'world_{wi}';corpus=core.PublicCorpus(world/'public_source.npz')
        proto=np.unique(corpus.groups[0].patches.reshape(-1,24,8),axis=0)
        pt=torch.from_numpy(proto).float().unsqueeze(1)/255
        batches=[training_batches(corpus,np.random.default_rng(2026110410+wi*10+j),'main',j,Config()) for j in range(8)]
        def indices(batch):
            x=batch.patches.reshape(-1,192).astype(float);p=proto.reshape(7,192).astype(float)
            return torch.from_numpy((np.square(x).sum(1)[:,None]+np.square(p).sum(1)[None,:]-2*x@p.T).argmin(1))
        indexed=[[(b,indices(b)) for b in bs] for bs in batches]
        for seed in (17,29,43):
            model=ConfidenceEncoder(seed);state=torch.load(parent/f'world_{wi}'/f'reuse_seed{seed}'/'final.pt',weights_only=False)
            model.load_state_dict(state['model']);before=core.digest(model)
            with torch.no_grad():base=core.VisualEncoder.local_logits(model,pt)
            current=base.argmax(-1).tolist();episodes=[]
            def loss_for(local,episode):
                states=core.hard(controlled_logits(local));encoded=[]
                for b,idx in episode:
                    encoded.append(core.EncodedBatch(b.layout,states[idx].reshape(len(b.labels),b.layout.nleaves,7),torch.from_numpy(b.labels),torch.from_numpy(b.weights)))
                return core.objective(model,encoded,'reuse')[0]
            for eid,episode in enumerate(indexed):
                local=base.detach().clone().requires_grad_(True);loss=loss_for(local,episode)
                (gradient,)=torch.autograd.grad(loss,local);baseline=float(loss.detach());moves=[]
                for value in range(7):
                    for dest in range(7):
                        if dest==current[value]:continue
                        alt=base.clone();delta=float(base[value].max()-base[value,dest]+.01);alt[value,dest]+=delta
                        exact=float(loss_for(alt,episode).detach())-baseline
                        predicted=float(gradient[value,dest])*delta
                        moves.append(dict(prototype=value,destination=dest,exact_delta=exact,surrogate_direction=predicted,unused_destination=dest not in current))
                episodes.append(dict(index=eid,baseline_loss=baseline,moves=moves))
            assert core.digest(model)==before
            row=dict(world=wi,seed=seed,source_prototype_codes=current,episodes=episodes)
            allmoves=[m for e in episodes for m in e['moves']]
            better=[m for m in allmoves if m['exact_delta'] < -1e-6]
            row['summary']=dict(moves=len(allmoves),improving=len(better),improving_predicted_worse=sum(m['surrogate_direction']>1e-10 for m in better),
                improving_predicted_better=sum(m['surrogate_direction'] < -1e-10 for m in better),
                improving_splits_to_unused=sum(m['unused_destination'] for m in better),
                episodes_with_improving_move=sum(any(m['exact_delta'] < -1e-6 for m in e['moves']) for e in episodes),
                largest_loss_reduction=max([-m['exact_delta'] for m in better],default=0))
            rows.append(row);(output/'discrete_moves.json').write_text(json.dumps(dict(complete=len(rows)==9,rows=rows,
                scope='Unaugmented prototypes on fixed sampled source episodes; finite directions are not infinitesimal derivatives and are not updates to deployed models.'),indent=2)+'\n')
            print(json.dumps(dict(world=wi,seed=seed,**row['summary'])),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--parent',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.original,a.parent,a.output)
