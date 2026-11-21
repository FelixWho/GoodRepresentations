"""Reproduce the preflight for the unchanged-objective confidence amendment."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.autograd import gradcheck,gradgradcheck
import composition_core as core
import composition_train as train
from composition_confidence_control import ConfidenceEncoder,controlled_logits


def check(original,output):
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False;torch.manual_seed(20261104)
    x=(torch.randn(5,7,dtype=torch.double)*4).requires_grad_()
    assert gradcheck(controlled_logits,(x,)) and gradgradcheck(controlled_logits,(x,))
    rows=[]
    for world in range(3):
        corpus=core.PublicCorpus(original/f'world_{world}'/'public_source.npz')
        raw=train.training_batches(corpus,np.random.default_rng(11004+world),'main',world,train.Config())
        for state in ('initial','final'):
            a=core.VisualEncoder(17);b=ConfidenceEncoder(17)
            if state=='final':
                a.load_state_dict(torch.load(original/f'world_{world}'/'reuse_seed17'/'final.pt',weights_only=False)['model'])
            b.load_state_dict(a.state_dict());ea=core.encode_batches(a,raw);eb=core.encode_batches(b,raw)
            assert all(torch.equal(x.states,y.states) for x,y in zip(ea,eb))
            la,oa,ra=core.objective(a,ea,'reuse');lb,ob,rb=core.objective(b,eb,'reuse')
            _,fa=core.reuse_loss(a,ea);_,fb=core.reuse_loss(b,eb)
            assert torch.equal(fa,fb)
            assert all(torch.equal(x,y) for x,y in ((la,lb),(oa,ob),(ra,rb)))
            gradients=torch.autograd.grad(lb,tuple(b.parameters()))
            assert all(torch.isfinite(g).all() for g in gradients)
            audit=core.reuse_update_audit(b,raw)
            assert all(v['gradient_norm']>0 and v['update_norm']>0 for k,v in audit['active']['parameters'].items() if k!='bodies')
            assert all(v['grad_is_none'] and v['update_norm']==0 for k,v in audit['blocked']['parameters'].items() if k!='bodies')
            rows.append(dict(world=world,checkpoint=state,loss=float(lb.detach()),audit=audit))
    result=dict(passed=True,gradcheck=True,gradgradcheck=True,exact_forward_and_objective_comparisons=6,rows=rows)
    if output.exists():
        old=json.loads(output.read_text());assert old==result
    else:output.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: exact losses/inner tables, hard codes, higher derivatives, active and blocked encoder updates.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();check(args.original,args.output)
