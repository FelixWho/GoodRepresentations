"""Fit the existing CNN/tables by finite constraints from PUBLIC source only.

No latent values, operation meanings, private generator, or target data are
read. This specialized solver exploits the complete observed three-leaf
families and seven-state interface. It is a diagnostic, not a general learner.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np
import torch
import composition_core as core
from composition_confidence_control import ConfidenceEncoder


def solve(source,output):
    start=time.monotonic();output.mkdir(parents=True,exist_ok=True)
    corpus=core.PublicCorpus(source)
    proto=np.unique(corpus.groups[0].patches.reshape(-1,24,8),axis=0)
    assert len(proto)==7;lookup={x.tobytes():i for i,x in enumerate(proto)}
    ids=[np.array([lookup[p.tobytes()] for p in g.patches.reshape(-1,24,8)]).reshape(len(g.labels),g.layout.nleaves) for g in corpus.groups]
    tensors={}
    for g,pids in zip(corpus.groups,ids):
        if g.layout.nleaves!=3:continue
        root=g.layout.nodes[-1];left=g.layout.nodes[root.left];right=g.layout.nodes[root.right]
        assert left.op>=0 and right.op<0 and left.op!=root.op
        assert len(np.unique(pids,axis=0))==343
        tensor=np.full((7,7,7),-1,dtype=int);tensor[tuple(pids.T)]=g.labels
        assert (tensor>=0).all();tensors[root.op]=tensor
    assert set(tensors)=={0,1}
    partitions={};contexts={}
    for child_op in (0,1):
        signatures,classes=np.unique(tensors[1-child_op].reshape(49,7),axis=0,return_inverse=True)
        assert len(signatures)==7
        partitions[child_op]=classes.reshape(7,7);contexts[child_op]=signatures
    latin=[op for op in (0,1) if all(len(set(row.tolist()))==7 for row in partitions[op])]
    assert len(latin)==1
    a=latin[0];b=1-a;qa=partitions[a];qb=partitions[b]
    va=contexts[a];vb=contexts[b]
    candidates=[];survivors=[];attempts=0
    def evaluate(pids,layout,rho,tables):
        states=[]
        for node in layout.nodes:
            states.append(rho[pids[:,node.leaf]] if node.op<0 else tables[node.op,states[node.left],states[node.right]])
        return states[-1]
    for anchor in range(7):
        alpha=np.empty(7,dtype=int);alpha[qa[anchor]]=vb[0]
        assert len(set(alpha.tolist()))==7
        tau=[]
        for signature in vb:
            matching=np.flatnonzero((alpha[qa]==signature).all(1))
            assert len(matching)==1;tau.append(int(matching[0]))
        tau=np.array(tau)
        for perm in itertools.permutations(range(7)):
            attempts+=1;rho=np.array(perm);inv=np.argsort(rho);beta=rho[tau]
            if not np.array_equal(beta[qb[inv[alpha]]],va):continue
            tables=np.empty((2,7,7),dtype=int)
            tables[a,rho[:,None],rho[None,:]]=alpha[qa]
            tables[b,rho[:,None],rho[None,:]]=beta[qb]
            for op in (0,1):
                x,y,z=np.indices((7,7,7))
                pred=tables[op,tables[1-op,rho[x],rho[y]],rho[z]]
                assert np.array_equal(pred,tensors[op])
            candidates.append(dict(anchor=anchor,permutation=list(perm)))
            if all(np.array_equal(evaluate(pids,g.layout,rho,tables),g.labels) for g,pids in zip(corpus.groups,ids)):
                survivors.append((rho,tables))
    assert len(survivors)==1
    rho,tables=survivors[0]
    # Realize the discovered solution in the ORIGINAL CNN architecture. These
    # prototype labels and operation tables were inferred from public outcomes.
    model=ConfidenceEncoder(17)
    with torch.no_grad():
        for p in model.parameters():p.zero_()
        model.conv1.weight[0,0,1,1]=1;model.conv2.weight[0,0,1,1]=1
        mu=torch.from_numpy(proto).float().reshape(7,-1)/255
        for index,code in enumerate(rho):
            model.output.weight[int(code),:192]=16*mu[index]
            model.output.bias[int(code)]=-8*mu[index].square().sum()
        for op in (0,1):
            for left in range(7):
                for right in range(7):model.bodies[op,left,right,int(tables[op,left,right])]=12
    torch.save(dict(model=model.state_dict(),seed=17,fit_kind='public_source_constraint_search',parser=corpus.parser.as_json()),output/'model.pt')
    result=dict(complete=True,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),solver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        candidates_checked=attempts,three_leaf_candidates=len(candidates),all_source_solutions=len(survivors),
        learned_prototype_codes=rho.tolist(),learned_tables=tables.tolist(),source_examples=sum(len(g.labels) for g in corpus.groups),
        primitive_labels_supplied=False,operation_formulas_supplied=False,targets_read=False,
        elapsed_seconds=time.monotonic()-start,model_digest=core.digest(model),model_sha256=hashlib.sha256((output/'model.pt').read_bytes()).hexdigest())
    (output/'fit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);torch.backends.mkldnn.enabled=False;solve(a.source,a.output)
