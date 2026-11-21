"""Finite verification accompanying the zero-source-error algebra argument."""
import itertools
import json
from pathlib import Path
import numpy as np


def run(original,output):
    # Any perfect model must have bijective leaf map rho and maps alpha/beta
    # for sums/products. The first complete three-leaf family forces
    # alpha(u)=u-t and beta(u)=rho(u+t). Enumerate all remaining possibilities.
    triples=np.array(list(itertools.product(range(7),repeat=3)))
    quads=np.array(list(itertools.product(range(7),repeat=4)))
    survivors=[];after_sum4=[];after_product4=[]
    a,b=np.indices((7,7))
    for perm in itertools.permutations(range(7)):
        rho=np.array(perm);inv=np.argsort(rho)
        for t in range(7):
            alpha=(np.arange(7)-t)%7;beta=rho[(np.arange(7)+t)%7]
            add=alpha[(inv[:,None]+inv[None,:])%7]
            mul=beta[(inv[:,None]*inv[None,:])%7]
            x,y,z=rho[triples].T
            if not np.array_equal(add[mul[x,y],z],(triples[:,0]*triples[:,1]+triples[:,2])%7):continue
            if not np.array_equal(mul[add[x,y],z],((triples[:,0]+triples[:,1])*triples[:,2])%7):continue
            record=dict(rho=list(perm),t=t);survivors.append(record)
            x,y,z,w=rho[quads].T
            if not np.array_equal(add[mul[x,y],mul[z,w]],(quads[:,0]*quads[:,1]+quads[:,2]*quads[:,3])%7):continue
            after_sum4.append(record)
            if not np.array_equal(mul[add[x,y],add[z,w]],((quads[:,0]+quads[:,1])*(quads[:,2]+quads[:,3]))%7):continue
            after_product4.append(record)
            assert np.array_equal(rho,np.arange(7)) and np.array_equal(add,(a+b)%7) and np.array_equal(mul,(a*b)%7)
    assert len(survivors)==12 and len(after_sum4)==6 and len(after_product4)==1
    worlds=[]
    for wi in range(3):
        world=original/f'world_{wi}'
        meta=json.loads((world/'private_source.json').read_text())
        with np.load(world/'private_source.npz') as truth:
            three=[];four=[];actual=[]
            for m in meta:
                nodes=m['nodes'];leaf=[j for j,n in enumerate(nodes) if n['op'] is None]
                values=truth[f'v_{m["public_id"]}'];v=values[:,leaf]
                if len(leaf)==3:
                    assert len(np.unique(v,axis=0))==343;three.append(m['tree'][0])
                if len(leaf)==4 and m['tree'][1] is not None and m['tree'][2] is not None:
                    four.append(m['tree'][0]);assert (values[:,-1]!=0).any()
                    actual.append((m['tree'][0],v,values[:,-1]))
            assert set(three)==set(four)=={'S','P'}
            passed=[]
            for rec in survivors:
                rho=np.array(rec['rho']);inv=np.argsort(rho);t=rec['t']
                alpha=(np.arange(7)-t)%7;beta=rho[(np.arange(7)+t)%7]
                add=alpha[(inv[:,None]+inv[None,:])%7];mul=beta[(inv[:,None]*inv[None,:])%7]
                if all(np.array_equal(add[mul[rho[v[:,0]],rho[v[:,1]]],mul[rho[v[:,2]],rho[v[:,3]]]] if op=='S'
                    else mul[add[rho[v[:,0]],rho[v[:,1]]],add[rho[v[:,2]],rho[v[:,3]]]],y) for op,v,y in actual):passed.append(rec)
            assert passed==after_product4
            worlds.append(dict(world=wi,complete_three_leaf_families=2,observed_four_leaf_constraints_identify_unique_solution=True))
    result=dict(passed=True,candidates=5040*7,three_leaf_survivors=survivors,
        after_sum_of_products=after_sum4,after_product_of_sums=after_product4,worlds=worlds,
        qualification='Enumeration verifies the algebraic reduction in the accompanying proof. Assumes deterministic local seven-state leaves, two shared seven-state tables, exact parser, fixed root naming, and perfect classification on the finite source corpus; not a guarantee of optimization or general image disentanglement.')
    (output/'identifiability.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,candidates=35280,survivors_by_stage=[12,6,1])))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.original,a.output)
