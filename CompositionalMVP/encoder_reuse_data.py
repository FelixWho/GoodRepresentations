"""PRIVATE generator for the approved encoder-reuse experiment.

Learner processes do not import this module. Preparation writes observation
and private grading archives separately, never returns hidden values to them.
"""
import itertools
import json
from pathlib import Path
import numpy as np


SOURCE_BINDINGS = {
    3: ([(0,1,2),(0,2,1),(1,2,0)], [(0,1,2),(0,2,1),(1,2,0)]),
    4: ([(0,1,2),(0,2,3),(1,3,0)], [(0,1,2),(1,2,3),(0,3,2)]),
    5: ([(0,1,2),(1,3,4),(2,4,0)], [(0,3,4),(1,2,3),(0,2,4)]),
}


def programs(n):
    source = [(kind, v) for kind, group in zip(('sum_product','product_sum'), SOURCE_BINDINGS[n]) for v in group]
    triples = list(itertools.combinations(range(n), 3))
    target = [('product_product', t) for t in triples]+[('sum_sum', t) for t in triples]
    for kind in ('sum_product','product_sum'):
        possible = [(i,j,k) for i,j in itertools.combinations(range(n), 2) for k in range(n) if k not in (i,j)]
        used = {v for name,v in source if name == kind}
        target += [(kind, v) for v in sorted(set(possible)-used)[:6]]
    return source, target


def polynomial(kind, v):
    """Canonical monomial coefficients, generator/grader use only."""
    i,j,k = v
    if kind == 'product_product': terms = [(tuple(sorted(v)), 1.)]
    elif kind == 'sum_sum': terms = [((i,),.5), ((j,),.5), ((k,),1/np.sqrt(2))]
    elif kind == 'sum_product': terms = [(tuple(sorted((i,j))),1/np.sqrt(2)), ((k,),1/np.sqrt(2))]
    elif kind == 'product_sum': terms = [(tuple(sorted((i,k))),1/np.sqrt(2)), (tuple(sorted((j,k))),1/np.sqrt(2))]
    else: raise ValueError(kind)
    return tuple(sorted(terms))


def outcome(z, kind, v):
    result = np.zeros(len(z))
    for monomial, coefficient in polynomial(kind, v):
        result += coefficient*np.prod(z[:,monomial], axis=1)
    return result[:,None].astype(np.float32)


class Renderer:
    def __init__(self, n, seed):
        self.n = n
        yy, xx = np.meshgrid(np.linspace(-1,1,24), np.linspace(-1,1,24), indexing='ij')
        masks = [np.ones_like(xx)]
        for i in range(n-1):
            angle = 2*np.pi*i/(n-1)
            cx, cy = .25*np.cos(angle), .25*np.sin(angle)
            a = np.cos(angle)*(xx-cx)+np.sin(angle)*(yy-cy)
            b = -np.sin(angle)*(xx-cx)+np.cos(angle)*(yy-cy)
            t = 1-(a/.95)**2-(b/.70)**2
            masks.append(np.where(t>0, np.exp(-.12/np.maximum(t,1e-12)), 0.))
        self.masks = np.stack(masks,-1).reshape(-1,n)
        self.background = (.12*np.sin(3*xx)*np.cos(2*yy)).ravel()
        for attempt in range(100):
            used_seed = seed+attempt
            rng = np.random.default_rng(used_seed)
            aa,bb,cc = [],[],[]
            for i in range(n):
                phase = rng.uniform(-np.pi,np.pi)
                pattern = .7*np.sin((i+1.3)*np.pi*xx+.8*np.pi*yy+phase)+.5*np.cos(.7*np.pi*xx-(i+.8)*np.pi*yy)
                ai = self.masks[:,i]*(pattern.ravel()+rng.normal(scale=.15,size=576))
                bi = self.masks[:,i]*rng.normal(size=576)
                ci = self.masks[:,i]*rng.normal(size=576)
                aa.append(ai*14.4/np.linalg.norm(ai))
                bb.append(bi*1.728/np.linalg.norm(bi))
                cc.append(ci*1.152/np.linalg.norm(ci))
            self.a,self.b,self.c = [np.stack(v,1) for v in (aa,bb,cc)]
            margin = np.linalg.svd(self.a,compute_uv=False)[-1]-np.linalg.norm(self.b,2)-1.3*np.linalg.norm(self.c,2)
            distinct = len(set(map(tuple,(self.masks>0).T))) == n
            if margin>0 and distinct:
                self.info = dict(initial_seed=seed,used_seed=used_seed,attempt=attempt,injectivity_margin=float(margin),
                                 distinct_footprints=distinct)
                break
        else: raise RuntimeError('No renderer satisfying prescribed structural conditions')

    def render(self,z):
        # Chunk to avoid >GB intermediates; the pixel map is unchanged.
        out = []
        for q in np.array_split(z,max(1,int(np.ceil(len(z)/2048)))):
            r = self.background+q@self.a.T+np.tanh(q)@self.b.T+np.sin(1.3*q)@self.c.T
            out.append((.5+.45*np.tanh(r/2)).astype(np.float32).reshape(-1,1,24,24))
        return np.concatenate(out)


def prepare_world(path, index):
    path=Path(path); path.mkdir(parents=True,exist_ok=False)
    n = (3,4,5)[index]
    r = Renderer(n,731+index)
    rng = np.random.default_rng(20261103+index)
    public,private = {},{}
    for split, count in (('train',16384),('val',2048)):
        parent=rng.normal(size=(count,n))
        for view in ('a','b'):
            z=.9*parent+np.sqrt(1-.9**2)*rng.normal(size=(count,n))
            public[f'{split}_{view}']=r.render(z); private[f'{split}_{view}']=z
    for split,count in (('calibration',4096),('test',2048)):
        z=rng.normal(size=(count,n))
        public[split]=r.render(z); private[split]=z
    source,target=programs(n)
    source_poly={polynomial(*p) for p in source}
    assert len(source_poly)==6 and not any(polynomial(*p) in source_poly for p in target)
    for family,specs in (('source',source),('target',target)):
        for i,(kind,v) in enumerate(specs):
            for split,count in ((('train',1024),('val',512)) if family=='source' else (('evaluation',1024),)):
                z=rng.normal(size=(count,n)); key=f'{family}_{i:02d}_{split}'
                public[key+'_images']=r.render(z)
                public[key+'_outcomes']=outcome(z,kind,v)
                private[key]=z
    np.savez(path/'observations.npz',**public)
    np.savez(path/'grading_only.npz',**private,a=r.a,b=r.b,c=r.c,masks=r.masks,background=r.background)
    (path/'grading_only_programs.json').write_text(json.dumps(dict(source=source,target=target,renderer=r.info),indent=2))
    (path/'data_manifest.json').write_text(json.dumps(dict(image_shape=[1,24,24],source_tasks=6,
        target_tasks=len(target),paired_parent_coefficient=.9,learner_inputs='images,pair membership,opaque task IDs,outcomes',
        latent_values_supplied=False,latent_count_supplied=False,formula_supplied=False),indent=2))
