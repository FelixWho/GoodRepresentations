"""Private visual-algebra generator. Never imported by the training worker."""
from __future__ import annotations
import hashlib
import itertools
import json
from functools import lru_cache
from pathlib import Path
import numpy as np

APPROVED_HASH = '38b496c2ac874202894d4e87a3c1d690ea7527d93c9795493d60b836742ea6f3'
SOURCE = (
    ('S', ('P', None, None), None),
    ('P', ('S', None, None), None),
    ('S', ('P', None, None), ('P', None, None)),
    ('P', ('S', None, None), ('S', None, None)),
    ('S', ('P', ('S', None, None), None), None),
    ('P', ('S', ('P', None, None), None), None),
    ('S', ('P', ('S', None, None), None), ('P', None, None)),
    ('P', ('S', ('P', None, None), None), ('S', None, None)),
)
SHAPES = {
    'A': [[1,1],[1,1],[1,1],[1,1]],
    'S': [[1,1],[1,0],[1,1],[1,0]],
    'P': [[1,1],[0,1],[1,1],[0,1]],
    'L': [[1],[1],[1],[0]], 'R': [[0],[1],[1],[1]],
}

def canonical(tree):
    return 'v' if tree is None else f'{tree[0]}({canonical(tree[1])},{canonical(tree[2])})'

def leaves(tree):
    return 1 if tree is None else leaves(tree[1])+leaves(tree[2])

@lru_cache(None)
def patterns(n):
    if n == 1: return (None,)
    return tuple((k,a,b) for i in range(1,n) for a in patterns(i)
                 for b in patterns(n-i) for k in ('S','P'))

def identical_edge(tree):
    if tree is None: return False
    return any(c is not None and (c[0] == tree[0] or identical_edge(c)) for c in tree[1:])

def target_manifest(path):
    """Pin target patterns independently of all learned outcomes."""
    rng = np.random.default_rng(20261130)
    source_names = set(map(canonical, SOURCE))
    selected = [p for n in (3,4,5) for p in patterns(n) if canonical(p) not in source_names]
    for n in (6,7,8):
        pool = patterns(n)
        for op in ('S','P'):
            ids = [i for i,p in enumerate(pool) if p[0] == op]
            selected.extend(pool[i] for i in rng.choice(ids,32,replace=False))
    result = {'seed':20261130, 'source':[canonical(p) for p in SOURCE],
              'targets':[{'index':i,'tree':p,'name':canonical(p),'leaves':leaves(p),
                          'same_body_edge':identical_edge(p)} for i,p in enumerate(selected)]}
    content = json.dumps(result, sort_keys=True, indent=2)+'\n'
    path = Path(path)
    if path.exists() and path.read_text() != content:
        raise ValueError('Pinned target manifest changed')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(content)
    return result

def glyphs(seed):
    rng=np.random.default_rng(seed); values=[]
    while len(values)<7:
        g=np.zeros((24,8),dtype=np.uint8)
        for row in (4,8,12,16):
            for col in (0,4):
                block=np.full(16,64,dtype=np.uint8)
                block[rng.choice(16,8,replace=False)]=192
                g[row:row+4,col:col+4]=block.reshape(4,4)
        if not any(np.array_equal(g,x) for x in values): values.append(g)
    fixed={}
    for name,shape in SHAPES.items():
        coarse=np.pad(np.array(shape,dtype=np.uint8),((1,1),(0,0)))
        fixed[name]=np.repeat(np.repeat(coarse,4,0),4,1)*128
    return np.stack(values),fixed

def augment(images,rng):
    """Exact zero-sum uint8 noise, supporting arbitrary leading dimensions."""
    shape=images.shape; h,w=shape[-2:]
    assert h%4 == 0 and w%4 == 0
    flat=images.reshape(-1,h//4,4,w//4,4).transpose(0,1,3,2,4)
    blocks=flat.reshape(-1,16).astype(np.int16)
    ids=np.flatnonzero(blocks.sum(1)>0)
    perms=rng.permuted(np.broadcast_to(np.arange(16),(len(ids),16)),axis=1)
    noise=np.zeros((len(ids),16),dtype=np.int16)
    amplitudes=rng.integers(0,9,(len(ids),8),dtype=np.int16)
    np.put_along_axis(noise,perms[:,::2],amplitudes,axis=1)
    np.put_along_axis(noise,perms[:,1::2],-amplitudes,axis=1)
    blocks[ids]+=noise
    if blocks.min()<0 or blocks.max()>255: raise ValueError('Noise overflow')
    return blocks.reshape(-1,h//4,w//4,4,4).transpose(0,1,3,2,4).reshape(shape).astype(np.uint8)

def tokens_and_nodes(tree):
    tokens=[]; nodes=[]; leaf_index=0; cursor=4
    def emit(name):
        nonlocal cursor
        width=4 if name in ('L','R') else 8
        start=cursor; tokens.append((name,start,width)); cursor+=width+4
        return start,cursor-4
    def visit(p,depth):
        nonlocal leaf_index
        if p is None:
            start,end=emit('A'); idx=len(nodes)
            nodes.append(dict(span=[start,end],op=None,left=-1,right=-1,leaf=leaf_index,depth=depth))
            leaf_index+=1; return idx
        start,_=emit('L'); l=visit(p[1],depth+1); emit(p[0]); r=visit(p[2],depth+1)
        _,end=emit('R'); idx=len(nodes)
        nodes.append(dict(span=[start,end],op=p[0],left=l,right=r,leaf=-1,depth=depth))
        return idx
    visit(tree,0)
    return tokens,nodes,cursor

def semantic_values(nodes, assignments):
    out=np.empty((len(assignments),len(nodes)),dtype=np.uint8)
    for j,node in enumerate(nodes):
        if node['op'] is None: out[:,j]=assignments[:,node['leaf']]
        else:
            a,b=out[:,node['left']],out[:,node['right']]
            out[:,j]=(a+b if node['op']=='S' else a*b)%7
    return out

def render(tree,assignments,codebook,fixed,rng=None):
    tokens,nodes,width=tokens_and_nodes(tree)
    images=np.zeros((len(assignments),24,width),dtype=np.uint8)
    leaf=0
    for name,start,w in tokens:
        if name=='A': images[:,:,start:start+w]=codebook[assignments[:,leaf]]; leaf+=1
        else: images[:,:,start:start+w]=fixed[name]
    if rng is not None: images=augment(images,rng)
    return images,nodes,semantic_values(nodes,assignments)

def assignments_from_ids(ids,n):
    return np.stack([(ids//7**(n-1-j))%7 for j in range(n)],axis=1).astype(np.uint8)

def save_npz(path,**arrays):
    # Uncompressed arrays are fast to generate/read and preserve exact uint8.
    np.savez(Path(path),**arrays)

def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def build_world(root,renderer_index,manifest):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    seed=(911,912,913)[renderer_index]
    manifest_hash=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    generator_hash=file_hash(__file__)
    if (root/'data_complete.json').exists():
        old=json.loads((root/'data_complete.json').read_text())
        if (old['renderer_seed'],old['proposal_sha256'],old['manifest_sha256'],old['generator_sha256'])!=(seed,APPROVED_HASH,manifest_hash,generator_hash):
            raise ValueError('Existing world identity changed')
        for name,sha in old['files'].items():
            if file_hash(root/name)!=sha:raise ValueError(f'Data file changed: {name}')
        return
    rng=np.random.default_rng(20261103+renderer_index)
    codebook,fixed=glyphs(seed)
    order=rng.permutation(8); public={}; private={}; source_meta=[]
    for public_id,source_id in enumerate(order):
        tree=SOURCE[source_id]; n=leaves(tree)
        count=343 if n==3 else 1024 if n==4 else 4096
        ids=rng.choice(7**n,count,replace=False)
        a=assignments_from_ids(ids,n)
        images,nodes,values=render(tree,a,codebook,fixed)
        public[f'x_{public_id}']=images; public[f'y_{public_id}']=values[:,-1]
        if n==3: vi=rng.integers(0,343,256)
        else:
            available=np.setdiff1d(np.arange(7**n),ids)
            vi=rng.choice(available,256,replace=False)
        vx,_,vv=render(tree,assignments_from_ids(vi,n),codebook,fixed,rng)
        public[f'vx_{public_id}']=vx; public[f'vy_{public_id}']=vv[:,-1]
        private[f'v_{public_id}']=values; private[f'vv_{public_id}']=vv
        source_meta.append(dict(public_id=public_id,tree=tree,nodes=nodes,train_ids=ids.tolist(),validation_ids=vi.tolist()))
    save_npz(root/'public_source.npz',**public)
    save_npz(root/'private_source.npz',**private)
    (root/'private_source.json').write_text(json.dumps(source_meta))
    save_npz(root/'private_glyphs.npz',glyphs=codebook)
    (root/'public_targets').mkdir(exist_ok=True); (root/'private_targets').mkdir(exist_ok=True)
    target_meta=[]
    for item in manifest['targets']:
        a=rng.integers(0,7,(128,item['leaves']),dtype=np.uint8)
        x,nodes,v=render(item['tree'],a,codebook,fixed,rng)
        save_npz(root/'public_targets'/f'{item["index"]:03d}.npz',images=x)
        save_npz(root/'private_targets'/f'{item["index"]:03d}.npz',values=v)
        target_meta.append(dict(**item,nodes=nodes))
    (root/'private_targets.json').write_text(json.dumps(target_meta))
    files={str(p.relative_to(root)):file_hash(p) for p in sorted(root.rglob('*')) if p.is_file()}
    (root/'data_complete.json').write_text(json.dumps(dict(renderer_seed=seed,renderer_index=renderer_index,
        source_count=sum(len(v) for k,v in public.items() if k.startswith('y_')),
        targets=len(target_meta),proposal_sha256=APPROVED_HASH,
        manifest_sha256=manifest_hash,generator_sha256=generator_hash,files=files),indent=2))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--root');p.add_argument('--renderer',type=int,default=0)
    args=p.parse_args(); m=target_manifest(args.manifest)
    if args.root: build_world(args.root,args.renderer,m)
