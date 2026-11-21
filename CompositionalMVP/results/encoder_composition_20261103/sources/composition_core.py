"""Learner: pixel-only parsing, local visual states, shared discrete algebra.

No private generator, symbol meanings, true trees, or target labels are imported.
"""
from __future__ import annotations
import copy
import hashlib
import itertools
import json
from dataclasses import dataclass,asdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def structure(images):
    x=np.asarray(images)
    if x.dtype != np.uint8: raise TypeError('Structure input must be uint8, before normalization')
    h,w=x.shape[-2:]
    if h%4 or w%4: raise ValueError('Unaligned image')
    return x.reshape(*x.shape[:-2],h//4,4,w//4,4).sum(axis=(-1,-3),dtype=np.int32)

def coarse_tokens(image):
    c=structure(image); occupied=(c!=0).any(0)
    boundaries=np.flatnonzero(np.diff(np.r_[False,occupied,False]))
    return [(int(a*4),int(b*4),c[:,a:b].copy()) for a,b in boundaries.reshape(-1,2)]

def array_key(a):
    return (a.shape[1],tuple(a.ravel().tolist()))

def layout_hash(image):
    c=structure(image); occupied=np.flatnonzero((c!=0).any(0))
    if not len(occupied): return 'empty'
    c=c[:,occupied[0]:occupied[-1]+1]
    return hashlib.sha256(np.asarray(c.shape,dtype='<i4').tobytes()+c.astype('<i4').tobytes()).hexdigest()

@dataclass(frozen=True)
class Node:
    span:tuple
    left:int=-1
    right:int=-1
    op:int=-1
    leaf:int=-1
    depth:int=0

@dataclass
class Layout:
    nodes:list
    hash:str
    @property
    def leaf_nodes(self): return [j for j,n in enumerate(self.nodes) if n.op<0]
    @property
    def nleaves(self): return len(self.leaf_nodes)
    def as_json(self): return dict(hash=self.hash,nodes=[asdict(n) for n in self.nodes])

class PixelParser:
    def __init__(self,templates,roles):
        self.templates=templates; self.roles=roles
        self.by_key={k:i for i,k in enumerate(templates)}
        self.role_by_class={c:r for r,c in enumerate(roles)}

    @classmethod
    def fit(cls,images,counts=None):
        # Roles are Atom, Left delimiter, Right delimiter, Op0, Op1.
        templates=sorted(set(array_key(a) for x in images for _,_,a in coarse_tokens(x)))
        if len(templates)!=5: raise ValueError(f'Expected five pixel equality classes, got {len(templates)}')
        counts=[1]*len(images) if counts is None else counts
        best=None; best_count=-1
        for roles in itertools.permutations(range(5)):
            p=cls(templates,roles); score=0
            for x,count in zip(images,counts):
                try: p.parse(x); score+=int(count)
                except ValueError: pass
            if score>best_count: best=p;best_count=score
        if best_count != sum(counts): raise ValueError('No role assignment parses all source images')
        return best

    def parse(self,image):
        tokens=coarse_tokens(image); classes=[]
        for _,_,a in tokens:
            k=array_key(a)
            if k not in self.by_key: raise ValueError('Unknown pixel template')
            classes.append(self.role_by_class[self.by_key[k]])
        nodes=[]; pos=0; leaf=0
        def expr(depth):
            nonlocal pos,leaf
            if pos>=len(tokens): raise ValueError('Truncated expression')
            start=tokens[pos][0];role=classes[pos]
            if role==0:
                end=tokens[pos][1];pos+=1;idx=len(nodes)
                nodes.append(Node((start,end),leaf=leaf,depth=depth));leaf+=1;return idx
            if role!=1: raise ValueError('Expected atom or left delimiter')
            pos+=1;l=expr(depth+1)
            if pos>=len(tokens) or classes[pos] not in (3,4): raise ValueError('Expected operator')
            op=classes[pos]-3;pos+=1;r=expr(depth+1)
            if pos>=len(tokens) or classes[pos]!=2: raise ValueError('Expected right delimiter')
            end=tokens[pos][1];pos+=1;idx=len(nodes)
            nodes.append(Node((start,end),l,r,op,depth=depth));return idx
        expr(0)
        if pos!=len(tokens): raise ValueError('Unconsumed image tokens')
        return Layout(nodes,layout_hash(image))

    def as_json(self):
        return dict(templates=[(w,list(a)) for w,a in self.templates],roles=list(self.roles))

    @classmethod
    def from_json(cls,data):
        return cls([(w,tuple(a)) for w,a in data['templates']],tuple(data['roles']))

class HardState(torch.autograd.Function):
    """Bit-exact one-hot forward; softmax Jacobian backward at every order."""
    @staticmethod
    def forward(ctx,logits):
        ctx.save_for_backward(logits)
        return F.one_hot(logits.argmax(-1),7).to(logits.dtype)
    @staticmethod
    def backward(ctx,gradient):
        (logits,)=ctx.saved_tensors
        soft=logits.softmax(-1)
        return soft*(gradient-(gradient*soft).sum(-1,keepdim=True))

def hard(logits): return HardState.apply(logits)

class VisualEncoder(nn.Module):
    def __init__(self,seed=17):
        super().__init__();torch.manual_seed(seed)
        self.conv1=nn.Conv2d(1,16,3,padding=1)
        self.conv2=nn.Conv2d(16,16,3,padding=1)
        self.output=nn.Linear(16*24*8,7)
        for conv in (self.conv1,self.conv2):
            nn.init.kaiming_normal_(conv.weight);nn.init.zeros_(conv.bias)
        nn.init.xavier_normal_(self.output.weight);nn.init.zeros_(self.output.bias)
        self.bodies=nn.Parameter(torch.randn(2,7,7,7)*.1)

    def local_logits(self,patches):
        x=F.relu(self.conv1(patches));x=F.relu(self.conv2(x))
        return self.output(x.flatten(1))

    def visual_parameters(self):
        return [(name,p) for name,p in self.named_parameters() if name!='bodies']

    @staticmethod
    def compose(left,right,body):
        weights=(left[:,:,None]*right[:,None,:]).flatten(1)
        return weights@body.reshape(49,7)

    def evaluate(self,leaf_states,layout,bodies=None,return_states=False):
        bodies=self.bodies if bodies is None else bodies
        states=[];logits=[]
        for node in layout.nodes:
            if node.op<0:
                p=leaf_states[:,node.leaf];v=None
            else:
                v=self.compose(states[node.left],states[node.right],bodies[node.op])
                p=hard(v)
            states.append(p);logits.append(v)
        if return_states: return logits[-1],torch.stack(states,1)
        return logits[-1]

def augment_patches(patches,rng):
    """Marginal of full-image block noise on the pixel-derived local patches.

    Ignored operator/background noise cannot affect integer parsing or the CNN.
    """
    count=len(patches)
    blocks=patches.reshape(count,6,4,2,4).transpose(0,1,3,2,4).reshape(-1,16).astype(np.int16)
    active=np.flatnonzero(blocks.sum(1)>0)
    order=rng.permuted(np.broadcast_to(np.arange(16),(len(active),16)),axis=1)
    noise=np.zeros((len(active),16),dtype=np.int16)
    r=rng.integers(0,9,(len(active),8),dtype=np.int16)
    np.put_along_axis(noise,order[:,::2],r,axis=1)
    np.put_along_axis(noise,order[:,1::2],-r,axis=1)
    blocks[active]+=noise
    return blocks.reshape(count,6,2,4,4).transpose(0,1,3,2,4).reshape(count,24,8).astype(np.uint8)

@dataclass
class PublicGroup:
    layout:Layout
    patches:np.ndarray
    labels:np.ndarray
    class_weights:np.ndarray
    public_id:int

class PublicCorpus:
    def __init__(self,path):
        with np.load(path) as data:
            first=[data[f'x_{j}'][0] for j in range(8)]
            counts=[len(data[f'y_{j}']) for j in range(8)]
            self.parser=PixelParser.fit(first,counts)
            groups=[]
            for j,x0 in enumerate(first):
                images=data[f'x_{j}'];coarse=structure(images)
                if not np.all(coarse==coarse[0]): raise ValueError('Public source array is not one observable layout')
                layout=self.parser.parse(x0)
                patches=np.stack([images[:,:,n.span[0]:n.span[1]] for n in layout.nodes if n.op<0],axis=1)
                if patches.shape[-2:]!=(24,8): raise ValueError('Invalid inferred atom dimensions')
                y=data[f'y_{j}'].copy().astype(np.int64)
                freq=np.bincount(y,minlength=7)
                if (freq==0).any(): raise ValueError('Source outcome alphabet lacks a class')
                w=len(y)/(7*freq)
                groups.append(PublicGroup(layout,patches,y,w.astype(np.float32),j))
            self.groups=sorted(groups,key=lambda g:g.layout.hash)
            if len(set(g.layout.hash for g in groups))!=8: raise ValueError('Expected eight distinct observable source groups')

    def batch(self,group_id,count,rng):
        g=self.groups[group_id];ids=rng.integers(0,len(g.labels),count)
        patches=augment_patches(g.patches[ids].reshape(-1,24,8),rng)
        return RawBatch(g.layout,patches,g.labels[ids],g.class_weights[g.labels[ids]])

@dataclass
class RawBatch:
    layout:Layout
    patches:np.ndarray
    labels:np.ndarray
    weights:np.ndarray

@dataclass
class EncodedBatch:
    layout:Layout
    states:torch.Tensor
    labels:torch.Tensor
    weights:torch.Tensor

def encode_batches(model,batches):
    # θ is numerically fixed during all inner updates: cache its shared graph.
    counts=[len(b.patches) for b in batches]
    x=torch.from_numpy(np.concatenate([b.patches for b in batches])).float().unsqueeze(1)/255
    local=hard(model.local_logits(x))
    out=[]
    for b,p in zip(batches,local.split(counts)):
        out.append(EncodedBatch(b.layout,p.reshape(len(b.labels),b.layout.nleaves,7),
            torch.from_numpy(b.labels),torch.from_numpy(b.weights)))
    return out

def root_loss(model,batch,bodies=None,detach_visual=False):
    p=batch.states.detach() if detach_visual else batch.states
    logits=model.evaluate(p,batch.layout,bodies)
    return (F.cross_entropy(logits,batch.labels,reduction='none')*batch.weights).mean()

def reuse_loss(model,encoded,blocked=False,inner_steps=4,track_inner=True):
    fast=model.bodies
    for b in encoded[:inner_steps]:
        loss=root_loss(model,b,fast,detach_visual=blocked)
        (grad,)=torch.autograd.grad(loss,fast,create_graph=track_inner)
        fast=fast-.1*grad
    return root_loss(model,encoded[-1],fast,detach_visual=blocked),fast

def objective(model,encoded,condition):
    ordinary=torch.stack([root_loss(model,b) for b in encoded]).mean()
    if condition=='ordinary': return ordinary,ordinary,None
    reuse,_=reuse_loss(model,encoded,blocked=(condition=='blocked'))
    return .5*(ordinary+reuse),ordinary,reuse

def digest(model):
    h=hashlib.sha256()
    for name,p in model.state_dict().items(): h.update(name.encode());h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def parameter_stats(model,before=None):
    result={}
    for name,p in model.named_parameters():
        result[name]=dict(gradient_norm=0. if p.grad is None else float(p.grad.norm()),
            grad_is_none=p.grad is None,update_norm=0. if before is None else float((p.detach()-before[name]).norm()))
    return result

def reuse_update_audit(model,batches):
    """Actual reuse-only Adam steps on clones; no momentum confound in detach."""
    results={}
    for blocked in (False,True):
        m=copy.deepcopy(model);opt=torch.optim.Adam(m.parameters(),lr=.001)
        before={n:p.detach().clone() for n,p in m.named_parameters()}
        encoded=encode_batches(m,batches);loss,_=reuse_loss(m,encoded,blocked)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        stats=parameter_stats(m,before)
        results['blocked' if blocked else 'active']=dict(loss=float(loss.detach()),parameters=stats)
    return results

@torch.no_grad()
def infer_images(model,parser,images,batch_size=256):
    layout=parser.parse(images[0])
    if not np.all(structure(images)==structure(images[0])): raise ValueError('Mixed layouts in inference block')
    chunks=[]
    for start in range(0,len(images),batch_size):
        x=images[start:start+batch_size]
        patches=np.stack([x[:,:,n.span[0]:n.span[1]] for n in layout.nodes if n.op<0],1)
        p=hard(model.local_logits(torch.from_numpy(patches.reshape(-1,24,8)).float().unsqueeze(1)/255))
        _,states=model.evaluate(p.reshape(len(x),layout.nleaves,7),layout,return_states=True)
        chunks.append(states.argmax(-1).numpy().astype(np.int8))
    return layout,np.concatenate(chunks)
