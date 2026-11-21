"""Source-calibrated, independently recombined operational-composition assays.

The model is frozen throughout. Only bounded affine probes and a finite native
port assignment are fitted. All semantic metadata stays on the evaluator side.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from itertools import product
import argparse
import json
import math
import hashlib
import numpy as np
import torch

from matryoshka_data import (SPEC, ObservationBatch, generate, render,
    sample_metadata, semantic_values, stable_seed)

NAMES = ('A','B','C1','C2','C','P','G')
CONSUMED = ('A','B','P','C')
STRATA = ('new_combinations','contexts','larger_count')
IDS = {k: tuple(v) for k,v in SPEC['semantics'].items()}
EVALUATION_SPEC = {
    'version': 1, 'widths': [8,16,32,64], 'primary_width':64,
    'noise_repeats':16, 'donor_contexts':8, 'families_per_stratum':256,
    'source_probe_fit':4096, 'source_assignment':2048, 'source_compound_fit':4096,
    'direct_probe_splits':'first8 primitive probes use primitive_fit4096; seven compound probes use compound_fit4096; assignment selection is not applicable',
    'ridge':.001, 'probe_l1_bound':10., 'probe_bias_bound':5.,
    'probe_solver':'projected gradient with FISTA; stop projected-gradient infinity norm <1e-8; max200000; recompute final residual before unchanged1e-7 acceptance',
    'bootstrap_samples':2000, 'bootstrap_unit':'whole independent configuration family, including all renders, contexts and noise repeats',
    'noise_seeds':[stable_seed('assessment-noise',r) for r in range(16)],
    'noise_policy':'NumPy default_rng(stable_seed(port-noise,noise_seeds[repeat],key)); draw full last width64 then take prefix; each key includes assay, source family/chunk and node where applicable',
    'encoding_batch_size':128, 'assessment_family_chunk_size':32,
    'native_values':'mean of individual noisy-run squared errors',
    'consumed_values':'square error after averaging 16 paired sibling-response contrasts; individual-run error also reported',
    'mixed_differences':'average 16 paired mixed differences before squared error',
    'mapping_candidates':256, 'mapping_selection':'sum raw-unit primitive MSE on disjoint source assignment set; lexicographic tie break',
    'native_quartets':'sign flips preserve all magnitudes and heldout membership',
    'donor_independence':'each primitive/node donor gets independent whole-observation nonmatching factors and nuisance; same donor metadata across sign variants',
    'semantic_units':'source-standardized probes are unstandardized before every response contrast',
    'secondary_budgets':'8/16/32 native primitive, compound and reconstruction curves with independent source-only calibration; no composition-pass claim',
    'primary_native_diagnostics':'width64 eta.05 frozen primary probes, reconstruction MSE and train-mean constant-prediction MSE on every test stratum',
    'noise_shifts':'eta0,.025,.1 native diagnostics with primary64 source probes frozen; no refitting or full-transfer claim',
}


def project_l1_rows(v, bound=10.):
    v = np.asarray(v, dtype=np.float64)
    a = np.abs(v)
    order = np.sort(a, axis=-1)[...,::-1]
    css = np.cumsum(order, axis=-1)-bound
    index = np.arange(1,v.shape[-1]+1)
    active = order-css/index > 0
    rho = np.maximum(active.sum(axis=-1)-1, 0)
    theta = np.take_along_axis(css, rho[...,None], axis=-1)[...,0]/(rho+1)
    out = np.sign(v)*np.maximum(a-theta[...,None],0)
    return np.where((a.sum(axis=-1)<=bound)[...,None],v,out)


@dataclass
class Probe:
    weight: np.ndarray
    bias: float
    target_mean: float
    target_std: float
    kkt_residual: float

    def predict(self, codes):
        if torch.is_tensor(codes):
            w = torch.as_tensor(self.weight,dtype=codes.dtype,device=codes.device)
            return ((codes@w)+self.bias)*self.target_std+self.target_mean
        return ((np.asarray(codes)@self.weight)+self.bias)*self.target_std+self.target_mean

    def serializable(self):
        result = asdict(self)
        result['weight'] = self.weight.tolist()
        return result


def fit_from_moments(gram, cross, target_mean, target_std, ridge=.001):
    """Exact convex objective via convergent projected optimization, never one-shot clipping."""
    gram = np.asarray(gram,dtype=np.float64).copy()
    gram[:-1,:-1] += ridge*np.eye(len(gram)-1)
    cross = np.asarray(cross,dtype=np.float64)
    if cross.ndim == 1:
        cross = cross[:,None]
    solution = np.linalg.solve(gram,cross).T
    def project(w):
        return np.concatenate((project_l1_rows(w[:,:-1]),np.clip(w[:,-1:],-5.,5.)),axis=1)
    weights = project(solution)
    lipschitz = float(np.linalg.eigvalsh(gram)[-1])
    y = weights.copy()
    momentum = 1.
    residual = np.inf
    for iteration in range(200000):
        new = project(y-(y@gram-cross.T)/lipschitz)
        tm = (1.+np.sqrt(1.+4.*momentum*momentum))/2.
        y = new + ((momentum-1.)/tm)*(new-weights)
        weights, momentum = new, tm
        if iteration % 20 == 0:
            projected = project(weights-(weights@gram-cross.T)/lipschitz)
            residual = float(np.max(np.abs(weights-projected))*lipschitz)
            if residual < 1e-8:
                break
    # The cap can land between checks; validate the actual returned iterate.
    projected = project(weights-(weights@gram-cross.T)/lipschitz)
    residual = float(np.max(np.abs(weights-projected))*lipschitz)
    if residual >= 1e-7:
        raise RuntimeError(f'Constrained probe solver did not converge: {residual}')
    means = np.atleast_1d(target_mean)
    stds = np.atleast_1d(target_std)
    return [Probe(w[:-1],float(w[-1]),float(means[i]),float(stds[i]),residual)
            for i,w in enumerate(weights)]


def _assignments(node, tree):
    if isinstance(tree,int):
        return [{tree:node}]
    out = []
    for left,right in (tree,tree[::-1]):
        for a in _assignments(2*node,left):
            for b in _assignments(2*node+1,right):
                out.append(a|b)
    return out


def mappings():
    tree = (((0,1),(2,3)),((4,5),(6,7)))
    result = [_a for root in (2,3) for _a in _assignments(root,tree)]
    result.sort(key=lambda a:tuple(a[i] for i in range(8)))
    assert len(result)==256 and len({tuple(a[i] for i in range(8)) for a in result})==256
    return result


def node_mapping(assignment):
    out = {name: assignment[ids[0]]//(2**int(math.log2(len(ids)))) for name,ids in IDS.items()}
    for name,ids in IDS.items():
        assert all(assignment[i]//(2**int(math.log2(len(ids))))==out[name] for i in ids)
    return out


def _parents_for(name):
    return {'A':('P','G'),'B':('P','G'),'P':('G',),'C':('G',)}[name]


def _pair_indices(name):
    return {'A':(0,1),'B':(2,3),'C1':(4,5),'C2':(6,7),'C':(4,6),'P':(0,2),'G':(0,4)}[name]


def quartet_masks(name):
    a,b = _pair_indices(name)
    return (0,1<<b,1<<a,(1<<a)|(1<<b))


def changed_factors(factors, mask):
    a = factors.copy()
    for i in range(8):
        if mask & (1<<i):
            a[:,i] *= -1.
    return a


def truth_for(factors,name,mask=0):
    return np.prod(changed_factors(factors,mask)[:,IDS[name]],axis=1)


def _json_default(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x))


def expected_gates():
    """A missing assay is a failure of coverage, never a vacuous success."""
    expected={}
    def add(key,threshold,direction='upper'):
        expected[key]=(threshold,direction)
    for stratum in STRATA:
        for i in range(8):add(f'{stratum}/native/primitive_{i}',.20)
        for name in NAMES:
            add(f'{stratum}/native/{name}',.20)
            add(f'{stratum}/recombined/{name}',.25)
            add(f'{stratum}/recombined_excess/{name}',.05)
            add(f'{stratum}/local_interaction/{name}/numerator',.25)
            add(f'{stratum}/local_anchored/{name}/numerator',.75,'lower')
            add(f'{stratum}/local_anchored/{name}/aligned_numerator',.10,'absolute_upper')
            for side in (0,1):add(f'{stratum}/child_necessity/{name}/{side}',.10,'lower')
        for name in CONSUMED:
            add(f'{stratum}/consumed_anchored/{name}/numerator',.75,'lower')
            add(f'{stratum}/consumed_anchored/{name}/aligned_numerator',.10,'absolute_upper')
            for kind in ('native','built'):
                add(f'{stratum}/consumed_value/{kind}/{name}',.25)
                add(f'{stratum}/consumed_interaction/{kind}/{name}/numerator',.25)
                for ancestor in _parents_for(name):
                    for changed in (False,True):
                        add(f'{stratum}/transfer/{kind}/{name}/{ancestor}/{changed}',.25)
                        add(f'{stratum}/transfer_excess/{kind}/{name}/{ancestor}/{changed}',.05)
    return expected


class Evaluator:
    def __init__(self, model, family, mean, std, width=64, device='cpu',
                 repeats=16, contexts=8, families=256, bootstrap=2000, batch_size=128):
        self.model = model.eval()
        self.family = family
        self.mean = np.asarray(mean,dtype=np.float32)
        self.std = np.asarray(std,dtype=np.float32)
        self.width = width
        self.device = torch.device(device)
        self.repeats,self.contexts,self.families = repeats,contexts,families
        self.bootstrap,self.batch_size = bootstrap,batch_size
        self.probes = {}
        self.anchors = {}
        self.assignment = None
        self.nodes = None
        self.records = {}
        self.eta = .05
        self.calibration_sizes=None
        self.calibration_completed=False
        self.model.to(self.device)
        self.prepared = {}
        if getattr(self.model,'recursive',True) and hasattr(self.model,'cell_for_node'):
            by_identity={}
            with torch.no_grad():
                for node in range(1,16):
                    cell=self.model.cell_for_node(node)
                    if hasattr(cell,'prepare'):
                        if id(cell) not in by_identity:by_identity[id(cell)]=cell.prepare(width)
                        self.prepared[node]=by_identity[id(cell)]

    def compose(self,u,v,node=1,**kwargs):
        if node in self.prepared:kwargs['prepared']=self.prepared[node]
        return self.model.compose(u,v,node=node,**kwargs)

    def _noise(self, shape, key):
        if shape[0] != self.repeats or shape[-1] > 64:
            raise ValueError('Noise bank must use repeat-first and a width<=64')
        streams=[]
        for repeat in range(self.repeats):
            seed=EVALUATION_SPEC['noise_seeds'][repeat]
            rng=np.random.default_rng(stable_seed('port-noise',seed,key))
            streams.append(rng.uniform(-self.eta,self.eta,(*shape[1:-1],64)).astype(np.float32)[...,:shape[-1]])
        a=np.stack(streams)
        return torch.from_numpy(a).to(self.device)

    @torch.no_grad()
    def _encode_chunk(self,x,wanted,key):
        """Reuse only the deterministic reader, keeping all noisy executions distinct."""
        tx = torch.from_numpy((x-self.mean)/self.std).to(self.device)
        if not getattr(self.model,'recursive',True):
            clean = self.model.encode(tx,width=self.width,eta=0.,return_nodes=True)[1]
            noise = self._noise((self.repeats,len(x),self.width),(key,1))
            return {1:(clean[None]+noise)/(1+self.eta)}
        clean = self.model.base(tx,width=self.width,eta=0.)
        bank = self._noise((self.repeats,len(x),32,self.width),key)
        leaves = (clean[None]+bank[:,:,16:32])/(1+self.eta)
        nodes = {i:leaves[:,:,i-16] for i in range(16,32)}
        # Keep the complete noise draw unchanged; omit only unrequested merges.
        if all(i>=16 for i in wanted):
            return {i:nodes[i] for i in wanted}
        for first in (8,4,2,1):
            u = torch.stack([nodes[2*i] for i in range(first,2*first)],dim=2)
            v = torch.stack([nodes[2*i+1] for i in range(first,2*first)],dim=2)
            z = self.compose(u,v,node=first,noise=bank[:,:,first:2*first],eta=self.eta)
            nodes.update({i:z[:,:,i-first] for i in range(first,2*first)})
        return {i:nodes[i] for i in wanted}

    @torch.no_grad()
    def encode(self,x,wanted,key):
        out = {i:[] for i in wanted}
        for start in range(0,len(x),self.batch_size):
            result = self._encode_chunk(x[start:start+self.batch_size],wanted,(key,start))
            for i in wanted:
                out[i].append(result[i])
        return {i:torch.cat(items,dim=1) for i,items in out.items()}

    def fit_probes(self,batch,node_targets,key):
        wanted = sorted(node_targets)
        all_targets = {node:np.asarray(y,dtype=np.float64).reshape(len(batch),-1)
                       for node,y in node_targets.items()}
        means = {node:y.mean(axis=0) for node,y in all_targets.items()}
        stds = {node:y.std(axis=0) for node,y in all_targets.items()}
        if any(np.any(std<=0) for std in stds.values()):
            raise ValueError('A source target has zero variance')
        grams = {node:np.zeros((self.width+1,self.width+1)) for node in wanted}
        crosses = {node:np.zeros((self.width+1,all_targets[node].shape[1])) for node in wanted}
        port_means = {node:np.zeros(self.width) for node in wanted}
        for start in range(0,len(batch),self.batch_size):
            end = min(start+self.batch_size,len(batch))
            result = self._encode_chunk(batch.x[start:end],wanted,(key,start))
            for node in wanted:
                code = result[node].cpu().numpy().astype(np.float64).reshape(-1,self.width)
                yy = (all_targets[node][start:end]-means[node])/stds[node]
                yy = np.broadcast_to(yy,(self.repeats,*yy.shape)).reshape(-1,yy.shape[-1])
                augmented = np.concatenate((code,np.ones((len(code),1))),axis=1)
                grams[node] += augmented.T@augmented
                crosses[node] += augmented.T@yy
                port_means[node] += code.sum(axis=0)
        total = len(batch)*self.repeats
        result = {node:fit_from_moments(grams[node]/total,crosses[node]/total,means[node],stds[node]) for node in wanted}
        return result,{node:port_means[node]/total for node in wanted}

    def calibrate(self,sizes=None):
        sizes = sizes or (4096,2048,4096)
        self.calibration_sizes=tuple(sizes)
        self.calibration_completed=False
        primitive = generate(self.family,'primitive_fit',sizes[0])
        if not getattr(self.model,'recursive',True):
            fitted,_ = self.fit_probes(primitive,{1:primitive.factors[:,:8]},'direct-primitive-fit')
            compounds=generate(self.family,'compound_fit',sizes[2])
            q=np.column_stack(tuple(semantic_values(compounds.factors).values()))
            compound_fit,_=self.fit_probes(compounds,{1:q},'direct-compound-fit')
            self.direct_probes = fitted[1]+compound_fit[1]
            self.calibration_completed=True
            return {'recursive':False,'probes':[p.serializable() for p in self.direct_probes],
                    'probe_sources':{'primitive_fit':sizes[0],'compound_fit':sizes[2],
                                     'assignment':'not applicable'}}
        fitted,_ = self.fit_probes(primitive,{i:primitive.factors[:,:8] for i in range(16,32)},'primitive-fit')
        selection = generate(self.family,'assignment',sizes[1])
        scores = np.zeros((16,8))
        for start in range(0,len(selection),self.batch_size):
            end = min(start+self.batch_size,len(selection))
            result = self._encode_chunk(selection.x[start:end],list(range(16,32)),('assignment',start))
            for leaf in range(16,32):
                for i,probe in enumerate(fitted[leaf]):
                    truth = torch.as_tensor(selection.factors[start:end,i],device=self.device,dtype=result[leaf].dtype)
                    scores[leaf-16,i] += ((probe.predict(result[leaf])-truth)**2).sum().item()
        scores /= len(selection)*self.repeats
        candidates = mappings()
        costs = [sum(scores[a[i]-16,i] for i in range(8)) for a in candidates]
        index = int(np.argmin(costs))
        self.assignment = candidates[index]
        self.nodes = node_mapping(self.assignment)
        self.primitive_probes = [fitted[self.assignment[i]][i] for i in range(8)]
        compounds = generate(self.family,'compound_fit',sizes[2])
        y = semantic_values(compounds.factors)
        compound_fits,_ = self.fit_probes(compounds,{node:y[name] for name,node in self.nodes.items()},'compound-fit')
        self.probes = {name:compound_fits[node][0] for name,node in self.nodes.items()}
        # Anchors use only the compound-calibration split, averaged over the same noisy ports.
        wanted = sorted({2*n for n in self.nodes.values()}|{2*n+1 for n in self.nodes.values()})
        sums = {node:np.zeros(self.width) for node in wanted}
        for start in range(0,len(compounds),self.batch_size):
            result = self._encode_chunk(compounds.x[start:start+self.batch_size],wanted,('anchor-fit',start))
            for node in wanted:
                sums[node] += result[node].sum(dim=(0,1)).cpu().numpy()
        self.anchors = {node:torch.as_tensor(value/(len(compounds)*self.repeats),dtype=torch.float32,device=self.device) for node,value in sums.items()}
        self.calibration_completed=True
        return {'recursive':True,'assignment':self.assignment,'nodes':self.nodes,
                'selection_candidates':candidates,'selection_costs':costs,'selected_index':index,
                'primitive_probes':[p.serializable() for p in self.primitive_probes],
                'compound_probes':{n:p.serializable() for n,p in self.probes.items()},
                'anchors':{str(n):a.cpu().numpy().tolist() for n,a in self.anchors.items()}}

    def _record(self,key,values,threshold=None,direction='upper'):
        array = np.asarray(values,dtype=np.float64)
        if array.ndim != 1:
            raise ValueError((key,array.shape))
        item = self.records.setdefault(key,{'values':[],'threshold':threshold,'direction':direction})
        if item['threshold'] != threshold or item['direction'] != direction:
            raise ValueError('Inconsistent metric definition '+key)
        item['values'].extend(array.tolist())

    def _value_record(self,key,pred,truth,variance,threshold=.25,contrast=False):
        target = torch.as_tensor(truth,dtype=pred.dtype,device=pred.device)
        # pred has [repeat,family,context,...], truth [family,...].
        while target.ndim < pred.ndim-1:
            target = target.unsqueeze(1)
        if contrast:
            errors = (pred.mean(dim=0)-target)**2/variance
            family_error = errors.reshape(errors.shape[0],-1).mean(dim=1)
        else:
            errors = (pred-target.unsqueeze(0))**2/variance
            family_error = errors.permute(1,0,*range(2,errors.ndim)).reshape(errors.shape[1],-1).mean(dim=1)
        self._record(key,family_error.cpu().numpy(),threshold)
        return family_error

    def _interaction_record(self,key,pred,truth,threshold=.25,ablation=False):
        delta = (pred[...,3]-pred[...,2]-pred[...,1]+pred[...,0]).mean(dim=0)
        target = np.asarray(truth)[:,3]-np.asarray(truth)[:,2]-np.asarray(truth)[:,1]+np.asarray(truth)[:,0]
        target_t = torch.as_tensor(target,dtype=delta.dtype,device=delta.device)[:,None]
        error = ((delta-target_t)**2).mean(dim=1).cpu().numpy()
        denom = target**2
        # Store numerator/denominator for ratio bootstrap, not mean per-family ratios.
        self._record(key+'/numerator',error,.75 if ablation else threshold,'lower' if ablation else 'upper')
        self._record(key+'/denominator',denom,None)
        self.records[key+'/numerator']['ratio_denominator'] = key+'/denominator'
        if ablation:
            coefficient = (delta*target_t).mean(dim=1).cpu().numpy()
            self._record(key+'/aligned_numerator',coefficient,.10,'absolute_upper')
            self.records[key+'/aligned_numerator'].update(ratio_denominator=key+'/denominator')

    def _render_batch(self,factors,counts,nuisance):
        parts=[]
        for start in range(0,len(factors),self.batch_size):
            end=start+self.batch_size
            parts.append(render(self.family,factors[start:end],counts[start:end],nuisance[start:end]))
        return np.concatenate(parts)

    def _donor_metadata(self,receiver,key):
        f=len(receiver)
        c=np.repeat(receiver.counts,self.contexts)
        # Independently sample all available factors; inactive factors remain zero.
        a,_,n = sample_metadata(f*self.contexts,stable_seed('donor',self.family,key),'unrestricted',12,
                               nuisance_scale=1.5 if key[0]=='contexts' else 1.)
        a[np.arange(12)[None,:]>=c[:,None]]=0.
        return a,c,n

    def _donor_codes(self,receiver,ids,node,masks,key):
        a,c,n = self._donor_metadata(receiver,key)
        original = np.repeat(receiver.factors,self.contexts,axis=0)
        out={}
        for mask in masks:
            assigned = changed_factors(original,mask)
            aa=a.copy()
            aa[:,ids]=assigned[:,ids]
            x=self._render_batch(aa,c,n)
            code=self.encode(x,[node],('donor-code',key))[node]
            out[mask]=code.reshape(self.repeats,len(receiver),self.contexts,self.width)
        return out

    def _assess_chunk(self,receiver,stratum,offset):
        f=len(receiver)
        key=(stratum,offset)
        count=self.contexts
        node_noise={n:self._noise((self.repeats,f,count,self.width),(key,'merge',n)) for n in self.nodes.values()}
        node_names={node:name for name,node in self.nodes.items()}
        inverse={leaf:i for i,leaf in self.assignment.items()}
        support={node:sum(1<<i for i in IDS[name]) for name,node in self.nodes.items()}
        # Each primitive source is a different complete observation with independent context.
        leaves={}
        for i in range(8):
            leaf=self.assignment[i]
            dc=self._donor_codes(receiver,[i],leaf,(0,1<<i),(stratum,offset,'leaf',i))
            leaves[(leaf,0)]=dc[0]
            leaves[(leaf,1)]=dc[1<<i]
            context_variance=dc[0].mean(dim=0).var(dim=1,unbiased=False).mean(dim=-1)
            self._record(f'{stratum}/full_port_context_variance_diagnostic/{i}',context_variance.cpu().numpy(),None)
        cache={}
        def build(node,mask=0,ablate_node=None):
            if node>=16:
                i=inverse[node]
                return leaves[(node,int(bool(mask&(1<<i))))]
            mask &= support[node]
            ck=(node,mask,ablate_node)
            if ck in cache:return cache[ck]
            u,v=build(2*node,mask,ablate_node),build(2*node+1,mask,ablate_node)
            kwargs={}
            if node==ablate_node:
                kwargs={'mode':'anchored','anchors':(self.anchors[2*node],self.anchors[2*node+1])}
            z=self.compose(u,v,node=node,noise=node_noise[node],eta=self.eta,**kwargs)
            cache[ck]=z
            return z
        # All complete counterpart observations are explicitly rendered and encoded.
        all_masks=sorted(set(m for name in NAMES for m in quartet_masks(name)))
        native={}
        for mask in all_masks:
            factors=changed_factors(receiver.factors,mask)
            x=self._render_batch(factors,receiver.counts,receiver.nuisance)
            native[mask]=self.encode(x,list(range(1,32)),('native',key))
        # Exact noise used by native encode (this chunk is at most32 < batch_size).
        native_bank=torch.cat([self._noise((self.repeats,min(self.batch_size,f-start),32,self.width),
                                          (('native',key),start)) for start in range(0,f,self.batch_size)],dim=1)
        native_merge_noise={n:native_bank[:,:,n].unsqueeze(2).expand(-1,-1,count,-1) for n in self.nodes.values()}
        for i,probe in enumerate(self.primitive_probes):
            pred=torch.stack([probe.predict(native[m][self.assignment[i]]) for m in all_masks],dim=-1).unsqueeze(2)
            truth=np.stack([changed_factors(receiver.factors,m)[:,i] for m in all_masks],axis=-1)
            self._value_record(f'{stratum}/native/primitive_{i}',pred,truth,probe.target_std**2,.20)
        for name in NAMES:
            node=self.nodes[name]; probe=self.probes[name]; masks=quartet_masks(name)
            truth=np.stack([truth_for(receiver.factors,name,m) for m in masks],axis=-1)
            assert np.all(np.abs(truth[:,3]-truth[:,2]-truth[:,1]+truth[:,0])>=.2*probe.target_std)
            native_pred=torch.stack([probe.predict(native[m][node]) for m in masks],dim=-1).unsqueeze(2)
            native_error=self._value_record(f'{stratum}/native/{name}',native_pred,truth,probe.target_std**2,.20)
            built_pred=torch.stack([probe.predict(build(node,m)) for m in masks],dim=-1)
            built_error=self._value_record(f'{stratum}/recombined/{name}',built_pred,truth,probe.target_std**2,.25)
            self._record(f'{stratum}/recombined_excess/{name}',(built_error-native_error).cpu().numpy(),.05)
            self._interaction_record(f'{stratum}/local_interaction/{name}',built_pred,truth)
            ablated=torch.stack([probe.predict(build(node,m,node)) for m in masks],dim=-1)
            self._interaction_record(f'{stratum}/local_anchored/{name}',ablated,truth,ablation=True)
            for side in (0,1):
                u,v=build(2*node),build(2*node+1)
                if side==0:u=self.anchors[2*node].expand_as(u)
                else:v=self.anchors[2*node+1].expand_as(v)
                removed=self.compose(u,v,node=node,noise=node_noise[node],eta=self.eta)
                truth0=torch.as_tensor(truth[:,0],device=self.device,dtype=removed.dtype)[None,:,None]
                damage=(((probe.predict(removed)-truth0)**2-(probe.predict(build(node))-truth0)**2)/probe.target_std**2).mean(dim=(0,2))
                self._record(f'{stratum}/child_necessity/{name}/{side}',damage.cpu().numpy(),.10,'lower')
        # Existing native compound donors and compounds assembled from independent leaf donors.
        donors={}
        for name in CONSUMED:
            donors[name]=self._donor_codes(receiver,list(IDS[name]),self.nodes[name],quartet_masks(name),
                                           (stratum,offset,'compound',name))
        def donor(name,mask,kind,ablate=False):
            if kind=='native':return donors[name][mask]
            return build(self.nodes[name],mask,self.nodes[name] if ablate else None)
        sibling={'A':'B','B':'A','P':'C','C':'P'}
        parent={'A':'P','B':'P','P':'G','C':'G'}
        for name in CONSUMED:
            for kind in ('native','built'):
                node=self.nodes[name]; sib=sibling[name]; par=parent[name]; pnode=self.nodes[par]
                sib_mask=1<<IDS[sib][0]
                v0,v1=donor(sib,0,kind),donor(sib,sib_mask,kind)
                gap=truth_for(receiver.factors,sib,sib_mask)-truth_for(receiver.factors,sib)
                assert np.all(np.abs(gap)>=.2)
                gap_t=torch.as_tensor(gap,dtype=v0.dtype,device=self.device)[None,:,None]
                def consume(u):
                    left=(node==2*pnode)
                    p0=self.compose(u,v0,node=pnode,noise=node_noise[pnode],eta=self.eta) if left else self.compose(v0,u,node=pnode,noise=node_noise[pnode],eta=self.eta)
                    p1=self.compose(u,v1,node=pnode,noise=node_noise[pnode],eta=self.eta) if left else self.compose(v1,u,node=pnode,noise=node_noise[pnode],eta=self.eta)
                    return (self.probes[par].predict(p1)-self.probes[par].predict(p0))/gap_t
                masks=quartet_masks(name)
                truth=np.stack([truth_for(receiver.factors,name,m) for m in masks],axis=-1)
                pred=torch.stack([consume(donor(name,m,kind)) for m in masks],dim=-1)
                self._value_record(f'{stratum}/consumed_value/{kind}/{name}',pred,truth,self.probes[name].target_std**2,.25,contrast=True)
                self._value_record(f'{stratum}/consumed_individual_diagnostic/{kind}/{name}',pred,truth,self.probes[name].target_std**2,None)
                self._interaction_record(f'{stratum}/consumed_interaction/{kind}/{name}',pred,truth)
                if kind=='built':
                    anchored=torch.stack([consume(donor(name,m,kind,True)) for m in masks],dim=-1)
                    self._interaction_record(f'{stratum}/consumed_anchored/{name}',anchored,truth,ablation=True)
                # Same-semantics and changed-semantics transfers into native receiver ancestors.
                for mask in (0,1<<IDS[name][0]):
                    transplanted=donor(name,mask,kind)
                    active=node
                    for ancestor_name in _parents_for(name):
                        ancestor=self.nodes[ancestor_name]
                        sibling_node=active+1 if active%2==0 else active-1
                        context_code=native[0][sibling_node].unsqueeze(2).expand(-1,-1,count,-1)
                        transplanted=(self.compose(transplanted,context_code,node=ancestor,noise=native_merge_noise[ancestor],eta=self.eta)
                                      if active%2==0 else self.compose(context_code,transplanted,node=ancestor,noise=native_merge_noise[ancestor],eta=self.eta))
                        target=truth_for(receiver.factors,ancestor_name,mask)
                        probe=self.probes[ancestor_name]
                        prediction=probe.predict(transplanted)
                        error=self._value_record(f'{stratum}/transfer/{kind}/{name}/{ancestor_name}/{mask!=0}',prediction,target,probe.target_std**2,.25)
                        baseline=probe.predict(native[mask][ancestor]).unsqueeze(2)
                        target_t=torch.as_tensor(target,dtype=baseline.dtype,device=self.device)[None,:,None]
                        baseline_error=((baseline-target_t)**2/probe.target_std**2).mean(dim=(0,2))
                        self._record(f'{stratum}/transfer_excess/{kind}/{name}/{ancestor_name}/{mask!=0}',(error-baseline_error).cpu().numpy(),.05)
                        active=ancestor

    def finalize(self):
        report={}
        for key,item in self.records.items():
            values=np.asarray(item['values'],dtype=float)
            rng=np.random.default_rng(stable_seed('bootstrap',key))
            index=rng.integers(0,len(values),size=(self.bootstrap,len(values)))
            if 'ratio_denominator' in item:
                if item['ratio_denominator'] not in self.records:
                    report[key]={'unavailable':'missing denominator','passed':False,
                                 'threshold':item['threshold'],'families':len(values)}
                    continue
                denominator=np.asarray(self.records[item['ratio_denominator']]['values'])
                estimate=float(values.sum()/denominator.sum())
                draws=values[index].sum(axis=1)/denominator[index].sum(axis=1)
            else:
                estimate=float(values.mean());draws=values[index].mean(axis=1)
            direction=item['direction'];threshold=item['threshold']
            lower,upper=np.quantile(draws,[.05,.95])
            if direction=='absolute_upper':
                bound=float(np.quantile(np.abs(draws),.95)); passed=bound<=threshold
            elif direction=='lower':
                bound=float(lower);passed=(threshold is None or bound>=threshold)
            else:
                bound=float(upper);passed=(threshold is None or bound<=threshold)
            report[key]={'mean':estimate,'lower95':float(lower),'upper95':float(upper),
                         'gate_bound':bound,'threshold':threshold,'direction':direction,
                         'passed':bool(passed),'families':len(values)}
        expected=expected_gates()
        missing=sorted(set(expected)-set(self.records))
        malformed=[]
        for key,(threshold,direction) in expected.items():
            if key not in self.records:continue
            item=self.records[key]
            if item['threshold']!=threshold or item['direction']!=direction or len(item['values'])!=self.families:
                malformed.append(key)
            if not np.isfinite(item['values']).all():malformed.append(key)
            if key.endswith('/numerator') or key.endswith('/aligned_numerator'):
                denom=key.rsplit('/',1)[0]+'/denominator'
                if item.get('ratio_denominator')!=denom or denom not in self.records:
                    malformed.append(key)
                elif len(self.records[denom]['values'])!=self.families or not np.all(np.asarray(self.records[denom]['values'])>0):
                    malformed.append(key)
        complete=(self.repeats==16 and self.contexts>=8 and self.families>=256 and self.width==64 and
                  self.batch_size==128 and self.calibration_completed and self.calibration_sizes==(4096,2048,4096)
                  and not missing and not malformed)
        return {'metrics':report,'coverage_complete':complete,
                'composition_pass':bool(complete and all(report[k]['passed'] for k in expected)),
                'missing_required_metrics':missing,'malformed_required_metrics':sorted(set(malformed)),
                'calibration_sizes':self.calibration_sizes,'calibration_completed':self.calibration_completed,
                'diagnostic_only':not complete,
                'family_records':self.records}

    @torch.no_grad()
    def assess(self):
        if not getattr(self.model,'recursive',True):
            for stratum in STRATA:
                batch=generate(self.family,stratum,self.families)
                codes=self.encode(batch.x,[1],('direct-test',stratum))[1]
                targets=np.column_stack((batch.factors[:,:8],*semantic_values(batch.factors).values()))
                for i,probe in enumerate(self.direct_probes):
                    prediction=probe.predict(codes).unsqueeze(2)
                    self._value_record(f'{stratum}/direct_quantity/{i}',prediction,targets[:,i],probe.target_std**2,None)
            return self.finalize()|{'composition_pass':False,'composition_interface':'not applicable'}
        for stratum in STRATA:
            receiver=generate(self.family,stratum,self.families)
            for start in range(0,len(receiver),32):
                end=min(start+32,len(receiver))
                piece=ObservationBatch(receiver.x[start:end],receiver.factors[start:end],receiver.counts[start:end],receiver.nuisance[start:end])
                self._assess_chunk(piece,stratum,start)
        return self.finalize()

    @torch.no_grad()
    def native_diagnostics(self,eta=None):
        old_records,old_eta=self.records,self.eta
        self.records={}
        if eta is not None:self.eta=eta
        for stratum in STRATA:
            batch=generate(self.family,stratum,self.families)
            wanted=([1] if not getattr(self.model,'recursive',True)
                    else sorted({1,*self.nodes.values(),*self.assignment.values()}))
            codes=self.encode(batch.x,wanted,('native-diagnostics',stratum))
            if getattr(self.model,'recursive',True):
                for i,probe in enumerate(self.primitive_probes):
                    self._value_record(f'{stratum}/primitive/{i}',probe.predict(codes[self.assignment[i]]).unsqueeze(2),batch.factors[:,i],probe.target_std**2,None)
                for name,probe in self.probes.items():
                    self._value_record(f'{stratum}/compound/{name}',probe.predict(codes[self.nodes[name]]).unsqueeze(2),truth_for(batch.factors,name),probe.target_std**2,None)
            else:
                truths=np.column_stack((batch.factors[:,:8],*semantic_values(batch.factors).values()))
                for i,probe in enumerate(self.direct_probes):
                    self._value_record(f'{stratum}/direct/{i}',probe.predict(codes[1]).unsqueeze(2),truths[:,i],probe.target_std**2,None)
            if hasattr(self.model,'predictions'):
                reconstruction=self.model.predictions(codes[1].reshape(-1,self.width),widths=(self.width,))[self.width]
                reconstruction=reconstruction.reshape(self.repeats,len(batch),-1)
                target=torch.as_tensor((batch.x-self.mean)/self.std,dtype=reconstruction.dtype,device=self.device)
                error=((reconstruction-target[None])**2).mean(dim=(0,2))
                self._record(f'{stratum}/reconstruction',error.cpu().numpy(),None)
                constant_error=(target**2).mean(dim=1)
                self._record(f'{stratum}/constant_reconstruction',constant_error.cpu().numpy(),None)
        report=self.finalize()
        report.update(composition_pass=False,composition_interface='not assessed; native-only diagnostics',eta=self.eta)
        self.records,self.eta=old_records,old_eta
        return report


def evaluate(model,family,mean,std,output,width=64,device='cpu',**kwargs):
    engine=Evaluator(model,family,mean,std,width,device,**kwargs)
    calibration=engine.calibrate()
    result=engine.assess()
    result.update(family=family,width=width,calibration=calibration,evaluation_spec=EVALUATION_SPEC)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix(output.suffix+'.tmp')
    temporary.write_text(json.dumps(result,default=_json_default))
    temporary.replace(output)
    return result


def evaluate_checkpoint(checkpoint_path,mean,std,device='cpu'):
    """Idempotent approved primary suite and explicitly scoped secondary curves."""
    from matryoshka_core import load_model
    checkpoint_path=Path(checkpoint_path)
    digest=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    output=checkpoint_path.parent/'evaluation.json'
    if output.exists():
        saved=json.loads(output.read_text())
        if saved.get('checkpoint_sha256')==digest and saved.get('evaluation_spec')==EVALUATION_SPEC:
            return saved
        raise RuntimeError('Evaluation exists for different checkpoint/protocol; refusing silent overwrite')
    model,payload=load_model(checkpoint_path,device=device)
    family=payload['family']
    primary_engine=Evaluator(model,family,mean,std,64,device)
    calibration=primary_engine.calibrate()
    primary=primary_engine.assess()
    primary_native_diagnostics=primary_engine.native_diagnostics(eta=.05)
    noise_diagnostics={}
    for eta in (0.,.025,.1):
        noise_diagnostics[str(eta)]=primary_engine.native_diagnostics(eta)
    secondary={}
    for width in (8,16,32):
        engine=Evaluator(model,family,mean,std,width,device)
        cal=engine.calibrate()
        secondary[str(width)]=engine.native_diagnostics()|{'calibration':cal}
    result={
        'checkpoint_sha256':digest,'manifest_sha256':payload.get('manifest_sha256'),
        'family':family,'condition':payload.get('condition'),'seed':payload.get('seed'),
        'step':payload.get('step'),'evaluation_spec':EVALUATION_SPEC,
        'primary':primary,'calibration':calibration,
        'primary_native_diagnostics':primary_native_diagnostics,
        'secondary_native_budgets':secondary,
        'noise_native_diagnostics':noise_diagnostics,
    }
    temporary=output.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result,default=_json_default))
    temporary.replace(output)
    return result
