"""Frozen, private semantic grading; never imported by the training worker."""
from __future__ import annotations
import argparse
import copy
import hashlib
import itertools
import json
import time
from pathlib import Path
import numpy as np
import torch
from composition_core import VisualEncoder,PixelParser,infer_images,digest
from composition_train import save_json,file_digest,APPROVED_HASH

def grader_identity(world):
    root=Path(__file__).parent
    return dict(grader_sha256=file_digest(__file__),core_sha256=file_digest(root/'composition_core.py'),
                world_sha256=file_digest(Path(world)/'data_complete.json'),proposal_sha256=APPROVED_HASH)

def algebra(op,a,b): return (a+b if op=='S' else a*b)%7

def decoded(codes,pi):
    out=np.full(np.shape(codes),-1,dtype=np.int16);valid=np.asarray(codes)>=0
    out[valid]=np.asarray(pi)[np.asarray(codes)[valid]]
    return out

class Accuracy:
    def __init__(self): self.count=np.zeros(7,dtype=np.int64);self.correct=np.zeros(7,dtype=np.int64)
    def add(self,pred,true):
        p=np.asarray(pred).ravel();v=np.asarray(true).ravel()
        self.count+=np.bincount(v,minlength=7)
        self.correct+=np.bincount(v[p==v],minlength=7)
    def result(self,eligible=None,minimum=32):
        eligible=np.ones(7,dtype=bool) if eligible is None else np.asarray(eligible,dtype=bool)
        valid=bool(eligible.any() and np.all(self.count[eligible]>=minimum))
        value=None if not eligible.any() or np.any(self.count[eligible]==0) else float(np.mean(self.correct[eligible]/self.count[eligible]))
        return dict(accuracy=value,coverage=valid,counts=self.count.tolist(),correct=self.correct.tolist(),eligible=eligible.tolist())

def passes(score,threshold): return score['coverage'] and score['accuracy'] is not None and score['accuracy']>=threshold

def size_bin(record): return 'small' if record['leaves']<=5 else str(record['leaves'])

def fit_mapping(sources):
    confusion=np.zeros((2,7,7),dtype=np.float64);denom=np.zeros((2,7),dtype=np.float64)
    for rec in sources:
        for j,node in enumerate(rec['nodes']):
            kind=int(node['op'] is not None);v=rec['values'][:,j];p=rec['codes'][:,j];good=p>=0
            denom[kind]+=np.bincount(v,minlength=7)
            confusion[kind]+=np.bincount(p[good]*7+v[good],minlength=49).reshape(7,7)
    weighted=np.zeros((7,7))
    for k in (0,1):
        weighted+=.5*confusion[k]/np.maximum(denom[k],1)[None,:]/7
    best=None;best_score=-1.
    for perm in itertools.permutations(range(7)):
        score=float(weighted[np.arange(7),perm].sum())
        if score>best_score: best=np.array(perm,dtype=np.int64);best_score=score
    return best,dict(objective=best_score,confusion=confusion.tolist(),denominators=denom.tolist())

def fit_op_mapping(sources):
    counts=np.zeros((2,2),dtype=np.int64)
    for rec in sources:
        layout=rec.get('layout')
        if layout is None: continue
        by_span={tuple(n.span):n for n in layout.nodes}
        for node in rec['nodes']:
            if node['op'] is None: continue
            p=by_span.get(tuple(node['span']))
            if p is not None and p.op>=0: counts[p.op,0 if node['op']=='S' else 1]+=len(rec['codes'])
    scores=[int(counts[0,0]+counts[1,1]),int(counts[0,1]+counts[1,0])]
    mapping=['S','P'] if scores[0]>=scores[1] else ['P','S']
    expected=sum(len(r['codes'])*sum(n['op'] is not None for n in r['nodes']) for r in sources)
    return mapping,dict(counts=counts.tolist(),agreement=max(scores)/max(expected,1))

def structural_match(rec,op_mapping):
    layout=rec.get('layout')
    if layout is None or len(layout.nodes)!=len(rec['nodes']): return False
    for p,n in zip(layout.nodes,rec['nodes']):
        if tuple(p.span)!=tuple(n['span']): return False
        if n['op'] is None:
            if p.op>=0 or p.leaf!=n['leaf']: return False
        elif p.op<0 or op_mapping[p.op]!=n['op'] or p.left!=n['left'] or p.right!=n['right']: return False
    return True

def semantic_scores(records,pi,root_naming):
    accum={}
    def add(name,p,v):
        if name not in accum: accum[name]=Accuracy()
        accum[name].add(p,v)
    for rec in records:
        sem=decoded(rec['codes'],pi);nodes=rec['nodes'];s=size_bin(rec)
        for j,n in enumerate(nodes):
            kind='leaf' if n['op'] is None else 'compound'
            add(f'{s}/{kind}',sem[:,j],rec['values'][:,j])
            add(f'depth_{n["depth"]}/{kind}',sem[:,j],rec['values'][:,j])
            if n['op'] is not None:
                add(f'{s}/operator_{n["op"]}',sem[:,j],rec['values'][:,j])
                if any(nodes[c]['op']==n['op'] for c in (n['left'],n['right'])):
                    add(f'{s}/novel_{n["op"]}{n["op"]}',sem[:,j],rec['values'][:,j])
        add(f'{s}/root_compound',sem[:,-1],rec['values'][:,-1])
        add(f'{s}/root_outcome',decoded(rec['codes'][:,-1],root_naming),rec['values'][:,-1])
    result={k:v.result() for k,v in sorted(accum.items())}
    gates={}
    for s in ('small','6','7','8'):
        for kind,threshold in (('leaf',.95),('compound',.9),('novel_SS',.9),('novel_PP',.9)):
            key=f'{s}/{kind}';gates[key]=key in result and passes(result[key],threshold)
        if s!='small':gates[f'{s}/root_compound']=passes(result[f'{s}/root_compound'],.8)
    return dict(scores=result,gates=gates,pass_all=all(gates.values()))

def table_scores(tables,pi,op_mapping):
    inv=np.argsort(pi);a,b=np.indices((7,7));result=[]
    for k in (0,1):
        sem=np.asarray(pi)[tables[k][inv[:,None],inv[None,:]]]
        truth=algebra(op_mapping[k],a,b)
        result.append(dict(body=k,meaning=op_mapping[k],correct=int((sem==truth).sum()),total=49,
            learned_semantic_table=sem.tolist(),truth=truth.tolist(),pass_gate=int((sem==truth).sum())>=47))
    return dict(bodies=result,pass_all=all(r['pass_gate'] for r in result))

def evaluate_codes(rec,tables,op_mapping,replacement=None):
    """Execute deployed inferred graph, retaining actual image-derived leaf IDs."""
    layout=rec.get('layout');count=len(rec['codes'])
    if not structural_match(rec,op_mapping): return np.full_like(rec['codes'],-1)
    out=np.full_like(rec['codes'],-1)
    for j,node in enumerate(layout.nodes):
        if node.op<0: out[:,j]=rec['codes'][:,j]
        else:
            a,b=out[:,node.left],out[:,node.right];valid=(a>=0)&(b>=0)
            if replacement is not None and node.op==replacement[0]:
                rule=replacement[1]
                value=np.full(count,rule) if isinstance(rule,int) else a if rule=='left' else b
                out[valid,j]=value[valid]
            else:out[valid,j]=tables[node.op,a[valid],b[valid]]
    return out

def donor_assay(records,tables,pi,op_mapping):
    """Deterministic lexicographic cells; no donor filtering by model quality."""
    # Only the first9 DISTINCT images can ever be needed for the first8 choices.
    donors={(op,v):[] for op in ('S','P') for v in range(7)}
    seen={key:set() for key in donors}
    for ri,rec in enumerate(records):
        ordered=sorted((j for j,n in enumerate(rec['nodes']) if n['op'] is not None),key=lambda j:tuple(rec['nodes'][j]['span']))
        for row in range(len(rec['codes'])):
            img=ri*128+row
            for j in ordered:
                key=(rec['nodes'][j]['op'],int(rec['values'][row,j]))
                if len(donors[key])<9 and img not in seen[key]:
                    donors[key].append((img,ri,row,j));seen[key].add(img)
    cells={(op,a,b,port,s,dop,mode):[] for op in ('S','P') for a in range(7) for b in range(7)
           for port in (0,1) for s in ('small','6','7','8') for dop in ('S','P') for mode in ('same','different')}
    complete={s:0 for s in ('small','6','7','8')};per_size=len(cells)//4
    for ri,rec in enumerate(records):
        s=size_bin(rec)
        if complete[s]==per_size: continue
        ordered=sorted((j for j,n in enumerate(rec['nodes']) if n['op'] is not None),key=lambda j:tuple(rec['nodes'][j]['span']))
        for row in range(len(rec['codes'])):
            img=ri*128+row
            for j in ordered:
                node=rec['nodes'][j]
                for port in (0,1):
                    child=node['left'] if port==0 else node['right'];sibling=node['right'] if port==0 else node['left']
                    old=int(rec['values'][row,child]);other=int(rec['values'][row,sibling])
                    for value in range(7):
                        a,b=(value,other) if port==0 else (other,value)
                        mode='same' if value==old else 'different'
                        for dop in ('S','P'):
                            key=(node['op'],a,b,port,s,dop,mode);cell=cells[key]
                            if len(cell)==8: continue
                            for dimg,dri,drow,dj in donors[dop,value]:
                                if dimg==img or any(t[0]==img and t[5]==dimg for t in cell):continue
                                cell.append((img,ri,row,j,child,dimg,dri,drow,dj,value))
                                if len(cell)==8:complete[s]+=1;break
            if complete[s]==per_size:break
    parent={};root={};sensitive={};diagnostics=[]
    match=[structural_match(r,op_mapping) for r in records]
    for key,triples in cells.items():
        op,a,b,port,s,dop,mode=key
        pkey=f'{s}/{op}/port{port}/donor{dop}'
        rkey=f'{s}/port{port}'
        if pkey not in parent:parent[pkey]=Accuracy()
        if rkey not in root:root[rkey]=Accuracy();sensitive[rkey]=Accuracy()
        for triple in triples:
            img,ri,row,j,child,dimg,dri,drow,dj,new=triple
            rec=records[ri];nodes=rec['nodes'];original=rec['values'][row]
            # Independent receiving-tree semantics; only child value is changed.
            truth=original.astype(np.int16).copy();truth[child]=new
            changed={child}
            for t in range(j,len(nodes)):
                n=nodes[t]
                if n['op'] is not None and (n['left'] in changed or n['right'] in changed):
                    truth[t]=algebra(n['op'],int(truth[n['left']]),int(truth[n['right']]))
                    changed.add(t)
            pred_parent=pred_root=-1
            if match[ri] and match[dri]:
                states=rec['codes'][row].copy();states[child]=records[dri]['codes'][drow,dj]
                for t in sorted(changed-{child}):
                    n=rec['layout'].nodes[t];l,r=int(states[n.left]),int(states[n.right])
                    states[t]=-1 if l<0 or r<0 else tables[n.op,l,r]
                pred_parent=-1 if states[j]<0 else int(pi[states[j]])
                pred_root=-1 if states[-1]<0 else int(pi[states[-1]])
            parent[pkey].add([pred_parent],[truth[j]]);root[rkey].add([pred_root],[truth[-1]])
            is_sensitive=mode=='different' and truth[-1]!=original[-1]
            if is_sensitive:sensitive[rkey].add([pred_root],[truth[-1]])
            diagnostics.append((ri,row,j,port,dri,drow,dj,new,pred_parent,int(truth[j]),pred_root,int(truth[-1]),int(is_sensitive)))
    coverage={str(k):len(v) for k,v in cells.items()}
    ps={k:v.result() for k,v in parent.items()};rs={k:v.result() for k,v in root.items()};ss={k:v.result() for k,v in sensitive.items()}
    gates=dict(cells=all(n==8 for n in coverage.values()),parents=all(passes(v,.9) for v in ps.values()),
               roots=all(passes(v,.8) for v in rs.values()),sensitive_roots=all(passes(v,.8) for v in ss.values()))
    return dict(parent=ps,root=rs,sensitive_root=ss,cell_counts=coverage,gates=gates,
                pass_all=all(gates.values()),triples=len(diagnostics)),np.asarray(diagnostics,dtype=np.int32)

def replacement_values(nodes,values,op,rule):
    out=values.astype(np.int16).copy()
    for j,n in enumerate(nodes):
        if n['op'] is None:continue
        a,b=out[:,n['left']],out[:,n['right']]
        if n['op']==op: out[:,j]=rule if isinstance(rule,int) else a if rule=='left' else b
        else:out[:,j]=algebra(n['op'],a,b)
    return out

def eligible_values(nodes,op,rule):
    sets=[];eligible=np.zeros(7,dtype=bool)
    for n in nodes:
        if n['op'] is None:s={(v,v) for v in range(7)}
        else:
            s=set()
            for a,aa in sets[n['left']]:
                for b,bb in sets[n['right']]:
                    new=(rule if isinstance(rule,int) else aa if rule=='left' else bb) if n['op']==op else algebra(n['op'],aa,bb)
                    s.add((algebra(n['op'],a,b),new))
            for a,b in s:
                if a!=b:eligible[a]=True
        sets.append(s)
    return eligible

def necessity_assay(sources,records,tables,pi,op_mapping,root_naming):
    results=[]
    for body in (0,1):
        candidates=list(range(7))+['left','right'];scores=[]
        for rule in candidates:
            errors=[]
            for rec in sources:
                pred=decoded(evaluate_codes(rec,tables,op_mapping,(body,rule))[:,-1],root_naming)
                true=rec['values'][:,-1];freq=np.bincount(true,minlength=7)
                weights=len(true)/(7*np.maximum(freq,1))
                errors.append(float(((pred!=true)*weights[true]).mean()))
            scores.append(float(np.mean(errors)))
        chosen=int(np.argmin(scores));rule=candidates[chosen]
        semantic_rule=int(pi[rule]) if isinstance(rule,int) else rule
        original={'small':Accuracy(),'large':Accuracy()};ablated={'small':Accuracy(),'large':Accuracy()}
        eligible={s:np.zeros(7,dtype=bool) for s in original}
        for rec in records:
            s='small' if rec['leaves']<=5 else 'large';op=op_mapping[body]
            eligible[s]|=eligible_values(rec['nodes'],op,semantic_rule)
            truth=replacement_values(rec['nodes'],rec['values'],op,semantic_rule)
            modified=decoded(evaluate_codes(rec,tables,op_mapping,(body,rule)),pi)
            base=decoded(rec['codes'],pi)
            for j,n in enumerate(rec['nodes']):
                if n['op'] is None:continue
                mask=truth[:,j]!=rec['values'][:,j]
                original[s].add(base[mask,j],rec['values'][mask,j])
                ablated[s].add(modified[mask,j],rec['values'][mask,j])
        strata={}
        for s in original:
            a=original[s].result(eligible[s]);b=ablated[s].result(eligible[s])
            decline=None if a['accuracy'] is None or b['accuracy'] is None else a['accuracy']-b['accuracy']
            strata[s]=dict(original=a,ablated=b,decline=decline,
                pass_gate=a['coverage'] and b['coverage'] and decline is not None and decline>=.2)
        results.append(dict(body=body,meaning=op_mapping[body],replacement=rule,semantic_replacement=semantic_rule,
                            candidate_source_errors=scores,strata=strata,pass_all=all(v['pass_gate'] for v in strata.values())))
    return dict(bodies=results,pass_all=all(r['pass_all'] for r in results))

def grade_suite(sources,records,tables,op_mapping,pi=None,root_naming=None):
    pi,calibration=fit_mapping(sources) if pi is None else (np.asarray(pi),None)
    root_naming=np.arange(7) if root_naming is None else np.asarray(root_naming)
    semantic=semantic_scores(records,pi,root_naming)
    table=table_scores(tables,pi,op_mapping)
    donor,triples=donor_assay(records,tables,pi,op_mapping)
    necessity=necessity_assay(sources,records,tables,pi,op_mapping,root_naming)
    usage=[]
    for k,op in enumerate(op_mapping):
        compound_inputs=0;positions=set();rows=set()
        for rec in records:
            if not structural_match(rec,op_mapping):continue
            for j,n in enumerate(rec['layout'].nodes):
                if n.op!=k:continue
                for port,c in enumerate((n.left,n.right)):
                    if rec['layout'].nodes[c].op>=0:compound_inputs+=len(rec['codes']);positions.add((port,n.depth,rec['leaves']))
                rows.update(map(tuple,rec['codes'][:,[n.left,n.right]].tolist()))
        usage.append(dict(body=k,meaning=op,compound_input_calls=compound_inputs,contexts=sorted(positions),visited_rows=sorted(rows)))
    naming=bool(np.array_equal(pi,root_naming))
    gates=dict(semantics=semantic['pass_all'],tables=table['pass_all'],donors=donor['pass_all'],
               necessity=necessity['pass_all'],root_naming=naming,actual_repeated_use=all(u['compound_input_calls']>1 and len(u['contexts'])>1 for u in usage))
    return dict(pi=pi.tolist(),calibration=calibration,op_mapping=op_mapping,semantic=semantic,tables=table,
                donor=donor,necessity=necessity,usage=usage,gates=gates,pass_all=all(gates.values())),triples

def load_records(world,model=None,parser=None,oracle=False):
    world=Path(world);source_meta=json.loads((world/'private_source.json').read_text())
    target_meta=json.loads((world/'private_targets.json').read_text())
    saved={};sources=[];records=[];parse_errors=[]
    def create(meta,images,values,key):
        layout=None
        try:layout,pred=infer_images(model,parser,images) if not oracle else (parser.parse(images[0]),values.astype(np.int8).copy())
        except ValueError as exc:pred=np.full_like(values,-1,dtype=np.int8);parse_errors.append(dict(key=key,error=str(exc)))
        aligned=np.full_like(values,-1,dtype=np.int8)
        if layout is not None:
            by_span={tuple(n.span):j for j,n in enumerate(layout.nodes)}
            for j,n in enumerate(meta['nodes']):
                p=by_span.get(tuple(n['span']))
                if p is not None and p<pred.shape[1]:aligned[:,j]=pred[:,p]
        saved[key]=aligned
        return dict(**meta,layout=layout,codes=aligned,values=values)
    with np.load(world/'public_source.npz') as public,np.load(world/'private_source.npz') as private:
        for meta in source_meta:
            j=meta['public_id'];m=dict(**meta,leaves=sum(n['op'] is None for n in meta['nodes']))
            sources.append(create(m,public[f'x_{j}'],private[f'v_{j}'],f'source_{j}'))
    for meta in target_meta:
        i=meta['index']
        with np.load(world/'public_targets'/f'{i:03d}.npz') as p,np.load(world/'private_targets'/f'{i:03d}.npz') as q:
            records.append(create(meta,p['images'],q['values'],f'target_{i}'))
    return sources,records,saved,parse_errors

def source_validation(world,model,parser):
    scores=[]
    with np.load(Path(world)/'public_source.npz') as public:
        for j in range(8):
            accuracy=Accuracy()
            try:_,codes=infer_images(model,parser,public[f'vx_{j}']);pred=codes[:,-1]
            except ValueError:pred=np.full(len(public[f'vy_{j}']),-1)
            accuracy.add(pred,public[f'vy_{j}']);scores.append(accuracy.result(minimum=1))
    return scores

def grade_run(world,run):
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    run=Path(run)
    identity=dict(**grader_identity(world),checkpoint_sha256=file_digest(run/'final.pt'))
    if (run/'grading_complete.json').exists():
        old=json.loads((run/'grading_complete.json').read_text())
        if old['identity']!=identity:raise ValueError('Completed grading identity changed')
        for name,sha in old['outputs'].items():
            if file_digest(run/name)!=sha:raise ValueError('Completed grading output changed')
        return
    checkpoint=torch.load(run/'final.pt',weights_only=False)
    if checkpoint['proposal_sha256']!=APPROVED_HASH or checkpoint['identity']['implementation']['composition_core.py']!=identity['core_sha256']:
        raise ValueError('Checkpoint and grading encoder versions disagree')
    model=VisualEncoder(checkpoint['seed']);model.load_state_dict(checkpoint['model']);model.eval()
    for p in model.parameters():p.requires_grad_(False)
    parser=PixelParser.from_json(checkpoint['parser']);before=digest(model);start=time.monotonic()
    sources,records,saved,errors=load_records(world,model,parser)
    op_mapping,op_fit=fit_op_mapping(sources)
    tables=model.bodies.argmax(-1).numpy()
    result,triples=grade_suite(sources,records,tables,op_mapping)
    result.update(condition=checkpoint['condition'],seed=checkpoint['seed'],op_calibration=op_fit,
                  parse_errors=errors,source_validation=source_validation(world,model,parser),
                  source_root_training=[float(np.mean([np.mean(r['codes'][r['values'][:,-1]==v,-1]==v) for v in range(7)])) for r in sources],
                  model_before=before,model_after=digest(model),frozen=before==digest(model),seconds=time.monotonic()-start)
    # Runtime gradient audit is a distinct prerequisite, not inferred from semantics.
    audits=json.loads((run/'reuse_gradient_audit.json').read_text())
    gradient_checks={}
    for step,audit in audits.items():
        active=audit['active']['parameters'];blocked=audit['blocked']['parameters']
        gradient_checks[step]=dict(active_all_visual=all(v['gradient_norm']>0 and v['update_norm']>0 for n,v in active.items() if n!='bodies'),
            blocked_all_visual=all(v['grad_is_none'] and v['update_norm']==0 for n,v in blocked.items() if n!='bodies'))
    result['gradient_checks']=gradient_checks
    result['actual_reuse_visual_update_observed']=(checkpoint['condition']=='reuse' and any(v['active_all_visual'] for v in gradient_checks.values()))
    # A control's structural verdict cannot depend on an unused counterfactual
    # objective. Zero active gradients at convergence are reported, not called
    # a broken graph. The independent code audit checks that path separately.
    result['gates']['detach_correct']=len(gradient_checks)==3 and all(v['blocked_all_visual'] for v in gradient_checks.values())
    result['gates']['operator_gate']=op_fit['agreement']==1.
    result['gates']['frozen']=result['frozen'];result['pass_all']=all(result['gates'].values())
    np.savez_compressed(run/'frozen_predictions.npz',**saved)
    np.savez_compressed(run/'donor_replay.npz',triples=triples)
    save_json(run/'grading.json',result)
    save_json(run/'grading_complete.json',dict(pass_all=result['pass_all'],model_digest=before,seconds=result['seconds'],identity=identity,
        outputs={name:file_digest(run/name) for name in ('grading.json','frozen_predictions.npz','donor_replay.npz')}))
    return result

def reference_assay(world,output):
    """Independent semantic witnesses calibrate the finite grader, not learning."""
    world=Path(world);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    from composition_core import PublicCorpus
    parser=PublicCorpus(world/'public_source.npz').parser
    sources,records,_,errors=load_records(world,parser=parser,oracle=True)
    op_mapping,opfit=fit_op_mapping(sources)
    a,b=np.indices((7,7));tables=np.stack([algebra(op,a,b) for op in op_mapping]).astype(np.int8)
    result,triples=grade_suite(sources,records,tables,op_mapping)
    save_json(output/'symbolic_full.json',result);np.savez_compressed(output/'symbolic_donor_replay.npz',triples=triples)
    if errors or not result['pass_all']:raise AssertionError('Perfect symbolic reference failed; no learner campaign allowed')
    summary={'symbolic':dict(pass_all=True,gates=result['gates'])}
    # All transformed representations are grader-only; no oracle enters a learner.
    def transform(fn):
        def one(rec):
            r=rec.copy();r['codes']=fn(rec);return r
        return [one(r) for r in sources],[one(r) for r in records]
    for kind in ('leaf_only','root_cache','random','projection','depth_gauge','global_recode'):
        naming=np.arange(7);other_tables=tables.copy()
        if kind=='leaf_only':
            def fn(r):
                p=np.full_like(r['codes'],-1)
                for j,n in enumerate(r['nodes']):
                    if n['op'] is None:p[:,j]=r['values'][:,j]
                return p
        elif kind=='root_cache':
            def fn(r):
                p=np.full_like(r['codes'],-1);p[:,-1]=r['values'][:,-1];return p
        elif kind in ('random','projection'):
            other_tables=np.random.default_rng(183).integers(0,7,(2,7,7),dtype=np.int8) if kind=='random' else np.stack([a,b]).astype(np.int8)
            def fn(r):return evaluate_codes(r,other_tables,op_mapping)
        elif kind=='depth_gauge':
            def fn(r):return np.stack([(r['values'][:,j]+n['depth'])%7 for j,n in enumerate(r['nodes'])],1).astype(np.int8)
        else:
            rho=np.array([3,0,6,1,5,2,4]);inverse=np.argsort(rho)
            other_tables=rho[tables[:,inverse[:,None],inverse[None,:]]]
            naming=inverse
            def fn(r):return rho[r['values']].astype(np.int8)
        ss,rr=transform(fn)
        score,replay=grade_suite(ss,rr,other_tables,op_mapping,root_naming=naming)
        expected=kind=='global_recode'
        if score['pass_all']!=expected:raise AssertionError(f'Wrong reference verdict: {kind}')
        summary[kind]=dict(pass_all=score['pass_all'],expected=expected,gates=score['gates'],
                           external_root_accuracy=1. if kind in ('leaf_only','root_cache','depth_gauge') else None)
        save_json(output/f'{kind}.json',score)
    save_json(output/'reference_complete.json',dict(pass_all=True,references=summary,op_fit=opfit,identity=grader_identity(world)))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--world',required=True);p.add_argument('--run');p.add_argument('--references')
    args=p.parse_args()
    if args.references:reference_assay(args.world,args.references)
    elif args.run:grade_run(args.world,args.run)
    else:p.error('Choose --run or --references')
