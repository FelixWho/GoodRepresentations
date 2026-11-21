"""Independent frozen-output replay, separate from the accepted scientific code.

This script imports only the snapshot encoder for whole-image re-encoding;
all grading, interventions and pass rules below are independently calculated.
It never trains or changes a campaign checkpoint.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def field(op,a,b):return (a+b if op=='S' else a*b)%7


def name_codes(codes,naming):
    out=np.full(np.shape(codes),-1,dtype=np.int16);valid=np.asarray(codes)>=0
    assert np.all(np.asarray(codes)[valid]<7)
    out[valid]=np.asarray(naming)[np.asarray(codes)[valid]]
    return out


class Counts:
    def __init__(self):self.total=np.zeros(7,dtype=np.int64);self.right=np.zeros(7,dtype=np.int64)
    def add(self,pred,true):
        pred=np.asarray(pred).ravel();true=np.asarray(true).ravel()
        for value in range(7):
            selected=true==value;self.total[value]+=int(selected.sum())
            self.right[value]+=int(((pred==value)&selected).sum())
    def score(self,eligible=None):
        e=np.ones(7,dtype=bool) if eligible is None else np.asarray(eligible,dtype=bool)
        coverage=bool(e.any() and (self.total[e]>=32).all())
        acc=None if not e.any() or (self.total[e]==0).any() else float(np.mean(self.right[e]/self.total[e]))
        return dict(accuracy=acc,coverage=coverage,counts=self.total.tolist(),correct=self.right.tolist(),eligible=e.tolist())


def compare_score(actual,saved):
    for key in ('coverage','counts','correct','eligible'):assert actual[key]==saved[key],(key,actual,saved)
    if actual['accuracy'] is None:assert saved['accuracy'] is None
    else:assert abs(actual['accuracy']-saved['accuracy'])<1e-12


def passed(score,threshold):return score['coverage'] and score['accuracy'] is not None and score['accuracy']>=threshold


class World:
    def __init__(self,path):
        self.path=Path(path)
        locked=json.loads((self.path/'data_complete.json').read_text())
        for name,value in locked['files'].items():assert sha(self.path/name)==value
        self.sources=json.loads((self.path/'private_source.json').read_text())
        self.targets=json.loads((self.path/'private_targets.json').read_text());self.eligibility={}
        self.source_values=[];self.source_images=[];self.target_values=[];self.target_images=[];self.sample_targets={}
        with np.load(self.path/'public_source.npz') as p,np.load(self.path/'private_source.npz') as q:
            for meta in self.sources:
                i=meta['public_id'];values=q[f'v_{i}'];images=p[f'x_{i}']
                assert np.array_equal(p[f'y_{i}'],values[:,-1])
                rows=np.array([0,len(images)//2,len(images)-1])
                self.source_values.append(values);self.source_images.append((images[0].copy(),images[rows].copy(),rows))
        chosen={0,5,6,41,42,263,264,327,328,391,392,455}
        for ri,meta in enumerate(self.targets):
            i=meta['index']
            with np.load(self.path/'private_targets'/f'{i:03d}.npz') as q:self.target_values.append(q['values'])
            with np.load(self.path/'public_targets'/f'{i:03d}.npz') as p:
                images=p['images'];self.target_images.append(images[0].copy())
                if ri in chosen:self.sample_targets[ri]=(images[[0,63,127]].copy(),np.array([0,63,127]))
        with np.load(self.path/'references'/'symbolic_donor_replay.npz') as p:self.oracle_replay=p['triples']
        self.reference_cells=json.loads((self.path/'references'/'symbolic_full.json').read_text())['donor']['cell_counts']
        self.verify_reference_truth()

    def verify_reference_truth(self):
        for entry in self.oracle_replay:
            ri,row,parent,port,di,dr,dj,new,pp,tp,pr,tr,sensitive=map(int,entry)
            meta=self.targets[ri];nodes=meta['nodes'];child=nodes[parent]['left' if port==0 else 'right']
            assert self.targets[di]['nodes'][dj]['op'] is not None
            assert int(self.target_values[di][dr,dj])==new and (ri,row)!=(di,dr)
            def evaluate(index):
                if index==child:return new
                n=nodes[index]
                if n['op'] is None:return int(self.target_values[ri][row,index])
                return field(n['op'],evaluate(n['left']),evaluate(n['right']))
            expected_parent=evaluate(parent);expected_root=evaluate(len(nodes)-1)
            assert pp==tp==expected_parent and pr==tr==expected_root
            old=int(self.target_values[ri][row,child]);oldroot=int(self.target_values[ri][row,-1])
            assert sensitive==int(old!=new and expected_root!=oldroot)

    def eligible(self,ri,op,rule):
        key=(ri,op,rule)
        if key in self.eligibility:return self.eligibility[key]
        nodes=self.targets[ri]['nodes'];eligible=np.zeros(7,dtype=bool)
        def visit(index):
            n=nodes[index]
            if n['op'] is None:return {(v,v) for v in range(7)}
            pairs=set();left,right=visit(n['left']),visit(n['right'])
            for a,aa in left:
                for b,bb in right:
                    altered=(rule if isinstance(rule,int) else aa if rule=='left' else bb) if n['op']==op else field(n['op'],aa,bb)
                    value=field(n['op'],a,b);pairs.add((value,altered))
                    if value!=altered:eligible[value]=True
            return pairs
        visit(len(nodes)-1);self.eligibility[key]=eligible;return eligible


def mapping(source_codes,world):
    matrix=np.zeros((7,7))
    for compound in (False,True):
        counts=np.zeros((7,7));denom=np.zeros(7)
        for meta,codes,values in zip(world.sources,source_codes,world.source_values):
            for j,node in enumerate(meta['nodes']):
                if (node['op'] is not None)!=compound:continue
                for value in range(7):
                    rows=values[:,j]==value;denom[value]+=rows.sum()
                    for state in range(7):counts[state,value]+=((codes[:,j]==state)&rows).sum()
        matrix+=counts/np.maximum(denom,1)[None,:]/14
    permutations=list(itertools.permutations(range(7)))
    scores=[sum(matrix[i,p[i]] for i in range(7)) for p in permutations]
    index=int(np.argmax(scores));return np.array(permutations[index]),float(scores[index])


def layout_equal(layout,nodes,ops):
    if layout is None or len(layout.nodes)!=len(nodes):return False
    for n,p in zip(nodes,layout.nodes):
        if tuple(n['span'])!=tuple(p.span) or p.depth!=n['depth']:return False
        if n['op'] is None:
            if p.op>=0 or p.leaf!=n['leaf']:return False
        elif p.op<0 or ops[p.op]!=n['op'] or p.left!=n['left'] or p.right!=n['right']:return False
    return True


def execute(codes,nodes,ops,tables,valid=True,replacement=None):
    if not valid:return np.full_like(codes,-1)
    out=np.full_like(codes,-1)
    def visit(j):
        n=nodes[j]
        if n['op'] is None:out[:,j]=codes[:,j];return out[:,j]
        a,b=visit(n['left']),visit(n['right']);good=(a>=0)&(b>=0);k=ops.index(n['op'])
        if replacement is not None and k==replacement[0]:
            rule=replacement[1];value=np.full(len(codes),rule) if isinstance(rule,int) else a if rule=='left' else b
            out[good,j]=value[good]
        else:out[good,j]=tables[k,a[good],b[good]]
        return out[:,j]
    visit(len(nodes)-1);return out


def modified_truth(values,nodes,op,rule):
    out=np.empty_like(values,dtype=np.int16)
    def visit(j):
        n=nodes[j]
        if n['op'] is None:out[:,j]=values[:,j]
        else:
            a,b=visit(n['left']),visit(n['right'])
            out[:,j]=(rule if isinstance(rule,int) else a if rule=='left' else b) if n['op']==op else field(n['op'],a,b)
        return out[:,j]
    visit(len(nodes)-1);return out


def audit_one(run,world,core):
    run=Path(run);start=time.monotonic();saved=json.loads((run/'grading.json').read_text())
    train=json.loads((run/'training_complete.json').read_text());checkpoint=torch.load(run/'final.pt',weights_only=False)
    complete=json.loads((run/'grading_complete.json').read_text());manifest=json.loads((run/'training_manifest.json').read_text())
    assert checkpoint['step']==train['steps']==4250
    assert checkpoint['config']==dict(warm_steps=1000,main_steps=3000,final_steps=250,batch=64,lr=.001,inner_steps=4,inner_lr=.1,gradient_clip=5.)
    assert checkpoint['identity']==train['identity']==manifest['identity']
    accepted=json.loads((run.parent.parent/'ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json').read_text())
    assert checkpoint['proposal_sha256']==checkpoint['identity']['proposal_sha256']==accepted['proposal_sha256']
    for name,value in checkpoint['identity']['implementation'].items():assert sha(run.parent.parent/'sources'/name)==value
    assert checkpoint['identity']['source_sha256']==sha(world.path/'public_source.npz')
    assert train['final_sha256']==complete['identity']['checkpoint_sha256']==sha(run/'final.pt')
    assert json.dumps(checkpoint['parser'],sort_keys=True)==json.dumps(manifest['parser'],sort_keys=True)
    assert manifest['root_naming']==list(range(7))
    assert train['examples']==1104000 and train['outer_backward_calls']==4250
    assert train['cnn_forward_calls']==4250
    assert train['table_forward_layout_calls']==(18000 if checkpoint['condition']=='ordinary' else 33000)
    assert train['inner_gradient_calls']==(0 if checkpoint['condition']=='ordinary' else 12000)
    assert train['diagnostic_outer_backward_calls']==6 and train['diagnostic_inner_gradient_calls']==24
    pre_final=torch.load(run/'pre_final.pt',weights_only=False)
    assert pre_final['step']==4000 and pre_final['identity']==checkpoint['identity']
    for name,value in complete['outputs'].items():assert sha(run/name)==value
    model=core.VisualEncoder(checkpoint['seed']);assert core.digest(model)==manifest['initial_digest']
    model.load_state_dict(checkpoint['model']);model.eval()
    for p in model.parameters():p.requires_grad_(False)
    digest=core.digest(model)
    assert digest==checkpoint['model_digest']==train['model_digest']==complete['model_digest']==saved['model_before']==saved['model_after']
    assert saved['frozen']
    parser=core.PixelParser.from_json(checkpoint['parser']);layouts=[];source_layouts=[]
    for images,_,_ in world.source_images:
        try:source_layouts.append(parser.parse(images))
        except ValueError:source_layouts.append(None)
    recorded_groups={g['public_id']:g for g in manifest['source_groups']}
    for meta,layout,values in zip(world.sources,source_layouts,world.source_values):
        recorded=recorded_groups[meta['public_id']]
        assert layout is not None and layout.hash==recorded['hash'] and len(values)==recorded['count']
        weights=(len(values)/(7*np.bincount(values[:,-1],minlength=7))).astype(np.float32)
        assert np.array_equal(weights,np.asarray(recorded['class_weights'],dtype=np.float32))
    opcounts=np.zeros((2,2),dtype=np.int64);expected=0
    for meta,layout,values in zip(world.sources,source_layouts,world.source_values):
        by_span={} if layout is None else {n.span:n for n in layout.nodes}
        for node in meta['nodes']:
            if node['op'] is None:continue
            expected+=len(values);p=by_span.get(tuple(node['span']))
            if p is not None and p.op>=0:opcounts[p.op,int(node['op']=='P')]+=len(values)
    score=[int(opcounts[0,0]+opcounts[1,1]),int(opcounts[0,1]+opcounts[1,0])]
    ops=['S','P'] if score[0]>=score[1] else ['P','S'];assert ops==saved['op_mapping']
    assert abs(saved['op_calibration']['agreement']-max(score)/expected)<1e-12
    for image in world.target_images:
        try:layouts.append(parser.parse(image))
        except ValueError:layouts.append(None)
    valid_source=[layout_equal(p,m['nodes'],ops) for p,m in zip(source_layouts,world.sources)]
    valid_target=[layout_equal(p,m['nodes'],ops) for p,m in zip(layouts,world.targets)]
    with np.load(run/'frozen_predictions.npz') as data:
        source_codes=[data[f'source_{m["public_id"]}'] for m in world.sources]
        target_codes=[data[f'target_{m["index"]}'] for m in world.targets]
    pi,objective=mapping(source_codes,world);assert pi.tolist()==saved['pi']
    assert abs(objective-saved['calibration']['objective'])<1e-12
    tables=model.bodies.argmax(-1).numpy();native_states=0
    for meta,codes,valid in zip(world.sources+world.targets,source_codes+target_codes,valid_source+valid_target):
        if valid:assert np.array_equal(execute(codes,meta['nodes'],ops,tables),codes)
        native_states+=codes.size
    semantic=collections.defaultdict(Counts)
    for meta,codes,values in zip(world.targets,target_codes,world.target_values):
        sem=name_codes(codes,pi);size='small' if meta['leaves']<=5 else str(meta['leaves'])
        for j,n in enumerate(meta['nodes']):
            kind='leaf' if n['op'] is None else 'compound'
            names=[f'{size}/{kind}',f'depth_{n["depth"]}/{kind}']
            if n['op'] is not None:
                names.append(f'{size}/operator_{n["op"]}')
                if any(meta['nodes'][c]['op']==n['op'] for c in (n['left'],n['right'])):names.append(f'{size}/novel_{n["op"]}{n["op"]}')
            for name in names:semantic[name].add(sem[:,j],values[:,j])
        semantic[f'{size}/root_compound'].add(sem[:,-1],values[:,-1]);semantic[f'{size}/root_outcome'].add(codes[:,-1],values[:,-1])
    assert set(semantic)==set(saved['semantic']['scores'])
    scores={key:value.score() for key,value in semantic.items()}
    for key,value in scores.items():compare_score(value,saved['semantic']['scores'][key])
    semgates={}
    for size in ('small','6','7','8'):
        for kind,limit in (('leaf',.95),('compound',.9),('novel_SS',.9),('novel_PP',.9)):semgates[f'{size}/{kind}']=passed(scores[f'{size}/{kind}'],limit)
        if size!='small':semgates[f'{size}/root_compound']=passed(scores[f'{size}/root_compound'],.8)
    assert semgates==saved['semantic']['gates']
    table_pass=[];inverse=np.argsort(pi)
    for k,op in enumerate(ops):
        count=sum(int(pi[tables[k,inverse[a],inverse[b]]])==field(op,a,b) for a in range(7) for b in range(7))
        assert count==saved['tables']['bodies'][k]['correct'] and (count>=47)==saved['tables']['bodies'][k]['pass_gate'];table_pass.append(count>=47)
    with np.load(run/'donor_replay.npz') as data:replay=data['triples']
    oracle=world.oracle_replay
    assert replay.shape==oracle.shape and np.array_equal(replay[:,:8],oracle[:,:8])
    assert np.array_equal(replay[:,[9,11,12]],oracle[:,[9,11,12]])
    assert saved['donor']['cell_counts']==world.reference_cells
    parent=collections.defaultdict(Counts);root=collections.defaultdict(Counts);sensitive=collections.defaultdict(Counts)
    for entry in replay:
        ri,row,j,port,di,dr,dj,new,predparent,trueparent,predroot,trueroot,flag=map(int,entry)
        meta=world.targets[ri];nodes=meta['nodes'];child=nodes[j]['left' if port==0 else 'right']
        donor_code=int(target_codes[di][dr,dj]);memo={}
        def predict(index):
            if index==child:return donor_code
            if index in memo:return memo[index]
            n=nodes[index]
            if n['op'] is None:value=int(target_codes[ri][row,index])
            else:
                a,b=predict(n['left']),predict(n['right']);value=-1 if min(a,b)<0 else int(tables[ops.index(n['op']),a,b])
            memo[index]=value;return value
        if valid_target[ri] and valid_target[di]:
            p,r=predict(j),predict(len(nodes)-1);p=-1 if p<0 else int(pi[p]);r=-1 if r<0 else int(pi[r])
        else:p=r=-1
        assert p==predparent and r==predroot
        size='small' if meta['leaves']<=5 else str(meta['leaves']);donor_op=world.targets[di]['nodes'][dj]['op']
        parent[f'{size}/{nodes[j]["op"]}/port{port}/donor{donor_op}'].add([p],[trueparent]);rkey=f'{size}/port{port}'
        root[rkey].add([r],[trueroot])
        if flag:sensitive[rkey].add([r],[trueroot])
    for name,values in (('parent',parent),('root',root),('sensitive_root',sensitive)):
        assert set(values)==set(saved['donor'][name])
        for key,value in values.items():compare_score(value.score(),saved['donor'][name][key])
    donor_gates=dict(cells=all(v==8 for v in saved['donor']['cell_counts'].values()) and len(saved['donor']['cell_counts'])==3136,
        parents=all(passed(v.score(),.9) for v in parent.values()),roots=all(passed(v.score(),.8) for v in root.values()),sensitive_roots=all(passed(v.score(),.8) for v in sensitive.values()))
    assert donor_gates==saved['donor']['gates']
    necessity=[];max_candidate_error=0.
    for k,op in enumerate(ops):
        candidate=[]
        for rule in list(range(7))+['left','right']:
            errors=[]
            for meta,codes,values,valid in zip(world.sources,source_codes,world.source_values,valid_source):
                pred=execute(codes,meta['nodes'],ops,tables,valid,(k,rule))[:,-1]
                errors.append(np.mean([np.mean(pred[values[:,-1]==v]!=v) for v in range(7)]))
            candidate.append(float(np.mean(errors)))
        stored=saved['necessity']['bodies'][k];delta=float(np.max(np.abs(np.array(candidate)-stored['candidate_source_errors'])))
        max_candidate_error=max(max_candidate_error,delta);assert delta<1e-12
        rule=stored['replacement'];index=rule if isinstance(rule,int) else 7 if rule=='left' else 8
        assert candidate[index]<=min(candidate)+1e-12
        semantic_rule=int(pi[rule]) if isinstance(rule,int) else rule
        original=collections.defaultdict(Counts);changed=collections.defaultdict(Counts);eligible={s:np.zeros(7,dtype=bool) for s in ('small','large')}
        for ri,(meta,codes,values,valid) in enumerate(zip(world.targets,target_codes,world.target_values,valid_target)):
            size='small' if meta['leaves']<=5 else 'large';eligible[size]|=world.eligible(ri,op,semantic_rule)
            truth=modified_truth(values,meta['nodes'],op,semantic_rule)
            pred=name_codes(execute(codes,meta['nodes'],ops,tables,valid,(k,rule)),pi);base=name_codes(codes,pi)
            for j,n in enumerate(meta['nodes']):
                if n['op'] is None:continue
                mask=truth[:,j]!=values[:,j];original[size].add(base[mask,j],values[mask,j]);changed[size].add(pred[mask,j],values[mask,j])
        gates=[]
        for size in ('small','large'):
            a,b=original[size].score(eligible[size]),changed[size].score(eligible[size]);ss=stored['strata'][size]
            compare_score(a,ss['original']);compare_score(b,ss['ablated'])
            decline=None if a['accuracy'] is None or b['accuracy'] is None else a['accuracy']-b['accuracy']
            assert decline==ss['decline'];gates.append(a['coverage'] and b['coverage'] and decline is not None and decline>=.2)
        necessity.append(all(gates));assert all(gates)==stored['pass_all']
    audits=json.loads((run/'reuse_gradient_audit.json').read_text());assert set(audits)=={'0','1500','2999'}
    actual=False
    for key,entry in audits.items():
        assert entry['active']['loss']==entry['blocked']['loss']
        active=entry['active']['parameters'];blocked=entry['blocked']['parameters']
        keys=[name for name in active if name!='bodies']
        flag=all(active[n]['gradient_norm']>0 and active[n]['update_norm']>0 for n in keys)
        assert flag==saved['gradient_checks'][key]['active_all_visual'];actual|=flag
        assert all(blocked[n]['grad_is_none'] and blocked[n]['gradient_norm']==0 and blocked[n]['update_norm']==0 for n in keys)
    assert saved['actual_reuse_visual_update_observed']==(checkpoint['condition']=='reuse' and actual)
    usage=[]
    for body,op in enumerate(ops):
        calls=0;contexts=set();visited=set()
        for meta,layout,codes,valid in zip(world.targets,layouts,target_codes,valid_target):
            if not valid:continue
            for node in layout.nodes:
                if node.op!=body:continue
                for port,child in enumerate((node.left,node.right)):
                    if layout.nodes[child].op>=0:
                        calls+=len(codes);contexts.add((port,node.depth,meta['leaves']))
                visited.update(map(tuple,codes[:,[node.left,node.right]].tolist()))
        usage.append(dict(body=body,meaning=op,compound_input_calls=calls,contexts=sorted(map(list,contexts)),visited_rows=sorted(map(list,visited))))
    assert usage==saved['usage']
    image_checks=0
    def check_images(images,rows,meta,codes):
        nonlocal image_checks
        layout,pred=core.infer_images(model,parser,images)
        by_span={n.span:j for j,n in enumerate(layout.nodes)}
        for j,n in enumerate(meta['nodes']):assert np.array_equal(pred[:,by_span[tuple(n['span'])]],codes[rows,j])
        image_checks+=len(images)
    for meta,codes,(_,images,rows) in zip(world.sources,source_codes,world.source_images):check_images(images,rows,meta,codes)
    for ri,(images,rows) in world.sample_targets.items():check_images(images,rows,world.targets[ri],target_codes[ri])
    assert core.digest(model)==digest
    gates=dict(semantics=all(semgates.values()),tables=all(table_pass),donors=all(donor_gates.values()),necessity=all(necessity),root_naming=np.array_equal(pi,np.arange(7)),
        actual_repeated_use=all(u['compound_input_calls']>1 and len(u['contexts'])>1 for u in usage),detach_correct=True,operator_gate=max(score)==expected,frozen=True)
    assert gates==saved['gates'];assert all(gates.values())==saved['pass_all']
    return dict(passed=True,condition=checkpoint['condition'],seed=checkpoint['seed'],run=str(run),model_digest=digest,
        native_states_recomputed=native_states,donor_cases_replayed=len(replay),whole_images_reencoded=image_checks,
        semantic_strata=len(scores),maximum_candidate_error_difference=max_candidate_error,scientific_pass_all=saved['pass_all'],
        actual_reuse_visual_update_observed=saved['actual_reuse_visual_update_observed'],
        compound_accuracies={s:scores[f'{s}/compound']['accuracy'] for s in ('small','6','7','8')},
        donor_parent_accuracies={k:v.score()['accuracy'] for k,v in parent.items()},
        donor_root_accuracies={k:v.score()['accuracy'] for k,v in root.items()},
        initial_digest=manifest['initial_digest'],final_data_rng=checkpoint['rng'],seconds=time.monotonic()-start)


def main(root):
    root=Path(root).resolve();sys.path.insert(0,str(root/'sources'));import composition_core as core
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False;torch.use_deterministic_algorithms(True)
    accepted=json.loads((root/'ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json').read_text())
    for name,value in accepted['files'].items():assert sha(root/'sources'/name)==value
    directory=root/'postrun_audit';directory.mkdir(exist_ok=True);worlds={};results=[]
    for i in range(3):
        for condition in ('reuse','ordinary','blocked'):
            for seed in (17,29,43):
                run=root/f'world_{i}'/f'{condition}_seed{seed}'
                if not (run/'grading_complete.json').exists():continue
                identity=dict(audit_code_sha256=sha(__file__),grading_complete_sha256=sha(run/'grading_complete.json'))
                path=directory/f'world_{i}_{condition}_{seed}.json'
                if path.exists() and json.loads(path.read_text()).get('identity')==identity:
                    result=json.loads(path.read_text())
                else:
                    if i not in worlds:worlds[i]=World(root/f'world_{i}')
                    result=audit_one(run,worlds[i],core);result['identity']=identity;result['world']=i;save(path,result)
                results.append(result)
                save(root/'postrun_audit_progress.json',dict(audited=len(results),total=27,results=results))
    record=dict(audited_runs=len(results),total_runs=27,complete=len(results)==27,all_available_passed=all(r['passed'] for r in results),
        passed=len(results)==27 and all(r['passed'] for r in results),
        donor_cases_replayed=sum(r['donor_cases_replayed'] for r in results),native_states_recomputed=sum(r['native_states_recomputed'] for r in results),
        whole_images_reencoded=sum(r['whole_images_reencoded'] for r in results),results=results)
    if len(results)==27 and (root/'summary.json').exists():
        summary=json.loads((root/'summary.json').read_text())
        by_condition={c:[r for r in results if r['condition']==c] for c in ('reuse','ordinary','blocked')}
        for c,rows in by_condition.items():
            passing=sum(r['scientific_pass_all'] for r in rows)
            renderer=[sum(r['scientific_pass_all'] for r in rows if r['world']==i) for i in range(3)]
            assert summary['conditions'][c]['passing_runs']==passing
            assert summary['conditions'][c]['robust_positive']==(passing>=8 and min(renderer)>=2)
        for world_index in range(3):
            for seed in (17,29,43):
                paired=[r for r in results if r['world']==world_index and r['seed']==seed]
                assert len({r['initial_digest'] for r in paired})==1
                assert all(r['final_data_rng']==paired[0]['final_data_rng'] for r in paired)
        paired_metrics={}
        for control in ('ordinary','blocked'):
            differences=[]
            for world_index in range(3):
                for seed in (17,29,43):
                    a=next(r for r in results if r['world']==world_index and r['seed']==seed and r['condition']=='reuse')
                    b=next(r for r in results if r['world']==world_index and r['seed']==seed and r['condition']==control)
                    comp=lambda r:np.mean(list(r['compound_accuracies'].values()))
                    donor=lambda r:np.mean(list(r['donor_parent_accuracies'].values()))
                    differences.append(dict(world=world_index,seed=seed,compound=float(comp(a)-comp(b)),donor=float(donor(a)-donor(b))))
            expected=summary['paired'][control]
            for a,b in zip(differences,expected['pairs']):
                assert a['world']==b['world'] and a['seed']==b['seed']
                assert abs(a['compound']-b['compound'])<1e-12 and abs(a['donor']-b['donor'])<1e-12
            cm=float(np.median([v['compound'] for v in differences]));dm=float(np.median([v['donor'] for v in differences]))
            assert abs(cm-expected['median_compound'])<1e-12 and abs(dm-expected['median_donor'])<1e-12
            paired_metrics[control]=(cm,dm)
        reuse=by_condition['reuse'];passing=sum(r['scientific_pass_all'] for r in reuse)
        by_world=[sum(r['scientific_pass_all'] for r in reuse if r['world']==i) for i in range(3)]
        robust=passing>=8 and min(by_world)>=2
        benefit=robust and all(r['actual_reuse_visual_update_observed'] for r in reuse if r['scientific_pass_all']) and all(
            passing>sum(r['scientific_pass_all'] for r in by_condition[c]) and cm>0 and dm>0 for c,(cm,dm) in paired_metrics.items())
        assert summary['incremental_objective_benefit']==benefit
        assert summary['structural_positive']==robust
        assert summary['any_condition_structural_positive']==any(summary['conditions'][c]['robust_positive'] for c in by_condition)
        record['summary_verified']=True
    else:record['summary_verified']=False
    save(root/'postrun_audit.json',record)
    text=['# Independent postrun audit','',f'Audited {len(results)} of 27 completed experiment runs.',
          f'Independently replayed {record["donor_cases_replayed"]:,} donor cases, checked {record["native_states_recomputed"]:,} saved native states, and re-encoded {record["whole_images_reencoded"]:,} whole images.',
          '', 'The audit checks output/checkpoint identities, the fixed training budgets, source-only global calibration, all semantic counts and gates, learned operation tables, donor parent and root execution, independent oracle answers, source-selected necessity and exact eligibility, runtime detach/update records, and frozen model predictions.',
          '', 'Audit correctness and scientific success are separate. Failed scientific gates are retained and do not mean replay failure.',
          '',f'Complete: {record["complete"]}. All available replay checks passed: {record["all_available_passed"]}. Summary checked: {record["summary_verified"]}.']
    (root/'postrun_audit.md').write_text('\n'.join(text)+'\n');print(json.dumps({k:v for k,v in record.items() if k!='results'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('campaign',type=Path);args=parser.parse_args();main(args.campaign)
