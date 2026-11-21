"""Existing independent audit, with explicit budget parameters only.
Generated replacements are recorded; semantic/donor/necessity replay unchanged.
"""
from audit_composition_postrun import *

def audit_one(run,world,core,expected_config):
    warm,main,final=(expected_config[k] for k in ("warm_steps","main_steps","final_steps"))
    total=warm+main+final
    run=Path(run);start=time.monotonic();saved=json.loads((run/'grading.json').read_text())
    train=json.loads((run/'training_complete.json').read_text());checkpoint=torch.load(run/'final.pt',weights_only=False)
    complete=json.loads((run/'grading_complete.json').read_text());manifest=json.loads((run/'training_manifest.json').read_text())
    assert checkpoint['step']==train['steps']==total
    assert checkpoint['config']==expected_config
    assert checkpoint['identity']==train['identity']==manifest['identity']
    accepted=json.loads((run.parent.parent/'ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json').read_text())
    assert checkpoint['proposal_sha256']==checkpoint['identity']['proposal_sha256']==accepted['proposal_sha256']
    for name,value in checkpoint['identity']['implementation'].items():assert sha(run.parent.parent/'sources'/name)==value
    assert checkpoint['identity']['source_sha256']==sha(world.path/'public_source.npz')
    assert train['final_sha256']==complete['identity']['checkpoint_sha256']==sha(run/'final.pt')
    assert json.dumps(checkpoint['parser'],sort_keys=True)==json.dumps(manifest['parser'],sort_keys=True)
    assert manifest['root_naming']==list(range(7))
    assert train['examples']==64*warm+320*(main+final) and train['outer_backward_calls']==total
    assert train['cnn_forward_calls']==total
    assert train['table_forward_layout_calls']==warm+main*(5 if checkpoint['condition']=='ordinary' else 10)+8*final
    assert train['inner_gradient_calls']==(0 if checkpoint['condition']=='ordinary' else 4*main)
    assert train['diagnostic_outer_backward_calls']==6 and train['diagnostic_inner_gradient_calls']==24
    pre_final=torch.load(run/'pre_final.pt',weights_only=False)
    assert pre_final['step']==warm+main and pre_final['identity']==checkpoint['identity']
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
    audits=json.loads((run/'reuse_gradient_audit.json').read_text());assert set(audits)=={'0',str(main//2),str(main-1)}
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
