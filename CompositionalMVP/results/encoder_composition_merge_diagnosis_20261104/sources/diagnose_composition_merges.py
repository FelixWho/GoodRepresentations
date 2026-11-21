"""Source-only diagnosis of primitive collisions in the frozen composition MVP.

Does not modify the accepted learner, campaign, or checkpoints. No target files
are read. The oracle construction is a capacity/loss witness, never a learned
result. Warmup replays repeat the original updates, without additional epochs.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
import composition_core as core
from composition_train import Config, training_batches


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prototypes(corpus):
    patches = np.unique(corpus.groups[0].patches.reshape(-1, 24, 8), axis=0)
    assert len(patches) == 7
    lookup = {p.tobytes(): i for i, p in enumerate(patches)}
    ids = [np.array([lookup[p.tobytes()] for p in g.patches.reshape(-1, 24, 8)])
           .reshape(len(g.labels), g.layout.nleaves) for g in corpus.groups]
    return patches, ids


def prototype_logits(model, patches):
    with torch.no_grad():
        return model.local_logits(torch.from_numpy(patches).float().unsqueeze(1)/255)


def weighted_information_bound(corpus, ids, codes):
    """Best arbitrary decoder of all leaf IDs and layout; optimistic for learner."""
    bounds, accuracies, mixed = [], [], []
    for g, pids in zip(corpus.groups, ids):
        x = codes[pids]
        _, index = np.unique(x, axis=0, return_inverse=True)
        counts = np.zeros((index.max()+1, 7), dtype=np.float64)
        np.add.at(counts, (index, g.labels), g.class_weights[g.labels])
        mass = counts.sum(1, keepdims=True)
        probability = counts/mass
        nonzero = counts > 0
        bounds.append(float(-(counts[nonzero]*np.log(probability[nonzero])).sum()/len(g.labels)))
        accuracies.append(float(counts.max(1).sum()/len(g.labels)))
        mixed.append(int(((counts > 0).sum(1) > 1).sum()))
    return dict(ce_lower_bound=float(np.mean(bounds)),
                best_possible_balanced_accuracy=float(np.mean(accuracies)),
                per_layout_ce_lower_bound=bounds, ambiguous_leaf_tuples=sum(mixed))


def full_source_score(model, corpus, ids, codes):
    losses, accuracies = [], []
    with torch.no_grad():
        for g, pids in zip(corpus.groups, ids):
            states=F.one_hot(torch.from_numpy(codes[pids]).long(), 7).float()
            logits=model.evaluate(states, g.layout)
            y=torch.from_numpy(g.labels)
            w=torch.from_numpy(g.class_weights[g.labels])
            losses.append(float((F.cross_entropy(logits,y,reduction='none')*w).mean()))
            accuracies.append(float(((logits.argmax(-1)==y).float()*w).mean()))
    return dict(ordinary_ce=float(np.mean(losses)),balanced_accuracy=float(np.mean(accuracies)))


def distinguishability_witness(corpus, ids):
    # Find an observed three-leaf layout with an external right leaf. Holding
    # both other raw patch classes fixed must distinguish every pair of patches.
    for g, pids in zip(corpus.groups, ids):
        root=g.layout.nodes[-1]
        if g.layout.nleaves!=3 or g.layout.nodes[root.right].op>=0:
            continue
        selected=np.flatnonzero((pids[:,:2]==0).all(1))
        assert len(selected)==7
        by_id={int(pids[r,2]): int(g.labels[r]) for r in selected}
        assert len(by_id)==7
        if len(set(by_id.values()))!=7:
            continue
        return dict(public_id=g.public_id,rows=selected.tolist(),
                    raw_patch_class_to_observed_outcome=by_id,
                    distinguished_pairs=21,
                    meaning='All seven patch classes require distinct codes for perfect source prediction, with the other two observed patches held fixed.')
    raise AssertionError('Missing observed distinguishability witness')


def oracle_capacity_model(world, corpus, seed=17):
    """Explicit accepted-architecture weights, with private oracle semantics."""
    glyphs=np.load(world/'private_glyphs.npz')['glyphs']
    model=core.VisualEncoder(seed)
    metadata=json.loads((world/'private_source.json').read_text())
    by_public={g.public_id:g for g in corpus.groups}
    operation={}
    for m in metadata:
        for learned,private in zip(by_public[m['public_id']].layout.nodes,m['nodes']):
            if learned.op>=0:
                if learned.op in operation: assert operation[learned.op]==private['op']
                operation[learned.op]=private['op']
    with torch.no_grad():
        for p in model.parameters():p.zero_()
        model.conv1.weight[0,0,1,1]=1
        model.conv2.weight[0,0,1,1]=1
        mu=torch.from_numpy(glyphs).float().reshape(7,-1)/255
        model.output.weight[:,:24*8]=16*mu
        model.output.bias.copy_(-8*mu.square().sum(1))
        for op,kind in operation.items():
            for a in range(7):
                for b in range(7):
                    c=(a+b if kind=='S' else a*b)%7
                    model.bodies[op,a,b,c]=12
    return model


def encoded_from_logits(raw, local):
    counts=[len(b.patches) for b in raw]
    states=core.hard(local)
    return [core.EncodedBatch(b.layout,p.reshape(len(b.labels),b.layout.nleaves,7),
            torch.from_numpy(b.labels),torch.from_numpy(b.weights))
            for b,p in zip(raw,states.split(counts))]


def scale_probe(model, raw, scales, prototypes=None, prototype_codes=None):
    x=torch.from_numpy(np.concatenate([b.patches for b in raw])).float().unsqueeze(1)/255
    with torch.no_grad():base=model.local_logits(x)
    agreement=None
    if prototypes is not None:
        # Renderer noise is bounded by eight around foreground 64/192. This
        # read-only comparison uses anonymous pixel equality, never meanings.
        noisy=np.concatenate([b.patches for b in raw])
        clean=np.where(noisy==0,0,np.where(noisy<128,64,192)).astype(np.uint8)
        lookup={p.tobytes():i for i,p in enumerate(prototypes)}
        pids=np.array([lookup[p.tobytes()] for p in clean])
        agreement=float(np.mean(base.argmax(-1).numpy()==prototype_codes[pids]))
    results=[];reference=None
    for scale in scales:
        local=(base*scale).detach().requires_grad_(True)
        encoded=encoded_from_logits(raw,local)
        ordinary=torch.stack([core.root_loss(model,b) for b in encoded]).mean()
        reuse,fast=core.reuse_loss(model,encoded)
        combined=.5*(ordinary+reuse)
        rg,rb=torch.autograd.grad(reuse,(local,model.bodies),retain_graph=True)
        cg,cb=torch.autograd.grad(combined,(local,model.bodies))
        values=dict(scale=scale,ordinary=float(ordinary.detach()),reuse=float(reuse.detach()),
            combined=float(combined.detach()),reuse_local_gradient_norm=float(rg.norm()),
            combined_local_gradient_norm=float(cg.norm()),
            reuse_gradient_through_rescaling_norm=float((scale*rg).norm()),
            combined_gradient_through_rescaling_norm=float((scale*cg).norm()),
            body_gradient_norm=float(cb.norm()),zero_local_gradient_entries=int((cg==0).sum()),
            local_gradient_entries=cg.numel(),noisy_patch_code_agreement=agreement)
        current=(local.detach().argmax(-1),fast.detach(),rb.detach(),cb.detach(),values)
        if reference is None:reference=current
        assert torch.equal(current[0],reference[0]), 'Scale changed a forward leaf ID'
        assert torch.equal(current[1],reference[1]), 'Scale changed the adapted tables'
        assert torch.equal(current[2],reference[2]) and torch.equal(current[3],reference[3])
        for name in ('ordinary','reuse','combined'):
            assert values[name]==reference[4][name], 'Scale changed the actual objective'
        results.append(values)
    return results


def frozen_diagnosis(campaign, output):
    rows=[];worlds=[]
    scales=(1.,.5,.25,.1,2.,4.)
    for wi in range(3):
        world=campaign/f'world_{wi}'
        corpus=core.PublicCorpus(world/'public_source.npz')
        patches,ids=prototypes(corpus)
        witness=distinguishability_witness(corpus,ids)
        oracle=oracle_capacity_model(world,corpus)
        codes=prototype_logits(oracle,patches).argmax(-1).numpy()
        assert len(set(codes))==7
        oracle_score=full_source_score(oracle,corpus,ids,codes)
        episodes=[training_batches(corpus,np.random.default_rng(2026110400+wi*100+j),'main',j,Config()) for j in range(8)]
        oracle_losses=[]
        for raw in episodes:
            encoded=core.encode_batches(oracle,raw)
            loss,ordinary,reuse=core.objective(oracle,encoded,'reuse')
            oracle_losses.append(dict(combined=float(loss.detach()),ordinary=float(ordinary.detach()),reuse=float(reuse.detach())))
            assert loss<.0001
        worlds.append(dict(world=wi,observed_distinguishability=witness,
            oracle_capacity_source_score=oracle_score,oracle_capacity_episode_losses=oracle_losses,
            oracle_note='Analytically assigned private-semantic CNN and table weights, not training or successful discovery.'))
        for condition in ('reuse','ordinary','blocked'):
            for seed in (17,29,43):
                run=world/f'{condition}_seed{seed}'
                checkpoint=torch.load(run/'final.pt',weights_only=False)
                model=core.VisualEncoder(seed);model.load_state_dict(checkpoint['model'])
                before=core.digest(model)
                codes=prototype_logits(model,patches).argmax(-1).numpy()
                # Independently check that prototype substitution exactly matches
                # all saved unaugmented source leaf encodings, not just seven inputs.
                with np.load(run/'frozen_predictions.npz') as saved:
                    for g,pids in zip(corpus.groups,ids):
                        actual=saved[f'source_{g.public_id}'][:,g.layout.leaf_nodes]
                        assert np.array_equal(actual,codes[pids])
                row=dict(world=wi,condition=condition,seed=seed,checkpoint_sha256=sha(run/'final.pt'),
                    source_prototype_codes=codes.tolist(),
                    source_score=full_source_score(model,corpus,ids,codes),
                    optimistic_information_bound=weighted_information_bound(corpus,ids,codes),
                    scale_interventions=[scale_probe(model,raw,scales,patches,codes) for raw in episodes])
                assert core.digest(model)==before
                rows.append(row)
                write(output/'frozen_diagnosis.json',dict(complete=len(rows)==27,worlds=worlds,rows=rows,
                    intervention='Only leaf-logit scale changed in temporary autograd graphs. No optimizer update, source-map change, or target access.'))
                print(json.dumps(dict(phase='frozen',runs=len(rows),world=wi,condition=condition,seed=seed,
                    source_ce=row['source_score']['ordinary_ce'],bound=row['optimistic_information_bound']['ce_lower_bound'])),flush=True)


def warmup_replay(campaign,output):
    rows=[]
    for wi in range(3):
        world=campaign/f'world_{wi}';corpus=core.PublicCorpus(world/'public_source.npz')
        patches,ids=prototypes(corpus)
        for seed in (17,29,43):
            run=world/f'reuse_seed{seed}'
            original=json.loads((run/'trace.json').read_text())
            original={r['step']:r for r in original if r['phase']=='warm'}
            model=core.VisualEncoder(seed);opt=torch.optim.Adam(model.parameters(),lr=.001)
            rng=np.random.default_rng(90000+seed);snapshots=[];changes=[];previous=None
            for step in range(1001):
                local=prototype_logits(model,patches)
                codes=local.argmax(-1).tolist();p=local.softmax(-1)
                if codes!=previous:
                    changes.append(dict(step=step,codes=codes));previous=codes
                if step%10==0 or step in (1,25,50):
                    snapshots.append(dict(step=step,codes=codes,used_codes=len(set(codes)),
                        median_peak=float(p.max(-1).values.median()),
                        median_centered_logit_norm=float((local-local.mean(-1,keepdim=True)).norm(dim=-1).median())))
                if step==1000:break
                batches=training_batches(corpus,rng,'warm',step,Config())
                encoded=core.encode_batches(model,batches)
                loss=torch.stack([core.root_loss(model,b) for b in encoded]).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                cnn_norm=float(torch.sqrt(sum(q.grad.square().sum() for _,q in model.visual_parameters())))
                body_norm=float(model.bodies.grad.norm())
                norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5))
                opt.step()
                if step+1 in original:
                    ref=original[step+1]
                    assert float(loss.detach())==ref['ordinary']
                    assert norm==ref['gradient_norm']
                if snapshots[-1]['step']==step:
                    snapshots[-1].update(next_batch_loss=float(loss.detach()),
                        next_batch_cnn_gradient_norm=cnn_norm,next_batch_body_gradient_norm=body_norm)
            # Original runtime audit at the first main episode is an independent
            # numerical fingerprint of the previously unsaved step-1000 model.
            raw=training_batches(corpus,rng,'main',0,Config())
            audit=core.reuse_update_audit(model,raw)
            expected=json.loads((run/'reuse_gradient_audit.json').read_text())['0']
            assert audit==expected, 'Replayed warmup differs from original audited model'
            final_checkpoint=torch.load(run/'final.pt',weights_only=False)
            final=core.VisualEncoder(seed);final.load_state_dict(final_checkpoint['model'])
            final_codes=prototype_logits(final,patches).argmax(-1).tolist()
            row=dict(world=wi,seed=seed,exact_original_trace_points=len(original),
                exact_original_first_main_audit=True,snapshots=snapshots,code_changes=changes,
                last_warmup_code_change=changes[-1]['step'],warmup_codes=codes,final_codes=final_codes,
                warmup_and_final_codes_equal=codes==final_codes,
                warmup_source_score=full_source_score(model,corpus,ids,np.array(codes)))
            rows.append(row)
            write(output/'warmup_replay.json',dict(complete=len(rows)==9,rows=rows,
                description='Exact original 1000-step source-only warmup replay. No new condition, extra epochs, target access, or selected checkpoint.'))
            print(json.dumps(dict(phase='warmup',runs=len(rows),world=wi,seed=seed,
                used_codes=len(set(codes)),last_code_change=changes[-1]['step'],
                same_final=codes==final_codes)),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--phase',choices=('frozen','replay'),required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.mkldnn.enabled=False
    accepted=json.loads((args.campaign/'ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json').read_text())
    root=Path(__file__).parent
    for name,expected in accepted['files'].items():
        assert sha(root/name)==expected
    start=time.monotonic()
    (frozen_diagnosis if args.phase=='frozen' else warmup_replay)(args.campaign,args.output)
    for name,expected in accepted['files'].items():assert sha(root/name)==expected
    print(json.dumps(dict(phase=args.phase,complete=True,elapsed_seconds=time.monotonic()-start)),flush=True)


if __name__=='__main__':main()
