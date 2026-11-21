"""Auditor-owned replay of symbolic donor records using independent recursion."""
from __future__ import annotations
import argparse
import collections
import json
from pathlib import Path
import numpy as np


def verify_world(world):
    world = Path(world)
    records = json.loads((world/'private_targets.json').read_text())
    values = []
    for r in records:
        with np.load(world/'private_targets'/f'{r["index"]:03d}.npz') as data:
            values.append(data['values'])
    with np.load(world/'references'/'symbolic_donor_replay.npz') as data:
        triples = data['triples']
    cells = collections.defaultdict(list)
    sensitive = 0
    for row in triples:
        ri,rx,j,port,di,dx,dj,new,pp,tp,pr,tr,flag = map(int,row)
        receiver,donor = records[ri],records[di]
        node = receiver['nodes'][j]
        child = node['left'] if port==0 else node['right']
        sibling = node['right'] if port==0 else node['left']
        assert donor['nodes'][dj]['op'] is not None
        assert (ri,rx)!=(di,dx)
        assert int(values[di][dx,dj])==new
        def visit(index):
            if index==child:
                return new
            item = receiver['nodes'][index]
            if item['op'] is None:
                return int(values[ri][rx,index])
            a,b = visit(item['left']),visit(item['right'])
            return (a+b if item['op']=='S' else a*b)%7
        expected_parent = visit(j)
        expected_root = visit(len(receiver['nodes'])-1)
        assert pp==tp==expected_parent
        assert pr==tr==expected_root
        old = int(values[ri][rx,child])
        changed = int(old!=new and expected_root!=int(values[ri][rx,-1]))
        assert flag==changed
        sensitive += changed
        other = int(values[ri][rx,sibling])
        a,b = (new,other) if port==0 else (other,new)
        size = 'small' if receiver['leaves']<=5 else str(receiver['leaves'])
        key = (node['op'],a,b,port,size,donor['nodes'][dj]['op'],'same' if old==new else 'different')
        cells[key].append((ri,rx,j,di,dx,dj))
    assert len(cells)==3136
    assert all(len(v)==8 and len({(r,x,d,y) for r,x,j,d,y,k in v})==8 for v in cells.values())
    # Independently check receiver selection on a deterministic sample of cells.
    chosen = [sorted(cells)[i] for i in np.linspace(0,len(cells)-1,64,dtype=int)]
    for key in chosen:
        op,a,b,port,size,dop,mode = key
        desired = a if port==0 else b
        sibling_value = b if port==0 else a
        expected = None
        for ri,rec in enumerate(records):
            if ('small' if rec['leaves']<=5 else str(rec['leaves']))!=size:
                continue
            order = sorted(range(len(rec['nodes'])),key=lambda j:tuple(rec['nodes'][j]['span']))
            for rx in range(len(values[ri])):
                for j in order:
                    n = rec['nodes'][j]
                    if n['op']!=op:
                        continue
                    child = n['left'] if port==0 else n['right']
                    sibling = n['right'] if port==0 else n['left']
                    old = int(values[ri][rx,child])
                    if int(values[ri][rx,sibling])==sibling_value and ((old==desired)==(mode=='same')):
                        expected = (ri,rx,j)
                        break
                if expected is not None:
                    break
            if expected is not None:
                break
        assert expected is not None
        assert all(t[:3]==expected for t in cells[key])
        donor_choices = []
        used_images = set()
        for di,rec in enumerate(records):
            order = sorted(range(len(rec['nodes'])),key=lambda j:tuple(rec['nodes'][j]['span']))
            for dx in range(len(values[di])):
                if (di,dx)==expected[:2]:
                    continue
                for dj in order:
                    if rec['nodes'][dj]['op']==dop and int(values[di][dx,dj])==desired and (di,dx) not in used_images:
                        donor_choices.append((di,dx,dj))
                        used_images.add((di,dx))
                        break
                if len(donor_choices)==8:
                    break
            if len(donor_choices)==8:
                break
        assert [t[3:] for t in cells[key]]==donor_choices
    return {'world':str(world),'triples_replayed':len(triples),'cells':len(cells),
            'sensitive_root_triples':sensitive,'sampled_lexicographic_receivers_and_donors':len(chosen),'passed':True}


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('campaign',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    result = {'worlds':[verify_world(args.campaign/f'world_{j}') for j in range(3)]}
    result['passed'] = all(r['passed'] for r in result['worlds'])
    content = json.dumps(result,indent=2)+'\n'
    if args.output:
        args.output.write_text(content)
    print(content,end='')
