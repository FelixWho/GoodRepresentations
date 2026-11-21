"""Preserve raw argmax on rare float32 normalization ties; record every repair."""
import argparse
import json
from pathlib import Path
import shutil
from dataclasses import asdict
import torch
import composition_core as core
import composition_train as train
import composition_remaining_diagnosis as diagnosis
from composition_confidence_control import ConfidenceEncoder,controlled_logits,RADIUS

RECORD_PATH=None

class StableConfidenceEncoder(ConfidenceEncoder):
    def local_logits(self,patches):
        raw=core.VisualEncoder.local_logits(self,patches)
        bounded=controlled_logits(raw);winner=raw.argmax(-1)
        bad=bounded.argmax(-1)!=winner
        if bool(bad.any()):
            ids=bad.nonzero().flatten();fixed=bounded.detach().clone()
            target=torch.nextafter(fixed[ids].max(-1).values,torch.full_like(fixed[ids,0],float('inf')))
            fixed[ids,winner[ids]]=target
            delta=(fixed-bounded.detach()).abs().max()
            assert float(delta)<1e-5
            if RECORD_PATH is not None:
                with open(RECORD_PATH,'a') as stream:
                    stream.write(json.dumps(dict(rows=len(ids),raw=raw.detach()[ids].tolist(),bounded=bounded.detach()[ids].tolist(),
                        intended_codes=winner[ids].tolist(),maximum_adjustment=float(delta)))+'\n')
            bounded=bounded+(fixed-bounded).detach()
        assert torch.equal(bounded.argmax(-1),winner)
        assert float(bounded.detach().norm(dim=-1).max())<=RADIUS+1e-5
        self.last_raw=raw.detach();self.last_bounded=bounded.detach()
        return bounded


def run(world,directory,seed,action):
    global RECORD_PATH
    directory=Path(directory);RECORD_PATH=directory/f'rounding_repairs_{action}.jsonl'
    diagnosis.ConfidenceEncoder=StableConfidenceEncoder
    if action=='grade':diagnosis.grade(world,directory,'long');return
    diagnosis.configure(world,'long');old_digest=train.implementation_digest
    repair_hash=train.file_digest(__file__)
    train.implementation_digest=lambda:dict(**old_digest(),**{'composition_rounding_repair.py':repair_hash})
    statefile=directory/'resume.pt'
    if not (directory/'rounding_repair_origin.json').exists():
        state=torch.load(statefile,weights_only=False)
        shutil.copy2(statefile,directory/'pre_repair_resume.pt')
        origin=dict(original_resume_sha256=train.file_digest(statefile),original_identity=state['identity'],
            step=state['step'],repair_sha256=repair_hash,
            purpose='Resolve normalization roundoff only when it changes raw argmax; preserve weights, optimizer and RNG from the last saved checkpoint.')
        state['identity']['implementation']['composition_rounding_repair.py']=repair_hash
        train.save_checkpoint(statefile,state);train.save_json(directory/'rounding_repair_origin.json',origin)
    train.run(world,directory,seed,'reuse',train.Config(main_steps=6000))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--world',required=True);p.add_argument('--run',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--action',choices=('worker','grade'),required=True)
    a=p.parse_args();run(a.world,a.run,a.seed,a.action)
