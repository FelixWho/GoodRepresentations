"""Grade exact source fitting with the unchanged structural assays."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import composition_core as core
import composition_grade as grader
from composition_confidence_control import ConfidenceEncoder
from composition_train import training_batches,Config


def run(world,directory):
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    state=torch.load(directory/'model.pt',weights_only=False)
    model=ConfidenceEncoder(17);model.load_state_dict(state['model']);parser=core.PixelParser.from_json(state['parser'])
    before=core.digest(model);corpus=core.PublicCorpus(world/'public_source.npz');losses=[]
    for episode in range(8):
        raw=training_batches(corpus,np.random.default_rng(2026110410+episode),'main',episode,Config())
        loss,ordinary,reuse=core.objective(model,core.encode_batches(model,raw),'reuse')
        losses.append(dict(ordinary=float(ordinary.detach()),reuse=float(reuse.detach()),combined=float(loss.detach())))
        assert loss<.0001
    for p in model.parameters():p.requires_grad_(False)
    sources,targets,saved,errors=grader.load_records(world,model,parser)
    ops,opfit=grader.fit_op_mapping(sources);tables=model.bodies.argmax(-1).numpy()
    result,replay=grader.grade_suite(sources,targets,tables,ops)
    result.update(parse_errors=errors,source_root_training=[float(np.mean(s['codes'][:,-1]==s['values'][:,-1])) for s in sources],
        op_calibration=opfit,model_before=before,model_after=core.digest(model),frozen=core.digest(model)==before,
        original_objective_on_noisy_source_episodes=losses,
        qualification='Exact source-only fitting in the same CNN and table architecture, not gradient learning and not evidence for an incremental benefit of the reuse term.')
    assert not errors and opfit['agreement']==1 and result['pass_all'] and result['frozen']
    np.savez_compressed(directory/'frozen_predictions.npz',**saved);np.savez_compressed(directory/'donor_replay.npz',triples=replay)
    (directory/'grading.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(pass_all=result['pass_all'],gates=result['gates'],max_source_objective=max(x['combined'] for x in losses))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--world',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    a=p.parse_args();run(a.world,a.run)
