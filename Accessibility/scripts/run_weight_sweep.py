"""Prepare, train, select without labels, then evaluate the matched weight sweep."""
import argparse
from pathlib import Path
import shutil
import sys
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.common import read_json,save,sha
from src.models import load,encode
from src.campaign import fit_encoder,recover_codes,head_config,bundle,diagnostics
from src.campaign_world import random
from src.campaign_losses import signal_spectrum
from src.reusable import Signals
from src.weight_sweep import (settings,world_for,initial_model,tensor_signal,gradient_ratios,
    calibrated_weights,case_name,unlabeled_metrics,eligible)
from run_reusable import run_condition


def previous(sweep,name,seed,method='baseline'):
    root=Path(sweep['previous_root']);s=f'seed_{seed:02d}'
    if name=='historical':return root/'joint'/s/({'baseline':'A','D':'D','E':'E'}[method])
    if name=='original' and method=='baseline':return root/'reuse'/s/'reusable/jepa'
    return None


def copy_checkpoint(source,dest):
    dest.mkdir(parents=True,exist_ok=True)
    manifest=read_json(source/'training.json')
    if sha(source/'encoder.pt')!=manifest['checkpoint_sha256']:raise ValueError('Checkpoint hash mismatch')
    for name in ['encoder.pt','training.json']:shutil.copy2(source/name,dest/name)
    save(dest/'reuse.json',dict(source=str(source),checkpoint_sha256=sha(dest/'encoder.pt')))


def prepare(root,name,seed,cfg,sweep,device):
    out=root/'prepare'/name/f'seed_{seed:02d}';out.mkdir(parents=True,exist_ok=False)
    world=world_for(name,cfg,seed);model,payload=initial_model(world,cfg,seed)
    torch.save(dict(constructor=payload['constructor'],state=model.state_dict()),out/'initial.pt')
    base=root/'train'/name/f'seed_{seed:02d}'/'baseline'
    source=previous(sweep,name,seed)
    if source is not None:
        old=read_json(source/'training.json')['config']
        for key in ['namespace','encoder_pool','encoder_batch','encoder_width','encoder_lr','encoder_steps','joint_steps','world_noise','world_strength','world_families']:
            if old[key]!=cfg[key]:raise ValueError('Historical reuse is incompatible with changed setting: '+key)
        copy_checkpoint(source,base)
    else:fit_encoder(base,world,cfg,seed,device)
    base_model,_=load(base/'encoder.pt');base_model.to(device)
    if name=='historical':
        floor=np.array(read_json(previous(sweep,name,seed,'E')/'signal_guard.json')['floor'])
        reference='historical starting checkpoint, same floor as prior campaign'
    else:
        x=torch.as_tensor(world.sample(cfg['recovery_calibration'],'encoder_validation')[0][0],dtype=torch.float32,device=device)
        with torch.no_grad():floor=signal_spectrum(tensor_signal(base_model,x,name)).cpu().numpy()*cfg['moment_floor_fraction']
        reference='matched ordinary-JEPA endpoint; no factors or downstream targets'
    if np.min(floor)<=1e-6:raise ValueError('Signal reference lacks numerical rank')
    save(out/'floor.json',dict(floor=floor,reference=reference))
    ratios=gradient_ratios(model,world,name,floor,cfg,sweep,seed,device)
    save(out/'gradient_ratios.json',dict(ratios,checkpoint_sha256=sha(out/'initial.pt')))
    for split in ['validation','test']:
        save(base/(split+'.json'),unlabeled_metrics(base_model,world,name,cfg,sweep,seed,floor,split))
    save(out/'complete.json',dict(complete=True,world=name,seed=seed,baseline_sha256=sha(base/'encoder.pt'),latent_labels_used=False))


def plan(root,sweep):
    for name in sweep['worlds']:
        values=[]
        for seed in sweep['seeds']:
            p=root/'prepare'/name/f'seed_{seed:02d}'
            assert read_json(p/'complete.json')['complete']
            values.append(read_json(p/'gradient_ratios.json'))
        save(root/'plans'/(name+'.json'),calibrated_weights(values,sweep))


def train(root,name,seed,cfg,sweep,device):
    out=root/'train'/name/f'seed_{seed:02d}';prep=root/'prepare'/name/f'seed_{seed:02d}'
    world=world_for(name,cfg,seed);floor=read_json(prep/'floor.json')['floor']
    weights=read_json(root/'plans'/(name+'.json'));failures=[]
    ratios = read_json(prep/'gradient_ratios.json')['median_ratio']
    for method in ['D','E']:
        for weight in weights[method]['weights']:
            label=case_name(method,weight);dest=out/label
            try:
                local = dict(cfg, joint_weight=weight,
                             joint_steps=cfg['joint_steps'] if name=='historical' else cfg['encoder_steps'])
                if name=='historical' and weight==.1:
                    copy_checkpoint(previous(sweep,name,seed,method),dest);model,_=load(dest/'encoder.pt');model.to(device)
                else:
                    model=fit_encoder(dest,world,local,seed,device,joint='dsreg' if method=='D' else 'higher',initial=prep/'initial.pt',
                        signal_columns='last' if name=='historical' else 'all',signal_floor=floor if method=='E' else None)
                # Weights may be ranked ONLY using this first (unlabeled) file.
                for split in ['validation','test']:
                    save(dest/(split+'.json'),unlabeled_metrics(model,world,name,cfg,sweep,seed,floor,split))
                save(dest/'complete.json',dict(complete=True,method=method,weight=weight,seed=seed,world=name,
                    checkpoint_sha256=sha(dest/'encoder.pt'),gradient_ratio=weight*ratios[method]))
                model.cpu();del model
            except Exception as e:
                failures.append(dict(case=label,type=type(e).__name__,message=str(e),traceback=traceback.format_exc()))
                save(dest/'failure.json',failures[-1]);print(traceback.format_exc(),flush=True)
    save(out/'train_complete.json',dict(complete=not failures,failures=failures))
    if failures:raise SystemExit(1)


def select(root,sweep):
    selected, all_records = {}, {}
    for name in sweep['worlds']:
        plan = read_json(root/'plans'/(name+'.json'))
        selected[name], all_records[name] = {}, {}
        for method in ['D','E']:
            records = []
            for weight in plan[method]['weights']:
                checks = []
                for seed in sweep['seeds']:
                    base = root/'train'/name/f'seed_{seed:02d}'
                    candidate = base/case_name(method,weight)
                    if not (candidate/'complete.json').exists():
                        checks.append(dict(eligible=False, reasons=['training_failed_or_incomplete'], score=None))
                    else:
                        checks.append(eligible(read_json(candidate/'validation.json'),
                                               read_json(base/'baseline/validation.json'), method, sweep))
                scores = [c['score'] for c in checks]
                records.append(dict(weight=weight, eligible=all(c['eligible'] for c in checks), seeds=checks,
                                    score=float(np.mean(scores)) if None not in scores else None))
            candidates = [r for r in records if r['eligible']]
            winner = min(candidates, key=lambda r: (r['score'],r['weight'])) if candidates else None
            selected[name][method] = winner['weight'] if winner else None
            all_records[name][method] = records
    save(root/'selection.json', dict(
        selected=selected, records=all_records, latent_labels_used=False, downstream_targets_used=False,
        scope='At most one weight per regularizer/world, chosen before new downstream evaluation. '
              'Only historical/original worlds may advance to confirmation; control worlds diagnose assumptions.'))


def old_evaluation(sweep,name,seed,label,kind):
    root=Path(sweep['previous_root']);s=f'seed_{seed:02d}'
    if name=='historical':
        if label=='baseline':old={'raw':'A','dsreg':'B','higher':'C'}[kind]
        elif label in ['D_lambda0.1','E_lambda0.1']:old=label[0]+('_aligned' if kind!='raw' else '')
        else:return None
        return root/'joint'/s/'evaluations'/old
    if name=='original' and label=='baseline':return root/'reuse'/s/'reusable'/kind
    return None


def evaluate(root,name,seed,cfg,sweep,device):
    selection=root/'selection.json'
    if not selection.exists():raise ValueError('Freeze unlabeled weight selection before accessing downstream targets')
    out=root/'evaluate'/name/f'seed_{seed:02d}';out.mkdir(parents=True,exist_ok=False)
    world=world_for(name,cfg,seed);hc=head_config(quick=cfg.get('quick_heads',False));x,z=bundle(world,hc)
    signals=world if name=='original' else Signals(seed)
    if name=='original':obs={k:x[k] for k in ['fit','validation']}
    else:
        hc['scenarios']['reusable']['noise']=.1
        obs={k:signals.observe(z[k],dict(strength=1.,noise=.1),random(seed,'aux_'+k).normal(size=(len(z[k]),16))) for k in ['fit','validation']}
    plan=read_json(root/'plans'/(name+'.json'))
    cases=[('baseline',None,0.)]+[(case_name(m,w),m,w) for m in ['D','E'] for w in plan[m]['weights']]
    failures=[]
    for label,method,weight in cases:
        trained=root/'train'/name/f'seed_{seed:02d}'/label
        if label!='baseline' and not (trained/'complete.json').exists():continue
        try:
            kinds=['raw','dsreg','higher'] if method is None else ['raw','dsreg' if method=='D' else 'higher']
            old={k:old_evaluation(sweep,name,seed,label,k) for k in kinds}
            model=None;transform=None
            if not all(old.values()):
                model,_=load(trained/'encoder.pt');model.to(device)
                transform=recover_codes(out/label/'recovery',lambda a:encode(model,a),world,cfg,seed,designated=name=='historical')
                codes={k:encode(model,a) for k,a in x.items()}
            for kind in kinds:
                dest=out/label/kind
                if old[kind] is not None:
                    shutil.copytree(old[kind],dest)
                    save(dest/'reused_evaluation.json',dict(source=str(old[kind]),checkpoint_sha256=sha(trained/'encoder.pt')))
                else:
                    data={k:transform(v,kind) for k,v in codes.items()}
                    run_condition(dest,dict(data,factors=z),obs,'reusable',signals,hc,seed,device)
                    diagnostics(dest,data,z,obs,seed)
                save(dest/'sweep_case.json',dict(world=name,seed=seed,method=method or 'baseline',weight=weight,postprocessing=kind,
                    training=str(trained),selection_sha256=sha(selection),auxiliary_head_observations=name!='original'))
            if model is not None:model.cpu()
        except Exception as error:
            failures.append(dict(case=label,type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
            save(out/label/'failure.json',failures[-1]);print(traceback.format_exc(),flush=True)
    save(out/'complete.json',dict(complete=not failures,failures=failures,selection_sha256=sha(selection)))
    if failures:raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stage', choices=['prepare','plan','train','select','evaluate'], required=True)
    p.add_argument('--index', type=int)
    p.add_argument('--config', type=Path)
    p.add_argument('--cpu', action='store_true')
    a = p.parse_args()
    sweep, cfg = settings(a.config)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.stage in ['plan','select']:
        {'plan': plan, 'select': select}[a.stage](a.output,sweep)
        return
    device = 'cpu' if a.cpu else 'cuda'
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Use a Slurm GPU allocation')
    if a.index is None or not 0 <= a.index < len(sweep['worlds'])*len(sweep['seeds']):
        p.error('--index must identify a world/seed in this sweep')
    name = sweep['worlds'][a.index//len(sweep['seeds'])]
    seed = sweep['seeds'][a.index%len(sweep['seeds'])]
    {'prepare': prepare, 'train': train, 'evaluate': evaluate}[a.stage](a.output,name,seed,cfg,sweep,device)


if __name__=='__main__':main()
