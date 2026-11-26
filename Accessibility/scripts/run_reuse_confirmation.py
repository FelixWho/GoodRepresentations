"""Oracle confirmation, JEPA diagnosis, and theory controls on matched worlds."""
import argparse
from pathlib import Path
import os
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.common import ROOT, read_json, save, sha
from src.models import encode
from src.campaign import head_config, bundle, fit_encoder, recover_codes, diagnostics, fit_ica
from src.reuse_confirmation import ConfirmationWorld, percentile_transform, oracle_maps, theory_diagnostics
from run_reusable import run_condition, digest


def configs(quick=False):
    cfg = read_json(ROOT/'configs/reuse_confirmation.json')
    encoder = read_json(ROOT/'configs/next_campaign.json')
    if quick:
        encoder.update(encoder_steps=2, encoder_pool=128, encoder_batch=64,
                       recovery_calibration=256, recovery_fit=256, recovery_selection=256,
                       dsreg_steps=2, dsreg_restarts=1)
        cfg['oracle_recovery'] = dict(fit_n=128, validation_n=64, steps=2, width=8)
    return cfg, encoder


def evaluate(out, codes, factors, observations, world, cfg, seed, device, stage, quick):
    hc = head_config(full=stage=='oracle', quick=quick)
    hc['budgets'] = cfg['budgets'] if not quick else [16,32,64,128]
    hc['fixed_banks'] = ['tanh','spline','hermite','random']
    hc['fixed_candidates'] = cfg['fixed_candidates']
    hc['scenarios']['reusable'] = dict(strength=world.strength, noise=world.noise, unrelated=world.unrelated)
    run_condition(out, dict(codes,factors=factors), observations, 'reusable', world, hc, seed, device)
    diagnostics(out, codes, factors, observations, seed)
    save(out/'case.json', dict(stage=stage, seed=seed, condition=world.condition,
         family=world.family, reserved_unseen=world.reserved_unseen,
         oracle_coordinates=stage!='diagnostics', supervised_correction=out.name.startswith('oracle_'),
         supervised_factor_mse=float(np.mean((codes['test']-factors['test'])**2))
             if out.name.startswith('oracle_') else None))
    if stage!='diagnostics' and not world.unrelated:
        theory_diagnostics(out,world,seed)


def run(out, stage, cfg, encoder_cfg, seed, device, quick):
    conditions = cfg['theory_conditions'] if stage=='theory' else ['shared','unrelated']
    for condition in conditions:
        world = ConfirmationWorld(seed,cfg,condition)
        base = out/condition
        save(base/'world.json',world.metadata())
        x, z = bundle(world,head_config(quick=quick))
        obs = {k:x[k] for k in ['fit','validation']}
        save(base/'inputs.json',dict(observations={k:digest(v) for k,v in x.items()},
                                    factors_evaluation_only={k:digest(v) for k,v in z.items()}))
        if stage!='diagnostics':
            evaluate(base/'oracle',z,z,obs,world,cfg,seed,device,stage,quick)
            continue
        model = fit_encoder(base/'jepa',world,encoder_cfg,seed,device)
        transform = recover_codes(base/'recovery',lambda a:encode(model,a),world,encoder_cfg,seed)
        codes = {k:encode(model,a) for k,a in x.items()}
        data = {label:{k:transform(a,kind) for k,a in codes.items()}
                for label,kind in [('jepa_raw','raw'),('jepa_higher','higher'),('jepa_dsreg','dsreg')]}
        pool = world.sample(encoder_cfg['encoder_pool'],'encoder_pool')[0]
        ica = fit_ica(base/'ica_fit',pool.reshape(-1,pool.shape[-1]),seed,gaussianize=False)
        data['ica'] = {k:ica(a) for k,a in x.items()}
        calibration = world.sample(encoder_cfg['recovery_calibration'],'percentile_calibration')[0][0]
        encoded = encode(model,calibration)
        refs = {label:transform(encoded,kind) for label,kind in
                [('jepa_raw','raw'),('jepa_higher','higher'),('jepa_dsreg','dsreg')]}
        refs['ica'] = ica(calibration)
        for label,reference in refs.items():
            percentile = percentile_transform(reference)
            data[label+'_percentile'] = {k:percentile(a) for k,a in data[label].items()}
        np.savez_compressed(base/'percentile_references.npz',**refs)
        rotation, decoder = oracle_maps(base/'oracle_maps',model,transform,world,cfg['oracle_recovery'],seed,device)
        data['oracle_rotation'] = {k:a@rotation for k,a in data['jepa_raw'].items()}
        data['oracle_nonlinear'] = {k:encode(decoder,a) for k,a in data['jepa_raw'].items()}
        for label,values in data.items():
            evaluate(base/label,values,z,obs,world,cfg,seed,device,stage,quick)
        save(base/'encoder_frozen.json',dict(checkpoint_sha256=sha(base/'jepa/encoder.pt'),
             supervised_maps='Oracle rotation and nonlinear decoder only; their fitting splits are disjoint.'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['smoke','confirmation'],required=True)
    p.add_argument('--stage',choices=['oracle','diagnostics','theory'],required=True)
    p.add_argument('--index',type=int,required=True)
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--quick',action='store_true')
    a = p.parse_args()
    cfg, encoder_cfg = configs(a.quick)
    seed = cfg[a.phase+'_seeds'][a.index]
    device = 'cpu' if a.cpu else 'cuda'
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Use a Slurm GPU allocation')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = a.output/a.phase/a.stage/f'seed_{seed}'
    out.mkdir(parents=True,exist_ok=False)
    save(out/'manifest.json',dict(config=cfg, encoder=encoder_cfg, quick=a.quick,
         phase=a.phase, stage=a.stage, seed=seed, slurm_job=os.getenv('SLURM_JOB_ID')))
    start = time.monotonic()
    run(out,a.stage,cfg,encoder_cfg,seed,device,a.quick)
    save(out/'complete.json',dict(complete=True,seconds=time.monotonic()-start))


if __name__=='__main__':
    main()
