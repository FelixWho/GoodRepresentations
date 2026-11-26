"""D2: factor-free interaction accessibility on controlled and frozen JEPA inputs."""
import argparse
import hashlib
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.common import save, sha
from src.track_common import frozen_world, evaluate_features
from src.factor_free import invertible_mixing, nonlinear_mixing, quadratic_control, fit_features
from src.reusable import PAIRS


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def run(out, seed, phase, device, quick=False):
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    world, codes, z, cfg, provenance = frozen_world(seed, phase, device, quick)
    mixing = invertible_mixing(seed)
    control = quadratic_control(z, mixing)
    inputs = dict(oracle=z, linear_mixing={k:a@mixing for k, a in z.items()},
                  nonlinear_mixing={k:nonlinear_mixing(a) for k, a in z.items()},
                  jepa_raw=codes['jepa_raw'], jepa_higher=codes['jepa_higher'])
    np.savez_compressed(out/'mixing.npz', linear=mixing)
    base = Path(next(iter(provenance))).parent.parent
    root = base.parents[3]
    baseline_paths = dict(oracle=root/phase/'oracle'/f'seed_{seed}'/'shared'/'oracle',
                          jepa_raw=base/'jepa_raw', jepa_higher=base/'jepa_higher')
    save(out/'manifest.json', dict(seed=seed, phase=phase, quick=quick, config=cfg, checkpoints=provenance,
        linear_condition=float(np.linalg.cond(mixing)), quadratic_control=control,
        nonlinear_map='u0=z0; ui=zi+0.5*tanh(z[i-1]); triangular globally invertible',
        observed=world.observed, unseen=~world.observed, world=world.metadata(),
        input_hashes={name:{k:digest(v) for k, v in data.items()} for name, data in inputs.items()},
        primary=dict(condition='jepa_raw', method='projected_shared10', comparator='fixed_tanh10', budget=128,
                     practical_gain=.02, interval=.95),
        scope='New heads on previously evaluated frozen worlds; not a fresh-world confirmation.'))
    rows = []
    for condition, data in inputs.items():
        case = out/condition
        methods, details = fit_features(case, data, codes['observations'], cfg, seed, device, baseline_paths.get(condition))
        metadata = dict(condition=condition, seed=seed, quick=quick, methods=details,
            targets_used=False, graph_supplied=False, encoder_checkpoints=provenance,
            states={p.name:sha(p) for p in case.iterdir() if p.suffix in ('.npz', '.pt')})
        # Only the evaluator receives factors or generating targets, after all maps freeze.
        for target in ['generating', 'quadratic']:
            y = {k:world.targets(z[k], {}) if target=='generating' else
                 np.column_stack([z[k][:, i]*z[k][:, j] for i, j in PAIRS])
                 for k in ['label_train', 'label_validation', 'test']}
            result = evaluate_features(case/target, methods, data, y, cfg, seed,
                dict(metadata, target=target, target_hashes={k:digest(a) for k, a in y.items()}))
            for method, values in result.items():
                mean = values[:, :, :, 0].mean(1)
                rows.append(dict(condition=condition, target=target, method=method, budgets=cfg['budgets'],
                    unseen=mean[:, ~world.observed].mean(1), observed=mean[:, world.observed].mean(1)))
        save(case/'complete.json', dict(complete=True, seed=seed, quick=quick, condition=condition))
    save(out/'rows.json', rows)
    save(out/'summary.json', dict(seed=seed, rows=rows, quadratic_control=control))
    save(out/'complete.json', dict(complete=True, seed=seed, quick=quick, phase=phase,
        seconds=time.monotonic()-started, cases=len(inputs), summary_sha256=sha(out/'summary.json')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--phase', choices=['smoke', 'confirmation'], required=True)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    device = 'cpu' if args.cpu else 'cuda'
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Use a Slurm GPU allocation')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.output, args.seed, args.phase, device, args.quick)


if __name__=='__main__':
    main()
