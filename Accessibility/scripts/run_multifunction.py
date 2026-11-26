"""D3: observation-only finite-basis recovery of reusable function spaces."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.campaign import head_config
from src.common import save, sha
from src.multifunction import (MultiWorld, CONDITIONS, FAMILIES, fit_spectral, spectral_univariates,
    tensor_features, independent_features, flexible_bank, population_diagnostics)
from src.track_common import evaluate_features


def fixed_candidates(data, observations, width):
    """Select a fixed endpoint bank using only observation validation error."""
    candidates, states, scores = {}, {}, {}
    for family in FAMILIES:
        reference = flexible_bank(data['fit'], family)[:, :, :width]
        mean, scale = reference.mean(0), np.maximum(reference.std(0), 1e-8)
        def feature(a, family=family, mean=mean, scale=scale):
            return tensor_features((flexible_bank(a, family)[:, :, :width]-mean)/scale)
        additive = lambda a: np.column_stack([np.ones(len(a)), a, a*a, a**3])
        fit = np.column_stack([additive(data['fit']), feature(data['fit'])])
        coef = np.linalg.lstsq(fit, observations['fit'], rcond=1e-8)[0]
        validation = np.column_stack([additive(data['validation']), feature(data['validation'])])
        scores[family] = float(np.mean((validation@coef-observations['validation'])**2))
        candidates[family], states[family] = feature, dict(mean=mean, scale=scale)
    selected = min(scores, key=lambda name: (scores[name], name))
    return candidates[selected], dict(selected=selected, scores=scores, width=10*width**2,
                                     normalization=states[selected], selection='Observation validation only')


def run(out, seed, phase, device, quick=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    cfg = head_config(quick=quick)
    cfg['budgets'] = [16, 32, 128] if quick else [16, 32, 64, 128, 512, 16384]
    rows = []
    for rank in (1, 2, 3):
        for condition in CONDITIONS:
            case_started = time.monotonic()
            case = out/f'r{rank}_{condition}'
            case.mkdir(exist_ok=True)
            world = MultiWorld(seed, rank, condition)
            counts = dict(fit=cfg['fit_n'], validation=cfg['validation_n'], reference=cfg['reference_n'],
                          label_train=cfg['approximation_n'], label_validation=cfg['approximation_n'], test=cfg['test_n'])
            pairs = {key: world.sample(n, key) for key, n in counts.items()}
            observations = {key: a for key, (a, z) in pairs.items()}
            data = {key: z for key, (a, z) in pairs.items()}
            state = fit_spectral(data['fit'], observations['fit'], rank)
            np.savez_compressed(case/'spectral.npz', **state)
            fixed, fixed_info = fixed_candidates(data, observations, rank)
            capacity, capacity_info = fixed_candidates(data, observations, rank+1)
            methods = dict(shared_spectral=lambda a: tensor_features(spectral_univariates(a, state)),
                           nonshared_pair=lambda a: independent_features(a, state),
                           fixed_selected=fixed, fixed_capacity=capacity)
            metadata = dict(world=world.metadata(), methods=dict(fixed_selected=fixed_info, fixed_capacity=capacity_info),
                            state_sha256=sha(case/'spectral.npz'), targets_used=False, graph_supplied=False,
                            fitted_basis='Fixed 12-function Fourier/rational/spline span; dictionary approximation is measured.',
                            capacity_reference='Selected fixed bank with r+1 endpoint functions; not the full fitted dictionary.')
            save(case/'frozen.json', metadata)
            targets = {key: world.targets(data[key]) for key in ['label_train', 'label_validation', 'test']}
            arrays = evaluate_features(case, methods, data, targets, cfg, seed, metadata)
            diagnostics = [population_diagnostics(world, state, order) for order in (128, 256, 1024)]
            save(case/'population.json', diagnostics)
            observed = np.repeat(world.observed, rank*rank)
            for name, values in arrays.items():
                rows.append(dict(condition=condition, rank=rank, family=world.family, method=name,
                    budgets=cfg['budgets'], unseen=values[:, :, ~observed, 0].mean(axis=(1, 2)),
                    observed=values[:, :, observed, 0].mean(axis=(1, 2)),
                    reserved_unseen=values[:, :, np.repeat(world.reserved_unseen, rank*rank), 0].mean(axis=(1, 2)),
                    width=methods[name](data['fit'][:2]).shape[1], population=diagnostics[1],
                    integration_check=diagnostics[-1],
                    risk_quadrature_change=float(np.max(np.abs(np.array(diagnostics[-1]['worst_target_risk'])-diagnostics[1]['worst_target_risk']))),
                    absent_pairs=np.flatnonzero(~world.observed), reserved_pairs=np.flatnonzero(world.reserved_unseen),
                    seconds=time.monotonic()-case_started))
            print(f'D3 seed={seed} rank={rank} condition={condition} complete', flush=True)
    save(out/'rows.json', rows)
    save(out/'complete.json', dict(complete=True, seed=seed, phase=phase, quick=quick,
                                  cases=18, seconds=time.monotonic()-started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--phase', choices=['smoke', 'confirmation'], required=True)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    run(args.output, args.seed, args.phase, 'cpu' if args.cpu else 'cuda', args.quick)
