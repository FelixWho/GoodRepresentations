"""D5: learned compact kernel functions on oracle and frozen JEPA coordinates."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.common import save, sha, read_json
from src.kernel_heads import fit_kernel, kernel_pair_features, random_kernel_state, kernel_reference, kernel_univariates
from src.reusable import PredictionHead, neural_features, moment_features
from src.track_common import frozen_world, standardize, evaluate_features


def historical_heads(base, device, seed):
    frozen = read_json(base/'frozen.json')
    for name in ['fixed_states.npz', 'shared_moments.npz', 'shared_prediction.pt']:
        if sha(base/name)!=frozen['state_hashes'][name]:
            raise ValueError('Historical head hash mismatch: '+str(base/name))
    normal = dict(np.load(base/'fixed_states.npz'))
    moment = dict(np.load(base/'shared_moments.npz'))
    payload = torch.load(base/'shared_prediction.pt', map_location='cpu', weights_only=False)
    model = PredictionHead(payload['config'], 'shared', 16).to(device)
    model.load_state_dict(payload['weights'])
    model.eval()
    normalized = lambda a: (a-normal['input_mean'])/normal['input_scale']
    methods = dict(shared_moments=lambda a: moment_features(normalized(a), moment, seed),
                   shared_neural=lambda a: neural_features(model, payload['normalization'], normalized(a)))
    hashes = {str(base/name): sha(base/name) for name in ['fixed_states.npz', 'shared_moments.npz', 'shared_prediction.pt']}
    return methods, hashes


def run(out, seed, phase, device, quick=False):
    torch.set_num_threads(1)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    world, codes, factors, cfg, provenance = frozen_world(seed, phase, device, quick)
    source = next(Path(p).parent.parent for p in provenance if p.endswith('jepa/encoder.pt'))
    observations, observation_normalization = standardize(codes['observations'])
    rows = []
    for representation in ('oracle', 'jepa_higher'):
        case = out/representation
        case.mkdir(exist_ok=True)
        data, normalization = standardize(codes[representation])
        base = source/representation if representation != 'oracle' else source.parents[2]/'oracle'/f'seed_{seed}'/'shared/oracle'
        methods, baseline_hashes = historical_heads(base, device, seed)
        details, states = {}, {}
        for kind in ('rbf', 'matern'):
            fitting = time.monotonic()
            state = fit_kernel(data, observations, cfg, seed, kind, device)
            name = 'learned_'+kind
            states[name] = state
            torch.save(state, case/(name+'.pt'))
            def feature(a, state=state):
                return kernel_pair_features((a-normalization['mean'])/normalization['scale'], state)
            methods[name] = feature
            details[name] = dict(fitting_seconds=time.monotonic()-fitting, parameters=state['parameters'],
                                 feature_parameters=state['feature_parameters'], history=state['history'], width=10)
            random_state = random_kernel_state(data, seed, kind)
            states['random_'+kind] = random_state
            torch.save(random_state, case/('random_'+kind+'.pt'))
            methods['random_'+kind] = lambda a, s=random_state: kernel_pair_features((a-normalization['mean'])/normalization['scale'], s)
        metadata = dict(representation=representation, family=world.family, methods=details,
                        source_hashes=dict(provenance, **baseline_hashes), normalization=normalization,
                        observation_normalization=observation_normalization, targets_used=False, graph_supplied=False,
                        centers='16 marginal quantiles of unlabeled fit inputs',
                        kernel_bandwidth='Median nonzero center distance per coordinate; no task-label tuning',
                        reference='Full supervised RBF KRR at n<=512; 512-center Nystrom thereafter, without the compact reader norm constraint')
        save(case/'frozen.json', metadata)
        targets = {key: world.targets(factors[key], dict(unrelated=False))
                   for key in ['label_train', 'label_validation', 'test']}
        arrays = evaluate_features(case, methods, codes[representation], targets, cfg, seed, metadata)
        for name, values in arrays.items():
            rows.append(dict(condition=representation, family=world.family, method=name, width=10,
                budgets=cfg['budgets'], unseen=values[:, :, ~world.observed, 0].mean(axis=(1, 2)),
                observed=values[:, :, world.observed, 0].mean(axis=(1, 2)),
                fitting_seconds=details.get(name, {}).get('fitting_seconds', 0.),
                reused_frozen_head=name in ('shared_moments', 'shared_neural')))
        fitting = time.monotonic()
        values, selection = kernel_reference(data, targets, cfg, seed, max_centers=32 if quick else 512)
        np.savez_compressed(case/'kernel_reference.npz', mse=values)
        save(case/'kernel_reference.json', dict(selection=selection, seconds=time.monotonic()-fitting,
                                               targets_used=True, supervised_capacity_reference=True))
        rows.append(dict(condition=representation, family=world.family, method='full_krr', width=None,
            budgets=cfg['budgets'], unseen=values[:, :, ~world.observed].mean(axis=(1, 2)),
            observed=values[:, :, world.observed].mean(axis=(1, 2)), fitting_seconds=time.monotonic()-fitting,
            capacity_reference=True, max_centers=32 if quick else 512))
        if representation == 'oracle':
            truth = np.column_stack([world.scalar(factors['test'][:, i], i) for i in range(5)])
            alignment = {}
            for name, state in states.items():
                q = kernel_univariates(data['test'], state)
                correlations = [np.corrcoef(q[:, i], truth[:, i])[0, 1] for i in range(5)]
                alignment[name] = dict(squared_function_correlations=np.square(correlations),
                    scope='Finite test-sample diagnostic after freezing; no population or finite-label bound claimed.')
            save(case/'function_alignment.json', alignment)
        print(f'D5 seed={seed} representation={representation} complete', flush=True)
    save(out/'rows.json', rows)
    save(out/'complete.json', dict(complete=True, seed=seed, phase=phase, quick=quick,
                                  cases=2, source_hashes=provenance, seconds=time.monotonic()-started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--phase', choices=['smoke', 'confirmation'], required=True)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    run(args.output, args.seed, args.phase, 'cpu' if args.cpu else 'cuda', args.quick)
