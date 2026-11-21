"""Independent read-only replay of the completed encoder reuse campaign.

This file imports no learner, generator, router, or project grading function.
Programs are interpreted using NumPy scalar arithmetic. Real artifact reads
require main_frozen.json; private data need --include-private-grading as well.
Only this script's audit reports are written, at the result root.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import torch


ARMS = ('image_only', 'independent', 'quadratic', 'reuse', 'shuffled')
BASES = ('standardized', 'whitened', 'dsreg')
APPROVED = '071cbd71392650f4dc130318b179945bae8a42e82cda3c24ccbe2a0b8e4a9ef6'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for piece in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(piece)
    return digest.hexdigest()


def state_digest(state):
    value = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        value.update(key.encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def scalar_program(x, program, library):
    """One fixed AST, with only two scalar input ports at each binary node."""
    x = np.asarray(x, dtype=np.float32)
    coefficients = np.asarray(library['coefficients'], dtype=np.float32)
    calls = program['calls']
    assert calls in (0, 1, 2)
    coordinates = program['coordinates']
    signs = program['leaf_signs']

    def binary(index, a, b):
        c = coefficients[index]
        return c[0] + c[1]*a + c[2]*b + c[3]*a*b

    if program.get('literal') is not None:
        assert calls == 0
        value = np.full(len(x), program['literal'], dtype=np.float32)
    elif calls == 0:
        value = x[:, coordinates[0]]*np.float32(signs[0])
    elif calls == 1:
        value = binary(program['outer'], x[:, coordinates[0]]*np.float32(signs[0]),
                       x[:, coordinates[1]]*np.float32(signs[1]))
    else:
        assert len(set(coordinates)) == 3
        a, b, c = [x[:, j]*np.float32(s) for j, s in zip(coordinates, signs)]
        if program['shape'] == 0:
            value = binary(program['outer'], binary(program['inner'], a, b), c)
        else:
            assert program['shape'] == 1
            value = binary(program['outer'], a, binary(program['inner'], b, c))
    value = value*np.float32(program['root_sign'])
    # The global affine is outside the tree, never attached to an inner node.
    return (np.float32(library['output_scale'])*value +
            np.float32(library['output_bias']))[:, None]


def metric_values(prediction, outcome):
    p = np.asarray(prediction, dtype=np.float64)
    y = np.asarray(outcome, dtype=np.float64)
    mse = float(np.mean((p-y)**2))
    nmse = mse/max(float(np.var(y)), 1e-12)
    return dict(mse=mse, normalized_mse=nmse, r2=1-nmse)


def normalized_outcome(y, mean, std):
    return ((np.asarray(y, dtype=np.float32)-np.float32(mean))/np.float32(std))


def ridge_fit(x, y):
    a = np.concatenate((np.ones((len(x), 1)), np.asarray(x, dtype=np.float64)), axis=1)
    penalty = np.diag([0.] + [.001]*(a.shape[1]-1))
    return np.linalg.solve(a.T@a + penalty, a.T@np.asarray(y, dtype=np.float64))


def ridge_predict(x, beta):
    a = np.concatenate((np.ones((len(x), 1)), np.asarray(x, dtype=np.float64)), axis=1)
    return a@beta


def independent_shortcuts(sx, sy, qx, calibration):
    predictions = {'constant': np.full((len(qx), 1), sy.mean())}
    predictions['linear'] = ridge_predict(qx, ridge_fit(sx, sy))
    for name in ('single_affine', 'single_spline'):
        candidates = []
        for coordinate in range(sx.shape[1]):
            a, b = sx[:, coordinate:coordinate+1], qx[:, coordinate:coordinate+1]
            if name == 'single_spline':
                knots = np.quantile(calibration[:, coordinate], np.arange(1, 17)/17)
                a = np.concatenate((a, np.maximum(a-knots, 0)), axis=1)
                b = np.concatenate((b, np.maximum(b-knots, 0)), axis=1)
            beta = ridge_fit(a, sy)
            error = float(np.mean((ridge_predict(a, beta)-sy)**2))
            candidates.append((error, coordinate, ridge_predict(b, beta)))
        predictions[name] = min(candidates, key=lambda item: (item[0], item[1]))[2]
    return predictions


def split_rows(count, seed, target):
    permutation = np.random.default_rng(seed+1009*target).permutation(count)
    return permutation[:128], permutation[128:640]


def checkpoint_library(state):
    raw = state['raw_coefficients'].detach().cpu().numpy()
    c = np.float32(4)*np.tanh(raw/np.float32(4))
    direction = c[:, 1:].astype(np.float64)
    norm = np.sqrt((direction**2).sum(axis=1, keepdims=True))
    assert np.all(norm > 0) and np.isfinite(norm).all()
    coefficients = np.concatenate((c[:, :1], (direction/norm).astype(np.float32)), axis=1)
    scale = np.exp(np.float32(2.5)*np.tanh(state['raw_scale'].item()/2.5))
    bias = 4*np.tanh(state['raw_bias'].item()/4)
    return dict(coefficients=coefficients, output_scale=float(scale), output_bias=float(bias))


class Audit:
    def __init__(self, root):
        self.root = Path(root)
        marker = self.root/'main_frozen.json'
        if not marker.exists():
            raise RuntimeError('Refusing real artifact audit before main_frozen.json exists')
        self.frozen = read_json(marker)
        assert self.frozen['main_models_and_predictions_complete']
        self.marker_hash = sha(marker)
        self.maximum_prediction_difference = 0.
        self.maximum_metric_difference = 0.
        self.records = 0
        self.replayed_predictions = 0
        self.hashes = {}
        self.source_runs = []
        self.assays = {}
        self.private_opened = False
        self.warnings = []

    def compare(self, actual, expected, context, *, atol=3e-6, rtol=2e-6):
        a, b = np.asarray(actual), np.asarray(expected)
        if a.shape != b.shape:
            raise AssertionError(f'{context}: shape {a.shape} != {b.shape}')
        difference = float(np.max(np.abs(a-b))) if a.size else 0.
        self.maximum_prediction_difference = max(self.maximum_prediction_difference, difference)
        if not np.allclose(a, b, atol=atol, rtol=rtol, equal_nan=False):
            raise AssertionError(f'{context}: prediction mismatch, maximum difference {difference}')

    def check_metrics(self, prediction, truth, recorded, context):
        values = metric_values(prediction, truth)
        for name, value in values.items():
            difference = abs(value-recorded[name])
            self.maximum_metric_difference = max(self.maximum_metric_difference, difference)
            if not math.isclose(value, recorded[name], rel_tol=4e-6, abs_tol=4e-7):
                raise AssertionError(f'{context}/{name}: {value} != {recorded[name]}')
        return values

    def verify_frozen(self):
        assert sha(self.root/'main_frozen.json') == self.marker_hash
        for relative, expected in self.frozen['files'].items():
            observed = sha(self.root/relative)
            if observed != expected:
                raise AssertionError(f'Frozen file changed: {relative}')
        manifest = read_json(self.root/'manifest.json')
        assert manifest['proposal_sha256'] == APPROVED
        assert sha(self.root/'approved_proposal.md') == APPROVED
        for name, expected in manifest['source_sha256'].items():
            assert sha(self.root/'sources'/name) == expected, name
        vendor = Path(__file__).resolve().parent/'vendor'/'dsreg'
        if vendor.exists():
            for name, expected in manifest['vendor_sha256'].items():
                assert sha(vendor/name) == expected, name
        else:
            self.warnings.append('Vendored dependency tree unavailable locally; only its prepared hash manifest is available.')
        for name in ('manifest.json', 'approved_proposal.md', 'implementation_notes.md',
                     'encoder_reuse_implementation_acceptance.json'):
            self.hashes[name] = sha(self.root/name)
        prior = self.root/'runtime_audit.json'
        if prior.exists():
            early = read_json(prior)
            for world in manifest['worlds']:
                key = world+'/observations.npz'
                assert sha(self.root/key) == early['file_sha256'][key], key
        return manifest

    def source_checkpoints(self):
        for world in ('world_0', 'world_1', 'world_2'):
            path = self.root/world
            with np.load(path/'observations.npz', allow_pickle=False) as public:
                pooled = np.concatenate([public[f'source_{j:02d}_train_outcomes'] for j in range(6)])
                mean, std = float(pooled.mean()), float(pooled.std())
            width = read_json(path/'dimension.json')['dimension']
            for seed in range(3):
                warm = torch.load(path/f'warm_seed{seed}.pt', weights_only=False, map_location='cpu')
                assert warm['fixed_final_step'] == 2000 and warm['width'] == width
                assert state_digest(warm['encoder']) == warm['encoder_hash']
                for arm in ARMS:
                    stem = f'{arm}_seed{seed}'
                    data = read_json(path/f'{stem}_training.json')
                    checkpoint = torch.load(path/f'{stem}.pt', weights_only=False, map_location='cpu')
                    assert data['fixed_final_step'] == checkpoint['fixed_final_step'] == 8000
                    assert checkpoint['width'] == width
                    assert checkpoint['warm_encoder_hash'] == warm['encoder_hash']
                    assert state_digest(checkpoint['encoder']) == checkpoint['encoder_hash']
                    assert checkpoint['outcome_mean'] == mean and checkpoint['outcome_std'] == std
                    assert checkpoint['config']['task_weight'] == 1
                    assert len(checkpoint['libraries']) == (0 if arm == 'quadratic' else 6 if arm == 'independent' else 1)
                    for key in ('output_mean', 'output_std'):
                        assert torch.equal(checkpoint['encoder'][key], warm['encoder'][key])
                    records = data['gradient_records']
                    assert [r['step'] for r in records] == list(range(1, 1001))+list(range(7001, 8001))
                    layers = records[0]['layers']
                    assert set(layers) == {'body.net.1', 'body.net.3', 'body.net.5'}
                    norms = {}
                    for layer in layers:
                        values = np.array([r['layers'][layer]['task_norm'] for r in records])
                        assert np.isfinite(values).all()
                        if arm == 'image_only':
                            assert not np.any(values != 0)
                        norms[layer] = dict(median=float(np.median(values)),
                            nonzero_fraction=float(np.mean(values > 0)), maximum=float(values.max()))
                    ratios = np.array([r['ratio'] for r in records])
                    assert np.isfinite(ratios).all()
                    for state, described in zip(checkpoint['libraries'], checkpoint['library_descriptions']):
                        assert state_digest(state) == described['sha256']
                        effective = checkpoint_library(state)
                        self.compare(effective['coefficients'], described['coefficients'], stem+'/coefficients')
                    self.source_runs.append(dict(world=world, seed=seed, arm=arm,
                        fixed_source_updates=8000, measured_task_gradients=norms,
                        median_task_base_ratio=float(np.median(ratios)),
                        task_pressure_in_all_layers=all(v['nonzero_fraction'] > 0 for v in norms.values())))
        assert len(self.source_runs) == 45

    def check_library(self, description, state, context):
        assert state_digest(state) == description['sha256'], context
        effective = checkpoint_library(state)
        self.compare(effective['coefficients'], description['coefficients'], context+'/coefficients')
        self.compare(effective['output_scale'], description['output_scale'], context+'/scale')
        self.compare(effective['output_bias'], description['output_bias'], context+'/bias')

    def replay_assay(self, name, data, archive, tasks, calibration, *, noisy=None):
        library = data['library']
        assert data['target_query_selection'] is False
        assert data['frozen_library_before'] == data['frozen_library_after'] == library['sha256']
        expected_keys = set()
        for level in (32, 128):
            rows = data['test'][str(level)]
            assert len(rows) == len(tasks)
            for target, (row, (x, y)) in enumerate(zip(rows, tasks)):
                support, query = split_rows(len(x), 70000+data['seed'], target)
                support = support[:level]
                assert row['task'] == f'task_{target:02d}'
                assert row['support_indices'] == support.tolist()
                assert row['query_indices'] == query.tolist()
                assert not set(support)&set(query) and len(query) == 512
                program = row['program']
                support_prediction = scalar_program(x[support], program, library)
                support_error = float(np.mean((support_prediction-y[support])**2))
                if not math.isclose(support_error, row['support_mse'], rel_tol=1e-5, abs_tol=2e-6):
                    raise AssertionError(name+'/support loss')
                predictions = {'reuse': scalar_program(x[query], program, library)}
                for baseline, selected in row.get('baseline_programs', {}).items():
                    if baseline != 'reuse':
                        predictions[baseline] = scalar_program(x[query], selected, library)
                if 'linear' in row:
                    predictions.update(independent_shortcuts(x[support], y[support], x[query], calibration))
                if noisy is not None:
                    predictions['noisy_query'] = scalar_program(noisy[target][query], program, library)
                for key, prediction in predictions.items():
                    archive_key = f'{level}_{target:02d}_{key}'
                    expected_keys.add(archive_key)
                    self.compare(prediction, archive[archive_key], name+'/'+archive_key)
                    self.check_metrics(prediction, y[query], row[key], name+'/'+archive_key)
                    self.replayed_predictions += 1
                self.records += 1
        assert expected_keys == set(archive.files), name+'/prediction keys'

    def replay_main(self):
        for world in ('world_0', 'world_1', 'world_2'):
            path = self.root/world
            self.assays[world] = {}
            with np.load(path/'observations.npz', allow_pickle=False) as public:
                pooled = np.concatenate([public[f'source_{j:02d}_train_outcomes'] for j in range(6)])
                mean, std = float(pooled.mean()), float(pooled.std())
                keys = sorted(k for k in public.files if k.startswith('target_') and k.endswith('_images'))
                outcomes = [normalized_outcome(public[k.replace('_images', '_outcomes')], mean, std) for k in keys]
            for seed in range(3):
                for arm in (*ARMS, 'warm'):
                    stem = f'{arm}_seed{seed}'
                    with np.load(path/f'{stem}_codes.npz', allow_pickle=False) as codes:
                        for basis in BASES:
                            name = f'{stem}_{basis}_probe'
                            data = read_json(path/f'{name}.json')
                            checkpoint = torch.load(path/f'{name}.pt', weights_only=False, map_location='cpu')
                            self.check_library(data['library'], checkpoint['model'], name)
                            fit = data['fit']
                            assert fit['config']['probe_steps'] == 600 and len(fit['restarts']) == 3
                            assert not fit['feature_normalization_added'] and not fit['outcome_normalization_added']
                            best = min(r['validation_nmse'] for restart in fit['restarts'] for r in restart['history'])
                            assert fit['selected_source_validation_nmse'] == best
                            assert data['outcome_mean'] == mean and data['outcome_std'] == std
                            tasks = [(codes[k+'_'+basis], y) for k, y in zip(keys, outcomes)]
                            noisy = [codes[k+'_noisy_'+basis] for k in keys]
                            with np.load(path/f'{name}_predictions.npz', allow_pickle=False) as archive:
                                self.replay_assay(world+'/'+name, data, archive, tasks, codes['calibration_'+basis], noisy=noisy)
                            self.assays[world][name] = data
                        if arm in ('reuse', 'shuffled'):
                            name = stem+'_actual'
                            data = read_json(path/f'{name}.json')
                            checkpoint = torch.load(path/f'{stem}.pt', weights_only=False, map_location='cpu')
                            self.check_library(data['library'], checkpoint['libraries'][0], name)
                            tasks = [(codes[k+'_training'], y) for k, y in zip(keys, outcomes)]
                            noisy = [codes[k+'_noisy_training'] for k in keys]
                            with np.load(path/f'{name}_predictions.npz', allow_pickle=False) as archive:
                                self.replay_assay(world+'/'+name, data, archive, tasks, codes['calibration_training'], noisy=noisy)
                            if arm == 'reuse':
                                states = torch.load(path/f'{stem}_scratch.pt', weights_only=False, map_location='cpu')
                                self.replay_scratch(world+'/'+stem, data['scratch'], states, tasks, seed)
                            self.assays[world][name] = data

    def replay_scratch(self, name, results, states, tasks, seed):
        for level in (32, 128):
            assert len(results[str(level)]) == len(tasks)
            for target, (row, (x, y)) in enumerate(zip(results[str(level)], tasks)):
                support, query = split_rows(len(x), 70000+seed, target)
                support = support[:level]
                assert row['support_indices'] == support.tolist() and row['query_indices'] == query.tolist()
                assert row['inner_support'] == support[:level//2].tolist()
                assert row['inner_query'] == support[level//2:].tolist()
                assert len(row['history']) == 3*13
                state = states[f'{level}_{target:02d}']
                library = checkpoint_library(state)
                # The final selected scratch program is not persisted. Select
                # it independently from support, never from the outer query.
                program = support_route(x[support], y[support], library)
                prediction = scalar_program(x[query], program, library)
                self.check_metrics(prediction, y[query], row['scratch'], name+f'/scratch/{level}/{target}')

    def private_gate_audit(self):
        if not (self.root/'grading.json').exists():
            raise RuntimeError('Private gate audit requires completed grading.json and oracle outputs')
        self.verify_frozen()
        grading = read_json(self.root/'grading.json')
        self.private_opened = True
        recomputed = {}
        factors_report = {}
        for world_index, world in enumerate(('world_0','world_1','world_2')):
            path = self.root/world
            for name in ('grading_only.npz','grading_only_programs.json'):
                self.hashes[world+'/'+name] = sha(path/name)
            specifications = read_json(path/'grading_only_programs.json')
            targets = specifications['target']
            with np.load(path/'grading_only.npz',allow_pickle=False) as factors, \
                    np.load(path/'observations.npz',allow_pickle=False) as public:
                count = factors['test'].shape[1]
                assert count == (3,4,5)[world_index]
                private_consistency(public,factors,specifications)
                factor_results = {}
                expected_records = {(r['seed'],r['arm']):r for r in
                    grading['worlds'][world]['perception']['records']}
                for seed in range(3):
                    for arm in (*ARMS,'warm'):
                        record = expected_records[(seed,arm)]
                        name = f'{arm}_seed{seed}'
                        with np.load(path/f'{name}_codes.npz',allow_pickle=False) as codes:
                            results = {}
                            for basis in ('training',*BASES):
                                matching,linear = independent_factor_map(codes['train_a_'+basis],factors['train_a'])
                                truth = factors['test']
                                clean = independent_factor_scores(codes['test_'+basis],truth,matching,linear)
                                noisy = independent_factor_scores(codes['test_noisy_'+basis],truth,matching,linear)
                                expected = record['bases'][basis]
                                self.compare(clean['matched_per_factor_r2'],expected['matched']['per_factor_r2'],name+'/'+basis+'/factors')
                                self.compare(clean['full_linear_per_factor_r2'],expected['full_linear']['per_factor_r2'],name+'/'+basis+'/full')
                                self.compare(noisy['matched_per_factor_r2'],expected['noisy_matched']['per_factor_r2'],name+'/'+basis+'/noisy')
                                results[basis] = dict(clean=clean,noisy=noisy)
                            factor_results[(seed,arm)] = results
                oracle_validations = []
                oracle_cubics = {'32':[],'128':[]}
                keys = sorted(k for k in public.files if k.startswith('target_') and k.endswith('_images'))
                pooled = np.concatenate([public[f'source_{j:02d}_train_outcomes'] for j in range(6)])
                ymean,ystd = float(pooled.mean()),float(pooled.std())
                calibration = factors['calibration']
                cmean,cstd = calibration.mean(axis=0),np.sqrt(np.maximum(calibration.var(axis=0,ddof=1),1e-6))
                for seed in range(3):
                    name = f'oracle_seed{seed}'
                    data = read_json(path/f'{name}.json')
                    checkpoint = torch.load(path/f'{name}.pt',weights_only=False,map_location='cpu')
                    self.check_library(data['library'],checkpoint['model'],world+'/'+name)
                    tasks = [(((factors[k.removesuffix('_images')]-cmean)/cstd).astype(np.float32),
                              normalized_outcome(public[k.replace('_images','_outcomes')],ymean,ystd)) for k in keys]
                    with np.load(path/f'{name}_predictions.npz',allow_pickle=False) as archive:
                        self.replay_assay(world+'/'+name,data,archive,tasks,((calibration-cmean)/cstd).astype(np.float32))
                    for level in ('32','128'):
                        oracle_cubics[level].append(category_mean(data,targets,int(level)))
                    generator = torch.Generator().manual_seed(80000+seed+17)
                    scores = []
                    for task in range(6):
                        label = f'source_{task:02d}_val'
                        x = ((factors[label]-cmean)/cstd).astype(np.float32)
                        y = normalized_outcome(public[label+'_outcomes'],ymean,ystd)
                        indices = torch.randperm(len(x),generator=generator).numpy()
                        support,query = indices[:64],indices[64:192]
                        chosen = support_route(x[support],y[support],data['library'])
                        scores.append(metric_values(scalar_program(x[query],chosen,data['library']),y[query])['normalized_mse'])
                    score = float(np.mean(scores))
                    if not math.isclose(score,data['fit']['selected_source_validation_nmse'],rel_tol=1e-4,abs_tol=2e-6):
                        raise AssertionError(world+'/'+name+'/independent oracle source validation')
                    oracle_validations.append(score)
                    self.hashes[world+'/'+name+'.json'] = sha(path/f'{name}.json')
                entries = self.assays[world]
                common = {arm:[entries[f'{arm}_seed{s}_dsreg_probe'] for s in range(3)] for arm in (*ARMS,'warm')}
                actual = [entries[f'reuse_seed{s}_actual'] for s in range(3)]
                c = [category_mean(value,targets,128) for value in common['reuse']]
                a = [category_mean(value,targets,128) for value in actual]
                alternatives = {arm:[category_mean(value,targets,128) for value in common[arm]]
                                for arm in ('image_only','independent','quadratic')}
                both = [c[s]<=.05 and a[s]<=.05 and all(c[s]<alternative[s] for alternative in alternatives.values())
                        for s in range(3)]
                factor_scores = [factor_results[(s,'reuse')]['dsreg'] for s in range(3)]
                factor_mean = float(np.mean([np.mean(v['clean']['matched_per_factor_r2']) for v in factor_scores]))
                factor_worst = float(min(min(v['clean']['matched_per_factor_r2']) for v in factor_scores))
                factor_noise = float(np.mean([np.mean(v['clean']['matched_per_factor_r2'])-
                                             np.mean(v['noisy']['matched_per_factor_r2']) for v in factor_scores]))
                necessity = {name:independent_necessity(values,targets) for name,values in
                             (('common',common['reuse']),('actual',actual))}
                shortcuts = {name:independent_shortcut_margin(values,targets) for name,values in
                             (('common',common['reuse']),('actual',actual))}
                noise = {name:float(np.mean([category_mean(v,targets,128,'noisy_query')-
                                            category_mean(v,targets,128) for v in values])) for name,values in
                         (('common',common['reuse']),('actual',actual))}
                rank = read_json(path/'dimension.json')
                recomputed[world] = dict(treatment=c,actual=a,controls=alternatives,
                    all_means={arm:float(np.mean([category_mean(v,targets,128) for v in values])) for arm,values in common.items()},
                    same_seed_conjunction=both,factor_mean=factor_mean,factor_worst=factor_worst,
                    factor_noise_drop=factor_noise,necessity=necessity,shortcut_margin=shortcuts,noise=noise,
                    dimension_pass=rank['dimension']==count and rank['agreement_fraction']==1 and not rank['boundary_selected'],
                    oracle_cubic=oracle_cubics,oracle_source_validation=oracle_validations,
                    oracle_valid=all(np.mean(v)<=.01 for v in oracle_cubics.values()) and np.mean(oracle_validations)<=.01)
                factors_report[world] = dict(private_renderer_and_outcomes_consistent=True,
                    factor_results_verified=len(factor_results)*4,post_dsreg_treatment_mean=factor_mean,
                    post_dsreg_treatment_worst=factor_worst,oracle_source_validation_independently_recomputed=oracle_validations)
        macro = {arm:float(np.mean([v['all_means'][arm] for v in recomputed.values()])) for arm in (*ARMS,'warm')}
        contrasts = {}
        for arm in ('image_only','independent','quadratic'):
            directions = [np.mean(v['treatment'])<np.mean(v['controls'][arm]) for v in recomputed.values()]
            counts = [sum(t<c for t,c in zip(v['treatment'],v['controls'][arm])) for v in recomputed.values()]
            contrasts[arm] = macro[arm]-macro['reuse']>=.02 and macro['reuse']<=.8*macro[arm] and all(directions) and min(counts)>=2
        gates = dict(encoder_contrasts=all(contrasts.values()),encoder_accuracy=macro['reuse']<=.05,
            improves_warmup=macro['reuse']<macro['warm'],
            physical_variables=all(v['factor_mean']>=.95 and v['factor_worst']>=.9 for v in recomputed.values()),
            dimension_discovery=all(v['dimension_pass'] for v in recomputed.values()),
            actual_library_accuracy=np.mean([np.mean(v['actual']) for v in recomputed.values()])<=.05,
            same_run_conjunction=all(sum(v['same_seed_conjunction'])>=2 for v in recomputed.values()),
            necessity=all(all(v['necessity'].values()) for v in recomputed.values()),
            shortcut_margin=all(all(margin>=.2 for margin in v['shortcut_margin'].values()) for v in recomputed.values()),
            small_noise_robustness=all(v['factor_noise_drop']<=.01 and all(noise<=.01 for noise in v['noise'].values()) for v in recomputed.values()),
            positive_probe_valid=all(v['oracle_valid'] for v in recomputed.values()))
        gates = {key:bool(value) for key,value in gates.items()}
        assert gates == grading['gates'], (gates,grading['gates'])
        assert all(gates.values()) == grading['full_positive']
        for arm,value in macro.items():
            self.compare(value,grading['macro_primary_nmse'][arm],'macro/'+arm)
        return dict(private_renderer_and_outcomes_verified=True,factors=factors_report,
                    independently_recomputed_gates=gates,full_positive=all(gates.values()),
                    macro_primary_nmse=macro,all_grader_gates_match=True)


def category_mean(data, specifications, level, key='reuse', kind='product_product'):
    values = [row[key]['normalized_mse'] for row,(name,_) in
              zip(data['test'][str(level)],specifications) if name==kind]
    return float(np.mean(values))


def independent_necessity(results, specifications):
    cubic, mixed = [], {'sum_product':[], 'product_sum':[]}
    for data in results:
        for row,(kind,_) in zip(data['test']['128'],specifications):
            p = row['program']
            if kind == 'product_product':
                repeated = p['calls']==2 and p['inner']==p['outer']
                k = p['outer']
                cubic.append((repeated,row[f'remove_{k}']['normalized_mse']-row['reuse']['normalized_mse'],
                              abs(row[f'remove_{1-k}']['normalized_mse']-row['reuse']['normalized_mse'])))
            elif kind in mixed:
                mixed[kind].append((p['calls']==2 and p['inner']!=p['outer'],
                    row['remove_0']['normalized_mse']-row['reuse']['normalized_mse'],
                    row['remove_1']['normalized_mse']-row['reuse']['normalized_mse']))
    passed = all(r[0] for r in cubic) and np.mean([r[1] for r in cubic])>=.2 and np.mean([r[2] for r in cubic])<=.01
    for rows in mixed.values():
        if rows:
            passed = passed and all(r[0] for r in rows) and min(np.mean([r[1] for r in rows]),np.mean([r[2] for r in rows]))>=.1
    return bool(passed)


def independent_shortcut_margin(results, specifications):
    baseline = min(np.mean([category_mean(v,specifications,128,key) for v in results]) for key in
                   ('constant','single_affine','single_spline','linear','one_call'))
    prediction = np.mean([category_mean(v,specifications,128) for v in results])
    return float(baseline-prediction)


def independent_factor_map(code, factors):
    h,z = np.asarray(code,dtype=np.float64),np.asarray(factors,dtype=np.float64)
    hc,zc = h-h.mean(axis=0),z-z.mean(axis=0)
    correlation = hc.T@zc/np.maximum(np.sqrt(np.sum(hc**2,axis=0)[:,None]*np.sum(zc**2,axis=0)[None,:]),1e-15)
    n,d = z.shape[1],h.shape[1]
    best,assignment = -np.inf,{}
    if d>=n:
        for coordinates in itertools.permutations(range(d),n):
            score = sum(abs(correlation[j,i]) for i,j in enumerate(coordinates))
            if score>best:
                best,assignment = score,dict(enumerate(coordinates))
    else:
        for selected in itertools.combinations(range(n),d):
            for coordinates in itertools.permutations(range(d)):
                score = sum(abs(correlation[j,i]) for i,j in zip(selected,coordinates))
                if score>best:
                    best,assignment = score,dict(zip(selected,coordinates))
    matching = []
    for factor in range(n):
        coordinate = assignment.get(factor)
        if coordinate is None:
            matching.append((None,0.,float(z[:,factor].mean())))
        else:
            slope = float(np.sum(hc[:,coordinate]*zc[:,factor])/max(float(np.sum(hc[:,coordinate]**2)),1e-15))
            matching.append((coordinate,slope,float(z[:,factor].mean()-slope*h[:,coordinate].mean())))
    linear = np.linalg.lstsq(np.column_stack((np.ones(len(h)),h)),z,rcond=None)[0]
    return matching,linear


def independent_factor_scores(code, truth, matching, linear):
    h,z = np.asarray(code,dtype=np.float64),np.asarray(truth,dtype=np.float64)
    pred = np.column_stack([np.full(len(h),intercept) if coordinate is None else
                           h[:,coordinate]*slope+intercept for coordinate,slope,intercept in matching])
    full = np.column_stack((np.ones(len(h)),h))@linear
    variance = np.maximum(np.var(z,axis=0),1e-15)
    return dict(matched_per_factor_r2=(1-np.mean((pred-z)**2,axis=0)/variance).tolist(),
                full_linear_per_factor_r2=(1-np.mean((full-z)**2,axis=0)/variance).tolist())


def private_measurement(z, kind, coordinates):
    a,b,c = z[:,coordinates].T
    if kind=='product_product':value=a*b*c
    elif kind=='sum_sum':value=(a+b)/2+c/np.sqrt(2)
    elif kind=='sum_product':value=(a*b+c)/np.sqrt(2)
    elif kind=='product_sum':value=(a+b)*c/np.sqrt(2)
    else:raise AssertionError(kind)
    return value[:,None].astype(np.float32)


def private_consistency(public, private, specifications):
    a,b,c = (private[k] for k in ('a','b','c'))
    for matrix,norm in ((a,14.4),(b,1.728),(c,1.152)):
        np.testing.assert_allclose(np.linalg.norm(matrix,axis=0),norm,rtol=1e-10,atol=1e-12)
    assert len(set(map(tuple,(private['masks']>0).T))) == a.shape[1]
    assert np.linalg.svd(a,compute_uv=False)[-1]>np.linalg.norm(b,2)+1.3*np.linalg.norm(c,2)
    def render(z):
        return (.5+.45*np.tanh((private['background']+z@a.T+np.tanh(z)@b.T+np.sin(1.3*z)@c.T)/2)).astype(np.float32).reshape(-1,1,24,24)
    for name,private_key in [('train_a','train_a'),('train_b','train_b'),('val_a','val_a'),
                             ('val_b','val_b'),('calibration','calibration'),('test','test')]:
        z = private[private_key][:8]
        np.testing.assert_allclose(render(z),public[name][:8],atol=1e-7,rtol=1e-6)
    for family in ('source','target'):
        for task,(kind,coordinates) in enumerate(specifications[family]):
            for split in (('train','val') if family=='source' else ('evaluation',)):
                key=f'{family}_{task:02d}_{split}'
                np.testing.assert_allclose(private_measurement(private[key],kind,coordinates),public[key+'_outcomes'],atol=2e-6,rtol=2e-6)
                np.testing.assert_allclose(render(private[key][:8]),public[key+'_images'][:8],atol=1e-7,rtol=1e-6)


_PROGRAMS = {}


def programs(width):
    if width in _PROGRAMS:
        return _PROGRAMS[width]
    rows = []
    def add(calls, coordinates, inner=0, outer=0, shape=0, leaf_signs=(1,1,1), root_sign=1, literal=None):
        rows.append(dict(calls=calls, coordinates=coordinates, inner=inner, outer=outer,
                         shape=shape, leaf_signs=leaf_signs, root_sign=root_sign, literal=literal))
    for literal in (0., -1., 1.):
        add(0, (0,0,0), literal=literal)
    for coordinate in range(width):
        for sign in (-1,1):
            add(0, (coordinate,coordinate,coordinate), leaf_signs=(sign,1,1))
    for i,j in itertools.product(range(width), repeat=2):
        for op in range(2):
            for a,b in itertools.product((-1,1), repeat=2):
                for root in (-1,1):
                    add(1, (i,j,j), outer=op, leaf_signs=(a,b,1), root_sign=root)
    for coordinates in itertools.permutations(range(width),3):
        for inner,outer in itertools.product(range(2), repeat=2):
            for shape in (0,1):
                for signs in itertools.product((-1,1), repeat=3):
                    for root in (-1,1):
                        add(2, coordinates, inner, outer, shape, signs, root)
    _PROGRAMS[width] = rows
    return rows


def batched_programs(x, batch, library):
    """Independent vectorization used only for support-only scratch routing."""
    x = np.asarray(x, dtype=np.float32)
    coef = np.asarray(library['coefficients'], dtype=np.float32)
    output = np.empty((len(x), len(batch)), dtype=np.float32)
    for call_count, shape in ((0,0),(1,0),(2,0),(2,1)):
        indices = [j for j,p in enumerate(batch) if p['calls'] == call_count and (call_count < 2 or p['shape'] == shape)]
        if not indices:
            continue
        selected = [batch[j] for j in indices]
        coordinates = np.array([p['coordinates'] for p in selected])
        signs = np.array([p['leaf_signs'] for p in selected], dtype=np.float32)
        root = np.array([p['root_sign'] for p in selected], dtype=np.float32)
        def binary(op, a, b):
            c = coef[np.array(op)]
            return c[:,0]+c[:,1]*a+c[:,2]*b+c[:,3]*a*b
        a = x[:,coordinates[:,0]]*signs[:,0]
        if call_count == 0:
            literal = np.array([np.nan if p['literal'] is None else p['literal'] for p in selected], dtype=np.float32)
            value = np.where(np.isnan(literal), a, literal)
        else:
            b = x[:,coordinates[:,1]]*signs[:,1]
            outer = [p['outer'] for p in selected]
            if call_count == 1:
                value = binary(outer,a,b)
            else:
                c = x[:,coordinates[:,2]]*signs[:,2]
                inner = [p['inner'] for p in selected]
                value = binary(outer,binary(inner,a,b),c) if shape == 0 else binary(outer,a,binary(inner,b,c))
        output[:,indices] = np.float32(library['output_scale'])*(value*root)+np.float32(library['output_bias'])
    return output


def support_route(x, y, library):
    candidates = programs(x.shape[1])
    losses = np.empty(len(candidates), dtype=np.float32)
    for start in range(0, len(candidates), 512):
        batch = candidates[start:start+512]
        prediction = batched_programs(x,batch,library)
        losses[start:start+len(batch)] = np.mean((prediction-y)**2,axis=0)
    # The independent enumeration is by increasing call count and index.
    return candidates[int(np.argmin(losses))]


def self_test():
    x = np.array([[10.,20.,30.],[-2.,3.,4.]],dtype=np.float32)
    library = dict(coefficients=[[0,0,0,1],[0,2**-.5,2**-.5,0]], output_scale=2., output_bias=3.)
    p = dict(calls=2,coordinates=(0,1,2),inner=0,outer=0,shape=0,
             leaf_signs=(1,1,1),root_sign=1,literal=None)
    expected = (2*np.prod(x,axis=1)+3)[:,None]
    np.testing.assert_allclose(scalar_program(x,p,library),expected)
    assert scalar_program(x,p,library)[0,0] == 12003.  # No hidden clipping/inner affine.
    selected = programs(3)
    matrix = batched_programs(x,selected,library)
    for index in (0,1,5,10,len(selected)//2,len(selected)-1):
        np.testing.assert_array_equal(matrix[:,index:index+1],scalar_program(x,selected[index],library))
    p['shape'] = 1
    np.testing.assert_array_equal(scalar_program(x,p,library),expected)
    p.update(root_sign=-1,leaf_signs=(-1,1,1))
    np.testing.assert_array_equal(scalar_program(x,p,library),expected)
    selected_copy = support_route(x,(2*x[:,0]+3)[:,None],library)
    assert selected_copy['calls'] == 0 and selected_copy['coordinates'][0] == 0
    z = np.random.default_rng(18).normal(size=(32,3))
    h = z[:,[2,0,1]]*np.array([-2.,3.,-1.])+np.array([.2,-.1,.4])
    matching,linear = independent_factor_map(h,z)
    scores = independent_factor_scores(h,z,matching,linear)
    np.testing.assert_allclose(scores['matched_per_factor_r2'],np.ones(3),atol=1e-12)
    np.testing.assert_allclose(scores['full_linear_per_factor_r2'],np.ones(3),atol=1e-12)
    row = dict(program=dict(calls=2,inner=0,outer=0),reuse=dict(normalized_mse=.04),
               remove_0=dict(normalized_mse=.7),remove_1=dict(normalized_mse=.04))
    for name in ('constant','single_affine','single_spline','linear','one_call'):
        row[name] = dict(normalized_mse=.9)
    result = dict(test={'128':[row]})
    specifications = [('product_product',[0,1,2])]
    assert independent_necessity([result],specifications)
    assert independent_shortcut_margin([result],specifications) >= .2
    row['program']['calls'] = 0
    assert not independent_necessity([result],specifications)
    with tempfile.TemporaryDirectory() as temporary:
        try:
            Audit(temporary)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Audit must refuse a missing main freeze marker')
    print('Independent NumPy parser self-test passed; no campaign files opened.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--include-private-grading',action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.output is None:
        parser.error('--output is required for a completed campaign audit')
    audit = Audit(args.output)
    manifest = audit.verify_frozen()
    audit.source_checkpoints()
    audit.replay_main()
    gate_audit = None
    if args.include_private_grading:
        gate_audit = audit.private_gate_audit()
    audit.verify_frozen()
    report = dict(passed=True,reviewer='/root/encoder_implementation_auditor',
        proposal_sha256=APPROVED,main_frozen_sha256=audit.marker_hash,
        private_grading_opened=audit.private_opened,source_runs=audit.source_runs,
        replayed_target_records=audit.records,replayed_prediction_arrays=audit.replayed_predictions,
        maximum_prediction_difference=audit.maximum_prediction_difference,
        maximum_metric_difference=audit.maximum_metric_difference,root_file_sha256=audit.hashes,
        independent_private_gate_audit=gate_audit,
        learner_code_modified=False,full_experiments_launched=False,warnings=audit.warnings,
        script_sha256=sha(__file__),completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    (args.output/'postrun_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    lines = ['# Independent completed campaign replay audit','',
        'The saved measurements pass independent replay and provenance verification. This is an audit of the results, not a claim that the research hypothesis succeeded.','',
        f"All {len(audit.source_runs)} source checkpoints use the fixed final 8,000-update schedule. Their warm-up units and source-only outcome calibration are verified.",
        f"Replayed {audit.records:,} target records and {audit.replayed_predictions:,} prediction arrays using independent NumPy scalar programs and baseline fits.",
        f"Maximum prediction difference: {audit.maximum_prediction_difference:.8g}. Maximum metric difference: {audit.maximum_metric_difference:.8g}.",'',
        'Target supports are nested at 32/128 rows and share the same disjoint 512-row query set. Source/checkpoint/prediction hashes match the main freeze manifest. No learner code or frozen input was modified.']
    if gate_audit is not None:
        lines += ['', 'Private grading was opened only after verifying the main freeze marker. Physical recovery, private renderer/outcome consistency, oracle predictions, and every scientific decision gate were recomputed independently.','',
                  f"Scientific full-positive result: **{gate_audit['full_positive']}**. The independent gates match the saved grader exactly.",'',
                  '| Scientific criterion | Pass |','|---|---|']
        lines += [f'| {key} | {value} |' for key,value in gate_audit['independently_recomputed_gates'].items()]
    else:
        lines += ['', 'Private grading was not opened. Scientific gate verification is not part of this public-artifact-only invocation.']
    lines += ['', f"Exact audit details and provenance are saved in `postrun_audit.json`. Script SHA-256: `{report['script_sha256']}`."]
    (args.output/'postrun_audit.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_runs','root_file_sha256')},indent=2))


if __name__ == '__main__':
    main()
