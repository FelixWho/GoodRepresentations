"""Summarize planned nonlinear-image runs and their optional replication stage.

Run from the repository root:
  python SIGReg/nonlinear_report.py --directory SIGReg/results/nonlinear_images_20261101

No models are trained or probes refitted. Each completed result is checked
against the frozen plan and archived sources before inclusion.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t


GROUPS = ['random', 'reference', 'strong_weight', 'equal_correlations',
          'swapped_layout', 'supervised', 'warm_random', 'warm_reference']
LABELS = {
    'random': 'Uniform directions', 'reference': 'Adaptive covariance directions',
    'strong_weight': 'Uniform, stronger weight', 'equal_correlations': 'Uniform, equal correlations',
    'swapped_layout': 'Uniform, swapped layout', 'supervised': 'Supervised diagnostic',
    'warm_random': 'Supervised then uniform', 'warm_reference': 'Supervised then adaptive',
}
COLORS = dict(random='#C64740', reference='#167A9B', strong_weight='#9876B5',
              equal_correlations='#B79A42', swapped_layout='#E18C3B',
              supervised='#586A6C', warm_random='#C64740', warm_reference='#167A9B')
PRIMARY = ['random', 'reference', 'strong_weight', 'supervised']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    if not n:
        return dict(n=0, mean=None, sd=None, se=None, ci95=None)
    sd = float(x.std(ddof=1)) if n > 1 else None
    se = sd / n ** .5 if sd is not None else None
    half = float(t.ppf(.975, n-1) * se) if se is not None else None
    return dict(n=n, mean=float(x.mean()), sd=sd, se=se,
                ci95=[float(x.mean()-half), float(x.mean()+half)] if half is not None else None)


def compact_metrics(run):
    g, p = run['geometry'], run['probes']
    result = dict(common_objective=g['random_objective_at_lambda_005'],
                  alignment_mse_over_4=g['alignment_mse_over_4'],
                  sigreg=g['sigreg'], participation_ratio=g['participation_ratio'],
                  bottom_half_variance_fraction=g['bottom_half_variance_fraction'],
                  mean_variance=g['mean_variance'], training_seconds=run['training_seconds'],
                  reference_seconds=run['reference_seconds'], probe_seconds=p['seconds'])
    for target in ('shared', 'view'):
        for transform in ('raw', 'standardized', 'whitened'):
            for n, entry in p['ridge'][target][transform].items():
                for group in ('strong', 'weak', 'all'):
                    key = f'{target}_ridge_{transform}_{n}_{group}'
                    result[key] = entry['test'][f'mse_{group}']
                    if target == 'shared' and group in ('strong', 'weak'):
                        rho = run['config'][f'rho_{group}']
                        result[key + '_recovered_fraction'] = (1-result[key])/rho
        if target in p['mlp']:
            for group in ('strong', 'weak', 'all'):
                result[f'{target}_mlp_{group}'] = p['mlp'][target]['test'][f'mse_{group}']
        for group in ('strong', 'weak', 'all'):
            result[f'{target}_baseline_{group}'] = p['ridge'][target]['raw']['2048']['train_mean_baseline_test'][f'mse_{group}']
    return result


def load_results(directory):
    plan_path = directory / 'confirmatory_plan.json'
    plan = json.loads(plan_path.read_text())
    expected_hashes = plan['source_hashes']
    plans = [('original', plan_path, plan)]
    replication_path = directory / 'replication_plan.json'
    if replication_path.exists():
        replication = json.loads(replication_path.read_text())
        if replication['source_hashes'] != expected_hashes:
            raise ValueError('Replication uses different source hashes')
        plans.append(('replication', replication_path, replication))
    combined = hashlib.sha256(json.dumps(expected_hashes, sort_keys=True).encode()).hexdigest()
    snapshot = directory / 'sources' / combined[:16]
    for name, expected in expected_hashes.items():
        path = snapshot / name
        if not path.exists() or digest(path) != expected:
            raise ValueError(f'Missing or mismatched frozen source: {path}')
    records, missing = [], []
    jobs = [(stage, job) for stage, _, source_plan in plans for job in source_plan['jobs']]
    if len({job['name'] for _, job in jobs}) != len(jobs):
        raise ValueError('Run names overlap between plans')
    for stage, job in jobs:
        folder = directory / job['name']
        path = folder / 'result.json'
        if not path.exists():
            missing.append(job['name'])
            continue
        run = json.loads(path.read_text())
        for key in ('seed', 'method', 'config'):
            if run[key] != job[key]:
                raise ValueError(f'{job["name"]}: result disagrees with planned {key}')
        if run['source_hashes'] != expected_hashes:
            raise ValueError(f'{job["name"]}: source hashes differ from frozen plan')
        if run['probes'] is None or not run['probes']['mlp']:
            raise ValueError(f'{job["name"]}: missing confirmatory probes')
        if job['warmstart']:
            warm_path = directory / job['warmstart']
            if run['warmstart_sha256'] != digest(warm_path):
                raise ValueError(f'{job["name"]}: warm-start checkpoint hash mismatch')
        record = dict(name=job['name'], stage=stage,
                      group=re.sub(r'_seed\d+$', '', job['name']),
                      seed=job['seed'], config=job['config'], method=job['method'],
                      warmstart=job['warmstart'], metrics=compact_metrics(run),
                      covariance_eigenvalues=run['geometry']['covariance_eigenvalues'],
                      per_factor_shared_whitened_ridge=run['probes']['ridge']['shared']['whitened']['2048']['test']['mse_per_factor'],
                      per_factor_view_whitened_ridge=run['probes']['ridge']['view']['whitened']['2048']['test']['mse_per_factor'],
                      hashes={name: digest(folder / name) for name in
                              ['result.json', 'final.pt', 'evaluation_features.npz']},
                      result=run)
        records.append(record)
    groups = group_records(records)
    paired = pair_records(records)
    summary = dict(status='complete' if not missing else 'incomplete',
                   completed=len(records), planned=len(jobs), missing=missing,
                   completed_optimizer_steps=sum(row['config']['steps'] for row in records),
                   planned_optimizer_steps=sum(job['config']['steps'] for _, job in jobs),
                   confirmatory_plan_sha256=digest(plan_path), source_hashes=expected_hashes,
                   plan_stages={stage: dict(path=path.name, sha256=digest(path),
                                           planned=len(source_plan['jobs']),
                                           completed=sum(row['stage']==stage for row in records))
                                for stage, path, source_plan in plans},
                   source_snapshot=str(snapshot.relative_to(directory)),
                   report_source_sha256=digest(Path(__file__)),
                   groups=groups, paired=paired,
                   original_groups=group_records([r for r in records if r['stage']=='original']),
                   replication_groups=group_records([r for r in records if r['stage']=='replication']),
                   paired_original=pair_records([r for r in records if r['stage']=='original']),
                   paired_replication=pair_records([r for r in records if r['stage']=='replication']),
                   runs=[{key: value for key, value in row.items() if key != 'result'} for row in records])
    validation_path = directory / 'independent_validation.json'
    if validation_path.exists():
        summary['independent_validation'] = json.loads(validation_path.read_text())
        summary['independent_validation_sha256'] = digest(validation_path)
    return summary, records


def group_records(records):
    groups = {}
    for group in GROUPS:
        rows = [row for row in records if row['group'] == group]
        keys = sorted({key for row in rows for key in row['metrics']})
        groups[group] = dict(n=len(rows), seeds=[row['seed'] for row in rows],
                             metrics={key: stats([row['metrics'][key] for row in rows]) for key in keys})
    return groups


def pair_records(records):
    paired = {}
    for first, second in [('random', 'reference'), ('warm_random', 'warm_reference'),
                          ('warm_random', 'supervised'), ('warm_reference', 'supervised')]:
        a = {r['seed']: r for r in records if r['group'] == first}
        b = {r['seed']: r for r in records if r['group'] == second}
        seeds = sorted(a.keys() & b.keys())
        keys = sorted(set.intersection(*(set(a[s]['metrics']) & set(b[s]['metrics']) for s in seeds))) if seeds else []
        paired[f'{first}_minus_{second}'] = dict(
            seeds=seeds, n=len(seeds),
            metrics={key: dict(**stats([a[s]['metrics'][key]-b[s]['metrics'][key] for s in seeds]),
                               differences=[a[s]['metrics'][key]-b[s]['metrics'][key] for s in seeds]) for key in keys})
    return paired


def fmt(statistic, digits=4):
    if not statistic or statistic['n'] == 0:
        return 'pending'
    mean = f"{statistic['mean']:.{digits}f}"
    return mean + (f" ± {statistic['sd']:.{digits}f}" if statistic['sd'] is not None else ' (one seed)')


def group_stat(summary, group, metric):
    return summary['groups'][group]['metrics'].get(metric)


def make_report(directory, summary, records):
    lines = ['# Nonlinear image encoders: what survives downstream?', '',
             '<!-- Generated by nonlinear_report.py from the frozen confirmatory plan. -->', '',
             f"**Status: {summary['completed']} of {summary['planned']} planned runs complete; {summary['completed_optimizer_steps']:,} encoder updates.**", '']
    if summary['missing']:
        lines += ['This is an incomplete campaign report. Missing jobs are listed below;',
                  'completed runs are retained, and the final comparison is not yet available.', '']
    else:
        a = group_stat(summary, 'random', 'shared_ridge_whitened_2048_weak')['mean']
        b = group_stat(summary, 'reference', 'shared_ridge_whitened_2048_weak')['mean']
        direction = 'higher' if a > b else 'lower'
        lines += [f'With uniform random directions, predicting the weaker shared factors has',
                  f'**MSE {a:.4f}**, compared with **{b:.4f}** using adaptive covariance directions.',
                  f'The uniform result is {direction} after whitening the features before a linear',
                  'probe. These are held-out prediction errors, not Gaussianity scores.', '']
    lines += [
        'The images are small grids of moving blobs. Each blob has two coordinates,',
        'giving 32 known factors. Two images of the same underlying object measure',
        'half the factors more consistently than the other half. A nonlinear',
        'convolutional network learns a 32-number representation without a separate',
        'projector. We then ask how accurately a new predictor can recover each factor.', '',
        '**Lower MSE is better.** A unit-variance shared factor has a no-information',
        'reference MSE of 1. Even the original noisy coordinates cannot predict it',
        'perfectly: their ideal MSEs are 0.4 for the stronger group and 0.8 for the',
        'weaker group. In the equal-correlation control both floors are 0.4.',
        'The actual train-mean baseline is measured separately in every result.', '',
        'The second target is the **observed view coordinate** used to render an image.',
        'Its ideal image-decoding MSE is zero for an exactly inverted renderer.',
        'A high error here means a specified downstream predictor cannot readily',
        'recover information that was present in that image.', '',
        '![Nonlinear image results](summary.png)', '',
        'The figure uses whitened ridge probes fitted with 2,048 labels. Panel A also',
        'shows nonlinear probes. Error bars are sample standard deviations across',
        'training seeds; small points show individual seeds. Spectral curves are',
        'seed means with min–max bands, using 4,096 independent evaluation images.',
        'They are estimates of population covariance, not minibatch spectra.',
        'Warm-start arrows compare the supervised diagnostic checkpoint with its',
        'continued self-supervised training; they do not represent a new supervised',
        'training method. A spread-out covariance spectrum does not guarantee that',
        'all factors remain decodable; the downstream errors must be checked separately.', '',
        '## Main downstream measurements', '',
        'All table entries are **mean ± sample SD over training seeds**. “Weaker”',
        'always denotes the second group of 16 factors; the equal-correlation',
        'control makes that group just as reliable as the first.', '',
    ]
    if 'replication' in summary['plan_stages']:
        lines += [
            '**Two stages:** the original plan uses three seeds per group. After seeing',
            'those primary results, we fixed five additional seeds for the uniform/adaptive',
            'comparison, with unchanged models, losses, and hyperparameters. Main tables',
            'combine all available primary seeds (eight when complete); controls retain',
            'three seeds. Original, extension-only, and combined paired estimates are',
            'reported separately below. The eight-seed study was not planned before',
            'the original three outcomes were seen.', '',
        ]
    for title, probe in [('Whitened linear probe', 'ridge_whitened_2048'),
                          ('Linear probe with global scaling only', 'ridge_raw_2048'),
                          ('Nonlinear probe after whitening', 'mlp')]:
        lines += [f'### {title}', '',
                  '| Training method | Seeds | Shared: stronger MSE | Shared: weaker MSE | View: stronger MSE | View: weaker MSE |',
                  '|---|---:|---:|---:|---:|---:|']
        for group in GROUPS:
            values = [fmt(group_stat(summary, group, f'{target}_{probe}_{factor}'))
                      for target in ('shared', 'view') for factor in ('strong', 'weak')]
            lines.append(f"| {LABELS[group]} | {summary['groups'][group]['n']} | " + ' | '.join(values) + ' |')
        lines.append('')
    lines += ['Coordinate-standardized probes and the smaller 512-label budget are also',
              'included in [summary.json](summary.json) and each run’s complete results.',
              'Whitening is fitted on the labeled training subset and uses a documented',
              'eigenvalue floor; it is not a proof of perfect invertibility. No extra',
              'noise is added to representations in this image study.', '',
              '### How much predictable shared variation does the probe recover?', '',
              r'The fraction is $(1-\mathrm{MSE})/\rho$: zero corresponds to MSE 1,',
              'and one corresponds to the ideal predictor from the original noisy',
              'coordinate. Values below are percentages for the whitened linear probe.',
              'They are not percentages of mutual information, and finite-sample values',
              'are deliberately not clipped to the interval from 0% to 100%.', '',
              '| Training method | Stronger predictable variance recovered | Weaker predictable variance recovered |',
              '|---|---:|---:|']
    for group in GROUPS:
        entries = []
        for factor in ['strong', 'weak']:
            s = group_stat(summary, group, f'shared_ridge_whitened_2048_{factor}_recovered_fraction')
            if s:
                percent = dict(s, mean=100*s['mean'], sd=100*s['sd'] if s['sd'] is not None else None)
                entries.append(fmt(percent, 1) + '%')
            else:
                entries.append('pending')
        lines.append(f'| {LABELS[group]} | ' + ' | '.join(entries) + ' |')
    lines += ['',
              '## Paired comparisons', '',
              'Differences below are **uniform minus adaptive** with matching training',
              'and evaluation seeds. Positive MSE differences favor adaptive directions.',
              'Intervals are 95% Student-t confidence intervals over paired seeds;',
              'the original three-seed intervals are particularly uncertain. They are not adjusted for the',
              'multiple exploratory metrics. They are not test-example confidence intervals.', '',
              '| Cohort and metric | Pairs | Mean difference | 95% paired-seed interval |',
              '|---|---:|---:|---:|']
    cohorts = [('Original plan', summary['paired_original'])]
    if 'replication' in summary['plan_stages']:
        cohorts += [('Five-seed extension', summary['paired_replication']), ('Combined', summary['paired'])]
    for cohort, pairs in cohorts:
        pair = pairs['random_minus_reference']
        for label, metric in [('Shared stronger MSE, whitened ridge', 'shared_ridge_whitened_2048_strong'),
                          ('Shared weaker MSE, whitened ridge', 'shared_ridge_whitened_2048_weak'),
                          ('Shared weaker MSE, nonlinear probe', 'shared_mlp_weak'),
                          ('View stronger MSE, whitened ridge', 'view_ridge_whitened_2048_strong'),
                          ('View weaker MSE, whitened ridge', 'view_ridge_whitened_2048_weak'),
                          ('Common random-slice objective', 'common_objective')]:
            s = pair['metrics'].get(metric)
            if s is None:
                lines.append(f'| {cohort}: {label} | 0 | pending | pending |')
            else:
                interval = f"[{s['ci95'][0]:.5f}, {s['ci95'][1]:.5f}]" if s['ci95'] else 'not available'
                lines.append(f"| {cohort}: {label} | {s['n']} | {s['mean']:.5f} | {interval} |")
    lines += ['', '## Geometry, objective, and cost', '',
              '| Training method | Common objective | Participation ratio (max 32) | Bottom-half variance fraction | Training seconds | Reference-update seconds |',
              '|---|---:|---:|---:|---:|---:|']
    for group in GROUPS:
        values = [fmt(group_stat(summary, group, metric), 3 if metric.endswith('seconds') else 4)
                  for metric in ['common_objective', 'participation_ratio', 'bottom_half_variance_fraction',
                                 'training_seconds', 'reference_seconds']]
        lines.append(f'| {LABELS[group]} | ' + ' | '.join(values) + ' |')
    lines += ['',
        'The common objective is view-to-view representation MSE divided by 4, plus',
        'the batch-scaled Epps–Pulley score multiplied by 0.05/0.95. Every model is',
        'evaluated at that same weight, including the stronger-weight model trained',
        'at 0.6. The objective is not a downstream MSE. Equal-correlation data define',
        'a different problem, so their objective should not be directly ranked against',
        'the default data. Participation ratio describes spectral spread, not algebraic',
        'rank or retained information. Variance fractions are dimensionless.', '',
        'Training time includes adaptive reference updates. Adaptive directions use',
        '1,024 fresh independent images every 100 updates to estimate covariance axes,',
        'then hold these directions fixed between refreshes. This extra data and compute',
        'are a disclosed cost; this is not a matched-wall-clock comparison or the',
        'population-covariance oracle used in the earlier linear proof. These are',
        'observed local CPU timings, not a controlled speed benchmark.', '',
        '## Warm-start intervention', '',
        'The supervised diagnostic trains all encoder layers to recover the observed',
        'view coordinates for 3,000 steps. Its labels are privileged information, so',
        'it is a capability check rather than a competing self-supervised method.',
        'Uniform and adaptive branches then continue from the same checkpoint for',
        '12,000 self-supervised updates. Test labels never enter encoder training.', '',
        '| Branch minus supervised starting point | Pairs | Weaker shared MSE change | Common objective change |',
        '|---|---:|---:|---:|']
    for group in ('warm_random', 'warm_reference'):
        pair = summary['paired'][f'{group}_minus_supervised']
        lines.append(f"| {LABELS[group]} | {pair['n']} | {fmt(pair['metrics'].get('shared_ridge_whitened_2048_weak'))} | {fmt(pair['metrics'].get('common_objective'))} |")
    lines += ['', 'These are changes in the same measured quantities at matched seeds. A lower',
              'objective accompanied by a higher factor-prediction MSE is evidence that',
              'improving the training score can accompany worse downstream decodability.', '']
    if 'independent_validation' in summary:
        validation = summary['independent_validation']
        renderer = validation.get('renderer_checks', [])
        score = validation.get('score_checks', [])
        lines += ['## Independent checks', '']
        if renderer:
            worst = max(r['recovered_view_coordinate_mse'] for r in renderer)
            lines += [f'An analytic inverse of the rendered pixels recovered the original view',
                      f'coordinates with MSE at most **{worst:.2e}** across {len(renderer)} fresh',
                      f'seeds of {renderer[0]["sample_count"]:,} objects each. Thus the image formation',
                      'step preserves the observed coordinates to numerical precision. The',
                      'images use floating-point intensities, not 8-bit quantization.', '']
        if score:
            worst = max(r['relative_error'] for r in score)
            lines += [f'A separate NumPy implementation of the complex empirical characteristic',
                      f'function checked {len(score)} completed primary checkpoints. Its regularizer',
                      f'agreed with the training helper to relative error at most **{worst:.2e}**',
                      'on the checked fresh batch and directions for each model. This checks',
                      'loss implementation, not unrestricted global optimality.', '']
        lines += ['Full values and validation-source provenance are in',
                  '[independent_validation.json](independent_validation.json).', '']
    lines += ['## Protocol and limits', '',
              '- Images: 16 Gaussian blobs in separate 8×8 patches, making 32×32 grayscale images.',
              '- Factors: 32 independent standard-Gaussian latents; view correlations 0.6/0.2, except the equal-correlation control.',
              '- Encoder: two strided convolution/ReLU layers, a 128-unit ReLU layer, and a 32-output linear layer; 136,576 trainable parameters, no projector.',
              '- Training: batch 32, 64 directions per step, Adam at 0.001 with cosine decay to 0.00001, no weight decay. Each self-supervised run uses 12,000 updates.',
              '- Probes: nested 512/2,048 labeled training examples, 1,024 validation examples, and 4,096 independent test examples. The main tables use 2,048 training labels.',
              '- Ridge: validation chooses each target factor’s penalty from a fixed grid. Centering, global scaling, standardization, and whitening use training features only.',
              '- Nonlinear probe: one 64-unit SiLU hidden layer; validation chooses a checkpoint from at most 150 epochs. It is a particular decoder, not an exhaustive search over all decoders.',
              '- Repetitions: original seeds 1, 2, and 3 per group; a separately planned primary replication adds seeds 4–8 when its plan is present. Earlier seed-0 pilots informed the original fixed plan and are excluded from these summaries.', '',
              '**Scope:** these are nonlinear encoders of synthetic rendered images, not',
              'natural-image benchmarks. A nonlinear representation can encode many',
              'covariance directions using a few factors, so rank alone is insufficient.',
              'Probe errors measure the cost for these finite-data decoders. They do not',
              'prove that all information about a factor is mathematically absent, that',
              'the optimizer reached a global minimum, or that adaptive directions',
              'universally solve the problem.', '']
    if (directory / 'large_probe_followup' / 'REPORT.md').exists():
        lines += ['A [separate larger-probe follow-up](large_probe_followup/REPORT.md)',
                  'tests more labels and decoder capacity. Those measurements use a',
                  'different probe protocol and are not pooled into the tables above.', '']
    lines += [
              '## Data and reproduction', '',
              'The [original frozen plan](confirmatory_plan.json) specifies the first stage.',
              'The separate [replication plan](replication_plan.json) records the',
              'additional primary seeds chosen after the original results.',
              'The generator checks each completed result’s configuration, source hashes,',
              'and warm-start hash before inclusion. All completed planned runs are retained.',
              '[summary.json](summary.json) contains per-run metrics, per-factor errors,',
              'paired differences, source hashes, and hashes of results, checkpoints, and',
              'evaluation feature arrays. The plotted figure is also available as',
              '[a vector PDF](summary.pdf).', '',
              'From the repository root:', '', '```bash',
              'python SIGReg/nonlinear_campaign.py --output SIGReg/results/nonlinear_images_20261101',
              'python SIGReg/nonlinear_replication.py --output SIGReg/results/nonlinear_images_20261101',
              'python SIGReg/nonlinear_report.py --directory SIGReg/results/nonlinear_images_20261101',
              '```', '',
              'The campaign resumes matching completed runs; use a fresh output directory',
              'for a new experiment. Rebuilding this report does not train models.', '',
              '| Run | Result | Final encoder | Evaluation features and targets |',
              '|---|---|---|---|']
    for row in records:
        name = row['name']
        lines.append(f'| {name} | [JSON]({name}/result.json) | [Checkpoint]({name}/final.pt) | [NumPy arrays]({name}/evaluation_features.npz) |')
    if summary['missing']:
        lines += ['', '### Pending runs', ''] + [f'- `{name}`' for name in summary['missing']]
    (directory / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def make_figure(directory, summary, records):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    by_group = {group: [r for r in records if r['group'] == group] for group in GROUPS}
    ax = axes[0, 0]
    short_labels = ['Uniform', 'Adaptive', 'Stronger weight', 'Supervised']
    labels = [f'{label}\n(n={len(by_group[group])})' for label, group in zip(short_labels, PRIMARY)]
    for i, group in enumerate(PRIMARY):
        for offset, key, marker in [(-.11, 'shared_ridge_whitened_2048_weak', 'o'),
                                    (.11, 'shared_mlp_weak', 's')]:
            values = [r['metrics'][key] for r in by_group[group]]
            if values:
                s = stats(values)
                ax.errorbar(i+offset, s['mean'], yerr=s['sd'] or 0, fmt=marker,
                            color=COLORS[group], capsize=4, markersize=7,
                            markerfacecolor=COLORS[group] if offset < 0 else 'white')
                ax.scatter(i+offset+np.linspace(-.035, .035, len(values)), values,
                           s=9, color=COLORS[group], alpha=.7)
    ax.plot([], [], 'o', color='#555', label='Whitened ridge')
    ax.plot([], [], 's', color='#555', markerfacecolor='white', label='Nonlinear probe')
    ax.axhline(.8, color='#555', ls='--', lw=1, label='Noisy-coordinate ideal: 0.8')
    ax.axhline(1, color='#999', ls=':', lw=1, label='No-information reference: 1')
    ax.set(xticks=range(4), xticklabels=labels, ylabel='Weaker shared-factor test MSE',
           title='A. Can downstream probes recover weak shared factors?')
    ax.legend(fontsize=8, loc='best')
    ax.grid(axis='y', alpha=.15)

    ax = axes[0, 1]
    for i, group in enumerate(PRIMARY):
        for offset, target, hatch in [(-.17, 'strong', None), (.17, 'weak', '//')]:
            values = [r['metrics'][f'view_ridge_whitened_2048_{target}'] for r in by_group[group]]
            if values:
                s = stats(values)
                ax.bar(i+offset, s['mean'], width=.29, color=COLORS[group],
                       alpha=1 if target == 'strong' else .45, hatch=hatch,
                       yerr=s['sd'] or 0, capsize=3)
                ax.scatter(i+offset+np.linspace(-.04, .04, len(values)), values,
                           s=13, facecolor='white', edgecolor='#444', linewidth=.5, zorder=3)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color='#777', label='Stronger factors'),
                       Patch(facecolor='#bbb', hatch='//', label='Weaker factors')], fontsize=8)
    ax.set(xticks=range(4), xticklabels=labels, ylabel='Observed view-coordinate test MSE',
           title='B. What information from the image remains decodable?', ylim=(0, 1.1))
    ax.grid(axis='y', alpha=.15)

    ax = axes[1, 0]
    for group in PRIMARY:
        values = np.asarray([r['covariance_eigenvalues'][::-1] for r in by_group[group]])
        if len(values):
            x = np.arange(1, values.shape[1]+1)
            ax.semilogy(x, np.maximum(values.mean(axis=0), 1e-12), color=COLORS[group], label=LABELS[group])
            ax.fill_between(x, np.maximum(values.min(axis=0), 1e-12),
                            np.maximum(values.max(axis=0), 1e-12), color=COLORS[group], alpha=.12)
    ax.set(xlabel='Covariance eigenvalue index (largest first)',
           ylabel='Variance in squared representation units',
           title='C. Spectrum estimated from 4,096 held-out images')
    if any(by_group[group] for group in PRIMARY):
        ax.legend(fontsize=8)
    ax.grid(alpha=.15)

    ax = axes[1, 1]
    initial = {r['seed']: r for r in by_group['supervised']}
    any_arrow = False
    for group in ['warm_random', 'warm_reference']:
        rows = [r for r in by_group[group] if r['seed'] in initial]
        for row in rows:
            before = initial[row['seed']]['metrics']
            after = row['metrics']
            start = (before['common_objective'], before['shared_ridge_whitened_2048_weak'])
            end = (after['common_objective'], after['shared_ridge_whitened_2048_weak'])
            ax.annotate('', xy=end, xytext=start,
                        arrowprops=dict(arrowstyle='->', color=COLORS[group], alpha=.5, lw=1.2))
            ax.scatter(*start, marker='s', color=COLORS['supervised'], s=24)
            ax.scatter(*end, color=COLORS[group], s=26)
            any_arrow = True
        if rows:
            ax.plot([], [], 'o-', color=COLORS[group], label=LABELS[group])
    if not any_arrow:
        ax.text(.5, .5, 'Warm-start runs pending', ha='center', va='center', transform=ax.transAxes)
    else:
        ax.legend(fontsize=8)
    ax.set(xlabel='Random-slice objective evaluated at weight 0.05',
           ylabel='Weaker shared-factor test MSE',
           title='D. Continued SSL from an informative start (3 seeds)')
    ax.grid(alpha=.15)
    fig.suptitle(f"Nonlinear image encoders — {summary['completed']}/{summary['planned']} planned runs complete", fontsize=15)
    fig.savefig(directory / 'summary.png', dpi=170)
    fig.savefig(directory / 'summary.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('SIGReg/results/nonlinear_images_20261101'))
    args = parser.parse_args()
    summary, records = load_results(args.directory)
    (args.directory / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    make_report(args.directory, summary, records)
    make_figure(args.directory, summary, records)
    print(json.dumps(dict(status=summary['status'], completed=summary['completed'],
                          planned=summary['planned'], missing=summary['missing']), indent=2))


if __name__ == '__main__':
    main()
