"""Frozen verification and reporting for the remaining-recovery diagnosis.

No training, parameter selection, or checkpoint changes take place here.
"""
import collections
import json
from pathlib import Path
import shutil
import numpy as np
import torch
import composition_core as core
from composition_train import training_batches, Config
from composition_remaining_diagnosis import build
from composition_confidence_control import ConfidenceEncoder
from composition_rounding_repair import StableConfidenceEncoder
from compare_composition_confidence import metrics
import audit_composition_postrun as audit

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results/encoder_composition_remaining_20261104'
ORIGINAL = HERE / 'results/encoder_composition_20261103'
PARENT = HERE / 'results/encoder_composition_confidence_20261104'


def write(name, value):
    audit.save(OUT / name, value)


def exact_audit(wi):
    directory = OUT / 'exact' / f'world_{wi}'
    world = audit.World(ORIGINAL / f'world_{wi}')
    fit = json.loads((directory / 'fit.json').read_text())
    saved = json.loads((directory / 'grading.json').read_text())
    reference = json.loads((world.path / 'references/symbolic_full.json').read_text())
    assert fit['source_sha256'] == audit.sha(world.path / 'public_source.npz')
    assert fit['solver_sha256'] == audit.sha(HERE / 'solve_composition_source.py')
    assert fit['model_sha256'] == audit.sha(directory / 'model.pt')
    state = torch.load(directory / 'model.pt', weights_only=False)
    model = ConfidenceEncoder(17)
    assert list(model.state_dict()) == list(core.VisualEncoder(17).state_dict())
    model.load_state_dict(state['model'])
    assert core.digest(model) == fit['model_digest'] == saved['model_before'] == saved['model_after']
    parser = core.PixelParser.from_json(state['parser'])
    tables = model.bodies.argmax(-1).detach().numpy()
    # The existing symbolic reference contains independently recomputed truth.
    # Every structural result, including all necessity replacements, must match.
    for key in ('pi', 'semantic', 'tables', 'donor', 'necessity', 'usage', 'gates', 'pass_all'):
        assert saved[key] == reference[key], (wi, key)
    assert saved['pass_all'] and saved['frozen'] and saved['parse_errors'] == []
    states = image_checks = 0
    with np.load(directory / 'frozen_predictions.npz') as predictions:
        for kind, metadata, truths in (
            ('source', world.sources, world.source_values),
            ('target', world.targets, world.target_values),
        ):
            for ri, (meta, values) in enumerate(zip(metadata, truths)):
                idx = meta['public_id'] if kind == 'source' else meta['index']
                codes = predictions[f'{kind}_{idx}']
                assert np.array_equal(codes, values)
                assert np.array_equal(audit.execute(codes, meta['nodes'], saved['op_mapping'], tables), codes)
                states += codes.size
                if kind == 'source':
                    _, images, rows = world.source_images[ri]
                elif ri in world.sample_targets:
                    images, rows = world.sample_targets[ri]
                else:
                    continue
                with torch.no_grad():
                    layout, actual = core.infer_images(model, parser, images)
                positions = {n.span: j for j, n in enumerate(layout.nodes)}
                for j, node in enumerate(meta['nodes']):
                    assert np.array_equal(actual[:, positions[tuple(node['span'])]], codes[rows, j])
                image_checks += len(rows)
    with np.load(directory / 'donor_replay.npz') as replay:
        # Includes predicted parent/root, true parent/root, and case identity.
        assert np.array_equal(replay['triples'], world.oracle_replay)
        donor_cases = len(replay['triples'])
    assert core.digest(model) == fit['model_digest']
    return dict(world=wi, passed=True, model_digest=core.digest(model),
                states_checked=states, whole_images_reencoded=image_checks,
                donor_cases_checked=donor_cases,
                metrics=metrics(directory, world.path),
                artifact_hashes={n:audit.sha(directory/n) for n in (
                    'fit.json', 'model.pt', 'grading.json', 'frozen_predictions.npz', 'donor_replay.npz')})


def fixed_source_losses():
    rows = []
    for wi in range(3):
        world = ORIGINAL / f'world_{wi}'
        corpus = core.PublicCorpus(world / 'public_source.npz')
        for mode in ('baseline', 'long', 'free', 'bijective', 'exact'):
            for seed in ((17,) if mode == 'exact' else (17, 29, 43)):
                if mode == 'exact':
                    directory = OUT / 'exact' / f'world_{wi}'
                    state = torch.load(directory / 'model.pt', weights_only=False)
                    model = ConfidenceEncoder(17)
                else:
                    root = PARENT if mode == 'baseline' else OUT / mode
                    directory = root / f'world_{wi}' / f'reuse_seed{seed}'
                    state = torch.load(directory / 'final.pt', weights_only=False)
                    if (directory / 'rounding_repair_origin.json').exists():
                        model = StableConfidenceEncoder(seed)
                    else:
                        model = build(world, seed, 'long' if mode == 'baseline' else mode)
                model.load_state_dict(state['model'])
                before = core.digest(model)
                losses = []
                for episode in range(8):
                    raw = training_batches(corpus, np.random.default_rng(2026110410+episode), 'main', episode, Config())
                    loss, ordinary, reuse = core.objective(model, core.encode_batches(model, raw), 'reuse')
                    losses.append(dict(combined=float(loss.detach()), ordinary=float(ordinary.detach()), reuse=float(reuse.detach())))
                assert core.digest(model) == before
                if mode == 'exact':
                    prior = json.loads((directory / 'grading.json').read_text())['original_objective_on_noisy_source_episodes']
                    assert losses == prior
                rows.append(dict(world=wi, mode=mode, seed=seed, mean_loss=float(np.mean([r['combined'] for r in losses])), episodes=losses))
    result = dict(rows=rows, median_run_mean={m:float(np.median([r['mean_loss'] for r in rows if r['mode']==m])) for m in ('baseline','long','free','bijective','exact')},
                  scope='Eight identical noisy source episodes per model; original ordinary-plus-reuse computation including four inner updates. No checkpoint update.')
    write('fixed_source_losses.json', result)
    return result


def discrete_summary():
    data = json.loads((OUT/'discrete_moves.json').read_text())
    per_run=[];all_moves=[]
    for row in data['rows']:
        groups=collections.defaultdict(list)
        for ep in row['episodes']:
            all_moves.extend(ep['moves'])
            for m in ep['moves']:groups[m['prototype'],m['destination']].append(m)
        means=[dict(prototype=k[0],destination=k[1],delta=float(np.mean([m['exact_delta'] for m in ms])),
                    direction=float(np.mean([m['surrogate_direction'] for m in ms]))) for k,ms in groups.items()]
        useful=[m for m in means if m['delta'] < -1e-6]
        per_run.append(dict(world=row['world'],seed=row['seed'],moves=len(means),improving=len(useful),
                            wrong_sign=sum(m['direction']>0 for m in useful),improvements=useful))
    useful=[m for m in all_moves if m['exact_delta'] < -1e-6]
    result=dict(episode_moves=len(all_moves),episode_improving=len(useful),episode_wrong_sign=sum(m['surrogate_direction']>0 for m in useful),
                episode_improving_splits=sum(m['unused_destination'] for m in useful),run_averaged=per_run,
                scope=data['scope'])
    write('discrete_summary.json',result)
    return result


def finish():
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    summary=json.loads((OUT/'summary.json').read_text())
    assert summary['complete'] and summary['runs']==27 and len(summary['rows'])==27
    assert all(r['audit']['passed'] and r['audit']['actual_reuse_visual_update_observed'] for r in summary['rows'])
    manifest=json.loads((OUT/'manifest.json').read_text())
    for name,expected in manifest['files'].items():
        assert audit.sha(HERE/name)==audit.sha(OUT/'sources'/name)==expected
    assert audit.sha(OUT/'PROTOCOL.md')==manifest['protocol_sha256']
    for name in ('identifiability.json','solver_controls.json','preflight.json'):
        assert json.loads((OUT/name).read_text())['passed']
    exact=[exact_audit(w) for w in range(3)]
    write('exact_audit.json',dict(passed=True,rows=exact,note='Primary-agent replay using the existing independently written truth checker; no new independent-agent review.'))
    print('Exact fits verified against all symbolic reference outputs.',flush=True)
    losses=fixed_source_losses()
    discrete_summary()
    pairs={}
    for mode,reference in [('long','baseline'),('bijective','free')]:
        pairs[mode]={}
        for key in ('target_leaf_best_mapping','source_root','small_compound','donor_root'):
            delta=[]
            for r in summary['rows']:
                if r['mode']!=mode:continue
                b=r['baseline'] if reference=='baseline' else next(z['metrics'] for z in summary['rows'] if z['mode']==reference and (z['world'],z['seed'])==(r['world'],r['seed']))
                delta.append(dict(world=r['world'],seed=r['seed'],difference=r['metrics'][key]-b[key]))
            ds=[r['difference'] for r in delta]
            pairs[mode][key]=dict(rows=delta,mean=float(np.mean(ds)),median=float(np.median(ds)),improved=sum(x>1e-5 for x in ds),worsened=sum(x< -1e-5 for x in ds),tolerance=1e-5)
    write('paired_comparisons.json',pairs)
    repairs=[]
    for r in summary['rows']:
        directory=OUT/r['mode']/f"world_{r['world']}"/f"reuse_seed{r['seed']}"
        if not (directory/'rounding_repair_origin.json').exists():continue
        origin=json.loads((directory/'rounding_repair_origin.json').read_text())
        assert origin['original_resume_sha256']==audit.sha(directory/'pre_repair_resume.pt')
        records=[]
        for log in directory.glob('rounding_repairs_*.jsonl'):
            records.extend(json.loads(x) for x in log.read_text().splitlines())
        repairs.append(dict(world=r['world'],seed=r['seed'],resume_step=origin['step'],records=len(records),
                            repaired_rows=sum(x['rows'] for x in records),maximum_adjustment=max(x['maximum_adjustment'] for x in records)))
    history=json.loads((OUT/'progress.json').read_text())
    assert len(history['failures'])==len(repairs)==2
    files=['audit_composition_budget.py','audit_composition_postrun.py','summarize_remaining_diagnosis.py',
           'compare_composition_confidence.py','solve_composition_source.py','grade_composition_exact.py',
           'check_composition_identifiability.py','probe_composition_discrete_moves.py','finalize_remaining_diagnosis.py']
    for name in files:shutil.copy2(HERE/name,OUT/'sources'/name)
    write('diagnostic_source_hashes.json',{n:audit.sha(OUT/'sources'/n) for n in files})
    result=dict(complete=True,gradient_runs_verified=27,matched_structure_pairs=9,exact_source_fits_verified=3,
                historical_failed_attempts_preserved=2,repairs=repairs,
                original_scientific_sources_and_confidence_wrapper_unchanged=True,
                original_driver_exit_code=1,note='Two recorded roundoff assertion failures were resumed explicitly, completed, graded and audited. This completion record supersedes their pending status, not their historical logs.',
                median_source_objectives=losses['median_run_mean'],
                artifact_hashes={n:audit.sha(OUT/n) for n in ('summary.json','exact_audit.json','fixed_source_losses.json','discrete_summary.json','paired_comparisons.json','solver_controls.json','identifiability.json')})
    write('completion_verified.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':finish()
