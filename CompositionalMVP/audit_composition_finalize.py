"""Finalize precise audit coverage and per-gate reporting after all fixed runs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finalize(root):
    root=Path(root).resolve();audit=json.loads((root/'postrun_audit.json').read_text())
    diagnostics=json.loads((root/'posthoc_source_diagnostics.json').read_text())
    summary=json.loads((root/'summary.json').read_text())
    assert audit['complete'] and audit['passed'] and audit['summary_verified'] and diagnostics['complete']
    coverage=[];breakdown={};total_bodies=0;total_leaf_inputs=0
    for record in audit['results']:
        run=Path(record['run']);world=run.parent
        source=json.loads((world/'private_source.json').read_text())
        target=json.loads((world/'private_targets.json').read_text())
        grading=json.loads((run/'grading.json').read_text())
        assert not grading['parse_errors'] and grading['op_calibration']['agreement']==1.
        body_count=0;leaf_count=0
        with np.load(run/'frozen_predictions.npz') as arrays:
            for prefix,metadata in (('source',source),('target',target)):
                for meta in metadata:
                    i=meta['public_id'] if prefix=='source' else meta['index']
                    codes=arrays[f'{prefix}_{i}'];leaves=sum(n['op'] is None for n in meta['nodes'])
                    assert codes.shape[1]==len(meta['nodes'])
                    leaf_count+=len(codes)*leaves
                    body_count+=len(codes)*(len(meta['nodes'])-leaves)
        assert body_count+leaf_count==record['native_states_recomputed']
        coverage.append(dict(world=record['world'],condition=record['condition'],seed=record['seed'],
            internal_body_transitions_replayed=body_count,archived_leaf_ids_used_as_inputs=leaf_count,
            whole_images_freshly_reencoded=record['whole_images_reencoded']))
        total_bodies+=body_count;total_leaf_inputs+=leaf_count
    for condition in ('reuse','ordinary','blocked'):
        rows=[r for r in audit['results'] if r['condition']==condition]
        gradings=[json.loads((Path(r['run'])/'grading.json').read_text()) for r in rows]
        bounds=lambda vals:dict(minimum=float(min(vals)),median=float(np.median(vals)),maximum=float(max(vals)))
        breakdown[condition]=dict(runs=len(rows),passing_runs=sum(r['scientific_pass_all'] for r in rows),
            gate_pass_counts={k:sum(g['gates'][k] for g in gradings) for k in gradings[0]['gates']},
            semantic_subgate_pass_counts={k:sum(g['semantic']['gates'][k] for g in gradings) for k in gradings[0]['semantic']['gates']},
            compound_accuracy_by_size={s:bounds([g['semantic']['scores'][f'{s}/compound']['accuracy'] for g in gradings]) for s in ('small','6','7','8')},
            root_compound_accuracy_by_size={s:bounds([g['semantic']['scores'][f'{s}/root_compound']['accuracy'] for g in gradings]) for s in ('6','7','8')},
            correct_body_rows_by_meaning={op:bounds([b['correct'] for g in gradings for b in g['tables']['bodies'] if b['meaning']==op]) for op in ('S','P')},
            donor_parent_accuracy=bounds([v['accuracy'] for g in gradings for v in g['donor']['parent'].values()]),
            donor_propagated_root_accuracy=bounds([v['accuracy'] for g in gradings for v in g['donor']['root'].values()]))
    audit.update(coverage_definition='Full native integer body transitions replayed from archived leaf IDs; archived leaf IDs are inputs, not fresh CNN re-encodings. The whole-image CNN sample is counted separately.',
        internal_body_transitions_replayed=total_bodies,archived_leaf_ids_used_as_inputs=total_leaf_inputs,
        coverage_by_run=coverage,gate_breakdown=breakdown,
        verified_summary_sha256=sha(root/'summary.json'),posthoc_source_diagnostics_sha256=sha(root/'posthoc_source_diagnostics.json'))
    pairs=diagnostics['paired']['blocked']['differences']
    assert len(pairs)==9 and all(p['matched_initial_config_source_rng'] for p in pairs)
    audit['actual_training_reuse_vs_blocked']=dict(pairs=9,
        all_visual_blocks_differ_pairs=sum(p['actual_training_all_visual_blocks_differ'] for p in pairs),
        per_pair=[{k:p[k] for k in ('world','seed','matched_initial_config_source_rng','actual_training_visual_parameter_difference_norms','actual_training_body_parameter_difference_norm')} for p in pairs])
    audit['pre_final_source_prototype_diagnostics']=dict(
        prototype_collision_runs=sum(d['pre_final_prototype_collision_runs'] for d in diagnostics['conditions'].values()),
        unchanged_hard_code_maps_in_final_phase=sum(d['pre_final_final_prototype_codes_equal_runs'] for d in diagnostics['conditions'].values()),
        target_evaluation_performed=False,checkpoint_selection_performed=False)
    scripts=('audit_composition_postrun.py','audit_composition_diagnostics.py','audit_composition_reference_replay.py',
             'audit_composition_finalize.py','plot_composition_collision.py')
    here=Path(__file__).resolve().parent;destination=root/'audit_sources';destination.mkdir(exist_ok=True)
    for name in scripts:
        if (here/name).exists() and (here/name).resolve()!=(destination/name).resolve():shutil.copy2(here/name,destination/name)
    audit['audit_sources']={p.name:sha(p) for p in destination.glob('*.py')}
    source_bundle=root/'sources'
    metadata_names=('ENCODER_COMPOSITION_PROPOSAL.md','ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.md',
        'ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json','ENCODER_COMPOSITION_IMPLEMENTATION_NOTES.md','runtime_environment.json')
    copied={}
    for name in metadata_names:
        if (root/name).exists():
            shutil.copy2(root/name,source_bundle/name);assert sha(root/name)==sha(source_bundle/name)
            copied[name]=sha(source_bundle/name)
    audit['source_bundle_metadata']=copied
    reproduction=['# Frozen source bundle','',
        'The campaign sources and their adjacent approved proposal, audit and implementation notes are copied without changing their bytes. Runtime environment metadata is included when available.','',
        'For a fresh reproduction, use the frozen generator and reference grader to prepare a new output directory, then run the frozen experiment driver against that new directory with the original four-worker setting.','',
        'To resume this existing campaign using the frozen driver, first copy the entire `sources` bundle to a separate directory, then invoke that copy with this campaign as `--root`. Directly invoking `sources/composition_experiment.py` against its own enclosing campaign causes the original driver to copy source files onto themselves; it does not guard that archive-only case. Do not start a second driver while a campaign is running.','',
        'Read-only replay needs no source copying: run `audit_sources/audit_composition_postrun.py` with the campaign directory argument, then `audit_composition_diagnostics.py`, then `audit_composition_finalize.py`. No training is performed by these audit scripts.']
    (root/'REPRODUCING_FROZEN_BUNDLE.md').write_text('\n'.join(reproduction)+'\n')
    audit['artifact_references']=[p.name for p in (root/'posthoc_source_diagnostics.json',root/'posthoc_source_diagnostics.md',root/'source_collision.png',root/'source_collision_figure.json') if p.exists()]
    (root/'postrun_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    lines=['# Independent postrun audit','',
        '**PASSED. All 27 completed runs match the approved implementation and their archived results.**','',
        f'Every deployed final checkpoint has 4,250 updates; the retained pre-final checkpoints have 4,000. Replayed {total_bodies:,} internal integer body transitions, using {total_leaf_inputs:,} archived leaf IDs as inputs. This checks the complete saved hierarchies; it does not mean their CNN features were recomputed.','',
        f'Separately re-encoded {audit["whole_images_reencoded"]:,} whole images (60 per run) through the frozen pixel parser, CNN and shared bodies, comparing every sampled node code with the archive. Independently replayed all {audit["donor_cases_replayed"]:,} donor cases, including parent and propagated-root predictions and independent oracle answers.','',
        'Source-only global code calibration and operator alignment, all semantic counters and gates, both complete operation tables, source-selected necessity/eligible classes, runtime detach/update records, source/data/code/checkpoint identities and frozen-model hashes agree. All nine paired initializations and final data RNG states agree across methods; the paired summary and objective-benefit decision were independently recomputed.','',
        '## Scientific gates','',
        '| Training | Passing runs | Semantic family | Both operation tables | Donor family | Necessity family | Root naming |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for c,b in breakdown.items():
        g=b['gate_pass_counts'];lines.append(f'| {c} | {b["passing_runs"]}/9 | {g["semantics"]}/9 | {g["tables"]}/9 | {g["donors"]}/9 | {g["necessity"]}/9 | {g["root_naming"]}/9 |')
    lines+=['','The machine-readable audit retains every semantic subgate, size-specific compound/root score, donor score range and operation-table score. A root-naming failure or insufficient robust-run frequency is not substituted for reviewing those scores. Replay success does not imply scientific success.','',
        '## Source information-loss diagnostics','',
        'The separate [posthoc source diagnostics](posthoc_source_diagnostics.md) use frozen source observations, exposed codes and local CNN logits only. The additional leaf-only permutation never replaces the primary single global mapping. Missing collision witnesses are allowed and are not audit failures.','']
    for c,d in diagnostics['conditions'].items():
        lines.append(f'- {c}: {d["certified_collision_runs"]}/9 runs have two existing source images with the same complete exposed code hierarchy but different public outcomes. Median distinct leaf states: {d["median_active_leaf_states"]:.0f}/7; source leaf-only recovery: {d["source_leaf_best_permutation_accuracy"]:.3f}; source root accuracy: {d["source_root_accuracy"]:.3f}.')
    lines+=['','When such a pair exists, no deterministic readout of that complete representation can answer both images correctly. This certifies information loss in the exposed hard states, not necessarily in the CNN’s unexposed continuous activations. It identifies a source-learning failure; it does not establish that the general objective is impossible or that additional optimization could never work.','',
        f'In {audit["actual_training_reuse_vs_blocked"]["all_visual_blocks_differ_pairs"]}/9 matched transfer-versus-blocked pairs, all six visual parameter blocks differ after the actual full training. Initial states, configuration, source identities and final data RNG states match. These parameter trajectories supplement the fresh-Adam gradient-path test; they do not establish compositional representations.','',
        'Initial/final surrogate softmax concentration and centered logit norms are recorded for seven unique unlabeled source patches per run. Strong concentration is consistent with small surrogate gradients, but no intervention established it as the sole cause of failure.','',
        f'The retained step-4,000 source-prototype check already has fewer than seven distinct hard IDs in {audit["pre_final_source_prototype_diagnostics"]["prototype_collision_runs"]}/27 runs. The prototype code map is unchanged during the final 250 updates in {audit["pre_final_source_prototype_diagnostics"]["unchanged_hard_code_maps_in_final_phase"]}/27. This source-only check does not evaluate pre-final targets or select a different checkpoint.','',
        '[Existing-source illustration](source_collision.png) · [Exact source-pair metadata](source_collision_figure.json) · [Full audit](postrun_audit.json) · [Independent scripts](audit_sources/)','',
        '## Audit provenance','',
        'The five accepted scientific source files and the implementation-acceptance JSON were not changed during the campaign. One independent checker comparison was corrected to normalize tuple/list serialization between PyTorch checkpoints and JSON manifests; that changed no model, prediction, gate or experiment source. All final comparisons passed.','',
        'The controlled visual grammar, local pixel parser and seven-state/two-body budget remain supplied assumptions. Audit acceptance is not evidence for arbitrary mechanism discovery or a general JEPA regularizer.']
    (root/'postrun_audit.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'passed':True,'internal_body_transitions_replayed':total_bodies,'archived_leaf_inputs':total_leaf_inputs,
        'whole_images_reencoded':audit['whole_images_reencoded'],'donor_cases_replayed':audit['donor_cases_replayed'],
        'scientific_passing_runs':{c:b['passing_runs'] for c,b in breakdown.items()}}))
    return audit


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('campaign',type=Path);args=parser.parse_args();finalize(args.campaign)
