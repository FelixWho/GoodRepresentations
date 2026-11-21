"""Verify source-only merge diagnosis and its entropy-bound controls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import composition_core as core
from diagnose_composition_merges import prototypes, weighted_information_bound


def main(campaign, output):
    frozen=json.loads((output/'frozen_diagnosis.json').read_text())
    replay=json.loads((output/'warmup_replay.json').read_text())
    assert frozen['complete'] and replay['complete']
    assert len(frozen['rows'])==27 and len(replay['rows'])==9
    assert {(r['world'],r['condition'],r['seed']) for r in frozen['rows']}=={
        (w,c,s) for w in range(3) for c in ('reuse','ordinary','blocked') for s in (17,29,43)}
    accepted=json.loads((campaign/'ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json').read_text())
    for name,digest in accepted['files'].items():
        assert hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==digest
    for wi in range(3):
        corpus=core.PublicCorpus(campaign/f'world_{wi}'/'public_source.npz')
        _,ids=prototypes(corpus)
        injective=weighted_information_bound(corpus,ids,np.arange(7))
        constant=weighted_information_bound(corpus,ids,np.zeros(7,dtype=np.int64))
        assert injective['ce_lower_bound']==0 and abs(injective['best_possible_balanced_accuracy']-1)<1e-6
        assert abs(constant['ce_lower_bound']-np.log(7))<1e-6
        assert abs(constant['best_possible_balanced_accuracy']-1/7)<1e-6
        for r in frozen['rows']:
            if r['world']!=wi:continue
            bound=weighted_information_bound(corpus,ids,np.array(r['source_prototype_codes']))
            assert bound==r['optimistic_information_bound']
            assert bound['ce_lower_bound']>0
            assert r['source_score']['ordinary_ce']>=bound['ce_lower_bound']-1e-6
            assert r['source_score']['balanced_accuracy']<=bound['best_possible_balanced_accuracy']+1e-6
            checkpoint=campaign/f'world_{wi}'/f"{r['condition']}_seed{r['seed']}"/'final.pt'
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==r['checkpoint_sha256']
            for episode in r['scale_interventions']:
                assert len(episode)==6
                for scale in episode:
                    assert scale['noisy_patch_code_agreement']==1.
                    for key in ('ordinary','reuse','combined','body_gradient_norm'):
                        assert scale[key]==episode[0][key]
    for world in frozen['worlds']:
        assert world['observed_distinguishability']['distinguished_pairs']==21
        assert world['oracle_capacity_source_score']['ordinary_ce']<.0001
        assert abs(world['oracle_capacity_source_score']['balanced_accuracy']-1)<1e-6
        assert all(e['combined']<.0001 for e in world['oracle_capacity_episode_losses'])
    assert {(r['world'],r['seed']) for r in replay['rows']}=={(w,s) for w in range(3) for s in (17,29,43)}
    for row in replay['rows']:
        assert row['exact_original_first_main_audit'] and row['exact_original_trace_points']==10
        assert len(set(row['warmup_codes']))<7
    selected=[r for r in frozen['rows'] if r['condition']=='reuse']
    ratios={}
    for scale in (1.,.5,.25,.1,2.,4.):
        values=[next(s for s in e if s['scale']==scale)['reuse_gradient_through_rescaling_norm']/e[0]['reuse_gradient_through_rescaling_norm']
                for r in selected for e in r['scale_interventions']]
        ratios[str(scale)]=dict(median=float(np.median(values)),minimum=min(values),maximum=max(values))
    summary=dict(passed=True,frozen_runs=27,exact_warmup_replays=9,
        original_warmup_trace_points_reproduced=sum(r['exact_original_trace_points'] for r in replay['rows']),
        original_first_main_gradient_audits_reproduced=9,
        original_accepted_source_hashes_unchanged=True,final_checkpoint_hashes_unchanged=27,
        scale_cases=27*8*6,
        noisy_source_leaf_observations=sum(e[0]['local_gradient_entries']//7 for r in frozen['rows'] for e in r['scale_interventions']),
        all_noisy_source_codes_match_unaugmented=True,
        candidate_source_ce_median=float(np.median([r['source_score']['ordinary_ce'] for r in selected])),
        candidate_information_ce_floor_median=float(np.median([r['optimistic_information_bound']['ce_lower_bound'] for r in selected])),
        candidate_optimistic_accuracy_cap_median=float(np.median([r['optimistic_information_bound']['best_possible_balanced_accuracy'] for r in selected])),
        candidate_scale_gradient_ratios=ratios,
        warmup_used_codes=[len(set(r['warmup_codes'])) for r in replay['rows']],
        warmup_final_codes_equal=sum(r['warmup_and_final_codes_equal'] for r in replay['rows']),
        warmup_confidence_median=float(np.median([r['snapshots'][-1]['median_peak'] for r in replay['rows']])),
        warmup_source_accuracy_median=float(np.median([r['warmup_source_score']['balanced_accuracy'] for r in replay['rows']])),
        diagnostic_source_sha256={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
            for name in ('diagnose_composition_merges.py','verify_composition_merge_diagnosis.py')})
    (output/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();main(args.campaign,args.output)
