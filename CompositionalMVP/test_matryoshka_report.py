"""Fixed aggregate policy: paired comparisons cannot substitute for full gates."""
import pytest
from matryoshka_report import comparison, average_metric


def record(error,passed):
    rows={}
    for stratum in ('new_combinations','contexts','larger_count'):
        for kind in ('native','built'):
            for name in ('A','B','P','C'):
                base=f'{stratum}/consumed_interaction/{kind}/{name}'
                rows[base+'/numerator']={'values':[error]*8}
                rows[base+'/denominator']={'values':[1.]*8}
    return {'primary':{'family_records':rows,'composition_pass':passed,'coverage_complete':True}}


def test_paired_advantage_does_not_create_a_composition_pass():
    result=comparison([record(.8,False) for _ in range(5)],
                      [record(1.,False) for _ in range(5)])
    assert result['mean_control_minus_nested']==pytest.approx(.2)
    assert result['paired95']==pytest.approx([.2,.2])
    assert result['improvement_gate']
    assert result['nested_composition_passes']==0
    assert comparison([record(.8,True)], [record(1.,True)]) is None


def test_compound_summary_excludes_primitive_and_other_native_routes():
    result={'primary':{'metrics':{'contexts/native/A':{'mean':.2},
                                  'contexts/native/primitive_0':{'mean':.9},
                                  'contexts/consumed_interaction/native/A/numerator':{'mean':2.}}}}
    assert average_metric(result,'/native/')==pytest.approx(.2)
