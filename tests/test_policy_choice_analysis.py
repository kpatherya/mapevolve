from scripts.analyze_policy_choices import summarize, compare
from scripts.align_binary_benchmarks import read, RUN


def test_model_agreement_and_outcome_agreement_are_separate():
    def row(same,router,fixed):
        outcome=('both_correct' if router else 'both_wrong') if router==fixed else ('router_only_correct' if router else 'fixed_only_correct')
        return {'same_model':same,'same_binary_outcome':router==fixed,'router_correct':router,'fixed_correct':fixed,
                'router_model':'a','fixed_model':'a' if same else 'b','outcome':outcome}
    s=summarize([row(True,True,True),row(False,True,True),row(False,False,False),row(False,True,False),row(False,False,True)])
    assert s['different_model']==4 and s['same_model']==1
    assert s['different_model_same_outcome']==2
    assert s['router_only_correct']==s['fixed_only_correct']==1
    assert s['router_accuracy']==s['fixed_accuracy']==.6
    assert s['different_binary_outcome']==2


def test_recorded_model_choice_counts_and_paired_wins_reconcile():
    rows=compare(read(RUN/'per_case.json'))
    assert len(rows)==384
    best=summarize([r for r in rows if r['comparison']=='best_vs_best_overall'])
    assert best['n_cases']==192 and best['different_model']==28
    assert best['same_binary_outcome']==192
    assert best['different_model_both_correct']==28
    cheap=summarize([r for r in rows if r['comparison']=='cheap_vs_cheapest_overall'])
    assert cheap['different_model']==125
    assert cheap['router_only_correct']==24 and cheap['fixed_only_correct']==5
    assert cheap['router_correct']-cheap['fixed_correct']==19
    landmark=summarize([r for r in rows if r['comparison']=='cheap_vs_cheapest_overall' and r['query_type']=='landmark_identification'])
    assert landmark['different_model']==32
    assert landmark['same_binary_outcome']==50
    assert landmark['router_correct']==landmark['fixed_correct']==10
    assert all(not r['same_model'] or r['same_binary_outcome'] for r in rows)
