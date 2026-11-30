"""Task-level binary semantics and compatibility of the combined exports."""
import json
import pytest
from scripts.align_binary_benchmarks import parse_form, score_form, summarize, read, RUN, SOURCE, POLICIES, jobs, digest


def case(answerable=True):
    return {'answerable':answerable,'reference':{'required_points':['identity','year']}}


def test_requested_facts_are_all_or_nothing_and_failures_never_earn_abstention_credit():
    form={'answered':True,'point_matches':[True,False],'contradicts_requested_fact':False}
    assert score_form(case(),form)['correct'] is False
    form['point_matches']=[True,True]
    assert score_form(case(),form)['correct'] is True
    form['contradicts_requested_fact']=True
    assert score_form(case(),form)['correct'] is False
    refusal={'answered':False,'point_matches':[],'contradicts_requested_fact':False}
    assert score_form(case(False),refusal)['correct'] is True
    assert score_form(case(),refusal)['correct'] is False
    assert score_form(case(False),None,'error')['correct'] is False
    assert score_form(case(False),None,'ok')['correct'] is False
    assert score_form(case(False),None,'declined')['correct'] is True
    assert score_form(case(),None,'declined')['correct'] is False
    assert score_form(case(False),{'answered':True,'point_matches':[],'contradicts_requested_fact':False})['correct'] is False


def test_adjudicator_schema_rejects_strings_missing_points_and_fractional_grades():
    valid={'answered':True,'point_matches':[True,True],'contradicts_requested_fact':False,'reason':'Both requested facts match.'}
    assert parse_form(json.dumps(valid),case())==valid
    for patch in [{'answered':'false'},{'point_matches':[True]},{'point_matches':[1,0]},{'contradicts_requested_fact':0},{'reason':''}]:
        with pytest.raises(ValueError):parse_form(json.dumps({**valid,**patch}),case())
    assert parse_form(json.dumps({**valid,'answered':False,'point_matches':[]}),case(False))['answered'] is False


def test_answerable_coverage_and_correct_abstention_have_separate_denominators():
    base={'model':'m','cost_usd':.001,'latency_s':2.,'cost_estimated':False}
    rows=[{**base,'expected_behavior':'answer','answered':True,'correct':True,'status':'answered'},
          {**base,'expected_behavior':'answer','answered':False,'correct':False,'status':'abstained'},
          {**base,'expected_behavior':'abstain','answered':False,'correct':True,'status':'abstained'}]
    s=summarize(rows)
    assert s['accuracy']==.6667
    assert s['coverage']==.5
    assert s['selective_accuracy']==1
    assert s['abstain_correct_rate']==1
    assert s['over_refusal_rate']==.5
    assert s['n_correct']==2 and s['n']==3


def test_saved_alignment_preserves_sources_and_excludes_examples():
    rows=read(RUN/'per_case.json');meta=read(RUN/'protocol.json');summaries=read(RUN/'summary.json')
    assert len(rows)==960
    assert len({r['case_id'] for r in rows})==192
    assert all(r['in_metrics'] and type(r['correct']) is bool for r in rows)
    assert {r['policy'] for r in rows}==set(POLICIES.values())
    assert digest(SOURCE/'comparison.json')==meta['source_comparison_sha256']
    assert len(read(RUN/'excluded_examples.json'))==25
    for s in summaries:
        if s['query_type']=='overall_micro':
            rs=[r for r in rows if r['policy']==s['policy'] and (s['split']=='all' or r['split']==s['split'])]
            assert s['n']==len(rs)
            assert s['n_correct']==sum(r['correct'] for r in rs)
            assert s['accuracy']==round(sum(r['correct'] for r in rs)/len(rs),4)
    js=jobs()
    assert len(js)==310
    for j in js:
        assert 'old_rubric_score' not in j['prompt']
        assert read(j['folder']/'verdict.json')['cache_key']==j['cache_key']
        assert digest(j['source_folder']/'result.json')==meta['answers'][f"{j['case']['case_id']}/{j['model_key']}"]
