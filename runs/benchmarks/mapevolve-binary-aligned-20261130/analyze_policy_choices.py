"""Compare routed and fixed policies on identical saved cases, without API calls."""
from collections import Counter
from pathlib import Path
import json
from statistics import mean

from scripts.align_binary_benchmarks import RUN, ROOT, TYPES, read, digest, save, write_csv

DESTINATION = ROOT/'reports/policy-model-comparison'
COMPARISONS = {
    'best_vs_best_overall': ('jev_accuracy', 'best_single'),
    'cheap_vs_cheapest_overall': ('jev_economy', 'cheap_only'),
}


def compare(rows):
    cases={}
    for row in rows:
        key=row['case_id'];policies=cases.setdefault(key,{})
        if row['policy'] in policies:raise ValueError('Duplicate policy/case')
        policies[row['policy']]=row
    result=[]
    for comparison,(router,fixed) in COMPARISONS.items():
        for cid,policies in sorted(cases.items()):
            a,b=policies[router],policies[fixed]
            if (a['query_type'],a['split'])!=(b['query_type'],b['split']):raise ValueError('Unpaired cases')
            outcome=('both_correct' if a['correct'] else 'both_wrong') if a['correct']==b['correct'] else ('router_only_correct' if a['correct'] else 'fixed_only_correct')
            result.append({'comparison':comparison,'case_id':cid,'query_type':a['query_type'],'split':a['split'],
                           'router_policy':router,'fixed_policy':fixed,'router_model':a['model'],'fixed_model':b['model'],
                           'same_model':a['model']==b['model'],'same_binary_outcome':a['correct']==b['correct'],
                           'outcome':outcome,'router_correct':a['correct'],'fixed_correct':b['correct'],
                           'same_answer_text':a['answer'].strip()==b['answer'].strip(),
                           'router_old_rubric':a.get('old_rubric_score'),'fixed_old_rubric':b.get('old_rubric_score'),
                           'router_vlm_cost_usd':a['cost_usd'],'fixed_vlm_cost_usd':b['cost_usd'],
                           'question':a['question'],'reference':a['reference'],
                           'router_answer':a['answer'],'fixed_answer':b['answer'],
                           'router_form':a['form'],'fixed_form':b['form']})
    return result


def summarize(rows):
    different=[r for r in rows if not r['same_model']]
    counts=Counter(r['outcome'] for r in rows);diff_counts=Counter(r['outcome'] for r in different)
    transitions=Counter((r['router_model'],r['fixed_model']) for r in different)
    n=len(rows)
    return {'n_cases':n,'same_model':n-len(different),'different_model':len(different),
            'different_model_rate':len(different)/n if n else None,
            'same_binary_outcome':sum(r['same_binary_outcome'] for r in rows),
            'different_binary_outcome':sum(not r['same_binary_outcome'] for r in rows),
            'router_correct':sum(r['router_correct'] for r in rows),'fixed_correct':sum(r['fixed_correct'] for r in rows),
            'router_accuracy':mean(r['router_correct'] for r in rows) if rows else None,
            'fixed_accuracy':mean(r['fixed_correct'] for r in rows) if rows else None,
            'router_only_correct':counts['router_only_correct'],'fixed_only_correct':counts['fixed_only_correct'],
            'both_correct':counts['both_correct'],'both_wrong':counts['both_wrong'],
            'different_model_same_outcome':sum(r['same_binary_outcome'] for r in different),
            'different_model_both_correct':diff_counts['both_correct'],'different_model_both_wrong':diff_counts['both_wrong'],
            'same_model_different_outcome':sum(r['same_model'] and not r['same_binary_outcome'] for r in rows),
            'model_transitions':[{'router_model':a,'fixed_model':b,'n':n} for (a,b),n in sorted(transitions.items())]}


def main():
    DESTINATION.mkdir(parents=True,exist_ok=True)
    source=RUN/'per_case.json';rows=compare(read(source));summaries=[]
    for comparison in COMPARISONS:
        for split in ['all','dev','heldout']:
            for qt in ['all',*TYPES]:
                subset=[r for r in rows if r['comparison']==comparison and (split=='all' or r['split']==split) and (qt=='all' or r['query_type']==qt)]
                summaries.append({'comparison':comparison,'split':split,'query_type':qt,**summarize(subset)})
    write_csv(DESTINATION/'per_case.csv',rows);save(DESTINATION/'per_case.json',rows)
    write_csv(DESTINATION/'summary.csv',summaries);save(DESTINATION/'summary.json',summaries)
    write_csv(DESTINATION/'different_models.csv',[r for r in rows if not r['same_model']])
    ids={'best_vs_best_overall':['CV-P01','TC-U01'],
         'cheap_vs_cheapest_overall':['MEI-LI-029','MEI-LI-001','MEI-FR-042','CV-X06','TC-U20']}
    save(DESTINATION/'examples.json',[r for r in rows if r['case_id'] in ids[r['comparison']]])
    save(DESTINATION/'provenance.json',{'source':str(source.relative_to(ROOT)),'source_sha256':digest(source),
         'scoring':'Existing binary task scores unchanged. Model comparison uses the final model recorded for each policy.',
         'design':'Same case/model answers are cached and reused across policies. Equal final-model outcomes are therefore not independent replications.',
         'comparisons':COMPARISONS,'new_api_calls':0,'excluded_pair_examples':5})
    print(json.dumps([s for s in summaries if s['split']=='all' and s['query_type']=='all'],indent=2))


if __name__=='__main__':main()
