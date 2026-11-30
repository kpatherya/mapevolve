"""Check five-policy results, export diagnostics, and build the offline explorer."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
from dotenv import dotenv_values
from jev_router.dataset import ROOT
from scripts import run_frozen_benchmark as shared
from scripts.run_expanded_benchmark import DEFAULT_RUN, DEFAULT_SOURCE, STRATEGIES, read, response_dir, csvfile, observations, summarize
from scripts.verify_mapevolve_freeze import load_frozen


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def finalize(run=DEFAULT_RUN):
    _,_,cases,protocol=load_frozen()
    # This independently verifies that the original, published run was untouched.
    source=ROOT/read(run/'run.json')['source_run']
    original=read(source/'output_checksums.json')['sha256'];changed=[name for name,h in original.items() if not (source/name).is_file() or digest(source/name)!=h]
    if changed:raise ValueError('Original run changed: '+str(changed[:5]))
    status=summarize(run,cases,protocol)
    if not status['complete']:raise ValueError('Incomplete five-policy comparison')
    rows,ledger=observations(run,cases,protocol)
    counts=Counter(r['strategy'] for r in rows)
    if counts!={key:100 for key in STRATEGIES}:raise ValueError('Wrong policy coverage')
    mismatch=[];classification_rows=[];routing_rows=[];diagnostics=[];usage=[];seen=set();label_leaks=[]
    for c in cases:
        cp=run/'cases'/c.case_id;cl=read(cp/'classification.json');routes=read(cp/'routing.json')
        classification_rows.append({'case_id':c.case_id,**cl});routing_rows.append({'case_id':c.case_id,**routes})
        requests=[]
        for strategy,key in read(cp/'strategies.json').items():
            folder=response_dir(run,c.case_id,key)
            r=read(folder/'result.json');g=read(folder/'grade.json');ck=read(folder/'check.json')
            records=sorted((folder/'vlm_sdk').glob('request_*.json'),key=lambda p:int(p.stem.split('_')[-1]))
            if records:requests.append(hashlib.sha256(json.dumps(read(records[-1])['request'],sort_keys=True).encode()).hexdigest())
            diagnostics.append({'case_id':c.case_id,'strategy':strategy,'result':r,'grade':g,'check':ck,'classification':cl,'routing':routes,
                                'reference':c.reference,'supplied_evidence':c.supplied_evidence,'artifact_directory':str(folder.relative_to(ROOT))})
            if (c.case_id,key) in seen:continue
            seen.add((c.case_id,key))
            for stage,sub in [('vlm','vlm_sdk'),('checker','checker_sdk'),('judge','judge_sdk')]:
                for reply in (folder/sub).glob('response_*.json'):
                    record=read(reply);body=record['response'];meta=body.get('response_metadata') or {};tokens=body.get('usage_metadata') or body.get('usage') or {}
                    usage.append({'case_id':c.case_id,'model_key':key,'stage':stage,'artifact':str(reply.relative_to(ROOT)),'seconds':record['elapsed_seconds'],
                                  'input_tokens':tokens.get('input_tokens'),'output_tokens':tokens.get('output_tokens'),'total_tokens':tokens.get('total_tokens'),
                                  'reported_cost_usd':meta.get('cost'),'returned_model':meta.get('model_name') or body.get('model'),'request_id':meta.get('id') or body.get('request_id')})
        if len(set(requests))>1:mismatch.append(c.case_id)
        state=read(source/'cases'/c.case_id/'classifier_sdk/request_1.json')['request']['state']
        if any(k in state for k in ['reference','labels','difficulty','case_id','expected_action']):label_leaks.append(c.case_id)
    if mismatch or label_leaks:raise ValueError('Prompt/input validation failed')
    shared.save(run/'full_diagnostics.json',diagnostics)
    for name,data in [('classifications.jsonl',classification_rows),('routing.jsonl',routing_rows)]:
        (run/name).write_text(''.join(json.dumps(row)+'\n' for row in data))
    csvfile(run/'all_sdk_usage.csv',usage)
    stages={stage:{'calls':sum(u['stage']==stage for u in usage),'input_tokens':sum(u['input_tokens'] or 0 for u in usage if u['stage']==stage),
                   'output_tokens':sum(u['output_tokens'] or 0 for u in usage if u['stage']==stage)} for stage in ['vlm','checker','judge']}
    stages['classifier']={'calls':100,'input_tokens':sum((r['classification'].get('usage') or {}).get('input_tokens',0) for r in classification_rows),
                           'output_tokens':sum((r['classification'].get('usage') or {}).get('output_tokens',0) for r in classification_rows)}
    verification={'status':'passed','strategy_rows':len(rows),'all_100_cases_complete':True,'all_500_strategy_rows_present':True,'all_strategy_rows_graded':True,
                  'original_run_unchanged':True,'original_files_verified':len(original),'classification_sources':dict(Counter(r['classification']['source'] for r in classification_rows)),
                  'check_sources':dict(Counter(d['check']['source'] for d in diagnostics)),'answer_statuses_by_strategy':{key:dict(Counter(r['status'] for r in rows if r['strategy']==key)) for key in STRATEGIES},
                  'identical_policy_inputs_verified_for_cases':100,'input_mismatch_cases':mismatch,'forbidden_label_fields_in_classifier_states':label_leaks,
                  'best_matches_best_overall':all(read(run/'cases'/c.case_id/'strategies.json')['best']==read(run/'cases'/c.case_id/'strategies.json')['best_overall'] for c in cases),
                  'unique_reused_pairs':status['unique_reused_pairs'],'new_unique_pairs':status['new_unique_answer_pairs'],'sdk_usage_by_stage':stages}
    shared.save(run/'verification.json',verification)
    shutil.copyfile(__file__,run/'finalize_runner.py')
    from scripts.build_expanded_dashboard import build
    build(run)
    (run/'README.md').write_text('# Five-policy comparison\n\nSee REPORT.md for all five policies and per-task mean, median and p95 API latencies.\n\nThis extension preserves the original run and references its unchanged raw artifacts through per-case reuse.json files. New raw SDK requests/replies, grades and checks are saved locally. All references remain AI-drafted and unreviewed.\n\nThe standalone explorer is reports/mapevolve-five-policy-results.html in the repository.\n')
    secrets=[v.encode() for k,v in dotenv_values(ROOT/'.env').items() if k.endswith('API_KEY') and v]
    files=[p for p in run.rglob('*') if p.is_file() and p.name!='output_checksums.json']
    html=ROOT/'reports/mapevolve-five-policy-results.html'
    if any(key in p.read_bytes() for p in files+[html] for key in secrets):raise ValueError('API key in artifacts')
    shared.save(run/'output_checksums.json',{'sha256':{str(p.relative_to(run)):digest(p) for p in files},'credential_scan':'passed'})
    archive=run.parent/'mapevolve-five-policy-20261128.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(run.rglob('*')):
            if p.is_file():z.write(p,str(Path('expanded_benchmark')/p.relative_to(run)))
        z.write(html,'mapevolve-five-policy-results.html')
        z.writestr('README.txt','Five-policy extension: the HTML includes all cases and answers and opens offline. expanded_benchmark/reuse.json files refer to original November 15 raw API artifacts in the repository; the extension package includes all NEW raw calls but does not duplicate those original files.\n')
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(json.dumps(verification,indent=2));print('Extension archive:',archive,round(archive.stat().st_size/2**20,1),'MiB')


if __name__=='__main__':finalize()
