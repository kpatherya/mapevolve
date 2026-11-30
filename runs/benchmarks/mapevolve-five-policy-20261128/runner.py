"""Extend the frozen benchmark to five named policies without modifying v1.

python -m scripts.run_expanded_benchmark --plan-only
python -m scripts.run_expanded_benchmark --execute

Existing answers are reused only after validating reference, input, model and
configuration identity. New calls are checkpointed; all results stay outside
training-ingestion directories. This is a historical extension, not a fresh
simultaneous latency trial.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import threading
import time
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
import numpy as np
from jev_router.actions import decide_action, decline_message
from jev_router.answer_check import AnswerChecker
from jev_router.classifier import typesafe_classifier
from jev_router.dataset import ROOT, routing_inputs
from jev_router.policy import RoutingPolicy
from jev_router.registry import ModelRegistry
from jev_router.schemas import QueryClassification
from jev_router.vlm import VLMExecutor, build_messages, default_chat_factory
from scripts import run_frozen_benchmark as shared
from scripts.verify_mapevolve_freeze import FREEZE, load_frozen
from scripts.grade_responses import parse_verdict

STRATEGIES = {'best':('Best — Jev Accuracy','accuracy'),
              'adaptive':('Adaptive — Jev Balanced','balanced'),
              'cheap':('Cheap — Jev Economy','economy'),
              'best_overall':('Best overall — GPT-5.1',None),
              'cheapest_overall':('Cheapest overall — Gemma 3 4B',None)}
DEFAULT_SOURCE=ROOT/'runs/benchmarks/mapevolve-v1-openrouter-20261115'
DEFAULT_RUN=ROOT/'runs/benchmarks/mapevolve-five-policy-20261128'
LOCK=threading.Lock()


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path): return shared.read(path)


def csvfile(path, rows):
    import csv
    if not rows:return
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def select_policies(policy, classification, action, n_images, protocol):
    decisions={};selected={}
    for key,(label,mode) in STRATEGIES.items():
        if mode:
            d=policy.route(classification,n_images,mode,protocol['budget_usd_per_query'],True,protocol['allowed_model_keys'])
            decisions[key]=d.to_dict()
            if action.action!='decline' and not d.selected_key:raise ValueError('No eligible model for '+key)
            selected[key]=None if action.action=='decline' else d.selected_key
        else:
            selected[key]=protocol['strongest_baseline'] if key=='best_overall' else protocol['cheapest_baseline']
    return selected,decisions


def response_dir(run, case_id, model_key):
    folder=run/'cases'/case_id/'answers'/(model_key or 'adaptive_decline')
    if (folder/'result.json').exists():return folder
    refs=read(run/'cases'/case_id/'reuse.json')
    if model_key in refs:return ROOT/refs[model_key]['directory']
    return folder


def validate_reuse(directory, case, classification, action, model, generation, expected_system):
    """Reject stale, differently prompted, failed or ungraded saved answers."""
    needed=['result.json','grade.json','check.json','model_config.json']
    if not all((directory/name).exists() for name in needed):return False
    result=read(directory/'result.json')
    if result['status']!='ok':return False
    config=read(directory/'model_config.json')
    if config['generation']!=generation or config['model']!=model:return False
    requests=sorted((directory/'vlm_sdk').glob('request_*.json'),key=lambda p:int(p.stem.split('_')[-1]))
    if not requests:return False
    expected=[m.model_dump(mode='json') for m in build_messages(expected_system,case.question,case.image_paths(),evidence=case.supplied_evidence,note=action.prompt_note)]
    if read(requests[-1])['request']!=expected:return False
    # Judge prompt is also validated, so modified references cannot reuse grades.
    judges=sorted((directory/'judge_sdk').glob('request_*.json'),key=lambda p:int(p.stem.split('_')[-1]))
    expected_judge=[HumanMessage(content=shared.judge_prompt(case,result['answer'])).model_dump(mode='json')]
    return bool(judges and read(judges[-1])['request']==expected_judge)


def prepare(run, source):
    cfg,_,cases,protocol=load_frozen()
    if source.resolve()==run.resolve():raise ValueError('Extension must be separate from source run')
    completed=read(source/'completion.json')
    if completed['status']!='complete':raise ValueError('Source benchmark is incomplete')
    registry=ModelRegistry.load(source/'effective_registry.json',routing=cfg)
    policy=RoutingPolicy(registry,cfg,use_quality_model=False)
    executor=VLMExecutor(registry,cfg['generation'])
    run.mkdir(parents=True,exist_ok=True)
    meta_path=run/'run.json'
    base={'source_run':str(source.relative_to(ROOT)),'source_lock_sha256':digest(source/'frozen_inputs/lock.json'),
          'protocol':{**protocol,'strategies':list(STRATEGIES),'strategy_labels':{k:v[0] for k,v in STRATEGIES.items()}},
          'strategy_modes':{k:v[1] for k,v in STRATEGIES.items()},'extension_date':'2026-11-28',
          'sample_design':'Historical extension: reuse November 15 answers and classifications; missing answers are newly collected. No new test-result fitting.',
          'judge_model':registry.get('OPENAI_FRONTIER_VISION')['model_id'],'max_new_known_cost_usd':5.0,
          'runner_sha256':digest(__file__)}
    if meta_path.exists():
        meta=read(meta_path)
        for key in base:
            if meta[key]!=base[key]:raise ValueError('Extension inputs changed: '+key)
    else:
        shared.save(meta_path,{**base,'started_at':shared.utc()})
        shutil.copytree(FREEZE,run/'frozen_inputs')
        shutil.copyfile(source/'effective_registry.json',run/'effective_registry.json')
        shutil.copyfile(__file__,run/'runner.py')
    plan=[];reuse_count=0;choices={k:Counter() for k in STRATEGIES}
    for case in cases:
        cp=run/'cases'/case.case_id;cp.mkdir(parents=True,exist_ok=True)
        original=source/'cases'/case.case_id
        for filename in ['classification.json']:
            if (cp/filename).exists() and digest(cp/filename)!=digest(original/filename):raise ValueError('Saved classification changed')
            if not (cp/filename).exists():shutil.copyfile(original/filename,cp/filename)
        cl=QueryClassification.from_dict(read(cp/'classification.json')['classification'])
        action=decide_action(cl,cfg,case.supplied_evidence)
        selected,decisions=select_policies(policy,cl,action,len(case.images),protocol)
        shared.save(cp/'strategies.json',selected)
        shared.save(cp/'routing.json',{'action':action.to_dict(),'routing':decisions['adaptive'],'policy_decisions':decisions})
        refs={}
        for key in dict.fromkeys(selected.values()):
            previous=original/'answers'/(key or 'adaptive_decline')
            if key and validate_reuse(previous,case,cl,action,registry.get(key),cfg['generation'],executor.system_for(cl.query_type.label)):
                names=['result.json','grade.json','check.json','model_config.json']
                refs[key]={'directory':str(previous.relative_to(ROOT)),'sha256':{n:digest(previous/n) for n in names}}
                reuse_count+=1
            else:plan.append({'case_id':case.case_id,'model_key':key})
        shared.save(cp/'reuse.json',refs)
        for k,key in selected.items():choices[k][key or 'decline']+=1
    shared.save(run/'plan.json',{'unique_reused_pairs':reuse_count,'new_case_model_pairs':len(plan),'new_calls':plan,
                                'policy_model_counts':{k:dict(v) for k,v in choices.items()},'expected_strategy_rows':len(cases)*len(STRATEGIES)})
    return cfg,registry,cases,protocol,plan


def observations(run,cases,protocol):
    rows=[];ledger=[];checked=set()
    for c in cases:
        cp=run/'cases'/c.case_id
        cl=read(cp/'classification.json')['classification']
        refs=read(cp/'reuse.json')
        for s,key in read(cp/'strategies.json').items():
            folder=response_dir(run,c.case_id,key)
            if not (folder/'result.json').exists():continue
            reused=key in refs and folder.resolve()==(ROOT/refs[key]['directory']).resolve()
            if reused:
                for name,expected in refs[key]['sha256'].items():
                    if digest(folder/name)!=expected:raise ValueError('Reused source answer changed: '+str(folder/name))
            r=read(folder/'result.json');g=read(folder/'grade.json') if (folder/'grade.json').exists() else {};ck=read(folder/'check.json') if (folder/'check.json').exists() else {}
            replies=sorted((folder/'vlm_sdk').glob('response_*.json'),key=lambda p:int(p.stem.split('_')[-1]))
            latency=read(replies[-1])['elapsed_seconds'] if replies else (0 if r['status']=='declined' else None)
            rows.append({'case_id':c.case_id,'strategy':s,'policy':STRATEGIES[s][0],'model_key':key,'query_type':c.query_type,'difficulty':c.difficulty,'track':c.tags[0],'location_id':c.location_id,
                         'prior_image_overlap':c.case_id in protocol['prior_image_overlap_case_ids'],'classification_source':cl['source'],'question':c.question,'answer':r.get('answer'),
                         'reference_answer':c.reference['answer'],'score':g.get('score'),'unsupported_claim':g.get('unsupported_claim'),'grade_reason':g.get('reason'),
                         'risk':ck.get('risk'),'model_confidence':(r.get('structured') or {}).get('confidence'),'status':r['status'],'cost_usd':r.get('cost_usd'),
                         'cost_source':r.get('cost_source'),'api_seconds':latency,'client_seconds_including_pacing':r.get('latency_seconds'),
                         'input_tokens':r.get('input_tokens'),'output_tokens':r.get('output_tokens'),'finish_reason':r.get('finish_reason'),
                         'reused_from_v1':reused,'artifact_directory':str(folder.relative_to(ROOT)),'error':r.get('error')})
            if (c.case_id,key) not in checked:
                checked.add((c.case_id,key));ledger.append({'case_id':c.case_id,'model_key':key,'reused':reused,
                                                        'answer_cost_usd':r.get('cost_usd'),'judge_cost_usd':g.get('cost_usd'),
                                                        'artifact_directory':str(folder.relative_to(ROOT))})
    return rows,ledger


def summarize(run,cases,protocol):
    rows,ledger=observations(run,cases,protocol)
    csvfile(run/'comparison.csv',rows)
    shared.save(run/'comparison.json',rows)
    shared.save(run/'cost_ledger.json',ledger)
    summary=[]
    for subset in ['all','overlap_not_detected','jev_only']:
        base=[r for r in rows if subset=='all' or (subset=='overlap_not_detected' and not r['prior_image_overlap']) or (subset=='jev_only' and r['classification_source']=='jev')]
        for dim in ['overall','query_type','difficulty','track','location_id']:
            for group in sorted({r.get(dim,'all') for r in base}):
                for strategy in STRATEGIES:
                    rr=[r for r in base if r['strategy']==strategy and r.get(dim,'all')==group]
                    if not rr:continue
                    gg=[r for r in rr if r['score'] is not None];ll=[r['api_seconds'] for r in rr if r['api_seconds'] is not None]
                    summary.append({'subset':subset,'dimension':dim,'group':group,'strategy':strategy,'policy':STRATEGIES[strategy][0],
                                    'n':len(rr),'n_graded':len(gg),'strict_accuracy':sum(r['score']==4 and r['status'] in ('ok','declined') for r in gg)/len(rr),
                                    'score_ge_3':sum(r['score']>=3 and r['status'] in ('ok','declined') for r in gg)/len(rr),
                                    'mean_score':sum(r['score'] for r in gg)/len(gg) if gg else None,
                                    'mean_cost_usd':sum(r['cost_usd'] or 0 for r in rr)/len(rr),
                                    'mean_api_seconds':float(np.mean(ll)) if ll else None,'median_api_seconds':float(np.median(ll)) if ll else None,
                                    'p95_api_seconds':float(np.percentile(ll,95)) if ll else None,
                                    'unsupported_claims':sum(bool(r['unsupported_claim']) for r in gg),'errors':sum(r['status']=='error' for r in rr),
                                    'truncations':sum(r['status']=='truncated' for r in rr),'model_choices':dict(Counter(r['model_key'] for r in rr))})
    csvfile(run/'summary.csv',summary);shared.save(run/'summary.json',summary)
    new=[r for r in ledger if not r['reused']];complete=len(rows)==len(cases)*5 and all(r['score'] is not None and r['status'] in ('ok','declined') for r in rows)
    status={'updated_at':shared.utc(),'strategy_rows':len(rows),'expected_strategy_rows':len(cases)*5,'graded_strategy_rows':sum(r['score'] is not None for r in rows),
            'complete':complete,'unique_reused_pairs':sum(r['reused'] for r in ledger),'new_unique_answer_pairs':len(new),
            'new_known_cost_usd':sum((r['answer_cost_usd'] or 0)+(r['judge_cost_usd'] or 0) for r in new),
            'all_sample_known_cost_usd':sum((r['answer_cost_usd'] or 0)+(r['judge_cost_usd'] or 0) for r in ledger),
            'note':'Historical sample reuse; TypeSafe dollar costs unreported. Comparisons are not new simultaneous latency trials.'}
    shared.save(run/'status.json',status)
    lines=['# Five-policy landmark and factual benchmark','',f'{status["graded_strategy_rows"]}/{len(cases)*5} strategy results graded. '+('Complete.' if complete else 'Partial run.'),'',
           'Best = Jev Accuracy; Adaptive = Jev Balanced; Cheap = Jev Economy; Best overall = fixed GPT-5.1; Cheapest overall = fixed Gemma 3 4B.','',
           'Frozen prior scores, references, prompts and classifications are unchanged. Best mode selects GPT-5.1 on all 100 cases, so it shares the Best Overall answers. Economy’s quality floor is a predicted normalized score, not a guarantee of measured accuracy.','',
           '**Historical extension:** matching November 15 answers and grades are reused; missing case/model pairs are newly collected. Date/provider variability limits latency comparisons. Draft references await human review, GPT-5.1 self-judges, and 34 test cases reuse earlier images.','']
    for typ in ['overall','landmark_identification','factual_retrieval']:
        lines += ['## '+typ.replace('_',' ').title(),'','| Policy | N | Strict 4/4 | Score ≥3 | Mean /4 | VLM $/query | Mean API s | Median API s | p95 API s |','| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for r in summary:
            if r['subset']=='all' and ((typ=='overall' and r['dimension']=='overall') or (r['dimension']=='query_type' and r['group']==typ)):
                fmt=lambda v,n: f'{v:.{n}f}' if v is not None else 'pending'
                lines.append(f'| {r["policy"]} | {r["n"]} | {r["strict_accuracy"]:.1%} | {r["score_ge_3"]:.1%} | {fmt(r["mean_score"],3)} | {r["mean_cost_usd"]:.6f} | {fmt(r["mean_api_seconds"],2)} | {fmt(r["median_api_seconds"],2)} | {fmt(r["p95_api_seconds"],2)} |')
        lines += ['']
    lines += [f'New known VLM + judge cost: ${status["new_known_cost_usd"]:.4f}; TypeSafe checking is additional/unreported. Strategy costs overlap through answer reuse; use cost_ledger.json for unique calls.','',
              'All SDK requests, responses, checks and grades for new calls are stored under cases/. reuse.json references original artifacts with hashes. No source benchmark files are overwritten and no test grades are used for training or score refitting.']
    (run/'REPORT.md').write_text('\n'.join(lines)+'\n')
    if complete:shared.save(run/'completion.json',{'status':'complete','strategy_results':len(rows),'completed_at':shared.utc(),'reference_review':'AI-drafted; human review pending'})
    return status


def execute_missing(run,cfg,registry,cases,protocol,plan,workers,max_cost):
    by_id={c.case_id:c for c in cases}
    def execute(item):
        case=by_id[item['case_id']];key=item['model_key'];cp=run/'cases'/case.case_id;folder=cp/'answers'/(key or 'adaptive_decline');folder.mkdir(parents=True,exist_ok=True)
        cl=QueryClassification.from_dict(read(cp/'classification.json')['classification']);action=read(cp/'routing.json')['action']
        with LOCK:
            costs=[read(p) for p in (run/'cases').glob('*/answers/*/result.json')]+[read(p) for p in (run/'cases').glob('*/answers/*/grade.json')]
            if sum(c.get('cost_usd') or 0 for c in costs)>=max_cost:raise RuntimeError('New known cost limit reached')
        if not (folder/'result.json').exists():
            if key is None:result={'key':None,'status':'declined','answer':decline_message(cl),'cost_usd':0,'latency_seconds':0}
            else:
                def factory(model,generation):
                    shared.save(folder/'model_config.json',{'model':model,'generation':generation})
                    return shared.Recorder(default_chat_factory(model,generation),folder/'vlm_sdk')
                result=VLMExecutor(registry,cfg['generation'],factory).run(key,case.question,case.image_paths(),task=cl.query_type.label,evidence=case.supplied_evidence,note=action.get('prompt_note')).to_dict()
            shared.save(folder/'result.json',result)
        result=read(folder/'result.json')
        if result['status'] not in ('ok','declined'):raise RuntimeError('Saved model failure: '+str(result.get('error')))
        if not (folder/'check.json').exists():
            checker=AnswerChecker(decision_model=shared.Recorder(typesafe_classifier(model=cfg['jev']['model'],timeout=cfg['jev']['timeout_seconds']),folder/'checker_sdk'))
            started=time.perf_counter();check=checker.check(result['answer'],case.question,case.image_paths(),cl,case.supplied_evidence).to_dict()
            shared.save(folder/'check.json',{**check,'wall_seconds':time.perf_counter()-started})
        if not (folder/'grade.json').exists():
            judge=shared.Recorder(default_chat_factory(registry.get('OPENAI_FRONTIER_VISION'),cfg['generation']),folder/'judge_sdk')
            reply=judge.invoke([HumanMessage(content=shared.judge_prompt(case,result['answer']))])
            verdict=shared.normalize_grade(parse_verdict(reply.content));usage=reply.usage_metadata or {};meta=reply.response_metadata or {};price=registry.get('OPENAI_FRONTIER_VISION')['pricing']
            estimate=(usage.get('input_tokens',0)*price['input_usd_per_mtok']+usage.get('output_tokens',0)*price['output_usd_per_mtok'])/1e6
            verdict.update(judge_model=registry.get('OPENAI_FRONTIER_VISION')['model_id'],usage=usage,cost_usd=meta.get('cost',estimate),cost_source='provider_reported' if meta.get('cost') is not None else 'estimated_from_registry_pricing')
            shared.save(folder/'grade.json',verdict)
        return case.case_id,key
    failures=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(execute,item):item for item in plan}
        for future in as_completed(futures):
            try:print('COMPLETE',*future.result(),flush=True)
            except Exception as exc:
                info={**futures[future],'type':type(exc).__name__,'error':str(exc),'timestamp':shared.utc()};failures.append(info)
                shared.save(run/'cases'/info['case_id']/'execution_error.json',info);print('FAILED',info['case_id'],info['type'],flush=True)
            with LOCK:summarize(run,cases,protocol)
    shared.save(run/'last_execution.json',{'finished_at':shared.utc(),'failures':failures})
    return failures


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE);parser.add_argument('--run',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--plan-only',action='store_true');parser.add_argument('--execute',action='store_true');parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();cfg,registry,cases,protocol,plan=prepare(args.run,args.source)
    print(shared.encode(read(args.run/'plan.json')),flush=True)
    if args.execute:
        load_dotenv(ROOT/'.env');shared.SECRETS.extend(os.environ.get(k,'') for k in ['OPENROUTER_API_KEY','TYPESAFE_API_KEY','OPENAI_API_KEY'])
        if not os.environ.get('OPENROUTER_API_KEY') or not os.environ.get('TYPESAFE_API_KEY'):raise RuntimeError('OpenRouter and TypeSafe keys are required')
        failures=execute_missing(args.run,cfg,registry,cases,protocol,plan,args.workers,5.0)
        print(shared.encode(summarize(args.run,cases,protocol)))
        if failures:raise SystemExit(1)
    else:print(shared.encode(summarize(args.run,cases,protocol)))


if __name__=='__main__':main()
