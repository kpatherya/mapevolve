import copy
from pathlib import Path
from types import SimpleNamespace
from scripts.run_expanded_benchmark import STRATEGIES, select_policies, validate_reuse, DEFAULT_SOURCE
from scripts.verify_mapevolve_freeze import load_frozen
from scripts.run_frozen_benchmark import read
from jev_router.actions import decide_action
from jev_router.schemas import QueryClassification
from jev_router.registry import ModelRegistry
from jev_router.vlm import VLMExecutor


def test_three_adaptive_modes_and_two_fixed_baselines():
    class FakePolicy:
        def __init__(self):self.modes=[]
        def route(self,c,n,mode,budget,listed,allowed):
            self.modes.append(mode)
            return SimpleNamespace(selected_key=mode,to_dict=lambda:{'mode':mode})
    p=FakePolicy();protocol={'budget_usd_per_query':.05,'allowed_model_keys':['x'],'strongest_baseline':'gpt','cheapest_baseline':'gemma'}
    selected,decisions=select_policies(p,None,SimpleNamespace(action='answer'),1,protocol)
    assert selected=={'best':'accuracy','adaptive':'balanced','cheap':'economy','best_overall':'gpt','cheapest_overall':'gemma'}
    assert p.modes==['accuracy','balanced','economy']


def test_decline_does_not_suppress_fixed_baselines():
    class FakePolicy:
        def route(self,*a):return SimpleNamespace(selected_key='x',to_dict=lambda:{})
    selected,_=select_policies(FakePolicy(),None,SimpleNamespace(action='decline'),1,{'budget_usd_per_query':.05,'allowed_model_keys':['x'],'strongest_baseline':'gpt','cheapest_baseline':'gemma'})
    assert all(selected[s] is None for s in ['best','adaptive','cheap'])
    assert selected['best_overall']=='gpt' and selected['cheapest_overall']=='gemma'


def test_reuse_requires_identical_inputs_settings_and_references():
    cfg,_,cases,_=load_frozen();case=cases[0]
    cp=DEFAULT_SOURCE/'cases'/case.case_id
    cl=QueryClassification.from_dict(read(cp/'classification.json')['classification'])
    action=decide_action(cl,cfg,case.supplied_evidence)
    registry=ModelRegistry.load(DEFAULT_SOURCE/'effective_registry.json',routing=cfg)
    executor=VLMExecutor(registry,cfg['generation']);model=registry.get('GEMMA3_4B');folder=cp/'answers/GEMMA3_4B'
    args=(cl,action,model,cfg['generation'],executor.system_for(cl.query_type.label))
    assert validate_reuse(folder,case,*args)
    changed=copy.deepcopy(case);changed.question+=' Modified question.'
    assert not validate_reuse(folder,changed,*args)
    changed=copy.deepcopy(case);changed.reference['answer']='Different reference'
    assert not validate_reuse(folder,changed,*args)
    gen={**cfg['generation'],'temperature':1}
    assert not validate_reuse(folder,case,cl,action,model,gen,args[-1])
