from types import SimpleNamespace
import json
import numpy as np
from run_direction import method,load,schedule
from variant_pipeline import controller,prepare,revise

def test_observation_has_no_future_labels():
    seen=[]
    class Spy:
        def __init__(self,tasks,vectors,seed):
            assert all(set(t)=={'diagnosis','source'} for t in tasks)
        def choose(self,pending):return pending[0]
        def observe(self,i,y):seen.append((i,y))
    data=load('spree_live_repair_20261123')['matrix']
    assert not schedule(data,0,2,Spy)['calls']
    res=schedule(data,6,2,Spy)
    assert len(seen)==6 and res['count']==len(res['local'])+sum(y for _,y in seen)
    assert any(not y for _,y in seen)

def test_matched_revision_and_gate():
    ctrl=controller()
    row=load('spree_live_generation_20261123')['trials'][0]['history'][0]
    action,local,payload,chunks=prepare(row,'search',ctrl)
    assert action['action']!='accept' and chunks
    if method.NAME=='B':assert payload['recommended_evidence']
    def answer(messages):return json.dumps(payload['cases'])
    def audit(cases,chunks):
        return {'passed':False,'issues':[{'severity':'error'}]*100}
    agents=SimpleNamespace(creator=SimpleNamespace(chat=answer),auditor=SimpleNamespace(audit=audit))
    outcome=revise(row,'search',ctrl,agents)
    assert not outcome['proposed_decision']['gate_allows_accept']
    assert outcome['rollback']==local

def test_feedback_budget():
    data=load('spree_live_repair_20261123')['matrix']
    r=schedule(data,12,1)
    calls=[i for i,_ in r['calls']]
    assert len(calls)==len(set(calls))==12
    assert not set(calls).intersection(r['local'])
    assert r==schedule(data,12,1)

def test_local_invariants():
    if method.NAME=='C':return
    from local_merge import merge
    a={'module':'x','test_id':'a','steps':['open'],'expected':'ok','requirement_refs':['x']}
    b=dict(a,test_id='b')
    p=dict(a,expected='better')
    issues=[{'test_id':'a'}]
    assert merge([a,b],[p,dict(b,expected='bad')],issues)==[p,b]
    assert merge([a,b],[p,p],issues)==[a,b]
    assert merge([a,b],[p],issues,lambda _:False)==[a,b]
    assert merge([a,b],[dict(p,requirement_refs=['y'])],issues)==[a,b]
