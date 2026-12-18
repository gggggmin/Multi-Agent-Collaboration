"""One matched revision from an archived Spree state, with a strict opt-in live mode."""
from run_direction import method,OUT,load,save,DATA
from framework.rl.generation_controller import GenerationController
from framework.rag import DocumentParser
from experiments.run_spree_matched_revision import requirement_chunks
from pathlib import Path
import argparse,json,os

def controller():
    weights={'A':DATA/'ppo_replication_20261127/retrained_50k/fresh_manual_ppo_110.zip',
             'B':None,'C':OUT/'bc_ppo_310.zip'}[method.NAME]
    ctrl=GenerationController(model_path=weights,first_safe_stop=True,defects_first=method.NAME=='B')
    ctrl.env.max_iterations=4
    return ctrl

def prepare(row,module,ctrl):
    cases=row['cases']
    issues=row['audit_result']['issues']
    chunks=requirement_chunks(module)
    decision=ctrl.decide_state(row['generation_decision']['state'],audit_passed=row['audit_result']['passed'])
    targets={i.get('test_id') for i in issues}
    affected=[c for c in cases if c['test_id'] in targets]
    local=method.NAME in ('A','B') and bool(affected) and decision['action']!='revise_coverage'
    evidence={}
    if method.NAME=='B':
        engine=method.Retriever(DocumentParser().parse_all('experiments/requirements_spree'))
        evidence=engine.evidence(cases,issues)
    payload={'focus':decision['action'],'cases':affected if local else cases,'issues':issues,
             'requirements':[c['content'] for c in chunks],
             'recommended_evidence':{k:[d['func_name'] for d in v] for k,v in evidence.items()}}
    return decision,local,payload,chunks

def revise(row,module,ctrl,agents):
    decision,local,payload,chunks=prepare(row,module,ctrl)
    if decision['action']=='accept':
        return dict(decision=decision,cases=row['cases'],audit=row['audit_result'],rollback=False)
    prompt=('根据审计问题和修订方向修正给定的测试用例。保留原 test_id、module 和字段结构。'
            '引用原文需求标题。推荐证据仅供定位，须依据需求原文。只返回 JSON 数组。'
            +('仅返回所给问题用例的修订版。' if local else '输出完整用例集，补齐缺漏。')
            +json.dumps(payload,ensure_ascii=False))
    response=agents.creator.chat([{'role':'user','content':prompt}])
    proposed=json.loads(response[response.index('['):response.rindex(']')+1])
    if not isinstance(proposed,list) or not proposed or any(not isinstance(c,dict) or
        not all(c.get(k) for k in ('test_id','steps','expected')) or c.get('module')!=module for c in proposed):
        raise ValueError('invalid proposal')
    if len({c['test_id'] for c in proposed})!=len(proposed):
        raise ValueError('duplicate ids')
    if local:
        proposed=merge(row['cases'],proposed,row['audit_result']['issues'])
    audit=agents.auditor.audit(proposed,chunks)
    before=ctrl.decide(row['cases'],chunks,row['audit_result'],1,0)['state']
    after=ctrl.decide(proposed,chunks,audit,2,before['coverage'])
    rollback=bool(local and (any(after['state'][k]>before[k] for k in ('num_errors','num_hallucinations'))
                             or after['state']['coverage']<before['coverage']))
    return dict(decision=decision,proposed_decision=after,proposed_audit=audit,proposed_cases=proposed,
                cases=row['cases'] if rollback else proposed,audit=row['audit_result'] if rollback else audit,
                rollback=rollback)

def run(live=False):
    ctrl=controller()
    results=[]
    for t in load('spree_live_generation_20261123')['trials']:
        if t['arm']!='revision_ppo_0' or t['module'] not in ('search','cart'): continue
        row=t['history'][0];module=t['module']
        if any(r['module']==module for r in results):continue
        if live:
            from config import LLM_API_KEY
            if not LLM_API_KEY or os.getenv('LLM_MOCK')=='1':raise RuntimeError('strict provider required')
            from experiments.run_spree_matched_revision import live_coordinator
            agents=live_coordinator()
            agents.creator._agent=agents.auditor._agent=None
            result=revise(row,module,ctrl,agents)
        else:
            decision,local,payload,_=prepare(row,module,ctrl)
            result=dict(decision=decision,local=local,case_count=len(payload['cases']),
                        recommended_evidence=payload['recommended_evidence'])
        results.append({'module':module,**result})
    assert len(results)==2
    OUT.mkdir(exist_ok=True)
    save('live_revision' if live else 'revision_plan',results)
    print(method.NAME,[(r['module'],r['decision']['action']) for r in results])

if method.NAME in ('A','B'):
    from local_merge import merge
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live',action='store_true',help='Uses configured model, API charges may apply.')
    run(parser.parse_args().live)
