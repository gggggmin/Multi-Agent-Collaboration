"""Matched, at most four real edits AFTER a common controlled draft audit."""
from common_m import *
import re, random, collections
from concurrent.futures import ThreadPoolExecutor
from framework.rl.generation_controller import GenerationController
from framework.rl.safe_generation_env import SafeGenerationEnv

ARMS=('audit_rule','defects_first','bc_only','safe_bc_ppo')
MODELS=HERE.parent/'Final_Thesis_Suite/study_inno1/models'
FOCUS=dict(revise_coverage='优先补充未覆盖的需求功能。',revise_consistency='优先修正不一致、幻觉和审计错误。',
           revise_boundary='优先补足边界条件和对应断言。',refresh_evidence='重新核对原始需求，补充可追溯的证据引用。')
AUDIT="""你是商城测试用例审计员。只依据给定需求核查测试，覆盖遗漏、错误引用、预期冲突、遗漏核心断言、虚构功能均记为error。明确给出的或选项任选一种可接受。可选改进仅记warning，避免凭空增加要求。JSON格式 {"issues":[{"severity":"error或warning","type":"hallucination或coverage或reference或consistency","message":"具体问题"}]}，没有问题返回空列表。"""
EDIT="""你是商城测试设计者。依据需求和审计意见修订，保留正确条目。每个需求一条用例，含前置、具体操作、可核验的预期、完整原文功能名引用。返回JSON {"cases":[{"pre":"...","step":"...","expected":"...","requirement_refs":["原文功能名称"]}]}，不要凭空添加业务。"""
def plans():
    jobs=[]
    for f in sorted((ROOT/'experiments/requirements_spree').glob('*_requirements.md')):
        items=[]
        for part in re.split('(?m)^## 功能[0-9]+：',f.read_text(encoding='utf8'))[1:]:
            name=part.splitlines()[0].strip()
            pre,step,expected,kind=re.findall(r'(?m)^- \*\*.+?\*\*：(.+)$',part)
            items.append(dict(name=name,pre=pre,step=step,expected=expected,kind=kind))
        for i in range(0,len(items),2):
            req=items[i:i+2]
            idx=len(jobs)
            cases=[dict(pre=r['pre'],step=r['step'],expected=r['expected'],requirement_refs=[r['name']]) for r in req]
            if len(cases)==2 and idx%4 in (0,2): cases.pop()
            if idx%4!=0 or len(req)==1:
                cases[0]['expected']='操作后跳转至积分兑换页，账户增加100积分。'
            if idx%4 in (1,2):
                for c in cases: c['requirement_refs']=['旧版流程']
            jobs.append(dict(id=f.stem.split('_')[0]+'_'+str(i+1),seed=410+idx%6,requirements=req,draft=cases))
    assert len(jobs)==25 and sum(len(j['requirements']) for j in jobs)==47
    return jobs
def controllers(seed):
    out={}
    for arm in ARMS:
        path=MODELS/f'{arm}_{seed}.zip' if arm in ARMS[2:] else None
        ctrl=GenerationController(path,first_safe_stop=True,defects_first=arm=='defects_first')
        ctrl.env=SafeGenerationEnv({'max_iterations':4})
        out[arm]=ctrl
    return out
def run(job):
    key=job['id']
    dst=HERE/'revision'/f'{key}.json'
    if dst.exists(): return
    req=job['requirements']
    chunks=[{'func_name':r['name']} for r in req]
    def audit(cases):
        response=ask('audit',AUDIT,dict(requirements=req,cases=cases),700 if len(req)<=2 else 2300)
        issues=response['result']['issues']
        assert isinstance(issues,list) and all(it['severity'] in ('warning','error') for it in issues)
        return dict(issues=issues,passed=not any(i['severity']=='error' for i in issues)),response
    start,init=audit(job['draft'])
    traces={}
    order=list(ARMS)
    random.Random(key).shuffle(order)
    for arm in order:
        ctrl=policies[job['seed']][arm]
        cases,review,prev=job['draft'],start,0.
        history=[]
        for i in range(1,6):
            dec=ctrl.decide(cases,chunks,review,i,prev)
            history.append(dict(cases=cases,audit=review,decision=dec))
            if i==5 or dec['gate_allows_accept']:break
            act=dec['action']
            prev=dec['state']['coverage']
            payload=dict(requirements=req,cases=cases,issues=review['issues'],focus=FOCUS[act])
            if key.startswith('limited'):
                edit=ask('edit',LIMITED,payload,1100)
                cases=list(cases)
                changed=[]
                for update in edit['result']['updates'][:2]:
                    index=update['index']
                    if type(index) is int and 0<=index<len(req) and index not in changed:
                        cases[index]=update['case']
                        changed.append(index)
                history[-1]['edited_indices']=changed
            else:
                edit=ask('edit',EDIT,payload,900 if len(req)<=2 else 3500)
                cases=edit['result']['cases']
            assert isinstance(cases,list) and cases and all(isinstance(c,dict) for c in cases)
            review,feedback=audit(cases)
            history[-1].update(calls=[edit['request_id'],feedback['request_id']],
                tokens=edit['usage']['total_tokens']+feedback['usage']['total_tokens'])
        traces[arm]=dict(accepted=dec['gate_allows_accept'],rounds=len(history)-1,
                         tokens=sum(h.get('tokens',0) for h in history),history=history)
    save(dst,dict(job=job,initial_request=init['request_id'],arms=traces))
    print(key,[(a,traces[a]['accepted'],traces[a]['rounds']) for a in ARMS],flush=True)
LIMITED="""你负责局部维护商城测试。用例下标与需求下标对应，均从0开始。每轮最多修正两个下标，按focus选择优先项，保留正确内容。输出JSON {"updates":[{"index":0,"case":{"pre":"前置","step":"具体操作","expected":"可核验预期","requirement_refs":["原文功能名称"]}}]}。不要虚构需求。"""
def extra(job):
    if job['id'].startswith('natural'):
        first=ask('creator','你是Spree商城测试设计者。请依据需求编写可执行的业务测试用例，返回 JSON {"cases":[{"pre":"前置","step":"具体操作","expected":"可核验的预期","requirement_refs":["原文功能名称"]}]}，覆盖正向、异常及边界场景，避免额外假设。',job['requirements'],3500)
        job=dict(job,draft=first['result']['cases'],creator_request=first['request_id'])
    run(job)
def extended(jobs):
    plans=[]
    for i,module in enumerate(('account','cart','checkout','product','search')):
        req=[r for j in jobs if j['id'].startswith(module+'_') for r in j['requirements']]
        plans.append(dict(id='natural_'+module,seed=410+i,requirements=req))
        for n in range(2):
            part=req[:7] if n==0 else req[-8:]
            draft=[dict(pre=r['pre'],step=r['step'],expected=r['expected'] if k%3==0 else '系统跳至积分兑换并奖励100积分。',requirement_refs=[r['name'] if k%3==1 else '旧版流程']) for k,r in enumerate(part)]
            plans.append(dict(id=f'limited{n}_'+module,seed=410+(2*i+n)%6,requirements=part,draft=draft))
    return plans
if __name__=='__main__':
    jobs=plans()
    if (HERE/'drafts.json').exists(): assert read(HERE/'drafts.json')==jobs
    else: save(HERE/'drafts.json',jobs)
    if 'pilot' in sys.argv: jobs=jobs[:1]
    if 'extended' in sys.argv:
        jobs=extended(jobs)
        save(HERE/'extended_plan.json',jobs)
    import torch
    torch.set_num_threads(1)
    policies={s:controllers(s) for s in sorted({j['seed'] for j in jobs})}
    with ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(extra,jobs))
