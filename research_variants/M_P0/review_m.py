"""Verify response provenance, thresholds, and archived replay arithmetic offline."""
from common_m import *
from statistics import mean
from collections import Counter
import csv
def csvfile(name,rows):
    with (HERE/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def verify_calls():
    ids={}
    stats={}
    for folder in sorted((HERE/'calls').iterdir()):
        calls=list(folder.glob('*.json'))
        tokens=0
        for path in calls:
            c=read(path)
            assert digest(c['request'])==path.stem
            assert c['finish']=='stop' and c['model']=='deepseek-flash' and c['request_id'] not in ids
            assert json.loads(c['raw'])==c['result']
            ids[c['request_id']]=c
            tokens+=c['usage']['total_tokens']
        stats[folder.name]=dict(calls=len(calls),tokens=tokens)
    save(HERE/'usage.json',stats)
    print(stats)
    return ids
def revision_check(ids):
    labels=['audit_rule','defects_first','bc_only','safe_bc_ppo']
    groups={'small':[],'natural':[],'limited':[]}
    rows=[]
    used=set()
    for path in sorted((HERE/'revision').glob('*.json')):
        x=read(path)
        j=x['job']
        group=next((g for g in ['natural','limited'] if path.stem.startswith(g)),'small')
        groups[group].append(x)
        initial=ids[x['initial_request']]
        used.add(x['initial_request'])
        if group=='natural':
            assert j['draft']==ids[j['creator_request']]['result']['cases']
            used.add(j['creator_request'])
        for key in labels:
            t=x['arms'][key]
            h=t['history']
            assert h[0]['cases']==j['draft'] and h[0]['audit']['issues']==initial['result']['issues']
            assert len(h)==t['rounds']+1<=5
            assert t['accepted']==h[-1]['decision']['gate_allows_accept']
            errors=0
            for i,current in enumerate(h):
                d=current['decision']
                s=d['state']
                assert d['gate_allows_accept']==(s['coverage']>=.85 and s['evidence_consistency']>=.6 and not s['num_errors'] and not s['num_hallucinations'] and current['audit']['passed'])
                if i==len(h)-1:break
                assert not d['gate_allows_accept']
                used.update(current['calls'])
                edit,audit=(ids[r] for r in current['calls'])
                req=json.loads(edit['request']['messages'][1]['content'])
                assert req['cases']==current['cases'] and req['requirements']==j['requirements'] and req['issues']==current['audit']['issues']
                if group=='limited':
                    new=list(current['cases'])
                    for item in edit['result']['updates']:
                        if item['index'] not in current['edited_indices']:errors+=1
                        else:new[item['index']]=item['case']
                else:new=edit['result']['cases']
                assert new==h[i+1]['cases']==json.loads(audit['request']['messages'][1]['content'])['cases']
                assert audit['result']['issues']==h[i+1]['audit']['issues']
            refs={r['name'] for r in j['requirements']}
            end=h[-1]['cases']
            cited=set(y for c in end for y in c['requirement_refs'])
            exact=(refs==cited and all(all(c.get(a) for a in ['pre','step','expected','requirement_refs']) for c in end)
                   and '积分兑换' not in json.dumps(end,ensure_ascii=False))
            rows.append(dict(group=group,job=j['id'],seed=j['seed'],arm=key,rounds=t['rounds'],passed=t['accepted'],
                actions='|'.join(v['decision']['action'] for v in h[:-1]),final_errors=s['num_errors'],invalid_edits=errors,
                structural_check=exact,logical_revision_tokens=t['tokens']))
    assert len(rows)==160
    csvfile('revision_rows.csv',rows)
    summary={}
    for g,items in groups.items():
        summary[g]={}
        for a in labels:
            sel=[t for t in rows if t['group']==g and t['arm']==a]
            summary[g][a]=dict(n=len(sel),accepted=sum(t['passed'] for t in sel),
                structurally_ok=sum(t['structural_check'] for t in sel),
                avg_rounds=mean(t['rounds'] for t in sel),mean_tokens=mean(t['logical_revision_tokens'] for t in sel),
                diff_actions_vs_ppo=sum(t['actions']!=next(z['actions'] for z in rows if z['arm']=='safe_bc_ppo' and z['job']==t['job']) for t in sel),
                invalid_edits=sum(t['invalid_edits'] for t in sel))
    print(summary,len(used))
    assert len(used)==217
    save(HERE/'revision_results.json',summary)
def review_repair(ids,folder):
    hashes=read(folder/'frozen.json')
    rows=[]
    labels={}
    for k,h in hashes.items():
        j,p,x=[read(folder/d/(k+'.json')) for d in ['fixtures','patches','measured']]
        assert digest(j)==h==p['hash'] and x['request_id']==p['request_id']
        assert ids[p['request_id']]['result']['checks']==p['patch']
        assert len(x['probes']['heldout'])==5 and len(x['probes']['gate'])==3
        assert x['gate']==(x['clean'] is True and x['bound'] and all(z['actual']==z['expected'] for z in x['probes']['gate']))
        labels[k]=x
        rows.append(dict(job=k,block=j['block'],business=j['family'],level=j['level'],slug=j['product']['slug'],clean=x['clean'],
                         gate=x['gate'],independent=x['independent'],tokens=p['tokens'],request_id=x['request_id']))
    csvfile(folder/'repair_rows.csv',rows)
    report=read(folder/'repair_results.json')
    for k,info in report['budgets'].items():
        traces=read(folder/'replay/None.json')
        assert len(traces)==50
        for arm,values in info['means'].items():
            sums=[]
            for tr in traces:
                chosen=[n['id'] for n in tr[arm][:int(k)]]
                assert len(set(chosen))==int(k)
                sums.append(sum(labels[c]['gate'] and labels[c]['independent']=='supported' for c in chosen))
            assert mean(sums)==values['valid']
    print(folder.name,report['all'],report['budgets']['24'])
def integrity():
    prev=read(HERE/'before.json')
    changed=[]
    for key,sha in prev.items():
        p=HERE.parent/key
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:changed.append(key)
    print('history',len(prev),changed[:10])
    save(HERE/'integrity.json',dict(n=len(prev),changed=changed))
if __name__=='__main__':
    ids=verify_calls()
    revision_check(ids)
    review_repair(ids,HERE)
    if 'full' in sys.argv:
        review_repair(ids,HERE/'stress')
        assert len(ids)==313 and len(read(HERE/'repair_results.json')['leave_one_out'])==15
    integrity()
