"""Validate the three local runs and regenerate a Chinese comparison without any model calls."""
import json,hashlib,re
from pathlib import Path
import numpy as np
from parallel import ROOT,NAMES
def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def get(n,f):
    return read(ROOT/NAMES[n]/'study'/(f+'.json'))
def ci(paired):
    # Resample shared scenarios after averaging the six models, not 6*n independent records.
    rng=np.random.default_rng(18492)
    values,counts=np.unique(paired,return_counts=True)
    means=rng.multinomial(len(paired),counts/len(paired),size=10000)@values/len(paired)
    return np.quantile(means,[.025,.975])
def delta(a,b):
    d=(a-b)*100
    l,h=ci(d)
    return f'{d.mean():+.2f} [{l:+.2f}, {h:+.2f}]'
def valid(o):
    return o.get('spurious') is not True and all(o.get(k) is True for k in ('target_passed','contract_preserved','regression_passed'))
def main():
    runs=[get(i,'run') for i in range(3)]
    concurrent=max(t['start'] for t in runs)<min(t['end'] for t in runs)
    tests=[]
    for i,name in enumerate(NAMES):
        folder=ROOT/name
        assert runs[i]['name']==name[0]
        verified=get(i,'verified')
        assert set(verified['policies'])==set(get(i,'confirm')['policies'])
        assert verified['samples_per_policy']==60
        if i==1:assert verified['retrieval_queries']==80
        for file,h in runs[i]['source'].items():
            assert digest((folder/file).read_text(encoding='utf8'))==h
        match=re.search(r'(\d+) passed', (folder/'pytest.log').read_text(encoding='utf8'))
        assert match and int(match[1])>=28
        tests.append(match[1])
    assert get(0,'simulation')['input_hash']!=get(0,'confirm')['input_hash']
    report=['# 三个研究方向的本地对照实验','',
            ('三个进程的执行时间有重叠。' if concurrent else '各副本分批运行。')+'验证程序核对了输入哈希、两条规则的逐场景结果、预算与调用记录、基线和成功判定。A / B / C 的自动测试通过数分别为 '+' / '.join(tests)+'。没有发起外部模型请求。','',
            '重新载入 A 的 6 个历史模型和 C 的 18 个训练检查点，每个抽查 60 个复核场景，逐步动作与达标结果均一致。B 的 80 条检索也已复算。','',
            '## 1　四轮内能否达到用例质量门槛','',
            '在项目 SafeGenerationEnv 中，最多做四次决策，接受也占一次。三版使用同一批初始质量状态和随机转移编号。首轮 900 个场景，另用 1,800 个新场景复核。均来自同一个手写模拟器，不能据此推断真实网站上的改进。','',
            'A 用历史约五万步的模型 110–115。C 用 310–315 训练，先模仿缺陷优先规则，再进行 16,384 步 PPO 更新。普通 PPO 和 C 训练步数相同，C 额外用到每次 512 条模拟示范轨迹。B 的检索无法用数值模拟器评价，所以不填 B 的检索达标率。','',
            '| 场景数 | 方法 | 平均达标率 | 六次训练各自达标数 | 平均模拟成本 |','|---:|---|---:|---|---:|']
    pairs=[]
    for label,n in [('simulation',900),('confirm',1800)]:
        data=[get(i,label) for i in range(3)]
        assert len(set(r['input_hash'] for r in data))==1
        for b in ['defects_first_rule','audit_threshold_rule']:
            assert all(d['policies'][b]==data[0]['policies'][b] for d in data)
        allrows={k:v for r in data for k,v in r['policies'].items()}
        groups={}
        for prefix,title in [('defects_first_rule','缺陷优先规则'),('audit_threshold_rule','审计阈值规则'),('frozen_','A 原 PPO（仅决策）'),('plain_ppo_','同训练步数的普通 PPO'),('bc_only_','只模仿规则'),('bc_ppo_','C 模仿后再训练 PPO')]:
            rows=[r for k,r in sorted(allrows.items()) if k.startswith(prefix)]
            assert len(rows)==(1 if prefix.endswith('rule') else 6)
            for r in rows:
                assert r['n']==len(r['outcomes'])==n and r['unsafe']==0
                assert r['accepted']==sum(r['outcomes'])
                assert [int(a.endswith('0')) for a in r['actions']]==r['outcomes']
            arr=np.array([r['outcomes'] for r in rows])
            groups[prefix]=arr.mean(axis=0)
            report.append(f"|{n}|{title}|{100*arr.mean():.2f}%|{', '.join(str(r['accepted']) for r in rows)}|{np.mean([r['mean_cost'] for r in rows]):.3f}|")
        for k,title in [('defects_first_rule','缺陷优先'),('audit_threshold_rule','审计阈值'),('plain_ppo_','普通 PPO'),('frozen_','A 原 PPO')]:
            pairs.append(f"|{n}|C 相对{title}|{delta(groups['bc_ppo_'],groups[k])}|")
    report+=['','所有策略均未出现不安全接受。四轮限制、质量门槛和安全投影共同影响这个结果。A 的局部合并另行评估。','',
        '| 场景数 | 配对比较 | 达标率差及 95% 区间（百分点） |','|---:|---|---:|',*pairs,'',
        '固定这六个模型，先对同一场景的结果取平均，再对场景配对自助抽样 10,000 次。区间只反映场景变化，未包含重新训练的不确定性，也未校正多重比较。区间包含 0 时不能确认优势。A 与 C 的训练预算不同，只作描述性比较。','',
        '## 2　相同调用预算下能修复多少故障','',
        'Spree 和 Flask 各有 24 个历史故障，每组用 10 种相同排列重复回放。每项是平均严格修复数，含本地规则成功的故障。先做本地规则，再对剩余故障分配调用，失败也扣一次。目标通过、保留原约束、回归通过且未标记伪修复才计分。','',
        '| 系统 | 调用上限 | 先来先修 | 贪心 α=0 | 原 LinUCB | A 意图特征 | B 历史近邻 | C 神经特征 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    heal=[get(i,'healing') for i in range(3)]
    for system,folder in [('Spree','spree_live_repair_20261123'),('Flask','budgeted_healing_20261122')]:
        batches=[h[system] for h in heal]
        rows=[r for r in read(ROOT/NAMES[0]/'artifacts/experiments'/folder/'results.json')['matrix'] if r['system']==system]
        assert len(rows)==24 and all(b['input_hash']==digest(rows) and len(b['trials'])==30 for b in batches)
        for tests_i in zip(*(b['trials'] for b in batches)):
            for r in tests_i:
                assert all(r[k]==tests_i[0][k] for k in ('order','budget','seed','fifo','greedy','budgeted_linucb'))
                obs=[rows[j] for j in r['order']]
                assert sorted(r['order'])==list(range(24))
                local=[i for i,t in enumerate(obs) if any(valid(v) for k,v in t['outcomes'].items() if k.startswith('rule_'))]
                calls=r['trace']['calls']
                assert local==r['trace']['local']
                assert len(calls)==len(set(j for j,y in calls))==min(r['budget'],24-len(local))
                assert all(j not in local and valid(obs[j]['outcomes']['llm_rewrite'])==y for j,y in calls)
                assert r['variant']==len(local)+sum(y for j,y in calls)
        for budget in (6,12,20):
            def avg(b,k):return np.mean([r[k] for r in b['trials'] if r['budget']==budget])
            vals=[avg(batches[0],p) for p in ('fifo','greedy','budgeted_linucb')]+[avg(b,'variant') for b in batches]
            report.append(f"|{system}|{budget}|"+'|'.join(f'{x:.1f}' for x in vals)+'|')
    report+=['','本表验证调度顺序。三版均使用存档中的修复结果，没有重新生成补丁。B 只利用已经调用过的样本反馈，C 每得到一次反馈就更新神经网络并重算线性置信上界。Flask 剩余故障在存档中均能修好，因此无法区分各策略。Spree 在 12 次预算下，三版均未超过贪心。','',
        '### 扩展模拟与负对照','',
        '每种情形 40 批，每批 120 个合成故障、12 类页面模板、24 次调用。模板相关组让修复概率随模板变化，无关组设为固定概率。各版均使用相同批次。本表不是新增的真实故障。','',
        '| 修复概率 | 先来先修 | 贪心 | 原 LinUCB | 原预算迁移版 | A | B | C |','|---|---:|---:|---:|---:|---:|---:|---:|']
    stress=[get(i,'stress') for i in range(3)]
    assert all(len(s)==80 for s in stress)
    for batch in zip(*stress):
        assert all({k:v for k,v in d.items() if k!='variant'}=={k:v for k,v in batch[0].items() if k!='variant'} for d in batch)
    for flag,title in [(True,'随模板变化'),(False,'与模板无关')]:
        def mean(s,k):return np.mean([x[k] for x in s if x['family_effect']==flag])
        values=[mean(stress[0],k) for k in ('fifo','greedy','budgeted_linucb','budget_transfer')]+[mean(s,'variant') for s in stress]
        report.append('|'+title+'|'+'|'.join(f'{v:.2f}' for v in values)+'|')
    rows=get(0,'local')
    totals={k:sum(r[k] for r in rows) for k in rows[0] if k not in ('module','iteration')}
    report+=['','## 3　A 能否保护无关用例和脚本断言','',
        f"在搜索和购物车的 {len(rows)} 对相邻历史轮次中，未点名的 {totals['other']} 条次里，整批重写改动或移除了 {totals['full_other']} 条次，局部合并为 {totals['local_other']}。被点名的 {totals['flagged']} 条次里，整批重写改动 {totals['full_flagged']}，局部合并只改动 {totals['local_flagged']}。",
        '按用例编号匹配，要求模块一致，原有的引用至少保留一项。编号重排或需求引用改变时会拒绝合并。保护无关用例是规则保证，改动量不能代表已修复数量。没有对合并结果重新进行真实大模型审计。','',
        '在 Chromium 加载 Flask 测试客户端渲染的 8 个商品页，每个商品测试 6 种手工构造的候选断言。验证阶段检查正常页面、替换名称和价格增加 100 元。另留出名称加后缀和价格加 0.01 元两种页面变更评估。','',
        '| 验收方式 | 保留的候选 | 两项变更都能发现 | 检出次数 / 验证机会 |','|---|---:|---:|---:|']
    browser=get(0,'browser')['rows']
    assert len(browser)==48
    for key,title in [('green','仅看正常页面'),('guarded','增加名称与价格检查')]:
        kept=[r for r in browser if r[key]]
        report.append(f"|{title}|{len(kept)}|{sum(all(r['caught']) for r in kept)}|{sum(sum(r['caught']) for r in kept)} / {len(kept)*2}|")
    report+=['','筛选前后分母不同。能查出两项变更的候选总数没有增加。只查整数部分的 8 个候选仍混在通过组中。这是浏览器页面变更实验，不代表应用源码变异得分。','',
        '## 4　B 能否找到正确需求','',
        '对 80 条参考用例，只把模块和操作步骤交给检索器，隐藏答案、用例标题和预期结果。按模块过滤后，比较字符 TF-IDF 与 70% TF-IDF 加 30% 词项集合相似度。手机分类的一个同义标题按需求原文映射。','',
        '| 检索方式 | 排第一 | 前三名 |','|---|---:|---:|']
    rr=get(1,'retrieval')
    assert len(rr)==80
    for k,title in [('tfidf','TF-IDF'),('hybrid','混合检索')]:
        report.append(f"|{title}|{sum(r[k]==1 for r in rr)}/80|{sum(r[k]<=3 for r in rr)}/80|")
    report+=['','这只衡量证据排序。混合方法只多命中一条，不能据此宣称生成质量改善。','',
        '## 5　真实场景仍需验证','',
        '以下是根据历史首轮审计状态生成的修订计划。仅计算策略动作和上下文，没有请求模型生成新用例。','',
        '| 版本 | 模块 | 修订动作 | 提交修订的用例数 |','|---|---|---|---:|']
    for i in range(3):
        for rec in get(i,'revision_plan'):
            report.append(f"|{'ABC'[i]}|{rec['module']}|{rec['decision']['action']}|{rec['case_count']}|")
    report+=['','三个方向在这两个首轮状态都选择修正不一致。后续应预先固定评价标准，在更多独立需求和故障上比较，包含动作不同的场景，并同时保留总体样本，不能只挑获胜的模块。']
    (ROOT/'实验对比报告.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    print('Verified all runs')
if __name__=='__main__':main()
