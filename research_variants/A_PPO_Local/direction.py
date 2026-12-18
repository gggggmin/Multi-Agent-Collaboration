"""Local edits + intent features for LinUCB."""
import re
from pathlib import Path
import numpy as np
from framework.rl.contextual_healing_bandit import ContextualHealingBandit

NAME = 'A'
def models(out):
    from stable_baselines3 import PPO
    base = Path('artifacts/experiments/ppo_replication_20261127/retrained_50k')
    for seed in range(110,116):
        yield f'frozen_{seed}', PPO.load(base / f'fresh_manual_ppo_{seed}.zip', device='cpu')

def merge(old, proposals, issues, check=None):
    """Require stable identity. Revert the entire patch if an independent check fails."""
    from collections import Counter
    targets = {i.get('test_id') for i in issues}
    unique = Counter(c.get('test_id') for c in proposals)
    by_id = {c.get('test_id'):c for c in proposals}
    if len({c['test_id'] for c in old}) != len(old):
        raise ValueError('ambiguous original ids')
    merged = []
    for c in old:
        key = c['test_id']
        p = by_id.get(key)
        if (key in targets and unique[key]==1 and p.get('module')==c.get('module')
            and p.get('steps') and p.get('expected')
            and (not c.get('requirement_refs') or
                 set(c['requirement_refs']) & set(p.get('requirement_refs',[])))):
            merged.append(p)
        else:
            merged.append(c)
    return old if check and not check(merged) else merged

def intent_guard(candidate, probes):
    """Only accept patches passing clean controls and detecting both kinds of defect."""
    return all(candidate(page)==expected for page,expected in probes)

class Ranker:
    def __init__(self, tasks, vectors, seed):
        def features(t):
            code=t['source']
            return [min(code.count('assert '),3)/3, 'is_visible(' in code,
                    'input_value(' in code, 'exact=True' in code, 'wait_for(' in code,
                    '==' in code, 'get_by_role(' in code, 'strict mode' in t['diagnosis'].get('traceback','')]
        self.x=np.column_stack([vectors,np.array([features(t) for t in tasks],float)])
        self.bandit=ContextualHealingBandit(['llm'],self.x.shape[1])
    def choose(self,pending):
        return max(pending,key=lambda j:self.bandit.score_strategies(self.x[j])['llm'])
    def observe(self,i,y):
        self.bandit.update('llm',self.x[i],float(y))
