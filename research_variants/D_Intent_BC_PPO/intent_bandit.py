"""D: two conditional ridge heads on a shared learned representation, with group shrinkage."""
import numpy as np
import torch
from torch import nn
from framework.rl.budgeted_healing import valid_repair,HealingStrategySelector,LOCAL_RULES,LLM

def intent_guard(candidate, probes):
    return all(candidate(page)==expected for page,expected in probes)

def features(t):
    code=t['source']
    return [min(code.count('assert '),3)/3,'is_visible(' in code,'input_value(' in code,
            'exact=True' in code,'wait_for(' in code,'==' in code,'get_by_role(' in code,
            'strict mode' in t['diagnosis'].get('traceback','')]

class Ranker:
    """Only observe outcomes of previously selected jobs. Never pass labels via tasks."""
    def __init__(self,tasks,vectors,seed,*,variant='full',budget=None):
        self.variant=variant
        self.limit=max(1,len(tasks) if budget is None else budget)
        self.spent=0
        self.g=np.asarray([t['diagnosis']['category'] for t in tasks])
        self.cost=np.asarray([t.get('cost',1) for t in tasks],float)
        if not np.isfinite(self.cost).all() or (self.cost<=0).any():raise ValueError('invalid cost')
        self.x=torch.tensor(np.column_stack([vectors,[features(t) for t in tasks]]),dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+6000)
            self.net=nn.Sequential(nn.Linear(self.x.shape[1],12),nn.Tanh(),nn.Linear(12,2))
        self.opt=torch.optim.Adam(self.net.parameters(),lr=.025)
        self.idx=[];self.feedback=[]
    def _score_head(self,z,axis):
        # Conditional head sees neither positive nor negative labels for failed executions.
        labels=np.asarray(self.feedback)[:,axis]
        known=labels>=0
        y=labels[known]
        ix=np.asarray(self.idx)[known]
        x=z[ix]
        inv=np.linalg.inv(np.eye(z.shape[1])+x.T@x)
        mu=np.clip(.5+z@inv@x.T@(y-.5),0,1)
        var=np.maximum(0,((z@inv)*z).sum(axis=1))
        matches=(self.g[:,None]==self.g[ix][None,:]).astype(float)
        if self.variant=='no_pool': matches.fill(0)
        n=matches.sum(axis=1)
        if self.variant=='group_only':
            return (1+matches@y)/(2+n)
        # Two pseudo observations from the global model shrink small groups toward its estimate.
        mean=(2*mu+matches@y)/(2+n)
        if self.variant=='lookahead':
            return mean,2+n
        alpha=0 if self.variant=='no_explore' else .6
        bonus=alpha*np.sqrt(max(0,1-self.spent/self.limit)*var/(2+n))
        return np.minimum(1,mean+bonus)
    def choose(self,pending):
        if not self.idx:return min(pending,key=lambda j:self.cost[j])
        with torch.no_grad(): z=self.net[:2](self.x).numpy().astype(float)
        z=np.column_stack([z,np.ones(len(z))])
        if self.variant=='lookahead':
            return self.lookahead(pending,self._score_head(z,0),self._score_head(z,1))
        u=self._score_head(z,0)
        if self.variant!='single':u*=self._score_head(z,1)
        return max(pending,key=lambda i:u[i]/self.cost[i])
    def lookahead(self,pending,execution,retention):
        """Approximate value of learning one more result with frozen neural features.
        Compare a group with the best different group. Propagate the expected
        one-step gain only to siblings affordable after paying for this probe.
        """
        g,ng=execution
        h,nh=retention
        rates=g*h/self.cost
        pool=np.asarray(pending)
        groups=self.g[pool]
        scores=rates.copy()
        for label in np.unique(groups):
            ix=pool[groups==label]
            others=pool[groups!=label]
            if len(ix)<2 or not len(others):continue
            alt=rates[others].max()
            p=g[ix];q=h[ix];a=ng[ix];b=nh[ix];cost=self.cost[ix]
            # Failed execution, green but invalid, green and valid.
            fail=p*a/(a+1)*q/cost
            green=(p*a+1)/(a+1)
            reject=green*q*b/(b+1)/cost
            success=green*(q*b+1)/(b+1)/cost
            future=((1-p)*np.maximum(fail,alt)+p*(1-q)*np.maximum(reject,alt)
                    +p*q*np.maximum(success,alt))
            gain=np.maximum(0,future-np.maximum(rates[ix],alt))
            count=np.clip(np.floor((self.limit-self.spent-cost)/cost),0,len(ix)-1)
            scores[ix]+=gain*count
        return max(pending,key=lambda i:scores[i])
    def observe_pair(self,i,passed,valid):
        if valid and not passed:raise ValueError('valid but failed')
        if i in self.idx:raise ValueError('duplicate feedback')
        self.idx.append(i);self.spent+=self.cost[i]
        self.feedback.append([float(valid),-1.] if self.variant=='single'
                             else [float(passed),float(valid) if passed else -1.])
        if self.variant=='group_only':return
        y=torch.tensor(self.feedback,dtype=torch.float32)
        known=y>=0
        for _ in range(4):
            logits=self.net(self.x[self.idx])
            loss=nn.functional.binary_cross_entropy_with_logits(logits[known],y[known])
            self.opt.zero_grad();loss.backward();self.opt.step()
    def observe(self,i,y):
        self.observe_pair(i,y,y)

def dispatch(rows,budget,seed,evaluate,*,variant='full',local=True):
    """evaluate(row, strategy) must provide a post-execution check, never evaluation-only labels."""
    if type(budget)!=int or budget<0:raise ValueError('invalid budget')
    encoder=HealingStrategySelector(allow_llm=True)
    done=[];rem=[];observed=[];vectors=[];calls=[];spent=0
    for i,row in enumerate(rows):
        rule=LOCAL_RULES.get(row['diagnosis']['category']) if local else None
        if rule and valid_repair(evaluate(row,rule)):
            done.append(i);continue
        rem.append(i)
        observed.append({k:row[k] for k in ('diagnosis','source','cost') if k in row})
        vectors.append(encoder.context(row['diagnosis'],row['source'],1+bool(rule)))
    if rem:
        rank=Ranker(observed,vectors,seed,variant=variant,budget=budget)
        queue=list(range(len(rem)))
        while queue:
            feasible=[j for j in queue if rank.cost[j]<=budget-spent]
            if not feasible:break
            j=rank.choose(feasible);queue.remove(j)
            i=rem[j];spent+=float(rank.cost[j])
            check=evaluate(rows[i],LLM)
            ok=valid_repair(check);green=check.get('target_passed') is True
            rank.observe_pair(j,green,ok)
            calls.append([i,int(ok)])
    return dict(count=len(done)+sum(y for _,y in calls),local=done,calls=calls,spent=spent)
