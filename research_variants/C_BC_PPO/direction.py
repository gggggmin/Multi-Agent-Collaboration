"""Behavior cloning then PPO. Online neural features with a ridge UCB head."""
import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from framework.rl import SafeGenerationEnv
from experiments.run_generation_policy_benchmark import _choose_action
NAME='C'

def imitate(model,seed):
    env=SafeGenerationEnv({'max_iterations':4})
    xs,ys=[],[]
    for k in range(512):
        x,_=env.reset(seed=seed*10000+k)
        while True:
            a=_choose_action('defects_first_rule',env,x,env.iteration,None)
            xs.append(x); ys.append(a)
            x,_,end,cut,_=env.step(a)
            if end or cut: break
    x=torch.as_tensor(np.asarray(xs),dtype=torch.float32)
    y=torch.as_tensor(ys,dtype=torch.long)
    opt=torch.optim.Adam(model.policy.parameters(),lr=0.003)
    for epoch in range(10):
        for batch in torch.randperm(len(x)).split(64):
            logits=model.policy.get_distribution(x[batch]).distribution.logits
            loss=nn.functional.cross_entropy(logits,y[batch])
            opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        print('BC train imitation',seed,len(x),float((model.policy.get_distribution(x).mode()==y).float().mean()),flush=True)

def models(out):
    for seed in range(310,316):
        for bc in (False,True):
            tag=('bc_ppo_' if bc else 'plain_ppo_')+str(seed)
            env=SafeGenerationEnv({'max_iterations':4})
            m=PPO('MlpPolicy',env,seed=seed,device='cpu',gamma=.97,n_steps=256,
                  batch_size=64,n_epochs=6,ent_coef=.01,policy_kwargs={'net_arch':[64,64]})
            if bc:
                imitate(m,seed)
                m.save(out/f'bc_only_{seed}.zip')
                yield f'bc_only_{seed}',m
            m.set_random_seed(seed)
            m.learn(total_timesteps=16384)
            m.save(out/(tag+'.zip'))
            yield tag,m

class Ranker:
    def __init__(self,tasks,vectors,seed):
        torch.manual_seed(seed+6000)
        self.x=torch.tensor(np.array(vectors),dtype=torch.float32)
        self.net=nn.Sequential(nn.Linear(self.x.shape[1],12),nn.Tanh(),nn.Linear(12,1))
        self.opt=torch.optim.Adam(self.net.parameters(),lr=.025)
        self.idx=[];self.y=[]
    def choose(self,pending):
        if not self.idx: return pending[0]
        with torch.no_grad():
            z=self.net[:2](self.x).numpy().astype(float)
        z=np.column_stack([z,np.ones(len(z))])
        # Reconstruct the posterior in the current feature space after every SGD update.
        x=z[self.idx]
        inv=np.linalg.inv(np.eye(z.shape[1])+x.T@x)
        mean=z@inv@x.T@np.asarray(self.y)
        bonus=np.sqrt(np.maximum(0,((z@inv)*z).sum(axis=1)))
        return max(pending,key=lambda j:mean[j]+.6*bonus[j])
    def observe(self,i,y):
        self.idx.append(i);self.y.append(float(y))
        for _ in range(4):
            loss=nn.functional.binary_cross_entropy_with_logits(self.net(self.x[self.idx]).flatten(),torch.tensor(self.y))
            self.opt.zero_grad();loss.backward();self.opt.step()
