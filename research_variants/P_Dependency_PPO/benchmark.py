"""Train and compare dependency-aware PPO with matched rule and planning baselines."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from stable_baselines3 import PPO
import torch

from environment import RevisionEnv, observation, search, trials, ready, issues, CONSISTENCY, EVIDENCE, COVERAGE

HERE = Path(__file__).resolve().parent
SEEDS = (510, 511, 512, 513)
TIMESTEPS = 16384
SPLITS = ("regular", "shift", "short")

def write(name, data):
    path = HERE / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(path)

def snapshot():
    snap = {str(p.relative_to(HERE.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in HERE.parent.rglob("*") if p.is_file() and HERE.name not in p.parts}
    path = HERE/"before.json"
    if path.exists():
        assert json.loads(path.read_text("utf8")) == snap, "Earlier experiment file changed"
    else:
        write("before.json",snap)
    return len(snap)

def teacher_data(pool, detailed):
    observed, labels = [], []
    env = RevisionEnv(pool,detailed)
    rng = np.random.default_rng(6501)
    for case in pool[:700]:
        x,_ = env.reset(options={"trial":case})
        for _ in range(case.max_rounds):
            expert = search(env.counts,case.rates,env.remaining,2)
            observed.append(x)
            labels.append(expert)
            choices = [i for i,v in enumerate(ready(env.counts)) if v]
            actual = int(rng.choice(choices)) if rng.random()<.23 else expert
            x,_,done,timeout,_ = env.step(actual)
            if done or timeout:
                break
    return torch.tensor(np.asarray(observed)),torch.tensor(labels)

def train(pool, seed, detailed, label, data):
    name = "dependency" if detailed else "aggregate"
    target = HERE/"models"/f"{name}_{label}_{seed}.zip"
    env = RevisionEnv(pool, detailed)
    if target.exists():
        return PPO.load(target, env=env, device="cpu")
    args = dict(seed=seed, device="cpu", n_steps=512, batch_size=128, n_epochs=5,
                gamma=.98, ent_coef=.015, learning_rate=3e-4,
                policy_kwargs={"net_arch":dict(pi=[32,32],vf=[32,32])})
    if label == "ppo":
        model = train(pool, seed, detailed, "bc", data)
        model.learn(total_timesteps=TIMESTEPS)
    else:
        model = PPO("MlpPolicy", env, **args)
        x,y = data
        opt = torch.optim.Adam(model.policy.parameters(), lr=.001)
        rng = torch.Generator().manual_seed(seed+7200)
        for _ in range(12):
            for ix in torch.randperm(len(x),generator=rng).split(128):
                distribution = model.policy.get_distribution(x[ix])
                loss = -distribution.log_prob(y[ix]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
    target.parent.mkdir(parents=True, exist_ok=True)
    model.save(target)
    return model

def test_policy(case, model, name, detailed):
    env = RevisionEnv([case],detailed)
    x, _ = env.reset(options={"trial":case})
    cost = 0.
    projected = 0
    moves = []
    for _ in range(case.max_rounds):
        if model is not None:
            action = int(model.predict(x,deterministic=True)[0])
        elif name == "audit":
            action = EVIDENCE if ready(env.counts)[EVIDENCE] else CONSISTENCY if ready(env.counts)[CONSISTENCY] else COVERAGE
        elif name == "defects":
            action = CONSISTENCY if ready(env.counts)[CONSISTENCY] else EVIDENCE if ready(env.counts)[EVIDENCE] else COVERAGE
        else:
            planning = {"one_step":1,"two_step":2,"full_horizon":case.max_rounds}[name]
            action = search(env.counts,case.rates,env.remaining,planning)
        x,_,done,timeout,info = env.step(action)
        cost += info["cost"]
        projected += info["projected"]
        moves.append(info["action"])
        if done or timeout:
            break
    return dict(success=not any(env.counts), residual=issues(env.counts), cost=round(cost,4),
                projected=projected, actions=moves)

def evaluate(pool, split, models):
    name = f"raw/{split}.json"
    path = HERE / name
    if path.exists():
        return json.loads(path.read_text("utf8"))
    records = []
    for case in pool:
        outcomes = {arm:[test_policy(case,None,arm,True)] for arm in
                    ("audit","defects","one_step","two_step","full_horizon")}
        for arm,variants in models.items():
            outcomes[arm] = [test_policy(case,m,arm,detailed) for m,detailed in variants]
        records.append(dict(trial=asdict(case), outcomes=outcomes))
    write(name,records)
    return records

def summarize(rows):
    scores = {a:np.array([mean(r["success"] for r in o["outcomes"][a]) for o in rows])
              for a in rows[0]["outcomes"]}
    rates = {}
    for arm,arr in scores.items():
        outcomes = [row["outcomes"][arm] for row in rows]
        rates[arm] = dict(passed_pct=round(100*arr.mean(),3),
                          cost=round(mean(r["cost"] for group in outcomes for r in group),4),
                          residual=round(mean(r["residual"] for group in outcomes for r in group),4),
                          projected=sum(r["projected"] for group in outcomes for r in group),
                          seed_pass_pct=[round(100*mean(t[k]["success"] for t in outcomes),3)
                                         for k in range(len(outcomes[0]))])
    paired = {}
    rng = np.random.default_rng(606)
    resample = rng.integers(0,len(rows),size=(4000,len(rows)))
    for baseline in ("audit","defects","one_step","two_step","aggregate_ppo","dependency_bc"):
        delta = 100*(scores["dependency_ppo"]-scores[baseline])
        interval = np.quantile(delta[resample].mean(axis=1), [.025,.975])
        paired[baseline] = dict(delta=round(delta.mean(),3),interval=[round(x,3) for x in interval])
    return dict(n=len(rows), means=rates, dependency_ppo_minus=paired)

if __name__ == "__main__":
    torch.set_num_threads(1)
    old_count = snapshot()
    pool = trials("train",3000)
    sets = {s:trials(s,450) for s in SPLITS}
    train_ids = {x.seed for x in pool}
    for group in sets.values():
        assert not train_ids.intersection(x.seed for x in group)
    write("protocol.json",dict(train_cases=len(pool),split_sizes={k:len(v) for k,v in sets.items()},
          training_seeds=SEEDS,steps=TIMESTEPS, simulator=True))
    models = {}
    for detailed,name in ((False,"aggregate"),(True,"dependency")):
        data = teacher_data(pool,detailed)
        for arm in ("bc","ppo"):
            models[f"{name}_{arm}"] = []
            for seed in SEEDS:
                model = train(pool,seed,detailed,arm,data)
                models[f"{name}_{arm}"].append((model,detailed))
                print("trained",name,arm,seed,flush=True)
    counts = {}
    for split,group in sets.items():
        counts[split] = summarize(evaluate(group,split,models))
        print(split,{k:v["passed_pct"] for k,v in counts[split]["means"].items()},flush=True)
        write("results.json",counts)
    assert snapshot() == old_count
    write("integrity.json",dict(files_checked=old_count,changed=[]))
