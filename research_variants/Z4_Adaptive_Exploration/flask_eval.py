"""Held-out parametric Flask profiles, with coverage scoped to application code."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import option_b_sut as sut
import option_b_run as old
from adaptive import explore, METHODS

HERE = Path(__file__).resolve().parent
ORIGINAL = deepcopy(sut.PRODUCTS)
# Independently varied catalog values, stock and order of actions; frozen before comparison.
PROFILES = {
    'lower_price': (0.72, 0.89, 1.15, 1.08),
    'mixed_price': (1.28, 0.66, 0.91, 1.22),
    'premium_price': (1.51, 1.17, 0.75, 0.96),
}
SEEDS = (7301, 7302, 7303, 7304)
BUDGET = 5000


class AppCoverage(old.LineCov):
    def _cb(self, code, line):
        if code.co_filename.lower().endswith('option_b_sut.py') and not code.co_qualname.startswith('ExternalParametricOracle.'):
            self.lines.add(line)


class FlaskEnvironment:
    def __init__(self, profile):
        factors = PROFILES[profile]
        sut.PRODUCTS.clear()
        sut.PRODUCTS.update(deepcopy(ORIGINAL))
        for idx, product in enumerate(sut.PRODUCTS.values()):
            product['price'] = max(8, round(product['price'] * factors[idx % len(factors)]))
            if product['id'] != 'p_watch':
                product['stock'] = max(3, round(product['stock'] * factors[(idx+1) % len(factors)]))
        self.client = sut.create_parametric_sut().test_client()
        self.oracle = sut.ExternalParametricOracle()
        self.coverage = AppCoverage()
        self.action_features = old.ACTION_FEATS_NP.copy()
        for i, (name, _, _, data) in enumerate(old.ACTIONS):
            if name.startswith('add_'):
                self.action_features[i, -1] = min(sut.PRODUCTS[data['product_id']]['price']/600, 1)

    def start(self):
        self.coverage.start()

    def close(self):
        self.coverage.stop()

    def reset(self):
        self.oracle.reset()
        return self.client.post('/test/reset').get_json()

    def state(self, snap):
        return old.abstract_state(snap)

    def legal(self, snap):
        return [int(a) for a in np.flatnonzero(old.legal_mask(snap))]

    def features(self, snap):
        obs = old.obs_vec(snap, 0, 25)
        return old.ContextualLinUCB.context(obs, 0)[:14]

    def step(self, snap, action):
        name, method, url, data = old.ACTIONS[action]
        previous = self.lines()
        response = self.client.get(url) if method == 'GET' else self.client.post(url, data=data)
        next_snap = response.get_json()
        delta = self.lines() - previous
        defects = self.oracle.check(snap, name, next_snap, response.status_code)
        return next_snap, response.status_code >= 500, defects, delta

    def lines(self):
        return len(self.coverage.lines)


def task(item):
    profile, method, seed, budget = item
    result = explore(FlaskEnvironment(profile), method, seed, budget)
    result['profile'] = profile
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    args=parser.parse_args()
    if args.smoke:
        for method in METHODS:
            row=task(('lower_price',method,7100,150))
            print(method, row['bugs'], row['lines'], flush=True)
        return
    manifest=json.loads((HERE/'frozen_flask.json').read_text(encoding='utf-8'))
    for name, digest in manifest.items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest, name
    path=HERE/'flask_runs.jsonl'
    existing=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
    done={(r['profile'], r['method'], r['seed']) for r in existing}
    jobs=[(p,m,s,BUDGET) for p in PROFILES for s in SEEDS for m in METHODS if (p,m,s) not in done]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, path.open('a',encoding='utf-8') as out:
        futures=[pool.submit(task,job) for job in jobs]
        for i, f in enumerate(as_completed(futures),1):
            row=f.result()
            out.write(json.dumps(row,default=lambda x:int(x))+'\n'); out.flush()
            print(f'{i}/{len(jobs)} {row["profile"]} {row["method"]} {row["seed"]} AUC={row["bug_auc"]:.3f} bugs={row["bugs"]}',flush=True)

if __name__=='__main__':
    main()

