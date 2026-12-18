"""10-seed x 5,000-step Gate 1 confirmation for Z_Stateful_Web_Exploration."""
import json
import random
from statistics import mean
import time

import run_benchmark as rb
from integrity import HERE

SEEDS = tuple(range(410, 420))  # 10 independent seeds
rb.TOTAL_STEPS = 5000
rb.CHECKPOINTS = (500, 1000, 2000, 3000, 4000, 5000)
METHODS = ("random", "dfs", "greedy_curiosity", "bfs_graph", "plain_ppo", "bsg_ppo")


def bootstrap_ci(diffs, n_boot=5000, seed=20261217):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(mean(rng.choices(diffs, k=n)) for _ in range(n_boot))
    return dict(
        mean=round(mean(diffs), 2),
        ci95_low=round(means[int(0.025 * n_boot)], 2),
        ci95_high=round(means[int(0.975 * n_boot)], 2),
        wins=sum(1 for d in diffs if d > 0),
        ties=sum(1 for d in diffs if d == 0),
        losses=sum(1 for d in diffs if d < 0),
    )


def main():
    t0 = time.time()
    all_runs = {m: [] for m in METHODS}
    for m in METHODS:
        for seed in SEEDS:
            all_runs[m].append(rb.run_episode_series(m, seed))
        f = [r["final"] for r in all_runs[m]]
        b1k = mean(r["curves"]["1000"]["bugs"] for r in all_runs[m])
        b2k = mean(r["curves"]["2000"]["bugs"] for r in all_runs[m])
        b5k = mean(x["bugs"] for x in f)
        uniq = len({b for r in all_runs[m] for b in r["bugs_found"]})
        print(
            f"{m:18s} | lines={mean(x['lines'] for x in f):5.1f} | "
            f"deep={mean(x['deep_states'] for x in f):5.1f} | "
            f"bugs@1k={b1k:4.2f} @2k={b2k:4.2f} @5k={b5k:4.2f}/10 | union={uniq:2d}/10",
            flush=True,
        )

    comparisons = {}
    for ref in ("random", "dfs", "greedy_curiosity", "bfs_graph", "plain_ppo"):
        d_lines = [a["final"]["lines"] - b["final"]["lines"]
                   for a, b in zip(all_runs["bsg_ppo"], all_runs[ref], strict=True)]
        d_bugs = [a["final"]["bugs"] - b["final"]["bugs"]
                  for a, b in zip(all_runs["bsg_ppo"], all_runs[ref], strict=True)]
        comparisons[f"bsg_ppo_vs_{ref}"] = dict(
            lines=bootstrap_ci(d_lines),
            bugs=bootstrap_ci(d_bugs),
        )

    print("\n=== Paired 95% CIs (bsg_ppo vs baselines, 10 seeds @ 5,000 steps) ===")
    for k, v in comparisons.items():
        dl, db = v["lines"], v["bugs"]
        print(
            f"  {k:28s} | lines={dl['mean']:+6.2f} [{dl['ci95_low']:+6.2f}, {dl['ci95_high']:+6.2f}] (W/T/L={dl['wins']}/{dl['ties']}/{dl['losses']}) | "
            f"bugs={db['mean']:+5.2f} [{db['ci95_low']:+5.2f}, {db['ci95_high']:+5.2f}] (W/T/L={db['wins']}/{db['ties']}/{db['losses']})"
        )

    out = dict(
        seeds=list(SEEDS),
        total_steps=rb.TOTAL_STEPS,
        max_ep_steps=rb.MAX_EP_STEPS,
        elapsed_sec=round(time.time() - t0, 1),
        runs=all_runs,
        comparisons=comparisons,
    )
    (HERE / "gate1_confirm_10seeds_5k.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Done in {out['elapsed_sec']}s -> gate1_confirm_10seeds_5k.json")


if __name__ == "__main__":
    main()
