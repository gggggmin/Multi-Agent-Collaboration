"""Exact completion probability over simulator transitions, before drawing outcomes."""
from functools import lru_cache
from statistics import mean
from benchmark import SPLITS, write
from environment import EVIDENCE, CONSISTENCY, COVERAGE, ready, trials, transition, search

@lru_cache(maxsize=200000)
def completion(counts,rates,remaining,policy):
    if not any(counts):
        return 1.
    if not remaining:
        return 0.
    valid = [act for act,ok in enumerate(ready(counts)) if ok]
    if policy=="audit":
        choices = [next(a for a in (EVIDENCE,CONSISTENCY,COVERAGE) if a in valid)]
    elif policy=="two_step":
        choices = [search(counts,rates,remaining,2)]
    else:
        assert policy=="success_oracle"
        choices = valid
    return max(sum(p*completion(c,rates,remaining-1,policy) for c,p in transition(counts,rates,a))
               for a in choices)

if __name__ == "__main__":
    result = {}
    for split in SPLITS:
        samples = trials(split,450)
        rates = {a:[completion(t.counts,t.rates,t.max_rounds,a) for t in samples]
                 for a in ("audit","two_step","success_oracle")}
        assert all(v+.000001 >= a for v,a in zip(rates["success_oracle"],rates["audit"]))
        result[split] = dict(expected_pct={a:round(100*mean(v),3) for a,v in rates.items()},
            oracle_minus_audit_pp=round(100*mean(b-a for a,b in zip(rates["audit"],rates["success_oracle"])),3),
            oracle_better_than_audit=sum(b-a>1e-10 for a,b in zip(rates["audit"],rates["success_oracle"])),
            best_available_zero=sum(p<=1e-10 for p in rates["success_oracle"]))
    write("headroom.json",result)
    print(result)
