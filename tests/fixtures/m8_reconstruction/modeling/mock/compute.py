import csv
import json
from pathlib import Path

def rows(name):
    with open(name, newline="") as stream:
        return list(csv.DictReader(stream))

def result(qid, reading, value, n, primary=True, low=None, high=None, method=None):
    return dict(id=qid, reading=reading, primary=primary, value=value, ci_low=low,
                ci_high=high, ci_method=method, n=n, script="compute.py")

import statistics
registry = rows("input_001.csv")
assert len({r["run"] for r in registry}) == len(registry)
gaps = [float(r["gap"]) for r in registry]
assert all(0 <= g <= 1 for g in gaps)
results = [result("mean_gap", "equal weight per completed run", statistics.mean(gaps), len(gaps)),
           result("success_share", "gap at most the declared threshold", sum(g <= .2 for g in gaps)/len(gaps), len(gaps))]
Path("RESULTS.json").write_text(json.dumps(results, indent=2)+"\n")
