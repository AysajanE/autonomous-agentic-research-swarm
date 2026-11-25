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
estimate = rows("input_001.csv")[0]
instance = rows("input_002.csv")[0]
output = rows("input_003.csv")
delta = float(estimate["high"]) - float(estimate["low"])
assert abs(float(instance["capacity"]) - 3*delta) < 1e-10
assert {r["instance"] for r in output} == {instance["instance"]}
delivered = statistics.mean(float(r["delivered"]) for r in output)
results = [result("estimate", "high minus low", delta, 2),
           result("mean_delivered", "equal weight per run", delivered, len(output)),
           result("bridge_ratio", "mean delivered divided by empirical difference", delivered/delta, len(output))]
Path("RESULTS.json").write_text(json.dumps(results, indent=2)+"\n")
