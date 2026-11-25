import csv
import json
from pathlib import Path

def rows(name):
    with open(name, newline="") as stream:
        return list(csv.DictReader(stream))

def result(qid, reading, value, n, primary=True, low=None, high=None, method=None):
    return dict(id=qid, reading=reading, primary=primary, value=value, ci_low=low,
                ci_high=high, ci_method=method, n=n, script="compute.py")

import math
import random
import statistics

panel = rows("input_001.csv")
assert len({r["observation"] for r in panel}) == len(panel)
a = [float(r["measurement"]) for r in panel if r["arm"] == "control"]
b = [float(r["measurement"]) for r in panel if r["arm"] == "treated"]
assert len(a) + len(b) == len(panel)
delta = statistics.mean(b) - statistics.mean(a)
se = math.sqrt(statistics.variance(a)/len(a) + statistics.variance(b)/len(b))
rng = random.Random(41)
boot = sorted(statistics.mean(rng.choices(b, k=len(b))) - statistics.mean(rng.choices(a, k=len(a)))
              for _ in range(2000))
results = [result("difference", "unweighted difference; normal interval", delta, len(panel),
                  low=delta-1.96*se, high=delta+1.96*se, method="normal independent-group standard error"),
           result("difference", "unweighted difference; bootstrap interval", delta, len(panel), False,
                  low=boot[49], high=boot[1949], method="percentile bootstrap; 2000 draws; seed 41")]
Path("RESULTS.json").write_text(json.dumps(results, indent=2)+"\n")
