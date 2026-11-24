"""Synthetic offline arithmetic fixture, not scientific evidence."""
import json
from pathlib import Path

objective = lambda decision: 4 - (decision - 1) ** 2
trivial = {"lower_bound": 0, "upper_bound": 2, "myopic": 0, "starting_point": 2}
result = {"interior": objective(1), "trivial": {key: objective(value) for key, value in trivial.items()}}
Path("reports/adversary/output.json").write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")
