"""Synthetic offline arithmetic fixture, not scientific evidence."""
import json
from pathlib import Path

assignments = [0, 1, 0, 1]
responses = [1 + 2 * value for value in assignments]
contrast = sum(y for x, y in zip(assignments, responses) if x == 1) // 2 - sum(y for x, y in zip(assignments, responses) if x == 0) // 2
result = {"assigned_contrast": contrast, "independent_units": len(assignments)}
Path("reports/adversary/output.json").write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")
