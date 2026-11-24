"""Synthetic offline arithmetic fixture, not scientific evidence."""
import json
from pathlib import Path

parameters = [1, 2, 3]
contrasts = [2 * parameter for parameter in parameters]
result = {"contrasts": contrasts, "minimum": min(contrasts)}
Path("reports/adversary/output.json").write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")
