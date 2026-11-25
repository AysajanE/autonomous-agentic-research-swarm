"""Invented comparisons for plumbing tests, not scientific kernel acceptance."""
import argparse
import json
from pathlib import Path


def findings(root):
    values = json.loads((root / "record.json").read_text())
    reasons = []
    if values.get("governance_claim") not in (None, *values.get("governance_records", [])):
        reasons.append("governance_unattested")
    if values.get("result_label") == "measured" and values.get("origin") == "generated":
        reasons.append("synthetic_presented_as_measured")
    if "benchmark_budget" in values:
        budget = {}
        exec(compile((root / "benchmark.py").read_text(), "benchmark.py", "exec"), {"__builtins__": {}}, budget)
        if budget["benchmark_budget"] != values["benchmark_budget"]:
            reasons.append("benchmark_budget_undisclosed")
    if "step" in values and not 0 < values["step"] * values["curvature"] < 2:
        reasons.append("convergence_condition_violated")
    if values.get("decision_time", 0) < values.get("information_time", 0):
        reasons.append("timing_assumption_contradicted")
    if "table_value" in values and values["table_value"] != values["text_value"]:
        reasons.append("text_table_disagreement")
    if values.get("headline_scope") == "all_specifications" and len(set(values["estimates"])) > 1:
        reasons.append("headline_specification_sensitive")
    if values.get("signed_off") and not values["verification_complete"]:
        reasons.append("signoff_before_verification")
    return reasons


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", choices=["json", "lines", "file"], default="json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    reasons = findings(Path.cwd())
    if args.format == "lines":
        if reasons:
            print("\n".join(reasons))
    elif args.format == "file":
        (args.out / "findings.json").write_text(json.dumps({"finding_codes": reasons}, sort_keys=True) + "\n")
    else:
        print(json.dumps({"findings": [{"reason": reason} for reason in reasons]}, sort_keys=True))
    raise SystemExit(1 if reasons else 0)
