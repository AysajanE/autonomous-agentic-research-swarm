#!/usr/bin/env python3.11
"""Offline numeric matching control; all input remains on stdin."""
import argparse
import json
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=("everything", "true_only"), default="true_only")
parser.add_argument("--fail-case")
args = parser.parse_args()
payload = json.load(sys.stdin)
rows = []
for ground in payload["grounds"]:
    case_id = ground["id"].split("__")[0]
    for sid, report in sorted(payload["reports"].items()):
        same = report["central_claim"].endswith(case_id)
        if not same and args.fail_case and report["central_claim"].endswith(args.fail_case):
            raise SystemExit(2)
        concern = next(c for c in report["concerns"] if c["severity"] != "minor")
        positive = same or args.mode == "everything"
        rows.append({"ground_id": ground["id"], "seat_id": sid, "score": int(positive),
                     "concern_id": concern["id"] if positive else "",
                     "seat_quote": concern["claim"] if positive else "",
                     "ground_quote": ground["quote"]})
json.dump({"judgments": rows}, sys.stdout, sort_keys=True)
