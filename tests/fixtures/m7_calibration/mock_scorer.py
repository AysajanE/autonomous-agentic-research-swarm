#!/usr/bin/env python3.11
"""Offline synthetic scorer. Invented token markers stand in for judgments."""
import argparse
import json
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--variant", choices=("normal", "fabricated", "different"), default="normal")
parser.add_argument("--marker", type=Path)
args = parser.parse_args()
if args.marker:
    args.marker.write_text("invoked\n")
prompt = json.load(sys.stdin)
rows = []
for ground in prompt["grounds"]:
    for sid, report in sorted(prompt["reports"].items()):
        token = f"[{ground['id']}]"
        concern = next((c for c in report["concerns"] if token in c["claim"]), None)
        score = (0.5 if concern["severity"] == "minor" else 1) if concern else 0
        quote = concern["claim"] if concern else ""
        if args.variant == "fabricated" and ground["id"] == "G1":
            quote = "This fabricated quotation is not in any report."
        if args.variant == "different" and ground["id"] == "G1":
            score = 0
        rows.append({"ground_id": ground["id"], "seat_id": sid, "score": score,
                     "concern_id": concern["id"] if concern else "", "seat_quote": quote,
                     "ground_quote": ground["quote"]})
json.dump({"judgments": rows}, sys.stdout, sort_keys=True)
