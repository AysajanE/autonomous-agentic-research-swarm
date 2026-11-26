#!/usr/bin/env python3.11
"""Private, protocol-bound analysis of journaled calibration evidence."""
from __future__ import annotations

import argparse
from datetime import date
import fcntl
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import calibration as cal


DEFINITIONS = {1: {
    "cases": "Unless stated otherwise a measure uses the rows of the latest journaled score of the protocol whose split is test and that are not unscorable.",
    "severity_weights": "Severity weights are fatal 1, major 0.5 and minor 0.",
    "evidence_severity": "The evidence_severity index sums severity weights for identification_causal_inference, data_measurement, robustness_inference and theory_model concerns per counted seat, then averages within each vendor with a counted seat and equally across those vendors.",
    "contribution_severity": "The contribution_severity index sums severity weights for contribution_novelty, relevance_generalizability and fit_scope concerns per counted seat, then averages within each vendor with a counted seat and equally across those vendors.",
    "top_three_severity": "The top_three_severity index is the mean severity weight of a counted seat's three top concerns, averaged within each vendor with a counted seat and equally across those vendors.",
    "rejection_probability": "For decision protocols only, rejection_probability is the row's pooled probability of the outcome group rejection.",
    "criterion": "The criterion grade:<dimension> ranks the case's level on that scale lowest first, while decision_group ranks rejection below every other group, and the prediction is always that a higher index goes with a lower rank.",
    "concordance": "Over unordered pairs of cases with different criterion ranks, score 1 when the lower-ranked case has the higher index, 0.5 when their indices are equal and 0 otherwise, and take the mean, undefined when there is no such pair.",
    "permutation": "List cases by id and, for k from 1 to permutations, order them by the hexadecimal sha256 of the UTF-8 bytes of <seed>:<k>:<case_id>, hand index values taken in id order to cases in that order, and set p to (1 + the number of permutations with concordance at least the observed one) / (permutations + 1).",
    "discrimination": "Discrimination passes if and only if the case count is at least min_cases, concordance is defined and at least concordance_min and p is at most p_max, otherwise failing with the first applicable reason insufficient_cases, no_informative_pairs, below_minimum or not_significant.",
    "decoy": "Order fault-finding-eligible cases by sha256 of <seed>:<case_id> and rotate their keys one position forward with wraparound, call every protocol scoring pass with scorer_payload(decoy key, this case's counted reports), verify against the decoy key and compute counted scores and decisive recall exactly as the core does, and pass decoy if and only if at least min_cases and at least two eligible cases have mean true decisive recall minus mean decoy decisive recall at least margin_min, with no payload field identifying a decoy.",
    "ranked_probability_score": "For levels 1 to K, cumulative probabilities F_1 through F_(K-1) and realised level l, ranked probability score is the sum over k of (F_k - 1[l <= k]) squared, lower is better, and skill is the base-rate score minus the forecast score.",
    "base_rate_shift": "From training cases set B_k = (count at or below level k + 0.5) / (n + 1), m to the mean index and F_k = sigmoid(logit(B_k) + b (x - m)), choosing b by 200 ternary-search iterations on [-20, 20] to maximise the sum of ln(max(1e-15, F_l - F_(l-1))) minus penalty / 2 times b squared, so b = 0 gives the base rates.",
    "leave_one_out": "Forecast each case from a base-rate-shift map fitted on the others, record mean score, mean base-rate score, mean skill, every fold's b and the map fitted on all cases, and label it diagnostic with no verdict.",
    "frozen_map": "For a protocol-frozen map giving dimension, index, levels, cumulative_base, mean_index, slope and source protocol hash, forecast every case from that map against cumulative_base alone and pass grade_forecast if and only if at least min_cases are scored and mean skill is strictly positive and at least skill_min, requiring a different frozen source protocol with no case shared with this protocol or refusing frozen_map_not_held_out."
}}

WEIGHTS = {"fatal": 1, "major": .5, "minor": 0}
CATEGORIES = {
    "evidence_severity": {"identification_causal_inference", "data_measurement", "robustness_inference", "theory_model"},
    "contribution_severity": {"contribution_novelty", "relevance_generalizability", "fit_scope"},
}
INDICES = {*CATEGORIES, "top_three_severity", "rejection_probability"}
MODES = ("empirical", "modeling", "hybrid")
LIMITS = (
    "Every figure is an exact function of journaled evidence under definitions frozen in the protocol; "
    "this prevents choosing a statistic after seeing results through this tool. Small samples still have "
    "low power: counts and informative pairs accompany verdicts, and a pass on twenty cases is coarse. "
    "The decoy control measures generic or lenient matches; it does not establish that true-key matches "
    "are correct. Severity is one preregistered summary; a failed discrimination test concerns that "
    "summary, not every possible summary. Leave-one-out figures describe these cases and are diagnostic, "
    "never a forecast test. Research-mode figures and descriptive recall tables carry no verdict. "
    "Fixture evidence establishes mechanics only."
)


def average(values):
    values = list(values)
    return cal.mean(values) if values else None


def definitions(analysis):
    cal.require(isinstance(analysis, dict) and type(analysis.get("version")) is int
                and analysis["version"] in DEFINITIONS
                and analysis.get("definitions") == DEFINITIONS[analysis["version"]],
                "analysis_definition_mismatch")


def parameters(protocol):
    analysis = protocol.get("analysis")
    definitions(analysis)
    p = analysis.get("parameters")
    cal.require(isinstance(p, dict) and set(p) == {
        "discrimination", "secondary", "decoy", "base_rate_shift", "frozen_map",
        "grade_forecast", "training_cutoff_assumed"}, "invalid_analysis_parameters")

    def number(v, low=-math.inf, high=math.inf):
        return cal.panel.finite_number(v) and low <= v <= high

    def integer(v, low):
        return type(v) is int and v >= low

    def index(v):
        return v in INDICES and (v != "rejection_probability" or protocol["outcome_kind"] == "decision")

    def pair(v):
        if not isinstance(v, dict) or not isinstance(v.get("criterion"), str) or not index(v.get("index")):
            return False
        c = v["criterion"]
        return (c == "decision_group" and protocol["outcome_kind"] == "decision" or
                c.startswith("grade:") and c[6:] in protocol.get("graded", {}).get("scales", {}))

    d = p["discrimination"]
    cal.require(pair(d) and set(d) == {"criterion", "index", "concordance_min", "p_max", "permutations", "seed", "min_cases"}
                and number(d["concordance_min"], 0, 1) and number(d["p_max"], 0, 1)
                and integer(d["min_cases"], 1) and integer(d["permutations"], 1)
                and isinstance(d["seed"], str), "invalid_analysis_parameters")
    cal.require(isinstance(p["secondary"], list) and all(pair(s) and set(s) == {"criterion", "index"}
                for s in p["secondary"]), "invalid_analysis_parameters")
    decoy = p["decoy"]
    cal.require(decoy is None or isinstance(decoy, dict) and set(decoy) == {"seed", "margin_min", "min_cases"}
                and isinstance(decoy["seed"], str) and number(decoy["margin_min"], 0, 1) and decoy["margin_min"] > 0
                and integer(decoy["min_cases"], 1), "invalid_analysis_parameters")
    b = p["base_rate_shift"]
    cal.require(b is None or isinstance(b, dict) and set(b) == {"dimension", "index", "penalty"}
                and b["dimension"] in protocol.get("graded", {}).get("scales", {})
                and index(b["index"]) and number(b["penalty"], 0) and b["penalty"] > 0, "invalid_analysis_parameters")
    f, g = p["frozen_map"], p["grade_forecast"]
    cal.require((f is None) == (g is None), "invalid_analysis_parameters")
    if f is not None:
        cal.require(isinstance(f, dict) and set(f) == {"dimension", "index", "levels", "cumulative_base",
                    "mean_index", "slope", "protocol_sha256"} and index(f["index"])
                    and f["dimension"] in protocol.get("graded", {}).get("scales", {})
                    and f["levels"] == protocol["graded"]["scales"][f["dimension"]]
                    and len(f["levels"]) >= 2 and isinstance(f["cumulative_base"], list)
                    and len(f["cumulative_base"]) == len(f["levels"]) - 1
                    and all(number(x, 0, 1) and 0 < x < 1 for x in f["cumulative_base"])
                    and all(a <= b for a, b in zip(f["cumulative_base"], f["cumulative_base"][1:]))
                    and number(f["mean_index"]) and number(f["slope"])
                    and isinstance(f["protocol_sha256"], str) and len(f["protocol_sha256"]) == 64
                    and isinstance(g, dict) and set(g) == {"skill_min", "min_cases"}
                    and number(g["skill_min"]) and integer(g["min_cases"], 1), "invalid_analysis_parameters")
    if p["training_cutoff_assumed"] is not None:
        date.fromisoformat(p["training_cutoff_assumed"])
    return p


def load(corpus, protocol_path):
    # Check definitions even when editing them would also break the freeze hash.
    definitions(cal.read(corpus.private(protocol_path)).get("analysis"))
    protocol, h, frozen = cal.load_protocol(corpus, protocol_path)
    cal.require(protocol["schema_version"] == 2, "analysis_requires_v2")
    p = parameters(protocol)
    cal.require(protocol["scoring"]["scorers_sha256"] == cal.digest(cal.SCORERS.read_bytes()), "scorers_changed")
    events = corpus.events()
    completed = [e for e in events if e["event"] == "score_complete" and e["protocol_sha256"] == h]
    cal.require(bool(completed), "scores_stale")
    latest = completed[-1]
    # The core permits numeric scores outside the corpus, but never inside git.
    path = cal.outside(latest["path"])
    scores, _ = cal.load_scores(corpus, path.parent)
    cal.require(scores["protocol_sha256"] == h and cal.digest(cal.canonical(scores)) == latest["sha256"]
                and scores["judge_complete_sha256"] == [e["event_sha256"] for e in events
                    if e["event"] == "judge_complete" and e["protocol_sha256"] == h], "scores_stale")
    return protocol, h, frozen, p, scores, latest


def eligible(row):
    return row["split"] == "test" and not row["unscorable"]


def fault_rows(scores):
    return [r for r in scores["cases"] if eligible(r)
            and r["consensus"]["ground_recall"]["pooled"]["decisive"] is not None]


def controls(protocol, decoy="fail"):
    return {**{name: "fail" for name in protocol["controls"]["required"]}, "decoy": decoy}


def evidence(corpus, protocol, row):
    h = cal.protocol_hash(protocol)
    bound = [e for e in corpus.events() if e["event"] == "run_bound" and e["protocol_sha256"] == h
             and e["case_id"] == row["case_id"]]
    cal.require(len(bound) == 1 and bound[0]["run_sha256"] == row["run_sha256"], "analysis_run_mismatch")
    case, key, seats, _, reports, _, _ = cal.prepare_run(corpus, protocol, row["case_id"],
                                                       corpus.private(bound[0]["run_path"]))
    cal.require(seats == row["counted_seats"], "analysis_run_mismatch")
    return case, key, seats, reports


def severity_indices(seats, reports):
    by_vendor = {}
    for seat in seats:
        report = reports[seat["seat"]]
        weights = {c["id"]: WEIGHTS[c["severity"]] for c in report["concerns"]}
        values = {name: math.fsum(WEIGHTS[c["severity"]] for c in report["concerns"] if c["category"] in cats)
                  for name, cats in CATEGORIES.items()}
        values["top_three_severity"] = cal.mean(weights[cid] for cid in report["top_three_concern_ids"])
        by_vendor.setdefault(seat["vendor"], []).append(values)
    return {name: average(cal.mean(v[name] for v in votes) for votes in by_vendor.values())
            for name in (*CATEGORIES, "top_three_severity")}


def concordance(points):
    total, count = 0, 0
    for i, left in enumerate(points):
        for right in points[i + 1:]:
            if left["rank"] == right["rank"]:
                continue
            low, high = sorted((left, right), key=lambda x: x["rank"])
            total += 1 if low["index"] > high["index"] else .5 if low["index"] == high["index"] else 0
            count += 1
    return (total / count if count else None), count


def permutation_orders(ids, seed, permutations):
    ids = sorted(ids)
    return [sorted(ids, key=lambda cid: cal.digest(f"{seed}:{k}:{cid}".encode("utf-8")))
            for k in range(1, permutations + 1)]


def permutation_p(points, seed, permutations):
    observed, _ = concordance(points)
    if observed is None:
        return None
    ordered = sorted(points, key=lambda p: p["case_id"])
    exceed = 0
    for order in permutation_orders([p["case_id"] for p in ordered], seed, permutations):
        assignment = {cid: p["index"] for cid, p in zip(order, ordered)}
        permuted = [{**p, "index": assignment[p["case_id"]]} for p in ordered]
        exceed += concordance(permuted)[0] >= observed
    return (1 + exceed) / (permutations + 1)


def discrimination(points, spec, verdict=True):
    value, count = concordance(points)
    p = permutation_p(points, spec["seed"], spec["permutations"])
    result = {"criterion": spec["criterion"], "index": spec["index"], "cases": points,
              "count": len(points), "informative_pairs": count, "concordance": value, "p": p,
              "permutations": spec["permutations"], "seed": spec["seed"]}
    if verdict:
        reason = ("insufficient_cases" if len(points) < spec["min_cases"] else
                  "no_informative_pairs" if value is None else
                  "below_minimum" if value < spec["concordance_min"] else
                  "not_significant" if p > spec["p_max"] else None)
        result.update(bar={k: spec[k] for k in ("min_cases", "concordance_min", "p_max")},
                      verdict="fail" if reason else "pass", reason=reason)
    return result


def decoy_assignment(ids, seed):
    order = sorted(ids, key=lambda cid: cal.digest(f"{seed}:{cid}".encode("utf-8")))
    return {cid: order[(i + 1) % len(order)] for i, cid in enumerate(order)} if len(order) >= 2 else {}


def pair_events(corpus, h, cid, label):
    return [e for e in corpus.events() if e["event"].startswith("decoy_") and e.get("protocol_sha256") == h
            and e.get("case_id") == cid and e.get("pass") == label]


def pair_attempts(events):
    not_launched = {e["start_sequence"] for e in events
                    if e["event"] == "decoy_end" and e.get("launched") is False}
    # An interrupted start or old record has no proof of a pre-launch refusal.
    return sum(e["event"] == "decoy_start" and e["sequence"] not in not_launched for e in events)


def pair_state(events):
    if any(e["event"] == "decoy_complete" for e in events):
        return "complete"
    return "failed" if pair_attempts(events) >= 2 else "incomplete"


def scorers(protocol):
    cal.require(protocol["scoring"]["scorers_sha256"] == cal.digest(cal.SCORERS.read_bytes()), "scorers_changed")
    registry = cal.read(cal.SCORERS)
    result = {}
    for p in protocol["scoring"]["passes"]:
        s = dict(registry[p["scorer"]])
        s["provider"] = cal.scorer_provider(s)
        blind = s.get("kind") == "panel_backend"
        argv = [] if blind else [a.replace("{python}", sys.executable).replace("{repo}", str(cal.ROOT)) for a in s["argv"]]
        cal.require(blind or bool(argv), "invalid_scorer_argv")
        cal.require(type(s.get("fixture", False)) is bool and cal.panel.finite_number(s["timeout_seconds"])
                    and s["timeout_seconds"] > 0, "invalid_scorer_configuration")
        backend = s.get("backend") or next((b for b, vendor in cal.panel.PROVIDERS.items() if vendor == s["provider"]), None)
        cal.require(not any(k in os.environ for k in cal.panel.ROUTING_OVERRIDES.get(backend, ())), "provider_routing_override")
        if blind:
            models = cal.read(cal.panel.VENUES / "models.json")
            alias, effort = s.get("model_alias"), s.get("effort")
            cal.require(alias in models[backend]["aliases"] and (effort is None or effort in models[backend]["efforts"])
                        and (backend not in ("codex", "grok") or alias == "default")
                        and (backend != "codex" or effort is None) and (backend != "grok" or effort is not None),
                        "invalid_scorer_setting")
        binary = (os.environ.get("GROK_BIN") or "grok") if blind and backend == "grok" else backend if blind else argv[0]
        cal.require(shutil.which(binary) is not None, "scorer_unavailable")
        result[p["label"]] = (p["scorer"], s, argv)
    return result


def call_decoy(corpus, protocol, row, decoy_id, key, reports, label, scorer_id, scorer, argv, attempt):
    h = cal.protocol_hash(protocol)
    home = corpus.private(corpus.path / "analysis" / protocol["id"] / "decoy" / row["case_id"] / label / str(attempt))
    payload = cal.scorer_payload(key, reports)
    prompt = cal.canonical(payload)
    if home.exists():
        cal.require(home.is_dir() and {p.name for p in home.iterdir()} == {"prompt.json"}
                    and cal.read(corpus.private(home / "prompt.json")) == payload, "decoy_output_exists")
    fields = {"protocol_sha256": h, "case_id": row["case_id"], "decoy_case_id": decoy_id,
              "pass": label, "scorer": scorer_id, "provider": scorer["provider"],
              "fixture": scorer.get("fixture", False), "run_sha256": row["run_sha256"],
              "attempt": attempt, "prompt_sha256": cal.digest(prompt), "output_sha256": None,
              "controls": controls(protocol)}
    start = corpus.journal("decoy_start", **fields)
    cal.write(home / "prompt.json", payload)
    output, stderr, exit_status, status = b"", b"", None, "completed"
    blind_meta = None
    launched = False
    judgments, discarded = [], []
    try:
        if scorer.get("kind") == "panel_backend":
            text, blind_meta = cal.blind_call(scorer["backend"], scorer["model_alias"], scorer["effort"],
                                             prompt.decode(), scorer["timeout_seconds"], home / "blind")
            output, exit_status = text.encode(), 0
            launched = True
        else:
            with tempfile.TemporaryDirectory(prefix="calibration-scorer-") as cwd:
                env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(Path(cwd).parent), PYTHONDONTWRITEBYTECODE="1")
                child = subprocess.run(argv, input=prompt, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       cwd=cwd, env=env, timeout=scorer["timeout_seconds"], check=False)
                launched = True
            output, stderr, exit_status = child.stdout, child.stderr, child.returncode
            cal.require(exit_status == 0, "scorer_failed")
        judgments, discarded = cal.verify_judgments(cal.judgment_json(output.decode()), key, reports)
    except subprocess.TimeoutExpired as exc:
        output, stderr, status = exc.stdout or b"", exc.stderr or b"", "scorer_timeout"
        launched = True
    except (cal.Refusal, OSError, ValueError, KeyError, TypeError, UnicodeError) as exc:
        # Only fixed core error codes may cross the evidence boundary.
        status = str(exc) if isinstance(exc, cal.Refusal) else "invalid_scorer_output_or_io"
        if scorer.get("kind") == "panel_backend" and (home / "blind/meta.json").exists():
            blind_meta = cal.read(corpus.private(home / "blind/meta.json"))
            # Empty argv is the core's record of refusing before invocation.
            launched = bool(blind_meta["argv"])
    for name, data in (("output.txt", output), ("stderr.txt", stderr)):
        path = corpus.private(home / name)
        path.write_bytes(data)
        path.chmod(0o600)
    fields.update(output_sha256=cal.digest(output), start_sequence=start["sequence"])
    corpus.journal("decoy_end", **fields, exit_status=exit_status, status=status, launched=launched)
    if status != "completed":
        return
    record = {**fields, "judgments": judgments, "discarded": discarded}
    if blind_meta is not None:
        record["blind_meta_sha256"] = cal.digest(cal.canonical(blind_meta))
    cal.write(home / "judgments.json", record)
    corpus.journal("decoy_complete", **fields, path=str(home / "judgments.json"), sha256=cal.digest(cal.canonical(record)))


def decoy_run(corpus, protocol_path):
    protocol, h, _, p, scores, _ = load(corpus, protocol_path)
    cal.require(p["decoy"] is not None, "decoy_not_requested")
    rows = fault_rows(scores)
    assignment = decoy_assignment([r["case_id"] for r in rows], p["decoy"]["seed"])
    configs = scorers(protocol)
    # All pairs, including later pairs, are checked before any call or journal write.
    cases = {r["case_id"]: corpus.case(r["case_id"])[0] for r in rows}
    for cid, did in assignment.items():
        for _, s, _ in configs.values():
            cal.require(s["provider"] in cases[did]["providers_allowed"]["decision"]
                        and s["provider"] in cases[cid]["providers_allowed"]["manuscript"], "provider_not_allowed")
    loaded = {r["case_id"]: evidence(corpus, protocol, r) for r in rows} if assignment else {}
    for row in rows:
        cid = row["case_id"]
        if cid not in assignment:
            continue
        did = assignment[cid]
        for label, (sid, s, argv) in configs.items():
            events = pair_events(corpus, h, cid, label)
            if pair_state(events) != "incomplete":
                continue
            attempt = 1 + sum(e["event"] == "decoy_start" for e in events)
            call_decoy(corpus, protocol, row, did, loaded[did][1], loaded[cid][3], label, sid, s, argv, attempt)
    pairs = []
    for cid, did in sorted(assignment.items()):
        for label in sorted(configs):
            events = pair_events(corpus, h, cid, label)
            ends = [e for e in events if e["event"] == "decoy_end"]
            state = pair_state(events)
            pairs.append({"case_id": cid, "decoy_case_id": did, "pass": label, "status": state,
                          "last_end_status": ends[-1]["status"] if ends else None,
                          "attempts_remaining": max(0, 2 - pair_attempts(events)) if state == "incomplete" else 0})
    return {"pairs": pairs}


def read_decoy(corpus, protocol, row, decoy_id, key, reports, label):
    events = pair_events(corpus, cal.protocol_hash(protocol), row["case_id"], label)
    complete = [e for e in events if e["event"] == "decoy_complete"]
    cal.require(len(complete) == 1, "decoy_binding_mismatch")
    event = complete[0]
    starts = [e for e in events if e["event"] == "decoy_start" and e["sequence"] == event["start_sequence"]]
    ends = [e for e in events if e["event"] == "decoy_end" and e["start_sequence"] == event["start_sequence"]]
    cal.require(len(starts) == len(ends) == 1 and ends[0]["status"] == "completed" and ends[0]["exit_status"] == 0,
                "decoy_binding_mismatch")
    path = corpus.private(event["path"])
    expected_home = corpus.private(corpus.path / "analysis" / protocol["id"] / "decoy")
    cal.require(path.is_relative_to(expected_home), "decoy_binding_mismatch")
    record = cal.read(path)
    output = corpus.private(path.parent / "output.txt").read_bytes()
    payload = cal.read(corpus.private(path.parent / "prompt.json"))
    cal.require(cal.digest(cal.canonical(record)) == event["sha256"]
                and payload == cal.scorer_payload(key, reports), "decoy_binding_mismatch")
    for field in ("protocol_sha256", "case_id", "decoy_case_id", "pass", "scorer", "provider", "fixture",
                  "attempt", "run_sha256", "prompt_sha256", "controls"):
        cal.require(record[field] == event[field] == starts[0][field] == ends[0][field], "decoy_binding_mismatch")
    expected = next(p["scorer"] for p in protocol["scoring"]["passes"] if p["label"] == label)
    scorer = cal.read(cal.SCORERS)[expected]
    cal.require(record["decoy_case_id"] == decoy_id and record["run_sha256"] == row["run_sha256"]
                and record["scorer"] == expected and record["provider"] == cal.scorer_provider(scorer)
                and record["fixture"] == scorer.get("fixture", False)
                and cal.digest(output) == record["output_sha256"] == ends[0]["output_sha256"] == event["output_sha256"]
                and cal.digest(cal.canonical(payload)) == record["prompt_sha256"], "decoy_binding_mismatch")
    if "blind_meta_sha256" in record:
        meta = cal.read(corpus.private(path.parent / "blind/meta.json"))
        cal.require(cal.digest(cal.canonical(meta)) == record["blind_meta_sha256"] and meta["status"] == "completed"
                    and meta["prompt_sha256"] == record["prompt_sha256"]
                    and cal.digest(corpus.private(path.parent / "blind/raw.txt").read_bytes()) == meta["output_sha256"]
                    and corpus.private(path.parent / "blind/output.txt").read_bytes() == output, "decoy_binding_mismatch")
    judgments, discarded = cal.verify_judgments(cal.judgment_json(output.decode()), key, reports)
    cal.require(judgments == record["judgments"] and discarded == record["discarded"], "decoy_replay_mismatch")
    return record


def decoy_measure(corpus, protocol, scores, spec, loaded):
    rows = fault_rows(scores)
    assignment = decoy_assignment([r["case_id"] for r in rows], spec["seed"])
    cases, failed = [], []
    for row in rows:
        cid = row["case_id"]
        records = {}
        if cid in assignment:
            did = assignment[cid]
            for p in protocol["scoring"]["passes"]:
                state = pair_state(pair_events(corpus, cal.protocol_hash(protocol), cid, p["label"]))
                cal.require(state != "incomplete", "decoy_incomplete")
                if state == "failed":
                    failed.append({"case_id": cid, "pass": p["label"]})
                else:
                    records[p["label"]] = read_decoy(corpus, protocol, row, did, loaded[did][1], loaded[cid][3], p["label"])
            if len(records) == len(protocol["scoring"]["passes"]):
                _, _, seats, reports = loaded[cid]
                key = loaded[did][1]
                counted = cal.counted_scores(records, seats, key, protocol["scoring"]["min_cross_vendor_judges"])
                recall = cal.measures_v2(counted, key, seats, reports, records=records)["ground_recall"]["pooled"]["decisive"]
            else:
                recall = None
        else:
            recall = None
        cases.append({"case_id": cid, "decoy_case_id": assignment.get(cid), "research_mode": row["research_mode"],
                      "true_decisive_recall": row["consensus"]["ground_recall"]["pooled"]["decisive"],
                      "decoy_decisive_recall": recall})

    def figures(members):
        true = average(c["true_decisive_recall"] for c in members)
        decoy = average(c["decoy_decisive_recall"] for c in members) if members and all(c["decoy_decisive_recall"] is not None for c in members) else None
        return {"cases": members, "count": len(members), "informative_pairs": None,
                "true_decisive_recall": true, "decoy_decisive_recall": decoy,
                "margin": true - decoy if true is not None and decoy is not None else None}
    result = figures(cases)
    reason = ("decoy_call_failed" if failed else "insufficient_cases" if len(cases) < max(2, spec["min_cases"])
              else "below_minimum" if result["margin"] < spec["margin_min"] else None)
    result.update(bar={"min_cases": max(2, spec["min_cases"]), "margin_min": spec["margin_min"]},
                  seed=spec["seed"], verdict="fail" if reason else "pass", reason=reason, failed_pairs=failed,
                  by_research_mode={mode: figures([c for c in cases if c["research_mode"] == mode]) for mode in MODES})
    return result


def ranked_probability_score(cumulative, level):
    return math.fsum((f - int(level <= k)) ** 2 for k, f in enumerate(cumulative, 1))


def forecast(mapping, x):
    if mapping["slope"] == 0 or x == mapping["mean_index"]:
        return list(mapping["cumulative_base"])
    return [cal.sigmoid(math.log(b) - math.log1p(-b) + mapping["slope"] * (x - mapping["mean_index"]))
            for b in mapping["cumulative_base"]]


def fit_map(points, levels, penalty):
    cal.require(bool(points), "empty_training_set")
    cal.require(cal.panel.finite_number(penalty) and penalty > 0, "invalid_analysis_parameters")
    base = [(sum(p["rank"] <= k for p in points) + .5) / (len(points) + 1) for k in range(1, len(levels))]
    mapping = {"levels": levels, "cumulative_base": base, "mean_index": cal.mean(p["index"] for p in points), "slope": 0.0}

    def objective(b):
        total = []
        for point in points:
            f = [0, *forecast({**mapping, "slope": b}, point["index"]), 1]
            l = point["rank"]
            total.append(math.log(max(1e-15, f[l] - f[l - 1])))
        return math.fsum(total) - penalty / 2 * b * b
    low, high = -20.0, 20.0
    for _ in range(200):
        left, right = low + (high - low) / 3, high - (high - low) / 3
        left_value, right_value = objective(left), objective(right)
        if left_value < right_value:
            low = left
        elif left_value > right_value:
            high = right
        elif left > 0:
            high = right
        elif right < 0:
            low = left
        else:
            low, high = left, right
    mapping["slope"] = max((0.0, (low + high) / 2), key=lambda b: (objective(b), -abs(b)))
    return mapping


def forecast_scores(points, mapping):
    cases = []
    for p in points:
        cumulative = forecast(mapping, p["index"])
        score = ranked_probability_score(cumulative, p["rank"])
        base = ranked_probability_score(mapping["cumulative_base"], p["rank"])
        cases.append({**p, "cumulative_forecast": cumulative, "score": score, "base_rate_score": base, "skill": base - score})
    return cases


def forecast_figures(cases):
    return {"cases": cases, "count": len(cases), "informative_pairs": concordance(cases)[1],
            "mean_score": average(c["score"] for c in cases),
            "mean_base_rate_score": average(c["base_rate_score"] for c in cases), "mean_skill": average(c["skill"] for c in cases)}


def leave_one_out(points, levels, penalty):
    cases = []
    if len(points) >= 2:
        for p in points:
            mapping = fit_map([q for q in points if q["case_id"] != p["case_id"]], levels, penalty)
            cases.append({**forecast_scores([p], mapping)[0], "map": mapping})
    result = forecast_figures(cases)
    result.update(label="diagnostic", input_count=len(points), input_cases=points, penalty=penalty,
                  reason="insufficient_cases" if len(points) < 2 else None,
                  fitted_map=fit_map(points, levels, penalty) if points else None,
                  by_research_mode={mode: forecast_figures([c for c in cases if c["research_mode"] == mode]) for mode in MODES})
    return result


def check_held_out(corpus, protocol, mapping):
    source_hash = mapping["protocol_sha256"]
    events = [e for e in corpus.events() if e["event"] == "freeze" and e["protocol_sha256"] == source_hash]
    cal.require(source_hash != cal.protocol_hash(protocol) and len(events) == 1, "frozen_map_not_held_out")
    source, _, _ = cal.load_protocol(corpus, corpus.private(events[0]["protocol_path"]))
    cal.require(not ({c["case_id"] for c in protocol["cases"]} & {c["case_id"] for c in source["cases"]}),
                "frozen_map_not_held_out")
    for event in corpus.events():
        if event["event"] != "analysis_complete" or event.get("protocol_sha256") != source_hash:
            continue
        try:
            path = corpus.private(event["path"])
            record = cal.read(path)
            cal.validate(record, "calibration_analysis")
            fit = record["base_rate_shift"]
            if (cal.digest(path.read_bytes()) == event["sha256"] and record["protocol_sha256"] == source_hash
                    and record["score_sha256"] == event["score_sha256"] and fit is not None
                    and fit["dimension"] == mapping["dimension"] and fit["index"] == mapping["index"]
                    and fit["fitted_map"] == {k: mapping[k] for k in ("levels", "cumulative_base", "mean_index", "slope")}):
                return record
        except (cal.Refusal, OSError, ValueError, KeyError, TypeError):
            continue
    raise cal.Refusal("frozen_map_unverified")


def frozen_forecast(points, mapping, bar):
    cases = forecast_scores(points, mapping)
    result = forecast_figures(cases)
    reason = ("insufficient_cases" if len(cases) < bar["min_cases"] else
              "no_positive_skill" if result["mean_skill"] <= 0 else
              "below_minimum" if result["mean_skill"] < bar["skill_min"] else None)
    result.update(label="test", map=mapping, bar=bar, verdict="fail" if reason else "pass", reason=reason,
                  by_research_mode={mode: forecast_figures([c for c in cases if c["research_mode"] == mode]) for mode in MODES})
    return result


def recall_tables(rows, loaded, cutoff):
    def summary(members):
        return {"cases": sorted(r["case_id"] for r, _ in members), "count": len(members),
                "decisive_count": sum(recall["decisive"] is not None for _, recall in members),
                "all_count": sum(recall["all"] is not None for _, recall in members),
                "decisive_recall": average(recall["decisive"] for _, recall in members if recall["decisive"] is not None),
                "all_recall": average(recall["all"] for _, recall in members if recall["all"] is not None)}
    vendor, public = {}, {"before": [], "on_or_after": [], "unknown": []}
    for row in rows:
        if row["consensus"]["ground_recall"]["pooled"]["all"] is None:
            continue
        cid = row["case_id"]
        preparer = row["key_preparation"]["vendor"] or "manual"
        for seat_vendor, recall in row["consensus"]["ground_recall"]["per_vendor"].items():
            vendor.setdefault((preparer, seat_vendor), []).append((row, recall))
        since = loaded[cid][0].get("source", {}).get("manuscript_public_since")
        group = "unknown" if cutoff is None or since is None else "before" if date.fromisoformat(since) < date.fromisoformat(cutoff) else "on_or_after"
        public[group].append((row, row["consensus"]["ground_recall"]["pooled"]))
    return {"by_key_preparer_and_seat_vendor": [{"key_preparer_vendor": prep, "seat_vendor": seat, **summary(members)}
                for (prep, seat), members in sorted(vendor.items())],
            "by_public_before_cutoff": {"training_cutoff_assumed": cutoff,
                "groups": {group: summary(members) for group, members in public.items()}}}


def analyze(corpus, protocol_path, out):
    protocol, h, _, p, scores, latest = load(corpus, protocol_path)
    cal.require(not any(e["event"] == "analysis_complete" and e.get("protocol_sha256") == h
                        and e.get("score_sha256") == latest["sha256"] and e["sequence"] > latest["sequence"]
                        for e in corpus.events()), "analysis_already_complete")
    out = corpus.private(out)
    cal.require(not (out / "analysis.json").exists(), "analysis_output_exists")
    if p["frozen_map"] is not None:
        source = check_held_out(corpus, protocol, p["frozen_map"])
    rows = [r for r in scores["cases"] if eligible(r)]
    no_decision = [r for r in scores["cases"] if r["split_reason"] == "no_decision"
                   and not r["unscorable"]]
    # Refuse incomplete controls before preparing runs (which may refresh summaries).
    if p["decoy"] is not None and len(fault_rows(scores)) >= 2:
        for r in fault_rows(scores):
            for scoring_pass in protocol["scoring"]["passes"]:
                cal.require(pair_state(pair_events(corpus, h, r["case_id"], scoring_pass["label"])) != "incomplete", "decoy_incomplete")
    loaded = {r["case_id"]: evidence(corpus, protocol, r) for r in rows + no_decision}
    indices = {cid: severity_indices(info[2], info[3]) for cid, info in loaded.items()}

    def points(members, criterion, index, sensitivity=False):
        result = []
        for r in members:
            cid = r["case_id"]
            if criterion == "decision_group":
                rank = 0 if r["realised_group"] == "rejection" or sensitivity and r["split_reason"] == "no_decision" else 1
            else:
                dimension = criterion[6:]
                grade = loaded[cid][0]["outcome"]["grades"][dimension]["level"]
                rank = protocol["graded"]["scales"][dimension].index(grade) + 1
            x = r["decision"]["group_probabilities"]["rejection"] if index == "rejection_probability" else indices[cid][index]
            result.append({"case_id": cid, "research_mode": r["research_mode"], "rank": rank, "index": x})
        return result

    def discriminations(members, sensitivity=False):
        d = p["discrimination"]
        primary = discrimination(points(members, d["criterion"], d["index"], sensitivity), d)
        primary["by_research_mode"] = {mode: discrimination([c for c in primary["cases"] if c["research_mode"] == mode], d, False) for mode in MODES}
        secondary = []
        for s in p["secondary"]:
            spec = {**d, **s}
            result = discrimination(points(members, s["criterion"], s["index"], sensitivity), spec, False)
            result["by_research_mode"] = {mode: discrimination([c for c in result["cases"] if c["research_mode"] == mode], spec, False) for mode in MODES}
            secondary.append(result)
        return {"discrimination": primary, "secondary": secondary}

    result = {"schema_version": 1, "analysis_version": protocol["analysis"]["version"],
              "definitions": DEFINITIONS[protocol["analysis"]["version"]], "protocol_id": protocol["id"],
              "protocol_sha256": h, "score_sha256": latest["sha256"], "parameters": p,
              **discriminations(rows), "decoy": None, "base_rate_shift": None, "grade_forecast": None,
              "sensitivity": None, "tables": recall_tables(rows, loaded, p["training_cutoff_assumed"]),
              "fixture": any(r["contains_mock"] or r["key_preparation"] and r["key_preparation"]["fixture"]
                    or any(s["scorer_fixture"] for s in r["passes"].values()) for r in scores["cases"]),
              "controls": {}, "limits": LIMITS}
    if p["decoy"] is not None:
        result["decoy"] = decoy_measure(corpus, protocol, scores, p["decoy"], loaded)
        result["controls"] = controls(protocol, result["decoy"]["verdict"])
        result["fixture"] = bool(result["fixture"] or any(e.get("fixture") for e in corpus.events()
            if e["event"] == "decoy_start" and e["protocol_sha256"] == h))
    if protocol["outcome_kind"] == "decision":
        result["sensitivity"] = {"label": "sensitivity_analysis_no_decision_as_rejection",
                                 **discriminations(rows + no_decision, True)}
        # A sensitivity analysis is descriptive, even when it repeats the primary bar.
        for field in ("verdict", "reason", "bar"):
            result["sensitivity"]["discrimination"].pop(field)
    b = p["base_rate_shift"]
    if b is not None:
        result["base_rate_shift"] = {"dimension": b["dimension"], "index": b["index"],
            **leave_one_out(points(rows, "grade:" + b["dimension"], b["index"]), protocol["graded"]["scales"][b["dimension"]], b["penalty"])}
    f = p["frozen_map"]
    if f is not None:
        cal.require(not source["fixture"] or result["fixture"], "frozen_map_fixture_source")
        result["grade_forecast"] = frozen_forecast(points(rows, "grade:" + f["dimension"], f["index"]), f, p["grade_forecast"])
    result["fixture"] = bool(result["fixture"])
    cal.validate(result, "calibration_analysis")
    cal.write(out / "analysis.json", result)
    corpus.journal("analysis_complete", protocol_sha256=h, score_sha256=latest["sha256"],
                   sha256=cal.digest((out / "analysis.json").read_bytes()), path=str(out / "analysis.json"), controls=result["controls"])
    return result


def report(corpus, directory, out):
    path = corpus.private(Path(directory) / "analysis.json")
    value = cal.read(path)
    definitions({"version": value.get("analysis_version"), "definitions": value.get("definitions")})
    cal.validate(value, "calibration_analysis")
    freezes = [e for e in corpus.events() if e["event"] == "freeze" and e["protocol_sha256"] == value["protocol_sha256"]]
    cal.require(len(freezes) == 1, "protocol_not_frozen")
    definitions(cal.read(corpus.private(freezes[0]["protocol_path"])).get("analysis"))
    protocol, _, _ = cal.load_protocol(corpus, freezes[0]["protocol_path"])
    parameters(protocol)
    cal.require(any(e["event"] == "analysis_complete" and e.get("protocol_sha256") == value["protocol_sha256"]
                    and e.get("score_sha256") == value["score_sha256"] and e.get("path") == str(path)
                    and e["sha256"] == cal.digest(path.read_bytes()) and e["controls"] == value["controls"]
                    for e in corpus.events()), "analysis_not_journaled")
    out = corpus.private(out)
    cal.require(not out.exists(), "report_output_exists")
    lines = ["# Private calibration analysis", "", "Fixture: " + str(value["fixture"]).lower(), "", "## Verdicts", ""]
    for name in ("discrimination", "decoy", "grade_forecast"):
        m = value[name]
        if m is not None:
            lines.append(f"- {name}: **{m['verdict']}**; cases={m['count']}; informative pairs={m['informative_pairs']}; bar={cal.canonical(m['bar']).decode()}.")
    lines += ["", "## Figures and failures", ""]
    for name in ("discrimination", "decoy", "grade_forecast"):
        m = value[name]
        if m is not None:
            figures = {k: m[k] for k in ("concordance", "p", "true_decisive_recall", "decoy_decisive_recall", "margin", "mean_score", "mean_base_rate_score", "mean_skill") if k in m}
            lines += [f"- {name}: {cal.canonical(figures).decode()}; reason={m['reason'] or 'none'}."]
            lines += ["", "| Research mode | Cases | Informative pairs | Figures (descriptive) |",
                      "|---|---:|---:|---|"]
            for mode, figures in m["by_research_mode"].items():
                numbers = {k: figures[k] for k in ("concordance", "p", "margin", "mean_score", "mean_base_rate_score", "mean_skill") if k in figures}
                lines.append(f"| {mode} | {figures['count']} | {figures['informative_pairs']} | {cal.canonical(numbers).decode()} |")
            lines.append("")
    for name in ("secondary", "base_rate_shift", "sensitivity", "tables"):
        if value[name] is not None:
            lines += ["", "## " + name.replace("_", " "), "", "```json", cal.canonical(value[name]).decode(), "```"]
    lines += ["", "## What these figures can and cannot show", "", value["limits"], ""]
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    out.chmod(0o600)
    return {"ok": True, "sha256": cal.digest(out.read_bytes())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    decoy = commands.add_parser("decoy").add_subparsers(dest="action", required=True).add_parser("run")
    decoy.add_argument("--protocol", required=True, type=Path)
    analysis = commands.add_parser("analyze")
    analysis.add_argument("--protocol", required=True, type=Path)
    analysis.add_argument("--out", required=True, type=Path)
    rendering = commands.add_parser("report")
    rendering.add_argument("--analysis", required=True, type=Path)
    rendering.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        corpus = cal.Corpus(args.corpus) if args.corpus or os.environ.get("SWARM_CALIBRATION_HOME") else cal.corpus_for_record(
            args.analysis if args.command == "report" else args.protocol)
        lock_path = corpus.private(corpus.path / ".lock")
        with lock_path.open("a") as lock:
            lock_path.chmod(0o600)
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.command == "decoy":
                result = decoy_run(corpus, args.protocol)
            elif args.command == "analyze":
                result = analyze(corpus, args.protocol, args.out)
            else:
                result = report(corpus, args.analysis, args.out)
        # Only summaries of calls, hashes, ids and numeric analysis cross this boundary.
        print(cal.canonical(result).decode())
        return 0
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        print("calibration_analysis: " + (str(exc) if isinstance(exc, cal.Refusal) else "invalid_input_or_io"), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
