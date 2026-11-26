from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import calibration_analysis as analysis
sys.path.pop(0)
# Reuse only the core's synthetic builder, without inheriting its test methods.
import test_m7_calibration as core_tests

cal = core_tests.cal
FIXTURES = ROOT / "tests/fixtures/m7b_analysis"


def point(cid, rank, x, mode="empirical"):
    return {"case_id": cid, "rank": rank, "index": x, "research_mode": mode}


def spec(**overrides):
    return {"criterion": "grade:quality", "index": "top_three_severity", "min_cases": 2,
            "concordance_min": .6, "p_max": .2, "seed": "example", "permutations": 9, **overrides}


class ArithmeticTest(unittest.TestCase):
    def test_indices_all_categories_severities_vendor_pooling_and_missing_seat(self):
        categories = ["identification_causal_inference", "data_measurement", "robustness_inference", "theory_model",
                      "contribution_novelty", "relevance_generalizability", "fit_scope", "exposition_structure", "other"]
        report = {"concerns": [{"id": f"C{i+1}", "category": cat, "severity": ("fatal", "major", "minor")[i % 3]}
                               for i, cat in enumerate(categories)], "top_three_concern_ids": ["C1", "C5", "C9"]}
        empty = copy.deepcopy(report)
        for c in empty["concerns"]:
            c["severity"] = "minor"
        seats = [{"seat": "a", "vendor": "anthropic"}, {"seat": "b", "vendor": "anthropic"},
                 {"seat": "c", "vendor": "openai"}]
        reports = {"a": report, "b": empty, "c": empty, "missing": report}
        actual = analysis.severity_indices(seats, reports)
        self.assertEqual(actual["evidence_severity"], (1 + .5 + 0 + 1) / 4)
        self.assertEqual(actual["contribution_severity"], (.5 + 0 + 1) / 4)
        self.assertEqual(actual["top_three_severity"], (1 + .5 + 0) / 3 / 4)
        self.assertEqual(analysis.severity_indices(seats[:1] + seats[2:], reports)["evidence_severity"], 2.5 / 2)
        self.assertIsNone(analysis.severity_indices([], reports)["evidence_severity"])

    def test_concordance_ties_undefined_and_direction(self):
        points = [point("a", 1, 3), point("b", 1, 0), point("c", 2, 3), point("d", 3, 1)]
        # The five informative pairs score .5, 1, 0, 0, 1.
        self.assertEqual(analysis.concordance(points), (.5, 5))
        reversed_points = [{**p, "index": -p["index"]} for p in points]
        self.assertEqual(analysis.concordance(reversed_points)[0], 1 - analysis.concordance(points)[0])
        self.assertEqual(analysis.concordance([point("a", 1, 1), point("b", 1, 2)]), (None, 0))

    def test_permutation_hash_orders_replay_and_attainable_minimum(self):
        ids, seed, n = ["c", "a", "b"], "fixture", 3
        expected = [sorted(ids, key=lambda cid: hashlib.sha256(f"{seed}:{k}:{cid}".encode()).hexdigest()) for k in (1, 2, 3)]
        self.assertEqual(expected, [["a", "c", "b"], ["b", "c", "a"], ["c", "b", "a"]])
        self.assertEqual(analysis.permutation_orders(ids, seed, n), expected)
        points = [point("a", 1, 3), point("b", 2, 2), point("c", 3, 1)]
        manual = 1
        for order in expected:
            assigned = dict(zip(order, (3, 2, 1)))
            manual += assigned["a"] > assigned["b"] > assigned["c"]
        actual = analysis.permutation_p(points, seed, n)
        self.assertEqual(actual, manual / 4)
        self.assertEqual(actual, analysis.permutation_p(list(reversed(points)), seed, n))
        self.assertEqual(actual, 1 / 4)

    def test_discrimination_bars_and_each_reason(self):
        points = [point("a", 1, 3), point("b", 2, 2), point("c", 3, 1)]
        self.assertEqual(analysis.discrimination(points, spec(p_max=1))["verdict"], "pass")
        self.assertEqual(analysis.discrimination(points, spec(min_cases=4))["reason"], "insufficient_cases")
        self.assertEqual(analysis.discrimination([{**p, "rank": 1} for p in points], spec())["reason"], "no_informative_pairs")
        self.assertEqual(analysis.discrimination([{**p, "index": -p["index"]} for p in points], spec())["reason"], "below_minimum")
        self.assertEqual(analysis.discrimination(points, spec(p_max=0))["reason"], "not_significant")
        self.assertNotIn("verdict", analysis.discrimination(points, spec(), False))

    def test_decoy_assignment_hash_rotation_no_self(self):
        ids = ["a", "b", "c", "d"]
        order = sorted(ids, key=lambda cid: hashlib.sha256(f"example:{cid}".encode()).hexdigest())
        expected = dict(zip(order, order[1:] + order[:1]))
        self.assertEqual(analysis.decoy_assignment(ids, "example"), expected)
        self.assertTrue(all(k != v for k, v in expected.items()))
        self.assertEqual(analysis.decoy_assignment(["a"], "example"), {})

    def test_ranked_probability_score_and_zero_slope(self):
        self.assertAlmostEqual(analysis.ranked_probability_score([.2, .7], 2), .2**2 + (.7 - 1)**2)
        self.assertAlmostEqual(analysis.ranked_probability_score([.2, .7], 1), .8**2 + .3**2)
        mapping = {"cumulative_base": [.2, .7], "slope": 0, "mean_index": 1}
        for x in (-10, 0, 10):
            for actual, expected in zip(analysis.forecast(mapping, x), mapping["cumulative_base"]):
                self.assertAlmostEqual(actual, expected)
        self.assertEqual(analysis.forecast({**mapping, "slope": 5}, 1), mapping["cumulative_base"])
        centered = analysis.frozen_forecast([point("a", 1, 1), point("b", 2, 1), point("c", 3, 1)],
            {**mapping, "slope": 5}, {"min_cases": 3, "skill_min": 0})
        self.assertEqual(centered["mean_skill"], 0)
        self.assertEqual(centered["reason"], "no_positive_skill")

    def test_fitted_map_against_independent_grid_search(self):
        points = [point("a", 1, 1.5), point("b", 2, .4), point("c", 3, -.5), point("d", 2, .1)]
        fitted = analysis.fit_map(points, ["low", "middle", "high"], .7)
        self.assertEqual(fitted["cumulative_base"], [1.5 / 5, 3.5 / 5])
        self.assertAlmostEqual(fitted["mean_index"], .375)
        # Separate implementation of the stated likelihood; no fitter helpers.
        def objective(b):
            total = -.7 / 2 * b * b
            for p in points:
                probabilities = [0] + [1 / (1 + math.exp(-(math.log(q / (1 - q)) + b * (p["index"] - .375))))
                                       for q in (.3, .7)] + [1]
                total += math.log(max(1e-15, probabilities[p["rank"]] - probabilities[p["rank"] - 1]))
            return total
        coarse = max((i / 100 for i in range(-2000, 2001)), key=objective)
        fine = max((coarse + i / 100000 for i in range(-1000, 1001)), key=objective)
        self.assertAlmostEqual(fitted["slope"], fine, places=4)

    def test_leave_one_out_map_excludes_held_out_level(self):
        points = [point("a", 1, 1), point("b", 2, .5), point("c", 3, 0)]
        first = analysis.leave_one_out(points, ["low", "middle", "high"], 1)
        second = analysis.leave_one_out([{**p, "rank": 3} if p["case_id"] == "a" else p for p in points], ["low", "middle", "high"], 1)
        self.assertEqual(first["cases"][0]["map"], second["cases"][0]["map"])
        self.assertNotEqual(first["cases"][0]["score"], second["cases"][0]["score"])
        self.assertEqual(first["label"], "diagnostic")
        self.assertNotIn("verdict", first)
        self.assertAlmostEqual(first["mean_skill"], sum(c["skill"] for c in first["cases"]) / 3)
        self.assertEqual(analysis.leave_one_out(points[:1], ["low", "high"], 1)["reason"], "insufficient_cases")

    def test_equal_indices_leave_one_out_slopes_are_zero(self):
        result = analysis.leave_one_out([point("a", 1, .5), point("b", 2, .5)], ["low", "high"], 1)
        self.assertEqual(result["fitted_map"]["slope"], 0)
        self.assertEqual([c["map"]["slope"] for c in result["cases"]], [0, 0])

    def test_frozen_map_constructed_pass_fail_and_strict_positive_skill(self):
        points = [point("a", 1, 1), point("b", 2, -1)]
        mapping = {"levels": ["low", "high"], "cumulative_base": [.5], "slope": 2, "mean_index": 0}
        bar = {"min_cases": 2, "skill_min": .1}
        self.assertEqual(analysis.frozen_forecast(points, mapping, bar)["verdict"], "pass")
        self.assertEqual(analysis.frozen_forecast(points, {**mapping, "slope": -2}, bar)["verdict"], "fail")
        self.assertEqual(analysis.frozen_forecast(points, {**mapping, "slope": 0}, {**bar, "skill_min": 0})["reason"], "no_positive_skill")
        self.assertEqual(analysis.frozen_forecast(points, mapping, {**bar, "min_cases": 3})["reason"], "insufficient_cases")
        self.assertEqual(analysis.frozen_forecast(points, mapping, {**bar, "skill_min": 1})["reason"], "below_minimum")


class AnalysisIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.h = core_tests.CalibrationV2Test(methodName="runTest")
        self.addCleanup(self.h.doCleanups)
        self.enterContext(mock.patch.object(analysis, "cal", cal))
        self.make_harness()
        self.p = self.h.protocol
        self.corpus = self.h.corpus
        self.home = self.h.home
        self.out = self.home / "analysis_result"
        self.p["analysis"] = {"version": 1, "definitions": copy.deepcopy(analysis.DEFINITIONS[1]),
            "parameters": {"discrimination": spec(p_max=1), "secondary": [{"criterion": "grade:quality", "index": "evidence_severity"}],
                "decoy": {"seed": "example", "margin_min": .5, "min_cases": 3},
                "base_rate_shift": {"dimension": "quality", "index": "top_three_severity", "penalty": 1},
                "frozen_map": None, "grade_forecast": None, "training_cutoff_assumed": "2025-01-01"}}
        self.p["controls"]["required"] = ["decoy"]
        self.config("true_only")
        for i, entry in enumerate(self.p["cases"]):
            cid = entry["case_id"]
            path = self.home / "cases" / cid
            case, key = cal.read(path / "case.json"), cal.read(path / "key.json")
            grade = "high" if i == 2 else "low"
            case["outcome"]["grades"]["quality"] = {"terms": [grade], "level": grade}
            case["source"] = {"source_id": "invented", "item_id": cid, "version": "fixture", "record_sha256": "0" * 64,
                              "draw_position": i, "manuscript_public_since": ("2024-01-01", "2025-01-01", None)[i]}
            for g in key["grounds"]:
                g["id"] = cid + "__" + g["id"]
            key["preparation"]["vendor"] = ("anthropic", "openai", "xai")[i]
            cal.write(path / "case.json", case)
            cal.write(path / "key.json", key)

    def make_harness(self):
        # The core's builders are reused, with every generated dependency inside
        # this temporary corpus rather than in a sibling directory.
        h = self.h
        temporary = tempfile.TemporaryDirectory(prefix="m7b-analysis-test-")
        self.addCleanup(temporary.cleanup)
        h.base = h.home = Path(temporary.name).resolve()
        h.home.chmod(0o700)
        h.corpus = cal.Corpus(h.home)
        original_write = cal.write
        def private_write(path, value):
            self.assertTrue(Path(path).resolve().is_relative_to(h.home))
            original_write(path, value)
        self.enterContext(mock.patch.object(cal, "write", side_effect=private_write))
        routing = {k for names in cal.panel.ROUTING_OVERRIDES.values() for k in names}
        self.enterContext(mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if k not in routing}, clear=True))
        h.fixture = cal.read(core_tests.FIXTURES / "synthetic.json")
        h.venues = h.home / "venues"
        (h.venues / "profiles").mkdir(parents=True)
        # Existing invented text is copied only into the private runtime corpus.
        for version, filename in cal.panel.INSTRUCTION_FILES.items():
            (h.venues / filename).write_bytes((cal.panel.VENUES / filename).read_bytes())
        (h.venues / "profiles/invented_venue.md").write_bytes((cal.panel.VENUES / "profiles/management_science.md").read_bytes())
        cal.write(h.venues / "models.json", cal.read(cal.panel.VENUES / "models.json"))
        cal.write(h.venues / "manifest.json", {"sha256": {p.relative_to(h.venues).as_posix(): cal.digest(p.read_bytes())
                                                         for p in h.venues.rglob("*") if p.is_file()}})
        self.enterContext(mock.patch.object(cal.panel, "VENUES", h.venues))
        h.config = cal.read(cal.SCORERS)
        h.config_path = h.home / "scorers.json"
        for sid, backend in (("judge_a", "claude"), ("judge_o", "codex"), ("judge_x", "grok")):
            h.config[sid] = {**h.config["mock"], "backend": backend}
        cal.write(h.config_path, h.config)
        self.enterContext(mock.patch.object(cal, "SCORERS", h.config_path))
        h.original_keys = {}
        for row in h.fixture["cases"]:
            h.make_case(row)
            path = h.home / "cases" / row["id"]
            case, key = cal.read(path / "case.json"), cal.read(path / "key.json")
            h.original_keys[row["id"]] = copy.deepcopy(key)
            case.update(schema_version=2, timing="retrospective", outcome={"kind": "graded", "status": "known",
                "grades": {"quality": {"terms": ["low"], "level": "low"}}, "decision_date": case.pop("decision_date")})
            case.pop("realised_outcome")
            case["decision_documents"][0]["role"] = "editor"
            case["providers_allowed"] = {k: ["anthropic", "openai", "xai"] for k in ("manuscript", "decision")}
            key.update(schema_version=2, preparation={"method": "manual", "fixture": True})
            cal.write(path / "case.json", case)
            cal.write(path / "key.json", key)
        h.protocol = h.make_protocol()
        h.protocol.update(schema_version=2, measures=cal.MEASURE_SETS[2],
            harness_binding=cal.current_binding(["invented_venue"], "v2"), outcome_kind="graded", timing="retrospective",
            roster_rule={"min_vendors_voting": 2},
            scoring={"rule": "cross_vendor_min", "passes": [{"label": s, "scorer": s} for s in ("judge_a", "judge_o", "judge_x")],
                "min_cross_vendor_judges": 2, "scorers_sha256": cal.digest(h.config_path.read_bytes()),
                "instruction_sha256": cal.SCORER_INSTRUCTION_SHA256},
            key_rules={"require_decisive": True, "max_grounds": 10, "quote_min_chars": 20, "quote_max_chars": 500,
                "preparer_rotation": [], "max_attempts": 1, "instruction_sha256": None},
            graded={"scales": {"quality": ["low", "high"]}, "reduce": "lowest"},
            spend={"max_cases": 3, "max_seat_runs": 9, "set_by": "synthetic_owner", "set_at": "2026-01-01T00:00:00Z", "approval_sha256": "0" * 64},
            controls={"required": []}, analysis={})
        h.decision_fields = {k: h.protocol.pop(k) for k in ("outcome_groups", "base_rates", "calibration")}
        h.forecast_bars = {}
        for section, fields in (("per_case", ("group_probability_min", "brier_skill_min", "log_skill_min")),
                                ("across_cases", ("brier_skill_min", "log_skill_min"))):
            h.forecast_bars[section] = {k: h.protocol["pass_bar"][section].pop(k) for k in fields}
        for i, seat in enumerate(h.protocol["seat_roster"]):
            seat.update(backend="mock", model_alias="default", effort=None, fixture=f"fixture_report_{i}.json")
        h.protocol_path = h.home / "protocol.json"
        h.runs, h.failed = {}, set()

    def config(self, mode, fail_case=None):
        for sid in ("judge_a", "judge_o", "judge_x"):
            self.h.config[sid]["argv"] = ["{python}", str(FIXTURES / "scorer.py"), "--mode", mode]
            if fail_case:
                self.h.config[sid]["argv"] += ["--fail-case", fail_case]
        cal.write(self.h.config_path, self.h.config)
        self.p["scoring"]["scorers_sha256"] = cal.digest(self.h.config_path.read_bytes())

    def score(self, failed_seats=()):
        self.h.freeze()
        original = copy.deepcopy(self.h.fixture["reports"])
        for i, entry in enumerate(self.p["cases"]):
            cid = entry["case_id"]
            self.h.fixture["reports"] = copy.deepcopy(original)
            for report in self.h.fixture["reports"]:
                report["central_claim"] += " " + cid
                # All seats keep a non-minor concern for the fixture scorer.
                for j, concern in enumerate(report["concerns"]):
                    concern["severity"] = ("fatal", "major", "major")[i] if j == 0 else ("major", "minor", "minor")[i]
                    concern["category"] = "theory_model"
            self.h.failed = set(failed_seats.get(cid, ())) if isinstance(failed_seats, dict) else set(failed_seats)
            self.h.judged(cid, self.h.run_case(cid))
        self.h.fixture["reports"] = original
        return cal.score(self.corpus, self.h.protocol_path, self.h.runs, self.home / "scores")

    def decoy(self):
        return analysis.decoy_run(self.corpus, self.h.protocol_path)

    def analyze(self):
        return analysis.analyze(self.corpus, self.h.protocol_path, self.out)

    def assert_refused(self, code, action):
        before = self.corpus.events()
        paths = {p.relative_to(self.home): p.read_bytes() for p in self.home.rglob("*") if p.is_file()}
        with self.assertRaisesRegex(cal.Refusal, "^" + code + "$"):
            action()
        self.assertEqual(before, self.corpus.events())
        self.assertEqual(paths, {p.relative_to(self.home): p.read_bytes() for p in self.home.rglob("*") if p.is_file()})

    def test_decoy_incomplete_completed_not_rerun_and_true_only_passes(self):
        self.score()
        self.assert_refused("decoy_incomplete", self.analyze)
        result = self.decoy()
        self.assertEqual(len(result["pairs"]), 9)
        self.assertTrue(all(p["status"] == "complete" for p in result["pairs"]))
        before = self.corpus.events()
        with mock.patch.object(analysis.subprocess, "run", side_effect=AssertionError("must not run")):
            self.decoy()
        self.assertEqual(before, self.corpus.events())
        result = self.analyze()
        self.assertEqual(result["decoy"]["margin"], 1)
        self.assertEqual(result["controls"], {"decoy": "pass"})
        self.assertTrue(result["fixture"])
        self.assertEqual(result["decoy"]["count"], 3)
        for mode in analysis.MODES:
            self.assertEqual(result["decoy"]["by_research_mode"][mode]["count"], 1)
            self.assertNotIn("verdict", result["decoy"]["by_research_mode"][mode])
        for e in self.corpus.events():
            if e["event"].startswith("decoy_"):
                self.assertEqual(e["controls"], {"decoy": "fail"})

    def test_everything_scorer_zero_margin_fail_cannot_be_cured(self):
        self.config("everything")
        self.score()
        self.decoy()
        result = self.analyze()
        self.assertEqual(result["decoy"]["margin"], 0)
        self.assertEqual(result["decoy"]["verdict"], "fail")
        self.assert_refused("analysis_already_complete", lambda: analysis.analyze(self.corpus, self.h.protocol_path, self.home / "again"))
        cal.score(self.corpus, self.h.protocol_path, self.h.runs, self.home / "scores")
        # Even a now-passing analysis cannot erase the journaled failure.
        original = analysis.decoy_measure
        def passing(*args):
            return {**original(*args), "verdict": "pass", "reason": None}
        with mock.patch.object(analysis, "decoy_measure", side_effect=passing):
            result = analysis.analyze(self.corpus, self.h.protocol_path, self.home / "again")
        self.assertEqual(result["controls"], {"decoy": "pass"})
        authority = cal.authority(self.corpus, self.h.protocol_path, self.home / "scores", self.home / "authority.json")
        self.assertTrue(all(e["reason"] == "control_not_passed" for e in authority["fault_finding"]))

    def test_provider_for_decoy_documents_checked_for_all_pairs_before_calls(self):
        self.score()
        context = analysis.load(self.corpus, self.h.protocol_path)
        assignment = analysis.decoy_assignment([r["case_id"] for r in context[4]["cases"]], "example")
        # The core already requires all own-key permissions, so simulate a denied
        # access snapshot at this consumer's boundary to exercise its preflight.
        denied = list(assignment.values())[-1]
        original = self.corpus.case
        def cases(cid, *args, **kwargs):
            case, key = original(cid, *args, **kwargs)
            if cid == denied:
                case["providers_allowed"]["decision"] = []
            return case, key
        with mock.patch.object(analysis, "load", return_value=context), mock.patch.object(self.corpus, "case", side_effect=cases), mock.patch.object(
                analysis.subprocess, "run", side_effect=AssertionError("permission must precede every call")):
            self.assert_refused("provider_not_allowed", self.decoy)

    def test_failed_pair_retries_once_then_closes_and_fails_control(self):
        cid = self.p["cases"][0]["case_id"]
        self.config("true_only", fail_case=cid)
        self.score()
        first = self.decoy()
        for pair in first["pairs"]:
            self.assertEqual(pair["last_end_status"], "scorer_failed" if pair["case_id"] == cid else "completed")
            self.assertEqual(pair["attempts_remaining"], 1 if pair["case_id"] == cid else 0)
        self.assert_refused("decoy_incomplete", self.analyze)
        second = self.decoy()
        self.assertTrue(all(p["attempts_remaining"] == 0 for p in second["pairs"]))
        before = self.corpus.events()
        self.decoy()
        self.assertEqual(before, self.corpus.events())
        starts = [e for e in before if e["event"] == "decoy_start"]
        self.assertEqual(len(starts), 12)
        self.assertEqual(max(e["attempt"] for e in starts), 2)
        result = self.analyze()
        self.assertEqual(result["decoy"]["reason"], "decoy_call_failed")
        self.assertEqual(result["controls"], {"decoy": "fail"})
        self.assertIsNone(result["decoy"]["margin"])

    def test_definitions_one_character_mismatch_refuses_each_command(self):
        self.score()
        self.decoy()
        self.analyze()
        self.p["analysis"]["definitions"]["cases"] += "x"
        cal.write(self.h.protocol_path, self.p)
        for action in (self.decoy, self.analyze, lambda: analysis.report(self.corpus, self.out, self.home / "report.md")):
            self.assert_refused("analysis_definition_mismatch", action)

    def test_latest_score_must_cover_every_judgment(self):
        self.score()
        self.corpus.journal("judge_complete", protocol_sha256=cal.protocol_hash(self.p), case_id="additional")
        self.assert_refused("scores_stale", self.decoy)
        self.assert_refused("scores_stale", self.analyze)

    def test_changed_scorer_registry_refused_before_analysis(self):
        self.score()
        self.decoy()
        self.h.config["judge_x"]["timeout_seconds"] += 1
        cal.write(self.h.config_path, self.h.config)
        self.assert_refused("scorers_changed", self.decoy)
        self.assert_refused("scorers_changed", self.analyze)

    def test_analysis_before_later_score_not_accepted_by_core_authority(self):
        self.score()
        self.decoy()
        self.analyze()
        def authority():
            return cal.authority(self.corpus, self.h.protocol_path, self.home / "scores", self.home / "authority.json")
        self.assertTrue(all(e["reason"] == "mock_evidence" for e in authority()["fault_finding"]))
        cal.score(self.corpus, self.h.protocol_path, self.h.runs, self.home / "scores")
        self.assertTrue(all(e["reason"] == "control_not_passed" for e in authority()["fault_finding"]))
        result = analysis.analyze(self.corpus, self.h.protocol_path, self.home / "after_rescore")
        self.assertEqual(result["controls"], {"decoy": "pass"})
        self.assertTrue(all(e["reason"] == "mock_evidence" for e in authority()["fault_finding"]))
        self.assert_refused("analysis_already_complete", lambda: analysis.analyze(
            self.corpus, self.h.protocol_path, self.home / "duplicate"))

    def test_nonpositive_penalty_refused(self):
        for penalty in (0, -1):
            with self.subTest(penalty=penalty):
                self.p["analysis"]["parameters"]["base_rate_shift"]["penalty"] = penalty
                with self.assertRaisesRegex(cal.Refusal, "^invalid_analysis_parameters$"):
                    analysis.parameters(self.p)

    def test_nonpositive_decoy_margin_refused(self):
        for margin in (0, -.1, -1):
            with self.subTest(margin=margin):
                self.p["analysis"]["parameters"]["decoy"]["margin_min"] = margin
                with self.assertRaisesRegex(cal.Refusal, "^invalid_analysis_parameters$"):
                    analysis.parameters(self.p)

    def test_scorer_routing_overrides_refuse_before_any_decoy_start(self):
        self.score()
        for names in cal.panel.ROUTING_OVERRIDES.values():
            for name in names:
                with self.subTest(variable=name), mock.patch.dict(os.environ, {name: "fixture-routing"}), mock.patch.object(
                        analysis, "call_decoy", side_effect=AssertionError("preflight must precede calls")):
                    self.assert_refused("provider_routing_override", self.decoy)

    def test_missing_scorer_binary_refuses_all_pairs_before_start(self):
        self.stub_panel_backend()
        self.score()
        with mock.patch.object(shutil, "which", side_effect=lambda binary: None if binary == "grok" else binary), mock.patch.object(
                analysis, "call_decoy", side_effect=AssertionError("preflight must precede calls")):
            self.assert_refused("scorer_unavailable", self.decoy)

    def test_invalid_blind_alias_and_effort_refuse_before_start(self):
        self.stub_panel_backend()
        self.score()
        context = analysis.load(self.corpus, self.h.protocol_path)
        scorer = self.h.config["judge_x"]
        original = copy.deepcopy(scorer)
        for field, value in (("model_alias", "unknown"), ("effort", "unknown"), ("effort", None)):
            with self.subTest(field=field, value=value):
                scorer.update(original)
                scorer[field] = value
                cal.write(self.h.config_path, self.h.config)
                self.p["scoring"]["scorers_sha256"] = cal.digest(self.h.config_path.read_bytes())
                context[0]["scoring"]["scorers_sha256"] = self.p["scoring"]["scorers_sha256"]
                # Exercise the consumer preflight without changing a frozen protocol.
                with mock.patch.object(analysis, "load", return_value=context), mock.patch.object(
                        analysis, "call_decoy", side_effect=AssertionError("preflight must precede calls")):
                    self.assert_refused("invalid_scorer_setting", self.decoy)

    def test_refusal_before_launch_does_not_consume_attempts(self):
        self.stub_panel_backend()
        self.score()
        with mock.patch.object(cal.panel, "prepare_grok", side_effect=cal.panel.Refusal("refused_not_authenticated")):
            for _ in range(3):
                result = self.decoy()
                refused = [p for p in result["pairs"] if p["pass"] == "judge_x"]
                self.assertEqual([p["status"] for p in refused], ["incomplete"] * 3)
            self.assertEqual([p["last_end_status"] for p in refused], ["refused_not_authenticated"] * 3)
            self.assertEqual([p["attempts_remaining"] for p in refused], [2] * 3)
            ends = [e for e in self.corpus.events() if e["event"] == "decoy_end" and e["pass"] == "judge_x"]
            self.assertTrue(all(e["launched"] is False for e in ends))
        self.assertTrue(all(p["status"] == "complete" for p in self.decoy()["pairs"]))
        starts = [e for e in self.corpus.events() if e["event"] == "decoy_start" and e["pass"] == "judge_x"]
        self.assertEqual(max(e["attempt"] for e in starts), 4)
        self.assertEqual(self.analyze()["decoy"]["verdict"], "pass")

    def test_post_launch_io_failure_consumes_attempts(self):
        self.stub_panel_backend()
        self.score()
        blind_call = cal.blind_call
        def fail(*args):
            blind_call(*args)
            raise OSError("post-launch")
        with mock.patch.object(cal, "blind_call", side_effect=fail):
            for remaining, status in ((1, "incomplete"), (0, "failed")):
                pairs = [p for p in self.decoy()["pairs"] if p["pass"] == "judge_x"]
                self.assertEqual([(p["attempts_remaining"], p["status"]) for p in pairs], [(remaining, status)] * 3)
        ends = [e for e in self.corpus.events() if e["event"] == "decoy_end" and e["pass"] == "judge_x"]
        self.assertEqual(len(ends), 6)
        self.assertTrue(all(e["launched"] and e["status"] == "invalid_scorer_output_or_io" for e in ends))

    def test_crash_between_prompt_and_start_is_recoverable(self):
        self.score()
        original = self.corpus.journal
        def interrupted(kind, **fields):
            if kind == "decoy_start":
                raise OSError("interrupted before start")
            return original(kind, **fields)
        with mock.patch.object(self.corpus, "journal", side_effect=interrupted):
            with self.assertRaises(OSError):
                self.decoy()
        self.assertFalse(any(e["event"] == "decoy_start" for e in self.corpus.events()))
        self.assertTrue(all(p["status"] == "complete" for p in self.decoy()["pairs"]))

    def test_identical_orphan_prompt_is_recoverable(self):
        self.score()
        protocol, _, _, p, scores, _ = analysis.load(self.corpus, self.h.protocol_path)
        row = analysis.fault_rows(scores)[0]
        assignment = analysis.decoy_assignment([r["case_id"] for r in analysis.fault_rows(scores)], p["decoy"]["seed"])
        decoy = next(r for r in scores["cases"] if r["case_id"] == assignment[row["case_id"]])
        key = analysis.evidence(self.corpus, protocol, decoy)[1]
        reports = analysis.evidence(self.corpus, protocol, row)[3]
        label = protocol["scoring"]["passes"][0]["label"]
        home = self.home / "analysis" / protocol["id"] / "decoy" / row["case_id"] / label / "1"
        cal.write(home / "prompt.json", cal.scorer_payload(key, reports))
        self.assertTrue(all(p["status"] == "complete" for p in self.decoy()["pairs"]))

    def test_decoy_fixture_working_directory_uses_scorer_prefix(self):
        self.score()
        original = analysis.subprocess.run
        def invoke(*args, **kwargs):
            self.assertTrue(Path(kwargs["cwd"]).name.startswith("calibration-scorer-"))
            return original(*args, **kwargs)
        with mock.patch.object(analysis.subprocess, "run", side_effect=invoke):
            self.decoy()

    def test_documentation_has_no_dated_lane_report(self):
        self.assertNotIn("## Lane report", (ROOT / "docs/calibration_analysis.md").read_text())

    def source_protocol(self, shared=False, reverse=False):
        source = copy.deepcopy(self.p)
        source["id"] = "source_protocol"
        source["analysis"]["parameters"]["frozen_map"] = None
        source["analysis"]["parameters"]["grade_forecast"] = None
        source["analysis"]["parameters"]["decoy"] = None
        source["controls"]["required"] = []
        source["cases"] = []
        if not shared:
            for i, entry in enumerate(self.p["cases"]):
                cid, new_id = entry["case_id"], f"invented_source_{i}"
                src, dst = self.home / "cases" / cid, self.home / "cases" / new_id
                dst.mkdir(mode=0o700)
                case, key = cal.read(src / "case.json"), cal.read(src / "key.json")
                case["id"], key["case_id"] = new_id, new_id
                if reverse:
                    grade = "low" if i == 2 else "high"
                    case["outcome"]["grades"]["quality"] = {"terms": [grade], "level": grade}
                for ground in key["grounds"]:
                    ground["id"] = ground["id"].replace(cid + "__", new_id + "__", 1)
                for item in [case["manuscript"], *case["decision_documents"]]:
                    data = (src / item["path"]).read_bytes() + new_id.encode()
                    (dst / item["path"]).write_bytes(data)
                    item["sha256"] = cal.digest(data)
                cal.write(dst / "case.json", case)
                cal.write(dst / "key.json", key)
                source["cases"].append({"case_id": new_id, "split": "test"})
        else:
            cid = self.p["cases"][0]["case_id"]
            source["cases"] = [{"case_id": cid, "split": "development"}]
        path = self.home / "source_protocol.json"
        if shared:
            case_path = self.home / "cases" / cid / "case.json"
            original = cal.read(case_path)
            cal.write(case_path, {**original, "split": "development"})
            cal.write(path, source)
            cal.freeze(self.corpus, path)
            cal.write(case_path, original)
            fitted = {"levels": ["low", "high"], "cumulative_base": [.5], "mean_index": .1, "slope": 5}
        else:
            previous = self.p, self.h.protocol, self.h.protocol_path, self.h.runs
            self.p = self.h.protocol = source
            self.h.protocol_path, self.h.runs = path, {}
            self.score()
            result = analysis.analyze(self.corpus, path, self.home / "source_analysis")
            self.p, self.h.protocol, self.h.protocol_path, self.h.runs = previous
            fitted = result["base_rate_shift"]["fitted_map"]
        mapping = {"dimension": "quality", "index": "top_three_severity",
                   **fitted, "protocol_sha256": cal.protocol_hash(source)}
        self.p["analysis"]["parameters"]["frozen_map"] = mapping
        self.p["analysis"]["parameters"]["grade_forecast"] = {"min_cases": 3, "skill_min": 0}
        return mapping

    def test_frozen_map_shared_source_case_refused_without_writes(self):
        self.source_protocol(shared=True)
        self.score()
        self.decoy()
        self.assert_refused("frozen_map_not_held_out", self.analyze)

    def test_frozen_map_disjoint_source_integration(self):
        self.source_protocol()
        self.score()
        self.decoy()
        result = self.analyze()
        self.assertEqual(result["grade_forecast"]["count"], 3)
        self.assertEqual(result["grade_forecast"]["label"], "test")
        self.assertEqual(result["grade_forecast"]["verdict"], "pass")

    def test_fixture_source_refused_for_nonfixture_target(self):
        self.p["analysis"]["parameters"]["decoy"] = None
        self.source_protocol()
        self.score()
        context = analysis.load(self.corpus, self.h.protocol_path)
        for row in context[4]["cases"]:
            row["contains_mock"] = row["key_preparation"]["fixture"] = False
            row["passes"] = {k: {**v, "scorer_fixture": False} for k, v in row["passes"].items()}
        with mock.patch.object(analysis, "load", return_value=context):
            self.assert_refused("frozen_map_fixture_source", self.analyze)

    def test_frozen_map_disjoint_source_negative_skill_fails(self):
        self.source_protocol(reverse=True)
        self.score()
        self.decoy()
        result = self.analyze()
        self.assertEqual(result["grade_forecast"]["verdict"], "fail")
        self.assertEqual(result["grade_forecast"]["reason"], "no_positive_skill")

    def test_handmade_lowest_level_frozen_map_refused(self):
        mapping = self.source_protocol()
        mapping.update(cumulative_base=[1 - 1e-12], slope=0)
        self.score()
        self.decoy()
        self.assert_refused("frozen_map_unverified", self.analyze)

    def test_cases_exclude_development_and_unscorable_and_singleton_decoy(self):
        development, unscorable, remaining = [c["case_id"] for c in self.p["cases"]]
        self.p["cases"][0]["split"] = "development"
        path = self.home / "cases" / development / "case.json"
        case = cal.read(path)
        case["split"] = "development"
        cal.write(path, case)
        self.score(failed_seats={unscorable: ("a", "b")})
        with mock.patch.object(analysis.subprocess, "run", side_effect=AssertionError("no singleton decoy")):
            self.assertEqual(self.decoy()["pairs"], [])
        result = self.analyze()
        self.assertEqual([c["case_id"] for c in result["discrimination"]["cases"]], [remaining])
        self.assertEqual(result["decoy"]["count"], 1)
        self.assertEqual(result["decoy"]["reason"], "insufficient_cases")

    def stub_panel_backend(self):
        self.h.config["judge_x"] = {"kind": "panel_backend", "backend": "grok", "model_alias": "default",
            "effort": "xhigh", "timeout_seconds": 10, "fixture": False}
        cal.write(self.h.config_path, self.h.config)
        self.p["scoring"]["scorers_sha256"] = cal.digest(self.h.config_path.read_bytes())
        def invoke(seat, prompt, cwd, record, env, timeout, meta, argv):
            payload = json.loads(prompt)
            self.assertEqual(set(payload), {"instruction", "grounds", "reports"})
            judgments = []
            for g in payload["grounds"]:
                for sid, report in payload["reports"].items():
                    concern = next(c for c in report["concerns"] if c["severity"] != "minor")
                    positive = report["central_claim"].endswith(g["id"].split("__")[0])
                    judgments.append({"ground_id": g["id"], "seat_id": sid, "score": int(positive),
                        "concern_id": concern["id"] if positive else "", "seat_quote": concern["claim"] if positive else "",
                        "ground_quote": g["quote"]})
            meta["exit_status"] = 0
            raw = json.dumps({"type": "system", "subtype": "init", "tools": []}).encode() + b"\n"
            return raw, b"", json.dumps({"judgments": judgments})
        self.enterContext(mock.patch.dict(cal.panel.BACKENDS["grok"], {"invoke": invoke}))
        self.enterContext(mock.patch.object(cal.panel, "prepare_grok"))
        self.enterContext(mock.patch.object(shutil, "which", return_value="/fixture/grok"))

    def test_panel_backend_decoy_uses_core_blind_mechanics_and_replays(self):
        self.stub_panel_backend()
        with mock.patch.object(cal, "blind_call", wraps=cal.blind_call) as blind:
            self.score()
            self.decoy()
            result = self.analyze()
        self.assertEqual(blind.call_count, 6)
        self.assertEqual(result["decoy"]["verdict"], "pass")

    def test_documentation_definitions_and_schema_reject_extra_raw_fields(self):
        text = (ROOT / "docs/calibration_analysis.md").read_text()
        block = text.split("```json\n", 1)[1].split("```", 1)[0]
        self.assertEqual(json.loads(block), analysis.DEFINITIONS[1])
        example = cal.read(FIXTURES / "analysis.json")
        cal.validate(example, "calibration_analysis")
        self.assertTrue(example["fixture"])
        self.assertEqual(example["definitions"], analysis.DEFINITIONS[1])
        self.score()
        self.decoy()
        result = self.analyze()
        bad = copy.deepcopy(result)
        bad["discrimination"]["cases"][0]["report"] = {}
        with self.assertRaisesRegex(cal.Refusal, "invalid_calibration_analysis"):
            cal.validate(bad, "calibration_analysis")

    def test_tables_loo_modes_counts_and_no_raw_text_byte_stability(self):
        self.score(failed_seats=("b",))
        self.decoy()
        # A crash after writing the record but before completion may be reproduced
        # at a new destination; no analysis_complete has been issued yet.
        original = self.corpus.journal
        def interrupted(kind, **fields):
            if kind == "analysis_complete":
                raise OSError("interrupted")
            return original(kind, **fields)
        with mock.patch.object(self.corpus, "journal", side_effect=interrupted):
            with self.assertRaises(OSError):
                self.analyze()
        first = (self.out / "analysis.json").read_bytes()
        other = self.home / "stable"
        result = analysis.analyze(self.corpus, self.h.protocol_path, other)
        self.assertEqual(first, (other / "analysis.json").read_bytes())
        forbidden = [self.h.fixture["manuscript"], self.h.fixture["decision"], *self.h.fixture["grounds"]]
        forbidden += [r["central_claim"] for r in self.h.fixture["reports"]]
        for text in forbidden:
            self.assertNotIn(text.encode(), first)
            self.assertNotIn(text, (self.home / "journal.jsonl").read_text())
        for key in (b'"reports"', b'"grounds"', b'"seat_quote"', b'"ground_quote"', b'"claim"'):
            self.assertNotIn(key, first)
        groups = result["tables"]["by_public_before_cutoff"]["groups"]
        self.assertEqual({k: v["count"] for k, v in groups.items()}, {"before": 1, "on_or_after": 1, "unknown": 1})
        self.assertEqual(len(result["tables"]["by_key_preparer_and_seat_vendor"]), 6)
        self.assertEqual(result["base_rate_shift"]["label"], "diagnostic")
        self.assertEqual(result["discrimination"]["informative_pairs"], 2)
        self.assertTrue(all("verdict" not in m for m in result["discrimination"]["by_research_mode"].values()))
        analysis.report(self.corpus, other, self.home / "private.md")
        rendered = (self.home / "private.md").read_text()
        self.assertLess(rendered.index("## Verdicts"), rendered.index("## Figures and failures"))
        self.assertIn("What these figures can and cannot show", rendered)
        cal.validate(result, "calibration_analysis")

    def test_decoy_output_tampering_refused(self):
        self.score()
        self.decoy()
        event = next(e for e in self.corpus.events() if e["event"] == "decoy_complete")
        path = Path(event["path"]).parent / "output.txt"
        path.write_bytes(path.read_bytes() + b" ")
        self.assert_refused("decoy_binding_mismatch", self.analyze)

    def test_no_decoy_controls_empty_and_insufficient_cases(self):
        params = self.p["analysis"]["parameters"]
        params["decoy"] = None
        self.p["controls"]["required"] = []
        self.p["cases"] = self.p["cases"][:1]
        self.score()
        result = self.analyze()
        self.assertEqual(result["controls"], {})
        self.assertEqual(result["discrimination"]["reason"], "insufficient_cases")
        self.assertEqual(result["base_rate_shift"]["count"], 0)

    def test_missing_required_control_is_explicit_failure_in_every_event(self):
        self.p["controls"]["required"].append("other_control")
        self.score()
        self.decoy()
        result = self.analyze()
        self.assertEqual(result["controls"], {"decoy": "pass", "other_control": "fail"})
        for event in self.corpus.events():
            if event["event"].startswith("decoy_") or event["event"] == "analysis_complete":
                self.assertEqual(event["controls"]["other_control"], "fail")

    def test_private_paths_and_cli_error_redaction(self):
        self.score()
        self.decoy()
        self.assert_refused("outside_corpus", lambda: analysis.analyze(self.corpus, self.h.protocol_path, self.home.parent / "outside"))
        self.assert_refused("outside_corpus", lambda: analysis.analyze(self.corpus, self.h.protocol_path, ROOT / "forbidden"))
        stderr, stdout = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(stdout):
            status = analysis.main(["--corpus", str(self.home), "analyze", "--protocol", str(self.h.protocol_path), "--out", str(self.out)])
        self.assertEqual(status, 0, stderr.getvalue())
        self.assertTrue(json.loads(stdout.getvalue())["fixture"])
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            status = analysis.main(["--corpus", str(self.home), "analyze", "--protocol", str(self.h.protocol_path), "--out", str(self.home / "again")])
        self.assertEqual(status, 1)
        self.assertIn("analysis_already_complete", stderr.getvalue())

    def test_decision_protocol_and_no_decision_sensitivity(self):
        for cid, key in self.h.original_keys.items():
            for g in key["grounds"]:
                g["id"] = cid + "__" + g["id"]
        self.h.prospective()
        # "Every no_decision" also includes an originally development case.
        self.p["cases"][-1]["split"] = "development"
        path = self.home / "cases" / self.p["cases"][-1]["case_id"] / "case.json"
        case = cal.read(path)
        case["split"] = "development"
        cal.write(path, case)
        params = self.p["analysis"]["parameters"]
        params["discrimination"].update(criterion="decision_group", index="rejection_probability")
        params["secondary"] = [{"criterion": "decision_group", "index": "top_three_severity"}]
        params["base_rate_shift"] = None
        params["decoy"]["min_cases"] = 2
        self.h.freeze()
        original_reports = copy.deepcopy(self.h.fixture["reports"])
        for entry in self.p["cases"]:
            cid = entry["case_id"]
            self.h.fixture["reports"] = copy.deepcopy(original_reports)
            for report in self.h.fixture["reports"]:
                report["central_claim"] += " " + cid
            cal.bind_run(self.corpus, self.p, cid, self.h.run_case(cid))
        self.h.seal()
        no_decision_id = self.p["cases"][-1]["case_id"]
        for entry in self.p["cases"]:
            cid = entry["case_id"]
            self.h.attach(cid, no_decision=(cid == no_decision_id))
            if cid != no_decision_id:
                self.h.judged(cid, self.h.runs[cid])
        cal.score(self.corpus, self.h.protocol_path, self.h.runs, self.home / "scores")
        self.decoy()
        result = self.analyze()
        self.assertEqual(result["discrimination"]["count"], 2)
        sensitivity = result["sensitivity"]["discrimination"]
        self.assertEqual(sensitivity["count"], 3)
        self.assertEqual(sensitivity["informative_pairs"], 2)
        self.assertEqual(next(c["rank"] for c in sensitivity["cases"] if c["case_id"] == no_decision_id), 0)
        self.assertNotIn("verdict", sensitivity)
        self.assertEqual(result["controls"], {"decoy": "pass"})
        row = next(r for r in cal.read(self.home / "scores/scores.json")["cases"] if r["case_id"] != no_decision_id)
        self.assertEqual(result["discrimination"]["cases"][0]["index"], row["decision"]["group_probabilities"]["rejection"])

    def test_known_decision_outcomes_all_modes_and_binary_ranks(self):
        self.p.update(outcome_kind="decision", **self.h.decision_fields)
        self.p.pop("graded")
        for section, bars in self.h.forecast_bars.items():
            self.p["pass_bar"][section].update(bars)
        params = self.p["analysis"]["parameters"]
        params["discrimination"].update(criterion="decision_group", index="rejection_probability")
        params["secondary"] = [{"criterion": "decision_group", "index": "top_three_severity"}]
        params["base_rate_shift"] = None
        for row in self.h.fixture["cases"]:
            path = self.home / "cases" / row["id"] / "case.json"
            case = cal.read(path)
            case["outcome"] = {"kind": "decision", "status": "known", "realised_outcome": row["outcome"],
                               "decision_date": "2026-01-01"}
            cal.write(path, case)
        self.score()
        self.decoy()
        result = self.analyze()
        cases = {c["research_mode"]: c for c in result["discrimination"]["cases"]}
        self.assertEqual({mode: c["rank"] for mode, c in cases.items()}, {"empirical": 0, "modeling": 1, "hybrid": 1})
        self.assertEqual(result["discrimination"]["informative_pairs"], 2)
        self.assertEqual(result["secondary"][0]["concordance"], 1)
        self.assertEqual(result["decoy"]["verdict"], "pass")
        self.assertIsNone(result["base_rate_shift"])


if __name__ == "__main__":
    unittest.main()
