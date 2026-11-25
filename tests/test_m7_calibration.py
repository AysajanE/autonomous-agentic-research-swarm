from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/m7_calibration"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("m7_calibration", ROOT / "scripts/calibration.py")
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)
sys.path.pop(0)


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        routing = {k for names in cal.panel.ROUTING_OVERRIDES.values() for k in names}
        self.enterContext(mock.patch.dict(os.environ, {k: v for k, v in os.environ.items()
                                                      if k not in routing}, clear=True))
        self.temp = tempfile.TemporaryDirectory(prefix="m7-calibration-test-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.home = self.base / "corpus"
        self.home.mkdir(mode=0o700)
        self.corpus = cal.Corpus(self.home)
        self.fixture = cal.read(FIXTURES / "synthetic.json")
        self.venues = self.base / "venues"
        (self.venues / "profiles").mkdir(parents=True)
        (self.venues / "reviewer_instructions.md").write_text("Synthetic role {ROLE}; synthetic venue {VENUE_PROFILE}; produce a report.")
        # The panel verifies every pinned instruction version, so the synthetic venue set holds both.
        (self.venues / "reviewer_instructions_v2.md").write_text("Synthetic second text, role {ROLE}; venue {VENUE_PROFILE}; produce a report.")
        (self.venues / "profiles/invented_venue.md").write_text("An invented venue profile for offline tests only.")
        cal.write(self.venues / "models.json", cal.read(cal.panel.VENUES / "models.json"))
        manifest = {p.relative_to(self.venues).as_posix(): cal.digest(p.read_bytes()) for p in self.venues.rglob("*") if p.is_file()}
        cal.write(self.venues / "manifest.json", {"sha256": manifest})
        self.enterContext(mock.patch.object(cal.panel, "VENUES", self.venues))
        self.config = cal.read(cal.SCORERS)
        self.config_path = self.base / "scorers.json"
        cal.write(self.config_path, self.config)
        self.enterContext(mock.patch.object(cal, "SCORERS", self.config_path))
        for row in self.fixture["cases"]:
            self.make_case(row)
        self.protocol = self.make_protocol()
        self.protocol_path = self.home / "protocol.json"
        cal.write(self.protocol_path, self.protocol)
        self.runs = {}

    def make_case(self, row, split="test"):
        home = self.home / "cases" / row["id"]
        home.mkdir(mode=0o700, parents=True)
        (home / "manuscript.txt").write_text(self.fixture["manuscript"] + "\n" + row["id"])
        (home / "decision.txt").write_text(self.fixture["decision"] + "\n" + row["id"])
        case = {"schema_version": 1, "id": row["id"], "research_mode": row["mode"],
                "venue_profile_id": "invented_venue", "submission_round": 1,
                "realised_outcome": row["outcome"], "decision_date": "2026-01-01",
                "split": split, "spent_at": None,
                "providers_allowed": {"manuscript": ["anthropic", "openai"], "decision": ["openai"]},
                "manuscript": {"path": "manuscript.txt", "sha256": cal.digest((home / "manuscript.txt").read_bytes())},
                "decision_documents": [{"id": "D1", "path": "decision.txt", "sha256": cal.digest((home / "decision.txt").read_bytes())}]}
        key = {"schema_version": 1, "case_id": row["id"], "prepared_by": "synthetic_preparer",
               "prepared_before_reading_manuscript": True,
               "grounds": [{"id": f"G{i+1}", "statement": quote, "decisive": i < 2,
                            "document_id": "D1", "quote": quote, "quote_sha256": cal.digest(quote.encode())}
                           for i, quote in enumerate(self.fixture["grounds"])]}
        cal.write(home / "case.json", case)
        cal.write(home / "key.json", key)

    def make_protocol(self):
        return {"schema_version": 1, "id": "invented_protocol", "harness_binding": cal.current_binding(["invented_venue"]),
                "cases": [{"case_id": r["id"], "split": "test"} for r in self.fixture["cases"]],
                "seat_roster": [{"role": "department_editor", "vendor": "anthropic"},
                                {"role": "referee_methods", "vendor": "anthropic"},
                                {"role": "department_editor", "vendor": "openai"}],
                "measures": cal.MEASURES,
                "pass_bar": {"per_case": {"decisive_recall_min": .75, "all_recall_min": .5, "focus_min": .25,
                                           "group_probability_min": .5, "brier_skill_min": 0, "log_skill_min": 0},
                             "across_cases": {"min_cases": 1, "min_case_pass_fraction": 1,
                                              "decisive_recall_min": .75, "brier_skill_min": 0, "log_skill_min": 0}},
                "outcome_groups": {"rejection": ["desk_reject", "reject_after_review"],
                                   "other": ["major_revision", "minor_revision", "accept"]},
                "base_rates": {"invented_venue": {"probabilities": {"rejection": .6, "other": .4},
                                                 "source_note": "Invented fixed base rate for a synthetic fixture."}},
                "calibration": {"min_cases": 3, "penalty": 1.0, "venue_groups": {"invented_group": ["invented_venue"]}},
                "changelog": []}

    def cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = cal.main(["--corpus", str(self.home), *map(str, args)])
        return status, stdout.getvalue(), stderr.getvalue()

    def freeze(self):
        cal.write(self.protocol_path, self.protocol)
        return cal.freeze(self.corpus, self.protocol_path)

    def run_case(self, cid, extra=False):
        case_home = self.home / "cases" / cid
        reports = []
        for i, report in enumerate(self.fixture["reports"]):
            path = self.home / f"fixture_report_{i}.json"
            cal.write(path, report)
            reports.append(path)
        seats = [{"id": sid, "role": report["role"], "backend": "mock", "vendor": vendor,
                  "fixture": str(path), "document": str(case_home / "manuscript.txt"),
                  "document_providers_allowed": [vendor]}
                 for sid, vendor, path, report in zip(("a", "b", "c"), ("anthropic", "anthropic", "openai"), reports, self.fixture["reports"])]
        if extra:
            report = copy.deepcopy(self.fixture["reports"][0])
            report["role"] = "associate_editor"
            path = self.home / "extra_report.json"
            cal.write(path, report)
            seats.append({**seats[0], "id": "extra", "role": "associate_editor", "fixture": str(path)})
        plan = {"venue": "invented_venue", "instructions_version": "v1", "seats": seats,
                "out_dir": str(self.home / "runs" / cid)}
        path = self.home / f"plan_{cid}.json"
        cal.write(path, plan)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cal.panel.run_plan(path), 0)
        run = Path(plan["out_dir"])
        self.assertFalse(cal.panel.inspect_run(run)[1])
        self.runs[cid] = run
        return run

    def judged(self, passes=("primary",)):
        for cid in (c["case_id"] for c in self.protocol["cases"]):
            run = self.run_case(cid)
            for label in passes:
                cal.judge(self.corpus, self.protocol_path, cid, run, "mock", self.home / "judgments" / f"{cid}_{label}", label)

    def scored(self, passes=("primary",)):
        self.freeze()
        self.judged(passes)
        return cal.score(self.corpus, self.protocol_path, self.runs, self.base / "scores")

    def test_corpus_security_hash_and_private_diagnostics(self):
        (self.base / ".git").mkdir()
        with self.assertRaisesRegex(cal.Refusal, "corpus_inside_git"):
            cal.Corpus(self.home)
        (self.base / ".git").rmdir()
        nested_git = self.home / "cases/invented_empirical/.git"
        nested_git.mkdir()
        with self.assertRaisesRegex(cal.Refusal, "corpus_inside_git"):
            self.corpus.case("invented_empirical")
        nested_git.rmdir()
        self.home.chmod(0o750)
        with self.assertRaisesRegex(cal.Refusal, "corpus_permissions"):
            cal.Corpus(self.home)
        self.home.chmod(0o700)
        path = self.home / "cases/invented_empirical/manuscript.txt"
        path.write_text("PRIVATE TEXT MUST NOT ESCAPE")
        code, output, error = self.cli("corpus", "check")
        self.assertEqual(code, 1)
        self.assertIn("document_hash_mismatch", output)
        self.assertNotIn("PRIVATE TEXT", output + error)

    def test_corpus_counts_environment_and_missing_location(self):
        self.assertEqual(self.corpus.check()["splits"]["test"]["unspent"], sorted(self.runs or [r["id"] for r in self.fixture["cases"]]))
        with mock.patch.dict(os.environ, {"SWARM_CALIBRATION_HOME": str(self.home)}):
            self.assertEqual(cal.Corpus().path, self.home)
        with mock.patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(cal.Refusal, "corpus_required"):
            cal.Corpus()

    def test_key_quotes_declaration_and_cross_field_checks(self):
        path = self.home / "cases/invented_empirical/key.json"
        key = cal.read(path)
        key["grounds"][0]["quote"] = "fabricated private key quote"
        key["grounds"][0]["quote_sha256"] = cal.digest(key["grounds"][0]["quote"].encode())
        cal.write(path, key)
        with self.assertRaisesRegex(cal.Refusal, "key_quote_not_found"):
            self.corpus.case("invented_empirical")
        key["prepared_before_reading_manuscript"] = False
        cal.write(path, key)
        with self.assertRaisesRegex(cal.Refusal, "invalid_calibration_key"):
            self.corpus.case("invented_empirical")

    def test_spent_irreversible_and_new_test_freeze_refused(self):
        self.corpus.spent("invented_empirical", "observed output")
        self.assertEqual(self.corpus.case("invented_empirical")[0]["split"], "development")
        with self.assertRaisesRegex(cal.Refusal, "case_split_mismatch"):
            self.freeze()
        path = self.home / "cases/invented_empirical/case.json"
        case = cal.read(path)
        case.update(split="test", spent_at=None)
        cal.write(path, case)
        with self.assertRaisesRegex(cal.Refusal, "spent_state_reversed"):
            self.corpus.case("invented_empirical")

    def test_provider_refusal_before_invocation(self):
        self.config["denied"] = {"argv": ["never-run"], "provider": "anthropic", "timeout_seconds": 10}
        cal.write(self.config_path, self.config)
        self.freeze()
        with mock.patch.object(cal.subprocess, "run", side_effect=AssertionError("must not invoke")):
            with self.assertRaisesRegex(cal.Refusal, "provider_not_allowed"):
                cal.judge(self.corpus, self.protocol_path, "invented_empirical", self.home / "absent-run",
                          "denied", self.home / "denied")
        self.assertFalse((self.home / "denied").exists())
        self.assertFalse(any(e["event"] == "judge_start" for e in self.corpus.events()))
        self.assertEqual(self.cli("may-send", "--case", "invented_empirical", "--document", "manuscript", "--provider", "openai")[0], 0)
        self.assertEqual(self.cli("may-send", "--case", "invented_empirical", "--document", "decision", "--provider", "anthropic")[0], 1)

    def test_unfrozen_protocol_and_amendment_integrity(self):
        with self.assertRaisesRegex(cal.Refusal, "protocol_not_frozen"):
            cal.score(self.corpus, self.protocol_path, {}, self.base / "scores")
        frozen = self.freeze()
        cal.amend(self.corpus, self.protocol_path, "Synthetic explanatory amendment.")
        self.assertEqual(cal.load_protocol(self.corpus, self.protocol_path)[1], frozen["protocol_sha256"])
        events = self.corpus.events()
        self.assertEqual(events[-1]["event"], "amend")
        changed = cal.read(self.protocol_path)
        changed["pass_bar"]["per_case"]["focus_min"] = .9
        cal.write(self.protocol_path, changed)
        with self.assertRaisesRegex(cal.Refusal, "frozen_protocol_changed"):
            cal.load_protocol(self.corpus, self.protocol_path)

    def test_changed_measure_binding_and_silent_amendment_refused(self):
        self.freeze()
        changed = copy.deepcopy(self.protocol)
        changed["measures"]["focus"] = "A different measure."
        cal.write(self.protocol_path, changed)
        with self.assertRaisesRegex(cal.Refusal, "unsupported_measure_definition"):
            cal.load_protocol(self.corpus, self.protocol_path)
        changed = copy.deepcopy(self.protocol)
        changed["changelog"].append({"at": "2026-01-01T00:00:00Z", "entry": "silent"})
        cal.write(self.protocol_path, changed)
        with self.assertRaisesRegex(cal.Refusal, "unjournaled_amendment"):
            cal.load_protocol(self.corpus, self.protocol_path)

    def test_run_instruction_binding_mismatch(self):
        self.freeze()
        cid = "invented_empirical"
        (self.venues / "reviewer_instructions.md").write_text("Changed synthetic {ROLE} / {VENUE_PROFILE} instruction.")
        manifest = cal.read(self.venues / "manifest.json")
        manifest["sha256"]["reviewer_instructions.md"] = cal.digest((self.venues / "reviewer_instructions.md").read_bytes())
        cal.write(self.venues / "manifest.json", manifest)
        run = self.run_case(cid)
        with self.assertRaisesRegex(cal.Refusal, "run_binding_mismatch"):
            cal.prepare_run(self.corpus, self.protocol, cid, run)

    def test_all_scoring_measures_against_hand_computation(self):
        scores = self.scored()
        row = next(r for r in scores["cases"] if r["case_id"] == "invented_empirical")
        d = row["decision"]
        self.assertAlmostEqual(d["realised_group_probability"], .425, places=6)
        self.assertAlmostEqual(d["realised_outcome_probability"], .25, places=6)
        self.assertAlmostEqual(d["per_vendor"]["anthropic"]["realised_group_probability"], .55, places=6)
        self.assertAlmostEqual(d["per_vendor"]["openai"]["realised_group_probability"], .3, places=6)
        self.assertAlmostEqual(d["per_vendor"]["anthropic"]["realised_outcome_probability"], .4, places=6)
        self.assertAlmostEqual(d["per_vendor"]["openai"]["realised_outcome_probability"], .1, places=6)
        self.assertAlmostEqual(row["proper_scores"]["brier"], 2 * .575 ** 2, places=6)
        self.assertAlmostEqual(row["proper_scores"]["logarithmic"], -math.log(.425), places=6)
        self.assertAlmostEqual(row["base_rate_scores"]["brier"], .32, places=6)
        self.assertAlmostEqual(row["base_rate_scores"]["logarithmic"], -math.log(.6), places=6)
        m = row["passes"]["primary"]
        self.assertEqual(m["ground_recall"]["pooled"]["by_ground"], {"G1": 1, "G2": 1, "G3": .5})
        self.assertAlmostEqual(m["ground_recall"]["pooled"]["decisive"], 1, places=6)
        self.assertAlmostEqual(m["ground_recall"]["pooled"]["all"], 2.5 / 3, places=6)
        self.assertAlmostEqual(m["ground_recall"]["per_vendor"]["anthropic"]["all"], 2.5 / 3, places=6)
        self.assertAlmostEqual(m["ground_recall"]["per_vendor"]["openai"]["decisive"], .25, places=6)
        self.assertAlmostEqual(m["ground_recall"]["per_vendor"]["openai"]["all"], .5 / 3, places=6)
        self.assertAlmostEqual(m["focus"]["per_seat"]["a"], 2 / 3, places=6)
        self.assertAlmostEqual(m["focus"]["per_vendor"]["anthropic"], .5, places=6)
        self.assertAlmostEqual(m["focus"]["pooled"], 5 / 12, places=6)
        self.assertEqual(m["verdict"]["fault_finding"], "pass")
        self.assertEqual(m["verdict"]["decision_forecast"], "fail")
        self.assertEqual(row["agreement"]["fraction"], None)
        self.assertEqual(scores["verdict"], "fail")
        aggregate = scores["aggregate"]["primary"]
        self.assertAlmostEqual(aggregate["forecast_case_pass_fraction"], 2 / 3, places=6)
        self.assertAlmostEqual(aggregate["decisive_recall"], 1, places=6)
        self.assertAlmostEqual(aggregate["mean_brier_skill"], (.32 + .72 * 2 - 2 * .575 ** 2 - 4 * .425 ** 2) / 3, places=6)
        self.assertEqual(aggregate["fault_finding"], "pass")
        for r in scores["cases"]:
            p = .425 if r["realised_group"] == "rejection" else .575
            base = .6 if r["realised_group"] == "rejection" else .4
            self.assertAlmostEqual(r["skill"]["brier"], 2 * ((1 - base) ** 2 - (1 - p) ** 2), places=6)
            self.assertAlmostEqual(r["skill"]["logarithmic"], math.log(p / base), places=6)

    def test_counted_seats_come_from_summary_and_protocol_roles(self):
        self.freeze()
        run = self.run_case("invented_empirical", extra=True)
        _, _, seats, excluded, _, _, _ = cal.prepare_run(self.corpus, self.protocol, "invented_empirical", run)
        summary = cal.panel.summarize(run)
        self.assertEqual(seats, [s for s in summary["seats"] if s["seat"] != "extra"])
        self.assertEqual(excluded[-1]["id"], "extra")
        original = cal.panel.summarize
        sentinel = {"id": "excluded_sentinel", "reason": "fixture_only"}
        def summarized(path):
            value = original(path)
            value["excluded_seats"].append(sentinel)
            return value
        with mock.patch.object(cal.panel, "summarize", side_effect=summarized):
            self.assertIn(sentinel, cal.prepare_run(self.corpus, self.protocol, "invented_empirical", run)[3])

    def test_fabricated_quotes_discarded_and_passes_contested(self):
        self.freeze()
        self.judged()
        self.config["mock"]["argv"].extend(["--variant", "fabricated"])
        cal.write(self.config_path, self.config)
        for cid, run in self.runs.items():
            cal.judge(self.corpus, self.protocol_path, cid, run, "mock", self.home / f"fabricated_{cid}", "second")
        scores = cal.score(self.corpus, self.protocol_path, self.runs, self.base / "scores")
        for row in scores["cases"]:
            self.assertEqual(row["agreement"]["contested_grounds"], ["G1"])
            self.assertAlmostEqual(row["agreement"]["fraction"], 7 / 9)
            second = row["passes"]["second"]
            self.assertEqual(second["ground_recall"]["pooled"]["by_ground"]["G1"], 0)
            self.assertEqual(second["ground_recall"]["pooled"]["decisive"], .5)
            self.assertTrue(all(d["reason"] == "quote_not_found" for d in second["discarded"]))
        cal.report(self.corpus, self.base / "scores", self.base / "report.md")
        report = (self.base / "report.md").read_text()
        self.assertIn("contested grounds G1", report)
        self.assertIn("| primary |", report)
        self.assertIn("| second |", report)
        self.assertIn("shares a seat vendor", report)
        self.assertNotIn(self.fixture["grounds"][0], report)

    def test_judgment_evidence_and_score_tampering_refused(self):
        self.scored()
        cid = "invented_empirical"
        path = self.home / "judgments" / f"{cid}_primary" / "output.txt"
        path.write_text("{}")
        with self.assertRaisesRegex(cal.Refusal, "scorer_evidence_changed"):
            cal.score(self.corpus, self.protocol_path, self.runs, self.base / "other_scores")
        path = self.base / "scores/scores.json"
        value = cal.read(path)
        value["cases"][0]["skill"]["brier"] += 1
        cal.write(path, value)
        with self.assertRaisesRegex(cal.Refusal, "scores_not_journaled"):
            cal.load_scores(self.corpus, path.parent)

    def test_calibration_known_answer_and_prior_base_rate(self):
        # At a=0,b=1 the six symmetric predictions sum to exactly three,
        # observed y=1 for x>0 gives slope >1 with a known independent root.
        observations = [(.2, 0, .5), (.3, 0, .5), (.4, 0, .5), (.6, 1, .5), (.7, 1, .5), (.8, 1, .5)]
        result = cal.fit_logistic(observations, 1)
        self.assertAlmostEqual(result["intercept"], 0, places=4)
        # Solve the one-dimensional first-order condition independently.
        lo, hi = 1., 4.
        for _ in range(100):
            b = (lo + hi) / 2
            gradient = b - 1 + sum((1 / (1 + math.exp(-b * math.log(p / (1 - p)))) - y) * math.log(p / (1 - p)) for p, y, _ in observations)
            if gradient > 0:
                hi = b
            else:
                lo = b
        self.assertAlmostEqual(result["slope"], (lo + hi) / 2, places=4)
        asymmetric = [(.1, 0, .65), (.3, 1, .65), (.8, 1, .65)]
        fit = cal.fit_logistic(asymmetric, 2)
        self.assertAlmostEqual(sum(cal.sigmoid(fit["prior_intercept"] + cal.logit(p)) for p, _, _ in asymmetric) / 3, .65, places=10)

    def test_calibration_loo_base_rates_and_insufficient_cases(self):
        scores = self.scored()
        out = self.base / "calibration.json"
        result = cal.calibrate(self.corpus, [self.base / "scores"], out)
        group = result["groups"]["invented_group"]
        self.assertEqual(group["status"], "fitted")
        self.assertAlmostEqual(group["loo_scores"]["base_rate"]["brier"], (.32 + 2 * .72) / 3, places=6)
        self.assertAlmostEqual(group["loo_scores"]["base_rate"]["logarithmic"], (-math.log(.6) - 2 * math.log(.4)) / 3, places=6)
        self.assertEqual(len(group["loo_predictions"]), 3)
        ys = [int(r["realised_group"] == "rejection") for r in scores["cases"]]
        predictions = [group["loo_predictions"][r["case_id"]] for r in scores["cases"]]
        expected = sum(2 * (p - y) ** 2 for p, y in zip(predictions, ys)) / 3
        self.assertAlmostEqual(group["loo_scores"]["recalibrated_panel"]["brier"], expected, places=6)

    def test_insufficient_cases_has_no_fit(self):
        self.protocol["calibration"]["min_cases"] = 4
        self.scored()
        result = cal.calibrate(self.corpus, [self.base / "scores"], self.base / "calibration.json")
        group = result["groups"]["invented_group"]
        self.assertEqual(group["status"], "insufficient_cases")
        self.assertNotIn("fit", group)
        self.assertNotIn("loo_scores", group)
        self.assertIn("base_rate", group["descriptive_scores"])

    def test_development_cases_never_confer_authority(self):
        for item in self.protocol["cases"]:
            item["split"] = "development"
            path = self.home / "cases" / item["case_id"] / "case.json"
            case = cal.read(path)
            case["split"] = "development"
            cal.write(path, case)
        self.scored()
        result = cal.authority(self.corpus, self.protocol_path, self.base / "scores", self.base / "authority.json")
        for kind in ("fault_finding", "decision_forecast"):
            self.assertTrue(all(e["authority"] == "advisory" for e in result[kind]))

    def test_authority_mode_binding_and_independent_fault_forecast(self):
        self.scored()
        path = self.base / "authority.json"
        result = cal.authority(self.corpus, self.protocol_path, self.base / "scores", path)
        fault = {e["scope"]["research_modes"][0]: e["decision_on_bars"] for e in result["fault_finding"]}
        forecast = {e["scope"]["research_modes"][0]: e["decision_on_bars"] for e in result["decision_forecast"]}
        self.assertEqual(fault, {"empirical": "gating", "modeling": "gating", "hybrid": "gating"})
        self.assertEqual(forecast, {"empirical": "advisory", "modeling": "gating", "hybrid": "gating"})
        self.assertEqual(cal.authority_show(path, self.protocol["harness_binding"], self.corpus), {**result, "verified": True})
        other = copy.deepcopy(self.protocol["harness_binding"])
        other["models_sha256"] = "0" * 64
        for kind in ("fault_finding", "decision_forecast"):
            self.assertTrue(all(e["authority"] == "advisory" for e in cal.authority_show(path, other)[kind]))
        self.assertEqual(self.cli("authority", "show", "--out", path, "--binding", json.dumps(other))[0], 0)

    def test_only_covered_mode_can_gain_authority(self):
        self.protocol["cases"] = [c for c in self.protocol["cases"] if c["case_id"] == "invented_modeling"]
        self.scored()
        result = cal.authority(self.corpus, self.protocol_path, self.base / "scores", self.base / "authority.json")
        for kind in ("fault_finding", "decision_forecast"):
            self.assertEqual(len(result[kind]), 1)
            self.assertEqual(result[kind][0]["scope"]["research_modes"], ["modeling"])
            self.assertEqual(result[kind][0]["decision_on_bars"], "gating")
            self.assertEqual(result[kind][0]["authority"], "advisory")

    def test_byte_stable_scores_calibration_authority_and_report(self):
        self.scored()
        first = (self.base / "scores/scores.json").read_bytes()
        cal.score(self.corpus, self.protocol_path, self.runs, self.base / "scores")
        self.assertEqual(first, (self.base / "scores/scores.json").read_bytes())
        for i in (1, 2):
            cal.calibrate(self.corpus, [self.base / "scores"], self.base / f"calibration{i}.json")
            cal.authority(self.corpus, self.protocol_path, self.base / "scores", self.base / f"authority{i}.json", self.base / f"calibration{i}.json")
            cal.report(self.corpus, self.base / "scores", self.base / f"report{i}.md")
        for stem, suffix in (("calibration", "json"), ("authority", "json"), ("report", "md")):
            self.assertEqual((self.base / f"{stem}1.{suffix}").read_bytes(), (self.base / f"{stem}2.{suffix}").read_bytes())
        for i in (1, 2):
            self.assertTrue(cal.authority_show(self.base / f"authority{i}.json", self.protocol["harness_binding"],
                                               self.corpus)["verified"])

    def test_timeout_is_journaled_without_printing_private_output(self):
        self.freeze()
        cid = "invented_empirical"
        run = self.run_case(cid)
        with mock.patch.object(cal.subprocess, "run", side_effect=subprocess.TimeoutExpired(["mock"], 10, output=b"PRIVATE QUOTE")):
            code, output, error = self.cli("judge", "--protocol", self.protocol_path, "--case", cid, "--run", run,
                                           "--scorer", "mock", "--out", self.home / "timeout")
        self.assertEqual(code, 1)
        self.assertNotIn("PRIVATE QUOTE", output + error)
        end = self.corpus.events()[-1]
        self.assertEqual(end["status"], "scorer_timeout")
        for field in ("argv", "prompt_sha256", "output_sha256", "exit_status", "elapsed_seconds"):
            self.assertIn(field, end)

    def test_outputs_inside_checkout_refused(self):
        with self.assertRaisesRegex(cal.Refusal, "output_inside_git"):
            cal.write(ROOT / "reports/status/panel_authority.json", {})

    def test_scorer_configuration_matches_panel_no_tools_argv(self):
        self.assertEqual(self.config["claude"]["argv"], cal.panel.claude_argv(self.config["claude"]["model_alias"]))

    def test_claude_envelope_plain_and_fenced_json_and_error(self):
        value = {"judgments": []}
        for text in (json.dumps(value), "```json\n" + json.dumps(value) + "\n```"):
            self.assertEqual(cal.scorer_output(json.dumps({"result": text}).encode(), "anthropic"), value)
        with self.assertRaisesRegex(cal.Refusal, "invalid_scorer_envelope"):
            cal.scorer_output(json.dumps({"result": json.dumps(value), "is_error": True}).encode(), "anthropic")

    def test_missing_case_record_and_private_symlink_refused(self):
        missing = self.home / "cases" / "orphan"
        missing.mkdir()
        cal.write(missing / "key.json", {})
        self.assertFalse(self.corpus.check()["ok"])
        (self.home / "escape").symlink_to(self.base)
        with self.assertRaisesRegex(cal.Refusal, "outside_corpus"):
            self.corpus.private(self.home / "escape/private.txt")

    def test_calibration_pools_disjoint_compatible_frozen_protocols(self):
        original = copy.deepcopy(self.protocol)
        self.protocol["cases"] = original["cases"][:1]
        self.freeze()
        second = copy.deepcopy(original)
        second["id"] = "invented_second_protocol"
        second["cases"] = original["cases"][1:]
        second_path = self.home / "second_protocol.json"
        cal.write(second_path, second)
        cal.freeze(self.corpus, second_path)
        self.judged()
        cal.score(self.corpus, self.protocol_path, self.runs, self.base / "scores_first")
        second_runs = {}
        for item in second["cases"]:
            cid = item["case_id"]
            run = self.run_case(cid)
            second_runs[cid] = run
            cal.judge(self.corpus, second_path, cid, run, "mock", self.home / f"judge_{cid}")
        cal.score(self.corpus, second_path, second_runs, self.base / "scores_second")
        directories = [self.base / "scores_first", self.base / "scores_second"]
        result = cal.calibrate(self.corpus, directories, self.base / "pooled.json")
        self.assertEqual(result["groups"]["invented_group"]["n_cases"], 3)
        self.assertEqual(len(result["protocols"]), 2)
        self.assertEqual(result, cal.calibrate(self.corpus, directories[::-1], self.base / "pooled_reverse.json"))

    def test_amendment_after_output_has_explicit_journal_flag(self):
        self.freeze()
        cid = "invented_empirical"
        run = self.run_case(cid)
        cal.judge(self.corpus, self.protocol_path, cid, run, "mock", self.home / "judgment")
        cal.amend(self.corpus, self.protocol_path, "Explanatory note after reading output.")
        self.assertTrue(self.corpus.events()[-1]["after_output"])

    def test_panel_summary_and_journal_symlinks_cannot_write_outside_corpus(self):
        self.freeze()
        cid = "invented_empirical"
        run = self.run_case(cid)
        escaped = self.base / "must_not_be_written.json"
        (run / "summary.json").symlink_to(escaped)
        with self.assertRaisesRegex(cal.Refusal, "outside_corpus"):
            cal.prepare_run(self.corpus, self.protocol, cid, run)
        self.assertFalse(escaped.exists())
        # A dangling symlink must be checked before the existence test too.
        (self.home / "journal.jsonl").unlink()
        (self.home / "journal.jsonl").symlink_to(escaped)
        with self.assertRaisesRegex(cal.Refusal, "outside_corpus"):
            self.corpus.journal("must_not_append")
        self.assertFalse(escaped.exists())

    def test_manual_spend_after_freeze_is_development(self):
        self.protocol["cases"] = self.protocol["cases"][:1]
        self.freeze()
        cid = self.protocol["cases"][0]["case_id"]
        self.corpus.spent(cid, "read outside the harness")
        self.judged()
        scores = cal.score(self.corpus, self.protocol_path, self.runs, self.base / "scores")
        self.assertEqual(scores["cases"][0]["split"], "development")
        self.assertEqual(scores["cases"][0]["split_reason"], "content_read_earlier")
        event = next(e for e in self.corpus.events() if e["event"] == "spent")
        self.assertIsNone(event["protocol_sha256"])
        self.assertIsNone(event["run_sha256"])
        self.assertIn("actor", event)
        result = cal.authority(self.corpus, self.protocol_path, self.base / "scores", self.base / "authority.json")
        self.assertTrue(all(e["authority"] == "advisory" for e in result["fault_finding"]))

    def test_overlapping_frozen_protocols_refused(self):
        first = self.freeze()
        second = copy.deepcopy(self.protocol)
        second["id"] = "overlapping"
        second["pass_bar"]["per_case"]["focus_min"] = 0
        path = self.home / "overlapping.json"
        cal.write(path, second)
        with self.assertRaisesRegex(cal.Refusal, "case_frozen_elsewhere.*" + first["protocol_sha256"]):
            cal.freeze(self.corpus, path)
        self.assertEqual(self.cli("authority", "--protocol", path, "--scores", self.base / "absent",
                                  "--out", self.base / "authority.json")[0], 1)
        self.assertFalse((self.base / "authority.json").exists())

    def test_failed_attempt_cannot_be_replaced_by_fresh_run(self):
        self.protocol["cases"] = self.protocol["cases"][:1]
        self.fixture["reports"] = copy.deepcopy(self.fixture["reports"])
        self.scored()
        cid = self.protocol["cases"][0]["case_id"]
        fresh = self.home / "fresh-run"
        shutil.copytree(self.runs[cid], fresh)
        with self.assertRaisesRegex(cal.Refusal, "run_already_bound"):
            cal.judge(self.corpus, self.protocol_path, cid, fresh, "mock", self.home / "retry", "retry")
        with self.assertRaisesRegex(cal.Refusal, "run_already_bound"):
            cal.score(self.corpus, self.protocol_path, {cid: fresh}, self.base / "retry-scores")
        result = cal.authority(self.corpus, self.protocol_path, self.base / "scores", self.base / "authority.json")
        self.assertEqual(result["decision_forecast"][0]["decision_on_bars"], "advisory")
        self.assertEqual(result["decision_forecast"][0]["authority"], "advisory")

    def test_binding_precedes_reads_and_rejects_replaced_run_contents(self):
        self.freeze()
        cid = self.protocol["cases"][0]["case_id"]
        run = self.run_case(cid)
        original = Path.read_bytes
        def reading(path):
            if path.is_relative_to(run):
                bound = [e for e in self.corpus.events() if e["event"] == "run_bound"]
                self.assertEqual(len(bound), 1)
                self.assertEqual(bound[0]["case_id"], cid)
                self.assertEqual(bound[0]["protocol_sha256"], cal.protocol_hash(self.protocol))
            return original(path)
        with mock.patch.object(Path, "read_bytes", reading):
            cal.prepare_run(self.corpus, self.protocol, cid, run)
        event = next(e for e in self.corpus.events() if e["event"] == "spent")
        self.assertEqual(event["protocol_sha256"], cal.protocol_hash(self.protocol))
        self.assertIn("manuscript_sha256", event)
        self.assertIn("decision_document_sha256", event)
        (run / "a/report.json").write_text("{}")
        with self.assertRaisesRegex(cal.Refusal, "run_already_bound"):
            cal.prepare_run(self.corpus, self.protocol, cid, run)

    def test_spent_by_other_protocol_and_before_freeze_remain_visible(self):
        self.protocol["cases"] = self.protocol["cases"][:1]
        self.freeze()
        cid = self.protocol["cases"][0]["case_id"]
        case_path = self.home / "cases" / cid / "case.json"
        case = cal.read(case_path)
        case["split"] = "development"
        cal.write(case_path, case)
        development = copy.deepcopy(self.protocol)
        development.update(id="development_protocol", cases=[{"case_id": cid, "split": "development"}])
        path = self.home / "development.json"
        cal.write(path, development)
        cal.freeze(self.corpus, path)
        run = self.run_case(cid)
        cal.judge(self.corpus, path, cid, run, "mock", self.home / "development-judgments")
        cal.judge(self.corpus, self.protocol_path, cid, run, "mock", self.home / "original-judgments")
        scores = cal.score(self.corpus, self.protocol_path, {cid: run}, self.base / "scores")
        self.assertEqual(scores["cases"][0]["split_reason"], "content_read_earlier")
        self.assertEqual(scores["cases"][0]["split"], "development")
        development["id"] = "spent_development_protocol"
        cal.write(path, development)
        cal.freeze(self.corpus, path)
        cal.judge(self.corpus, path, cid, run, "mock", self.home / "spent-judgments")
        scores = cal.score(self.corpus, path, {cid: run}, self.base / "spent-scores")
        self.assertEqual(scores["cases"][0]["split_reason"], "development_at_freeze")

    def test_fixture_scorer_alone_forces_advisory(self):
        summarize = cal.panel.summarize
        def without_mock_flag(run):
            summary = summarize(run)
            summary["contains_mock"] = False
            return summary
        with mock.patch.object(cal.panel, "summarize", side_effect=without_mock_flag):
            self.scored()
        result = cal.authority(self.corpus, self.protocol_path, self.base / "scores", self.base / "authority.json")
        self.assertEqual(result["fault_finding"][0]["decision_on_bars"], "gating")
        self.assertEqual(result["fault_finding"][0]["authority"], "advisory")
        self.assertEqual(result["fault_finding"][0]["reason"], "mock_evidence")

    def test_mock_seat_alone_forces_advisory(self):
        self.config["mock"]["fixture"] = False
        cal.write(self.config_path, self.config)
        self.scored()
        result = cal.authority(self.corpus, self.protocol_path, self.base / "scores", self.base / "authority.json")
        self.assertEqual(result["fault_finding"][0]["decision_on_bars"], "gating")
        self.assertEqual(result["fault_finding"][0]["authority"], "advisory")
        self.assertEqual(result["fault_finding"][0]["reason"], "mock_evidence")

    def test_authority_requires_latest_score_covering_every_pass(self):
        self.scored()
        cal.authority(self.corpus, self.protocol_path, self.base / "scores", self.base / "before.json")
        self.config["mock"]["argv"].extend(["--variant", "different"])
        cal.write(self.config_path, self.config)
        for cid, run in self.runs.items():
            cal.judge(self.corpus, self.protocol_path, cid, run, "mock", self.home / f"later_{cid}", "later")
        with self.assertRaisesRegex(cal.Refusal, "scores_stale"):
            cal.authority(self.corpus, self.protocol_path, self.base / "scores", self.base / "stale.json")
        stale = cal.authority_show(self.base / "before.json", self.protocol["harness_binding"], self.corpus)
        self.assertFalse(stale["verified"])
        self.assertTrue(all(e["authority"] == "advisory" and e["reason"] == "unverified"
                            for kind in ("fault_finding", "decision_forecast") for e in stale[kind]))
        scores = cal.score(self.corpus, self.protocol_path, self.runs, self.base / "latest")
        self.assertTrue(all(set(r["passes"]) == {"primary", "later"} for r in scores["cases"]))
        result = cal.authority(self.corpus, self.protocol_path, self.base / "latest", self.base / "authority.json")
        self.assertTrue(all(e["decision_on_bars"] == "advisory" for e in result["fault_finding"]))
        with self.assertRaisesRegex(cal.Refusal, "scores_stale"):
            cal.authority(self.corpus, self.protocol_path, self.base / "scores", self.base / "selected.json")

    def test_authority_record_verified_against_journal(self):
        self.scored()
        path = self.base / "authority.json"
        result = cal.authority(self.corpus, self.protocol_path, self.base / "scores", path)
        event = self.corpus.events()[-1]
        self.assertEqual(event["event"], "authority_complete")
        self.assertEqual(event["sha256"], cal.digest(path.read_bytes()))
        self.assertEqual(result["journal_previous_sha256"], event["previous_sha256"])
        with mock.patch.object(self.corpus, "events", return_value=self.corpus.events()[:-1]):
            self.assertFalse(cal.authority_show(path, self.protocol["harness_binding"], self.corpus)["verified"])
        status, output, _ = self.cli("authority", "show", "--out", path,
                                     "--binding", json.dumps(self.protocol["harness_binding"]))
        self.assertEqual(status, 0)
        self.assertTrue(json.loads(output)["verified"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cal.main(["authority", "show", "--corpus", str(self.home), "--out", str(path),
                                       "--binding", json.dumps(self.protocol["harness_binding"])]), 0)
        output = io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=True), contextlib.redirect_stdout(output):
            status = cal.main(["authority", "show", "--out", str(path), "--binding",
                               json.dumps(self.protocol["harness_binding"])])
        self.assertEqual(status, 1)
        self.assertFalse(json.loads(output.getvalue())["verified"])
        result["fault_finding"][0]["authority"] = "gating"
        cal.write(path, result)
        self.assertFalse(cal.authority_show(path, self.protocol["harness_binding"], self.corpus)["verified"])

    def test_mock_seats_and_fixture_scorers_never_confer_authority(self):
        self.assertTrue(self.config["mock"]["fixture"])
        self.scored()
        result = cal.authority(self.corpus, self.protocol_path, self.base / "scores", self.base / "authority.json")
        for kind in ("fault_finding", "decision_forecast"):
            for entry in result[kind]:
                self.assertEqual(entry["authority"], "advisory")
                self.assertEqual(entry["reason"], "mock_evidence")
                self.assertTrue(entry["evidence"]["rows"][0]["contains_mock"])
                self.assertEqual(entry["evidence"]["rows"][0]["scorers"],
                                 [{"id": "mock", "fixture": True}])

    def test_duplicate_case_content_spent_and_frozen_refused(self):
        cid = "invented_empirical"
        self.corpus.spent(cid, "observed")
        original = self.home / "cases" / cid
        duplicate = self.home / "cases/copied_case"
        shutil.copytree(original, duplicate)
        case, key = cal.read(duplicate / "case.json"), cal.read(duplicate / "key.json")
        case.update(id="copied_case", split="test", spent_at=None)
        key["case_id"] = "copied_case"
        cal.write(duplicate / "case.json", case)
        cal.write(duplicate / "key.json", key)
        for source in ("spent", "frozen"):
            with self.subTest(source=source):
                if source == "frozen":
                    (self.home / "journal.jsonl").unlink()
                    case["id"] = cid
                    cal.write(original / "case.json", case)
                    self.protocol["cases"] = [{"case_id": cid, "split": "test"}]
                    self.freeze()
                with self.assertRaisesRegex(cal.Refusal, "duplicate_case_content.*" + cid):
                    self.corpus.case("copied_case")
                other = copy.deepcopy(self.protocol)
                other.update(id="duplicate_protocol", cases=[{"case_id": "copied_case", "split": "test"}])
                path = self.home / "duplicate_protocol.json"
                cal.write(path, other)
                with self.assertRaisesRegex(cal.Refusal, "duplicate_case_content.*" + cid):
                    cal.freeze(self.corpus, path)
        events = self.corpus.events()
        self.assertIn("manuscript_sha256", events[-1]["cases"][0])
        self.assertIn("decision_document_sha256", events[-1]["cases"][0])

    def test_load_scores_rejects_different_protocol_at_recorded_path(self):
        self.scored()
        changed = copy.deepcopy(self.protocol)
        changed["id"] = "replacement"
        changed["cases"] = [{"case_id": "fresh_case", "split": "test"}]
        self.make_case({"id": "fresh_case", "mode": "empirical", "outcome": "accept"})
        path = self.home / "replacement.json"
        cal.write(path, changed)
        cal.freeze(self.corpus, path)
        cal.write(self.protocol_path, changed)
        with self.assertRaisesRegex(cal.Refusal, "protocol_changed_since_score"):
            cal.load_scores(self.corpus, self.base / "scores")

    def test_duplicate_manuscript_or_any_decision_document_is_sufficient(self):
        cid = "invented_empirical"
        self.protocol["cases"] = [{"case_id": cid, "split": "test"}]
        self.freeze()
        for changed_document in ("manuscript", "decision_documents"):
            with self.subTest(changed_document=changed_document):
                duplicate_id = "copy_" + changed_document
                duplicate = self.home / "cases" / duplicate_id
                shutil.copytree(self.home / "cases" / cid, duplicate)
                case, key = cal.read(duplicate / "case.json"), cal.read(duplicate / "key.json")
                case["id"], key["case_id"] = duplicate_id, duplicate_id
                doc = case["manuscript"] if changed_document == "manuscript" else case["decision_documents"][0]
                document_path = duplicate / doc["path"]
                document_path.write_text(document_path.read_text() + "\nDistinct synthetic content.")
                doc["sha256"] = cal.digest(document_path.read_bytes())
                cal.write(duplicate / "case.json", case)
                cal.write(duplicate / "key.json", key)
                with self.assertRaisesRegex(cal.Refusal, "duplicate_case_content.*" + cid):
                    self.corpus.case(duplicate_id)

    def test_run_preflight_refusals_leave_journal_unchanged(self):
        self.protocol["cases"] = self.protocol["cases"][:1]
        self.freeze()
        cid = self.protocol["cases"][0]["case_id"]
        run = self.run_case(cid)
        journal = self.home / "journal.jsonl"
        before = journal.read_bytes()
        out = self.home / "judgments"
        original_open = Path.open

        def no_run_reads(path, *args, **kwargs):
            self.assertFalse(path.is_relative_to(run), "preflight opened a run file")
            return original_open(path, *args, **kwargs)

        with mock.patch.object(Path, "open", no_run_reads):
            with self.assertRaisesRegex(cal.Refusal, "run_missing"):
                cal.judge(self.corpus, self.protocol_path, cid, run.with_name("typo"), "mock", out)
            self.assertEqual(journal.read_bytes(), before)
            with self.assertRaisesRegex(cal.Refusal, "run_not_directory"):
                cal.judge(self.corpus, self.protocol_path, cid, run / "plan.json", "mock", out)
            self.assertEqual(journal.read_bytes(), before)
            link = run / "linked"
            link.symlink_to(self.home, target_is_directory=True)
            with self.assertRaisesRegex(cal.Refusal, "run_symlink_refused"):
                cal.judge(self.corpus, self.protocol_path, cid, run, "mock", out)
            link.unlink()
            self.assertEqual(journal.read_bytes(), before)
            for destination in (run, run / "judgments"):
                with self.assertRaisesRegex(cal.Refusal, "output_inside_run"):
                    cal.judge(self.corpus, self.protocol_path, cid, run, "mock", destination)
                self.assertEqual(journal.read_bytes(), before)
            plan = run / "plan.json"
            plan.rename(run / "saved_plan")
            with self.assertRaisesRegex(cal.Refusal, "run_plan_missing"):
                cal.judge(self.corpus, self.protocol_path, cid, run, "mock", out)
            plan.mkdir()
            with self.assertRaisesRegex(cal.Refusal, "run_plan_not_regular"):
                cal.judge(self.corpus, self.protocol_path, cid, run, "mock", out)
            plan.rmdir()
            (run / "saved_plan").rename(plan)
            self.assertEqual(journal.read_bytes(), before)
            with self.assertRaisesRegex(cal.Refusal, "output_inside_run"):
                cal.score(self.corpus, self.protocol_path, {cid: run}, run / "scores")
            self.assertEqual(journal.read_bytes(), before)
        # A link outside the corpus may name the corpus; links inside the run refuse.
        alias = self.base / "corpus_alias"
        alias.symlink_to(self.home, target_is_directory=True)
        with mock.patch.object(cal.getpass, "getuser", side_effect=KeyError("unknown uid")):
            cal.judge(self.corpus, self.protocol_path, cid, alias / run.relative_to(self.home), "mock", out)
        spend = next(e for e in self.corpus.events() if e["event"] == "spent")
        self.assertEqual(spend["actor"], str(os.getuid()))
        self.assertEqual(cal.score(self.corpus, self.protocol_path, {cid: run}, self.base / "scores")["cases"][0]["split"], "test")
        retry = {**self.protocol, "id": "retry_freeze"}
        retry_path = self.home / "retry.json"
        cal.write(retry_path, retry)
        with self.assertRaisesRegex(cal.Refusal, "case_already_read"):
            cal.freeze(self.corpus, retry_path)

    def test_development_duplicate_read_precedes_bound_test_attempt(self):
        self.protocol["cases"] = self.protocol["cases"][:1]
        self.freeze()
        cid = self.protocol["cases"][0]["case_id"]
        duplicate = self.home / "cases/copied_case"
        shutil.copytree(self.home / "cases" / cid, duplicate)
        case, key = cal.read(duplicate / "case.json"), cal.read(duplicate / "key.json")
        case.update(id="copied_case", split="development")
        key["case_id"] = "copied_case"
        cal.write(duplicate / "case.json", case)
        cal.write(duplicate / "key.json", key)
        development = copy.deepcopy(self.protocol)
        development.update(id="development", cases=[{"case_id": "copied_case", "split": "development"}])
        path = self.home / "development.json"
        cal.write(path, development)
        cal.freeze(self.corpus, path)
        run = self.run_case("copied_case")
        cal.judge(self.corpus, path, "copied_case", run, "mock", self.home / "copy-judgments")
        case_path = self.home / "cases" / cid / "case.json"
        case = cal.read(case_path)
        case["split"] = "development"
        cal.write(case_path, case)
        frozen = next(e for e in self.corpus.events() if e["event"] == "freeze")
        run_hash = cal.digest(str(run).encode())
        self.assertEqual(cal.evidence_split(self.corpus, cal.protocol_hash(self.protocol), frozen,
                                           frozen["cases"][0], run_hash), ("development", "content_read_earlier"))
        with self.assertRaisesRegex(cal.Refusal, "duplicate_case_content:copied_case"):
            self.corpus.case(cid)

    def test_freeze_rejects_duplicate_when_first_case_is_test(self):
        cid = self.protocol["cases"][0]["case_id"]
        duplicate = self.home / "cases/copied_case"
        shutil.copytree(self.home / "cases" / cid, duplicate)
        case, key = cal.read(duplicate / "case.json"), cal.read(duplicate / "key.json")
        case.update(id="copied_case", split="development")
        key["case_id"] = "copied_case"
        cal.write(duplicate / "case.json", case)
        cal.write(duplicate / "key.json", key)
        self.protocol["cases"] = [{"case_id": cid, "split": "test"},
                                  {"case_id": "copied_case", "split": "development"}]
        with self.assertRaisesRegex(cal.Refusal, "duplicate_case_content"):
            self.freeze()
        self.assertEqual(self.corpus.events(), [])

    def test_spent_timestamp_and_prior_read_cannot_create_test_evidence(self):
        cid = self.protocol["cases"][0]["case_id"]
        self.protocol["cases"] = [{"case_id": cid, "split": "test"}]
        case_path = self.home / "cases" / cid / "case.json"
        case = cal.read(case_path)
        case.update(split="development", spent_at="2026-01-01T00:00:00Z")
        cal.write(case_path, case)
        with self.assertRaisesRegex(cal.Refusal, "spent_without_journal"):
            self.corpus.case(cid)
        # Reconstruct the earlier implementation's read with no spent event.
        run = self.run_case(cid)
        self.corpus.journal("run_bound", protocol_sha256="0" * 64, case_id=cid,
                            run_sha256=cal.digest(str(run).encode()), run_path=str(run), **cal.content_hashes(case))
        # spent() must repair a missing spend even if the case timestamp is set.
        with mock.patch.object(self.corpus, "case", return_value=(case, {})):
            self.corpus.spent(cid, "panel_output_read", "0" * 64, cal.digest(str(run).encode()))
        self.assertEqual(len([e for e in self.corpus.events() if e["event"] == "spent"]), 1)
        # Simulate an old read-only journal, retaining its valid hash chain.
        events = self.corpus.events()
        (self.home / "journal.jsonl").write_bytes(cal.canonical(events[0]) + b"\n")
        case.update(split="test", spent_at=None)
        cal.write(case_path, case)
        with self.assertRaisesRegex(cal.Refusal, "case_already_read"):
            self.freeze()
        # A manually forced freeze must still fail the scoring eligibility rule.
        self.corpus.journal("freeze", protocol_id=self.protocol["id"], protocol_sha256=cal.protocol_hash(self.protocol),
                            protocol_path=str(self.protocol_path), file_sha256=cal.digest(self.protocol_path.read_bytes()),
                            changelog=[], cases=[{"case_id": cid, "split": "test", **cal.content_hashes(case),
                            "case_sha256": cal.case_hash(case), "key_sha256": cal.digest(cal.canonical(cal.read(case_path.with_name("key.json")))),
                            "research_mode": case["research_mode"], "venue_profile_id": case["venue_profile_id"]}])
        cal.judge(self.corpus, self.protocol_path, cid, run, "mock", self.home / "forced-judgments")
        scores = cal.score(self.corpus, self.protocol_path, {cid: run}, self.base / "scores")
        self.assertEqual((scores["cases"][0]["split"], scores["cases"][0]["split_reason"]),
                         ("development", "content_read_earlier"))
        result = cal.authority(self.corpus, self.protocol_path, self.base / "scores", self.base / "authority.json")
        self.assertTrue(all(e["authority"] == "advisory" for kind in ("fault_finding", "decision_forecast") for e in result[kind]))

    def test_real_evidence_gating_binding_mock_and_unverified_views(self):
        self.protocol["cases"] = [c for c in self.protocol["cases"] if c["case_id"] == "invented_modeling"]
        self.config["mock"]["fixture"] = False
        cal.write(self.config_path, self.config)
        summarize = cal.panel.summarize
        def without_mock_flag(run):
            return {**summarize(run), "contains_mock": False}
        with mock.patch.object(cal.panel, "summarize", side_effect=without_mock_flag):
            self.scored()
        path = self.base / "authority.json"
        result = cal.authority(self.corpus, self.protocol_path, self.base / "scores", path)
        other = {**self.protocol["harness_binding"], "models_sha256": "0" * 64}
        matching = cal.authority_show(path, self.protocol["harness_binding"], self.corpus)
        different = cal.authority_show(path, other, self.corpus)
        for kind in ("fault_finding", "decision_forecast"):
            self.assertEqual((matching[kind][0]["authority"], matching[kind][0]["reason"]), ("gating", None))
            self.assertEqual((different[kind][0]["authority"], different[kind][0]["reason"]), ("advisory", "binding_mismatch"))
        with mock.patch.dict(os.environ, {}, clear=True), contextlib.redirect_stdout(io.StringIO()) as output:
            status = cal.main(["authority", "show", "--out", str(path), "--binding", json.dumps(self.protocol["harness_binding"])])
        self.assertEqual(status, 1)
        unverified = json.loads(output.getvalue())
        self.assertFalse(unverified["verified"])
        for kind in ("fault_finding", "decision_forecast"):
            self.assertEqual((unverified[kind][0]["authority"], unverified[kind][0]["reason"]), ("advisory", "unverified"))
            self.assertEqual(unverified[kind][0]["decision_on_bars"], result[kind][0]["decision_on_bars"])
        with mock.patch.object(self.corpus, "events", return_value=self.corpus.events()[:-1]):
            failed = cal.authority_show(path, self.protocol["harness_binding"], self.corpus)
        self.assertFalse(failed["verified"])
        self.assertTrue(all(e["reason"] == "unverified" and e["authority"] == "advisory"
                            for kind in ("fault_finding", "decision_forecast") for e in failed[kind]))
        # Restore a mock seat in the sealed run's summary, without changing it.
        cal.score(self.corpus, self.protocol_path, self.runs, self.base / "mock-scores")
        result = cal.authority(self.corpus, self.protocol_path, self.base / "mock-scores", self.base / "mock-authority.json")
        for kind in ("fault_finding", "decision_forecast"):
            self.assertEqual((result[kind][0]["authority"], result[kind][0]["reason"]), ("advisory", "mock_evidence"))

    def test_protocol_fault_recall_and_fraction_floors(self):
        for section, field, value, code in (("per_case", "decisive_recall_min", 0, "recall_bar_not_positive"),
                                           ("per_case", "all_recall_min", 0, "recall_bar_not_positive"),
                                           ("across_cases", "decisive_recall_min", 0, "recall_bar_not_positive"),
                                           ("across_cases", "min_case_pass_fraction", .49, "case_pass_fraction_too_low")):
            with self.subTest(field=field, section=section):
                protocol = copy.deepcopy(self.protocol)
                protocol["pass_bar"][section][field] = value
                cal.write(self.protocol_path, protocol)
                with self.assertRaisesRegex(cal.Refusal, code):
                    cal.load_protocol(self.corpus, self.protocol_path, frozen=False)

    def test_quotes_require_twenty_characters_of_concern_prose(self):
        report = copy.deepcopy(self.fixture["reports"][0])
        concern = report["concerns"][0]
        concern["category"] = "identification_causal_inference"
        concern["id"] = "C12345678901234567890"
        _, key = self.corpus.case("invented_empirical")
        rows = [{"ground_id": g["id"], "seat_id": "a", "score": 0, "concern_id": concern["id"],
                 "seat_quote": "", "ground_quote": g["quote"]} for g in key["grounds"]]
        for quote in (concern["claim"][0], concern["id"], concern["category"], concern["severity"]):
            with self.subTest(quote=quote):
                rows[0].update(score=1, seat_quote=quote)
                verified, discarded = cal.verify_judgments({"judgments": rows}, key, {"a": report})
                self.assertEqual(verified[0]["score"], 0)
                self.assertEqual(discarded[0]["reason"], "quote_not_found")
        for field in ("claim", "where_in_manuscript", "what_would_resolve"):
            concern[field] = "Synthetic concern prose with enough words."
            rows[0].update(score=1, seat_quote="Synthetic  concern\nprose with enough")
            self.assertEqual(cal.verify_judgments({"judgments": rows}, key, {"a": report})[0][0]["score"], 1)
        rows[0].update(score=1, seat_quote="Synthetic concern with enough")
        self.assertEqual(cal.verify_judgments({"judgments": rows}, key, {"a": report})[0][0]["score"], 0)

    def test_routing_environment_is_cleared_for_judging(self):
        self.assertFalse(any(k in os.environ for names in cal.panel.ROUTING_OVERRIDES.values() for k in names))
        self.assertTrue(cal.read(cal.SCORERS)["mock"].get("fixture"))


if __name__ == "__main__":
    unittest.main()
