from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/m11_adversary"
spec = importlib.util.spec_from_file_location("m11_adversary", ROOT / "scripts/adversary.py")
adversary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adversary)
MODES = ("empirical", "modeling", "hybrid")


class AdversaryTest(unittest.TestCase):
    def setUp(self):
        self.temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.counter = 0

    def pack(self, mode="empirical"):
        self.counter += 1
        root = Path(self.temporary) / f"{mode}-{self.counter}"
        shutil.copytree(FIXTURES / mode, root)
        shutil.copytree(ROOT / "contracts/adversary", root / "contracts/adversary")
        return root, root / "reports/adversary/rivals.json"

    def cli(self, registry, command, *arguments, ok=True):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = adversary.main([command, "--registry", str(registry), *arguments])
        self.assertEqual(code, 0 if ok else 1, output.getvalue())
        return output.getvalue()

    def edit(self, registry, change):
        data = adversary.read_json(registry)
        change(data)
        registry.write_text(json.dumps(data, indent=2) + "\n")

    def check_failure(self, registry, rule, family=None):
        result = json.loads(self.cli(registry, "check", ok=False))
        matches = [failure for failure in result["failures"] if f"rule={rule}" in failure]
        self.assertTrue(matches, result)
        for failure in matches:
            self.assertIn("claim=", failure)
            self.assertIn("family=", failure)
        if family is not None:
            self.assertTrue(any(f"family={family}" in failure for failure in matches), matches)

    def declaration(self, identity="R-new", family="other"):
        return {"id": identity, "claim_id": "C1", "family": family,
                "rival": "An omitted synthetic input explains the contrast.",
                "test": "Recompute the contrast without that input.",
                "decision_rule": "Support if the contrast is nonpositive; rule out if positive."}

    def recorded_result(self, root, classification="ruled_out"):
        result = {"result": "The synthetic contrast remains two units.",
                  "script": "scripts/test_rival.py",
                  "output": {"path": "reports/adversary/output.json",
                             "sha256": adversary.digest((root / "reports/adversary/output.json").read_bytes())},
                  "classification": classification}
        if classification == "undecidable_with_this_data":
            result["deciding_experiment"] = "Collect independent synthetic units under both assignment directions."
        return result

    def add_tested(self, root, registry, classification, identity="R-new"):
        self.cli(registry, "declare", "--rival", json.dumps(self.declaration(identity)))
        subprocess.run([sys.executable, "-B", "scripts/test_rival.py"], cwd=root, check=True)
        self.cli(registry, "record", "--id", identity, "--result", json.dumps(self.recorded_result(root, classification)))

    def snapshot(self, root):
        return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}

    def test_every_mode_passes_offline_and_reproduces_without_checkout_writes(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                root, registry = self.pack(mode)
                before = self.snapshot(root)
                with mock.patch.object(adversary.subprocess, "run", side_effect=AssertionError("check must not execute anything")):
                    result = json.loads(self.cli(registry, "check"))
                    self.assertEqual(result["status"], "ok")
                rerun = json.loads(self.cli(registry, "rerun"))
                self.assertEqual(rerun["reproduced"], ["R-tested"])
                self.assertEqual(before, self.snapshot(root))

    def test_missing_family(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                _, registry = self.pack(mode)
                family = adversary.read_json(registry)["rivals"][0]["family"]
                self.edit(registry, lambda data: data["rivals"].pop(0))
                self.check_failure(registry, "family_coverage", family)

    def test_tested_without_declaration(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                _, registry = self.pack(mode)
                events = adversary.read_journal(registry)
                adversary.journal_path(registry).write_text(json.dumps(events[1]) + "\n")
                self.check_failure(registry, "declaration_required")

    def test_decision_rule_edited_after_declaration(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                _, registry = self.pack(mode)
                self.edit(registry, lambda data: data["rivals"][0].update(decision_rule="Support regardless of the result."))
                self.check_failure(registry, "decision_rule_immutable")

    def test_output_hash_changed(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                root, registry = self.pack(mode)
                (root / "reports/adversary/output.json").write_text("changed\n")
                self.check_failure(registry, "output_artifact")

    def test_script_missing(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                root, registry = self.pack(mode)
                (root / "scripts/test_rival.py").unlink()
                self.check_failure(registry, "script_artifact")

    def test_same_vendor_ignores_case_and_whitespace(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                _, registry = self.pack(mode)
                self.edit(registry, lambda data: data.update(adversary_vendor=" AUTHOR_PROVIDER "))
                self.check_failure(registry, "different_vendor")

    def test_supported_requires_changed_headline_statement(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                root, registry = self.pack(mode)
                self.add_tested(root, registry, "supported")
                self.check_failure(registry, "supported_claim_must_change", "other")
                ledger = root / "contracts/claims.yaml"
                data = adversary.read_json(ledger)
                data["claims"][0]["statement"] += " Revised to the narrower setting supported by the rival test."
                ledger.write_text(json.dumps(data))
                self.cli(registry, "check")

    def test_undecidable_without_deciding_experiment(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                root, registry = self.pack(mode)
                self.add_tested(root, registry, "undecidable_with_this_data")
                self.cli(registry, "check")
                self.edit(registry, lambda data: data["rivals"][-1].pop("deciding_experiment"))
                self.check_failure(registry, "deciding_experiment")

    def test_exception_without_reason(self):
        for mode in MODES:
            for status in ("not_applicable", "untestable"):
                with self.subTest(mode=mode, status=status):
                    _, registry = self.pack(mode)
                    self.edit(registry, lambda data: next(r for r in data["rivals"] if r["status"] == status).update(reason="  "))
                    self.check_failure(registry, "reason_required")

    def test_declare_duplicate_fails_even_if_registry_entry_removed(self):
        _, registry = self.pack()
        rival = json.dumps(self.declaration())
        self.cli(registry, "declare", "--rival", rival)
        self.assertIn("duplicate_id", self.cli(registry, "declare", "--rival", rival, ok=False))
        self.edit(registry, lambda data: data["rivals"].pop())
        self.assertIn("duplicate_id", self.cli(registry, "declare", "--rival", rival, ok=False))

    def test_record_requires_declaration_and_rejects_edited_rule(self):
        root, registry = self.pack()
        result = json.dumps(self.recorded_result(root))
        self.assertIn("declaration_required", self.cli(registry, "record", "--id", "never-declared", "--result", result, ok=False))
        self.cli(registry, "declare", "--rival", json.dumps(self.declaration()))
        journal = adversary.journal_path(registry)
        before = journal.read_bytes()
        self.edit(registry, lambda data: data["rivals"][-1].update(decision_rule="Edited after declaration."))
        self.assertIn("decision_rule_immutable", self.cli(registry, "record", "--id", "R-new", "--result", result, ok=False))
        self.assertEqual(journal.read_bytes(), before)
        self.edit(registry, lambda data: data["rivals"][-1].update(decision_rule=self.declaration()["decision_rule"]))
        # A registry row alone is not a declaration.
        events = [e for e in adversary.read_journal(registry) if e["id"] != "R-new"]
        journal.write_text("".join(json.dumps(e) + "\n" for e in events))
        self.assertIn("declaration_required", self.cli(registry, "record", "--id", "R-new", "--result", result, ok=False))

    def test_record_wrong_hash_and_missing_script_write_nothing(self):
        root, registry = self.pack()
        self.cli(registry, "declare", "--rival", json.dumps(self.declaration()))
        before = self.snapshot(root)
        result = self.recorded_result(root)
        result["output"]["sha256"] = "0" * 64
        self.assertIn("output_artifact", self.cli(registry, "record", "--id", "R-new", "--result", json.dumps(result), ok=False))
        self.assertEqual(before, self.snapshot(root))
        result = self.recorded_result(root)
        result["script"] = "scripts/missing.py"
        self.assertIn("script_artifact", self.cli(registry, "record", "--id", "R-new", "--result", json.dumps(result), ok=False))
        self.assertEqual(before, self.snapshot(root))

    def test_lifecycle_marks_and_exact_journal_hashes(self):
        root, registry = self.pack()
        before = self.snapshot(root)
        declaration = self.declaration()
        self.cli(registry, "declare", "--rival", json.dumps(declaration))
        event = adversary.read_journal(registry)[-1]
        self.assertEqual(event["decision_rule_sha256"], adversary.text_hash(declaration["decision_rule"]))
        self.assertEqual(event["event"], "declared")
        adversary.timestamp(event["time"])
        self.cli(registry, "mark", "--id", "R-new", "--status", "untestable", "--reason", "Independent units are unavailable.")
        self.cli(registry, "check")
        after = self.snapshot(root)
        self.assertEqual({p for p in before if before[p] != after[p]}, {"reports/adversary/rivals.json", "reports/adversary/declarations.jsonl"})
        self.assertEqual(set(before), set(after))
        self.assertIn("terminal_status", self.cli(registry, "record", "--id", "R-new", "--result", json.dumps(self.recorded_result(root)), ok=False))

    def test_declared_does_not_satisfy_coverage(self):
        _, registry = self.pack()
        family = adversary.read_json(registry)["rivals"][0]["family"]
        self.edit(registry, lambda data: data["rivals"].pop(0))
        self.cli(registry, "declare", "--rival", json.dumps(self.declaration(family=family)))
        self.check_failure(registry, "family_coverage", family)

    def test_journal_order_time_and_result_integrity(self):
        for change, rule in (
            (lambda events: events.reverse(), "declaration_precedes_result"),
            (lambda events: events[0].update(time=events[1]["time"]), "declaration_precedes_result"),
            (lambda events: events.pop(), "result_record_required"),
        ):
            with self.subTest(rule=rule):
                _, registry = self.pack()
                events = adversary.read_journal(registry)
                change(events)
                adversary.journal_path(registry).write_text("".join(json.dumps(e) + "\n" for e in events))
                self.check_failure(registry, rule)
        _, registry = self.pack()
        self.edit(registry, lambda data: data["rivals"][0].update(classification="supported"))
        self.check_failure(registry, "result_immutable")

    def test_recorded_rival_cannot_be_deleted_or_reverted_to_exception(self):
        _, registry = self.pack()
        def revert(data):
            row = data["rivals"][0]
            for field in adversary.RECORDED_FIELDS:
                row.pop(field, None)
            row.update(status="not_applicable", reason="An attempted retraction of an executed result.")
        self.edit(registry, revert)
        self.check_failure(registry, "journal_status")
        self.edit(registry, lambda data: data["rivals"].pop(0))
        self.check_failure(registry, "journal_rival_missing")

    def test_rerun_detects_drift_noop_failure_and_missing_id(self):
        for mode in MODES:
            for body in (
                'from pathlib import Path\nPath("reports/adversary/output.json").write_text("changed")\n',
                'pass\n',
                'raise SystemExit(2)\n',
            ):
                with self.subTest(mode=mode, body=body):
                    root, registry = self.pack(mode)
                    (root / "scripts/test_rival.py").write_text(body)
                    before = self.snapshot(root)
                    self.assertIn("rerun_reproduction", self.cli(registry, "rerun", "--id", "R-tested", ok=False))
                    self.assertEqual(before, self.snapshot(root))
        self.assertIn("tested_rival_required", self.cli(registry, "rerun", "--id", "absent", ok=False))

    def test_coverage_report_stable_and_include_every_rival(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                root, registry = self.pack(mode)
                self.add_tested(root, registry, "supported", "R-supported")
                self.add_tested(root, registry, "undecidable_with_this_data", "R-undecidable")
                rivals = adversary.read_json(registry)["rivals"]
                coverage = self.cli(registry, "coverage")
                self.assertEqual(coverage, self.cli(registry, "coverage"))
                target = root / "report.md"
                self.cli(registry, "report", "--out", str(target))
                report = target.read_bytes()
                self.cli(registry, "report", "--out", str(target))
                self.assertEqual(report, target.read_bytes())
                for rival in rivals:
                    self.assertIn(rival["id"], coverage)
                    self.assertIn(rival["id"], report.decode())
                    self.assertIn(rival.get("reason", rival["decision_rule"]), report.decode())
                self.assertIn("### supported", report.decode())
                self.assertIn("### undecidable_with_this_data", report.decode())
                self.assertIn("Collect independent synthetic units", report.decode())

    def test_changed_battery_refuses_each_mode(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                root, registry = self.pack(mode)
                path = root / "contracts/adversary/batteries" / f"{mode}.json"
                path.write_text(path.read_text() + " \n")
                self.assertIn("battery_manifest", self.cli(registry, "check", ok=False))

    def test_hybrid_union_and_manifest_pins_all_three_batteries(self):
        base = ROOT / "contracts/adversary"
        manifest = adversary.read_json(base / "manifest.json")
        batteries = {mode: adversary.read_json(base / "batteries" / f"{mode}.json") for mode in MODES}
        for mode in MODES:
            self.assertEqual(adversary.digest((base / "batteries" / f"{mode}.json").read_bytes()), manifest["files"][f"{mode}.json"])
        for row in batteries["empirical"] + batteries["modeling"]:
            self.assertIn(row, batteries["hybrid"])
        self.assertGreaterEqual(len(batteries["hybrid"]), len(batteries["empirical"]) + len(batteries["modeling"]) + 3)

    def test_no_headline_claims_including_absent_boolean(self):
        for mode in MODES:
            for remove in (True, False):
                with self.subTest(mode=mode, absent=remove):
                    root, registry = self.pack(mode)
                    path = root / "contracts/claims.yaml"
                    data = adversary.read_json(path)
                    if remove:
                        data["claims"][0].pop("headline")
                    else:
                        data["claims"][0]["headline"] = False
                    path.write_text(json.dumps(data))
                    self.assertEqual(json.loads(self.cli(registry, "check"))["status"], "no_headline_claims")
                    self.edit(registry, lambda data: data.update(rivals=[]))
                    adversary.journal_path(registry).unlink()
                    self.assertEqual(json.loads(self.cli(registry, "check"))["status"], "no_headline_claims")

    def test_coverage_is_per_claim_and_other_cannot_replace_required_family(self):
        root, registry = self.pack()
        path = root / "contracts/claims.yaml"
        ledger = adversary.read_json(path)
        ledger["claims"].append({"claim_id": "C2", "statement": "A second synthetic claim.", "headline": True})
        path.write_text(json.dumps(ledger))
        self.check_failure(registry, "family_coverage")
        self.assertIn("claim=C2", self.cli(registry, "check", ok=False))

    def test_artifact_escape_rejected(self):
        root, registry = self.pack()
        self.cli(registry, "declare", "--rival", json.dumps(self.declaration()))
        for path in ("../outside.py", str(root / "scripts/test_rival.py")):
            result = self.recorded_result(root)
            result["script"] = path
            self.assertIn("script_artifact", self.cli(registry, "record", "--id", "R-new", "--result", json.dumps(result), ok=False))

    def test_schema_parses_and_cli_entrypoint(self):
        schema = adversary.read_json(ROOT / "contracts/schemas/rival_registry_v1.json")
        self.assertEqual(schema["properties"]["schema_version"]["const"], adversary.SCHEMA_VERSION)
        _, registry = self.pack("hybrid")
        completed = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/adversary.py"), "check", "--registry", str(registry)], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr + completed.stdout)
        self.assertTrue(json.loads(completed.stdout)["ok"])


if __name__ == "__main__":
    unittest.main()
