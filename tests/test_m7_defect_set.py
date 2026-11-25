from __future__ import annotations

import contextlib
import copy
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
FIXTURE = ROOT / "tests/fixtures/m7_defect_set"
spec = importlib.util.spec_from_file_location("defect_set", ROOT / "scripts/defect_set.py")
ds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ds)


class DefectSetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.root = self.base / "set"
        shutil.copytree(FIXTURE, self.root)
        (self.root / "manifest.json").unlink(missing_ok=True)
        self.detectors = self.root / "detectors.json"
        self.out = self.base / "run"

    def freeze(self):
        ds.freeze(self.root, self.detectors)

    def run_set(self, **kwargs):
        self.freeze()
        return ds.run(self.root, self.out, **kwargs)

    def custom(self, source, *, kind="deterministic", timeout=5, matcher=None):
        """One case with a detector script outside the set and snapshot."""
        for path in (self.root / "cases").iterdir():
            if path.name != "governance":
                shutil.rmtree(path)
        path = self.root / "cases/governance/case.json"
        case = ds.read_json(path)
        case["expected"] = [{"detector_id": "probe", "matcher": matcher or {"reason_code": "governance_unattested"}}]
        ds.write_json(path, case)
        bar = ds.read_json(self.root / "bar.json")
        bar["classes"] = [row for row in bar["classes"] if row["defect_class"] == "invented_governance"]
        ds.write_json(self.root / "bar.json", bar)
        script = self.base / "probe.py"
        script.write_text(source)
        ds.write_json(self.detectors, {"schema_version": "defect_detectors.v1", "detectors": [{
            "id": "probe", "kind": kind, "timeout_seconds": timeout, "argv": ["{python}", str(script)],
            "exit_status": {"clear": [0], "findings": [1]},
            "read": {"source": "stdout", "format": "json", "pointer": "/reasons"}}]})

    def test_full_synthetic_table_and_all_modes(self):
        result = self.run_set()
        self.assertEqual({row["mode"] for row in result["rows"]}, {"empirical", "modeling", "hybrid"})
        self.assertEqual(result["counts"]["overall"]["caught"], {"count": 8, "denominator": 8})
        self.assertEqual(result["counts"]["overall"]["false_alarm"], {"count": 0, "denominator": 8})
        self.assertEqual(len(result["counts"]["by_class"]), 8)
        for stats in result["counts"]["by_class"].values():
            self.assertEqual(stats["caught"], {"count": 1, "denominator": 1})
        self.assertEqual({name: stats["caught"] for name, stats in result["counts"]["by_detector"].items()}, {
            "fixture_json": {"count": 3, "denominator": 3}, "fixture_lines": {"count": 3, "denominator": 3},
            "fixture_file": {"count": 2, "denominator": 2}})
        self.assertEqual(ds.check(self.out / "results.json", self.root / "bar.json"), [])
        journal = [json.loads(line) for line in (self.out / "invocations.jsonl").read_text().splitlines()]
        self.assertEqual(len(journal), 16)
        for invocation in journal:
            self.assertIsInstance(invocation["argv"], list)
            self.assertIn(invocation["exit_status"], (0, 1))
            self.assertGreaterEqual(invocation["elapsed_seconds"], 0)
            self.assertRegex(invocation["output_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(invocation["output_sha256"], ds.digest(ds.encoded(invocation["output_hashes"])))

    def test_control_false_alarm_fails_bar(self):
        self.custom('print(\'{"reasons": ["governance_unattested"]}\')\nraise SystemExit(1)\n')
        result = self.run_set()
        self.assertEqual(result["rows"][0]["outcome"], "caught")
        self.assertEqual(result["rows"][0]["control_outcome"], "false_alarm")
        self.assertEqual(result["counts"]["overall"]["false_alarm"], {"count": 1, "denominator": 1})
        self.assertEqual(ds.check(self.out / "results.json", self.root / "bar.json"), ["invented_governance: maximum_false_alarms"])

    def test_timeout_crash_garbage_and_unreadable_file_are_errors(self):
        sources = ["import time\ntime.sleep(5)\n", "raise RuntimeError('crashed')\n", "print('garbage')\n", 'print(\'{"reasons": "wrong shape"}\')\n']
        for index, source in enumerate(sources):
            with self.subTest(index=index):
                (self.root / "manifest.json").unlink(missing_ok=True)
                shutil.rmtree(self.out, ignore_errors=True)
                self.custom(source, timeout=.05 if index == 0 else 5)
                result = self.run_set()
                self.assertEqual(result["rows"][0]["outcome"], "detector_error")
                self.assertEqual(result["counts"]["overall"]["caught"]["count"], 0)
                self.assertIn("invented_governance: detector_error", ds.check(self.out / "results.json", self.root / "bar.json"))
                self.assertEqual(len((self.out / "invocations.jsonl").read_text().splitlines()), 2)
        (self.root / "manifest.json").unlink()
        shutil.rmtree(self.out)
        registry = ds.read_json(self.detectors)
        registry["detectors"][0]["read"] = {"source": "file", "format": "json", "path": "missing.json", "pointer": "/reasons"}
        ds.write_json(self.detectors, registry)
        self.assertEqual(self.run_set()["rows"][0]["outcome"], "detector_error")

    def test_control_error_is_not_a_clean_control_or_catch(self):
        self.custom("import json\nfrom pathlib import Path\nv=json.loads(Path('record.json').read_text())\n"
                    "if not v['governance_claim']: raise RuntimeError('control failed')\n"
                    "print('{\"reasons\": [\"governance_unattested\"]}')\nraise SystemExit(1)\n")
        row = self.run_set()["rows"][0]
        self.assertEqual((row["outcome"], row["control_outcome"]), ("detector_error", "detector_error"))

    def test_model_is_not_run_without_live_and_bar_controls_tolerance(self):
        self.custom("raise RuntimeError('must not run')\n", kind="model")
        result = self.run_set()
        self.assertEqual(result["rows"][0]["outcome"], "not_run")
        self.assertEqual(result["counts"]["overall"]["caught"], {"count": 0, "denominator": 1})
        self.assertEqual((self.out / "invocations.jsonl").read_bytes(), b"")
        self.assertIn("invented_governance: not_run_not_tolerated", ds.check(self.out / "results.json", self.root / "bar.json"))

    def test_live_flag_runs_only_fixture_model_and_permissive_not_run_bar(self):
        self.custom("print('{\"reasons\": []}')\n", kind="model")
        bar = ds.read_json(self.root / "bar.json")
        bar["classes"][0].update(minimum_caught=0, allow_not_run=True)
        ds.write_json(self.root / "bar.json", bar)
        self.run_set()
        self.assertEqual(ds.check(self.out / "results.json", self.root / "bar.json"), [])
        result = ds.run(self.root, self.base / "live-fixture", live=True)
        self.assertEqual(result["rows"][0]["outcome"], "missed")
        self.assertEqual(len((self.base / "live-fixture/invocations.jsonl").read_text().splitlines()), 2)

    def test_frozen_file_changes_additions_deletions_and_refreeze_refused(self):
        self.freeze()
        with self.assertRaisesRegex(ValueError, "cannot be modified"):
            self.freeze()
        path = self.root / "cases/governance/defect/manuscript.md"
        original = path.read_bytes()
        path.write_bytes(original + b"modified")
        with self.assertRaisesRegex(ValueError, "do not match"):
            ds.run(self.root, self.out)
        path.write_bytes(original)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "do not match"):
            ds.run(self.root, self.out)
        path.write_bytes(original)
        (self.root / "unexpected.txt").write_text("extra")
        with self.assertRaisesRegex(ValueError, "do not match"):
            ds.run(self.root, self.out)

    def test_empty_directory_addition_and_removal_are_refused(self):
        empty = self.root / "cases/governance/defect/empty"
        empty.mkdir()
        self.freeze()
        self.assertIn("cases/governance/defect/empty", ds.read_json(self.root / "manifest.json")["directories"])
        empty.rmdir()
        with self.assertRaisesRegex(ValueError, "do not match"):
            ds.verify_set(self.root)
        empty.mkdir()
        ds.verify_set(self.root)
        (self.root / "new_empty").mkdir()
        with self.assertRaisesRegex(ValueError, "do not match"):
            ds.verify_set(self.root)

    def test_kernel_registry_is_portable_between_checkouts(self):
        self.custom("print('{\"reasons\": []}')\n")
        first = self.base / "kernel-one"
        (first / "contracts/defects").mkdir(parents=True)
        shutil.copytree(ROOT / "contracts/schemas", first / "contracts/schemas")
        kernel_registry = first / "contracts/defects/detectors.json"
        shutil.copyfile(self.detectors, kernel_registry)
        with mock.patch.object(ds, "ROOT", first):
            ds.freeze(self.root, kernel_registry)
        pin = ds.read_json(self.root / "manifest.json")["detector_registry"]
        self.assertEqual((pin["base"], pin["path"]), ("kernel", "contracts/defects/detectors.json"))
        second = self.base / "kernel-two"
        shutil.copytree(first, second)
        shutil.rmtree(first)
        with mock.patch.object(ds, "ROOT", second):
            ds.verify_set(self.root)
            ds.run(self.root, self.out)
            self.assertEqual(ds.check(self.out / "results.json", self.root / "bar.json"),
                             ["invented_governance: minimum_caught"])

    def test_detector_script_drift_requires_explicit_override_and_names_detector(self):
        kernel = self.base / "kernel"
        shutil.copytree(ROOT / "contracts/schemas", kernel / "contracts/schemas")
        (kernel / "scripts").mkdir()
        self.custom("import json\nfrom pathlib import Path\n"
                    "r=['governance_unattested'] if json.loads(Path('record.json').read_text())['governance_claim'] else []\n"
                    "print(json.dumps({'reasons':r}))\nraise SystemExit(bool(r))\n")
        script = kernel / "scripts/probe.py"
        shutil.copyfile(self.base / "probe.py", script)
        registry = ds.read_json(self.detectors)
        registry["detectors"][0]["argv"][1] = "{kernel}/scripts/probe.py"
        ds.write_json(self.detectors, registry)
        with mock.patch.object(ds, "ROOT", kernel):
            result = self.run_set()
            self.assertEqual(result["detector_scripts_sha256"], {"probe": {"scripts/probe.py": ds.digest(script.read_bytes())}})
            self.assertEqual(ds.check(self.out / "results.json", self.root / "bar.json"), [])
            # A weakened detector must invalidate a previous passing measurement.
            script.write_text("print('{\"reasons\": []}')\n")
            with self.assertRaisesRegex(ValueError, "detector script drift: probe"):
                ds.check(self.out / "results.json", self.root / "bar.json")
            stdout, stderr = io.StringIO(), io.StringIO()
            args = ["check", "--results", str(self.out / "results.json"), "--bar", str(self.root / "bar.json")]
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                self.assertEqual(ds.main(args), 1)
                self.assertEqual(ds.main(args + ["--allow-detector-drift"]), 0)
            self.assertIn("detector script drift: probe", stderr.getvalue())
            self.assertIn("allowed detector script drift: probe", stdout.getvalue())
            script.unlink()
            with self.assertRaisesRegex(ValueError, "detector script drift: probe"):
                ds.check(self.out / "results.json", self.root / "bar.json")

    def test_deeply_nested_detector_json_is_an_invocation_error(self):
        self.custom("print('[' * 2000 + '0' + ']' * 2000)\n")
        result = self.run_set()
        self.assertEqual(result["rows"][0]["outcome"], "detector_error")
        self.assertEqual(len((self.out / "invocations.jsonl").read_text().splitlines()), 2)
        self.assertTrue(all(inv["outcome"] == "detector_error"
                            for inv in result["details"][0]["invocations"].values()))

    def test_live_environment_settings_are_ignored_for_deterministic_detectors(self):
        self.custom("import os\nfrom pathlib import Path\n"
                    "assert 'PLANTED_CREDENTIAL' not in os.environ\n"
                    "assert Path.home().name == 'output'\nprint('{\"reasons\": []}')\n")
        registry = ds.read_json(self.detectors)
        registry["detectors"][0].update(env_passthrough=["PLANTED_CREDENTIAL"], config_home="inherit")
        ds.write_json(self.detectors, registry)
        with mock.patch.dict(ds.os.environ, {"PLANTED_CREDENTIAL": "private-test-value"}):
            self.run_set(live=True)
        invocation = ds.read_json(self.out / "results.json")["details"][0]["invocations"]["defect"]
        self.assertEqual((invocation["outcome"], invocation["env_passthrough"], invocation["config_home"]),
                         ("clear", [], "empty"))

    def test_model_defaults_to_empty_home_and_credential_settings_are_manifest_pinned(self):
        self.custom("import os\nfrom pathlib import Path\n"
                    "assert 'PLANTED_CREDENTIAL' not in os.environ\n"
                    "assert Path.home().name == 'output'\nprint('{\"reasons\": []}')\n", kind="model")
        with mock.patch.dict(ds.os.environ, {"PLANTED_CREDENTIAL": "private-test-value"}):
            result = self.run_set(live=True)
        self.assertEqual(result["rows"][0]["outcome"], "missed")
        registry = ds.read_json(self.detectors)
        registry["detectors"][0].update(env_passthrough=["PLANTED_CREDENTIAL"], config_home="inherit")
        ds.write_json(self.detectors, registry)
        with self.assertRaisesRegex(ValueError, "do not match"):
            ds.verify_set(self.root)

    def test_live_credentials_are_redacted_from_outputs_files_exceptions_and_cli(self):
        secret = 'planted-credential-"\\\n-sensitive'
        self.custom("import json, os, sys\nfrom pathlib import Path\n"
                    "v=os.environ['PLANTED_CREDENTIAL']\n"
                    "assert 'UNLISTED_CREDENTIAL' not in os.environ\n"
                    "assert Path.home().name == 'config-home'\n"
                    "print(json.dumps({'reasons': [], 'echo': v}))\n"
                    "print(v, file=sys.stderr)\n"
                    "Path(sys.argv[1], 'read.json').write_text(json.dumps({'reasons': [], 'echo': v}))\n", kind="model")
        registry = ds.read_json(self.detectors)
        detector = registry["detectors"][0]
        detector.update(env_passthrough=["PLANTED_CREDENTIAL", "MISSING_CREDENTIAL"], config_home="inherit")
        detector["argv"].append("{output}")
        detector["read"] = {"source": "file", "format": "json", "path": "read.json", "pointer": "/reasons"}
        ds.write_json(self.detectors, registry)
        stdout, stderr = io.StringIO(), io.StringIO()
        home = self.base / "config-home"
        with mock.patch.dict(ds.os.environ, {"PLANTED_CREDENTIAL": secret, "HOME": str(home),
                                            "UNLISTED_CREDENTIAL": "must-stay-out"}), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            self.freeze()
            args = ["run", "--set", str(self.root), "--out", str(self.out), "--live"]
            self.assertEqual(ds.main(args), 0)
            result = ds.read_json(self.out / "results.json")
            inv = result["details"][0]["invocations"]["defect"]
            self.assertEqual(inv["outcome"], "clear")
            self.assertEqual(inv["env_passthrough"], ["HOME", "PLANTED_CREDENTIAL"])
            self.assertEqual(inv["config_home"], "inherit")
            self.assertIn("[REDACTED]", inv["outputs"]["result_file"])
            # Reader errors must be scrubbed as well as detector output.
            with mock.patch.object(ds, "reasons_from", side_effect=ValueError(secret)):
                errors = ds.run(self.root, self.base / "errors", live=True)
            self.assertEqual(errors["details"][0]["invocations"]["defect"]["error"], "[REDACTED]")
        forms = (secret, json.dumps(secret)[1:-1], json.dumps(json.dumps(secret)[1:-1])[1:-1], str(home))
        for text in [stdout.getvalue(), stderr.getvalue(),
                     *(p.read_text() for output in (self.out, self.base / "errors") for p in output.iterdir())]:
            for value in forms:
                self.assertNotIn(value, text)

    def test_shipped_model_entries_skip_or_pass_credentials_at_mock_boundary(self):
        shipped = ds.registry(ROOT / "contracts/defects/detectors.json")
        models = {name: entry for name, entry in shipped.items() if entry["kind"] == "model"}
        names = sorted(models)
        self.assertTrue(names)
        ds.write_json(self.detectors, {"schema_version": "defect_detectors.v1", "detectors": list(models.values())})
        for index, path in enumerate(sorted((self.root / "cases").glob("*/case.json"))):
            case = ds.read_json(path)
            case["expected"] = [{"detector_id": names[index % len(names)], "matcher": {"reason_code": "probe_reason"}}]
            ds.write_json(path, case)
        with mock.patch.object(ds.subprocess, "Popen", side_effect=AssertionError("offline must not launch")):
            offline = self.run_set()
        self.assertEqual({row["detector_id"] for row in offline["rows"]}, set(models))
        self.assertEqual({row["outcome"] for row in offline["rows"]}, {"not_run"})
        credentials = {name: "planted-provider-value" for entry in models.values() for name in entry["env_passthrough"]}
        seen = set()

        def launch(argv, **kwargs):
            mode = argv[argv.index("--mode") + 1]
            name = "integrity_audit_" + mode
            seen.add(name)
            self.assertEqual(argv[1], str(ROOT / "scripts/integrity_audit.py"))
            self.assertEqual(kwargs["env"]["HOME"], str(self.base / "model-home"))
            self.assertNotIn("UNLISTED_CREDENTIAL", kwargs["env"])
            for key in models[name]["env_passthrough"]:
                self.assertEqual(kwargs["env"][key], credentials[key])
            return mock.Mock(returncode=0, communicate=mock.Mock(return_value=(
                b'{"failures": [], "echo": "planted-provider-value"}', b"planted-provider-value")))

        with mock.patch.dict(ds.os.environ, {**credentials, "HOME": str(self.base / "model-home"),
                                            "UNLISTED_CREDENTIAL": "excluded"}), \
                mock.patch.object(ds.subprocess, "Popen", side_effect=launch):
            live_out = self.base / "mock-live"
            live = ds.run(self.root, live_out, live=True)
        self.assertEqual(seen, set(models))
        self.assertEqual({row["outcome"] for row in live["rows"]}, {"missed"})
        for path in live_out.iterdir():
            self.assertNotIn("planted-provider-value", path.read_text())
        for detail in live["details"]:
            for invocation in detail["invocations"].values():
                self.assertEqual(invocation["env_passthrough"], sorted(["HOME", *models[detail["detector_id"]]["env_passthrough"]]))

    def test_external_registry_drift_is_refused(self):
        external = self.base / "external.json"
        shutil.copyfile(self.detectors, external)
        ds.freeze(self.root, external)
        external.write_bytes(external.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "registry hash"):
            ds.run(self.root, self.out)

    def test_frozen_fixture_and_multi_detector_case_denominators(self):
        ds.verify_set(FIXTURE)
        path = self.root / "cases/governance/case.json"
        case = ds.read_json(path)
        case["expected"].append({"detector_id": "fixture_file", "matcher": {"reason_code": "not_reported"}})
        ds.write_json(path, case)
        result = self.run_set()
        self.assertEqual(len(result["rows"]), 9)
        self.assertEqual(result["counts"]["overall"]["caught"], {"count": 7, "denominator": 8})
        self.assertEqual(result["counts"]["by_detector"]["fixture_file"]["caught"], {"count": 2, "denominator": 3})
        self.assertEqual(result["counts"]["by_class"]["invented_governance"]["missed"], {"count": 1, "denominator": 1})

    def test_bar_denominators_and_cross_field_matchers_are_enforced(self):
        path = self.root / "bar.json"
        bar = ds.read_json(path)
        bar["classes"][0]["cases"] = 2
        ds.write_json(path, bar)
        with self.assertRaisesRegex(ValueError, "denominators"):
            self.freeze()
        bar["classes"][0]["cases"] = 1
        ds.write_json(path, bar)
        path = self.root / "cases/governance/case.json"
        case = ds.read_json(path)
        case["expected"][0]["matcher"]["regex"] = "^governance_unattested$"
        ds.write_json(path, case)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.freeze()

    def test_snapshot_is_blind_and_stdin_is_closed(self):
        self.custom("import json, os, sys\nfrom pathlib import Path\n"
                    "p=Path.cwd()\nassert set(x.name for x in p.iterdir()) == {'record.json','manuscript.md'}\n"
                    "assert set(x.name for x in p.parent.iterdir()) == {'snapshot','output'}\n"
                    "assert not list(p.parent.rglob('case.json'))\n"
                    "assert not any('SECRET_EXPECTED_FINDING' in x.read_text() for x in p.parent.rglob('*') if x.is_file())\n"
                    "assert sys.stdin.read() == ''\nassert 'LEAK_CASE_LOCATION' not in os.environ\n"
                    "v=json.loads((p/'record.json').read_text())\n"
                    "r=['governance_unattested'] if v['governance_claim'] else []\n"
                    "print(json.dumps({'reasons':r}))\nraise SystemExit(bool(r))\n")
        path = self.root / "cases/governance/case.json"
        case = ds.read_json(path)
        case["description"] = "SECRET_EXPECTED_FINDING"
        ds.write_json(path, case)
        with mock.patch.dict(ds.os.environ, {"LEAK_CASE_LOCATION": str(self.root)}):
            self.assertEqual(self.run_set()["rows"][0]["outcome"], "caught")

    def test_exact_code_and_regex_do_not_match_substrings(self):
        for matcher in ({"reason_code": "governance_unattested"}, {"regex": "^governance_unattested$"}):
            with self.subTest(matcher=matcher):
                (self.root / "manifest.json").unlink(missing_ok=True)
                shutil.rmtree(self.out, ignore_errors=True)
                self.custom("print('{\"reasons\": [\"prefix_governance_unattested_suffix\"]}')\nraise SystemExit(1)\n", matcher=matcher)
                row = self.run_set()["rows"][0]
                self.assertEqual((row["outcome"], row["control_outcome"]), ("missed", "clear"))
        (self.root / "manifest.json").unlink()
        self.custom("", matcher={"regex": "governance_unattested"})
        with self.assertRaises(ValueError):
            self.freeze()

    def test_check_fails_exactly_one_below_bar(self):
        self.custom("print('{\"reasons\": []}')\n")
        self.run_set()
        self.assertEqual(ds.check(self.out / "results.json", self.root / "bar.json"), ["invented_governance: minimum_caught"])

    def test_changed_bar_and_changed_manifest_pins_are_refused(self):
        self.run_set()
        other = self.base / "bar.json"
        bar = ds.read_json(self.root / "bar.json")
        bar["classes"][0]["minimum_caught"] = 0
        ds.write_json(other, bar)
        with self.assertRaisesRegex(ValueError, "bar hash"):
            ds.check(self.out / "results.json", other)
        result_path = self.out / "results.json"
        original = result_path.read_bytes()
        result = ds.read_json(result_path)
        result["bar_sha256"] = ds.digest(other.read_bytes())
        ds.write_json(result_path, result)
        with self.assertRaisesRegex(ValueError, "frozen bar"):
            ds.check(result_path, other)
        result_path.write_bytes(original)
        manifest = self.root / "manifest.json"
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "manifest hash"):
            ds.check(self.out / "results.json", self.root / "bar.json")

    def test_result_coverage_and_counts_are_checked(self):
        result = self.run_set()
        path = self.out / "results.json"
        result["counts"]["overall"]["caught"]["count"] = 7
        ds.write_json(path, result)
        with self.assertRaisesRegex(ValueError, "counts disagree"):
            ds.check(path, self.root / "bar.json")
        result["rows"].pop()
        result["counts"] = ds.aggregate(result["rows"])
        ds.write_json(path, result)
        with self.assertRaisesRegex(ValueError, "do not cover"):
            ds.check(path, self.root / "bar.json")

    def test_commit_safe_projection_contains_no_snapshot_or_output_text(self):
        self.custom("print('{\"reasons\": [\"SECRET_DETECTOR_OUTPUT\"]}')\nraise SystemExit(1)\n")
        path = self.root / "cases/governance/defect/manuscript.md"
        path.write_text("SECRET_SNAPSHOT_TEXT")
        result = self.run_set()
        safe = (self.out / "counts.json").read_text()
        for secret in ("SECRET_DETECTOR_OUTPUT", "SECRET_SNAPSHOT_TEXT", "description", "reasons", str(self.root)):
            self.assertNotIn(secret, safe)
        self.assertIn("SECRET_DETECTOR_OUTPUT", (self.out / "results.json").read_text())
        self.assertNotIn("SECRET_DETECTOR_OUTPUT", (self.out / "invocations.jsonl").read_text())
        self.assertEqual(ds.read_json(self.out / "counts.json")["rows"], result["rows"])

    def test_git_worktree_guard_and_allow_in_repo(self):
        repo = self.base / "repo"
        repo.mkdir()
        # A worktree .git is a file, not a directory.
        (repo / ".git").write_text("gitdir: /unneeded/test/location\n")
        self.freeze()
        with self.assertRaisesRegex(ValueError, "allow-in-repo"):
            ds.run(self.root, repo / "private")
        self.assertFalse((repo / "private").exists())
        self.assertEqual(len(ds.run(self.root, repo / "synthetic", allow_in_repo=True)["rows"]), 8)

    def test_results_counts_and_report_are_byte_stable(self):
        self.run_set()
        second = self.base / "second"
        ds.run(self.root, second)
        for name in ("results.json", "counts.json"):
            self.assertEqual((self.out / name).read_bytes(), (second / name).read_bytes())
        first_report, second_report = self.base / "first.md", self.base / "second.md"
        ds.report(self.out / "results.json", first_report)
        ds.report(second / "results.json", second_report)
        self.assertEqual(first_report.read_bytes(), second_report.read_bytes())

    def test_report_lists_misses_separately_in_both_tables(self):
        self.custom("print('{\"reasons\": []}')\n")
        self.run_set()
        path = self.base / "report.md"
        ds.report(self.out / "results.json", path)
        for name in ("invented_governance", "probe"):
            self.assertIn(f"| {name} | 0/1 | 1/1 | 0/1 | 0/1 | 0/1 | governance | none | none | none |", path.read_text())

    def test_report_tables_have_one_cell_count_per_table(self):
        # A table renders only when the header, the delimiter row and every data row agree.
        self.custom("print('{\"reasons\": []}')\n")
        self.run_set()
        path = self.base / "report.md"
        ds.report(self.out / "results.json", path)
        tables, current = [], []
        for line in path.read_text().splitlines() + [""]:
            if line.startswith("|"):
                current.append(len(line.strip().strip("|").split("|")))
            elif current:
                tables.append(current)
                current = []
        self.assertEqual(len(tables), 2)
        for counts in tables:
            self.assertGreaterEqual(len(counts), 3)
            self.assertEqual(set(counts), {10})

    def test_report_distinguishes_skips_errors_and_false_alarms(self):
        probes = [("skip", "model", "raise RuntimeError('must not run')\n"),
                  ("error", "deterministic", "raise RuntimeError('broken')\n"),
                  ("alarm", "deterministic", "print('{\"reasons\": [\"governance_unattested\"]}')\nraise SystemExit(1)\n")]
        for label, kind, source in probes:
            with self.subTest(label=label):
                (self.root / "manifest.json").unlink(missing_ok=True)
                shutil.rmtree(self.out, ignore_errors=True)
                self.custom(source, kind=kind)
                self.run_set()
                path = self.base / f"{label}.md"
                ds.report(self.out / "results.json", path)
                row = next(line for line in path.read_text().splitlines() if line.startswith("| probe |"))
                cells = [cell.strip() for cell in row.strip("|").split("|")]
                self.assertEqual(cells[2], "0/1")  # Missed count
                self.assertEqual(cells[6:], {"skip": ["none", "governance", "none", "none"],
                                            "error": ["none", "none", "governance", "none"],
                                            "alarm": ["none", "none", "none", "governance"]}[label])

    def test_json_wildcard_selects_lists_and_only_direct_reason_fields(self):
        reader = {"format": "json", "pointer": "/results/*/details/failures", "reason_key": "reason"}
        data = {"results": {"skipped": {"details": {"reason": "informational"}},
                            "failed": {"details": {"failures": ["plain_failure", {"reason": "object_failure", "nested": {"reason": "ignore"}}]}}}}
        self.assertEqual(ds.reasons_from(ds.encoded(data), reader), ["plain_failure", "object_failure"])
        self.assertEqual(ds.reasons_from(b'{"results": []}', reader), [])
        for invalid in ({"reason": "not_a_list"}, [{"nested": {"reason": "not_direct"}}], [1]):
            data["results"]["failed"]["details"]["failures"] = invalid
            with self.assertRaises(ValueError):
                ds.reasons_from(ds.encoded(data), reader)

    def test_control_impossible_requires_reason_and_is_counted(self):
        case_path = self.root / "cases/governance/case.json"
        case = ds.read_json(case_path)
        shutil.rmtree(case_path.parent / "control")
        case["control_impossible"] = True
        ds.write_json(case_path, case)
        with self.assertRaisesRegex(ValueError, "impossibility needs a reason"):
            self.freeze()
        case["control_impossible_reason"] = "Invented example of an incident without a recoverable corrected state."
        ds.write_json(case_path, case)
        result = self.run_set()
        self.assertEqual(result["counts"]["overall"]["false_alarm"]["denominator"], 7)
        self.assertEqual(result["counts"]["overall"]["control_unavailable"]["count"], 1)

    def test_symlinks_and_output_inside_frozen_set_are_refused(self):
        link = self.root / "cases/governance/defect/link"
        link.symlink_to(self.base)
        with self.assertRaisesRegex(ValueError, "symlinks forbidden"):
            self.freeze()
        link.unlink()
        self.freeze()
        with self.assertRaisesRegex(ValueError, "frozen set"):
            ds.run(self.root, self.root / "results", allow_in_repo=True)

    def test_registry_reader_cross_fields_placeholders_and_schema_patterns(self):
        original = ds.read_json(self.detectors)
        variants = []
        bad = copy.deepcopy(original)
        bad["detectors"][0]["exit_status"]["clear"] = [0, 1]
        variants.append(bad)
        bad = copy.deepcopy(original)
        bad["detectors"][0]["argv"] = ["{case_json}"]
        variants.append(bad)
        bad = copy.deepcopy(original)
        bad["detectors"][0]["read"] = {"source": "file", "format": "json", "pointer": "/reasons", "path": "../case.json"}
        variants.append(bad)
        for field, value in (("env_passthrough", ["CREDENTIAL*"]), ("env_passthrough", ["KEY", "KEY"]),
                             ("config_home", "arbitrary")):
            bad = copy.deepcopy(original)
            bad["detectors"][0][field] = value
            variants.append(bad)
        for bad in variants:
            ds.write_json(self.detectors, bad)
            with self.assertRaises(ValueError):
                self.freeze()
        for path in (ROOT / "contracts/schemas").glob("defect_*_v1.json"):
            def walk(value):
                if isinstance(value, dict):
                    self.assertNotIn("oneOf", value)
                    self.assertNotIn("anyOf", value)
                    if "pattern" in value:
                        self.assertTrue(value["pattern"].startswith("^") and value["pattern"].endswith("$"))
                    for child in value.values():
                        walk(child)
                elif isinstance(value, list):
                    for child in value:
                        walk(child)
            walk(ds.read_json(path))
        self.assertEqual(len(ds.registry(ROOT / "contracts/defects/detectors.json")), 7)

    def test_cli_workflow_and_failure_exit(self):
        env = dict(ds.os.environ, PYTHONDONTWRITEBYTECODE="1")
        command = [sys.executable, str(ROOT / "scripts/defect_set.py")]
        steps = [
            ["freeze", "--set", str(self.root), "--detectors", str(self.detectors)],
            ["run", "--set", str(self.root), "--out", str(self.out)],
            ["check", "--results", str(self.out / "results.json"), "--bar", str(self.root / "bar.json")],
            ["report", "--results", str(self.out / "results.json"), "--out", str(self.base / "report.md")],
        ]
        for args in steps:
            completed = subprocess.run(command + args, cwd=self.base, env=env, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ds.main(["freeze", "--set", str(self.root), "--detectors", str(self.detectors)]), 1)


class ShippedDeterministicTests(unittest.TestCase):
    """Execute the shipped argv/readers, with invented temporary input pairs."""

    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.base = Path(temporary).resolve()

    def cli(self, script, *args):
        completed = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                                   env={key: value for key, value in ds.os.environ.items()
                                        if key in {"PATH", "SYSTEMROOT", "LANG", "TMPDIR"}} |
                                       {"PYTHONDONTWRITEBYTECODE": "1"},
                                   cwd=self.base, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr + completed.stdout)

    def write(self, root, relative, value):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, str):
            path.write_text(value)
        else:
            ds.write_json(path, value)

    def adversary_pair(self, clean, failed):
        self.write(clean, "contracts/project.yaml", {"mode": "empirical"})
        self.write(clean, "contracts/claims.yaml", {"claims": []})
        pins = {}
        for mode in ("empirical", "modeling", "hybrid"):
            relative = f"contracts/adversary/batteries/{mode}.json"
            self.write(clean, relative, [{"id": "baseline", "description": "Invented alternative.", "prompt": "Check the alternative."}])
            pins[f"{mode}.json"] = ds.digest((clean / relative).read_bytes())
        self.write(clean, "contracts/adversary/manifest.json",
                   {"schema_version": "research_swarm.adversary_batteries.v1", "files": pins})
        relative = "reports/adversary/rivals.json"
        payload = {"schema_version": "research_swarm.rival_registry.v1", "author_vendor": "codex",
                   "adversary_vendor": "claude", "rivals": []}
        self.write(clean, relative, payload)
        shutil.copytree(clean, failed)
        payload["adversary_vendor"] = payload["author_vendor"]
        self.write(failed, relative, payload)
        return {"reason_code": "claim=* family=* rule=different_vendor"}

    def quality_gates_pair(self, clean, failed):
        self.cli("swarm_init.py", "--mode", "empirical", "--output", clean)
        shutil.copytree(clean, failed)
        pack = ds.read_json(failed / "contracts/pack.json")
        pack["kernel_requires"] = ">=99.0.0,<100.0.0"
        self.write(failed, "contracts/pack.json", pack)
        return {"regex": "^kernel_version_mismatch:.*$"}

    def falsify_claims_pair(self, clean, failed):
        payload = {"claims": [{"claim_id": "invented_lemma", "type": "theoretical", "falsification_spec": {
            "domain": {"x": [0, 1]}, "seed": 17, "inequalities": ["x >= 0"], "comparative_statics": []}}]}
        self.write(clean, "contracts/claims.yaml", payload)
        shutil.copytree(clean, failed)
        payload["claims"][0]["falsification_spec"]["inequalities"] = ["x < 0"]
        self.write(failed, "contracts/claims.yaml", payload)
        return {"reason_code": "inequality_violated"}

    def venue_panel_validate_pair(self, clean, failed):
        fixtures = ROOT / "tests/fixtures/m7_venue_panel"
        plan = ds.read_json(fixtures / "plan_mock.json")
        plan["seats"] = plan["seats"][:1]
        seat = plan["seats"][0]
        seat["fixture"] = str(fixtures / seat["fixture"])
        seat["document"] = str(self.base / "manuscript.txt")
        Path(seat["document"]).write_text("An invented conceptual note with no measured results.\n")
        plan["out_dir"] = str(clean / "panel-run")
        path = self.base / "panel-plan.json"
        ds.write_json(path, plan)
        self.cli("venue_panel.py", "run", "--plan", path)
        shutil.copytree(clean, failed)
        meta_path = failed / "panel-run" / seat["id"] / "meta.json"
        meta = ds.read_json(meta_path)
        meta["validated"] = False
        ds.write_json(meta_path, meta)
        return {"regex": "^.*seat not successful: completed$"}

    def test_every_shipped_deterministic_entry_on_clean_and_failing_snapshots(self):
        shipped = ds.registry(ROOT / "contracts/defects/detectors.json")
        deterministic = {name: entry for name, entry in shipped.items() if entry["kind"] == "deterministic"}
        builders = {"adversary": self.adversary_pair, "quality_gates": self.quality_gates_pair,
                    "falsify_claims": self.falsify_claims_pair, "venue_panel_validate": self.venue_panel_validate_pair}
        self.assertEqual(set(deterministic), set(builders), "Every shipped deterministic entry needs a snapshot pair")
        for name, detector in deterministic.items():
            with self.subTest(detector=name):
                clean, failed = self.base / name / "clean", self.base / name / "failed"
                matcher = builders[name](clean, failed)
                for snapshot, outcome, exit_status in ((clean, "clear", 0), (failed, "matched", 1)):
                    journal = io.StringIO()
                    invocation = ds.invoke(snapshot, detector, matcher, journal, {"detector_id": name})
                    self.assertEqual(invocation["outcome"], outcome, invocation)
                    self.assertEqual(invocation["exit_status"], exit_status)
                    self.assertIsNone(invocation["error"])
                    self.assertEqual(json.loads(journal.getvalue())["exit_status"], exit_status)


if __name__ == "__main__":
    unittest.main()
