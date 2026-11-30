from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from m6_routing_cases import RoutingRejectionCases, swarm
from runtime_test_utils import REPO_ROOT, chdir, scaffold_runtime_repo
from golden.harness import GoldenRepo
import calibrate_referee
import integrity_audit
import quality_gates
import swarm_events
import swarm_init


def envelope(result, model="example-model-a"):
    return json.dumps({"type": "result", "result": result, "usage": {"input_tokens": 41, "output_tokens": 17},
                       "modelUsage": {model: {"inputTokens": 41, "outputTokens": 17}}, "total_cost_usd": 0.125})


def cli_stub(result, model="example-model-a"):
    def run(argv=None, command=None, **kwargs):
        argv = command if command is not None else argv
        return subprocess.CompletedProcess(argv, 0, "fixture CLI 9.8.7" if argv[-1] == "--version" else envelope(result, model), "")
    return run


class RoutingTests(RoutingRejectionCases, unittest.TestCase):
    def setUp(self):
        if hasattr(swarm_events, "_CLI_VERSIONS"):
            swarm_events._CLI_VERSIONS.clear()

    def root(self, tmp):
        root = Path(tmp)
        scaffold_runtime_repo(root)
        (root / "contracts/framework.json").write_bytes((REPO_ROOT / "contracts/framework.json").read_bytes())
        (root / "contracts/program_templates").mkdir(exist_ok=True)
        (root / "contracts/program_templates/empirical.yaml").write_bytes((REPO_ROOT / "contracts/program_templates/empirical.yaml").read_bytes())
        return root

    def invoke(self, role, root):
        if role == "planner":
            return swarm._invoke_planner(mode="triage", context={"trigger_id": "fixture"}, repo=root,
                                          args=argparse.Namespace(planner_backend="claude"))
        if role == "referee":
            return swarm._invoke_referee(context={}, repo=root, task_id="T991", backend="claude",
                                          referee_family="claude", timeout_seconds=2)
        return integrity_audit._load_transcript(scratch=root, backend="claude", mock_path=None, context={}, timeout=2)

    def test_declared_aliases_optional_effort_and_cli_version_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.root(tmp)
            framework = json.loads((root / "contracts/framework.json").read_text())
            del framework["executors"]["planner"]["effort"]
            for member in framework["executors"]["referee_panel"]:
                member.pop("cli_version", None)
            (root / "contracts/framework.json").write_text(json.dumps(framework))
            with chdir(root):
                for gate in (quality_gates.gate_framework_contract, quality_gates.gate_referee_rubrics):
                    result = gate()
                    self.assertTrue(result.ok, result.details)

    def test_argv_alias_effort_json_and_codex_defaults(self):
        with mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli"):
            for argv, expected in ((swarm._claude_planner_argv(REPO_ROOT), "fable"),
                                   (swarm._claude_referee_argv(REPO_ROOT), "fable"),
                                   (integrity_audit.claude_audit_argv(REPO_ROOT), "opus")):
                self.assertEqual(argv[argv.index("--model") + 1], expected)
                self.assertEqual(argv[argv.index("--effort") + 1], "xhigh")
                self.assertEqual(argv[argv.index("--output-format") + 1], "json")
                self.assertFalse(any(char.isdigit() or char == "." for char in argv[argv.index("--model") + 1]))
            base = dict(prompt="fixture", sandbox="workspace-write", unattended=False, allow_network=False, workdir=REPO_ROOT)
            default = swarm._codex_exec_cmd(model=None, **base)
            self.assertNotIn("-m", default)
            self.assertNotIn("--model", default)
            self.assertNotIn("--effort", default)
            self.assertNotIn("operator-override", swarm._codex_exec_cmd(model="operator-override", **base))

    def test_every_role_records_actual_envelope_and_cached_version(self):
        results = {"planner": '```json\n{"proposals": []}\n```',
                   "referee": '```json\n{"referee_family":"claude","verdicts":[],"opened_artifacts":[],"overall":"supported"}\n```',
                   "integrity_audit": '{"audit_family":"claude"}'}
        for role, result in results.items():
            with self.subTest(role=role), tempfile.TemporaryDirectory() as tmp:
                root = self.root(tmp)
                swarm_events._CLI_VERSIONS.clear()
                with (mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli"),
                      mock.patch("swarm._invoke_executor", side_effect=cli_stub(result)) as run):
                    outcome = self.invoke(role, root)
                    again = self.invoke(role, root)
                if role != "integrity_audit":
                    self.assertEqual(outcome.returncode, 0, outcome.stdout)
                    self.assertEqual(again.returncode, 0, again.stdout)
                    binding = outcome.binding
                else:
                    binding = outcome["binding"]
                self.assertEqual(sum(call.kwargs["command"][-1] == "--version" for call in run.call_args_list), 1)
                invocation = next(call for call in run.call_args_list if "input_text" in call.kwargs)
                self.assertEqual(binding["prompt_sha256"], hashlib.sha256(invocation.kwargs["input_text"].encode()).hexdigest())
                self.assertEqual(binding["resolved_models"], ["example-model-a"])
                self.assertEqual((binding["input_tokens"], binding["output_tokens"], binding["cost_usd"]), (41, 17, .125))
                self.assertEqual(binding["cli_version"], "fixture CLI 9.8.7")
                self.assertGreaterEqual(binding["wall_clock_seconds"], 0)
                record = json.loads((root / f"reports/status/binding/{role}.json").read_text())
                self.assertEqual(record["alias"], "opus" if role == "integrity_audit" else "fable")
                events, malformed = swarm_events.read_events(root)
                self.assertEqual(malformed, 0)
                event = next(event for event in events if event["event"] == f"{role}_invocation")
                self.assertEqual(event["binding"], binding)
                if role == "referee":
                    self.assertIn('Return referee_family exactly as "claude".', invocation.kwargs["input_text"])
                    self.assertTrue(record["instruction_sha256s"])

    def test_non_json_stdout_fails_closed_for_every_role(self):
        for role in ("planner", "referee", "integrity_audit"):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as tmp:
                root = self.root(tmp)
                def run(argv=None, command=None, **kwargs):
                    argv = command if command is not None else argv
                    return subprocess.CompletedProcess(argv, 0, "fixture CLI" if argv[-1] == "--version" else '```json\n{"proposals": []}\n```', "")
                with (mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli"),
                      mock.patch("swarm._invoke_executor", side_effect=run)):
                    if role == "integrity_audit":
                        with self.assertRaisesRegex(ValueError, "claude_output_not_json"):
                            self.invoke(role, root)
                    else:
                        outcome = self.invoke(role, root)
                        self.assertEqual(outcome.returncode, 1)
                        self.assertEqual(outcome.stdout, "claude_output_not_json")
                self.assertFalse((root / f"reports/status/binding/{role}.json").exists())
                events, _ = swarm_events.read_events(root)
                event = next(event for event in reversed(events) if event["event"] == f"{role}_invocation")
                self.assertEqual(event["error"], "claude_output_not_json")

    def test_binding_drift_requires_attributed_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.root(tmp)
            result = '```json\n{"proposals": []}\n```'
            with mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli"):
                for model, expected in (("model-one", 0), ("model-two", 1)):
                    with mock.patch("swarm._invoke_executor", side_effect=cli_stub(result, model)):
                        outcome = self.invoke("planner", root)
                    self.assertEqual(outcome.returncode, expected, outcome.stdout)
                self.assertIn("binding_drift:planner:pending_digest=", outcome.stdout)
                events, _ = swarm_events.read_events(root)
                self.assertTrue(any(event.get("escalation_class") == "binding_change" for event in events))
                args = swarm.build_parser().parse_args(["accept-binding", "--role", "planner", "--pending-digest", json.loads((root / "reports/status/binding/planner.json").read_text())["pending_binding_digest"], "--reason", "Approved route update", "--accepted-by", "Operator"])
                with mock.patch.object(swarm, "_repo_root", return_value=root), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(args.func(args), 0)
                record = json.loads((root / "reports/status/binding/planner.json").read_text())
                self.assertEqual(record["primary_model"], "model-two")
                self.assertNotIn("pending_binding", record)
                with mock.patch("swarm._invoke_executor", side_effect=cli_stub(result, "model-two")):
                    self.assertEqual(self.invoke("planner", root).returncode, 0)
            events, _ = swarm_events.read_events(root)
            acceptance = next(event for event in events if event["event"] == "binding_accepted")
            self.assertEqual(acceptance["accepted_by"], "Operator")
            self.assertEqual(acceptance["reason"], "Approved route update")

    def test_all_binding_tuple_fields_detect_drift(self):
        baseline = dict(alias="fable", primary_model="model-one", effort="xhigh", cli_version="CLI", instruction_sha256s={"rubric": "b" * 64})
        for field, replacement in dict(alias="opus", primary_model="model-two", effort="high", cli_version="CLI-new", instruction_sha256s={}).items():
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                swarm_events.check_binding(root, "referee", baseline)
                with self.assertRaisesRegex(ValueError, "binding_drift"):
                    swarm_events.check_binding(root, "referee", {**baseline, field: replacement})

    def test_allowed_mock_science_marks_cycle_events_and_worker_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = GoldenRepo.create(tmp)
            args = swarm.build_parser().parse_args(["supervise", "--once", "--allow-mock-science"])
            fixture.write_task("active", "T991", state="active", outputs=["README.md"], gates=["python scripts/noop_gate.py"])
            (fixture.root / ".orchestrator/mock_transcripts").mkdir(exist_ok=True)
            (fixture.root / ".orchestrator/mock_transcripts/T991.json").write_text(json.dumps({"schema_version": swarm.MOCK_TRANSCRIPT_SCHEMA_VERSION, "actions": [], "returncode": 0, "stdout": "fixture complete"}))
            steps = ("sync", "reap", "tick", "referee", "judge", "merge", "sweep", "clean", "repair", "plan", "escalate", "account")
            fixture.git("add", ".")
            fixture.git("commit", "-m", "mock science fixture")
            fixture.git("push", "origin", "main")
            def worker(_args):
                self.assertTrue(swarm_events.CONTAINS_MOCK_SCIENCE.get())
                code, summary = fixture.run_task("T991", executor_backend="mock")
                self.assertEqual(code, 0, summary)
                manifest = json.loads((fixture.root / summary["run_manifest"]).read_text())
                self.assertTrue(manifest["contains_mock_science"])
                self.assertIsNone(manifest["executor"]["model"])
                return {}
            with contextlib.ExitStack() as stack:
                stack.enter_context(chdir(fixture.root))
                stack.enter_context(mock.patch.object(swarm, "_repo_root", return_value=fixture.root))
                stack.enter_context(mock.patch.object(swarm, "_require_containment"))
                stack.enter_context(mock.patch.object(swarm, "_preflight_strict_sync_requirements"))
                stack.enter_context(mock.patch.object(swarm, "_ready_for_review_contexts", return_value={}))
                stack.enter_context(mock.patch.object(swarm, "_task_branch_contexts", return_value={}))
                for step in steps:
                    stack.enter_context(mock.patch.object(swarm, "_step_" + step, side_effect=worker if step == "tick" else None, return_value={}))
                output = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                self.assertEqual(swarm.cmd_supervise(args), 0)
            self.assertTrue(json.loads(output.getvalue())["contains_mock_science"])
            events, _ = swarm_events.read_events(fixture.root)
            self.assertTrue(events)
            self.assertTrue(all(event.get("contains_mock_science") is True for event in events), events)
            self.assertFalse(swarm_events.CONTAINS_MOCK_SCIENCE.get())

    def test_live_referee_and_auditor_reports_contain_kernel_binding(self):
        import test_m3b_referee as referees
        import test_m3b_batch2 as audits
        original_run = subprocess.run
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "referee"
            fixture = referees.RefereeFixture(root)
            transcript = json.loads(fixture.write_mock(family="claude").read_text())
            (root / "contracts/framework.json").write_bytes((REPO_ROOT / "contracts/framework.json").read_bytes())
            args = referees._args(fixture.task_id, "claude")
            args.referee_backend = "claude"
            def referee_cli(argv=None, command=None, **kwargs):
                argv = command if command is not None else argv
                if argv[0] == "claude":
                    return cli_stub('```json\n' + json.dumps(transcript) + '\n```')(argv, **kwargs)
                return original_run(argv, **kwargs)
            with (referees._fixture_root(root), contextlib.redirect_stdout(io.StringIO()),
                  mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli"),
                  mock.patch("swarm._invoke_executor", side_effect=referee_cli)):
                self.assertEqual(swarm.cmd_referee_task(args), 0)
            _, report = fixture.latest_report()
            events, _ = swarm_events.read_events(root)
            invocation = next(event for event in events if event["event"] == "referee_invocation")
            self.assertEqual(report["binding"], invocation["binding"])
            self.assertEqual(quality_gates._schema_failures(report, REPO_ROOT / "contracts/schemas/referee_report_v2.json"), [])
        for tamper in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = audits.IntegrityAuditTest()._audit_fixture(root)
                transcript = args.mock_transcript.read_text()
                (root / "contracts/framework.json").write_bytes((REPO_ROOT / "contracts/framework.json").read_bytes())
                (root / "contracts/prompts").mkdir(parents=True)
                (root / "contracts/prompts/integrity_auditor.md").write_bytes((REPO_ROOT / "contracts/prompts/integrity_auditor.md").read_bytes())
                args.backend = "claude"
                def audit_cli(argv=None, command=None, **kwargs):
                    argv = command if command is not None else argv
                    if argv[0] == "claude":
                        if tamper and argv[-1] != "--version":
                            target = root / "reports/status/events/unauthorized.json"
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_text("unauthorized model write")
                        return cli_stub(transcript)(argv, **kwargs)
                    return original_run(argv, **kwargs)
                with mock.patch("swarm._invoke_executor", side_effect=audit_cli):
                    report = integrity_audit.run_audit(args)
                self.assertEqual(report["status"], "block" if tamper else "pass", report["failures"])
                if tamper:
                    self.assertIn("main_repo_mutated_during_audit:reports/status/events/unauthorized.json", report["failures"])
                saved = json.loads((root / args.output).read_text())
                events, _ = swarm_events.read_events(root)
                invocation = next(event for event in events if event["event"] == "integrity_audit_invocation")
                self.assertEqual(saved["binding"], invocation["binding"])
                self.assertEqual(quality_gates._schema_failures(saved, REPO_ROOT / "contracts/schemas/integrity_audit_v1.json"), [])

    def test_failed_cli_still_records_reported_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def run(argv=None, command=None, **kwargs):
                argv = command if command is not None else argv
                if argv[-1] == "--version":
                    return subprocess.CompletedProcess(argv, 0, "CLI fixture", "")
                payload = json.loads(envelope("quota failure"))
                payload["is_error"] = True
                return subprocess.CompletedProcess(argv, 1, json.dumps(payload), "")
            with mock.patch("swarm._invoke_executor", side_effect=run), self.assertRaisesRegex(ValueError, "claude_cli_failed:1"):
                swarm_events.invoke_claude(repo=root, cwd=root, role="planner", argv=["fixture", "--model", "fable"], prompt="prompt", env={}, timeout=1)
            events, _ = swarm_events.read_events(root)
            self.assertEqual(events[-1]["binding"]["input_tokens"], 41)
            self.assertEqual(events[-1]["binding"]["cost_usd"], .125)
            self.assertFalse((root / "reports/status/binding/planner.json").exists())
            with mock.patch("swarm._invoke_executor", side_effect=cli_stub("retry succeeds")) as retry:
                response, _ = swarm_events.invoke_claude(repo=root, cwd=root, role="planner", argv=["fixture", "--model", "fable"], prompt="prompt", env={}, timeout=1)
            self.assertEqual(response, "retry succeeds")
            retry.assert_called_once()
            self.assertTrue((root / "reports/status/binding/planner.json").is_file())
            events, _ = swarm_events.read_events(root)
            self.assertIsNone(events[-1]["error"])

    def test_calibration_preserves_alias_and_actual_models_without_cli_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.root(tmp)
            binding = calibrate_referee._evaluated_binding(repo=root, transcript={"backend": "claude", "family": "claude", "model": "fable", "resolved_models": ["actual-model"]})
            self.assertEqual(binding["model"], "fable")
            self.assertEqual(binding["resolved_models"], ["actual-model"])

    def test_reference_pack_compatible_without_historical_exemption_drift(self):
        with chdir(REPO_ROOT):
            for gate in (quality_gates.gate_pack_compat, quality_gates.gate_historical_exemptions):
                result = gate()
                self.assertTrue(result.ok, result.details)

    def test_all_three_cli_scaffolds_pass_their_gates_and_panel_contract(self):
        for mode in ("empirical", "modeling", "hybrid"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "pack"
                cp = subprocess.run(["python3.11", str(REPO_ROOT / "scripts/swarm_init.py"), "--mode", mode, "--output", str(root)], capture_output=True, text=True)
                self.assertEqual(cp.returncode, 0, cp.stderr)
                cp = subprocess.run(["make", "gate"], cwd=root, capture_output=True, text=True)
                self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
                with chdir(root):
                    result = quality_gates.gate_referee_rubrics()
                self.assertTrue(result.ok, result.details)
