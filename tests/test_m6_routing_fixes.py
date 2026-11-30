"""Offline regression witnesses for the nine routing review findings."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

import test_m6_routing as routing
from test_m6_routing import cli_stub, envelope, swarm
from runtime_test_utils import REPO_ROOT, chdir, init_git_fixture_repo
import integrity_audit
import quality_gates
import swarm_events
import test_m3b_referee as referees


class RoutingFixTests(unittest.TestCase):
    root = routing.RoutingTests.root

    def setUp(self):
        swarm_events._CLI_VERSIONS.clear()

    def invoke(self, root, role="planner", context=None):
        context = context or {"trigger_id": "first"}
        if role == "planner":
            return swarm._invoke_planner(mode="triage", context=context, repo=root,
                                         args=argparse.Namespace(planner_backend="claude"))
        if role == "referee":
            return swarm._invoke_referee(context=context, repo=root, task_id="T991", backend="claude",
                                         referee_family="claude", timeout_seconds=2)
        return integrity_audit._load_transcript(scratch=root, backend="claude", mock_path=None,
                                               context=context, timeout=2)

    def result(self, role):
        return {"planner": '```json\n{"proposals": []}\n```',
                "referee": '```json\n{"referee_family":"claude","verdicts":[],"opened_artifacts":[],"overall":"supported"}\n```',
                "integrity_audit": '{"audit_family":"claude"}'}[role]

    def test_different_contexts_do_not_change_program_binding(self):
        for role in ("planner", "referee", "integrity_audit"):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as tmp:
                root = self.root(tmp)
                with (mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli"),
                      mock.patch("swarm._invoke_executor", side_effect=cli_stub(self.result(role), "example-model-a"))):
                    first = self.invoke(root, role)
                    second = self.invoke(root, role, {"trigger_id": "second", "task": "different"})
                if role == "integrity_audit":
                    a, b = first["binding"], second["binding"]
                else:
                    self.assertEqual(second.returncode, 0, second.stdout)
                    a, b = first.binding, second.binding
                self.assertNotEqual(a["prompt_sha256"], b["prompt_sha256"])
                record = json.loads((root / f"reports/status/binding/{role}.json").read_text())
                self.assertNotIn("prompt_sha256", record)
                self.assertTrue(record["instruction_sha256s"])

    def test_fixed_instruction_drift_refuses_before_executor(self):
        for role, instruction in (("planner", "contracts/prompts/planner.md"),
                                  ("planner", "contracts/program_templates/empirical.yaml"),
                                  ("referee", "contracts/prompts/referee.md"),
                                  ("referee", "contracts/rubrics/analysis.yaml"),
                                  ("integrity_audit", "contracts/prompts/integrity_auditor.md")):
            with self.subTest(role=role, instruction=instruction), tempfile.TemporaryDirectory() as tmp:
                root = self.root(tmp)
                with (mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli"),
                      mock.patch("swarm._invoke_executor", side_effect=cli_stub(self.result(role), "example-model-a")) as run):
                    self.invoke(root, role)
                    path = root / instruction
                    path.write_text(path.read_text() + "\n ")
                    run.reset_mock()
                    if role == "integrity_audit":
                        with self.assertRaisesRegex(ValueError, "binding_drift"):
                            self.invoke(root, role)
                    else:
                        outcome = self.invoke(root, role)
                        self.assertEqual(outcome.returncode, 1)
                        self.assertIn("binding_drift", outcome.stdout)
                    run.assert_not_called()

    def test_primary_change_discards_output_but_auxiliary_does_not_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.root(tmp)
            result = self.result("planner")
            with (mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli"),
                  mock.patch("swarm._invoke_executor", side_effect=cli_stub(result, "example-model-a"))):
                self.assertEqual(self.invoke(root).returncode, 0)
            payload = json.loads(envelope(result, "example-model-a"))
            payload["modelUsage"]["example-auxiliary"] = {"outputTokens": 2, "costUSD": .001}
            with (mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli"),
                  mock.patch("swarm._invoke_executor", return_value=subprocess.CompletedProcess([], 0, json.dumps(payload), ""))):
                outcome = self.invoke(root)
            self.assertEqual(outcome.returncode, 0, outcome.stdout)
            self.assertEqual(outcome.binding["primary_model"], "example-model-a")
            with (mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli"),
                  mock.patch("swarm._invoke_executor", side_effect=cli_stub(result, "example-model-b")) as run):
                outcome = self.invoke(root)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(outcome.returncode, 1)
            self.assertEqual(outcome.proposals, [])
            self.assertIn("binding_drift", outcome.stdout)

    def test_full_usage_allowlist_and_primary_tiebreaks(self):
        payload = {
            "type": "result", "subtype": "success", "is_error": False, "result": "ok",
            "num_turns": 3, "duration_ms": 1234, "duration_api_ms": 987,
            "total_cost_usd": .42, "session_id": "private-session", "credential_expires_at": "private-expiry",
            "usage": {"input_tokens": 2, "cache_creation_input_tokens": 6791,
                      "cache_read_input_tokens": 71, "output_tokens": 34,
                      "output_tokens_details": {"thinking_tokens": 13}, "unexpected": "private"},
            "modelUsage": {"example-model-a": {"inputTokens": 2, "outputTokens": 34,
                "cacheReadInputTokens": 71, "cacheCreationInputTokens": 6791,
                "costUSD": .42, "canonicalModel": "example-model-a", "unexpected": "private"}},
        }
        _, metrics = swarm_events.parse_claude_envelope(json.dumps(payload))
        for key, value in {"input_tokens": 2, "cache_creation_input_tokens": 6791,
                           "cache_read_input_tokens": 71, "output_tokens": 34, "thinking_tokens": 13,
                           "cost_usd": .42, "duration_ms": 1234, "duration_api_ms": 987,
                           "num_turns": 3, "primary_model": "example-model-a"}.items():
            self.assertEqual(metrics.get(key), value, key)
        expected = {key: value for key, value in payload["modelUsage"]["example-model-a"].items() if key != "unexpected"}
        self.assertEqual(metrics["model_usage"], {"example-model-a": expected})
        self.assertNotIn("private", json.dumps(metrics))
        # Highest output, then highest cost, then lexicographically first name.
        payload["modelUsage"] = {"example-c": {"outputTokens": 34, "costUSD": .5},
                                 "example-b": {"outputTokens": 34, "costUSD": .5},
                                 "example-a": {"outputTokens": 33, "costUSD": 2}}
        self.assertEqual(swarm_events.parse_claude_envelope(json.dumps(payload))[1]["primary_model"], "example-b")

    def test_noncanonical_backends_are_rejected_and_still_validate_alias(self):
        for role in ("planner", "integrity_audit", "referee_panel"):
            for backend in ("Claude", " claude "):
                with self.subTest(role=role, backend=backend), tempfile.TemporaryDirectory() as tmp:
                    root = self.root(tmp)
                    path = root / "contracts/framework.json"
                    framework = json.loads(path.read_text())
                    config = framework["executors"][role]
                    if isinstance(config, list):
                        config = config[0]
                    config.update(backend=backend, model="example-pin-123")
                    path.write_text(json.dumps(framework))
                    with chdir(root):
                        gate = quality_gates.gate_framework_contract()
                    self.assertFalse(gate.ok, gate.details)
                    self.assertIn("backend_not_canonical", str(gate.details))
                    self.assertIn("model_not_declared_alias", str(gate.details))
                    if role == "integrity_audit":
                        with self.assertRaisesRegex(ValueError, "executor_routing_invalid"):
                            integrity_audit.claude_audit_argv(root)

    def drift(self, root, model="example-model-b"):
        baseline = dict(alias="fable", primary_model="example-model-a", effort="xhigh",
                        cli_version="fixture CLI", instruction_sha256s={"charter": "a" * 64})
        path = root / "reports/status/binding/planner.json"
        if not path.exists():
            swarm_events.check_binding(root, "planner", baseline)
        with self.assertRaisesRegex(ValueError, "binding_drift") as caught:
            swarm_events.check_binding(root, "planner", {**baseline, "primary_model": model})
        record = json.loads(path.read_text())
        digest = hashlib.sha256(json.dumps(record["pending_binding"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.assertIn(digest, str(caught.exception))
        return baseline, digest

    def test_accept_binding_requires_inspected_digest_and_status_prints_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.root(tmp)
            _, digest = self.drift(root)
            args = swarm.build_parser().parse_args(["status", "--json", "--no-fetch"])
            output = io.StringIO()
            with (mock.patch.object(swarm, "_repo_root", return_value=root),
                  mock.patch.object(swarm.swarm_claims, "read_claims", return_value={}),
                  contextlib.redirect_stdout(output)):
                self.assertEqual(args.func(args), 0)
            self.assertIn(digest, output.getvalue())
            with self.assertRaisesRegex(ValueError, "binding_pending_digest_mismatch"):
                swarm_events.accept_binding(root, "planner", "inspected", "operator", "0" * 64)
            args = swarm.build_parser().parse_args(["accept-binding", "--role", "planner",
                    "--reason", "inspected", "--accepted-by", "operator", "--pending-digest", digest])
            with mock.patch.object(swarm, "_repo_root", return_value=root), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(args.func(args), 0)
            record = json.loads((root / "reports/status/binding/planner.json").read_text())
            self.assertEqual(record["primary_model"], "example-model-b")
            self.assertNotIn("pending_binding", record)

    def test_retried_drift_cannot_accept_stale_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.root(tmp)
            _, stale = self.drift(root)
            _, current = self.drift(root, "example-model-c")
            self.assertNotEqual(stale, current)
            with self.assertRaisesRegex(ValueError, "binding_pending_digest_mismatch"):
                swarm_events.accept_binding(root, "planner", "inspected", "operator", stale)

    def test_matching_call_clears_pending_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.root(tmp)
            baseline, digest = self.drift(root)
            swarm_events.check_binding(root, "planner", baseline)
            record = json.loads((root / "reports/status/binding/planner.json").read_text())
            self.assertNotIn("pending_binding", record)
            with self.assertRaisesRegex(ValueError, "binding_change_not_pending"):
                swarm_events.accept_binding(root, "planner", "inspected", "operator", digest)

    def test_linked_worktree_uses_primary_binding_and_acceptance(self):
        original_run = subprocess.run
        with tempfile.TemporaryDirectory() as tmp:
            root = self.root(str(Path(tmp) / "repo"))
            init_git_fixture_repo(root)
            linked = Path(tmp) / "linked"
            subprocess.run(["git", "worktree", "add", "-b", "fixture-linked", str(linked)], cwd=root, check=True, capture_output=True)
            def run(argv=None, command=None, **kwargs):
                argv = command if command is not None else argv
                if argv[0] == "git":
                    return original_run(argv, **kwargs)
                return cli_stub(self.result("planner"), "example-model-b")(argv, **kwargs)
            with mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli"):
                with mock.patch("swarm._invoke_executor", side_effect=cli_stub(self.result("planner"), "example-model-a")):
                    self.assertEqual(self.invoke(root).returncode, 0)
                with mock.patch("swarm._invoke_executor", side_effect=run):
                    outcome = self.invoke(linked)
            self.assertEqual(outcome.returncode, 1, outcome.stdout)
            self.assertIn("binding_drift", outcome.stdout)
            self.assertFalse((linked / "reports/status/binding/planner.json").exists())
            record = json.loads((root / "reports/status/binding/planner.json").read_text())
            swarm_events.accept_binding(linked, "planner", "inspected", "operator", record["pending_binding_digest"])
            self.assertEqual(json.loads((root / "reports/status/binding/planner.json").read_text())["primary_model"], "example-model-b")

    def test_missing_binding_after_live_journal_does_not_rebaseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.root(tmp)
            with (mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli"),
                  mock.patch("swarm._invoke_executor", side_effect=cli_stub(self.result("planner"), "example-model-a")) as run):
                self.assertEqual(self.invoke(root).returncode, 0)
                (root / "reports/status/binding/planner.json").unlink()
                run.reset_mock()
                outcome = self.invoke(root)
            self.assertEqual(outcome.returncode, 1)
            self.assertIn("binding_record_missing", outcome.stdout)
            run.assert_not_called()
            args = swarm.build_parser().parse_args(["status", "--no-fetch", "--json"])
            output = io.StringIO()
            with (mock.patch.object(swarm, "_repo_root", return_value=root),
                  mock.patch.object(swarm.swarm_claims, "read_claims", return_value={}),
                  contextlib.redirect_stdout(output)):
                self.assertEqual(args.func(args), 0)
            missing = json.loads(output.getvalue())["missing_bindings"]["planner"]
            self.assertEqual(missing["binding"]["primary_model"], "example-model-a")
            self.assertEqual(missing["digest"], swarm_events.binding_digest(missing["binding"]))
            restore = ["accept-binding", "--role", "planner", "--restore", "--digest",
                       "0" * 64, "--reason", "restore inspected baseline", "--accepted-by", "operator"]
            args = swarm.build_parser().parse_args(restore)
            with mock.patch.object(swarm, "_repo_root", return_value=root):
                with self.assertRaisesRegex(ValueError, "binding_restore_digest_mismatch"):
                    args.func(args)
                self.assertFalse((root / "reports/status/binding/planner.json").exists())
                args.digest = missing["digest"]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(args.func(args), 0)
            path = root / "reports/status/binding/planner.json"
            record = json.loads(path.read_text())
            self.assertEqual({field: record[field] for field in swarm_events.BINDING_FIELDS}, missing["binding"])
            restored = swarm_events.read_events(root)[0][-1]
            self.assertEqual(restored["event"], "binding_restored")
            self.assertEqual(restored["accepted_by"], "operator")
            self.assertEqual(restored["digest"], missing["digest"])
            with (mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli"),
                  mock.patch("swarm._invoke_executor", side_effect=cli_stub(self.result("planner"), "example-model-a"))):
                self.assertEqual(self.invoke(root).returncode, 0)
            with (mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli"),
                  mock.patch("swarm._invoke_executor", side_effect=cli_stub(self.result("planner"), "example-model-b"))):
                self.assertIn("binding_drift", self.invoke(root).stdout)

    def test_only_failed_journal_events_allow_a_new_first_call(self):
        for role in swarm_events.BINDING_ROLES:
            with self.subTest(role=role), tempfile.TemporaryDirectory() as tmp:
                swarm_events._CLI_VERSIONS.clear()
                root = self.root(tmp)
                baseline = dict(alias="fable", primary_model="example-model-a", effort="xhigh",
                                cli_version="fixture CLI", instruction_sha256s={})
                swarm_events.append_event(root, {"event": f"{role}_invocation", "role": role,
                    "backend": "claude", "binding": baseline, "error": "claude_cli_failed:7"})
                self.assertEqual(swarm_events.missing_bindings(root), {})
                with (mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli"),
                      mock.patch("swarm._invoke_executor", side_effect=cli_stub(self.result(role))) as run):
                    outcome = self.invoke(root, role)
                self.assertEqual(run.call_count, 2)
                self.assertTrue((root / f"reports/status/binding/{role}.json").is_file())
                if role != "integrity_audit":
                    self.assertEqual(outcome.returncode, 0, outcome.stdout)

    def test_partial_journal_cannot_restore_and_explicit_binding_events_preserve_guard(self):
        baseline = dict(alias="fable", primary_model="example-model-a", effort=None,
                        cli_version="fixture CLI", instruction_sha256s={})
        for field in swarm_events.BINDING_FIELDS:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                partial = {key: value for key, value in baseline.items() if key != field}
                swarm_events.append_event(root, {"event": "planner_invocation", "role": "planner",
                    "error": None, "binding": partial})
                with self.assertRaisesRegex(ValueError, "binding_restore_unavailable"):
                    swarm_events.restore_binding(root, "planner", "inspected", "operator", swarm_events.binding_digest(partial))
                # A partial successful event is not baseline evidence either.
                swarm_events.check_binding(root, "planner", baseline, preflight=True)
        for event in ("binding_accepted", "binding_drift", "binding_restored"):
            with self.subTest(event=event), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                swarm_events.append_event(root, {"event": event, "role": "planner"})
                with self.assertRaisesRegex(ValueError, "binding_record_missing"):
                    swarm_events.check_binding(root, "planner", baseline, preflight=True)
                with self.assertRaisesRegex(ValueError, "binding_restore_unavailable"):
                    swarm_events.restore_binding(root, "planner", "inspected", "operator", "0" * 64)

    def test_successful_invocation_name_identifies_role_without_redundant_role_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binding = dict(alias="fable", primary_model="example-model-a", effort=None,
                           cli_version="fixture CLI", instruction_sha256s={})
            swarm_events.append_event(root, {"event": "planner_invocation", "error": None, "binding": binding})
            with self.assertRaisesRegex(ValueError, "binding_record_missing"):
                swarm_events.check_binding(root, "planner", binding, preflight=True)
            self.assertEqual(swarm_events.missing_bindings(root)["planner"]["binding"], binding)

    def test_failed_call_records_returncode_and_sanitized_stderr_before_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.root(tmp)
            stderr = "x" * 2300 + f"\nauth failed at {Path.home()}/private/config and /home/example/token\n"
            def run(argv=None, command=None, **kwargs):
                argv = command if command is not None else argv
                return subprocess.CompletedProcess(argv, 0, "fixture CLI", "") if argv[-1] == "--version" else subprocess.CompletedProcess(argv, 7, "not JSON", stderr)
            with (mock.patch("swarm._invoke_executor", side_effect=run),
                  mock.patch.object(swarm, "_which_or_none", return_value="fixture-cli")):
                outcome = self.invoke(root)
            self.assertEqual(outcome.stdout, "claude_cli_failed:7")
            event = next(event for event in reversed(swarm_events.read_events(root)[0]) if event["event"] == "planner_invocation")
            self.assertEqual(event["returncode"], 7)
            self.assertLessEqual(len(event["stderr_tail"]), 2000)
            self.assertIn("auth failed", event["stderr_tail"])
            self.assertIn("<HOME>", event["stderr_tail"])
            self.assertNotIn(str(Path.home()), event["stderr_tail"])
            self.assertNotIn("/home/example", event["stderr_tail"])

    def test_mock_marker_crosses_supervisor_subprocesses_and_heartbeat_thread(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = referees.RefereeFixture(Path(tmp) / "repo", complexity_tier="M")
            root = fixture.root
            fixture.write_mock(family="mock")
            manifest = json.loads(fixture.manifest.read_text())
            manifest["contains_mock_science"] = True
            fixture.manifest.write_text(json.dumps(manifest))
            contract = swarm.load_framework_contract(root)
            task = swarm.load_task(fixture.task_path, contract)
            context = {task.task_id: {"task": task, "worktree": root, "manifest_path": fixture.manifest,
                                      "manifest": manifest, "contract": contract}}
            args = swarm.build_parser().parse_args(["supervise", "--once", "--allow-mock-science"])
            # Real referee and Judge subprocesses; only unrelated supervisor work is replaced.
            with contextlib.ExitStack() as stack:
                stack.enter_context(referees._fixture_root(root))
                stack.enter_context(mock.patch.object(swarm, "_require_containment"))
                stack.enter_context(mock.patch.object(swarm, "_preflight_strict_sync_requirements"))
                stack.enter_context(mock.patch.object(swarm, "_ready_for_review_contexts", return_value=context))
                stack.enter_context(mock.patch.object(swarm, "_task_branch_contexts", return_value={}))
                for step in ("sync", "reap", "tick", "merge", "sweep", "clean", "repair", "plan", "escalate", "account"):
                    stack.enter_context(mock.patch.object(swarm, "_step_" + step, return_value={}))
                real_referee = swarm._step_referee
                def referee_step(*a, **kw):
                    beat = threading.Event()
                    claim = SimpleNamespace(session_id=swarm._ACTOR_SESSION_ID, sha="fixture-sha",
                                            payload={"lease_ttl_seconds": 3})
                    def renew(*renew_args, **renew_kwargs):
                        renew_kwargs["journal"]({"event": "heartbeat_witness", "task_id": task.task_id})
                        beat.set()
                        return SimpleNamespace(ok=True, sha="renewed-fixture-sha")
                    with (mock.patch.object(swarm.swarm_claims, "read_claims", return_value={task.task_id: claim}),
                          mock.patch.object(swarm.swarm_claims, "renew_lease", side_effect=renew),
                          swarm._lease_heartbeat(repo=root, remote="origin", task_id=task.task_id) as heartbeat):
                        self.assertTrue(beat.wait(5), "lease heartbeat did not run")
                    self.assertTrue(heartbeat)
                    return real_referee(*a, **kw)
                stack.enter_context(mock.patch.object(swarm, "_step_referee", side_effect=referee_step))
                output = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                self.assertEqual(swarm.cmd_supervise(args), 0)
            summary = json.loads(output.getvalue())
            self.assertEqual(summary["referee"]["reported"][0]["returncode"], 0, summary)
            self.assertTrue(summary["judge"]["judged"], summary)
            report = json.loads(sorted((root / ".swarm/referee_pending/reports/status/referee_reports").glob("*.json"))[-1].read_text())
            review = json.loads(sorted((root / "reports/status/reviews").glob("*.json"))[-1].read_text())
            for artifact in (report, review):
                self.assertTrue(artifact.get("contains_mock_science"), artifact)
                self.assertEqual(artifact.get("backend"), "mock")
            review.pop("backend")
            self.assertTrue(quality_gates._schema_failures(review, REPO_ROOT / "contracts/schemas/judge_review_log_v3.json"))
            events = swarm_events.read_events(root)[0]
            self.assertTrue(any(e["event"] == "heartbeat_witness" for e in events))
            self.assertTrue(all(e.get("contains_mock_science") is True for e in events), events)

    def test_judge_and_release_refuse_mock_vote_for_live_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = referees.RefereeFixture(Path(tmp) / "repo", task_kind="writing", workstream="W7")
            manifest = json.loads(fixture.manifest.read_text())
            manifest["contains_mock_science"] = False
            fixture.manifest.write_text(json.dumps(manifest))
            fixture.write_mock()
            self.assertEqual(fixture.run()[0], 0)
            report_path, report = fixture.latest_report()
            report["backend"] = "mock"
            report_path.write_text(json.dumps(report))
            referees._materialize_release_surface(fixture)
            with referees._fixture_root(fixture.root):
                task = swarm.load_task(fixture.task_path, swarm.load_framework_contract(fixture.root))
                failures = swarm._referee_review_failures(repo=fixture.root, task=task, run_manifest_path=fixture.manifest)
                result = quality_gates.gate_referee_release_evidence()
            self.assertIn("referee_mock_report_for_live_run:mock", failures)
            self.assertIn(f"{fixture.task_id}:referee_mock_report_for_live_run:mock", result.details["failures"])
            # The backend field is required even if the rest of the report is valid.
            report.pop("backend", None)
            self.assertTrue(quality_gates._schema_failures(report, REPO_ROOT / "contracts/schemas/referee_report_v2.json"))

    def test_documented_commands_select_science_backends_explicitly(self):
        makefile = (REPO_ROOT / "Makefile").read_text()
        tick_recipe = makefile.split("swarm-tick:\n", 1)[1].split("\n\n", 1)[0]
        self.assertIn("--allow-mock-science", tick_recipe)
        self.assertIn("--executor-backend mock", tick_recipe)
        readme = (REPO_ROOT / "README.md").read_text()
        for line in readme.splitlines():
            if "swarm.py tick --executor-backend codex" in line or "swarm.py supervise --executor-backend codex" in line:
                self.assertIn("--planner-backend claude", line)
                self.assertIn("--referee-backend claude", line)
        runbook = (REPO_ROOT / "docs/runbook_swarm_automation.md").read_text()
        for line in runbook.splitlines():
            if any("scripts/swarm.py " + cmd in line for cmd in ("tick", "loop", "tmux-start")):
                self.assertTrue("--allow-mock-science" in line or ("--planner-backend claude" in line and "--referee-backend claude" in line), line)
