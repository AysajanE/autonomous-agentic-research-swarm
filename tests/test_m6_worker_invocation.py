from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from runtime_test_utils import (REPO_ROOT, scaffold_runtime_repo, init_git_fixture_repo,
                               write_task, write_json, write_run_manifest, write_review_log,
                               load_swarm_module, load_quality_gates_module, chdir)

swarm = load_swarm_module()
quality = load_quality_gates_module()


REAL_CODEX_STDERR = """Reading additional input from stdin...
OpenAI Codex v<CLI_VERSION>
--------
workdir: <WORKDIR>
model: <MODEL>
provider: openai
approval: never
sandbox: workspace-write [workdir, /tmp, $TMPDIR]
reasoning effort: xhigh
reasoning summaries: none
session id: <SESSION>
--------
user
Reply with exactly the word ok. Do not run any command and do not read or edit any file.
hook: SessionStart
hook: SessionStart Completed
codex
ok
hook: Stop
hook: Stop Completed
tokens used
11,900
"""


class WorkerInvocationTests(unittest.TestCase):
    def setUp(self):
        self.fake_home = tempfile.TemporaryDirectory(prefix="m6-home-")
        self.addCleanup(self.fake_home.cleanup)
        self.home_patch = mock.patch.dict(os.environ, {"HOME": self.fake_home.name, "CODEX_HOME": "", "CLAUDE_CONFIG_DIR": ""})
        self.home_patch.start()
        self.addCleanup(self.home_patch.stop)

    def fixture(self, root, *, role="Worker", budgets=None):
        scaffold_runtime_repo(root)
        task = write_task(root, "active", "T987", state="active", role=role, schema="v2",
                          task_kind="ops", workstream="W9", budgets=budgets or {"max_wall_clock": "4h", "max_tokens": 100000, "max_cost_usd": 10},
                          outputs=["README.md"], gates=["python scripts/noop_gate.py"])
        write_json(root, ".orchestrator/mock_transcripts/T987.json", {
            "schema_version": swarm.MOCK_TRANSCRIPT_SCHEMA_VERSION,
            "actions": [{"set_task_state": "ready_for_review"}], "returncode": 0,
            "stdout": "sandbox: workspace-write\nuser\nfixture final\ntokens used\n1,234\n"})
        init_git_fixture_repo(root)
        return task

    def run_fixture(self, root, *, backend="mock", unattended=False, command=None, flags=()):
        args = swarm.build_parser().parse_args(["run-task", "--task-id", "T987", "--executor-backend", backend, *flags])
        args.unattended = unattended
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, {"SWARM_REPO_ROOT": str(root)}))
            stack.enter_context(mock.patch.object(swarm, "_REPO_ROOT_CACHE", None))
            stack.enter_context(mock.patch.object(swarm, "_git_push"))
            stack.enter_context(mock.patch.object(swarm, "_require_unattended_ack"))
            stack.enter_context(mock.patch.object(swarm, "_preflight_strict_sync_requirements"))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            if command:
                stack.enter_context(mock.patch.object(swarm, "_codex_exec_cmd", return_value=command))
            code = swarm.cmd_run_task(args)
        path = sorted((root / "reports/status/swarm_runs").glob("T987_*.json"))[-1]
        return code, json.loads(path.read_text())

    def test_explicit_network_off_and_no_codex_model_flags(self):
        with mock.patch.object(swarm, "_which_or_none", return_value="codex"):
            argv = swarm._codex_exec_cmd(prompt="task", model=None, sandbox="workspace-write",
                                         unattended=True, allow_network=False, workdir=Path("."))
        self.assertIn("sandbox_workspace_write.network_access=false", argv)
        self.assertNotIn("-m", argv)
        self.assertNotIn("--model", argv)
        self.assertNotIn("--effort", argv)

    def test_network_mismatch_blocks_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            stub = [sys.executable, "-c", "import sys;sys.stderr.write('--------\\nsandbox: workspace-write [.] (network access enabled)\\n--------\\n')"]
            code, manifest = self.run_fixture(root, backend="codex", command=stub)
            self.assertEqual(code, 1)
            self.assertIn("network_isolation_mismatch", manifest["result"]["blocked_reasons"])
            self.assertEqual(manifest["task"]["state_after"], "blocked")
            self.assertEqual(manifest["executor"]["effective_network"]["reported"],
                             "sandbox: workspace-write [.] (network access enabled)")

    def test_network_enforcement_requires_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(swarm._network_record("", False)[0]["enforcement"], "requested_only")
            self.assertEqual(swarm._network_record("--------\nsandbox: workspace-write\n--------\n", False)[0]["enforcement"], "executor_sandbox_reported")
            path = root / "evidence.json"
            path.write_text('{"enforced":false}')
            with self.assertRaisesRegex(ValueError, "confinement_evidence_not_enforced"):
                swarm._confinement_evidence(path, root)
            path.write_text('{"enforced":true}')
            evidence = swarm._confinement_evidence(path, root)
            record = swarm._network_record("", False, evidence)[0]
            self.assertEqual(record["enforcement"], "os_confined")
            self.assertEqual(record["confinement_evidence"]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_real_total_tail_and_costs(self):
        usage = swarm._parse_codex_usage("tokens used\n12,345\n")
        self.assertEqual(usage, {"source": "executor_reported", "total_tokens": 12345})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root, "T987_run.json", {"schema_version": swarm.SWARM_RUN_MANIFEST_SCHEMA_VERSION,
                       "usage": usage, "task": {"task_id": "T987"}, "executor": {}})
            costs = swarm._costs_payload(root)
            self.assertEqual(costs["total"]["total_tokens"], 12345)
            self.assertIn("12345", swarm._render_costs_text(costs))

    def test_token_budget_escalates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root, budgets={"max_tokens": 10})
            code, manifest = self.run_fixture(root, backend="codex", command=[sys.executable, "-c", "import sys;sys.stderr.write('--------\\nsandbox: workspace-write\\n--------\\ntokens used\\n11\\n')"])
            self.assertEqual(code, 1)
            self.assertIn("budget_breach", manifest["result"]["blocked_reasons"])
            events = (root / "reports/status/events/events.jsonl").read_text()
            self.assertIn('"escalation_class":"budget_breach"', events)

    def test_unattended_cost_budget_refused_before_executor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root, budgets={"max_cost_usd": 1})
            with mock.patch.object(swarm, "_execute_task") as executor:
                with self.assertRaisesRegex(SystemExit, "budget_unenforceable:max_cost_usd"):
                    self.run_fixture(root, backend="codex", unattended=True)
                executor.assert_not_called()

    def test_executor_closes_inherited_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = ("import sys;sys.path.insert(0," + repr(str(REPO_ROOT / "scripts")) + ");"
                      "import swarm;from pathlib import Path;"
                      "r=swarm._invoke_executor(command=[sys.executable,'-c','import sys;print(len(sys.stdin.read()))'],cwd=Path('.'),timeout_seconds=30);print(r.stdout)")
            proc = subprocess.Popen([sys.executable, "-c", source], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=tmp)
            try:
                proc.wait(timeout=30)
                self.assertEqual(proc.returncode, 0, proc.stderr.read())
                self.assertEqual(proc.stdout.read().strip(), "0")
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.communicate()

    def wait_condition(self, predicate, message, timeout=30):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() >= deadline:
                self.fail(message)
            # A condition wait, not a timing assertion.
            import threading
            threading.Event().wait(.05)

    def child_stub(self, pid_file, *, exit_code=None):
        return ("import os,subprocess,sys,time;from pathlib import Path;"
            "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(120)']);"
            f"p=Path({str(pid_file)!r});p.write_text(str(child.pid));p.rename({str(pid_file)!r}+'.ready');"
            "print('partial envelope',flush=True);"
            + (f"sys.exit({exit_code})" if exit_code is not None else "time.sleep(120)"))

    def assert_child_stopped(self, ready):
        pid = int(ready.read_text())
        def stopped():
            try:
                os.kill(pid, 0)
                return False
            except ProcessLookupError:
                return True
        self.wait_condition(stopped, f"descendant {pid} survived group cleanup")

    def test_timeout_kills_descendants_and_records_elapsed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            task = self.fixture(root)
            task.write_text(task.read_text().replace('task_id: "T987"', 'task_id: "T987"\nmax_worker_seconds: 10'))
            pid_file = Path(tmp) / "child.pid"
            ready = Path(str(pid_file) + ".ready")
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(self.run_fixture, root, backend="codex",
                    command=[sys.executable, "-c", self.child_stub(pid_file)])
                self.wait_condition(ready.exists, "executor never published its child's pid")
                code, manifest = future.result(timeout=45)
            self.assertEqual(code, 1)
            self.assertTrue(manifest["executor"]["timed_out"], manifest)
            self.assertGreaterEqual(manifest["executor"]["elapsed_seconds"], 10)
            self.assert_child_stopped(ready)

    def test_default_and_attended_unlimited_timeout(self):
        args = argparse.Namespace()
        self.assertEqual(swarm._worker_timeout(args, {}), 14400)
        self.assertEqual(swarm._worker_timeout(args, {"max_worker_seconds": 21}), 21)
        args.no_worker_timeout = True
        self.assertIsNone(swarm._worker_timeout(args, {}))
        args.unattended = True
        with self.assertRaisesRegex(ValueError, "worker_time_limit_required"):
            swarm._worker_timeout(args, {})

    def test_gate_interpreter_record_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            ok, records = swarm._run_gates(root, ["python3 scripts/noop_gate.py"])
            self.assertTrue(ok, records)
            self.assertTrue(Path(records[0]["interpreter"]["path"]).is_absolute())
            self.assertTrue(records[0]["interpreter"]["version"].startswith("Python 3.11."))
            (root / "Makefile").write_text("PYTHON ?= python3.10\n")
            ok, records = swarm._run_gates(root, ["python scripts/noop_gate.py"])
            self.assertFalse(ok)
            self.assertIn("interpreter_mismatch", records[0]["constraint_violation"])

    def test_fake_home_credentials_never_opened(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".codex").mkdir()
            credential = root / ".codex/auth.json"
            credential.write_text("do not read")
            credential.chmod(0)
            config = root / ".codex/config.toml"
            config.write_text("# harmless fixture")
            with mock.patch.dict(os.environ, {"HOME": str(root)}):
                record = swarm._host_configuration("codex")
            self.assertNotIn("auth.json", json.dumps(record))
            item = next(item for item in record["files"] if item["path"].endswith("config.toml") and item["exists"])
            self.assertEqual(item["sha256"], hashlib.sha256(config.read_bytes()).hexdigest())
            credential.chmod(0o600)

    def test_mock_roles_have_host_configuration_and_no_committed_host_paths(self):
        for role in ("Worker", "Operator"):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "repo"
                self.fixture(root, role=role)
                raw_output = f"sandbox: workspace-write\nuser\nfinal {root} {Path.home()}\n"
                with mock.patch.object(swarm, "_run_mock_transcript", return_value=(0, raw_output, None, "fixture")):
                    code, manifest = self.run_fixture(root)
                self.assertEqual(code, 0, manifest["result"])
                self.assertEqual(manifest["executor"]["host_configuration"]["mode"], "user_level_loaded")
                record = manifest["transcript"]
                raw = (root / record["store_path"]).read_bytes()
                self.assertEqual(record["sha256"], hashlib.sha256(raw).hexdigest())
                self.assertEqual(record["size_bytes"], len(raw))
                self.assertLessEqual(len(record["excerpt"].encode()), 16384)
                self.assertEqual(swarm._read_run_transcript(root, manifest)[1], "run_store")
                (root / record["store_path"]).unlink()
                self.assertEqual(swarm._read_run_transcript(root, manifest)[1], "excerpt_only")
                tracked = subprocess.check_output(["git", "ls-files"], cwd=root, text=True).splitlines()
                self.assertNotIn(record["store_path"], tracked)
                for rel in tracked:
                    self.assertNotIn(str(root).encode(), (root / rel).read_bytes())

    def test_mock_planner_and_referee_calls_have_host_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            write_json(root, ".orchestrator/mock_planner/triage_T987.json", {
                "schema_version": swarm.MOCK_PLANNER_SCHEMA_VERSION, "proposals": [], "returncode": 0})
            write_json(root, ".orchestrator/mock_referee/T987.json", {
                "schema_version": swarm.MOCK_REFEREE_SCHEMA_VERSION, "referee_family": "mock", "returncode": 0})
            planner = swarm._invoke_planner(mode="triage", context={"trigger_id": "T987"}, repo=root,
                                            args=argparse.Namespace(planner_backend="mock"))
            referee = swarm._invoke_referee(context={}, repo=root, task_id="T987", backend="mock",
                                            referee_family="mock", timeout_seconds=1)
            for outcome in (planner, referee):
                self.assertIsInstance(outcome.host_configuration, dict)
                self.assertEqual(outcome.host_configuration["mode"], "user_level_loaded")

    def test_claude_argv_roles_and_unattended_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            for role in ("Worker", "Operator"):
                argv = swarm._claude_executor_argv(root, role)
                self.assertIn("--print", argv)
                self.assertEqual(argv[argv.index("--mcp-config") + 1], '{"mcpServers":{}}')
                self.assertEqual(argv[argv.index("--permission-mode") + 1], "bypassPermissions")
                self.assertEqual(argv[argv.index("--tools") + 1], "Read,Glob,Grep,Edit,Write,Bash")
                self.assertIn(argv[argv.index("--model") + 1], json.loads((root / "contracts/framework.json").read_text())["model_families"]["claude"])
            with self.assertRaisesRegex(SystemExit, "network_isolation_unverified:requested_only"):
                self.run_fixture(root, backend="claude", unattended=True)

    def test_installed_claude_accepts_each_role_argv_without_model_call(self):
        if not shutil.which("claude"):
            print("SKIP: claude not installed; argv contract only")
            self.skipTest("claude not installed; no model call")
        for role in ("Worker", "Operator"):
            cp = subprocess.run([*swarm._claude_executor_argv(REPO_ROOT, role), "--help"],
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
            self.assertEqual(cp.returncode, 0, cp.stderr)
            self.assertIn("--strict-mcp-config", cp.stdout)

    def test_claude_envelope_captures_usage_cost_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            task = swarm.load_tasks(swarm.load_framework_contract(root))["T987"]
            envelope = {"result": "visible final", "model": "resolved-model", "total_cost_usd": .12,
                        "usage": {"input_tokens": 10, "cache_read_input_tokens": 4, "output_tokens": 3}}
            with mock.patch.object(swarm, "_invoke_executor", return_value=subprocess.CompletedProcess([], 0, json.dumps(envelope))):
                result = swarm._execute_task(backend="claude", task=task, prompt="assignment", args=argparse.Namespace(), repo=root, timeout_seconds=1)
            self.assertEqual(result.usage["source"], "executor_reported")
            self.assertEqual(result.usage["total_tokens"], 17)
            self.assertEqual(result.usage["cost_usd"], .12)
            self.assertEqual(result.model, "resolved-model")
            self.assertIsNone(result.reasoning_effort)
            self.assertIn("visible final", result.stdout)

    def test_run_record_gate_rejects_committed_host_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            write_json(root, "reports/status/swarm_runs/leak.json", {"path": str(root)})
            subprocess.run(["git", "add", "reports/status/swarm_runs/leak.json"], cwd=root, check=True)
            with chdir(root):
                result = quality.gate_run_record_host_paths()
            self.assertFalse(result.ok)
            self.assertIn("host_path_in_run_record", str(result.details))

    def test_claude_cost_budget_uses_envelope_even_with_stderr(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root, budgets={"max_cost_usd": .01, "max_tokens": 1000, "max_wall_clock": "4h"})
            envelope = {"result": "visible final", "total_cost_usd": .12,
                        "usage": {"input_tokens": 10, "output_tokens": 3}}
            with mock.patch.object(swarm, "_invoke_executor", return_value=subprocess.CompletedProcess([], 0, json.dumps(envelope), "diagnostic warning")) as invoke:
                code, manifest = self.run_fixture(root, backend="claude")
            self.assertEqual(code, 1)
            self.assertIn("budget_breach", manifest["result"]["blocked_reasons"])
            self.assertEqual(manifest["usage"]["cost_usd"], .12)
            self.assertIsNone(manifest["executor"]["model"])
            self.assertEqual(manifest["executor"]["author_vendor"], "claude")
            self.assertFalse(invoke.call_args.kwargs["merge_stderr"])
            self.assertIn("visible final", manifest["transcript"]["excerpt"])
            self.assertIn("diagnostic warning", manifest["executor"]["stderr_tail"])
            self.assertEqual((root / manifest["transcript"]["store_path"]).read_bytes(), json.dumps(envelope).encode())

    def test_raw_store_refuses_symlink_and_preserves_old_transcript(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            outside = Path(tmp) / "outside"
            outside.mkdir()
            (root / ".swarm").symlink_to(outside, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "transcript_store_symlink"):
                swarm._write_executor_log(repo=root, run_id="attempt", output="raw")
            self.assertEqual(list(outside.iterdir()), [])
            (root / ".swarm").unlink()
            rel, _ = swarm._write_executor_log(repo=root, run_id="attempt", output="first")
            with self.assertRaises(FileExistsError):
                swarm._write_executor_log(repo=root, run_id="attempt", output="second")
            self.assertEqual((root / rel).read_text(), "first")

    def test_legacy_host_path_list_is_exact_and_hash_pinned(self):
        for mutation, reason in (("none", None), ("new_record", "host_path_in_run_record"),
                ("record_changed", "legacy_record_changed"), ("pin_changed", "legacy_pin_mismatch"),
                ("record_missing", "legacy_record_missing"), ("pin_missing", "legacy_pin_missing"),
                ("list_missing", "legacy_missing")):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "repo"
                self.fixture(root)
                rel = "reports/status/swarm_runs/old.json"
                record = write_json(root, rel, {"path": "/home/historical/checkout"})
                legacy = write_json(root, "contracts/run_record_host_path_legacy.json", {
                    "schema_version": "research_swarm.run_record_host_path_legacy.v1",
                    "reason": "Public historical fixture; may only shrink.",
                    "records": [{"path": rel, "sha256": hashlib.sha256(record.read_bytes()).hexdigest()}]})
                pack_path = root / "contracts/pack.json"
                pack = json.loads(pack_path.read_text())
                pack.setdefault("integrity", {})["run_record_host_path_legacy_sha256"] = hashlib.sha256(legacy.read_bytes()).hexdigest()
                if mutation == "new_record":
                    write_json(root, "reports/status/swarm_runs/new.json", {"path": "/home/new/leak"})
                elif mutation == "record_changed":
                    record.write_text('{"now":"redacted but changed"}')
                elif mutation == "pin_changed":
                    legacy.write_text(legacy.read_text() + " ")
                elif mutation == "record_missing":
                    record.unlink()
                elif mutation == "pin_missing":
                    del pack["integrity"]["run_record_host_path_legacy_sha256"]
                elif mutation == "list_missing":
                    legacy.unlink()
                pack_path.write_text(json.dumps(pack))
                subprocess.run(["git", "add", "reports/status/swarm_runs"], cwd=root, check=True)
                with chdir(root):
                    result = quality.gate_run_record_host_paths()
                self.assertEqual(result.ok, reason is None, result.details)
                if reason:
                    self.assertIn(reason, str(result.details))

    def test_new_project_has_no_legacy_host_path_list_or_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            subprocess.run(["python3.11", str(REPO_ROOT / "scripts/swarm_init.py"), "--mode", "empirical",
                            "--output", str(root)], check=True, capture_output=True)
            self.assertFalse((root / "contracts/run_record_host_path_legacy.json").exists())
            pack = json.loads((root / "contracts/pack.json").read_text())
            self.assertEqual(pack["kernel_requires"], ">=3.0.0,<4.0.0")
            self.assertNotIn("run_record_host_path_legacy_sha256", pack.get("integrity", {}))
            init_git_fixture_repo(root)
            with chdir(root):
                result = quality.gate_run_record_host_paths()
            self.assertTrue(result.ok, result.details)

    def test_all_live_roles_use_the_single_runner_entry_point(self):
        import swarm as live
        import swarm_events
        import integrity_audit
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            (root / "contracts/framework.json").write_bytes((REPO_ROOT / "contracts/framework.json").read_bytes())
            (root / "contracts/program_templates").mkdir(exist_ok=True)
            (root / "contracts/program_templates/empirical.yaml").write_bytes(
                (REPO_ROOT / "contracts/program_templates/empirical.yaml").read_bytes())
            task = live.load_tasks(live.load_framework_contract(root))["T987"]
            result = "```json\n" + json.dumps({"proposals": [], "referee_family": "claude", "audit_family": "claude"}) + "\n```"
            envelope = json.dumps({"result": result, "model": "fixture-model", "total_cost_usd": 0,
                                   "usage": {"input_tokens": 2, "output_tokens": 3}})
            swarm_events._CLI_VERSIONS.clear()
            def runner(**kwargs):
                argv = kwargs["command"]
                output = "fixture CLI" if argv[-1] == "--version" else envelope
                return subprocess.CompletedProcess(argv, 0, output, "")
            with mock.patch.object(live, "_invoke_executor", side_effect=runner) as entry, \
                    mock.patch.object(live, "_which_or_none", return_value="fixture-cli"):
                for role in ("Worker", "Operator"):
                    live._execute_task(backend="claude", task=dataclasses.replace(task, role=role),
                        prompt="fixture", args=argparse.Namespace(), repo=root, timeout_seconds=1)
                live._execute_task(backend="codex", task=task, prompt="fixture",
                    args=argparse.Namespace(_executor_command=["fixture-codex"]), repo=root, timeout_seconds=1)
                planner = live._invoke_planner(mode="triage", context={"trigger_id": "fixture"}, repo=root,
                    args=argparse.Namespace(planner_backend="claude"))
                referee = live._invoke_referee(context={}, repo=root, task_id="T987", backend="claude",
                    referee_family="claude", timeout_seconds=1)
                auditor = integrity_audit._load_transcript(scratch=root, backend="claude", mock_path=None,
                    context={}, timeout=1)
            model_calls = [call for call in entry.call_args_list if call.kwargs["command"][-1] != "--version"]
            self.assertEqual(len(model_calls), 6)
            for outcome in (planner, referee):
                self.assertEqual(outcome.returncode, 0, outcome.stdout)
            for record in (planner.transcript, referee.transcript, auditor["transcript"]):
                raw = (root / record["store_path"]).read_bytes()
                self.assertEqual(raw, envelope.encode())
                self.assertEqual(record["sha256"], hashlib.sha256(raw).hexdigest())
                self.assertEqual(record["size_bytes"], len(raw))

    def test_hung_auditor_kills_group_and_journals_timeout(self):
        import integrity_audit
        import swarm_events
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            pid_file = Path(tmp) / "child.pid"
            ready = Path(str(pid_file) + ".ready")
            script = Path(tmp) / "auditor.py"
            script.write_text(self.child_stub(pid_file))
            argv = [sys.executable, str(script), "--model", "opus"]
            swarm_events._CLI_VERSIONS[sys.executable] = "fixture CLI"
            limit = 10
            with mock.patch.object(integrity_audit, "claude_audit_argv", return_value=argv):
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(integrity_audit._load_transcript, scratch=root, backend="claude",
                        mock_path=None, context={}, timeout=limit)
                    self.wait_condition(ready.exists, "auditor never published its child's pid")
                    with self.assertRaises(subprocess.TimeoutExpired):
                        future.result(timeout=45)
            event = next(item for item in swarm_events.read_events(root)[0] if item["event"] == "integrity_audit_invocation")
            self.assertTrue(event["timed_out"])
            self.assertEqual(event["returncode"], -9)
            self.assertGreaterEqual(event["elapsed_seconds"], limit)
            self.assertEqual(event["host_configuration"]["mode"], "user_level_loaded")
            raw = (root / event["transcript"]["store_path"]).read_bytes()
            self.assertEqual(raw, b"partial envelope\n")
            self.assertEqual(event["transcript"]["sha256"], hashlib.sha256(raw).hexdigest())
            self.assert_child_stopped(ready)

    def test_shared_runner_kills_group_on_nonzero_exit_and_preserves_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "child.pid"
            ready = Path(str(pid_file) + ".ready")
            parent = self.child_stub(pid_file, exit_code=7).replace(
                "print('partial envelope',flush=True);", "sys.stdout.buffer.write(b'{}\\r\\n');sys.stderr.write('diagnostic');")
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(swarm._invoke_executor, command=[sys.executable, "-c", parent],
                    cwd=Path(tmp), timeout_seconds=30, merge_stderr=False)
                self.wait_condition(ready.exists, "failed executor never published its child's pid")
                result = future.result(timeout=45)
            self.assertEqual(result.returncode, 7)
            self.assertEqual(result.raw_stdout, b"{}\r\n")
            self.assertEqual(result.stderr, "diagnostic")
            self.assert_child_stopped(ready)

    def test_standalone_mock_auditor_records_host_and_transcript(self):
        from test_m3b_batch2 import IntegrityAuditTest, integrity_audit
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            args = IntegrityAuditTest()._audit_fixture(root)
            raw = args.mock_transcript.read_bytes()
            report = integrity_audit.run_audit(args)
            self.assertEqual(report["status"], "pass", report["failures"])
            self.assertEqual(report["host_configuration"]["mode"], "user_level_loaded")
            self.assertEqual((root / report["transcript"]["store_path"]).read_bytes(), raw)
            self.assertEqual(report["transcript"]["sha256"], hashlib.sha256(raw).hexdigest())

    def test_round1_usage_is_tool_trailer_only(self):
        stderr = "--------\nmodel: configured\nreasoning effort: high\nsandbox: workspace-write\n--------\nexec\necho tokens used\ntokens used\n2\nhook: Stop Completed\ntokens used\n67,094\n"
        cp = subprocess.CompletedProcess([], 0, "Total: 12\nOutput: 3\nsandbox: danger-full-access", stderr)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root, budgets={"max_tokens": 100000})
            with (mock.patch.object(swarm, "_which_or_none", return_value="codex"),
                  mock.patch.object(swarm, "_invoke_executor", return_value=cp)):
                _, manifest = self.run_fixture(root, backend="codex")
            self.assertEqual(manifest["usage"]["total_tokens"], 67094)
            self.assertNotIn("output_tokens", manifest["usage"])
        for text in ("tokens used\n20\nactivity after trailer", "Total: 12", "Input: 10\nOutput: 2", "tokens used\n1_234"):
            with self.subTest(text=text):
                self.assertIsNone(swarm._parse_codex_usage(text))

    def test_round1_unavailable_usage_cannot_satisfy_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root, budgets={"max_tokens": 100})
            cp = subprocess.CompletedProcess([], 0, "Total: 1", "--------\nsandbox: workspace-write\n--------\ntokens used\n2\nlate output")
            with (mock.patch.object(swarm, "_which_or_none", return_value="codex"),
                  mock.patch.object(swarm, "_invoke_executor", return_value=cp)):
                code, manifest = self.run_fixture(root, backend="codex", unattended=True)
            self.assertEqual(code, 1)
            self.assertEqual(manifest["usage"]["source"], "unavailable")
            self.assertIn("budget_unenforceable:max_tokens", manifest["result"]["blocked_reasons"])

    def test_round1_timeout_retains_both_streams_and_banner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            stderr = b"--------\nmodel: reported-alias\nreasoning effort: high\nsandbox: workspace-write (network access enabled)\n--------\npartial command\n"
            with (mock.patch.object(swarm, "_which_or_none", return_value="codex"),
                  mock.patch.object(swarm, "_invoke_executor", side_effect=subprocess.TimeoutExpired([], 30, output=b"final partial", stderr=stderr))):
                _, manifest = self.run_fixture(root, backend="codex")
            self.assertTrue(manifest["executor"]["timed_out"])
            self.assertEqual(manifest["executor"]["model"], "reported-alias")
            self.assertEqual(manifest["executor"]["reasoning_effort"], "high")
            self.assertIn("network_isolation_mismatch", manifest["result"]["blocked_reasons"])
            raw = (root / manifest["transcript"]["store_path"]).read_bytes()
            self.assertEqual(raw, stderr + b"\nfinal partial")
            self.assertEqual(manifest["transcript"]["sha256"], hashlib.sha256(raw).hexdigest())

    def test_round1_redaction_preserves_identifiers_urls_and_root_home(self):
        values = ["site/home/index.html", "data/Users/table.csv", "https://example.org/home/page"]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"HOME": "/"}):
            root = Path(tmp) / "repo"
            self.fixture(root)
            self.assertEqual(swarm._redact_host_paths(values, root), values)
            self.assertEqual(swarm._redact_host_paths({"ownership": {"changed_paths": values}}, root)["ownership"]["changed_paths"], values)
            _, manifest = self.run_fixture(root)
            self.assertEqual(manifest["ownership"]["changed_paths"], [".orchestrator/active/T987_task.md"])
            self.assertEqual(manifest["task"]["task_path"], ".orchestrator/active/T987_task.md")

    def test_round1_gate_is_structural_and_scans_relocated_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            framework = json.loads((root / "contracts/framework.json").read_text())
            framework["review_bundle"]["run_manifest_dir"] = "archive/runs"
            write_json(root, "contracts/framework.json", framework)
            for value, expected in (("/srv/x/checkout/record", False), ("/data/table", False), ("`/srv/x/checkout`", False), ("[/root/secret]", False),
                                    ("/root/secret", False), ("https://example.org/home/page", True),
                                    ("/Library/Application Support/ClaudeCode/CLAUDE.md", True)):
                write_json(root, "archive/runs/record.json", {"diagnostic": value})
                subprocess.run(["git", "add", "archive/runs/record.json"], cwd=root, check=True)
                with chdir(root), mock.patch.object(Path, "home", side_effect=AssertionError("host-dependent gate")):
                    result = quality.gate_run_record_host_paths()
                self.assertEqual(result.ok, expected, (value, result.details))

    def test_round1_event_boundary_redacts_worktree_diagnostics(self):
        import swarm_events
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            for event in ("orphaned_candidate", "worktree_dirty"):
                swarm._record_swarm_event(root, {"event": event, "task_id": "T987", "worktree": str(Path(tmp) / "other-worktree")})
            journal = root / "reports/status/events/events.jsonl"
            self.assertNotIn(str(root), journal.read_text())
            self.assertNotIn(str(Path(tmp)), journal.read_text())
            self.assertIn("<WORKTREE>", journal.read_text())
            subprocess.run(["git", "add", str(journal)], cwd=root, check=True)
            with chdir(root):
                self.assertTrue(quality.gate_run_record_host_paths().ok)

    def test_round1_interactive_attach_inherits_terminal_only_explicitly(self):
        with mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run:
            swarm._run(["fixture"])
            self.assertEqual(run.call_args.kwargs["stdin"], subprocess.DEVNULL)
            swarm._run(["fixture"], inherit_terminal=True)
            self.assertIsNone(run.call_args.kwargs["stdin"])
        with mock.patch.object(swarm, "_which_or_none", return_value="tmux"), mock.patch.object(swarm, "_run") as run:
            swarm._tmux("attach", "-t", "fixture", inherit_terminal=True)
            self.assertTrue(run.call_args.kwargs["inherit_terminal"])

    def test_round1_referee_reads_bounded_committed_excerpt_and_redacts_hash(self):
        import test_m3b_referee as referees
        with tempfile.TemporaryDirectory() as tmp:
            fixture = referees.RefereeFixture(Path(tmp) / "repo")
            root = fixture.root
            fixture.write_mock(family="mock")
            manifest = json.loads(fixture.manifest.read_text())
            sample = "9" * 64
            manifest["transcript"] = swarm._transcript_record(root, "large", "RAW_ONLY_" + "x" * 1024 * 1024 + "\n" + sample)
            fixture.manifest.write_text(json.dumps(manifest))
            prompts = []
            original = swarm._invoke_referee
            def capture(**kwargs):
                prompts.append(swarm._render_referee_prompt(root, kwargs["context"], "mock"))
                return original(**kwargs)
            with referees._fixture_root(root), contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(swarm, "_kernel_sampled_artifacts", return_value=[{"path": "README.md", "sha256": sample, "challenge_line": 1}]), \
                    mock.patch.object(swarm, "_invoke_referee", side_effect=capture):
                swarm.cmd_referee_task(referees._args(fixture.task_id, "mock"))
            self.assertTrue(prompts)
            self.assertLess(len(prompts[0].encode()), 100000)
            self.assertNotIn(sample, prompts[0])
            self.assertNotIn("RAW_ONLY_", prompts[0])

    def test_round1_manual_run_has_no_vendor_or_host_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            _, manifest = self.run_fixture(root, backend="codex", flags=["--skip-executor"])
            self.assertIsNone(manifest["executor"]["author_vendor"])
            self.assertIsNone(manifest["executor"]["timeout_seconds"])
            self.assertEqual(manifest["executor"]["host_configuration"], {"mode": "not_applicable", "backend": "manual", "files": []})
            for vendor in ("codex", "claude"):
                self.assertIsNone(swarm._referee_family(manifest["executor"]["author_vendor"]))
                self.assertIsNone(swarm._referee_family(manifest["executor"]["tool"]))

        import test_m3b_referee as referees
        for vendor in ("codex", "claude"):
            with self.subTest(vendor=vendor), tempfile.TemporaryDirectory() as tmp:
                fixture = referees.RefereeFixture(Path(tmp) / "repo")
                manifest = json.loads(fixture.manifest.read_text())
                manifest["executor"].update(tool="manual", author_vendor=None)
                fixture.manifest.write_text(json.dumps(manifest))
                with referees._fixture_root(fixture.root), self.assertRaisesRegex(SystemExit, "referee_authoring_family_unknown"):
                    swarm.cmd_referee_task(referees._args(fixture.task_id, vendor))

    def test_round1_host_configuration_symlinks_never_open_unlisted_targets(self):
        home = Path(self.fake_home.name)
        directory = home / ".codex"
        directory.mkdir()
        credential = home / "credential-token"
        credential.write_text("never open")
        credential.chmod(0)
        (directory / "AGENTS.md").symlink_to(credential)
        (directory / "config.toml").write_text("allowed")
        (directory / "AGENTS.override.md").symlink_to(directory / "config.toml")
        original = Path.read_bytes
        def read(path):
            if path == credential:
                self.fail("credential target was opened")
            return original(path)
        with mock.patch.object(Path, "read_bytes", read):
            record = swarm._host_configuration("codex")
        item = next(x for x in record["files"] if x["path"] == "~/.codex/AGENTS.md")
        self.assertEqual({key: item[key] for key in ("exists", "symlink", "sha256", "reason")},
                         {"exists": True, "symlink": True, "sha256": None, "reason": "symlink_target_not_allowlisted"})
        allowed = next(x for x in record["files"] if x["path"] == "~/.codex/AGENTS.override.md")
        self.assertEqual(allowed["sha256"], hashlib.sha256(b"allowed").hexdigest())
        shutil.rmtree(directory)
        outside = home / "credential-directory"
        outside.mkdir()
        (outside / "AGENTS.md").symlink_to(credential)
        directory.symlink_to(outside, target_is_directory=True)
        with mock.patch.object(Path, "read_bytes", read):
            record = swarm._host_configuration("codex")
        item = next(x for x in record["files"] if x["path"] == "~/.codex/AGENTS.md")
        self.assertEqual(item["reason"], "symlink_target_not_allowlisted")
        self.assertNotIn(str(outside), json.dumps(record))
        with mock.patch.object(Path, "resolve", side_effect=RuntimeError("symlink loop")):
            record = swarm._host_configuration("codex")
        self.assertTrue(record["files"])
        self.assertTrue(all(item["sha256"] is None for item in record["files"]))

    def test_round1_task_frontmatter_cannot_select_mock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            task = self.fixture(root)
            task.write_text(task.read_text().replace('task_id: "T987"', 'task_id: "T987"\nexecutor_backend: mock'))
            with mock.patch.object(swarm, "_execute_task", return_value=swarm.ExecutorOutcome(0, "fixture", 0, None, None)) as execute:
                with self.assertRaisesRegex(SystemExit, "task_executor_backend_unsupported:mock"):
                    self.run_fixture(root, backend="codex")
                execute.assert_not_called()

    def test_round1_sandbox_requires_stderr_startup_banner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            cp = subprocess.CompletedProcess([], 0, "sandbox: workspace-write", "activity\nsandbox: workspace-write\ntokens used\n2")
            with mock.patch.object(swarm, "_invoke_executor", return_value=cp):
                _, manifest = self.run_fixture(root, backend="codex")
            self.assertEqual(manifest["executor"]["effective_network"]["enforcement"], "requested_only")
            self.assertIsNone(manifest["executor"]["effective_network"]["reported"])

    def test_round2_real_stderr_records_banner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root, budgets={"max_tokens": 100000})
            cp = subprocess.CompletedProcess([], 0, "ok\n", REAL_CODEX_STDERR)
            with mock.patch.object(swarm, "_invoke_executor", return_value=cp):
                code, manifest = self.run_fixture(root, backend="codex", unattended=True,
                                                  command=["fixture-codex"])
            self.assertEqual(manifest["executor"]["model"], "<MODEL>")
            self.assertEqual(manifest["executor"]["reasoning_effort"], "xhigh")
            network = manifest["executor"]["effective_network"]
            self.assertFalse(network["declared_allow_network"])
            self.assertEqual(network["reported"], "sandbox: workspace-write [workdir, /tmp, $TMPDIR]")
            self.assertEqual(network["enforcement"], "executor_sandbox_reported")
            self.assertEqual(code, 0, manifest["result"])

    def test_round2_real_stderr_network_mismatch_blocks_task(self):
        stderr = REAL_CODEX_STDERR.replace(
            "sandbox: workspace-write [workdir, /tmp, $TMPDIR]",
            "sandbox: workspace-write [workdir, /tmp, $TMPDIR] (network access enabled)")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root, budgets={"max_tokens": 100000})
            cp = subprocess.CompletedProcess([], 0, "ok\n", stderr)
            with mock.patch.object(swarm, "_invoke_executor", return_value=cp):
                code, manifest = self.run_fixture(root, backend="codex", command=["fixture-codex"])
            self.assertEqual(code, 1)
            self.assertIn("network_isolation_mismatch", manifest["result"]["blocked_reasons"])
            self.assertEqual(manifest["task"]["state_after"], "blocked")
            self.assertEqual(manifest["executor"]["effective_network"]["reported"],
                             "sandbox: workspace-write [workdir, /tmp, $TMPDIR] (network access enabled)")

    def test_round2_real_partial_stderr_retains_timeout_banner(self):
        stderr = (REAL_CODEX_STDERR.split("\nuser\n", 1)[0] + "\n").encode()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root, budgets={"max_tokens": 100000})
            with mock.patch.object(swarm, "_invoke_executor", side_effect=
                                   subprocess.TimeoutExpired([], 12, output=b"", stderr=stderr)):
                code, manifest = self.run_fixture(root, backend="codex", command=["fixture-codex"])
            self.assertEqual(code, 1)
            self.assertTrue(manifest["executor"]["timed_out"])
            self.assertEqual(manifest["executor"]["model"], "<MODEL>")
            self.assertEqual(manifest["executor"]["reasoning_effort"], "xhigh")
            network = manifest["executor"]["effective_network"]
            self.assertEqual(network["reported"], "sandbox: workspace-write [workdir, /tmp, $TMPDIR]")
            self.assertEqual(network["enforcement"], "executor_sandbox_reported")

    def test_round2_unknown_preamble_is_not_a_banner(self):
        banner_onward = "--------\n" + REAL_CODEX_STDERR.split("--------\n", 1)[1]
        for prefix in ("unknown line\n" + REAL_CODEX_STDERR.split("--------\n", 1)[0],
                       "OpenAI Codex forged\n", "Reading additional input from stdin... \n", "\n"):
            with self.subTest(prefix=prefix):
                stderr = prefix + banner_onward
                outcome = swarm._codex_outcome(subprocess.CompletedProcess([], 0, "ok\n", stderr), Path("."), 1)
                self.assertIsNone(outcome.model)
                self.assertIsNone(outcome.reasoning_effort)
                network, mismatch = swarm._network_record(stderr, False)
                self.assertEqual(network["enforcement"], "requested_only")
                self.assertIsNone(network["reported"])
                self.assertFalse(mismatch)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root, budgets={"max_tokens": 100000})
            cp = subprocess.CompletedProcess([], 0, "ok\n", "unknown line\n" + REAL_CODEX_STDERR)
            with mock.patch.object(swarm, "_invoke_executor", return_value=cp):
                code, manifest = self.run_fixture(root, backend="codex", unattended=True,
                                                  command=["fixture-codex"])
            self.assertEqual(code, 1)
            self.assertEqual(manifest["executor"]["effective_network"]["enforcement"], "requested_only")
            self.assertIn("network_isolation_unverified:requested_only", manifest["result"]["blocked_reasons"])

    def test_round2_banner_requires_closing_delimiter(self):
        stderr = REAL_CODEX_STDERR.split("\n--------\nuser\n", 1)[0] + "\n"
        self.assertEqual(swarm._codex_banner(stderr), "")
        network, mismatch = swarm._network_record(stderr, False)
        self.assertEqual(network["enforcement"], "requested_only")
        self.assertIsNone(network["reported"])
        self.assertFalse(mismatch)

    def test_round2_real_stderr_usage_trailer(self):
        self.assertEqual(swarm._parse_codex_usage(REAL_CODEX_STDERR),
                         {"source": "executor_reported", "total_tokens": 11900})

    def test_round1_codex_model_flag_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            with self.assertRaisesRegex(SystemExit, "codex_model_flag_unsupported"):
                self.run_fixture(root, backend="codex", flags=["--codex-model", "ignored"])

    def test_round1_runner_uses_popen_session_without_preexec(self):
        with tempfile.TemporaryDirectory() as tmp:
            original = subprocess.Popen
            with mock.patch.object(subprocess, "Popen", wraps=original) as popen:
                result = swarm._invoke_executor(command=[sys.executable, "-c", "print('ok')"], cwd=Path(tmp), timeout_seconds=30)
            self.assertEqual(result.returncode, 0)
            self.assertTrue(popen.call_args.kwargs["start_new_session"])
            self.assertNotIn("preexec_fn", popen.call_args.kwargs)

    def test_round1_auditor_redacts_scratch_report_and_excerpt(self):
        from test_m3b_batch2 import IntegrityAuditTest, integrity_audit
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            args = IntegrityAuditTest()._audit_fixture(root)
            raw = json.loads(args.mock_transcript.read_text())
            original = integrity_audit._make_scratch
            scratch_paths = []
            def make(repo, scratch, **kwargs):
                scratch_paths.append(str(scratch))
                raw["diagnostic"] = str(scratch)
                args.mock_transcript.write_text(json.dumps(raw))
                return original(repo, scratch, **kwargs)
            with mock.patch.object(integrity_audit, "_make_scratch", side_effect=make):
                report = integrity_audit.run_audit(args)
            self.assertTrue(scratch_paths)
            self.assertNotIn(scratch_paths[0], json.dumps(report))

    def test_round3_real_codex_records_pass_gate_and_prompt_is_hashed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root, budgets={"max_tokens": 100000})
            # Render the actual repository template, not the fixture's short prompt.
            template = REPO_ROOT / "docs/prompts/worker.md"
            shutil.copyfile(template, root / "docs/prompts/worker.md")
            framework = json.loads((root / "contracts/framework.json").read_text())
            framework["prompt_templates"]["worker"] = "docs/prompts/worker.md"
            write_json(root, "contracts/framework.json", framework)
            commands = []
            def invoke(**kwargs):
                commands.append(kwargs["command"])
                return subprocess.CompletedProcess(kwargs["command"], 0, "ok\n", REAL_CODEX_STDERR)
            with mock.patch.object(swarm, "_which_or_none", return_value="/usr/bin/codex"), \
                    mock.patch.object(swarm, "_invoke_executor", side_effect=invoke):
                code, manifest = self.run_fixture(root, backend="codex")
            self.assertEqual(code, 0, manifest["result"])
            self.assertIn("## Notes / Decisions", commands[0][-1])
            record_path = next((root / "reports/status/swarm_runs").glob("T987_*.json"))
            journal = root / "reports/status/events/events.jsonl"
            # A journal payload containing all the same diagnostics follows the writer too.
            swarm._record_swarm_event(root, {"event": "round3_record", "manifest": manifest})
            subprocess.run(["git", "add", str(record_path), str(journal)], cwd=root, check=True)
            with chdir(root):
                result = quality.gate_run_record_host_paths()
            self.assertTrue(result.ok, result.details)
            expected = [*commands[0][:-1], "<prompt sha256=" + hashlib.sha256(commands[0][-1].encode()).hexdigest() + ">"]
            self.assertEqual(manifest["commands"]["executor"], swarm._redact_host_paths(expected, root))
            manifest["executor"]["error"] = "hand inserted /srv/outside/evidence.json"
            record_path.write_text(json.dumps(manifest))
            with chdir(root):
                self.assertFalse(quality.gate_run_record_host_paths().ok)

    def test_relative_identifiers_with_dash_letter_components_survive_the_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            record = {"ownership": {"changed_paths": ["analysis/model-a/results.json", "data/plan-b/x.csv"]},
                      "artifact_sha256": {"analysis/model-a/results.json": "0" * 64},
                      "argv": ["gcc", "-L/srv/outside/lib", "-I/srv/outside/include"]}
            redacted = swarm._redact_host_paths(record, root)
            self.assertEqual(redacted["ownership"], record["ownership"])
            self.assertEqual(redacted["artifact_sha256"], record["artifact_sha256"])
            self.assertEqual(redacted["argv"], ["gcc", "-L<HOST_PATH>", "-I<HOST_PATH>"])

    def test_round3_path_forms_share_gate_and_writer_policy(self):
        harmless = ("a / b", "</div>", "> /dev/null", "/tmp")
        host_paths = ("/tmp/x", "/srv/evidence/network.json", "/Library/Frameworks/Python.framework/Versions/current/bin/python3.11")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            record = root / "reports/status/swarm_runs/forms.json"
            for value in (*harmless, *host_paths):
                with self.subTest(value=value):
                    write_json(root, record.relative_to(root).as_posix(), {"diagnostic": value})
                    subprocess.run(["git", "add", str(record)], cwd=root, check=True)
                    with chdir(root):
                        self.assertEqual(quality.gate_run_record_host_paths().ok, value in harmless)
                    redacted = swarm._redact_host_paths({"diagnostic": value}, root)
                    self.assertEqual(redacted["diagnostic"], value if value in harmless else "<HOST_PATH>")
                    record.write_text(json.dumps(redacted))
                    with chdir(root):
                        self.assertTrue(quality.gate_run_record_host_paths().ok)

    def test_round3_embedded_and_escaped_paths_are_redacted_and_detected(self):
        forms = ("file:///Users/alice/proj/report.html", "gcc -L/Users/alice/lib",
                 "cmd >/Users/alice/out.txt", "cc -I/srv/wt/T987/include", "make 2>/srv/wt/T987/err.log",
                 r"line\n/srv/wt/T987/x.py", r"line\t/Users/alice/x.py", r'line\"/Users/alice/x.py',
                 "`/srv/wt/T987/x.py`", "[workdir=/srv/wt/T987]", "see /srv/wt/T987/x.py.")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"HOME": "/Users/alice"}):
            root = Path(tmp) / "repo"
            self.fixture(root)
            record = root / "reports/status/swarm_runs/embedded.json"
            for value in forms:
                with self.subTest(value=value):
                    write_json(root, record.relative_to(root).as_posix(), {"diagnostic": value})
                    subprocess.run(["git", "add", str(record)], cwd=root, check=True)
                    with chdir(root):
                        self.assertFalse(quality.gate_run_record_host_paths().ok, value)
                    redacted = swarm._redact_host_paths(value, Path("/srv/wt/T987"))
                    self.assertNotIn("/Users/alice", redacted)
                    self.assertNotIn("/srv/wt/T987", redacted)
                    record.write_text(json.dumps({"diagnostic": redacted}))
                    with chdir(root):
                        self.assertTrue(quality.gate_run_record_host_paths().ok, redacted)
            # The literal rule has no left anchor and must not match a longer name.
            self.assertEqual(swarm._redact_host_paths("prefix/Users/alice/x", Path("/srv/wt/T987")), "prefix<HOME>/x")
            self.assertEqual(swarm._redact_host_paths("prefix/Users/alice2/x", Path("/srv/wt/T987")), "prefix/Users/alice2/x")

    def test_round3_claude_excerpt_redacts_parsed_strings_and_encoded_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            envelope = {"result": "visible\n/srv/outside/final.txt", "telemetry": "tail\n/srv/outside/telemetry.txt"}
            # JSON permits unicode and slash escapes; redact the parsed strings.
            raw = json.dumps(envelope).replace("/", r"\u002f").encode()
            record = swarm._transcript_record(root, "escaped-envelope", raw)
            self.assertEqual((root / record["store_path"]).read_bytes(), raw)
            self.assertIn("<HOST_PATH>", record["excerpt"])
            self.assertNotIn("outside", record["excerpt"])
            self.assertNotIn(r"\u002f", record["excerpt"])

    def test_round3_host_configuration_parent_aliases_are_allowlisted(self):
        for backend, variable, filename in (("codex", "CODEX_HOME", "AGENTS.md"),
                                             ("claude", "CLAUDE_CONFIG_DIR", "CLAUDE.md")):
            for location in ("home", "environment", "system"):
                with self.subTest(backend=backend, location=location), tempfile.TemporaryDirectory() as tmp:
                    home = Path(tmp)
                    real = home / "real"
                    real.mkdir()
                    raw = b"allowlisted instruction"
                    (real / filename).write_bytes(raw)
                    alias = home / f".{backend}"
                    alias.symlink_to(real, target_is_directory=True)
                    env = {"HOME": str(home), "CODEX_HOME": "", "CLAUDE_CONFIG_DIR": ""}
                    if location == "environment":
                        env[variable] = str(alias)
                    names = (str(alias / filename), str(alias / "missing.md")) if location == "system" else (
                        f"~/.{backend}/{filename}", f"~/.{backend}/missing.md")
                    with mock.patch.dict(os.environ, env), mock.patch.dict(swarm.HOST_CONFIGURATION_ALLOWLIST, {backend: names}):
                        items = swarm._host_configuration(backend)["files"]
                    self.assertTrue(items[0]["exists"])
                    self.assertEqual(items[0]["size_bytes"], len(raw))
                    self.assertEqual(items[0]["sha256"], hashlib.sha256(raw).hexdigest())
                    self.assertFalse(items[1]["exists"])
                    self.assertIsNone(items[1]["sha256"])

    def test_round3_kernel_mock_manifest_can_be_refereed_and_manual_stays_unknown(self):
        import test_m3b_referee as referees
        for manual in (False, True):
            with self.subTest(manual=manual), tempfile.TemporaryDirectory() as tmp:
                fixture = referees.RefereeFixture(Path(tmp) / "repo", task_id="T987", task_kind="validation")
                root = fixture.root
                swarm._update_task_status_and_notes(task_path=fixture.task_path, new_state="active", note_line="Kernel fixture run.")
                write_json(root, ".orchestrator/mock_transcripts/T987.json", {
                    "schema_version": swarm.MOCK_TRANSCRIPT_SCHEMA_VERSION, "actions": [], "stdout": "fixture", "returncode": 0})
                fixture.manifest.unlink()
                subprocess.run(["git", "add", "-A"], cwd=root, check=True)
                subprocess.run(["git", "commit", "-m", "prepare kernel run fixture"], cwd=root, check=True, capture_output=True)
                subprocess.run(["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=root, check=True)
                code, manifest = self.run_fixture(root, flags=["--skip-executor"] if manual else [])
                self.assertEqual(code, 0, manifest["result"])
                self.assertIsNone(manifest["executor"]["author_vendor"])
                fixture.write_mock(family="claude")
                with referees._fixture_root(root), contextlib.redirect_stdout(io.StringIO()):
                    if manual:
                        with self.assertRaisesRegex(SystemExit, "referee_authoring_family_unknown"):
                            swarm.cmd_referee_task(referees._args("T987", "claude"))
                    else:
                        self.assertEqual(swarm.cmd_referee_task(referees._args("T987", "claude")), 0)
                        self.assertEqual(fixture.latest_report()[1]["authoring_family"], "mock")

    def test_round3_timeout_cannot_measure_activity_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root, budgets={"max_tokens": 100})
            with mock.patch.object(swarm, "_invoke_executor", side_effect=subprocess.TimeoutExpired(
                    [], 12, output=b"", stderr=b"tokens used\n5")):
                _, manifest = self.run_fixture(root, backend="codex", command=["fixture-codex"])
            self.assertTrue(manifest["executor"]["timed_out"])
            self.assertEqual(manifest["usage"]["source"], "unavailable")
            self.assertIsNone(manifest["usage"].get("total_tokens"))

    def test_round3_unknown_preamble_cannot_hide_network_contradiction(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "repo"
                self.fixture(root, budgets={"max_tokens": 100000})
                stderr = "WARNING: unrecognised startup notice\n" + REAL_CODEX_STDERR.replace(
                    "sandbox: workspace-write [workdir, /tmp, $TMPDIR]",
                    "sandbox: workspace-write [workdir, /tmp, $TMPDIR] (network access " + ("enabled" if enabled else "disabled") + ")")
                cp = subprocess.CompletedProcess([], 0, "ok", stderr)
                with mock.patch.object(swarm, "_invoke_executor", return_value=cp):
                    code, manifest = self.run_fixture(root, backend="codex", command=["fixture-codex"])
                self.assertEqual(code, int(enabled), manifest["result"])
                self.assertEqual("network_isolation_mismatch" in manifest["result"]["blocked_reasons"], enabled)
                executor = manifest["executor"]
                self.assertIsNone(executor["model"])
                self.assertIsNone(executor["reasoning_effort"])
                self.assertIsNone(executor["effective_network"]["reported"])
                self.assertEqual(executor["effective_network"]["enforcement"], "requested_only")

    def test_round3_referee_marks_missing_and_null_transcripts_unavailable(self):
        import test_m3b_referee as referees
        for null in (False, True):
            with self.subTest(null=null), tempfile.TemporaryDirectory() as tmp:
                fixture = referees.RefereeFixture(Path(tmp) / "repo")
                fixture.write_mock(family="mock")
                manifest = json.loads(fixture.manifest.read_text())
                if null:
                    manifest["transcript"] = None
                else:
                    manifest.pop("transcript", None)
                fixture.manifest.write_text(json.dumps(manifest))
                original = swarm._invoke_referee
                contexts = []
                def capture(**kwargs):
                    contexts.append(kwargs["context"]["worker_transcript"])
                    return original(**kwargs)
                with referees._fixture_root(fixture.root), contextlib.redirect_stdout(io.StringIO()), \
                        mock.patch.object(swarm, "_invoke_referee", side_effect=capture):
                    self.assertEqual(swarm.cmd_referee_task(referees._args(fixture.task_id, "mock")), 0)
                self.assertEqual(contexts, [{"transcript": "unavailable", "text": ""}])
                self.assertEqual(fixture.latest_report()[1]["worker_transcript"], "unavailable")

    def test_round3_chdir_leaves_environment_unchanged_by_default(self):
        original = {key: os.environ.get(key) for key in ("HOME", "CODEX_HOME", "CLAUDE_CONFIG_DIR")}
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp, chdir(Path(tmp)):
            self.assertEqual({key: os.environ.get(key) for key in original}, original)
        self.assertEqual(Path.cwd(), previous)

    def test_round3_chdir_fake_home_is_explicit_and_restored(self):
        original = dict(os.environ)
        with tempfile.TemporaryDirectory() as tmp, chdir(Path(tmp), fake_home=True):
            self.assertNotEqual(os.environ["HOME"], original["HOME"])
            self.assertEqual(os.environ["CODEX_HOME"], "")
            self.assertEqual(os.environ["CLAUDE_CONFIG_DIR"], "")
        self.assertEqual(dict(os.environ), original)

    def test_round3_direct_event_and_binding_writers_redact_host_paths(self):
        import swarm_events
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.fixture(root)
            unsafe = {"event": "boundary_fixture", "note": "see /srv/outside/record.json"}
            event = swarm_events.append_event(root, unsafe, actor_session="/srv/outside/session")
            path = root / swarm_events.BINDING_DIRECTORY / "planner.json"
            swarm_events._write_binding(path, {"note": unsafe["note"]})
            session = swarm._write_executor_session(repo=root, run_id="boundary", backend="mock",
                argv=["mock"], returncode=0, wall_clock_seconds=0, stdout="fixture",
                usage={"source": "unavailable", "diagnostic": unsafe["note"]})
            self.assertIn("<HOST_PATH>", event["note"])
            self.assertIn("<HOST_PATH>", path.read_text())
            self.assertNotIn("/srv/outside", (root / session).read_text())
            subprocess.run(["git", "add", str(path), "reports/status/events"], cwd=root, check=True)
            with chdir(root):
                self.assertTrue(quality.gate_run_record_host_paths().ok)

    def assert_gated_record_redacted(self, root, path):
        subprocess.run(["git", "add", "--", path.relative_to(root).as_posix()],
                       cwd=root, check=True, capture_output=True)
        with chdir(root):
            result = quality.gate_run_record_host_paths()
        self.assertTrue(result.ok, result.details)
        text = path.read_text()
        for placeholder in ("<CHECKOUT>", "<HOME>", "<HOST_PATH>"):
            self.assertIn(placeholder, text)
        for host_path in (str(root), str(Path.home()), "/srv/outside"):
            self.assertNotIn(host_path, text)

    def test_round3_extended_calibration_bar_journal_redacts_host_paths(self):
        import calibrate_referee
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            scaffold_runtime_repo(root)
            init_git_fixture_repo(root)
            actor = f"review {root}/checkout.txt {Path.home()}/home.txt /srv/outside/record.txt"
            bar = root / "contracts/rubrics/calibration.yaml"
            calibrate_referee.commit_bar(path=bar,
                output_path=root / "reports/status/referee_calibration.json", gold_key_path=None,
                agreement_floor=.8, position_flip_ceiling=.1, committed_by=actor)
            self.assert_gated_record_redacted(root, root / "reports/status/events/events.jsonl")
            # The calibration contract is outside the gated record directories.
            self.assertEqual(json.loads(bar.read_text())["committed_by"], actor)

    def test_round3_extended_calibration_run_redacts_host_paths(self):
        import calibrate_referee
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            scaffold_runtime_repo(root)
            init_git_fixture_repo(root)
            source = write_json(root, "predictions.json", {})
            session = f"review {root}/checkout.txt {Path.home()}/home.txt /srv/outside/record.txt"
            relative, digest = calibrate_referee._write_calibration_run_record(
                repo=root, binding={"backend": "mock"}, mock_path=source,
                predictions_sha256="0" * 64,
                case_invocations=[{"case_id": "G001", "session_id": session,
                                   "argv_sha256": "0" * 64}])
            path = root / relative
            self.assert_gated_record_redacted(root, path)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_round3_extended_calibration_report_redacts_host_paths(self):
        import calibrate_referee
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            scaffold_runtime_repo(root)
            shutil.copytree(REPO_ROOT / "tests/gold_set", root / "tests/gold_set")
            init_git_fixture_repo(root)
            source = root / "tests/gold_set/mock_referee.json"
            transcript = json.loads(source.read_text())
            version = f"review {root}/checkout.txt {Path.home()}/home.txt /srv/outside/record.txt"
            transcript["cli_version"] = version
            source.write_text(json.dumps(transcript))
            output = root / "reports/status/reviews/calibration.json"
            report = calibrate_referee.calibrate(
                calibration_path=root / "contracts/rubrics/calibration.yaml",
                gold_dir=root / "tests/gold_set", mock_path=source, output_path=output)
            self.assert_gated_record_redacted(root, output)
            self.assertTrue(report["calibrated"])
            self.assertEqual(report["backend_binding"]["cli_version"], version)
            run = root / report["calibration_run_path"]
            self.assertEqual(report["calibration_run_sha256"], hashlib.sha256(run.read_bytes()).hexdigest())

    def test_round3_extended_recall_audit_redacts_host_paths(self):
        import literature
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            scaffold_runtime_repo(root)
            init_git_fixture_repo(root)
            for name, family in (("primary", "codex"), ("recall", "claude")):
                write_json(root, f"reports/status/swarm_runs/{name}.json",
                           {"run_id": name, "executor": {"tool": family}})
            criteria = f"review {root}/checkout.txt {Path.home()}/home.txt /srv/outside/record.txt"
            source = write_json(root, "recall.json", {
                "schema_version": literature.RECALL_REQUEST_SCHEMA_VERSION,
                "primary_run_manifest": "reports/status/swarm_runs/primary.json",
                "recall_run_manifest": "reports/status/swarm_runs/recall.json",
                "primary_search_strategy": {"databases": ["primary"], "queries": ["primary"],
                    "inclusion_criteria": [criteria], "executor_family": "codex"},
                "search_strategy": {"databases": ["recall"], "queries": ["recall"],
                    "inclusion_criteria": [criteria], "executor_family": "claude"},
                "retrieved": []})
            output = root / "reports/status/recall_audit/audit.json"
            report = literature.recall_audit(repo=root, search_path=source, output=output,
                                              cluster_threshold=2)
            self.assert_gated_record_redacted(root, output)
            self.assertTrue(report["independent_search"])
            self.assertEqual(report["recall_search_strategy"]["inclusion_criteria"], [criteria])



if __name__ == "__main__":
    unittest.main()


class ReviewSchemaMigrationTests(unittest.TestCase):
    def test_superseded_schemas_restored_byte_for_byte(self):
        for name in ("judge_review_log_v2.json", "referee_report_v1.json"):
            pinned = {"judge_review_log_v2.json": "22524cf0bee4cea3127e91b59e94dff5f7b42b663e2dabcf02789a14be8708b1",
                      "referee_report_v1.json": "f9940d897c42e0655789ce351cf63011aa31db9daf1ecdee662831cd70d68089"}
            self.assertEqual(hashlib.sha256((REPO_ROOT / "contracts/schemas" / name).read_bytes()).hexdigest(), pinned[name])

    def test_superseded_judge_vote_cannot_approve_unexempted_run(self):
        from runtime_test_utils import register_historical_exemption
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            scaffold_runtime_repo(root)
            task = write_task(root, "done", "T987", state="done")
            init_git_fixture_repo(root)
            run = write_run_manifest(root, "T987", task_path=task.relative_to(root).as_posix())
            review = write_review_log(root, "T987", task_path=task.relative_to(root).as_posix(),
                                      run_manifest_path=run.relative_to(root).as_posix())
            payload = json.loads(review.read_text())
            payload["schema_version"] = "research_swarm.judge_review_log.v2"
            payload.pop("backend", None)  # old-id mock-vote laundering attempt
            review.write_text(json.dumps(payload))
            rel = review.relative_to(root)
            with chdir(root):
                contract = quality.load_framework_contract(root)
                failures = quality._validate_judge_review_log(rel, contract)
                self.assertTrue(any("unexempted_superseded_schema" in item for item in failures), failures)
                register_historical_exemption(root, section="review_logs", rel_path=rel.as_posix())
                failures = quality._validate_judge_review_log(rel, contract)
                self.assertTrue(any("superseded_review_for_unexempted_run" in item for item in failures), failures)
                register_historical_exemption(root, section="run_manifests", rel_path=run.relative_to(root).as_posix())
                self.assertEqual(quality._validate_judge_review_log(rel, contract), [])
                review.write_text(review.read_text() + " ")
                failures = quality._validate_judge_review_log(rel, contract)
                self.assertTrue(any("historical_exemption_hash_mismatch" in item for item in failures))

    def test_superseded_referee_vote_cannot_approve_unexempted_run(self):
        from runtime_test_utils import register_historical_exemption
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            scaffold_runtime_repo(root)
            task = write_task(root, "ready_for_review", "T987", state="ready_for_review")
            init_git_fixture_repo(root)
            run = write_run_manifest(root, "T987", task_path=task.relative_to(root).as_posix())
            report = write_json(root, "reports/status/referee_reports/T987_old.json", {
                "schema_version": "research_swarm.referee_report.v1", "task_id": "T987", "actor": "Referee",
                "session_id": "old-vote", "referee_family": "mock", "run_manifest_sha256": hashlib.sha256(run.read_bytes()).hexdigest(),
                "rubric_version": "fixture", "verdicts": [], "opened_artifacts": [], "overall": "supported",
                "run_manifest_path": run.relative_to(root).as_posix()})
            with chdir(root):
                result = quality.gate_referee_report_validity()
                self.assertIn("unexempted_superseded_schema", str(result.details))
                register_historical_exemption(root, section="referee_reports", rel_path=report.relative_to(root).as_posix())
                result = quality.gate_referee_report_validity()
                self.assertIn("superseded_review_for_unexempted_run", str(result.details))
                register_historical_exemption(root, section="run_manifests", rel_path=run.relative_to(root).as_posix())
                self.assertTrue(quality.gate_referee_report_validity().ok, quality.gate_referee_report_validity().details)
                report.write_text(report.read_text() + " ")
                self.assertIn("historical_exemption_hash_mismatch", str(quality.gate_referee_report_validity().details))

