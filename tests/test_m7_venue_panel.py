from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/m7_venue_panel"
spec = importlib.util.spec_from_file_location("venue_panel", ROOT / "scripts/venue_panel.py")
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)


class VenuePanelTest(unittest.TestCase):
    def setUp(self):
        routing = {name for names in panel.ROUTING_OVERRIDES.values() for name in names}
        self.enterContext(mock.patch.dict(panel.os.environ,
                                         {k: v for k, v in panel.os.environ.items() if k not in routing}, clear=True))
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.plan = panel.read_json(FIXTURES / "plan_mock.json")
        self.plan["out_dir"] = str(self.base / "run")
        for seat in self.plan["seats"]:
            for key in ("document", "fixture"):
                seat[key] = str(FIXTURES / seat[key])
        self.path = self.base / "plan.json"
        self.out = Path(self.plan["out_dir"])

    def run_plan(self, parallel=3):
        panel.write_json(self.path, self.plan)
        with contextlib.redirect_stdout(io.StringIO()):
            return panel.run_plan(self.path, parallel)

    def report(self):
        return panel.read_json(FIXTURES / "report_editor.json")

    def test_mock_end_to_end_and_equal_vendor_votes(self):
        with mock.patch.object(panel.subprocess, "run", side_effect=AssertionError("no live calls")):
            self.assertEqual(self.run_plan(), 0)
        rows, errors, _ = panel.inspect_run(self.out)
        self.assertEqual(errors, [])
        self.assertEqual(len(rows), 3)
        summary = panel.summarize(self.out)
        # Two Anthropic seats favor rejection; one OpenAI seat favors revision.
        # Seat-weighted desk rejection is 0.5; vendor-weighted is 0.4.
        self.assertAlmostEqual(summary["vendor_probabilities"]["anthropic"]["desk_reject"], .7)
        self.assertAlmostEqual(summary["panel_probabilities"]["desk_reject"], .4)
        self.assertAlmostEqual(summary["panel_probabilities"]["major_revision"], .425)
        self.assertAlmostEqual(sum(summary["panel_probabilities"].values()), 1)
        self.assertTrue(summary["contains_mock"])
        self.assertFalse(summary["live_run"])
        self.assertEqual(panel.read_json(self.out / "summary.json"), summary)

    def test_argv_builders(self):
        argv = panel.claude_argv("fable")
        self.assertEqual(argv[argv.index("--model") + 1], "fable")
        self.assertEqual(argv[argv.index("--tools") + 1], "")
        self.assertIn("--strict-mcp-config", argv)
        config = json.loads(argv[argv.index("--mcp-config") + 1])
        self.assertEqual(config, {"mcpServers": {}})
        self.assertIsInstance(config["mcpServers"], dict)
        cwd = self.base / "seat/empty_cwd"
        output = self.base / "seat/last_message.txt"
        argv = panel.codex_argv(cwd, output)
        self.assertEqual(argv[argv.index("--sandbox") + 1], "read-only")
        self.assertEqual(argv[argv.index("-C") + 1], str(cwd))
        self.assertFalse(output.is_relative_to(cwd))
        self.assertEqual(argv[-1], "-")
        self.assertFalse(any("model" in arg or "effort" in arg for arg in argv))

    def make_live(self, backend):
        self.plan["seats"] = self.plan["seats"][:1]
        seat = self.plan["seats"][0]
        seat["backend"] = backend
        seat["document_providers_allowed"] = [panel.PROVIDERS[backend]]
        del seat["vendor"], seat["fixture"]
        return seat

    def test_stdin_timeout_empty_cwd_and_recording_for_both_backends(self):
        for backend in ("claude", "codex"):
            with self.subTest(backend=backend):
                if self.plan["seats"][0]["backend"] == "mock":
                    self.make_live(backend)
                self.plan["seats"][0]["backend"] = backend
                self.plan["seats"][0]["document_providers_allowed"] = [panel.PROVIDERS[backend]]
                self.plan["out_dir"] = str(self.base / backend)
                self.out = Path(self.plan["out_dir"])
                report_text = "```json\n" + json.dumps(self.report()) + "\n```"

                def child(argv, **kwargs):
                    self.assertIn("input", kwargs)
                    self.assertIsInstance(kwargs["input"], bytes)
                    self.assertIn(b"Queue signals", kwargs["input"])
                    self.assertNotIn("stdin", kwargs)
                    self.assertEqual(kwargs["timeout"], 5)
                    self.assertEqual(list(Path(kwargs["cwd"]).iterdir()), [])
                    cwd = Path(kwargs["cwd"])
                    self.assertFalse(cwd.is_relative_to(self.out))
                    self.assertEqual(panel.context_markers(cwd), [])
                    self.assertEqual(kwargs["env"]["GIT_CEILING_DIRECTORIES"], str(cwd.parent))
                    journal = [json.loads(line) for line in (self.out / "invocations.jsonl").read_text().splitlines()]
                    self.assertEqual([e["event"] for e in journal], ["start"])
                    self.assertNotIn("Queue signals", json.dumps(journal))
                    if backend == "claude":
                        raw = json.dumps({"result": report_text, "total_cost_usd": .02,
                                          "modelUsage": {"resolved-test-model": {"cost_usd": .001}}, "is_error": False}).encode()
                    else:
                        Path(argv[argv.index("-o") + 1]).write_text(report_text)
                        raw = b'{"type":"thread.started","model":"resolved-test-model"}\n'
                    return subprocess.CompletedProcess(argv, 0, raw, b"")

                with mock.patch.object(panel.subprocess, "run", side_effect=child):
                    self.assertEqual(self.run_plan(), 0)
                self.assertEqual(panel.inspect_run(self.out)[1], [])
                meta = panel.read_json(self.out / "editor/meta.json")
                self.assertEqual(meta["resolved_models"], ["resolved-test-model"])
                self.assertEqual(meta["host_configuration"], "user_level_loaded")
                self.assertFalse(Path(meta["working_directory"]).exists())
                self.assertTrue(meta["json_parsed"] and meta["validated"])
                if backend == "codex":
                    self.assertTrue(meta["audit_clean"])
                else:
                    self.assertEqual(meta["cost_usd"], .02)

    def test_provider_refused_before_launch_other_seats_continue(self):
        seat = self.plan["seats"][0]
        seat.update(backend="codex", document_providers_allowed=["anthropic"])
        del seat["vendor"], seat["fixture"]
        with mock.patch.object(panel.subprocess, "run", side_effect=AssertionError("must not launch")):
            self.assertEqual(self.run_plan(), 1)
        meta = panel.read_json(self.out / "editor/meta.json")
        self.assertEqual(meta["status"], "refused_provider_not_allowed")
        self.assertFalse((self.out / "editor/report.json").exists())
        self.assertEqual(panel.read_json(self.out / "methods/meta.json")["status"], "completed")
        self.assertTrue(panel.inspect_run(self.out)[1])
        with self.assertRaisesRegex(ValueError, "invalid run"):
            panel.summarize(self.out)

    def test_manifest_tampering_refuses_before_launch(self):
        venues = self.base / "venues"
        shutil.copytree(panel.VENUES, venues)
        for path in (venues / "reviewer_instructions.md", venues / "profiles/management_science.md"):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b"changed")
                with mock.patch.object(panel, "VENUES", venues), mock.patch.object(panel.subprocess, "run") as child:
                    with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                        self.run_plan()
                    child.assert_not_called()
                path.write_bytes(original)
        self.assertFalse(self.out.exists())

    def test_plan_rejects_versions_duplicate_ids_traversal_and_bad_timeouts(self):
        for alias in ("claude-sonnet-4-5", "opus-20261124", "gpt-5.1", "sonnet@latest", "--opus"):
            plan = copy.deepcopy(self.plan)
            plan["seats"][0]["model_alias"] = alias
            with self.subTest(alias=alias), self.assertRaisesRegex(ValueError, "invalid plan"):
                panel.validate_plan(plan)
        for field, value in (("id", "../escape"), ("timeout_seconds", 0), ("timeout_seconds", float("inf"))):
            plan = copy.deepcopy(self.plan)
            plan["seats"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                panel.validate_plan(plan)
        self.plan["seats"][1]["id"] = self.plan["seats"][0]["id"]
        with self.assertRaisesRegex(ValueError, "unique"):
            panel.validate_plan(self.plan)

    def test_cross_field_and_schema_rejections(self):
        changes = (
            (lambda r: r["decision_probabilities"].update(accept=.2), "sum to 1"),
            (lambda r: r.update(decision="accept"), "highest probability"),
            (lambda r: r.update(top_three_concern_ids=["C1", "C2", "C99"]), "must exist"),
            (lambda r: r["concerns"][0].update(category="invented"), "enum"),
            (lambda r: r["concerns"][1].update(id="C1"), "unique"),
            (lambda r: r.update(role="referee_domain"), "assigned role"),
            (lambda r: r["top_three_concern_ids"].append("C4"), "maxItems"),
            (lambda r: r["decision_probabilities"].update(accept=True), "expected number"),
            (lambda r: r.update(extra="unexpected"), "forbidden property"),
            (lambda r: r.update(central_claim="short"), "minLength"),
        )
        self.assertEqual(panel.validate_report(self.report(), "department_editor"), [])
        for change, expected in changes:
            report = self.report()
            change(report)
            with self.subTest(expected=expected):
                self.assertIn(expected, "; ".join(panel.validate_report(report, "department_editor")))

    def test_journal_pairs_hashes_and_unjournaled_report(self):
        self.assertEqual(self.run_plan(), 0)
        events = [json.loads(line) for line in (self.out / "invocations.jsonl").read_text().splitlines()]
        for seat in self.plan["seats"]:
            pair = [e for e in events if e["seat"] == seat["id"]]
            self.assertEqual([e["event"] for e in pair], ["start", "end"])
            meta = panel.read_json(self.out / seat["id"] / "meta.json")
            self.assertEqual(pair[0]["prompt_sha256"], meta["prompt_sha256"])
            self.assertEqual(pair[1]["output_sha256"], meta["output_sha256"])
        extra = self.out / "injected"
        extra.mkdir()
        panel.write_json(extra / "report.json", self.report())
        self.assertIn("unjournaled", "; ".join(panel.inspect_run(self.out)[1]))
        shutil.rmtree(extra)
        (self.out / "invocations.jsonl").write_text("")
        self.assertIn("unjournaled", "; ".join(panel.inspect_run(self.out)[1]))
        bare = self.base / "bare"
        bare.mkdir()
        panel.write_json(bare / "report.json", self.report())
        self.assertIn("unjournaled", "; ".join(panel.inspect_run(bare)[1]))

    def test_tampered_output_is_rejected(self):
        self.assertEqual(self.run_plan(), 0)
        with (self.out / "editor/raw.json").open("ab") as stream:
            stream.write(b" ")
        self.assertIn("hash mismatch", "; ".join(panel.inspect_run(self.out)[1]))

    def test_codex_audit_outside_and_inside(self):
        cwd = self.base / "empty_cwd"
        cwd.mkdir()
        audit = panel.audit_codex((FIXTURES / "codex_outside.jsonl").read_text(), cwd)
        self.assertFalse(audit["audit_clean"])
        self.assertEqual(audit["commands_run"], ["cat /outside-seat/manuscript-outcome.txt"])
        for command in ("cat ../answer.txt", "cat ~/answer.txt", "cat $HOME/answer.txt", "cat < /etc/passwd",
                        "cat</etc/passwd", "grep -f/etc/passwd local.txt", "/bin/zsh -lc 'cat /etc/passwd'"):
            with self.subTest(command=command):
                self.assertFalse(panel.audit_codex(self.command_event(command), cwd)["audit_clean"])
        inside = self.command_event("cat ./draft.txt", cwd=str(cwd))
        self.assertTrue(panel.audit_codex(inside, cwd)["audit_clean"])
        self.assertFalse(panel.audit_codex("not JSON", cwd)["audit_clean"])

    @staticmethod
    def command_event(command, **fields):
        return json.dumps({"type": "item.completed", "item": {
            "type": "command_execution", "id": "a", "command": command, **fields}})

    def test_codex_audit_checks_every_simple_command_and_executable(self):
        cwd = self.base / "empty"
        cwd.mkdir()
        commands = (
            'bash -lc "sh -c true; cat /etc/passwd"',
            'bash -lc "sh -c ls && cat ../report.md"',
            'bash /Users/x/scripts/reveal.sh now',
            "ls && python3 -c 'open(chr(47)+chr(101)+chr(116)+chr(99))'",
            "ls; perl -e 'print 1'", "ls | node -e 'true'", "true || sh -c true",
            "ls && git status", "/usr/bin/git log", "/Users/x/scripts/reveal.sh now",
            "ls; /outside/reveal", "cat ./draft.txt > ../answer.txt",
        )
        for command in commands:
            with self.subTest(command=command):
                self.assertFalse(panel.audit_codex(self.command_event(command), cwd)["audit_clean"])
        # The safe executable in the first command does not hide later violations.
        audit = panel.audit_codex(self.command_event(commands[0]), cwd)
        self.assertTrue(any(v.get("path") == "/etc/passwd" for v in audit["audit_violations"]))
        for command in ("ls", "/bin/ls -la", "cat ./draft.txt && /bin/ls .", "ls; cat draft.txt",
                        "cat draft.txt | wc -l", "./local-tool ./draft.txt", "cat draft.txt > copy.txt"):
            with self.subTest(benign=command):
                self.assertTrue(panel.audit_codex(self.command_event(command), cwd)["audit_clean"])

    def test_codex_command_deduplication_binds_id_and_command(self):
        first = self.command_event("ls")
        second = self.command_event("cat /etc/passwd")
        audit = panel.audit_codex("\n".join((first, first, second)), self.base)
        self.assertEqual(audit["commands_run"], ["ls", "cat /etc/passwd"])
        self.assertFalse(audit["audit_clean"])

    def test_codex_unapproved_item_types_fail_audit_and_aggregation(self):
        self.make_live("codex")
        for kind in ("web_search", "mcp_tool_call", "file_change"):
            self.plan["out_dir"] = str(self.base / kind)
            self.out = Path(self.plan["out_dir"])

            def child(argv, **kwargs):
                Path(argv[argv.index("-o") + 1]).write_text("```json\n" + json.dumps(self.report()) + "\n```")
                return subprocess.CompletedProcess(argv, 0, (FIXTURES / f"codex_{kind}.jsonl").read_bytes(), b"")

            with self.subTest(kind=kind), mock.patch.object(panel.subprocess, "run", side_effect=child):
                self.assertEqual(self.run_plan(), 1)
                meta = panel.read_json(self.out / "editor/meta.json")
                self.assertFalse(meta["audit_clean"])
                self.assertEqual(meta["status"], "failed_audit")
                self.assertTrue(any(v.get("item_type") == kind and v.get("excerpt") for v in meta["audit_violations"]))
                with self.assertRaisesRegex(ValueError, "audit"):
                    panel.summarize(self.out)
        allowed = '\n'.join(json.dumps({"type": "item.completed", "item": {"type": kind, "text": "review"}})
                            for kind in ("agent_message", "reasoning"))
        self.assertTrue(panel.audit_codex(allowed, self.base)["audit_clean"])
        disguised = json.dumps({"type": "item.completed", "item": {"type": "thread.started"}})
        self.assertFalse(panel.audit_codex(disguised, self.base)["audit_clean"])

    def test_prompt_and_working_directory_do_not_identify_seat_or_document(self):
        seat = self.make_live("claude")
        seat["id"] = "hidden-seat-token"
        document = self.base / "private-outcome-marker.txt"
        shutil.copyfile(FIXTURES / "manuscript.txt", document)
        seat["document"] = str(document)

        def child(argv, **kwargs):
            prompt = kwargs["input"].decode()
            for marker in (seat["id"], document.name, str(document)):
                self.assertNotIn(marker, prompt)
                self.assertNotIn(marker, str(kwargs["cwd"]))
            for marker in (seat["role"], self.plan["venue"], self.out.name, self.path.stem):
                self.assertNotIn(marker, str(kwargs["cwd"]))
            return subprocess.CompletedProcess(argv, 0, json.dumps({"result": "```json\n" + json.dumps(self.report()) + "\n```"}).encode(), b"")

        with mock.patch.object(panel.subprocess, "run", side_effect=child):
            self.assertEqual(self.run_plan(), 0)

    def test_context_contamination_refuses_before_launch(self):
        self.make_live("claude")
        for marker in (".git", "AGENTS.md", "CLAUDE.md"):
            parent = self.base / marker.replace(".", "_")
            parent.mkdir()
            (parent / marker).touch()
            cwd = parent / "random"
            cwd.mkdir()
            self.plan["out_dir"] = str(self.base / f"refused-{parent.name}")
            self.out = Path(self.plan["out_dir"])
            with self.subTest(marker=marker), mock.patch.object(panel.tempfile, "mkdtemp", return_value=str(cwd)), \
                    mock.patch.object(panel.subprocess, "run") as child:
                self.assertEqual(self.run_plan(), 1)
                child.assert_not_called()
            meta = panel.read_json(self.out / "editor/meta.json")
            self.assertEqual(meta["status"], "refused_context_contamination")
            self.assertIn(str(parent / marker), meta["context_contamination"])
        self.plan["out_dir"] = str(self.base / "nested-run")
        self.out = Path(self.plan["out_dir"])

        def inside_output(**kwargs):
            cwd = self.out / "random"
            cwd.mkdir()
            return str(cwd)

        with mock.patch.object(panel.tempfile, "mkdtemp", side_effect=inside_output), \
                mock.patch.object(panel.subprocess, "run") as child:
            self.assertEqual(self.run_plan(), 1)
            child.assert_not_called()
        self.assertEqual(panel.read_json(self.out / "editor/meta.json")["status"], "refused_context_contamination")

    def test_routing_override_refuses_only_affected_backend(self):
        for backend, names in panel.ROUTING_OVERRIDES.items():
            for name in names:
                self.plan = panel.read_json(FIXTURES / "plan_mock.json")
                for seat in self.plan["seats"]:
                    for key in ("document", "fixture"):
                        seat[key] = str(FIXTURES / seat[key])
                self.make_live(backend)
                self.plan["out_dir"] = str(self.base / name)
                self.out = Path(self.plan["out_dir"])
                with self.subTest(name=name), mock.patch.dict(panel.os.environ, {name: ""}), \
                        mock.patch.object(panel.subprocess, "run") as child:
                    self.assertEqual(self.run_plan(), 1)
                    child.assert_not_called()
                meta = panel.read_json(self.out / "editor/meta.json")
                self.assertEqual(meta["status"], "refused_provider_routing_override")
                self.assertEqual(meta["provider_routing_override_variables"], [name])
        # An override for the other backend has no effect on a Claude seat.
        self.plan["seats"][0]["backend"] = "claude"
        self.plan["seats"][0]["document_providers_allowed"] = ["anthropic"]
        self.plan["out_dir"] = str(self.base / "unaffected")
        raw = json.dumps({"result": "```json\n" + json.dumps(self.report()) + "\n```"}).encode()
        with mock.patch.dict(panel.os.environ, {"OPENAI_BASE_URL": "override"}), \
                mock.patch.object(panel.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, raw, b"")) as child:
            self.assertEqual(self.run_plan(), 0)
            child.assert_called_once()

    def test_timeout_and_cli_failure_keep_paired_records(self):
        self.make_live("claude")
        with mock.patch.object(panel.subprocess, "run", side_effect=subprocess.TimeoutExpired("claude", 5, b"partial", b"timeout")):
            self.assertEqual(self.run_plan(), 1)
        meta = panel.read_json(self.out / "editor/meta.json")
        self.assertEqual(meta["status"], "timed_out")
        self.assertEqual((self.out / "editor/raw.json").read_bytes(), b"partial")
        self.assertEqual(len((self.out / "invocations.jsonl").read_text().splitlines()), 2)
        self.assertTrue(panel.inspect_run(self.out)[1])

    def test_cli_errors_still_record_raw_output_and_end(self):
        self.make_live("claude")
        for index, output in enumerate((b'{"result":null}', b'not json', b'{"result":"no fenced report","is_error":true}')):
            self.plan["out_dir"] = str(self.base / f"failure-{index}")
            self.out = Path(self.plan["out_dir"])
            with self.subTest(output=output), mock.patch.object(panel.subprocess, "run", return_value=
                    subprocess.CompletedProcess([], 1, output, b"synthetic failure")):
                self.assertEqual(self.run_plan(), 1)
                self.assertEqual((self.out / "editor/raw.json").read_bytes(), output)
                self.assertEqual(len((self.out / "invocations.jsonl").read_text().splitlines()), 2)
                self.assertEqual(panel.read_json(self.out / "editor/meta.json")["exit_status"], 1)

    def test_codex_outside_audit_blocks_aggregation(self):
        self.make_live("codex")
        report_text = "```json\n" + json.dumps(self.report()) + "\n```"

        def child(argv, **kwargs):
            Path(argv[argv.index("-o") + 1]).write_text(report_text)
            return subprocess.CompletedProcess(argv, 0, (FIXTURES / "codex_outside.jsonl").read_bytes(), b"")

        with mock.patch.object(panel.subprocess, "run", side_effect=child):
            self.assertEqual(self.run_plan(), 1)
        meta = panel.read_json(self.out / "editor/meta.json")
        self.assertEqual(meta["status"], "failed_audit")
        self.assertFalse(meta["audit_clean"])
        self.assertTrue(meta["validated"])
        with self.assertRaisesRegex(ValueError, "audit"):
            panel.summarize(self.out)

    def test_existing_directory_is_never_reused(self):
        self.assertEqual(self.run_plan(), 0)
        with self.assertRaisesRegex(FileExistsError, "run directory already exists"):
            self.run_plan()

    def test_out_dir_override_and_in_repo_opt_in(self):
        repo = self.base / "repo"
        repo.mkdir()
        (repo / ".git").mkdir()
        self.plan["out_dir"] = str(repo / "run")
        panel.write_json(self.path, self.plan)
        with self.assertRaisesRegex(ValueError, "inside a git work tree"):
            panel.run_plan(self.path)
        self.assertFalse((repo / "run").exists())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(panel.run_plan(self.path, out_dir=self.out), 0)
            self.assertEqual(panel.run_plan(self.path, allow_in_repo=True), 0)
        self.assertTrue((self.out / "plan.json").is_file())
        self.assertTrue((repo / "run/plan.json").is_file())

    def test_fixture_copy_with_relative_paths_and_cli_override(self):
        copied = self.base / "fixtures"
        shutil.copytree(FIXTURES, copied)
        path = copied / "plan_mock.json"
        plan = panel.read_json(path)
        plan["out_dir"] = "relative-run"
        panel.write_json(path, plan)
        for out, override in ((copied / "relative-run", []),
                              (self.base / "override", ["--out-dir", str(self.base / "override")])):
            proc = subprocess.run(["python3.11", str(ROOT / "scripts/venue_panel.py"), "run", "--plan", str(path), *override],
                                  input=b"", capture_output=True, timeout=30, cwd=self.base)
            self.assertEqual(proc.returncode, 0, proc.stderr.decode())
            self.assertEqual(panel.inspect_run(out)[1], [])
            saved = panel.read_json(out / "plan.json")
            self.assertEqual(saved["seats"][0]["document"], str(copied / "manuscript.txt"))
        self.assertTrue(Path(panel.read_json(FIXTURES / "plan_mock.json")["out_dir"]).is_absolute())

    def test_documented_example_leaves_clean_checkout(self):
        repo = self.base / "checkout"
        for directory in ("contracts/venues", "tests/fixtures/m7_venue_panel"):
            shutil.copytree(ROOT / directory, repo / directory)
        for name in ("scripts/venue_panel.py", "docs/venue_panel.md",
                     "contracts/schemas/venue_panel_plan_v1.json", "contracts/schemas/venue_panel_report_v1.json"):
            target = repo / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)

        def git(*args):
            return subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
                                   "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", *args],
                                  cwd=repo, input=b"", capture_output=True, check=True, timeout=30).stdout

        # A disposable fixture commit establishes a clean checkout; the lane stays uncommitted.
        git("init", "-q", "--template=")
        git("add", ".")
        git("commit", "-qm", "fixture baseline")
        self.assertEqual(git("status", "--porcelain"), b"")
        before = {str(p.relative_to(repo)): p.read_bytes() for p in repo.rglob("*")
                  if p.is_file() and ".git" not in p.relative_to(repo).parts}
        out = self.base / "example-run"
        commands = (["run", "--plan", "tests/fixtures/m7_venue_panel/plan_mock.json", "--out-dir", str(out)],
                    ["validate", "--run-dir", str(out)], ["summarize", "--run-dir", str(out)])
        for args in commands:
            proc = subprocess.run(["python3.11", "scripts/venue_panel.py", *args], cwd=repo,
                                  input=b"", capture_output=True, timeout=30)
            self.assertEqual(proc.returncode, 0, proc.stderr.decode())
        self.assertEqual(git("status", "--porcelain"), b"")
        after = {str(p.relative_to(repo)): p.read_bytes() for p in repo.rglob("*")
                 if p.is_file() and ".git" not in p.relative_to(repo).parts}
        self.assertEqual(after, before)
        self.assertTrue((out / "summary.json").is_file())

    def test_run_inputs_remain_valid_after_current_manifest_revision(self):
        self.assertEqual(self.run_plan(), 0)
        venues = self.base / "venues"
        shutil.copytree(panel.VENUES, venues)
        profile = venues / "profiles/management_science.md"
        profile.write_bytes(profile.read_bytes() + b"\nRevised profile.\n")
        manifest = panel.read_json(venues / "manifest.json")
        manifest["sha256"]["profiles/management_science.md"] = panel.sha(profile.read_bytes())
        panel.write_json(venues / "manifest.json", manifest)
        with mock.patch.object(panel, "VENUES", venues):
            _, errors, evidence = panel.inspect_run(self.out)
            self.assertEqual(errors, [])
            self.assertTrue(evidence["manifest_drift"])
            self.assertEqual(evidence["manifest_drift_files"], ["profiles/management_science.md"])
            self.assertTrue(panel.summarize(self.out)["manifest_drift"])
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(panel.main(["validate", "--run-dir", str(self.out)]), 0)
            self.assertTrue(json.loads(output.getvalue())["manifest_drift"])
        self.assertFalse(panel.summarize(self.out)["manifest_drift"])
        inputs = panel.read_json(self.out / "inputs.json")
        inputs["profile_sha256"] = "0" * 64
        panel.write_json(self.out / "inputs.json", inputs)
        self.assertIn("metadata mismatch: profile_sha256", "; ".join(panel.inspect_run(self.out)[1]))

    def test_journal_backend_and_live_argv_are_bound(self):
        self.make_live("claude")
        raw = json.dumps({"result": "```json\n" + json.dumps(self.report()) + "\n```"}).encode()
        with mock.patch.object(panel.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, raw, b"")):
            self.assertEqual(self.run_plan(), 0)
        journal = self.out / "invocations.jsonl"
        original = [json.loads(line) for line in journal.read_text().splitlines()]
        self.assertEqual(panel.inspect_run(self.out)[1], [])
        for argv in ([], ["mock"], ["claude", "-p"], panel.claude_argv("opus")):
            events = copy.deepcopy(original)
            events[0]["argv"] = argv
            journal.write_text("\n".join(json.dumps(event) for event in events) + "\n")
            with self.subTest(argv=argv):
                self.assertIn("journal", "; ".join(panel.inspect_run(self.out)[1]))

    def test_mock_relabelled_as_live_fails_launch_validation(self):
        self.plan["seats"] = self.plan["seats"][:1]
        self.assertEqual(self.run_plan(), 0)
        plan = panel.read_json(self.out / "plan.json")
        seat = plan["seats"][0]
        seat["backend"] = "claude"
        del seat["fixture"], seat["vendor"]
        panel.write_json(self.out / "plan.json", plan)
        meta_path = self.out / "editor/meta.json"
        meta = panel.read_json(meta_path)
        meta.update(backend="claude", isolation="enforced_no_tools", host_configuration="user_level_loaded")
        panel.write_json(meta_path, meta)
        errors = "; ".join(panel.inspect_run(self.out)[1])
        self.assertIn("journal evidence mismatch", errors)
        self.assertIn("journal argv differs from backend launch builder", errors)

    def test_cli_offline_from_plan_run_validate_summarize(self):
        panel.write_json(self.path, self.plan)
        for args in (["run", "--plan", str(self.path)], ["validate", "--run-dir", str(self.out)],
                     ["summarize", "--run-dir", str(self.out)]):
            proc = subprocess.run(["python3.11", str(ROOT / "scripts/venue_panel.py"), *args],
                                  input=b"", capture_output=True, timeout=30)
            self.assertEqual(proc.returncode, 0, proc.stderr.decode() + proc.stdout.decode())
            json.loads(proc.stdout)


if __name__ == "__main__":
    unittest.main()
