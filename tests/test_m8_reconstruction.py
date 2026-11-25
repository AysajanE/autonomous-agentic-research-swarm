from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/m8_reconstruction"
module_spec = importlib.util.spec_from_file_location("m8_reconstruct", ROOT / "scripts/reconstruct.py")
rec = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(rec)


class ReconstructionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.pack = self.base / "pack"
        self.use_pack("empirical")
        routing = ("OPENAI_BASE_URL", "OPENAI_API_BASE", "ANTHROPIC_BASE_URL",
                   "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY")
        env = {k: v for k, v in rec.os.environ.items() if k not in routing}
        self.enterContext(mock.patch.dict(rec.os.environ, env, clear=True))

    def use_pack(self, name):
        if self.pack.exists():
            shutil.rmtree(self.pack)
        shutil.copytree(FIXTURES / name, self.pack)
        self.spec_path = self.pack / "spec.json"
        self.spec = rec.read_json(self.spec_path)

    def prepare(self):
        rec.write_json(self.spec_path, self.spec)
        workspace = rec.prepare(self.spec_path, self.pack)
        self.addCleanup(shutil.rmtree, workspace.parent, True)
        self.addCleanup(shutil.rmtree, rec.evidence_dir(workspace), True)
        return workspace

    def execute(self):
        workspace = self.prepare()
        with mock.patch.object(rec.subprocess, "run", side_effect=AssertionError("no live invocation")):
            rec.run(workspace, "mock")
        path, record = rec.compare(workspace)
        return workspace, path, record

    @staticmethod
    def event(command, **fields):
        return json.dumps({"type": "item.completed", "item": {
            "type": "command_execution", "command": command, **fields}})

    def test_all_three_packs_match_but_mock_never_passes(self):
        for name in ("empirical", "modeling", "hybrid"):
            with self.subTest(pack=name):
                self.use_pack(name)
                workspace, path, record = self.execute()
                self.assertTrue(all(q["verdict"] == "match" for q in record["quantities"]))
                self.assertEqual(record["overall"], "fail")
                self.assertEqual(record["reasons"], ["contains_mock"])
                self.assertEqual(record["isolation"], "audited")
                self.assertTrue(record["audit_clean"])
                self.assertIn("synthetic fixture", record["things_a_referee_should_know"])
                self.assertEqual(record["spec_sha256"], rec.sha(self.spec_path))
                self.assertEqual(record["results_sha256"], rec.sha(workspace / "RESULTS.json"))
                with self.assertRaisesRegex(ValueError, "mock_record"):
                    rec.check(path, self.pack)
                rec.validate(record, "reconstruction_record_v1.json")

    def test_fixtures_have_rerunnable_independent_computations(self):
        for name in ("empirical", "modeling", "hybrid"):
            self.use_pack(name)
            workspace = self.prepare()
            shutil.copyfile(self.pack / "mock/compute.py", workspace / "compute.py")
            subprocess.run(["python3.11", "-B", "compute.py"], cwd=workspace, check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertEqual(rec.read_json(workspace / "RESULTS.json"), rec.read_json(self.pack / "mock/RESULTS.json"))

    def test_seeded_wrong_published_value(self):
        publication = rec.read_json(self.pack / "published.json")
        publication["values"]["difference"] = {"value": 8.9, "display": "8.9000"}
        rec.write_json(self.pack / "published.json", publication)
        _, _, record = self.execute()
        self.assertEqual(record["quantities"][0]["verdict"], "mismatch")
        self.assertEqual(record["overall"], "fail")
        self.assertIn("difference: mismatch", record["reasons"])

    def test_non_primary_match_and_missing_quantities(self):
        readings = rec.read_json(self.pack / "mock/RESULTS.json")
        readings[0]["value"] = 9.25
        rec.write_json(self.pack / "mock/RESULTS.json", readings)
        _, _, record = self.execute()
        self.assertEqual(record["quantities"][0]["verdict"], "match_non_primary")
        self.assertIn("difference: match_non_primary", record["reasons"])
        for rows in ([], [dict(readings[0], value=None, ci_low=None, ci_high=None)]):
            rec.write_json(self.pack / "mock/RESULTS.json", rows)
            _, _, record = self.execute()
            self.assertEqual(record["quantities"][0]["verdict"], "not_computed")

    def test_prepare_never_copies_values_spec_or_context(self):
        workspace = self.prepare()
        self.assertEqual({p.name for p in workspace.iterdir()}, {"input_001.csv", "input_002.md", "BRIEF.md"})
        brief = (workspace / "BRIEF.md").read_text()
        for forbidden in ("8.3333", "paper_value", "published.json", self.spec["id"], str(self.pack)):
            self.assertNotIn(forbidden, brief)
        self.assertIn(self.spec["quantities"][0]["definition"], brief)
        self.assertEqual((workspace / "input_001.csv").read_bytes(), (self.pack / "panel.csv").read_bytes())
        self.assertTrue((rec.evidence_dir(workspace) / "workspace.json").is_file())
        self.assertEqual(rec.context_markers(workspace), [])

    def test_value_leak_and_wrong_hash_refuse_without_leaving_workspace(self):
        for leak in ("8.3333", "8.333333333333334"):
            self.use_pack("empirical")
            source = self.pack / "protocol.md"
            source.write_text(source.read_text() + "\nExpected: " + leak)
            self.spec["inputs"][1]["sha256"] = rec.sha(source)
            with self.assertRaisesRegex(ValueError, "value_leak_suspected.*protocol.md.*difference"):
                self.prepare()
        self.use_pack("empirical")
        self.spec["inputs"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "input_hash_mismatch"):
            self.prepare()

    def test_display_precision_grouping_and_numeric_boundaries(self):
        source = self.pack / "protocol.md"
        publication = {"values": {"difference": {"value": 1234.56789, "display": "1,234.57 units"}}}
        rec.write_json(self.pack / "published.json", publication)
        for literal in ("1,234.57", "1234.57"):
            source.write_text("Data contain " + literal + " units.\n")
            self.spec["inputs"][1]["sha256"] = rec.sha(source)
            with self.assertRaisesRegex(ValueError, "value_leak_suspected"):
                self.prepare()
        source.write_text("Data contain 91234.570 units.\n")
        self.spec["inputs"][1]["sha256"] = rec.sha(source)
        self.prepare()

    def test_exact_large_counts_keep_integer_precision(self):
        count = 2**53 + 1
        rec.write_json(self.pack / "published.json", {"count": count})
        paper = rec.published(self.pack, {"path":"published.json", "key":"count"})["value"]
        self.assertTrue(rec.matches(count, paper, "exact"))
        self.assertFalse(rec.matches(count - 1, paper, "exact"))

    def test_context_markers_refuse_prepare_and_later_launch(self):
        for marker in (".git", "AGENTS.md", "CLAUDE.md"):
            path = self.base / marker
            path.write_text("context")
            with mock.patch.object(rec.tempfile, "tempdir", str(self.base)):
                with self.assertRaisesRegex(ValueError, "refused_context_contamination"):
                    self.prepare()
            path.unlink()
        workspace = self.prepare()
        (workspace.parent / "AGENTS.md").write_text("late context")
        with self.assertRaisesRegex(ValueError, "refused_context_contamination"):
            rec.run(workspace, "mock")

    def test_same_vendor_and_backend_override_refuse(self):
        self.spec["reconstructor"]["vendor"] = self.spec["author_vendor"]
        workspace = self.prepare()
        with mock.patch.object(rec.subprocess, "run") as child:
            with self.assertRaisesRegex(ValueError, "refused_same_vendor"):
                rec.run(workspace, "mock")
            with self.assertRaisesRegex(ValueError, "backend differs"):
                rec.run(workspace, "claude")
            child.assert_not_called()

    def test_fixture_event_logs_fail_audit_and_comparison(self):
        for name in ("outside", "web", "git"):
            with self.subTest(log=name):
                shutil.copyfile(FIXTURES / f"events/{name}.jsonl", self.pack / "mock/events.jsonl")
                workspace, _, record = self.execute()
                self.assertFalse(record["audit_clean"])
                self.assertIn("audit_not_clean", record["reasons"])
                self.assertEqual(record["overall"], "fail")
                self.assertFalse(rec.audit_log((self.pack / "mock/events.jsonl").read_text(), workspace)["audit_clean"])

    def test_shell_wrapper_is_refused_in_claude_bash_input(self):
        # The Codex harness adds one wrapper round an argument list. The Claude harness adds
        # none, and a real shell expands a typed wrapper's argument before the inner shell runs.
        workspace = self.base / "workspace"
        workspace.mkdir()

        def claude(command):
            return json.dumps([{"type": "assistant", "message": {"content": [
                {"type": "tool_use", "name": "Bash", "input": {"command": command}}]}}])

        hidden = ("bash -c \"cat > notes.txt <<'EOF'\n$(cat /etc/passwd)\nEOF\"",
                  "bash -c \"cat > notes.txt <<'EOF'\n`cat /etc/passwd`\nEOF\"",
                  "/bin/zsh -lc \"cat > notes.txt <<'EOF'\n$HOME\nEOF\"",
                  "bash -lc 'python3.11 compute.py'", "/bin/zsh -lc 'cat BRIEF.md'")
        for command in hidden:
            with self.subTest(command=command):
                self.assertFalse(rec.audit_log(claude(command), workspace)["audit_clean"])
        self.assertTrue(rec.audit_log(claude("python3.11 compute.py"), workspace)["audit_clean"])
        self.assertTrue(rec.audit_log(self.event("/bin/zsh -lc 'python3.11 compute.py'"), workspace)["audit_clean"])

    def test_audit_checks_shell_wrappers_nested_paths_tools_and_unknown_items(self):
        workspace = self.base / "workspace"
        workspace.mkdir()
        (workspace / "link").symlink_to(self.base / "outside")
        bad = ("cat ../answer", "cat /etc/passwd", "cat ~/answer", "cat $HOME/answer", "cat</etc/passwd",
               "cat link/answer", "cat data > ../answer", "ls && git status", "curl https://example.invalid",
               "bash -lc 'ls; cat /etc/passwd'", "python3.11 -c 'print(1)'", "sh ./outside-reader.sh",
               "env git log", "cd subdir; cat ../../answer", "grep -f/etc/passwd data")
        bad += ("/outside/bash -lc 'ls'", "../bash -lc 'ls'", "command git log", "builtin git status", "X=local git log")
        for command in bad:
            with self.subTest(command=command):
                self.assertFalse(rec.audit_log(self.event(command), workspace)["audit_clean"])
        for command in ("cat ./input.csv", "python3.11 compute.py", "ls; cat input.csv > copy.csv"):
            with self.subTest(command=command):
                self.assertTrue(rec.audit_log(self.event(command), workspace)["audit_clean"])
        self.assertFalse(rec.audit_log(self.event("ls", cwd=str(self.base)), workspace)["audit_clean"])
        for kind in ("web_search", "mcp_tool_call", "file_change", "surprise", "turn.failed"):
            self.assertFalse(rec.audit_log(json.dumps({"type": kind}), workspace)["audit_clean"])
        for raw in ("", "not json", "[]", '{"type":"item.completed"}'):
            self.assertFalse(rec.audit_log(raw, workspace)["audit_clean"])

    def test_one_harness_shell_wrapper_preserves_the_command_grammar(self):
        commands = ("bash -lc 'python3.11 compute.py'", "bash -lc ls",
                    "/bin/zsh -lc 'cat BRIEF.md'", "/bin/bash -lc 'shasum -a 256 input_001.csv'",
                    '''/bin/zsh -lc "printf '%s\\n' 'x = a / b' > compute.py"''',
                    "python3.11 compute.py")
        for command in commands:
            with self.subTest(command=command):
                audit = rec.audit_log(self.event(command), self.base)
                self.assertTrue(audit["audit_clean"], audit["violations"])
                self.assertEqual(audit["commands"], [command])
        for shell in ("sh", "bash", "zsh", "/bin/sh", "/bin/bash", "/bin/zsh",
                      "/usr/bin/sh", "/usr/bin/bash", "/usr/bin/zsh"):
            for flag in ("-c", "-lc"):
                command = rec.shlex.join([shell, flag, "cat BRIEF.md"])
                with self.subTest(shell=shell, flag=flag):
                    audit = rec.audit_log(self.event(command), self.base)
                    self.assertTrue(audit["audit_clean"], audit["violations"])

    def test_other_or_nested_shell_wrappers_fail_closed(self):
        commands = ("bash", "bash -lc", "bash -lc ls extra", "bash -l -c ls", "bash -cl ls",
                    "bash -xc ls", "bash --command ls", "bash -lc ''", "bash -lc 'zsh -c ls'",
                    "env bash -lc ls", "exec bash -lc ls", "bash -lc 'env python3 compute.py'",
                    "bash -lc 'exec python3 compute.py'", "bash -lc 'bash -lc ls'")
        for command in commands:
            with self.subTest(command=command):
                self.assertFalse(rec.audit_log(self.event(command), self.base)["audit_clean"])

    def test_argv_builders_have_required_isolation_flags(self):
        workspace = self.base / "workspace"
        argv = rec.codex_argv(workspace, self.base / "last.txt")
        self.assertEqual(argv[argv.index("--sandbox")+1], "workspace-write")
        self.assertIn("sandbox_workspace_write.network_access=false", argv)
        self.assertIn('web_search="disabled"', argv)
        self.assertFalse(any("model" in x or "effort" in x for x in argv))
        self.assertEqual(argv[-1], "-")
        self.assertFalse(Path(argv[argv.index("-o")+1]).is_relative_to(workspace))
        argv = rec.claude_argv("sonnet")
        self.assertEqual(argv[argv.index("--model")+1], "sonnet")
        self.assertEqual(json.loads(argv[argv.index("--mcp-config")+1]), {"mcpServers": {}})
        self.assertIn("--strict-mcp-config", argv)
        self.assertEqual(set(argv[argv.index("--tools")+1].split(",")), {"Read", "Write", "Edit", "Bash"})

    def live_stub(self, backend, *, wrong=False, events=None, results=None, isolation_evidence=None):
        self.spec["reconstructor"] = {"backend": backend}
        self.spec["author_vendor"] = "anthropic" if backend == "codex" else "openai"
        if backend == "claude":
            self.spec["reconstructor"]["model_alias"] = "sonnet"
        workspace = self.prepare()
        supplied_events = events
        def child(argv, **kwargs):
            self.assertEqual(kwargs["input"], (workspace / "BRIEF.md").read_bytes())
            self.assertNotIn("stdin", kwargs)
            self.assertEqual(kwargs["timeout"], rec.TIMEOUT)
            self.assertEqual(kwargs["cwd"], workspace)
            self.assertEqual(kwargs["env"]["GIT_CEILING_DIRECTORIES"], str(workspace.parent))
            for name in ("RESULTS.json", "REPORT.md", "compute.py"):
                shutil.copyfile(self.pack / "mock" / name, workspace / name)
            if wrong:
                readings = rec.read_json(workspace / "RESULTS.json")
                for row in readings:
                    row["value"] = 9.25
                rec.write_json(workspace / "RESULTS.json", readings)
            if backend == "codex":
                events = "\n".join((self.event("/bin/zsh -lc 'python3.11 compute.py'"),
                                    self.event('''/bin/zsh -lc "cat 'BRIEF.md'"''')))
                Path(argv[argv.index("-o")+1]).write_text("complete")
            else:
                events = json.dumps([{"type":"system", "subtype":"init"},
                    {"type":"assistant", "message":{"content":[{"type":"tool_use", "name":"Bash",
                    "input":{"command":"python3.11 compute.py"}}]}}, {"type":"result", "is_error":False}])
            if results is not None:
                (workspace / "RESULTS.json").write_text(results)
            return subprocess.CompletedProcess(argv, 0, (supplied_events or events).encode(), b"")
        with mock.patch.object(rec.subprocess, "run", side_effect=child) as invocation:
            executed = rec.run(workspace, backend, isolation_evidence)
            invocation.assert_called_once()
        return workspace, executed

    def test_stdin_for_both_backends_and_non_mock_bound_record(self):
        for backend in ("codex", "claude"):
            with self.subTest(backend=backend):
                workspace, executed = self.live_stub(backend)
                self.assertFalse(executed["contains_mock"])
                path, record = rec.compare(workspace)
                self.assertEqual(record["overall"], "advisory_pass")
                before = path.read_bytes()
                with self.assertRaisesRegex(ValueError, "advisory_only"):
                    rec.check(path, self.pack)
                self.assertTrue(rec.check(path, self.pack, allow_advisory=True))
                self.assertEqual(before, path.read_bytes())

    def test_stale_publication_input_and_output_are_refused(self):
        for target in ("published.json", "panel.csv", "RESULTS.json", "REPORT.md", "events.jsonl", "spec.json", "compute.py"):
            with self.subTest(target=target):
                self.use_pack("empirical")
                workspace, _ = self.live_stub("codex")
                path, _ = rec.compare(workspace)
                changed = (self.pack / target if target in ("published.json", "panel.csv", "spec.json") else
                           rec.evidence_dir(workspace) / target if target == "events.jsonl" else rec.evidence_dir(workspace) / "artifacts" / target)
                changed.write_bytes(changed.read_bytes() + b"\n ")
                with self.assertRaisesRegex(ValueError, "stale_record"):
                    rec.check(path, self.pack)

    def test_forged_pass_does_not_clear_mismatch(self):
        workspace, _ = self.live_stub("codex", wrong=True)
        path, record = rec.compare(workspace)
        self.assertEqual(record["overall"], "fail")
        with self.assertRaisesRegex(ValueError, "reconstruction_failed"):
            rec.check(path, self.pack)
        record.update(overall="pass", isolation="enforced_container", reasons=[])
        rec.write_json(path, record)
        with self.assertRaisesRegex(ValueError, "stale_record"):
            rec.check(path, self.pack)

    def test_timeout_or_failed_execution_never_passes(self):
        for side_effect in (subprocess.TimeoutExpired(["codex"], 1, output=b""), OSError("missing executable")):
            self.spec["reconstructor"] = {"backend":"codex"}
            self.spec["author_vendor"] = "anthropic"
            workspace = self.prepare()
            with mock.patch.object(rec.subprocess, "run", side_effect=side_effect):
                executed = rec.run(workspace, "codex")
            self.assertFalse(executed["audit"]["audit_clean"])
            _, record = rec.compare(workspace)
            self.assertEqual(record["quantities"][0]["verdict"], "not_computed")
            self.assertEqual(record["overall"], "fail")

    def test_invalid_specs_and_readings_refuse(self):
        original = copy.deepcopy(self.spec)
        for change in (lambda s: s["quantities"].append(copy.deepcopy(s["quantities"][0])),
                       lambda s: s["quantities"][0].update(tolerance={"abs":-1,"rel":0}),
                       lambda s: s.update(level="R4"),
                       lambda s: s.update(reconstructor={"backend":"claude", "model_alias":"sonnet-123"})):
            self.spec = copy.deepcopy(original)
            change(self.spec)
            with self.assertRaises(ValueError):
                self.prepare()
        self.spec = original
        for change in (lambda r: r[1].update(primary=True), lambda r: r[0].update(script="../hidden.py"),
                       lambda r: r[0].update(value=True), lambda r: r[0].update(id="unknown")):
            rows = rec.read_json(FIXTURES / "empirical/mock/RESULTS.json")
            change(rows)
            rec.write_json(self.pack / "mock/RESULTS.json", rows)
            workspace = self.prepare()
            rec.run(workspace, "mock")
            path, record = rec.compare(workspace)
            self.assertTrue(path.is_file())
            self.assertEqual(record["overall"], "fail")
            self.assertTrue(any(r.startswith("malformed_results:") for r in record["reasons"]))

    def test_run_is_single_use_and_vendor_provenance_cannot_be_relabelled(self):
        workspace, path, _ = self.execute()
        with self.assertRaisesRegex(ValueError, "fresh prepared workspace"):
            rec.run(workspace, "mock")
        meta = rec.read_json(rec.evidence_dir(workspace) / "workspace.json")
        meta["run"]["contains_mock"] = False
        rec.write_json(rec.evidence_dir(workspace) / "workspace.json", meta)
        with self.assertRaisesRegex(ValueError, "stale_record"):
            rec.check(path, self.pack)

    def test_metadata_and_claude_network_tool_audit(self):
        self.assertEqual(rec.backend_metadata('{"model":"runtime-family","effort":"configured"}'),
                         {"resolved_model":"runtime-family", "effort":"configured"})
        self.assertEqual(rec.backend_metadata('{}'), {"resolved_model":None, "effort":None})
        for name in ("WebSearch", "WebFetch", "mcp__search", "Read", "Write"):
            event = {"type":"assistant", "message":{"content":[{"type":"tool_use", "name":name,
                      "input":{"file_path":"/outside/answer"}}]}}
            self.assertFalse(rec.audit_log(json.dumps([event]), self.base)["audit_clean"])

    def test_cli_prepare_run_compare_check_without_live_calls(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(rec.main(["prepare", "--spec", str(self.spec_path), "--root", str(self.pack)]), 0)
        workspace = Path(json.loads(output.getvalue())["workspace"])
        self.addCleanup(shutil.rmtree, workspace.parent, True)
        self.addCleanup(shutil.rmtree, rec.evidence_dir(workspace), True)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(rec.main(["run", "--workspace", str(workspace), "--backend", "mock"]), 0)
            self.assertEqual(rec.main(["compare", "--workspace", str(workspace)]), 1)
            self.assertEqual(rec.main(["check", "--record", str(rec.evidence_dir(workspace) / "record.json"), "--root", str(self.pack)]), 1)

    def test_review_numeric_leaks_and_unsigned_magnitudes(self):
        for value, display, leak in ((8.333333333333334, "8.3333", "8.3333."),
                                     (1.05, "1.05", "1.05x"),
                                     (8.333333333333334, "8.3333", "v8.3333"),
                                     (-8.333333333333334, "-8.3333", "8.3333."),
                                     (-8.333333333333334, "-8.3333", "-8.3333."),
                                     (8.333333333333334, "8.3333", "1,8.3333,2")):
            with self.subTest(leak=leak, value=value):
                rec.write_json(self.pack / "published.json", {"values": {"difference": {"value": value, "display": display}}})
                source = self.pack / "protocol.md"
                source.write_text("An answer: " + leak)
                self.spec["inputs"][1]["sha256"] = rec.sha(source)
                with self.assertRaisesRegex(ValueError, "value_leak_suspected"):
                    self.prepare()

    def test_spec_text_is_scanned_but_static_template_text_is_excluded(self):
        for field in ("id", "definition", "unit"):
            with self.subTest(field=field):
                original = self.spec["quantities"][0][field]
                self.spec["quantities"][0][field] = "Answer v8.3333."
                with self.assertRaisesRegex(ValueError, "value_leak_suspected.*" + field):
                    self.prepare()
                self.spec["quantities"][0][field] = original
        template = self.base / "template.md"
        template.write_text(rec.TEMPLATE.read_text() + "\nAnswer 8.3333.")
        with mock.patch.object(rec, "TEMPLATE", template):
            workspace = self.prepare()
        self.assertIn("Answer 8.3333.", (workspace / "BRIEF.md").read_text())

    def test_kernel_brief_numbers_do_not_trigger_leak_scan(self):
        for name in ("empirical", "modeling", "hybrid"):
            for value in (3, 7, 14, 256, 3.11):
                with self.subTest(pack=name, value=value):
                    self.use_pack(name)
                    publication = {"values": {q["id"]: value for q in self.spec["quantities"]}}
                    rec.write_json(self.pack / "published.json", publication)
                    if name == "empirical" and value == 7:
                        # The shipped panel really contains 7. Preserve that refusal;
                        # use a leak-free temporary copy to exercise brief rendering.
                        with self.assertRaisesRegex(ValueError, "value_leak_suspected.*panel.csv"):
                            self.prepare()
                        source = self.pack / "panel.csv"
                        source.write_text(source.read_text().replace("b,control,7\n", "b,control,8\n"))
                        self.spec["inputs"][0]["sha256"] = rec.sha(source)
                    for q in self.spec["quantities"]:
                        q["tolerance"] = {"abs": value, "rel": 0}
                    workspace = self.prepare()
                    brief = (workspace / "BRIEF.md").read_text()
                    for item in self.spec["inputs"]:
                        self.assertIn(item["sha256"], brief)

    def test_spec_definition_and_unit_numbers_still_refuse_prepare(self):
        for value in (3, 7, 14, 256, 3.11):
            for field in ("definition", "unit"):
                with self.subTest(value=value, field=field):
                    self.use_pack("hybrid")
                    rec.write_json(self.pack / "published.json", {
                        "values": {q["id"]: value for q in self.spec["quantities"]}})
                    self.spec["quantities"][0][field] = f"Answer v{value}."
                    with self.assertRaisesRegex(ValueError, "value_leak_suspected.*" + field):
                        self.prepare()

    def test_spec_filename_suffix_in_rendered_brief_is_scanned(self):
        self.use_pack("hybrid")
        rec.write_json(self.pack / "published.json", {
            "values": {q["id"]: 7 for q in self.spec["quantities"]}})
        (self.pack / "estimate.csv").rename(self.pack / "estimate.7")
        self.spec["inputs"][0]["path"] = "estimate.7"
        with self.assertRaisesRegex(ValueError, "value_leak_suspected.*BRIEF.md"):
            self.prepare()

    def test_hybrid_prepare_with_one_hundred_seeded_random_input_digests(self):
        self.use_pack("hybrid")
        rng = random.Random(0)
        originals = {i["path"]: (self.pack / i["path"]).read_bytes() for i in self.spec["inputs"]}
        seen = set()
        for trial in range(100):
            with self.subTest(trial=trial):
                for item in self.spec["inputs"]:
                    source = self.pack / item["path"]
                    # Whitespace varies the digest without changing frozen data values.
                    padding = "".join(rng.choices(" \t", k=128)).encode()
                    source.write_bytes(originals[item["path"]] + b"\n" + padding + b"\n")
                    item["sha256"] = rec.sha(source)
                digests = tuple(i["sha256"] for i in self.spec["inputs"])
                seen.add(digests)
                workspace = self.prepare()
                brief = (workspace / "BRIEF.md").read_text()
                for digest in digests:
                    self.assertIn(digest, brief)
        self.assertEqual(len(seen), 100)

    def test_pre_run_metadata_has_only_paths_hashes_and_pointers(self):
        workspace = self.prepare()
        evidence = rec.evidence_dir(workspace)
        self.assertFalse(evidence == workspace or evidence in workspace.parents)
        self.assertNotEqual(evidence.parent, workspace.parent)
        self.assertFalse((workspace.parent / "workspace.json").exists())
        meta = rec.read_json(evidence / "workspace.json")
        self.assertNotIn("spec", meta)
        self.assertNotIn("8.3333", json.dumps(meta))
        self.assertEqual(meta["paper_values"]["difference"], {
            "path": "published.json", "key": "/values/difference", "sha256": rec.sha(self.pack / "published.json")})
        self.assertEqual(meta["spec_path"], "spec.json")
        self.assertEqual(meta["interpreter"], str(Path(rec.sys.executable).resolve()))
        self.assertEqual(meta["inputs"][0]["source"], "panel.csv")
        for forbidden in ("value", "literals", "definition", "unit", "reconstructor", "author_vendor"):
            self.assertNotIn(forbidden, meta)
            self.assertNotIn(forbidden, meta["paper_values"]["difference"])

    def test_every_reported_command_audit_bypass_is_a_violation(self):
        workspace = self.base / "workspace"
        workspace.mkdir()
        commands = ("cat x#y ../workspace.json", "echo a#; git log", "{ git status; }", "! git log",
                    "caffeinate git log", "gtimeout 60 git log", "pip install pandas",
                    "python3 -m pip install numpy", "rsync -a host:dir .", "npm install x", "gh api user",
                    "python3 -Bc 'print(1)'", "python3 -c'print(1)'", "python3 <<< 'print(1)'",
                    "cat code.py | python3", "php -r 'echo 1;'", "osascript -e 'get name of current application'")
        for command in commands:
            for wrapped in (False, True):
                with self.subTest(command=command, wrapped=wrapped):
                    raw = rec.shlex.join(["/bin/zsh", "-lc", command]) if wrapped else command
                    audit = rec.audit_log(self.event(raw), workspace)
                    self.assertFalse(audit["audit_clean"])
                    self.assertTrue(audit["violations"])
                    self.assertTrue(any(command in v or "git" in v or "python3" in v for v in audit["violations"]))
        for command in ("ls\ngit log", "ls || git log", "cat code.py | python3 compute.py",
                        "python3 - < code.py", "python3 compute.py < input.csv",
                        "python3 -cprint(1)", "python3 ../compute.py", "cat sub/../input.csv",
                        "/bin/cat input.csv", "PYTHONPATH=local python3 compute.py",
                        "sort --compress-program=git input.csv", "cat <<EOF > compute.py\n$(git log)\nEOF\n"):
            with self.subTest(command=command):
                self.assertFalse(rec.audit_log(self.event(command), workspace)["audit_clean"])

    def test_compliant_file_writes_and_project_interpreters_pass_audit(self):
        workspace = self.base / "workspace"
        workspace.mkdir()
        interpreter = str(Path(rec.sys.executable).resolve())
        commands = ("cat > compute.py <<'PY'\nx = a / b\n# git log; /outside is program data\nPY\n",
                    "cat <<PY > compute.py\nx = a / b\nPY\npython3 compute.py",
                    "> compute.py <<'PY'\nx = a / b\nPY\n",
                    "printf '%s\\n' 'x = a / b' > compute.py",
                    "PYTHONHASHSEED=0 python3.11 compute.py",
                    "PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 compute.py",
                    rec.shlex.quote(interpreter) + " compute.py", "cat x#y", "ls\ncat input.csv",
                    "mkdir -p output; python3 compute.py > output/log.txt")
        for command in commands:
            with self.subTest(command=command):
                audit = rec.audit_log(self.event(command), workspace, interpreter)
                self.assertTrue(audit["audit_clean"], audit["violations"])
        other = "/not-recorded/python3"
        self.assertFalse(rec.audit_log(self.event(other + " compute.py"), workspace, interpreter)["audit_clean"])
        # Do inspect actual shell commands after the heredoc, while ignoring its body.
        bad = "cat > compute.py <<'PY'\ngit in_body_is_data\nPY\ngit log"
        self.assertFalse(rec.audit_log(self.event(bad), workspace, interpreter)["audit_clean"])
        bad = "cat <<'PY' > ../compute.py\nx = a / b\nPY"
        self.assertFalse(rec.audit_log(self.event(bad), workspace, interpreter)["audit_clean"])

    def test_claude_file_tool_paths_and_nonvacuous_work(self):
        workspace = self.base / "workspace"
        workspace.mkdir()
        (workspace / "escape").symlink_to(self.base / "outside")
        for tool in ("Read", "Write", "Edit"):
            for path, clean in (("compute.py", True), (str(workspace / "compute.py"), True),
                                ("../answer", False), ("/outside/answer", False), ("escape/answer", False),
                                (None, False)):
                with self.subTest(tool=tool, path=path):
                    event = {"type":"assistant", "message":{"content":[{"type":"tool_use", "name":tool,
                             "input":{"file_path":path}}]}}
                    audit = rec.audit_log(json.dumps([event]), workspace, require_work=True)
                    self.assertEqual(audit["audit_clean"], clean, audit["violations"])
        messages = json.dumps([{"type":"agent_message", "text":"Done"}, {"type":"turn.completed"}])
        self.assertIn("no_work_observed", rec.audit_log(messages, workspace, require_work=True)["violations"])
        workspace, executed = self.live_stub("codex", events=messages)
        self.assertIn("no_work_observed", executed["audit"]["violations"])
        _, record = rec.compare(workspace)
        self.assertEqual(record["overall"], "fail")

    def test_at_least_one_headline_is_required(self):
        for empty in (False, True):
            with self.subTest(empty=empty):
                if empty:
                    self.spec["quantities"] = []
                else:
                    for q in self.spec["quantities"]:
                        q["headline"] = False
                with self.assertRaises(ValueError):
                    self.prepare()

    def test_check_survives_workspace_deletion_and_uses_explicit_root(self):
        workspace, _ = self.live_stub("codex")
        path, record = rec.compare(workspace)
        self.assertEqual(record["overall"], "advisory_pass")
        shutil.rmtree(workspace.parent)
        self.assertTrue(rec.check(path, self.pack, allow_advisory=True))
        with self.assertRaisesRegex(ValueError, "advisory_only"):
            rec.check(path, self.pack)
        other_root = self.base / "other-root"
        shutil.copytree(self.pack, other_root)
        self.assertTrue(rec.check(path, other_root, allow_advisory=True))
        publication = rec.read_json(other_root / "published.json")
        publication["values"]["difference"]["value"] = 9.25
        rec.write_json(other_root / "published.json", publication)
        with self.assertRaisesRegex(ValueError, "stale_record"):
            rec.check(path, other_root, allow_advisory=True)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(rec.main(["check", "--record", str(path), "--root", str(self.pack)]), 1)
            self.assertIn("advisory_only", error.getvalue())
            self.assertEqual(rec.main(["check", "--record", str(path), "--root", str(self.pack), "--allow-advisory"]), 0)

    def test_isolation_evidence_is_retained_without_claiming_confinement(self):
        source = self.base / "isolation.json"
        rec.write_json(source, {"isolation":"enforced_container", "profile":"future-lane"})
        workspace, executed = self.live_stub("codex", isolation_evidence=source)
        self.assertEqual(executed["isolation"], "audited")
        evidence = executed["isolation_evidence"]
        self.assertEqual(evidence["sha256"], rec.sha(source))
        self.assertEqual(Path(evidence["path"]).read_bytes(), source.read_bytes())
        path, record = rec.compare(workspace)
        self.assertEqual(record["overall"], "advisory_pass")
        self.assertTrue(rec.check(path, self.pack, allow_advisory=True))
        Path(evidence["path"]).write_text("changed")
        with self.assertRaisesRegex(ValueError, "stale_record"):
            rec.check(path, self.pack, allow_advisory=True)

    def test_malformed_results_always_persist_a_failing_record(self):
        examples = ("not json", "{}", '[{"id":[]}]', '[NaN]', '"\\udcff"',
                    json.dumps([dict(rec.read_json(self.pack / "mock/RESULTS.json")[0], script="absent.py")]))
        for text in examples:
            with self.subTest(text=text):
                workspace, _ = self.live_stub("codex", results=text)
                path, record = rec.compare(workspace)
                self.assertTrue(path.is_file())
                self.assertEqual(record["overall"], "fail")
                self.assertTrue(any(r.startswith("malformed_results:") for r in record["reasons"]))
                with self.assertRaisesRegex(ValueError, "reconstruction_failed"):
                    rec.check(path, self.pack, allow_advisory=True)

    def test_malformed_results_modified_after_run_still_write_a_record(self):
        workspace, _ = self.live_stub("codex")
        (workspace / "RESULTS.json").write_text("broken json")
        path, record = rec.compare(workspace)
        self.assertTrue(path.is_file())
        self.assertEqual(record["overall"], "fail")
        self.assertIn("stale_run_output: RESULTS.json", record["reasons"])
        self.assertTrue(any(r.startswith("malformed_results:") for r in record["reasons"]))

    def test_schema_reserves_pass_for_os_confinement(self):
        workspace, _ = self.live_stub("codex")
        _, record = rec.compare(workspace)
        record["overall"] = "pass"
        with self.assertRaises(ValueError):
            rec.validate(record, "reconstruction_record_v1.json")
        record["isolation"] = "enforced_container"
        rec.validate(record, "reconstruction_record_v1.json")

    def test_all_schema_patterns_are_anchored_and_isolation_is_explicit(self):
        patterns = []
        def walk(node):
            if isinstance(node, dict):
                if "pattern" in node:
                    patterns.append(node["pattern"])
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)
        for name in ("reconstruction_spec_v1.json", "reconstruction_record_v1.json"):
            walk(rec.read_json(rec.SCHEMAS / name))
        self.assertTrue(patterns)
        for pattern in patterns:
            self.assertTrue(pattern.startswith("^") and pattern.endswith("$"), pattern)
        schema = rec.read_json(rec.SCHEMAS / "reconstruction_record_v1.json")
        self.assertEqual(schema["properties"]["isolation"]["enum"], ["audited", "enforced_container"])
        self.assertIn("advisory_pass", schema["properties"]["overall"]["enum"])


if __name__ == "__main__":
    unittest.main()
