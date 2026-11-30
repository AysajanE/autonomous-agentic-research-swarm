from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import hashlib
from pathlib import Path
import re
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

    def test_blind_minimum_refuses_whole_plan_before_any_launch(self):
        original = copy.deepcopy(self.plan)
        for backend in ("claude", "grok"):
            for effort in (None, "low", "medium", "high"):
                self.plan = copy.deepcopy(original)
                seat = self.make_live(backend)
                if effort is None:
                    del seat["effort"]
                else:
                    seat["effort"] = effort
                with self.subTest(backend=backend, effort=effort), \
                        mock.patch.object(panel, "run_seat") as launch, \
                        self.assertRaisesRegex(ValueError, "effort_below_minimum"):
                    self.run_plan()
                launch.assert_not_called()
                self.assertFalse(self.out.exists())
        self.plan = copy.deepcopy(original)
        self.make_live("claude")["effort"] = "max"
        panel.validate_plan(self.plan)

    def test_effort_evidence_comes_from_claude_and_grok_tool_output(self):
        original = copy.deepcopy(self.plan)
        for backend in ("claude", "grok"):
            for reported, evidence in (("xhigh", "reported_match"), ("high", "reported_mismatch"),
                                       (None, "unreported")):
                self.plan = copy.deepcopy(original)
                self.make_live(backend)
                self.plan["out_dir"] = str(self.base / f"{backend}-{evidence}")
                self.out = Path(self.plan["out_dir"])
                if backend == "claude":
                    envelope = {"result": "```json\n" + json.dumps(self.report()) + "\n```"}
                else:
                    stream = [json.loads(line) for line in (FIXTURES / "grok_clean.jsonl").read_bytes().split(b"\n") if line]
                    envelope = stream[-1]
                if reported is not None:
                    envelope["reasoning_effort"] = reported
                envelope["usage"] = {"output_tokens_details": {"reasoning_tokens": 123}}
                if backend == "claude":
                    stub = mock.patch.object(panel.subprocess, "run", return_value=subprocess.CompletedProcess(
                        [], 0, json.dumps(envelope).encode(), b""))
                else:
                    raw = b"\n".join(json.dumps(event).encode() for event in stream) + b"\n"
                    stub = self.stub_grok(seat_output=raw)
                with self.subTest(backend=backend, evidence=evidence), stub:
                    self.assertEqual(self.run_plan(), 0)
                meta = panel.read_json(self.out / "editor/meta.json")
                self.assertEqual(meta["effort_requested"], "xhigh")
                self.assertEqual(meta["effort_reported"], reported)
                self.assertEqual(meta["reasoning_tokens"], 123)
                self.assertEqual(meta["effort_evidence"], evidence)
                summary = panel.summarize(self.out)
                self.assertEqual(summary["effort_seats"][0]["flags"],
                                 ["effort_below_request"] if evidence == "reported_mismatch" else [])
                self.assertEqual(summary["vendor_effort_counts"][panel.PROVIDERS[backend]],
                                 {"voting": {"like_for_like": int(evidence == "reported_match"),
                                             "not_like_for_like": int(evidence != "reported_match")},
                                  "excluded": {"like_for_like": 0, "not_like_for_like": 0}})

    def test_conflicting_effort_reports_never_select_a_single_value(self):
        cases = ([{"effort": "low"}, {"reasoning_effort": "xhigh"}],
                 [{"model_reasoning_effort": "xhigh"}, {"effort": "low"}],
                 [{"effort": "low", "reasoning_effort": "xhigh", "model_reasoning_effort": "low"}])
        self.make_live("grok")
        for index, fields in enumerate(cases):
            self.plan["out_dir"] = str(self.base / f"conflicting-{index}")
            self.out = Path(self.plan["out_dir"])
            stream = [json.loads(line) for line in (FIXTURES / "grok_clean.jsonl").read_bytes().split(b"\n") if line]
            for event, values in zip(stream, fields):
                event.update(values)
            raw = b"\n".join(json.dumps(event).encode() for event in stream) + b"\n"
            with self.subTest(fields=fields), self.stub_grok(seat_output=raw):
                self.assertEqual(self.run_plan(), 0)
                meta = panel.read_json(self.out / "editor/meta.json")
                self.assertEqual(meta["effort_evidence"], "reported_mismatch")
                self.assertEqual(meta["effort_reported_values"],
                                 ["xhigh", "low"] if index == 1 else ["low", "xhigh"])
                self.assertIsNone(meta["effort_reported"])
                self.assertEqual(panel.summarize(self.out)["effort_seats"][0]["flags"],
                                 ["effort_below_request"])

    def test_codex_effort_is_not_requestable_even_when_tool_reports_effort(self):
        self.make_live("codex")
        for reported in (None, "xhigh"):
            self.plan["out_dir"] = str(self.base / f"codex-{reported}")
            self.out = Path(self.plan["out_dir"])

            def child(argv, **kwargs):
                Path(argv[argv.index("-o") + 1]).write_text("```json\n" + json.dumps(self.report()) + "\n```")
                stream = [
                    {"type": "thread.started", "thread_id": "<THREAD>"},
                    {"type": "turn.started"},
                    {"type": "item.completed", "item": {"id": "<ITEM>", "type": "agent_message", "text": "ok"}},
                    {"type": "turn.completed", "usage": {"input_tokens": 19298, "cached_input_tokens": 0,
                     "cache_write_input_tokens": 0, "output_tokens": 5, "reasoning_output_tokens": 0}},
                ]
                if reported:
                    stream[-1]["model_reasoning_effort"] = reported
                return subprocess.CompletedProcess(argv, 0,
                    b"\n".join(json.dumps(event).encode() for event in stream) + b"\n", b"")

            with mock.patch.object(panel.subprocess, "run", side_effect=child):
                self.assertEqual(self.run_plan(), 0)
            meta = panel.read_json(self.out / "editor/meta.json")
            self.assertIsNone(meta["effort_requested"])
            self.assertEqual(meta["effort_reported"], reported)
            self.assertEqual(meta["reasoning_tokens"], 0)
            self.assertIs(type(meta["reasoning_tokens"]), int)
            self.assertEqual(meta["effort_evidence"], "unreported")
            summary = panel.summarize(self.out)
            self.assertEqual(summary["effort_seats"][0]["flags"], ["effort_not_requestable"])
            self.assertEqual(summary["vendor_effort_counts"]["openai"],
                             {"voting": {"like_for_like": 0, "not_like_for_like": 1},
                              "excluded": {"like_for_like": 0, "not_like_for_like": 0}})

    def test_effort_evidence_ignores_report_content_and_rejects_metadata_invention(self):
        self.make_live("claude")
        report = self.report()
        report["summary_for_authors"] += ' The manuscript quotes {"reasoning_effort":"xhigh"}.'
        raw = json.dumps({"result": "```json\n" + json.dumps(report) + "\n```",
                          "content": [{"effort": "xhigh", "usage": {"reasoning_tokens": 999}}]}).encode()
        with mock.patch.object(panel.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, raw, b"")):
            self.assertEqual(self.run_plan(), 0)
        path = self.out / "editor/meta.json"
        meta = panel.read_json(path)
        self.assertIsNone(meta["effort_reported"])
        self.assertIsNone(meta["reasoning_tokens"])
        self.assertEqual(meta["effort_evidence"], "unreported")
        meta.update(effort_reported="xhigh", effort_evidence="reported_match")
        panel.write_json(path, meta)
        with self.assertRaisesRegex(ValueError, "metadata mismatch: effort_reported"):
            panel.summarize(self.out)

    def test_grok_missing_authentication_refuses_before_even_version_call(self):
        self.make_live("grok")
        with mock.patch.object(Path, "home", return_value=self.base / "missing-home"), \
                mock.patch.object(panel.subprocess, "run") as version, \
                mock.patch.object(panel.subprocess, "Popen") as child:
            self.assertEqual(self.run_plan(), 1)
        version.assert_not_called()
        child.assert_not_called()
        meta = panel.read_json(self.out / "editor/meta.json")
        self.assertEqual(meta["status"], "refused_not_authenticated")
        self.assertIsNone(meta["effort_reported"])
        summary = panel.summarize(self.out)
        self.assertEqual(summary["vendor_effort_counts"]["xai"],
                         {"voting": {"like_for_like": 0, "not_like_for_like": 0},
                          "excluded": {"like_for_like": 0, "not_like_for_like": 1}})

    def test_refused_codex_seat_still_has_not_requestable_evidence(self):
        self.make_live("codex")["document_providers_allowed"] = []
        with mock.patch.object(panel.subprocess, "run") as child:
            self.assertEqual(self.run_plan(), 1)
        child.assert_not_called()
        meta = panel.read_json(self.out / "editor/meta.json")
        self.assertIsNone(meta["effort_requested"])
        self.assertIsNone(meta["effort_reported"])
        self.assertIsNone(meta["reasoning_tokens"])
        summary = panel.summarize(self.out)
        self.assertEqual(summary["effort_seats"][0]["flags"], ["effort_not_requestable"])
        self.assertEqual(summary["vendor_effort_counts"]["openai"],
                         {"voting": {"like_for_like": 0, "not_like_for_like": 0},
                          "excluded": {"like_for_like": 0, "not_like_for_like": 1}})

    def test_gemini_reasoning_usage_is_recorded_without_inventing_effort(self):
        venues = self.enable_gemini()
        response = panel.read_json(FIXTURES / "gemini_response.json")
        response["usageMetadata"]["thoughtsTokenCount"] = 42
        with mock.patch.object(panel, "VENUES", venues), \
                mock.patch.dict(panel.os.environ, {"GEMINI_API_KEY": "fixture-key"}), \
                mock.patch.object(panel.request, "urlopen") as call:
            call.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
            self.assertEqual(self.run_plan(), 0)
        meta = panel.read_json(self.out / "editor/meta.json")
        self.assertEqual(meta["reasoning_tokens"], 42)
        self.assertEqual(meta["effort_requested"], "high")
        self.assertIsNone(meta["effort_reported"])
        self.assertEqual(meta["effort_evidence"], "unreported")

    def test_grok_version_timeout_removes_its_isolated_home(self):
        self.make_live("grok")
        homes = []

        def timeout(argv, **kwargs):
            homes.append(Path(kwargs["env"]["GROK_HOME"]))
            self.assertTrue(homes[-1].is_dir())
            raise subprocess.TimeoutExpired(argv, 5)

        with self.stub_grok() as calls, mock.patch.object(panel.subprocess, "run", side_effect=timeout):
            self.assertEqual(self.run_plan(), 1)
        self.assertEqual(calls, [])
        self.assertEqual(len(homes), 1)
        self.assertFalse(homes[0].exists())
        self.assertTrue(panel.read_json(self.out / "editor/meta.json")["grok_home_removed"])

    def test_grok_isolated_homes_override_operator_environment_and_leave_no_contents(self):
        self.make_live("grok")
        with mock.patch.dict(panel.os.environ, {"GROK_HOME": "/operator/config", "GROK_AUTH_PATH": "/wrong/auth",
                                               "GROK_MEMORY": "1", "GROK_DISABLE_AUTOUPDATER": "0",
                                               "GROK_DISABLE_EXPERIMENTS": "0", "GROK_CONFIG": "/operator/settings",
                                               "GROK_SOMETHING_NEW": "private-setting", "XAI_API_BASE": "private-route"}), \
                self.stub_grok() as calls:
            removed = sorted(key for key in panel.os.environ if key.startswith(("GROK_", "XAI_")))
            self.assertEqual(self.run_plan(), 0)
        self.assertEqual(len(self.grok_homes), 3)  # Version, discovery, seat.
        meta = panel.read_json(self.out / "editor/meta.json")
        self.assertEqual(meta["host_configuration"], "isolated_home")
        self.assertTrue(meta["grok_home_removed"])
        self.assertEqual(meta["grok_environment_removed"], removed)
        self.assertEqual(meta["grok_probe"]["grok_environment_removed"], removed)
        self.assertEqual([argv[0] for argv, _, _ in calls], ["/fixture/grok", "/fixture/grok"])
        for value in ("private-setting", "private-route", "/operator/settings"):
            self.assertNotIn(value, json.dumps(meta))
        for directory in self.grok_homes:
            self.assertFalse(directory.exists())
            self.assertNotIn(str(directory), json.dumps(meta))
        self.assertFalse(any(path.name == "tool-created-config" for path in self.out.rglob("*")))

    def test_below_minimum_report_is_flagged_without_changing_votes(self):
        seat = {"backend": "claude", "effort": "high"}
        record = panel.effort_record(seat, b'{"effort":"high"}')
        self.assertEqual(record["effort_evidence"], "reported_match")
        flags = panel.effort_flags(seat, record, panel.read_json(panel.VENUES / "models.json"))
        self.assertEqual(flags, ["effort_below_request"])
        self.plan["seats"] = self.plan["seats"][:1]
        self.assertEqual(self.run_plan(), 0)
        rows, errors, inspected = panel.inspect_run(self.out)
        self.assertEqual(errors, [])
        inspected["effort_seats"][0].update(record, flags=flags)
        with mock.patch.object(panel, "inspect_run", return_value=(rows, errors, inspected)):
            summary = panel.summarize(self.out)
        self.assertEqual(summary["vendor_effort_counts"]["anthropic"],
                         {"voting": {"like_for_like": 0, "not_like_for_like": 1},
                          "excluded": {"like_for_like": 0, "not_like_for_like": 0}})
        self.assertEqual(summary["vendor_seat_counts"]["anthropic"], 1)
        self.assertEqual(summary["panel_probabilities"], rows[0]["decision_probabilities"])

    def test_failed_seat_effort_counts_are_excluded_from_voting(self):
        self.make_live("claude")
        raw = json.dumps({"result": "```json\n" + json.dumps(self.report()) + "\n```",
                          "effort": "xhigh"}).encode()
        with mock.patch.object(panel.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, raw, b"")):
            self.assertEqual(self.run_plan(), 1)
        summary = panel.summarize(self.out)
        self.assertEqual(summary["vendor_effort_counts"]["anthropic"],
                         {"voting": {"like_for_like": 0, "not_like_for_like": 0},
                          "excluded": {"like_for_like": 1, "not_like_for_like": 0}})
        self.assertEqual(summary["vendor_seat_counts"]["anthropic"], 0)
        self.assertEqual(summary["excluded_seats"][0]["reason"], "failed")

    def test_effort_contract_changelog_names_key_and_migration(self):
        entries = [line for line in (ROOT / "contracts/CHANGELOG.md").read_text().splitlines()
                   if line.startswith("- ") and "blind_seat_min_effort" in line]
        self.assertEqual(len(entries), 1)
        for text in ("Claude", "Grok", "xhigh", "effort_below_minimum", "effort_requested", "effort_reported",
                     "reasoning_tokens", "effort_evidence", "isolated", "run_predates_effort_contract"):
            self.assertIn(text, entries[0])

    def make_live(self, backend):
        self.plan["seats"] = self.plan["seats"][:1]
        seat = self.plan["seats"][0]
        seat["backend"] = backend
        seat["model_alias"] = panel.default_alias(backend)
        seat["document_providers_allowed"] = [panel.PROVIDERS[backend]]
        if backend in ("claude", "grok"):
            seat["effort"] = "xhigh"
        del seat["vendor"], seat["fixture"]
        return seat

    def test_stdin_timeout_empty_cwd_and_recording_for_both_backends(self):
        for backend in ("claude", "codex"):
            with self.subTest(backend=backend):
                if self.plan["seats"][0]["backend"] == "mock":
                    self.make_live(backend)
                self.plan["seats"][0]["backend"] = backend
                self.plan["seats"][0]["model_alias"] = panel.default_alias(backend)
                self.plan["seats"][0]["document_providers_allowed"] = [panel.PROVIDERS[backend]]
                if backend == "codex":
                    self.plan["seats"][0].pop("effort", None)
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
                self.assertEqual(meta["host_configuration"], "user_config_ignored" if backend == "codex" else "user_level_loaded")
                self.assertFalse(Path(meta["working_directory"]).exists())
                self.assertTrue(meta["json_parsed"] and meta["validated"])
                if backend == "codex":
                    self.assertTrue(meta["audit_clean"])
                else:
                    self.assertEqual(meta["cost_usd"], .02)

    def test_provider_refused_before_launch_other_seats_continue(self):
        seat = self.plan["seats"][0]
        seat.update(backend="codex", model_alias="default", document_providers_allowed=["anthropic"])
        del seat["vendor"], seat["fixture"]
        with mock.patch.object(panel.subprocess, "run", side_effect=AssertionError("must not launch")):
            self.assertEqual(self.run_plan(), 1)
        meta = panel.read_json(self.out / "editor/meta.json")
        self.assertEqual(meta["status"], "refused_provider_not_allowed")
        self.assertEqual(meta["isolation"], "unverified")
        self.assertNotIn("applied_settings", meta)
        self.assertFalse((self.out / "editor/report.json").exists())
        self.assertEqual(panel.read_json(self.out / "methods/meta.json")["status"], "completed")
        self.assertTrue(panel.inspect_run(self.out)[1])
        with self.assertRaisesRegex(ValueError, "invalid run"):
            panel.summarize(self.out, strict=True)

    def test_manifest_tampering_refuses_before_launch(self):
        venues = self.base / "venues"
        shutil.copytree(panel.VENUES, venues)
        for version in ("v1", "v2"):
            self.plan["instructions_version"] = version
            for path in (venues / "reviewer_instructions.md", venues / "reviewer_instructions_v2.md",
                         venues / "profiles/management_science.md", venues / "models.json"):
                with self.subTest(version=version, path=path.name):
                    original = path.read_bytes()
                    path.write_bytes(original + b"changed")
                    with mock.patch.object(panel, "VENUES", venues), mock.patch.object(panel.subprocess, "run") as child:
                        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                            self.run_plan()
                        child.assert_not_called()
                    path.write_bytes(original)
        self.assertFalse(self.out.exists())

    def test_plan_rejects_versions_duplicate_ids_traversal_and_bad_timeouts(self):
        for alias in ("example-model", "unlisted_alias", "example.model", "sonnet@latest", "--opus"):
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
        self.assertFalse(panel.audit_codex(inside, cwd)["audit_clean"])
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
                self.assertFalse(panel.audit_codex(self.command_event(command), cwd)["audit_clean"])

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
                    panel.summarize(self.out, strict=True)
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
        self.plan["seats"][0]["effort"] = "xhigh"
        self.plan["seats"][0]["model_alias"] = "sonnet"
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
        self.assertEqual(panel.summarize(self.out)["vendor_effort_counts"]["anthropic"],
                         {"voting": {"like_for_like": 0, "not_like_for_like": 0},
                          "excluded": {"like_for_like": 0, "not_like_for_like": 1}})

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
            panel.summarize(self.out, strict=True)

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
        self.assertNotIn("out_dir", panel.read_json(FIXTURES / "plan_mock.json"))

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
        for iteration in range(2):
            out = self.base / f"example-run-{iteration}"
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
        seat["effort"] = "xhigh"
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

    @contextlib.contextmanager
    def stub_grok(self, seat_fixture="grok_clean.jsonl", probe_fixture="grok_probe.jsonl", *, seat_output=None, stderr=b""):
        panel.GROK_PROBES.clear()
        calls = []
        owner = self
        home = self.base / "operator-home"
        auth = home / ".grok/auth.json"
        auth.parent.mkdir(parents=True, exist_ok=True)
        if not auth.exists():
            auth.write_text("fixture credential that the harness must never read")
        auth.chmod(0)
        self.grok_homes = []
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            owner.assertNotEqual(path, auth, "the harness opened the authentication file")
            return original_open(path, *args, **kwargs)

        def check_environment(env):
            owner.assertEqual(sorted(key for key in env if key.startswith(("GROK_", "XAI_"))),
                              sorted(["GROK_HOME", "GROK_AUTH_PATH", "GROK_MEMORY",
                                      "GROK_DISABLE_AUTOUPDATER", "GROK_DISABLE_EXPERIMENTS"]))
            directory = Path(env["GROK_HOME"])
            owner.assertTrue(directory.is_dir())
            owner.assertEqual(directory.stat().st_mode & 0o777, 0o700)
            owner.assertEqual(list(directory.iterdir()), [])
            owner.assertNotIn(directory, owner.grok_homes)
            owner.grok_homes.append(directory)
            owner.assertEqual(env["GROK_AUTH_PATH"], str(auth))
            for key, value in (("GROK_MEMORY", "0"), ("GROK_DISABLE_AUTOUPDATER", "1"),
                               ("GROK_DISABLE_EXPERIMENTS", "1")):
                owner.assertEqual(env[key], value)
            (directory / "tool-created-config").write_text("must be removed")

        class Process:
            def __init__(self, argv, **kwargs):
                self.returncode = 0
                self.terminated = False
                output = seat_output if calls and seat_output is not None else (FIXTURES / (probe_fixture if not calls else seat_fixture)).read_bytes()
                self.stdout = io.BytesIO(output)
                if calls:
                    kwargs["stderr"].write(stderr)
                calls.append((argv, kwargs, self))
                owner.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
                check_environment(kwargs["env"])
                owner.assertEqual(list(Path(kwargs["cwd"]).iterdir()), [])
                path = Path(argv[argv.index("--prompt-file") + 1])
                owner.assertTrue(path.is_absolute() and path.is_file())
                owner.assertFalse(path.is_relative_to(kwargs["cwd"]))
                owner.assertFalse(path.is_relative_to(owner.out))
                self.prompt_path = path
                self.prompt = path.read_text()
                if "Queue signals" in self.prompt:
                    events = [json.loads(line) for line in (owner.out / "invocations.jsonl").read_text().splitlines()]
                    owner.assertEqual([e["event"] for e in events], ["start"])
                    normalized = list(argv)
                    normalized[normalized.index("--prompt-file") + 1] = "<prompt-file>"
                    owner.assertEqual(events[0]["argv"], normalized)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def wait(self, **kwargs):
                return self.returncode

            def terminate(self):
                self.terminated = True
                self.returncode = -15

            def kill(self):
                self.returncode = -9

        version = subprocess.CompletedProcess([], 0, b"fixture-cli\n", b"")
        def version_call(argv, **kwargs):
            check_environment(kwargs["env"])
            return version

        with mock.patch.dict(panel.os.environ, {"GROK_BIN": "/fixture/grok"}), \
                mock.patch.object(Path, "home", return_value=home), \
                mock.patch.object(Path, "open", guarded_open), \
                mock.patch.object(panel.subprocess, "run", side_effect=version_call), \
                mock.patch.object(panel.subprocess, "Popen", side_effect=Process):
            yield calls
        self.assertTrue(all(not directory.exists() for directory in self.grok_homes))

    def enable_gemini(self):
        seat = self.make_live("gemini_api")
        seat.update(model_alias="example-model", effort="high")
        venues = self.base / "venues"
        shutil.copytree(panel.VENUES, venues)
        models = panel.read_json(venues / "models.json")
        models["gemini_api"]["aliases"] = ["example-model"]
        panel.write_json(venues / "models.json", models)
        manifest = panel.read_json(venues / "manifest.json")
        manifest["sha256"]["models.json"] = panel.sha((venues / "models.json").read_bytes())
        panel.write_json(venues / "manifest.json", manifest)
        return venues

    def test_new_builders_and_effort_mapping(self):
        models = panel.read_json(panel.VENUES / "models.json")
        codex = panel.codex_argv(self.base, self.base / "last.txt")
        self.assertIn("--ignore-user-config", codex)
        self.assertEqual([codex[i + 1] for i, arg in enumerate(codex) if arg == "--disable"],
                         models["codex"]["disable_features"])
        self.assertNotIn("--model", codex)
        self.assertNotIn("--effort", codex)
        self.assertEqual(panel.claude_argv("sonnet", "high")[-2:], ["--effort", "high"])
        grok = panel.grok_argv("fixture-grok", "/temporary/prompt", self.base, "medium", ["new_tool"])
        for flag in ("--verbatim", "--disable-web-search", "--no-subagents", "--no-plan"):
            self.assertIn(flag, grok)
        self.assertEqual(grok[grok.index("--sandbox") + 1], "read-only")
        self.assertEqual(grok[grok.index("--max-turns") + 1], "1")
        self.assertEqual(grok[grok.index("--reasoning-effort") + 1], "medium")
        self.assertNotIn("--model", grok)
        request = panel.gemini_request({"model_alias": "example-model", "effort": "xhigh"}, "prompt", "secret")
        self.assertEqual(request.get_method(), "POST")
        body = json.loads(request.data)
        self.assertNotIn("tools", body)
        self.assertEqual(body["generationConfig"]["thinkingConfig"]["thinkingLevel"], "XHIGH")
        self.assertNotIn("secret", request.full_url)
        self.assertNotIn("secret", request.data.decode())

    def test_plan_models_effort_and_optional_defaults(self):
        for backend in ("claude", "codex", "grok", "gemini_api"):
            plan = copy.deepcopy(self.plan)
            seat = plan["seats"][0]
            seat.update(backend=backend, model_alias=panel.default_alias(backend))
            del seat["fixture"], seat["vendor"]
            if backend in ("claude", "grok"):
                seat["effort"] = "xhigh"
            if backend == "gemini_api":
                with self.assertRaisesRegex(ValueError, "model_alias outside"):
                    panel.validate_plan(plan)
                continue
            panel.validate_plan(plan)
            seat["effort"] = "unlisted"
            with self.assertRaisesRegex(ValueError, "effort outside"):
                panel.validate_plan(plan)
            del seat["effort"], seat["model_alias"]
            if backend in ("claude", "grok"):
                with self.assertRaisesRegex(ValueError, "effort_below_minimum"):
                    panel.validate_plan(plan)
                seat["effort"] = "xhigh"
            panel.validate_plan(plan)
        self.plan["seats"][0].pop("model_alias")
        self.assertEqual(self.run_plan(), 0)
        self.assertEqual(panel.inspect_run(self.out)[1], [])

    def test_models_snapshot_binds_extended_codex_flags(self):
        self.make_live("codex")
        venues = self.base / "venues"
        shutil.copytree(panel.VENUES, venues)
        models = panel.read_json(venues / "models.json")
        models["codex"]["disable_features"].append("future_feature")
        panel.write_json(venues / "models.json", models)
        manifest = panel.read_json(venues / "manifest.json")
        manifest["sha256"]["models.json"] = panel.sha((venues / "models.json").read_bytes())
        panel.write_json(venues / "manifest.json", manifest)

        def child(argv, **kwargs):
            self.assertIn("future_feature", argv)
            Path(argv[argv.index("-o") + 1]).write_text("```json\n" + json.dumps(self.report()) + "\n```")
            return subprocess.CompletedProcess(argv, 0, b'{"type":"turn.completed"}\n', b"")

        with mock.patch.object(panel, "VENUES", venues), mock.patch.object(panel.subprocess, "run", side_effect=child):
            self.assertEqual(self.run_plan(), 0)
        # Current pack differs, but invocation validation uses the pinned run snapshot.
        self.assertEqual(panel.inspect_run(self.out)[1], [])
        self.assertIn("models.json", panel.summarize(self.out)["manifest_drift_files"])

    def test_grok_discovery_stream_metadata_and_journal(self):
        seat = self.make_live("grok")
        seat["effort"] = "xhigh"
        with self.stub_grok() as calls:
            self.assertEqual(self.run_plan(), 0)
        self.assertEqual(len(calls), 2)
        argv = calls[1][0]
        tools = argv[argv.index("--disallowed-tools") + 1].split(",")
        self.assertIn("future_tool", tools)
        self.assertTrue(set(panel.GROK_KNOWN_TOOLS).issubset(tools))
        self.assertEqual(argv[argv.index("--reasoning-effort") + 1], "xhigh")
        self.assertIn("Queue signals", calls[1][2].prompt)
        for _, _, proc in calls:
            self.assertFalse(proc.prompt_path.exists())
        meta = panel.read_json(self.out / "editor/meta.json")
        self.assertEqual(meta["isolation"], "enforced_no_tools")
        self.assertEqual(meta["host_configuration"], "isolated_home")
        self.assertTrue(meta["grok_home_removed"])
        self.assertEqual(meta["skills_count"], 2)
        self.assertEqual(meta["slash_commands_count"], 1)
        self.assertEqual(meta["mcp_servers"][0]["status"], "needs-auth")
        self.assertEqual(meta["resolved_models"], ["example-model"])
        self.assertEqual(meta["cost_usd"], .03)
        self.assertEqual(meta["probe_cost_usd"], .001)
        self.assertEqual(meta["usage"], {"input_tokens": 12, "output_tokens": 34})
        self.assertEqual(meta["effort"], "xhigh")
        self.assertEqual(meta["applied_settings"], {"model": None, "effort": "xhigh"})
        self.assertEqual(panel.read_json(self.out / "editor/report.json"), self.report())
        events = [json.loads(line) for line in (self.out / "invocations.jsonl").read_text().splitlines()]
        expected = list(argv)
        expected[expected.index("--prompt-file") + 1] = "<prompt-file>"
        self.assertEqual(events[0]["argv"], expected)
        self.assertEqual(panel.inspect_run(self.out)[1], [])
        events[0]["argv"].remove("--no-plan")
        (self.out / "invocations.jsonl").write_text("\n".join(json.dumps(e) for e in events))
        self.assertIn("launch builder", "; ".join(panel.inspect_run(self.out)[1]))

    def test_grok_refuses_unsafe_or_missing_init_and_unauthenticated(self):
        self.make_live("grok")
        cases = (("grok_tools_present.jsonl", "refused_tools_present"),
                 ("grok_mcp_connected.jsonl", "refused_mcp_connected"),
                 ("grok_no_init.jsonl", "refused_no_init_event"),
                 ("grok_not_authenticated.txt", "refused_not_authenticated"))
        for fixture, status in cases:
            self.plan["out_dir"] = str(self.base / status)
            self.out = Path(self.plan["out_dir"])
            with self.subTest(status=status), self.stub_grok(fixture) as calls:
                self.assertEqual(self.run_plan(), 1)
                self.assertEqual(len(calls), 2)
            meta = panel.read_json(self.out / "editor/meta.json")
            self.assertEqual(meta["status"], status)
            self.assertFalse((self.out / "editor/report.json").exists())
            self.assertEqual((self.out / "editor/report.md").read_text(), "")
            self.assertEqual(len((self.out / "invocations.jsonl").read_text().splitlines()), 2)
            if status in ("refused_tools_present", "refused_mcp_connected"):
                proc = calls[-1][2]
                self.assertTrue(proc.terminated)
                self.assertNotIn(b'"type": "result"', proc.stdout.getvalue()[:proc.stdout.tell()])
            if status == "refused_tools_present":
                self.assertEqual(meta["tools_present"], ["future_tool"])

    def test_grok_probe_not_authenticated_does_not_retry(self):
        self.make_live("grok")
        with self.stub_grok(probe_fixture="grok_not_authenticated.txt") as calls:
            self.assertEqual(self.run_plan(), 1)
            self.assertEqual(len(calls), 1)
        self.assertEqual(panel.read_json(self.out / "editor/meta.json")["status"], "refused_not_authenticated")

    def test_grok_probe_cached_per_binary_and_version(self):
        self.make_live("grok")
        with self.stub_grok() as calls:
            self.assertEqual(self.run_plan(), 0)
            self.plan["out_dir"] = str(self.base / "cached")
            self.out = Path(self.plan["out_dir"])
            self.assertEqual(self.run_plan(), 0)
            self.assertEqual(len(calls), 3)
            self.assertTrue(panel.read_json(self.out / "editor/meta.json")["probe_cache_hit"])
            self.assertEqual(panel.read_json(self.out / "editor/meta.json")["probe_cost_usd"], 0)
            with mock.patch.object(panel.subprocess, "run", return_value=
                                   subprocess.CompletedProcess([], 0, b"different-fixture-cli", b"")):
                # The fixture selector supplies a clean (empty-tool) probe on subsequent launches.
                self.plan["out_dir"] = str(self.base / "new-version")
                self.out = Path(self.plan["out_dir"])
                self.assertEqual(self.run_plan(), 0)
            self.assertEqual(len(calls), 5)
            self.assertFalse(panel.read_json(self.out / "editor/meta.json")["probe_cache_hit"])
            with mock.patch.dict(panel.os.environ, {"GROK_BIN": "/another/fixture-grok"}):
                self.plan["out_dir"] = str(self.base / "another-binary")
                self.out = Path(self.plan["out_dir"])
                self.assertEqual(self.run_plan(), 0)
            self.assertEqual(len(calls), 7)
            self.assertFalse(panel.read_json(self.out / "editor/meta.json")["probe_cache_hit"])

    def test_gemini_stubbed_response_and_key_never_recorded(self):
        venues = self.enable_gemini()
        secret = "fixture-secret-api-key"

        def urlopen(req, **kwargs):
            self.assertEqual(req.headers["X-goog-api-key"], secret)
            self.assertEqual(json.loads(req.data)["generationConfig"]["thinkingConfig"]["thinkingLevel"], "HIGH")
            self.assertNotIn("tools", json.loads(req.data))
            return io.BytesIO((FIXTURES / "gemini_response.json").read_bytes())

        with mock.patch.object(panel, "VENUES", venues), \
                mock.patch.dict(panel.os.environ, {"GEMINI_API_KEY": secret}), \
                mock.patch.object(panel.request, "urlopen", side_effect=urlopen) as call, \
                mock.patch.object(panel.subprocess, "run", side_effect=AssertionError("no CLI")):
            self.assertEqual(self.run_plan(), 0)
            call.assert_called_once()
            self.assertEqual(panel.inspect_run(self.out)[1], [])
        meta = panel.read_json(self.out / "editor/meta.json")
        self.assertEqual(meta["modelVersion"], "example-model")
        self.assertEqual(meta["usageMetadata"]["totalTokenCount"], 46)
        self.assertEqual(meta["isolation"], "enforced_no_tools")
        self.assertEqual(panel.read_json(self.out / "editor/report.json"), self.report())
        for path in self.out.rglob("*"):
            if path.is_file():
                self.assertNotIn(secret.encode(), path.read_bytes())
        journal = self.out / "invocations.jsonl"
        events = [json.loads(line) for line in journal.read_text().splitlines()]
        self.assertEqual(events[0]["argv"], ["gemini_api", "POST", panel.gemini_url("example-model")])
        events[0]["argv"][-1] = panel.gemini_url("another-example")
        journal.write_text("\n".join(json.dumps(e) for e in events))
        self.assertIn("launch builder", "; ".join(panel.inspect_run(self.out)[1]))

    def test_gemini_missing_key_and_http_error_are_recorded(self):
        venues = self.enable_gemini()
        with mock.patch.object(panel, "VENUES", venues):
            with mock.patch.dict(panel.os.environ, {}, clear=True), mock.patch.object(panel.request, "urlopen") as call:
                self.assertEqual(self.run_plan(), 1)
                call.assert_not_called()
            self.assertEqual(panel.read_json(self.out / "editor/meta.json")["status"], "refused_not_authenticated")
            self.plan["out_dir"] = str(self.base / "http-error")
            self.out = Path(self.plan["out_dir"])
            failure = panel.urlerror.HTTPError("https://example.invalid", 403, "secret must not be logged", {}, None)
            with mock.patch.dict(panel.os.environ, {"GEMINI_API_KEY": "secret"}), \
                    mock.patch.object(panel.request, "urlopen", side_effect=failure):
                panel.write_json(self.path, self.plan)
                stderr = io.StringIO()
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                    self.assertEqual(panel.main(["run", "--plan", str(self.path)]), 1)
                self.assertNotIn("Traceback", stderr.getvalue())
            meta = panel.read_json(self.out / "editor/meta.json")
            self.assertEqual(meta["status"], "failed")
            self.assertEqual(meta["error"], "Gemini HTTP error: 403")
            self.assertEqual(len((self.out / "invocations.jsonl").read_text().splitlines()), 2)
            self.assertFalse(Path(meta["working_directory"]).exists())

    def test_gemini_header_error_cannot_log_key(self):
        venues = self.enable_gemini()
        secret = "fixture-secret-with-invalid-header"
        with mock.patch.object(panel, "VENUES", venues), \
                mock.patch.dict(panel.os.environ, {"GEMINI_API_KEY": secret}), \
                mock.patch.object(panel.request, "urlopen", side_effect=ValueError(f"invalid header: {secret}")):
            self.assertEqual(self.run_plan(), 1)
        for path in self.out.rglob("*"):
            if path.is_file():
                self.assertNotIn(secret.encode(), path.read_bytes())
        self.assertEqual(panel.read_json(self.out / "editor/meta.json")["error"], "Gemini request failed")

    def test_provider_precedes_routing_and_new_vendors_are_checked(self):
        original = copy.deepcopy(self.plan)
        for backend in ("claude", "codex", "grok", "gemini_api"):
            self.plan = copy.deepcopy(original)
            if backend == "gemini_api":
                venues = self.enable_gemini()
            else:
                self.make_live(backend)
                venues = panel.VENUES
            self.plan["seats"][0]["document_providers_allowed"] = []
            self.plan["out_dir"] = str(self.base / backend)
            self.out = Path(self.plan["out_dir"])
            with self.subTest(backend=backend), mock.patch.object(panel, "VENUES", venues), \
                    mock.patch.dict(panel.os.environ,
                        {name: "override" for name in panel.ROUTING_OVERRIDES.get(backend, ())}), \
                    mock.patch.object(panel.subprocess, "run", side_effect=AssertionError("no CLI")), \
                    mock.patch.object(panel.request, "urlopen", side_effect=AssertionError("no network")):
                self.assertEqual(self.run_plan(), 1)
            self.assertEqual(panel.read_json(self.out / "editor/meta.json")["status"], "refused_provider_not_allowed")

    def test_four_vendors_each_have_one_vote_and_missing_vote(self):
        for vendor in ("xai", "google"):
            seat = copy.deepcopy(self.plan["seats"][0])
            seat.update(id=vendor, vendor=vendor, document_providers_allowed=[vendor])
            self.plan["seats"].append(seat)
        self.assertEqual(self.run_plan(), 0)
        summary = panel.summarize(self.out)
        self.assertEqual(summary["vendor_seat_counts"], {"anthropic": 2, "openai": 1, "xai": 1, "google": 1})
        self.assertEqual(summary["missing_vote"], [])
        for decision in panel.DECISIONS:
            self.assertAlmostEqual(summary["panel_probabilities"][decision],
                                   sum(row[decision] for row in summary["vendor_probabilities"].values()) / 4)
        self.plan["out_dir"] = str(self.base / "refused")
        self.out = Path(self.plan["out_dir"])
        self.plan["seats"][-1]["document_providers_allowed"] = []
        self.assertEqual(self.run_plan(), 1)
        summary = panel.summarize(self.out)
        self.assertEqual(summary["missing_vote"], ["google"])
        self.assertEqual(summary["vendor_seat_counts"]["google"], 0)
        self.assertFalse(summary["insufficient_vendors"])

    def test_partial_audit_failure_summary_and_strict_cli(self):
        seat = self.plan["seats"][0]
        seat.update(backend="codex", model_alias="default", document_providers_allowed=["openai"])
        del seat["fixture"], seat["vendor"]

        def child(argv, **kwargs):
            Path(argv[argv.index("-o") + 1]).write_text("```json\n" + json.dumps(self.report()) + "\n```")
            return subprocess.CompletedProcess(argv, 0, (FIXTURES / "codex_bash_wrapped.jsonl").read_bytes(), b"")

        with mock.patch.object(panel.subprocess, "run", side_effect=child):
            self.assertEqual(self.run_plan(), 1)
        summary = panel.summarize(self.out)
        self.assertEqual(len(summary["seats"]), 2)
        excluded = summary["excluded_seats"][0]
        self.assertEqual({key: excluded[key] for key in ("id", "vendor", "role", "reason")},
                         {"id": "editor", "vendor": "openai", "role": "department_editor", "reason": "failed_audit"})
        self.assertFalse(summary["insufficient_vendors"])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(panel.main(["validate", "--run-dir", str(self.out)]), 1)
            self.assertEqual(panel.main(["summarize", "--run-dir", str(self.out)]), 0)
            self.assertEqual(panel.main(["summarize", "--run-dir", str(self.out), "--strict"]), 1)

    def test_single_vendor_and_zero_valid_votes(self):
        self.plan["seats"] = self.plan["seats"][:2]
        self.assertEqual(self.run_plan(), 0)
        self.assertTrue(panel.summarize(self.out)["insufficient_vendors"])
        self.plan["out_dir"] = str(self.base / "none-valid")
        self.out = Path(self.plan["out_dir"])
        for seat in self.plan["seats"]:
            seat["document_providers_allowed"] = []
        self.assertEqual(self.run_plan(), 1)
        summary = panel.summarize(self.out)
        self.assertTrue(summary["insufficient_vendors"])
        self.assertEqual(summary["missing_vote"], ["anthropic"])
        self.assertTrue(all(value is None for value in summary["panel_probabilities"].values()))

    def test_no_commands_shell_wrappers_hash_detail_and_unknown_user(self):
        for name in ("codex_bash_wrapped.jsonl", "codex_zsh_wrapped.jsonl"):
            self.assertFalse(panel.audit_codex((FIXTURES / name).read_text(), self.base)["audit_clean"])
        audit = panel.audit_codex(self.command_event("cat x#y /etc/passwd"), self.base)
        self.assertTrue(any(v.get("path") == "/etc/passwd" for v in audit["audit_violations"]))
        audit = panel.audit_codex(self.command_event("cat ~nosuchuser/x"), self.base)
        self.assertFalse(audit["audit_clean"])
        self.assertTrue(any(v.get("path") == "~nosuchuser/x" for v in audit["audit_violations"]))
        self.make_live("codex")

        def child(argv, **kwargs):
            Path(argv[argv.index("-o") + 1]).write_text("```json\n" + json.dumps(self.report()) + "\n```")
            return subprocess.CompletedProcess(argv, 0, self.command_event("cat ~nosuchuser/x").encode(), b"")

        with mock.patch.object(panel.subprocess, "run", side_effect=child):
            self.assertEqual(self.run_plan(), 1)
        meta = panel.read_json(self.out / "editor/meta.json")
        self.assertEqual(meta["status"], "failed_audit")
        self.assertEqual(len((self.out / "invocations.jsonl").read_text().splitlines()), 2)
        self.assertFalse(Path(meta["working_directory"]).exists())
        self.plan["out_dir"] = str(self.base / "audit-error")
        self.out = Path(self.plan["out_dir"])
        with mock.patch.object(panel.subprocess, "run", side_effect=child), \
                mock.patch.object(panel, "audit_codex", side_effect=RuntimeError("fixture audit error")):
            self.assertEqual(self.run_plan(), 1)
        meta = panel.read_json(self.out / "editor/meta.json")
        self.assertEqual(meta["status"], "failed_audit")
        self.assertFalse(Path(meta["working_directory"]).exists())
        self.assertEqual(len((self.out / "invocations.jsonl").read_text().splitlines()), 2)

    def test_fixture_requires_out_dir(self):
        with self.assertRaisesRegex(ValueError, "requires --out-dir"):
            panel.run_plan(FIXTURES / "plan_mock.json")

    def test_gemini_unusable_responses_keep_raw_and_print_run_result(self):
        venues = self.enable_gemini()
        secret = "fixture-secret"
        partial = b'{"partial":"fixture-secret"'

        class IncompleteResponse(io.BytesIO):
            def read(self):
                raise panel.http.client.IncompleteRead(partial, 100)

        cases = [(name, io.BytesIO((FIXTURES / name).read_bytes()), (FIXTURES / name).read_bytes(), finish)
                 for name, finish in (("gemini_no_parts.json", "MAX_TOKENS"),
                                      ("gemini_no_content.json", "SAFETY"),
                                      ("gemini_non_object.json", None))]
        cases.append(("incomplete", IncompleteResponse(), partial.replace(secret.encode(), b"[redacted]"), None))
        for name, response, expected_raw, finish in cases:
            self.plan["out_dir"] = str(self.base / name)
            self.out = Path(self.plan["out_dir"])
            panel.write_json(self.path, self.plan)
            output, errors = io.StringIO(), io.StringIO()
            with self.subTest(response=name), mock.patch.object(panel, "VENUES", venues), \
                    mock.patch.dict(panel.os.environ, {"GEMINI_API_KEY": secret}), \
                    mock.patch.object(panel.request, "urlopen", return_value=response), \
                    contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                self.assertEqual(panel.main(["run", "--plan", str(self.path)]), 1)
            self.assertEqual(errors.getvalue(), "")
            result = json.loads(output.getvalue())
            self.assertEqual(result["seats"][0]["status"], "failed")
            meta = panel.read_json(self.out / "editor/meta.json")
            self.assertIn("provider_response_unusable", meta["error"])
            self.assertEqual(meta.get("finish_reason"), finish)
            if finish:
                self.assertIn(finish, meta["error"])
                self.assertEqual(meta["usageMetadata"], {"totalTokenCount": 12})
            self.assertEqual((self.out / "editor/raw.json").read_bytes(), expected_raw)
            self.assertFalse((self.out / "editor/report.json").exists())
            self.assertFalse(Path(meta["working_directory"]).exists())
            self.assertEqual(len((self.out / "invocations.jsonl").read_text().splitlines()), 2)

    def test_unexpected_backend_error_fails_only_its_seat_and_keeps_raw(self):
        original = panel.BACKENDS["mock"]["invoke"]
        failure = RuntimeError("fixture backend failure")
        failure.raw_output, failure.stderr_output = b"partial output", b"partial error"

        def invoke(seat, *args):
            if seat["id"] == "editor":
                raise failure
            return original(seat, *args)

        with mock.patch.dict(panel.BACKENDS["mock"], {"invoke": invoke}):
            self.assertEqual(self.run_plan(), 1)
        meta = panel.read_json(self.out / "editor/meta.json")
        self.assertEqual(meta["status"], "failed")
        self.assertEqual(meta["error"], "RuntimeError")
        self.assertEqual(meta["error_type"], "RuntimeError")
        self.assertEqual((self.out / "editor/raw.json").read_bytes(), b"partial output")
        self.assertEqual((self.out / "editor/stderr.txt").read_bytes(), b"partial error")
        self.assertEqual(panel.read_json(self.out / "methods/meta.json")["status"], "completed")
        self.assertEqual(len(panel.summarize(self.out)["seats"]), 2)
        self.assertFalse(Path(meta["working_directory"]).exists())
        events = [json.loads(line) for line in (self.out / "invocations.jsonl").read_text().splitlines()]
        self.assertEqual([e["event"] for e in events if e["seat"] == "editor"], ["start", "end"])

    def test_grok_authentication_phrase_in_json_is_report_text(self):
        self.make_live("grok")
        stream = [json.loads(line) for line in (FIXTURES / "grok_clean.jsonl").read_text().splitlines()]
        report = self.report()
        report["central_claim"] += ' The manuscript quotes "You are not authenticated." as a message.'
        result = next(event for event in stream if event["type"] == "result")
        result["result"] = "```json\n" + json.dumps(report) + "\n```"
        for failure in (False, True):
            result["is_error"] = failure
            self.plan["out_dir"] = str(self.base / f"quoted-{failure}")
            self.out = Path(self.plan["out_dir"])
            output = b"\n".join(json.dumps(event).encode() for event in stream)
            with self.subTest(failure=failure), self.stub_grok(seat_output=output):
                self.assertEqual(self.run_plan(), int(failure))
            meta = panel.read_json(self.out / "editor/meta.json")
            self.assertEqual(meta["status"], "failed" if failure else "completed")
            self.assertEqual((self.out / "editor/events.jsonl").read_bytes(), output)
            if not failure:
                self.assertEqual(panel.read_json(self.out / "editor/report.json"), report)
                self.assertEqual(panel.inspect_run(self.out)[1], [])

    def test_grok_authentication_phrase_on_stderr_refuses(self):
        self.make_live("grok")
        with self.stub_grok(stderr=b"You are not authenticated.\n"):
            self.assertEqual(self.run_plan(), 1)
        self.assertEqual(panel.read_json(self.out / "editor/meta.json")["status"], "refused_not_authenticated")

    def test_non_object_grok_event_is_invalid_without_crashing_cli(self):
        seat = self.plan["seats"][0]
        seat.update(backend="grok", model_alias="default", effort="xhigh", document_providers_allowed=["xai"])
        del seat["fixture"], seat["vendor"]
        with self.stub_grok():
            self.assertEqual(self.run_plan(parallel=1), 0)
        raw_path, meta_path = self.out / "editor/events.jsonl", self.out / "editor/meta.json"
        raw_path.write_bytes(raw_path.read_bytes().rstrip() + b"\n[]\n")
        meta = panel.read_json(meta_path)
        meta["output_sha256"] = panel.sha(raw_path.read_bytes())
        panel.write_json(meta_path, meta)
        journal = self.out / "invocations.jsonl"
        events = [json.loads(line) for line in journal.read_text().splitlines()]
        end = next(e for e in events if e["seat"] == "editor" and e["event"] == "end")
        end["output_sha256"] = meta["output_sha256"]
        journal.write_text("\n".join(json.dumps(event) for event in events))
        for command in ("validate", "summarize"):
            output, errors = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                self.assertEqual(panel.main([command, "--run-dir", str(self.out)]), 1)
            self.assertIn("Grok invalid_event", output.getvalue() + errors.getvalue())
            self.assertNotIn("Traceback", errors.getvalue())
        meta["status"], end["status"] = "failed", "failed"
        panel.write_json(meta_path, meta)
        journal.write_text("\n".join(json.dumps(event) for event in events))
        summary = panel.summarize(self.out)
        self.assertEqual(len(summary["seats"]), 2)
        self.assertEqual(summary["excluded_seats"][0]["reason"], "failed")
        self.assertIn("Grok invalid_event", "; ".join(summary["excluded_seats"][0]["details"]))

    def test_cli_default_aliases_and_codex_effort_cannot_be_allowlisted(self):
        models = panel.read_json(panel.VENUES / "models.json")
        self.assertEqual(models["codex"]["efforts"], [])
        for backend in ("codex", "grok"):
            plan = copy.deepcopy(self.plan)
            seat = plan["seats"][0]
            seat.update(backend=backend, model_alias="example-alias")
            del seat["fixture"], seat["vendor"]
            if backend == "grok":
                seat["effort"] = "high"
            models[backend]["aliases"].append("example-alias")
            with self.subTest(backend=backend), self.assertRaisesRegex(ValueError, "refused_model_alias_not_default"):
                panel.validate_plan(plan, models)
            if backend == "codex":
                seat.update(model_alias="default", effort="high")
                models[backend]["efforts"] = ["high"]
                with self.assertRaisesRegex(ValueError, "refused_effort_unsupported"):
                    panel.validate_plan(plan, models)

    def test_cli_applied_settings_are_taken_from_argv(self):
        original = copy.deepcopy(self.plan)
        for backend in ("claude", "codex"):
            self.plan = copy.deepcopy(original)
            seat = self.make_live(backend)
            if backend == "claude":
                seat["effort"] = "xhigh"
            self.plan["out_dir"] = str(self.base / backend)
            self.out = Path(self.plan["out_dir"])
            calls = []

            def child(argv, **kwargs):
                calls.append(argv)
                report = "```json\n" + json.dumps(self.report()) + "\n```"
                if backend == "claude":
                    raw = json.dumps({"result": report}).encode()
                else:
                    Path(argv[argv.index("-o") + 1]).write_text(report)
                    raw = b'{"type":"turn.completed"}\n'
                return subprocess.CompletedProcess(argv, 0, raw, b"")

            with self.subTest(backend=backend), mock.patch.object(panel.subprocess, "run", side_effect=child):
                self.assertEqual(self.run_plan(), 0)
            meta, argv = panel.read_json(self.out / "editor/meta.json"), calls[0]
            self.assertEqual(meta["applied_settings"]["model"], argv[argv.index("--model") + 1] if "--model" in argv else None)
            self.assertEqual(meta["applied_settings"]["effort"], argv[argv.index("--effort") + 1] if "--effort" in argv else None)
            self.assertEqual(meta["effort"], "xhigh" if backend == "claude" else None)

    def test_failed_codex_seats_with_commands_have_audited_isolation(self):
        self.make_live("codex")
        raw = self.command_event("bash -lc ls").encode()

        def child(argv, **kwargs):
            Path(argv[argv.index("-o") + 1]).write_text("```json\n" + json.dumps(self.report()) + "\n```")
            return subprocess.CompletedProcess(argv, 1, raw, b"fixture failure")

        for status in ("failed", "timed_out"):
            self.plan["out_dir"] = str(self.base / status)
            self.out = Path(self.plan["out_dir"])
            effect = child if status == "failed" else subprocess.TimeoutExpired("codex", 5, raw, b"timeout")
            with self.subTest(status=status), mock.patch.object(panel.subprocess, "run", side_effect=effect):
                self.assertEqual(self.run_plan(), 1)
            meta = panel.read_json(self.out / "editor/meta.json")
            self.assertEqual(meta["status"], status)
            self.assertFalse(meta["audit_clean"])
            self.assertEqual(meta["isolation"], "audited_read_only_sandbox")

    def test_completed_seat_integrity_mismatches_refuse_all_summaries(self):
        for mismatch in ("output_hash_mismatch", "report_hash_mismatch", "journal_binding_mismatch"):
            self.plan["out_dir"] = str(self.base / mismatch)
            self.out = Path(self.plan["out_dir"])
            self.assertEqual(self.run_plan(), 0)
            if mismatch != "journal_binding_mismatch":
                target = self.out / "editor" / ("raw.json" if mismatch == "output_hash_mismatch" else "report.json")
                target.write_bytes(target.read_bytes() + b" ")
            else:
                journal = self.out / "invocations.jsonl"
                events = [json.loads(line) for line in journal.read_text().splitlines()]
                next(e for e in events if e["seat"] == "editor" and e["event"] == "start")["prompt_sha256"] = "0" * 64
                journal.write_text("\n".join(json.dumps(event) for event in events))
            _, errors, evidence = panel.inspect_run(self.out)
            self.assertIn(mismatch, "; ".join(errors))
            self.assertEqual(evidence["excluded_seats"], [])
            for strict in (False, True):
                with self.subTest(mismatch=mismatch, strict=strict), \
                        self.assertRaisesRegex(ValueError, f"completed_seat_evidence_invalid.*{mismatch}"):
                    panel.summarize(self.out, strict=strict)
                output = io.StringIO()
                with contextlib.redirect_stderr(output):
                    self.assertEqual(panel.main(["summarize", "--run-dir", str(self.out), *(["--strict"] if strict else [])]), 1)
                self.assertIn(mismatch, output.getvalue())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(panel.main(["validate", "--run-dir", str(self.out)]), 1)
            self.assertFalse((self.out / "summary.json").exists())

    def test_frozen_v1_hash_and_verbatim_v2_reconstruction(self):
        v1 = (panel.VENUES / "reviewer_instructions.md").read_bytes()
        self.assertEqual(panel.sha(v1), "b17ed8f321e98c3d61b7a0dd4f4e8871d968bc7380a9d205f92806608ca1e670")
        role = (FIXTURES / "referee_modeling_role.md").read_bytes()
        changes = (FIXTURES / "referee_modeling_other_changes.md").read_bytes()
        old, new = re.fullmatch(rb'1\. Replace: "([^\n]+)"\n   With: "([^\n]+)"\n', changes).groups()
        self.assertEqual(v1.count(old), 1)
        self.assertEqual(v1.count(b"## Conduct\n"), 1)
        reconstructed = v1.replace(old, new).replace(b"## Conduct\n", role + b"\n## Conduct\n")
        v2 = (panel.VENUES / "reviewer_instructions_v2.md").read_bytes()
        self.assertEqual(v2, reconstructed)
        domain_end = v2.index(b"\n\n", v2.index(b"`referee_domain`."))
        self.assertEqual(v2[domain_end + 2:v2.index(b"## Conduct\n")], role + b"\n")
        manifest = panel.read_json(panel.VENUES / "manifest.json")["sha256"]
        self.assertEqual(manifest["reviewer_instructions.md"], panel.sha(v1))
        self.assertEqual(manifest["reviewer_instructions_v2.md"], panel.sha(v2))
        note = (panel.VENUES / "AUTHORING_NOTE_v2.md").read_text()
        self.assertIn(panel.sha(role), note)
        self.assertIn("2026-11-24", note)

    def test_new_runs_require_explicit_valid_instruction_version(self):
        for version in (None, "v3", "", 2):
            self.plan.pop("instructions_version", None)
            if version is not None:
                self.plan["instructions_version"] = version
            with self.subTest(version=version), mock.patch.object(panel.subprocess, "run") as child:
                with self.assertRaisesRegex(ValueError, "invalid plan.*instructions_version"):
                    self.run_plan()
                child.assert_not_called()
                self.assertFalse(self.out.exists())

    def test_modeling_role_requires_v2_and_seat_cannot_override_run_version(self):
        seat = self.plan["seats"][0]
        seat["role"] = "referee_modeling"
        with self.assertRaisesRegex(ValueError, "referee_modeling requires instructions_version v2"):
            self.run_plan()
        self.assertFalse(self.out.exists())
        self.plan["instructions_version"] = "v2"
        panel.validate_plan(self.plan)
        seat["instructions_version"] = "v1"
        with self.assertRaisesRegex(ValueError, "forbidden property"):
            panel.validate_plan(self.plan)

    def test_instruction_version_and_hash_are_bound_in_every_record(self):
        for version, filename in panel.INSTRUCTION_FILES.items():
            self.plan["instructions_version"] = version
            self.plan["out_dir"] = str(self.base / version)
            self.out = Path(self.plan["out_dir"])
            with self.subTest(version=version):
                self.assertEqual(self.run_plan(), 0)
                digest = panel.sha((panel.VENUES / filename).read_bytes())
                self.assertEqual(panel.read_json(self.out / "plan.json")["instructions_version"], version)
                summary = panel.summarize(self.out)
                records = [panel.read_json(self.out / "inputs.json"), summary]
                records.extend(panel.read_json(self.out / seat["id"] / "meta.json") for seat in self.plan["seats"])
                for record in records:
                    self.assertEqual(record["instructions_version"], version)
                    self.assertEqual(record["instruction_sha256"], digest)
                instructions = (panel.VENUES / filename).read_text()
                profile = (panel.VENUES / "profiles/management_science.md").read_text()
                for seat in self.plan["seats"]:
                    prompt = panel.build_prompt(instructions, profile, seat["role"], Path(seat["document"]).read_text())
                    meta = panel.read_json(self.out / seat["id"] / "meta.json")
                    self.assertEqual(meta["prompt_sha256"], panel.sha(prompt.encode()))

    def test_recorded_run_without_instruction_version_validates_as_v1(self):
        self.assertEqual(self.run_plan(), 0)
        for path in [self.out / "plan.json", self.out / "inputs.json",
                     *(self.out / seat["id"] / "meta.json" for seat in self.plan["seats"])]:
            record = panel.read_json(path)
            del record["instructions_version"]
            panel.write_json(path, record)
        for command in ("validate", "summarize"):
            output = io.StringIO()
            with self.subTest(command=command), contextlib.redirect_stdout(output):
                self.assertEqual(panel.main([command, "--run-dir", str(self.out)]), 0)
            result = json.loads(output.getvalue())
            self.assertEqual(result["instructions_version"], "v1")
            self.assertEqual(result["instruction_sha256"], "b17ed8f321e98c3d61b7a0dd4f4e8871d968bc7380a9d205f92806608ca1e670")
        self.assertEqual(len(panel.summarize(self.out, strict=True)["seats"]), 3)
        # Compatibility is read-only and never normalizes the saved plan in place.
        self.assertNotIn("instructions_version", panel.read_json(self.out / "plan.json"))
        with self.assertRaisesRegex(ValueError, "instructions_version"):
            panel.run_plan(self.out / "plan.json", out_dir=self.base / "new-run")

    def test_instruction_version_tampering_refuses_summary(self):
        for target in ("inputs.json", "editor/meta.json"):
            self.plan["out_dir"] = str(self.base / target.replace("/", "-"))
            self.out = Path(self.plan["out_dir"])
            self.assertEqual(self.run_plan(), 0)
            path = self.out / target
            record = panel.read_json(path)
            record["instructions_version"] = "v2"
            panel.write_json(path, record)
            for strict in (False, True):
                with self.subTest(target=target, strict=strict), self.assertRaisesRegex(ValueError, "instructions_version"):
                    panel.summarize(self.out, strict=strict)

    def assert_instruction_hash_refused(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(panel.main(["validate", "--run-dir", str(self.out)]), 1)
        self.assertIn("instructions_version_hash_mismatch", output.getvalue())
        for strict in (False, True):
            with self.subTest(strict=strict), self.assertRaisesRegex(ValueError, "instructions_version_hash_mismatch"):
                panel.summarize(self.out, strict=strict)

    def test_v2_recorded_run_cannot_lose_version_or_v1_be_relabelled_v2(self):
        for original, replacement in (("v2", None), ("v1", "v2"), ("v2", "v1")):
            self.plan["instructions_version"] = original
            self.out = self.base / f"{original}-as-{replacement}"
            self.plan["out_dir"] = str(self.out)
            self.assertEqual(self.run_plan(), 0)
            for path in [self.out / "plan.json", self.out / "inputs.json",
                         *(self.out / seat["id"] / "meta.json" for seat in self.plan["seats"])]:
                record = panel.read_json(path)
                if replacement is None:
                    del record["instructions_version"]
                else:
                    record["instructions_version"] = replacement
                panel.write_json(path, record)
            with self.subTest(original=original, replacement=replacement):
                self.assert_instruction_hash_refused()
                self.assertFalse((self.out / "summary.json").exists())

    def test_unknown_recorded_instruction_hash_is_a_run_refusal(self):
        self.assertEqual(self.run_plan(), 0)
        for path in [self.out / "inputs.json",
                     *(self.out / seat["id"] / "meta.json" for seat in self.plan["seats"])]:
            record = panel.read_json(path)
            record["instruction_sha256"] = "0" * 64
            panel.write_json(path, record)
        self.assert_instruction_hash_refused()

    def test_non_object_inputs_is_a_named_refusal(self):
        self.assertEqual(self.run_plan(), 0)
        for value in ([], None, 'inputs', 7, True):
            panel.write_json(self.out / 'inputs.json', value)
            for command, extra in (('validate', []), ('summarize', []), ('summarize', ['--strict'])):
                with self.subTest(value=value, command=command, extra=extra):
                    result = subprocess.run([panel.sys.executable, str(ROOT / 'scripts/venue_panel.py'),
                                             command, '--run-dir', str(self.out), *extra],
                                            capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('run inputs: instruction_record_not_object', result.stdout + result.stderr)
                    self.assertNotIn('Traceback', result.stderr)

    def test_failed_seat_instruction_hash_mismatch_is_a_run_refusal(self):
        self.assertEqual(self.run_plan(), 0)
        path = self.out / "editor/meta.json"
        meta = panel.read_json(path)
        meta["status"] = "failed"
        panel.write_json(path, meta)
        journal = self.out / "invocations.jsonl"
        events = [json.loads(line) for line in panel.event_lines(journal.read_bytes())]
        for event in events:
            if event["seat"] == "editor" and event["event"] == "end":
                event["status"] = "failed"
        journal.write_text("".join(json.dumps(event) + "\n" for event in events))
        self.assertEqual(panel.summarize(self.out)["excluded_seats"][0]["id"], "editor")
        for digest in ("0" * 64, panel.read_json(panel.VENUES / "manifest.json")["sha256"]["reviewer_instructions_v2.md"]):
            meta["instruction_sha256"] = digest
            panel.write_json(path, meta)
            with self.subTest(digest=digest):
                self.assert_instruction_hash_refused()

    def test_instruction_manifest_pin_change_refuses_recorded_run(self):
        self.plan["instructions_version"] = "v2"
        self.assertEqual(self.run_plan(), 0)
        venues = self.base / "venues"
        shutil.copytree(panel.VENUES, venues)
        path = venues / "reviewer_instructions_v2.md"
        path.write_bytes(path.read_bytes() + b"\nchanged\n")
        manifest = panel.read_json(venues / "manifest.json")
        manifest["sha256"][path.name] = panel.sha(path.read_bytes())
        panel.write_json(venues / "manifest.json", manifest)
        with mock.patch.object(panel, "VENUES", venues):
            self.assert_instruction_hash_refused()

    def test_v2_mode_fixture_plans_run_only_mock_seats(self):
        for mode in ("empirical", "modeling", "hybrid"):
            out = self.base / mode
            path = FIXTURES / f"plan_v2_{mode}.json"
            plan = panel.read_json(path)
            self.assertEqual(plan["instructions_version"], "v2")
            self.assertTrue(any(seat["role"] == "referee_modeling" for seat in plan["seats"]))
            self.assertTrue(all(seat["backend"] == "mock" for seat in plan["seats"]))
            with self.subTest(mode=mode), contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(panel.subprocess, "run", side_effect=AssertionError("no child")), \
                    mock.patch.object(panel.subprocess, "Popen", side_effect=AssertionError("no child")), \
                    mock.patch.object(panel.request, "urlopen", side_effect=AssertionError("no network")):
                self.assertEqual(panel.run_plan(path, out_dir=out), 0)
                self.assertEqual(panel.main(["validate", "--run-dir", str(out)]), 0)
                summary = panel.summarize(out, strict=True)
            self.assertEqual(summary["instructions_version"], "v2")
            self.assertEqual(summary["seats"][0]["role"], "referee_modeling")
            self.assertTrue(summary["contains_mock"])
            self.assertFalse(summary["live_run"])

    def test_claude_and_grok_xhigh_plan_and_launch_arguments(self):
        seats = []
        for backend in ("claude", "grok"):
            seat = copy.deepcopy(self.plan["seats"][0])
            seat.update(id=backend, backend=backend, model_alias=panel.default_alias(backend),
                        effort="xhigh", document_providers_allowed=[panel.PROVIDERS[backend]])
            del seat["fixture"], seat["vendor"]
            seats.append(seat)
        self.plan["seats"] = seats
        panel.validate_plan(self.plan)
        for seat in seats:
            backend = seat["backend"]
            self.plan["seats"] = [seat]
            self.plan["out_dir"] = str(self.base / backend)
            self.out = Path(self.plan["out_dir"])
            raw = json.dumps({"result": "```json\n" + json.dumps(self.report()) + "\n```"}).encode()
            stub = self.stub_grok() if backend == "grok" else mock.patch.object(
                panel.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, raw, b""))
            with self.subTest(backend=backend), stub:
                self.assertEqual(self.run_plan(), 0)
            events = [json.loads(line) for line in (self.out / "invocations.jsonl").read_bytes().split(b"\n") if line]
            argv = events[0]["argv"]
            flag = "--effort" if backend == "claude" else "--reasoning-effort"
            self.assertEqual(argv[argv.index(flag) + 1], "xhigh")
            meta = panel.read_json(self.out / backend / "meta.json")
            self.assertEqual(meta["applied_settings"]["effort"], "xhigh")
            self.assertEqual(meta["effort"], "xhigh")
            self.assertEqual(panel.inspect_run(self.out)[1], [])

    def test_unicode_separators_are_not_event_boundaries(self):
        original = copy.deepcopy(self.plan)
        for backend in ("grok", "codex"):
            self.plan = copy.deepcopy(original)
            self.make_live(backend)
            self.plan["out_dir"] = str(self.base / backend)
            self.out = Path(self.plan["out_dir"])
            raw = (FIXTURES / f"{backend}_unicode_separators.jsonl").read_bytes()
            self.assertIn(b"\xe2\x80\xa8", raw)

            def child(argv, **kwargs):
                Path(argv[argv.index("-o") + 1]).write_text("```json\n" + json.dumps(self.report()) + "\n```")
                return subprocess.CompletedProcess(argv, 0, raw, b"")

            stub = self.stub_grok(seat_output=raw) if backend == "grok" else mock.patch.object(
                panel.subprocess, "run", side_effect=child)
            with self.subTest(backend=backend), stub:
                self.assertEqual(self.run_plan(), 0)
            self.assertEqual(panel.inspect_run(self.out)[1], [])
            for strict in (False, True):
                self.assertEqual(len(panel.summarize(self.out, strict=strict)["seats"]), 1)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(panel.main(["validate", "--run-dir", str(self.out)]), 0)

    def test_metadata_status_cannot_exclude_a_journaled_completed_seat(self):
        self.assertEqual(self.run_plan(), 0)
        path = self.out / "editor/meta.json"
        meta = panel.read_json(path)
        meta["status"] = "failed"
        panel.write_json(path, meta)
        _, errors, evidence = panel.inspect_run(self.out)
        self.assertIn("metadata status differs from journal end status", "; ".join(errors))
        self.assertEqual(evidence["excluded_seats"], [])
        for strict in (False, True):
            with self.subTest(strict=strict), self.assertRaisesRegex(ValueError, "journal_binding_mismatch"):
                panel.summarize(self.out, strict=strict)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(panel.main(["summarize", "--run-dir", str(self.out), *(["--strict"] if strict else [])]), 1)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(panel.main(["validate", "--run-dir", str(self.out)]), 1)
        self.assertFalse((self.out / "summary.json").exists())

    def test_run_before_backend_registry_requires_rerun_with_named_reason(self):
        self.make_live("codex")

        def child(argv, **kwargs):
            Path(argv[argv.index("-o") + 1]).write_text("```json\n" + json.dumps(self.report()) + "\n```")
            return subprocess.CompletedProcess(argv, 0, b'{"type":"turn.completed"}\n', b"")

        with mock.patch.object(panel.subprocess, "run", side_effect=child):
            self.assertEqual(self.run_plan(), 0)
        historical = panel.read_json(FIXTURES / "before_backend_registry.json")
        for name in ("plan", "inputs"):
            path = self.out / f"{name}.json"
            record = panel.read_json(path)
            for key in historical[f"remove_{name}"]:
                del record[key]
            panel.write_json(path, record)
        path = self.out / "editor/meta.json"
        meta = panel.read_json(path)
        for key in historical["remove_metadata"]:
            del meta[key]
        meta.update(historical["metadata"])
        panel.write_json(path, meta)
        journal = self.out / "invocations.jsonl"
        events = [json.loads(line) for line in journal.read_bytes().split(b"\n") if line]
        events[0]["argv"] = [arg for arg in events[0]["argv"] if arg not in historical["remove_argv"]]
        journal.write_text("\n".join(json.dumps(event) for event in events) + "\n")
        _, errors, evidence = panel.inspect_run(self.out)
        self.assertEqual(len(errors), 1)
        self.assertIn("recorded_before_backend_registry", errors[0])
        self.assertNotIn("metadata mismatch", errors[0])
        self.assertEqual(evidence["excluded_seats"], [])
        for strict in (False, True):
            with self.subTest(strict=strict), self.assertRaisesRegex(ValueError, "recorded_before_backend_registry"):
                panel.summarize(self.out, strict=strict)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(panel.main(["validate", "--run-dir", str(self.out)]), 1)
        self.assertIn("recorded_before_backend_registry", output.getvalue())

    def test_grok_run_before_effort_contract_has_named_refusal(self):
        self.make_live("grok")
        with self.stub_grok():
            self.assertEqual(self.run_plan(), 0)
        historical = panel.read_json(FIXTURES / "before_effort_contract_grok.json")
        path = self.out / "editor/meta.json"
        original = panel.read_json(path)
        for configuration in (historical["host_configuration"], None):
            meta = dict(original)
            if configuration is None:
                del meta["host_configuration"]
            else:
                meta["host_configuration"] = configuration
            panel.write_json(path, meta)
            for strict in (False, True):
                with self.subTest(configuration=configuration, strict=strict), \
                        self.assertRaisesRegex(ValueError, "run_predates_effort_contract"):
                    panel.summarize(self.out, strict=strict)

    def test_run_without_snapshot_and_old_effort_has_named_refusal(self):
        historical = panel.read_json(FIXTURES / "before_effort_contract_no_snapshot.json")
        original = copy.deepcopy(self.plan)
        for backend in ("claude", "grok"):
            self.plan = copy.deepcopy(original)
            self.make_live(backend)
            self.plan["out_dir"] = str(self.base / f"old-{backend}")
            self.out = Path(self.plan["out_dir"])
            raw = json.dumps({"result": "```json\n" + json.dumps(self.report()) + "\n```"}).encode()
            stub = self.stub_grok() if backend == "grok" else mock.patch.object(
                panel.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, raw, b""))
            with stub:
                self.assertEqual(self.run_plan(), 0)
            path = self.out / "inputs.json"
            inputs = panel.read_json(path)
            for key in historical["remove_inputs"]:
                del inputs[key]
            panel.write_json(path, inputs)
            for effort in historical["efforts"]:
                plan = copy.deepcopy(self.plan)
                if effort is None:
                    del plan["seats"][0]["effort"]
                else:
                    plan["seats"][0]["effort"] = effort
                panel.write_json(self.out / "plan.json", plan)
                for strict in (False, True):
                    with self.subTest(backend=backend, effort=effort, strict=strict), \
                            self.assertRaisesRegex(ValueError, "run_predates_effort_contract"):
                        panel.summarize(self.out, strict=strict)

    def test_legacy_fixture_run_without_models_snapshot_uses_pinned_current(self):
        self.assertEqual(self.run_plan(), 0)
        inputs = panel.read_json(self.out / "inputs.json")
        del inputs["models_text"], inputs["models_sha256"]
        panel.write_json(self.out / "inputs.json", inputs)
        for seat in self.plan["seats"]:
            path = self.out / seat["id"] / "meta.json"
            meta = panel.read_json(path)
            del meta["models_sha256"]
            meta.pop("effort", None)
            panel.write_json(path, meta)
        for command in ("validate", "summarize"):
            output = io.StringIO()
            with self.subTest(command=command), contextlib.redirect_stdout(output):
                self.assertEqual(panel.main([command, "--run-dir", str(self.out)]), 0)
            result = json.loads(output.getvalue())
            self.assertEqual(result["models_snapshot"], "absent_used_current")
            self.assertFalse(result["manifest_drift"])
        self.assertEqual(len(panel.summarize(self.out)["seats"]), 3)
        venues = self.base / "venues"
        shutil.copytree(panel.VENUES, venues)
        path = venues / "models.json"
        path.write_bytes(path.read_bytes() + b" ")
        with mock.patch.object(panel, "VENUES", venues):
            self.assertIn("current models manifest mismatch", "; ".join(panel.inspect_run(self.out)[1]))
            with self.assertRaisesRegex(ValueError, "current models manifest mismatch"):
                panel.summarize(self.out)


class VenueProfileManifestTest(unittest.TestCase):
    def test_all_venue_profiles_keep_the_existing_shape(self):
        profiles = sorted(path for path in (panel.VENUES / "profiles").glob("*.md") if path.name != "SOURCES.md")
        pattern = r"(?:\A|\n\n)\*\*([^*\n]+)\*\*"
        expected = re.findall(pattern, (panel.VENUES / "profiles/management_science.md").read_text(encoding="utf-8"))
        self.assertEqual(len(expected), 5)
        self.assertEqual(len(profiles), 7)
        for path in profiles:
            with self.subTest(profile=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertTrue(300 <= len(text.split()) <= 600)
                lead_ins = re.findall(pattern, text)
                self.assertEqual(len(lead_ins), 5)
                self.assertEqual([lead_ins[i] for i in (0, 1, 3)], [expected[i] for i in (0, 1, 3)])
                self.assertRegex(lead_ins[2].lower(), r"\bprocess\b")
                self.assertTrue(lead_ins[4].startswith("Public figures"))

    def test_manifest_exactly_pins_all_profiles_models_and_instructions(self):
        paths = sorted((panel.VENUES / "profiles").glob("*.md"))
        pins = panel.read_json(panel.VENUES / "manifest.json")["sha256"]
        expected = {"models.json", *panel.INSTRUCTION_FILES.values(),
                    *(path.relative_to(panel.VENUES).as_posix() for path in paths)}
        self.assertEqual(set(pins), expected)
        for name, digest in pins.items():
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((panel.VENUES / name).read_bytes()).hexdigest(), digest)
        for path in paths:
            for version in panel.INSTRUCTION_FILES:
                with self.subTest(profile=path.name, version=version):
                    panel.checked_texts(path.stem, version)


if __name__ == "__main__":
    unittest.main()
