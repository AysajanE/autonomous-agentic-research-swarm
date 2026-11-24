from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from m6_live_path_cases import LivePromptCases, PlannerPassCases, PromptCaptured, swarm
from golden.harness import GoldenRepo
from runtime_test_utils import REPO_ROOT, chdir, scaffold_runtime_repo

import integrity_audit
import quality_gates


class LivePromptTests(LivePromptCases, unittest.TestCase):
    def _assert_literal_context(self, *, gate: str, repair_context: str | None, literal: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = GoldenRepo.create(tmp)
            fixture.write_task("active", "T961", state="active", gates=[gate])
            with (
                mock.patch.object(swarm, "_execute_task", side_effect=PromptCaptured) as execute,
                self.assertRaises(PromptCaptured),
            ):
                fixture.run_task("T961", executor_backend="mock", repair_context=repair_context)
            self.assertIn(literal, execute.call_args.kwargs["prompt"])

    def test_literal_task_id_in_gate_is_preserved_before_executor(self) -> None:
        gate = "python scripts/noop_gate.py {task_id}"
        self._assert_literal_context(gate=gate, repair_context=None, literal=gate)

    def test_literal_context_keys_in_repair_context_are_preserved_before_executor(self) -> None:
        for key in ("stop_conditions", "task_id"):
            with self.subTest(key=key):
                text = "Repair note containing {" + key + "}"
                self._assert_literal_context(gate="python scripts/noop_gate.py", repair_context=text, literal=text)

    def test_unknown_template_placeholder_blocks_before_executor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = GoldenRepo.create(tmp)
            fixture.write_task("active", "T961", state="active", gates=["python scripts/noop_gate.py"])
            template = fixture.root / "docs/prompts/worker.md"
            template.write_text(template.read_text(encoding="utf-8") + "\n{unknown_runtime_field}\n", encoding="utf-8")
            with mock.patch.object(swarm, "_execute_task") as execute:
                code, summary = fixture.run_task("T961", executor_backend="mock")
            execute.assert_not_called()
            self.assertEqual(code, 1)
            self.assertIn("prompt_incomplete", summary["blocked_reasons"])
            manifest = json.loads((fixture.root / summary["run_manifest"]).read_text(encoding="utf-8"))
            self.assertIn("unresolved_context:unknown_runtime_field", manifest["executor"]["error"])

    def test_substitution_does_not_depend_on_context_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            template = Path(tmp) / "prompt.md"
            template.write_text("{gates}\n{repair_context}\n{task_id}\n", encoding="utf-8")
            context = {"gates": "gate {task_id}", "repair_context": "repair {stop_conditions}", "task_id": "T961", "stop_conditions": "halt"}
            expected = "gate {task_id}\nrepair {stop_conditions}\nT961\n"
            self.assertEqual(swarm.load_prompt(template, context), expected)
            self.assertEqual(swarm.load_prompt(template, dict(reversed(list(context.items())))), expected)


class LivePlannerPassTests(PlannerPassCases, unittest.TestCase):
    def test_unknown_pass_kind_or_live_research_mode_is_a_named_failure(self) -> None:
        for pass_kind, research_mode, expected in (
            ("unknown", "empirical", "planner_pass_kind_unsupported:'unknown'"),
            ("triage", "unknown", "planner_mode_unsupported:'unknown'"),
            ("launch", None, "planner_mode_unsupported:None"),
        ):
            for backend in ("claude", "mock"):
                if backend == "mock" and pass_kind != "unknown":
                    continue
                with self.subTest(pass_kind=pass_kind, research_mode=research_mode, backend=backend), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    scaffold_runtime_repo(root)
                    project = root / "contracts/project.yaml"
                    project.write_text("# Missing mode\n" if research_mode is None else f"mode: {research_mode}\n", encoding="utf-8")
                    with mock.patch.object(swarm.subprocess, "run") as run:
                        outcome = swarm._invoke_planner(
                            mode=pass_kind, context={"trigger_id": "T961"}, repo=root,
                            args=argparse.Namespace(planner_backend=backend),
                        )
                    run.assert_not_called()
                    self.assertEqual(outcome.returncode, 1)
                    self.assertTrue(outcome.stdout.startswith(expected), outcome.stdout)
                    self.assertEqual(outcome.proposals, [])

    def test_mock_planner_does_not_require_a_research_mode(self) -> None:
        for invalid_mode in ("unknown", "missing_mode", "missing_file"):
            with self.subTest(mode=invalid_mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                scaffold_runtime_repo(root)
                project = root / "contracts/project.yaml"
                if invalid_mode == "missing_file":
                    project.unlink()
                else:
                    project.write_text("# No research mode\n" if invalid_mode == "missing_mode" else "mode: unknown\n", encoding="utf-8")
                transcript = root / ".orchestrator/mock_planner/triage_T961.json"
                transcript.parent.mkdir(parents=True)
                transcript.write_text(json.dumps({"schema_version": swarm.MOCK_PLANNER_SCHEMA_VERSION, "proposals": [], "returncode": 0, "stdout": "mock result"}), encoding="utf-8")
                with mock.patch.object(swarm.subprocess, "run") as run:
                    outcome = swarm._invoke_planner(mode="triage", context={"trigger_id": "T961"}, repo=root, args=argparse.Namespace(planner_backend="mock"))
                run.assert_not_called()
                self.assertEqual(outcome.returncode, 0, outcome.stdout)
                self.assertEqual(outcome.stdout, "mock result")
                self.assertEqual(outcome.proposals, [])


class LiveInvocationTests(unittest.TestCase):
    def test_prompt_completeness_reports_each_missing_rule_and_source_token(self) -> None:
        contract = swarm.load_framework_contract(REPO_ROOT)
        task = swarm.load_task(REPO_ROOT / ".orchestrator/done/T060_analysis_str_figures_and_tables.md", contract)
        context = swarm._build_prompt_context(task, REPO_ROOT, None)
        required = [
            ("task_id", task.task_id),
            ("task_path", context["task_path"]),
            *(("allowed_path", path) for path in task.allowed_paths),
            *(("gate", command) for command in task.gates),
        ]
        complete = "\n".join(value for _, value in required)
        swarm._validate_executor_prompt(complete, task, context)
        for rule, value in required:
            with self.subTest(rule=rule, value=value), self.assertRaises(swarm.PromptIncompleteError) as caught:
                swarm._validate_executor_prompt(complete.replace(value, ""), task, context)
            self.assertIn(f"missing_{rule}:{value}", str(caught.exception))
        for key in context:
            with self.subTest(key=key), self.assertRaises(swarm.PromptIncompleteError) as caught:
                swarm._validate_executor_prompt(complete, task, context, charter="{" + key + "}")
            self.assertIn(f"unresolved_context:{key}", str(caught.exception))
        with self.assertRaisesRegex(swarm.PromptIncompleteError, "unresolved_context:unknown_field"):
            swarm._validate_executor_prompt(complete, task, context, template="{unknown_field}")

    def test_runtime_and_gate_loaders_agree_on_both_prompt_maps(self) -> None:
        runtime = swarm.load_framework_contract(REPO_ROOT)
        gates = quality_gates.load_framework_contract(REPO_ROOT)
        for name in ("prompt_templates", "prompt_charters"):
            self.assertEqual(
                {key: path.relative_to(REPO_ROOT).as_posix() for key, path in getattr(runtime, name).items()},
                getattr(gates, name),
            )

    def test_all_claude_argv_builders_use_valid_empty_mcp_config(self) -> None:
        with mock.patch.object(swarm, "_which_or_none", return_value="claude"):
            commands = (
                swarm._claude_planner_argv(REPO_ROOT),
                swarm._claude_referee_argv(REPO_ROOT),
                integrity_audit.claude_audit_argv(REPO_ROOT),
            )
        for argv in commands:
            with self.subTest(argv=argv):
                config = json.loads(argv[argv.index("--mcp-config") + 1])
                self.assertIsInstance(config.get("mcpServers"), dict)
                self.assertEqual(config["mcpServers"], {})

    def test_planner_prompt_contains_real_charter(self) -> None:
        with chdir(REPO_ROOT):
            prompt = swarm._render_planner_prompt(mode="empirical", context={})
        charter = (REPO_ROOT / "contracts/prompts/planner.md").read_text(encoding="utf-8").strip()
        self.assertIn(charter, prompt)

class RefereePromptContractTests(unittest.TestCase):
    def test_referee_reads_the_panel_prompt_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scaffold_runtime_repo(root)
            framework_path = root / "contracts/framework.json"
            framework = json.loads(framework_path.read_text(encoding="utf-8"))
            framework["prompt_charters"]["referee"] = "contracts/panel_prompt.md"
            framework["executors"]["referee_panel"][0]["prompt_path"] = "contracts/panel_prompt.md"
            framework_path.write_text(json.dumps(framework), encoding="utf-8")
            (root / "contracts/panel_prompt.md").write_text("# Panel-bound prompt", encoding="utf-8")
            with mock.patch.object(swarm, "_read_text", wraps=swarm._read_text) as read:
                prompt = swarm._render_referee_prompt(root, {})
            self.assertTrue(prompt.startswith("# Panel-bound prompt"))
            self.assertEqual(read.call_args.args[0], root / framework["executors"]["referee_panel"][0]["prompt_path"])

    def test_any_divergent_panel_member_blocks_the_gate_and_live_invocation(self) -> None:
        for index in (0, 1):
            with self.subTest(member=index), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                scaffold_runtime_repo(root)
                path = root / "contracts/framework.json"
                framework = json.loads(path.read_text(encoding="utf-8"))
                panel = framework["executors"]["referee_panel"]
                panel.append({**panel[0], "family": "other"})
                panel[index]["prompt_path"] = "docs/prompts/referee.md"
                path.write_text(json.dumps(framework), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, f"^referee_prompt_path_mismatch:{index}:"):
                    swarm._render_referee_prompt(root, {})
                with mock.patch.object(swarm.subprocess, "run") as run:
                    outcome = swarm._invoke_referee(context={}, repo=root, task_id="T961", backend="claude", referee_family="claude", timeout_seconds=1)
                run.assert_not_called()
                self.assertEqual(outcome.returncode, 1)
                self.assertTrue(outcome.stdout.startswith(f"referee_prompt_path_mismatch:{index}:"), outcome.stdout)
                with chdir(root):
                    gate = quality_gates.gate_framework_contract()
                self.assertFalse(gate.ok)
                self.assertTrue(any(f"referee_prompt_path_mismatch:{index}:" in failure for failure in gate.details["failures"]), gate.details)

    def test_contract_load_failures_become_referee_prompt_unreadable(self) -> None:
        for failure in ("missing_framework", "invalid_framework", "missing_pack"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                scaffold_runtime_repo(root)
                if failure == "invalid_framework":
                    (root / "contracts/framework.json").write_text("{", encoding="utf-8")
                else:
                    (root / ("contracts/pack.json" if failure == "missing_pack" else "contracts/framework.json")).unlink()
                with self.assertRaisesRegex(ValueError, "^referee_prompt_unreadable$"):
                    swarm._render_referee_prompt(root, {})

    def test_framework_accepts_the_pinned_charter_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scaffold_runtime_repo(root)
            with chdir(root):
                gate = quality_gates.gate_framework_contract()
            self.assertTrue(gate.ok, gate.details)

    def test_framework_rejects_absolute_charter_paths_for_every_role(self) -> None:
        for role in ("worker", "operator", "planner", "judge", "referee", "integrity_auditor"):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                scaffold_runtime_repo(root)
                path = root / "contracts/framework.json"
                framework = json.loads(path.read_text(encoding="utf-8"))
                framework["prompt_charters"][role] = str(root / framework["prompt_charters"][role])
                path.write_text(json.dumps(framework), encoding="utf-8")
                with chdir(root):
                    gate = quality_gates.gate_framework_contract()
                self.assertFalse(gate.ok)
                self.assertTrue(any(f"prompt_charter_path_not_repo_relative:{role}:" in failure for failure in gate.details["failures"]), gate.details)

    def test_framework_rejects_unpinned_charter_files_for_every_role(self) -> None:
        for role in ("worker", "operator", "planner", "judge", "referee", "integrity_auditor"):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                scaffold_runtime_repo(root)
                path = root / "contracts/framework.json"
                framework = json.loads(path.read_text(encoding="utf-8"))
                unpinned = f"contracts/unpinned_{role}.md"
                (root / unpinned).write_text((root / framework["prompt_charters"][role]).read_text(encoding="utf-8"), encoding="utf-8")
                framework["prompt_charters"][role] = unpinned
                if role == "referee":
                    framework["executors"]["referee_panel"][0]["prompt_path"] = unpinned
                path.write_text(json.dumps(framework), encoding="utf-8")
                with chdir(root):
                    gate = quality_gates.gate_framework_contract()
                self.assertFalse(gate.ok)
                self.assertTrue(any(f"prompt_charter_path_unpinned:{role}:" in failure for failure in gate.details["failures"]), gate.details)
