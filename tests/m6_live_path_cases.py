"""Live-prompt regressions shared by the unit and CI-visible golden tiers."""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from unittest import mock

from golden.harness import GoldenRepo, swarm
from runtime_test_utils import REPO_ROOT, chdir, scaffold_runtime_repo


class PromptCaptured(BaseException):
    """Stop at the executor boundary without calling a live backend."""


class PlannerPassCases:
    def _assert_live_planner_pass(self, pass_kind: str) -> None:
        policy = ast.parse(inspect.getsource(swarm._planner_proposal_authority_violations))
        allowlist = next(
            node.value for node in ast.walk(policy)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "allowed_keys" for target in node.targets)
        )
        allowed_actions = set(ast.literal_eval(allowlist))
        for research_mode in ("empirical", "modeling", "hybrid"):
            with self.subTest(pass_kind=pass_kind, research_mode=research_mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                scaffold_runtime_repo(root, mode=research_mode)
                relative_template = f"contracts/program_templates/{research_mode}.yaml"
                template = root / relative_template
                template.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(REPO_ROOT / relative_template, template)
                completed = subprocess.CompletedProcess(["claude"], 0, json.dumps({"result": '```json\n{"proposals": []}\n```', "modelUsage": {"fixture-resolved": {}}}), "")
                with (
                    mock.patch.dict(swarm.swarm_events._CLI_VERSIONS, {"claude": "fixture-cli"}),
                    mock.patch.object(swarm, "_which_or_none", return_value="claude"),
                    mock.patch("swarm._invoke_executor", return_value=completed) as run,
                ):
                    outcome = swarm._invoke_planner(
                        mode=pass_kind,
                        context={"trigger_id": "T961", "pass_kind": "untrusted context value"},
                        repo=root,
                        args=argparse.Namespace(planner_backend="claude"),
                    )
                    expected_argv = swarm._claude_planner_argv(root)
                self.assertEqual(outcome.returncode, 0, outcome.stdout)
                self.assertEqual(outcome.proposals, [])
                run.assert_called_once()
                self.assertEqual(run.call_args.kwargs["command"], expected_argv)
                self.assertEqual(run.call_args.kwargs["cwd"], root)
                prompt = run.call_args.kwargs["input_text"]
                self.assertIn(f"MODE: {research_mode}", prompt)
                self.assertIn(relative_template, prompt)
                self.assertIn(json.dumps(json.loads(template.read_text(encoding="utf-8")), indent=2, sort_keys=True), prompt)
                self.assertIn(f'"pass_kind": "{pass_kind}"', prompt)
                self.assertNotIn("untrusted context value", prompt)
                instructions = {
                    "launch": "Instantiate this exact mode-specific DAG; do not invent, omit, reorder, or rename program nodes.",
                    "triage": "Assess the named task or tasks only.",
                    "replan": "Use the supplied failure context.",
                }
                self.assertIn(instructions[pass_kind], prompt)
                for other, paragraph in instructions.items():
                    if other != pass_kind:
                        self.assertNotIn(paragraph, prompt)
                paragraph = prompt.split(f"CANONICAL PROGRAM TEMPLATE: {relative_template}\n", 1)[1].splitlines()[0]
                # Action identifiers are code-formatted in the pass paragraph.
                mentioned_actions = set(re.findall(r"`([a-z][a-z0-9_]*)`", paragraph))
                self.assertTrue(mentioned_actions, paragraph)
                self.assertLessEqual(mentioned_actions, allowed_actions)
                if pass_kind == "replan":
                    self.assertEqual(mentioned_actions, allowed_actions)
                    self.assertIn("There is no action to rewrite or retire an existing task.", paragraph)
                    self.assertIn("say so in your reasoning", paragraph)
                    self.assertIn("end with a precise question for the human instead of proposing it", paragraph)

    def test_live_triage_renders_project_mode_and_pass_kind(self) -> None:
        self._assert_live_planner_pass("triage")

    def test_live_launch_renders_project_mode_and_pass_kind(self) -> None:
        self._assert_live_planner_pass("launch")

    def test_live_replan_renders_project_mode_and_pass_kind(self) -> None:
        self._assert_live_planner_pass("replan")


class LivePromptCases:
    def _assert_real_task_prompt(self, filename: str, role: str) -> None:
        contract = swarm.load_framework_contract(REPO_ROOT)
        task = swarm.load_task(REPO_ROOT / ".orchestrator/done" / filename, contract)
        with tempfile.TemporaryDirectory() as tmp:
            fixture = GoldenRepo.create(tmp)
            root = fixture.root
            shutil.copyfile(REPO_ROOT / "contracts/framework.json", root / "contracts/framework.json")
            for template in ("worker", "operator"):
                shutil.copyfile(REPO_ROOT / f"docs/prompts/{template}.md", root / f"docs/prompts/{template}.md")
            task_path = root / task.path.relative_to(REPO_ROOT)
            shutil.copyfile(task.path, task_path)
            swarm._update_task_status_and_notes(task_path=task_path, new_state="active", note_line="Prompt fixture.")
            # Inspect the exact prompt delivered by run-task, using the real
            # contract/task. No scientific execution or release is attempted.
            with (
                chdir(root),
                mock.patch.dict(os.environ, {"SWARM_REPO_ROOT": str(root)}),
                mock.patch.object(swarm, "_REPO_ROOT_CACHE", None),
                mock.patch.object(swarm, "_effective_required_active_locks", return_value=[]),
                mock.patch.object(swarm, "_execute_task", side_effect=PromptCaptured) as execute,
                self.assertRaises(PromptCaptured),
            ):
                swarm.cmd_run_task(fixture.run_task_args(task.task_id, executor_backend="mock", force_deps=True))
            prompt = execute.call_args.kwargs["prompt"]
            for value in (task.task_id, task.path.relative_to(REPO_ROOT).as_posix(), *task.allowed_paths, *task.gates):
                self.assertIn(value, prompt)
            charter = (REPO_ROOT / f"contracts/prompts/{role}.md").read_text(encoding="utf-8").strip()
            heading = next(line for line in charter.splitlines() if line.startswith("# "))
            self.assertIn(heading, prompt)
            self.assertTrue(prompt.endswith(charter))
            self.assertLess(prompt.index("## Runtime context"), prompt.index(heading))
            context = swarm._build_prompt_context(swarm.load_task(task_path, swarm.load_framework_contract(root)), root, None)
            for key in context:
                self.assertNotIn("{" + key + "}", prompt)

    def test_real_worker_receives_assignment_and_charter(self) -> None:
        self._assert_real_task_prompt("T060_analysis_str_figures_and_tables.md", "worker")

    def test_real_operator_receives_assignment_and_charter(self) -> None:
        self._assert_real_task_prompt("T080_release_candidate_assembly.md", "operator")

    def test_placeholder_free_template_blocks_before_every_executor(self) -> None:
        for backend in ("mock", "codex"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmp:
                fixture = GoldenRepo.create(tmp)
                fixture.write_task("active", "T960", state="active", gates=["python scripts/noop_gate.py"])
                (fixture.root / "docs/prompts/worker.md").write_text("# Charter only\n", encoding="utf-8")
                with mock.patch.object(swarm, "_execute_task", return_value=swarm.ExecutorOutcome(0, "", 0.0, None, None)) as execute:
                    code, summary = fixture.run_task("T960", executor_backend=backend)
                execute.assert_not_called()
                self.assertEqual(code, 1)
                self.assertIn("prompt_incomplete", summary["blocked_reasons"])
                manifest = json.loads((fixture.root / summary["run_manifest"]).read_text(encoding="utf-8"))
                diagnostic = manifest["executor"]["error"]
                for rule in ("missing_task_id:T960", "missing_task_path:", "missing_allowed_path:", "missing_gate:python scripts/noop_gate.py"):
                    self.assertIn(rule, diagnostic)
                task = swarm.load_task(fixture.root / ".orchestrator/active/T960_task.md", swarm.load_framework_contract(fixture.root))
                self.assertEqual(task.state, "blocked")
