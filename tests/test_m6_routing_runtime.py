"""Live routing with offline executable CLIs and the real merge queue."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import test_m1_supervisor as supervisor
from test_m2_planner import _activate_analysis_lock
from test_m6_routing import swarm
from runtime_test_utils import REPO_ROOT, init_git_fixture_repo, scaffold_runtime_repo, write_json, write_task, write_text
import calibrate_referee
import swarm_events


def stub_clis(directory: Path) -> Path:
    directory.mkdir()
    # No subprocess mocking: supervisor children discover these executables on
    # PATH and the binding/journal/report writers all run normally.
    claude = directory / "claude"
    claude.write_text(f"#!{sys.executable}\n" + '''
import json
from pathlib import Path
import sys
if "--version" in sys.argv:
    print("fixture CLI")
    raise SystemExit(0)
prompt = sys.stdin.read()
if "Return referee_family exactly as" in prompt:
    context, _ = json.JSONDecoder().raw_decode(prompt.split("\\nCONTEXT:\\n", 1)[1])
    output = context["declared_outputs"][0]["path"]
    payload = {
        "referee_family": "claude", "overall": "supported",
        "verdicts": [{spec["identifier_key"]: key, "verdict": "supported",
                      "evidence_pointer": output + ":1", "note": "offline fixture"}
                     for key, spec in context["required_verdicts"].items()],
        "opened_artifacts": [{"path": item["path"],
            "quoted_span": Path(item["path"]).read_text().splitlines()[item["challenge_line"] - 1]}
            for item in context["kernel_sampled_artifacts"]],
    }
else:
    payload = {"proposals": [{"action": "triage_confirm", "task_id": "T990", "note": "Offline cycle fixture is bounded."}]}
print(json.dumps({"result": "```json\\n" + json.dumps(payload) + "\\n```",
    "modelUsage": {"fixture-model": {"inputTokens": 10, "outputTokens": 10}}, "total_cost_usd": 0}))
''')
    claude.chmod(0o755)
    codex = directory / "codex"
    codex.write_text(f"#!{sys.executable}\n" + '''
from pathlib import Path
output = Path("reports/tables/cycle.txt")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text("Offline cycle output.\\n")
print("offline worker complete")
''')
    codex.chmod(0o755)
    return directory


class RoutingRuntimeTests(unittest.TestCase):
    def setUp(self):
        swarm_events._CLI_VERSIONS.clear()
        swarm._REPO_ROOT_CACHE = None
        swarm._PREFLIGHT_STRICT_SYNC_CACHE.clear()

    def cycle_fixture(self, root: Path):
        scaffold_runtime_repo(root)
        framework = json.loads((REPO_ROOT / "contracts/framework.json").read_text())
        framework["review_bundle"]["min_separation_seconds"] = 0
        write_json(root, "contracts/framework.json", framework)
        write_text(root, "contracts/program_templates/empirical.yaml",
                   (REPO_ROOT / "contracts/program_templates/empirical.yaml").read_text())
        write_text(root, ".gitignore", "__pycache__/\n*.pyc\n.swarm/\n")
        write_task(root, "backlog", "T990", schema="v2", task_kind="analysis", workstream="W1",
                   complexity_tier="M", allowed_paths=["reports/tables/cycle.txt"],
                   recon_waiver="The stub emits a fixed offline fixture output.",
                   outputs=["reports/tables/cycle.txt"], gates=["python scripts/noop_gate.py"],
                   success_criteria=[{"id": "SC1", "statement": "Declared output exists",
                                      "verification": "python scripts/noop_gate.py"}])
        _activate_analysis_lock(root)
        shutil.copytree(REPO_ROOT / "tests/gold_set", root / "tests/gold_set")
        init_git_fixture_repo(root)
        # Materialize a hash-bound calibration for the live family, offline.
        transcript = json.loads((root / "tests/gold_set/mock_referee.json").read_text())
        transcript.update(schema_version=calibrate_referee.GOLD_PREDICTIONS_SCHEMA_VERSION,
                          **framework["executors"]["referee_panel"][0])
        for item in transcript["predictions"]:
            item.update(session_id="fixture-" + item["case_id"], argv_sha256="a" * 64)
        source = write_json(root, "tests/gold_set/live_predictions.json", transcript)
        result = calibrate_referee.calibrate(calibration_path=root / "contracts/rubrics/calibration.yaml",
            gold_dir=root / "tests/gold_set", mock_path=source,
            output_path=root / "reports/status/referee_calibration.json")
        self.assertTrue(result["calibrated"], result)
        supervisor._git(root, "add", ".")
        supervisor._git(root, "commit", "-m", "live cycle fixture")
        supervisor._git(root, "push", "origin", "main")

    def test_live_referee_binding_allows_real_merge_but_unrelated_status_file_does_not(self):
        framework = json.loads((REPO_ROOT / "contracts/framework.json").read_text())
        class LiveMergeFixture(supervisor.M1SupervisorTests):
            def _scaffold_task_repo(self, *args, **kwargs):
                kwargs["framework_overrides"] = {key: framework[key]
                    for key in ("executors", "model_families", "effort_levels")}
                return super()._scaffold_task_repo(*args, **kwargs)
        for extra_file in (False, True):
            with self.subTest(extra_file=extra_file), tempfile.TemporaryDirectory() as tmp:
                root, worktrees = Path(tmp) / "repo", Path(tmp) / "worktrees"
                _, worktree, _ = LiveMergeFixture()._prepare_approved_branch(root, worktrees, "T990")
                reviewed_tip = supervisor._git(worktree, "rev-parse", "HEAD").stdout.strip()
                executables = stub_clis(Path(tmp) / "bin")
                with (supervisor._fixture_root(root),
                      mock.patch.dict(os.environ, {"PATH": str(executables) + os.pathsep + os.environ["PATH"]})):
                    outcome = swarm._invoke_referee(repo=root, context={"declared_outputs": [{"path": "README.md"}],
                        "required_verdicts": {}, "kernel_sampled_artifacts": []}, task_id="T990",
                        backend="claude", referee_family="claude", timeout_seconds=5)
                    self.assertEqual(outcome.returncode, 0, outcome.stdout)
                    self.assertTrue((root / "reports/status/binding/referee.json").is_file())
                    if extra_file:
                        write_text(root, "reports/status/unrelated.json", "untracked\n")
                    swarm.cmd_owner_record(swarm.build_parser().parse_args(["approve-merge", "T990", "--human-id", "Fixture Owner"]))
                    result = swarm._step_merge(supervisor._supervise_args(worktrees))
                events, _ = swarm_events.read_events(root)
                if extra_file:
                    self.assertEqual(result["refused"], [{"task_id": "T990", "reason": "dirty_base"}])
                    dirty = next(e["dirty"] for e in events if e["event"] == "merge_skipped_dirty_base")
                    self.assertEqual(dirty, ["?? reports/status/unrelated.json"])
                else:
                    self.assertEqual(result["merged"], ["T990"], result)
                    self.assertNotIn("merge_skipped_dirty_base", [e["event"] for e in events])
                    self.assertEqual(supervisor._git(root, "merge-base", "--is-ancestor", reviewed_tip, "HEAD").returncode, 0)
                    self.assertTrue((root / ".orchestrator/done/T990_task.md").is_file())

    def test_full_live_cycle_leaves_no_other_kernel_files_in_primary_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            self.cycle_fixture(root)
            executables = stub_clis(Path(tmp) / "bin")
            args = swarm.build_parser().parse_args(["supervise", "--once", "--runner", "local",
                "--executor-backend", "codex", "--planner-backend", "claude", "--referee-backend", "claude",
                "--worktree-parent", str(Path(tmp) / "worktrees")])
            with (supervisor._fixture_root(root),
                  mock.patch.dict(os.environ, {"PATH": str(executables) + os.pathsep + os.environ["PATH"]})):
                planned = swarm._invoke_planner(mode="triage", context={"trigger_id": "cycle"}, repo=root, args=args)
                self.assertEqual(planned.returncode, 0, planned.stdout)
                applied = swarm._apply_planner_proposals(mode="triage", proposals=planned.proposals, repo=root, args=args)
                self.assertFalse(applied["batch_refused"], applied)
                self.assertTrue(applied["committed"], applied)
                first = swarm._supervise_cycle(args)
                self.assertEqual(len(first["tick"]["started"]), 1, first)
                self.assertEqual(first["tick"]["started"][0]["returncode"], 0, first)
                second = swarm._supervise_cycle(args)
            self.assertEqual(second["referee"]["reported"][0]["returncode"], 0, second)
            self.assertTrue(second["judge"]["judged"], second)
            self.assertEqual(second["judge"]["judged"][0]["returncode"], 0, second)
            with supervisor._fixture_root(root):
                swarm.cmd_owner_record(swarm.build_parser().parse_args(["approve-merge", "T990", "--human-id", "Fixture Owner"]))
                merged = swarm._step_merge(args)
            self.assertEqual(merged["merged"], ["T990"], merged)
            self.assertTrue((root / "reports/status/binding/referee.json").is_file())
            status = supervisor._git(root, "status", "--porcelain", "-uall").stdout.splitlines()
            unexpected = [line for line in status if not swarm_events.is_kernel_runtime_path(root, line[3:])]
            self.assertEqual(unexpected, [], status)
            self.assertEqual(supervisor._git(root, "ls-files", "reports/status/binding").stdout, "")

    def test_worker_binding_changes_are_visible_to_ownership_and_refused_by_merge(self):
        for tracked in (False, True):
            with self.subTest(tracked=tracked), tempfile.TemporaryDirectory() as tmp:
                root, worktrees = Path(tmp) / "repo", Path(tmp) / "worktrees"
                path = "reports/status/binding/planner.json"
                class BindingFixture(supervisor.M1SupervisorTests):
                    def _scaffold_task_repo(self, *args, **kwargs):
                        task = super()._scaffold_task_repo(*args, **kwargs)
                        if tracked:
                            write_text(root, path, "baseline\n")
                            supervisor._git(root, "add", path)
                            supervisor._git(root, "commit", "-m", "tracked binding fixture")
                            supervisor._git(root, "push", "origin", "main")
                        return task
                _, worktree, _ = BindingFixture()._prepare_approved_branch(root, worktrees, "T991",
                    changed_path=path, changed_text="worker change\n")
                sources, _ = swarm._collect_changed_paths_with_sources(repo=worktree, base_ref="main")
                self.assertIn(path, sources)
                allowed, reason = swarm._path_is_allowed(path=path, allowed_paths=["reports/status/"],
                    disallowed_paths=[], task_file_path=".orchestrator/active/T991_task.md", task_id="T991")
                self.assertFalse(allowed)
                self.assertEqual(reason, "binding_kernel_only")
                with supervisor._fixture_root(root):
                    swarm.cmd_owner_record(swarm.build_parser().parse_args(["approve-merge", "T991", "--human-id", "Fixture Owner"]))
                    merged = swarm._step_merge(supervisor._supervise_args(worktrees))
                self.assertEqual(merged["refused"], [{"task_id": "T991", "reason": "operator_surface"}])

    def test_binding_mutations_are_not_heartbeat_exemptions_and_linked_cleanup_keeps_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            scaffold_runtime_repo(root)
            init_git_fixture_repo(root)
            binding = "reports/status/binding/pending/record.json"
            before = swarm._executor_control_plane_snapshot(root)
            write_json(root, binding, {"event": "heartbeat_witness"})
            self.assertEqual(swarm._executor_control_plane_changes(repo=root, before=before,
                allowed_kernel_events=[{"event": "heartbeat_witness"}]), [binding])
            self.assertEqual(swarm._worktree_dirty_paths(root), [])
            linked = Path(tmp) / "linked"
            supervisor._git(root, "worktree", "add", "-b", "fixture-linked", str(linked))
            write_json(linked, binding, {})
            self.assertEqual(swarm._worktree_dirty_paths(linked), ["?? " + binding])
