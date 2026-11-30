from __future__ import annotations

import hashlib
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from runtime_test_utils import (
    chdir, init_git_fixture_repo, load_quality_gates_module, write_task, write_text,
    write_run_manifest, write_review_log, scaffold_runtime_repo, write_json,
)


ROOT = Path(__file__).resolve().parents[1]
gates = load_quality_gates_module()
import generate_disclosure
import swarm_events


def copy_reference(destination: Path) -> Path:
    shutil.copytree(ROOT, destination, ignore=shutil.ignore_patterns(
        ".git", ".xv", ".local", "__pycache__", "*.pyc"))
    init_git_fixture_repo(destination)
    return destination


def run(root: Path, *command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=180,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "SWARM_REPO_ROOT": str(root)})


def reasons(result) -> set[str]:
    return {failure["reason"] for failure in result.details.get("failures", [])}


def program_task(root: Path, *, mode: str, state: str = "backlog", node_index: int = 0,
                 task_id: str = "T901", dependencies: list[str] | None = None) -> Path:
    template = json.loads((ROOT / f"contracts/program_templates/{mode}.yaml").read_text())
    program = template["programs"][0]
    node = program["nodes"][node_index]
    path = write_task(root, "backlog", task_id, schema="v2", task_kind=node["task_kind"],
                      role=node["role"], workstream=program["workstream"], state=state,
                      dependencies=dependencies, allowed_paths=["reports/analysis/"],
                      outputs=["reports/analysis/result.md"],
                      extra_frontmatter={"program_id": program["program_id"], "program_node": node["node_id"],
                                         "hypothesis_ids": ["H1"]})
    path.write_text(path.read_text() + "\n## Evidence table\n\nNo estimates produced yet.\n"
                    "\n## Alternative explanations considered\n\nTo be tested on the locked grid.\n"
                    "\n## Uncertainty statement\n\nNo result is asserted.\n")
    return path


class GateStagingTests(unittest.TestCase):
    def test_every_result_and_summary_exposes_stage(self):
        result = gates.GateResult(True, {})
        self.assertEqual(result.stage_status, "due")
        self.assertEqual(result.due_when, {"condition": "always"})
        with tempfile.TemporaryDirectory() as tmp:
            root = copy_reference(Path(tmp) / "repo")
            completed = run(root, sys.executable, "scripts/quality_gates.py", "--json")
            payload = json.loads(completed.stdout)
            self.assertIn("not_yet_due", payload["summary"])
            for result in payload["results"].values():
                self.assertIn(result["stage_status"], {"due", "not_yet_due"})
                self.assertIsInstance(result["due_when"], dict)

    def test_starter_validation_matches_active_gate(self):
        with chdir(ROOT):
            lock, error = gates.load_prereg_lock(Path("docs/prereg/analysis_plan.lock.md"), expected_phase="2b")
            self.assertIsNone(error)
            self.assertEqual(gates.validate_analysis_lock_body(lock["body"]), [])
            failures = gates.validate_analysis_lock_body("# Plan\n- H1: A hypothesis\n")
            self.assertEqual({failure["reason"] for failure in failures}, {"statistical_reporting_lock_object_required"})
            invalid = lock["body"].replace('"vce": "newey_west"', '"vce": "unregistered"')
            self.assertIn("invalid_prereg_vce", {failure["reason"] for failure in gates.validate_analysis_lock_body(invalid)})
            malformed = lock["body"].replace('"vce": "newey_west"', '"vce": []')
            self.assertIn("invalid_prereg_vce", {failure["reason"] for failure in gates.validate_analysis_lock_body(malformed)})
        from test_m3a_science_gates import _write_lock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            scaffold_runtime_repo(root)
            for body in (lock["body"], invalid, malformed):
                _write_lock(root, "2b", body)
                with chdir(root):
                    self.assertEqual(gates._active_statistical_config()[2], gates.validate_analysis_lock_body(body))

    def test_partial_programs_and_added_nodes_in_each_mode(self):
        for mode in ("empirical", "modeling", "hybrid"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_text(root, "contracts/project.yaml", f"mode: {mode}\n")
                shutil.copytree(ROOT / "contracts/program_templates", root / "contracts/program_templates")
                shutil.copytree(ROOT / "contracts/schemas", root / "contracts/schemas")
                task = program_task(root, mode=mode)
                partial = gates.check_program_conformance(root)
                self.assertTrue(partial.ok, partial.details)
                self.assertEqual(partial.stage_status, "not_yet_due")
                self.assertTrue(partial.due_when)
                text = task.read_text().replace('task_id: "T901"', 'task_id: "T902"')
                node = json.loads((root / f"contracts/program_templates/{mode}.yaml").read_text())["programs"][0]["nodes"][0]["node_id"]
                write_text(root, ".orchestrator/blocked/T902_added.md", text.replace(f"program_node: {node}", "program_node: added_check"))
                added = gates.check_program_conformance(root)
                self.assertTrue(added.ok, added.details)
                strict = gates.check_program_conformance(root, strict=True)
                self.assertIn("required_program_node_missing", reasons(strict))

    def test_declared_required_edges_and_all_task_projections(self):
        for mode in ("empirical", "modeling", "hybrid"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_text(root, "contracts/project.yaml", f"mode: {mode}\n")
                shutil.copytree(ROOT / "contracts/program_templates", root / "contracts/program_templates")
                shutil.copytree(ROOT / "contracts/schemas", root / "contracts/schemas")
                first = program_task(root, mode=mode)
                second = program_task(root, mode=mode, node_index=1, task_id="T902")
                target = root / ".orchestrator/ready_for_review" / second.name
                target.parent.mkdir()
                second.rename(target)
                self.assertIn("program_dependency_edge_missing", reasons(gates.check_program_conformance(root)))
                target.write_text(target.read_text().replace("dependencies: []", 'dependencies:\n  - "T901"'))
                self.assertTrue(gates.check_program_conformance(root).ok)
                # A declared reporting node makes the full floor immediately due.
                write_text(root, ".orchestrator/active/T903.md", first.read_text().replace(
                    'task_id: "T901"', 'task_id: "T903"').replace('task_kind: "analysis"', 'task_kind: "writing"').replace(
                    'task_kind: "model"', 'task_kind: "writing"').replace("State: backlog", "State: active"))
                self.assertIn("required_program_node_missing", reasons(gates.check_program_conformance(root)))

    def test_release_refuses_any_deferred_gate(self):
        staged = gates.GateResult(True, {}, "not_yet_due", {"condition": "program_reporting_stage"})
        red = gates.gate_release_readiness({"fixture": staged})
        self.assertFalse(red.ok)
        self.assertIn("release_gate_not_yet_due", reasons(red))
        self.assertTrue(gates.gate_release_readiness({"fixture": gates.GateResult(True, {})}).ok)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as rejected:
            gates.main(["--release", "--task-kind", "model"])
        self.assertEqual(rejected.exception.code, 2)

    def test_hypothesis_outcomes_stage_in_all_research_modes(self):
        from test_m3a_modeling_battery import _lock_a, _active_lock
        from test_m3a_science_gates import _write_lock

        for mode in ("empirical", "modeling", "hybrid"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "repo"
                scaffold_runtime_repo(root, mode=mode)
                identifier = "H1"
                if mode in {"empirical", "hybrid"}:
                    _write_lock(root, "2b", "# Analysis\n- H1: A hypothesis\n")
                if mode in {"modeling", "hybrid"}:
                    _lock_a(root)
                    lock, _ = gates.load_prereg_lock(root / "docs/prereg/lock_a.md", expected_phase="lock_a")
                    identifier = "H2" if mode == "hybrid" else "H1"
                    _active_lock(root, "lock_a", lock["body"] + f"\n- {identifier}: A proposition\n")
                for phase in (("2b",) if mode == "empirical" else ("lock_a",) if mode == "modeling" else ("2b", "lock_a")):
                    swarm_events.append_event(root, {"event": "prereg_locked", "phase": phase, "status": "locked"})
                init_git_fixture_repo(root)
                with chdir(root):
                    staged = gates.gate_prereg_conformance()
                self.assertTrue(staged.ok, staged.details)
                self.assertEqual(staged.stage_status, "not_yet_due")
                task = write_task(root, "blocked", "T901", schema="v2", state="blocked", task_kind="analysis",
                                  extra_frontmatter={"hypothesis_ids": [identifier]})
                with chdir(root):
                    self.assertEqual(gates.gate_prereg_conformance().stage_status, "not_yet_due")
                task.write_text(task.read_text().replace("State: blocked", "State: done"))
                with chdir(root):
                    missing = gates.gate_prereg_conformance()
                expected = "missing_hypothesis_outcome" if mode == "empirical" else "missing_proposition_outcome"
                self.assertIn(expected, reasons(missing))
                reported = ["H1", "H2"] if mode == "hybrid" else ["H1"]
                write_text(root, "reports/paper/outcomes.md", "\n".join(reported))
                subprocess.run(["git", "add", "reports/paper/outcomes.md"], cwd=root, check=True)
                write_json(root, "docs/prereg/outcomes.yaml", {"outcomes": [
                    {"hypothesis_id": value, "outcome": "inconclusive", "reported_in": "reports/paper/outcomes.md"}
                    for value in reported]})
                with chdir(root):
                    due = gates.gate_prereg_conformance()
                self.assertTrue(due.ok, due.details)
                self.assertEqual(due.stage_status, "due")

    def test_registration_policy_requires_unchanged_committed_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = copy_reference(Path(tmp) / "repo")
            claims = json.loads((root / "contracts/claims.yaml").read_text())["claims"]
            from test_m3a_science_gates import _write_lock
            _write_lock(root, "2b", "# Analysis\n- H1: A hypothesis\n")
            self.assertEqual(run(root, "git", "add", "docs/prereg/analysis_plan.lock.md").returncode, 0)
            self.assertEqual(run(root, "git", "commit", "-m", "Activate fixture lock").returncode, 0)
            lock, _ = gates.load_prereg_lock(root / "docs/prereg/analysis_plan.lock.md", expected_phase="2b")
            with chdir(root):
                self.assertTrue(gates._prelock_claims(claims, lock))
                changed = {**claims[0], "statement": "Changed after locking", "registered_at_utc": "2000-01-01T00:00:00Z"}
                self.assertEqual(gates._prelock_claims([changed], lock), {})

    def test_journal_action_is_stable_and_disclosed_fact_names_regeneration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = copy_reference(Path(tmp) / "repo")
            generate_disclosure.generate_disclosure(root, Path("reports/paper/disclosure.md"))
            original = generate_disclosure.generate_disclosure(root)
            swarm_events.append_event(root, {"event": "heartbeat", "task_id": "T901"})
            self.assertEqual(original, generate_disclosure.generate_disclosure(root))
            result = run(root, "make", "gate")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            swarm_events.append_event(root, {"event": "containment_attested", "attested_by": "Fixture owner"})
            red = gates.check_venue_compliance(root)
            self.assertIn("venue_compliance_disclosure_not_regenerable", reasons(red))
            self.assertIn("python3.11 scripts/generate_disclosure.py", str(red.details))

    def test_disclosure_canonical_order_and_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            journal = root / "reports/status/events/events.jsonl"
            journal.parent.mkdir(parents=True)
            events = [{"event": "prereg_locked", "phase": "2b", "locked_sha256": "a" * 64},
                      {"event": "containment_attested", "attested_by": "Fixture owner"}]
            journal.write_text("\n".join(json.dumps(event) for event in events) + "\n")
            before = generate_disclosure.generate_disclosure(root)
            journal.write_text("\n".join(json.dumps(event, sort_keys=True) for event in reversed(events)) + "\n")
            self.assertEqual(before, generate_disclosure.generate_disclosure(root))
            events[0]["ts_utc"] = "2026-01-01T00:00:00Z"
            events.append({"event": "heartbeat"})
            journal.write_text("\n".join(json.dumps(event) for event in events) + "\n")
            self.assertEqual(before, generate_disclosure.generate_disclosure(root))
            events[0]["locked_sha256"] = "b" * 64
            journal.write_text("\n".join(json.dumps(event) for event in events) + "\n")
            self.assertNotEqual(before, generate_disclosure.generate_disclosure(root))

    def test_operated_reference_pack_outcome_transition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = copy_reference(Path(tmp) / "repo")
            lock = root / "docs/prereg/analysis_plan.lock.md"
            lock.write_text(lock.read_text() + "\n- H1: A declared hypothesis\n")
            locked = run(root, sys.executable, "scripts/swarm.py", "lock-prereg", "--phase", "2b", "--locked-by", "Fixture owner")
            self.assertEqual(locked.returncode, 0, locked.stdout + locked.stderr)
            task = program_task(root, mode="empirical")
            # Lock activation changes a disclosed fact; refresh that projection.
            generate_disclosure.generate_disclosure(root, Path("reports/paper/disclosure.md"), release=False)
            green = run(root, "make", "gate")
            self.assertEqual(green.returncode, 0, green.stdout + green.stderr)
            payload = json.loads(run(root, sys.executable, "scripts/quality_gates.py", "--json").stdout)
            for name in ("prereg_conformance", "statistical_reporting", "program_conformance"):
                self.assertEqual(payload["results"][name]["stage_status"], "not_yet_due")
            policy = payload["results"]["statistical_reporting"]["details"]["claim_registration_policies"]
            self.assertTrue(policy)
            self.assertEqual(run(root, sys.executable, "scripts/quality_gates.py", "--release").returncode, 1)
            # A completed task requires both its outcome and locked analysis.
            task.write_text(task.read_text().replace("State: backlog", "State: done"))
            destination = root / ".orchestrator/done" / task.name
            task.rename(destination)
            task = destination
            write_text(root, "reports/analysis/result.md", "H1 is inconclusive.\n")
            write_text(root, "reports/paper/outcomes.md", "H1 is inconclusive.\n")
            subprocess.run(["git", "add", "reports/paper/outcomes.md"], cwd=root, check=True)
            (root / "docs/prereg/outcomes.yaml").write_text(json.dumps({
                "schema_version": "research_swarm.prereg_outcomes.v1", "outcomes": [
                    {"hypothesis_id": "H1", "outcome": "inconclusive", "reported_in": "reports/paper/outcomes.md"}]}))
            manifest = write_run_manifest(root, "T901", task_path=task.relative_to(root).as_posix(), workstream="W6")
            write_review_log(root, "T901", task_path=task.relative_to(root).as_posix(),
                             run_manifest_path=manifest.relative_to(root).as_posix(),
                             manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                             reviewed_branch_sha=run(root, "git", "rev-parse", "HEAD").stdout.strip())
            analyzed = run(root, sys.executable, "scripts/estimate_regimes.py")
            self.assertEqual(analyzed.returncode, 0, analyzed.stdout + analyzed.stderr)
            with chdir(root):
                due = gates.gate_prereg_conformance()
                stats = gates.gate_statistical_reporting()
            self.assertTrue(due.ok, due.details)
            self.assertEqual(due.stage_status, "due")
            self.assertTrue(stats.ok, stats.details)
            self.assertEqual(stats.stage_status, "due")
            generate_disclosure.generate_disclosure(root, Path("reports/paper/disclosure.md"), release=False)
            green = run(root, "make", "gate")
            self.assertEqual(green.returncode, 0, green.stdout + green.stderr)
            (root / "docs/prereg/outcomes.yaml").write_text('{"outcomes": []}\n')
            with chdir(root):
                missing = gates.gate_prereg_conformance()
            self.assertIn("missing_hypothesis_outcome", reasons(missing))
            self.assertNotEqual(run(root, "make", "gate").returncode, 0)


    def test_task_branch_run_manifest_does_not_stale_ordinary_disclosure(self):
        # A task branch commits its own run manifest before the Judge reruns its pinned gates;
        # the disclosure is regenerated only in the done commit, so staleness is a release check.
        with tempfile.TemporaryDirectory() as tmp:
            root = copy_reference(Path(tmp) / "repo")
            generate_disclosure.generate_disclosure(root, Path("reports/paper/disclosure.md"), release=False)
            write_json(root, "reports/status/swarm_runs/T999_fixture.json", {"classification": "fixture"})
            self.assertEqual(run(root, "git", "add", "-A").returncode, 0)
            self.assertEqual(run(root, "git", "commit", "-q", "-m", "Task branch run manifest").returncode, 0)
            self.assertNotIn("venue_compliance_disclosure_not_regenerable",
                             reasons(gates.check_venue_compliance(root, release=False)))
            self.assertIn("venue_compliance_disclosure_not_regenerable",
                          reasons(gates.check_venue_compliance(root, release=True)))
            (root / "reports/paper/disclosure.md").unlink()
            self.assertIn("venue_compliance_disclosure_not_regenerable",
                          reasons(gates.check_venue_compliance(root, release=False)))

if __name__ == "__main__":
    unittest.main()
