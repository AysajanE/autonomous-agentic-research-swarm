from __future__ import annotations

from datetime import date
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from test_m6_gate_staging import ROOT, copy_reference, gates, generate_disclosure, reasons, run, swarm_events
from runtime_test_utils import chdir, init_git_fixture_repo, scaffold_runtime_repo, write_json, write_task, write_text
from test_m3a_science_gates import _write_lock
from test_release_assembly import release_assembly, scaffold_release_ready_repo


def commit(root: Path, message: str, *, backdated: bool = False) -> str:
    subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
    env = dict(os.environ)
    if backdated:
        env.update(GIT_AUTHOR_DATE="2000-01-01T00:00:00Z", GIT_COMMITTER_DATE="2000-01-01T00:00:00Z")
    subprocess.run(["git", "commit", "--allow-empty", "-m", message], cwd=root, env=env, check=True, capture_output=True)
    return run(root, "git", "rev-parse", "HEAD").stdout.strip()


def locked_fixture(root: Path) -> None:
    scaffold_runtime_repo(root)
    starter, _ = gates.load_prereg_lock(ROOT / "docs/prereg/analysis_plan.lock.md", expected_phase="2b")
    _write_lock(root, "2b", starter["body"] + "\n- H1: A hypothesis\n")
    swarm_events.append_event(root, {"event": "prereg_locked", "phase": "2b", "status": "locked"})


class GateStagingReviewTests(unittest.TestCase):
    def test_binding_baseline_is_invisible_in_primary_worktree_and_clone(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = copy_reference(Path(tmp) / "repo")
            generate_disclosure.generate_disclosure(root, Path("reports/paper/disclosure.md"))
            commit(root, "Freeze disclosure")
            linked = Path(tmp) / "linked"
            subprocess.run(["git", "worktree", "add", "--detach", str(linked)], cwd=root, check=True, capture_output=True)
            for tree in (root, linked):
                self.assertTrue(gates.check_venue_compliance(tree).ok)
            swarm_events.check_binding(root, "planner", {
                "alias": "fixture", "primary_model": "fixture", "effort": None,
                "cli_version": "fixture", "instruction_sha256s": {},
            })
            self.assertTrue((root / "reports/status/binding/planner.json").is_file())
            clone = Path(tmp) / "clone"
            subprocess.run(["git", "clone", "--local", str(root), str(clone)], check=True, capture_output=True)
            for tree in (root, linked, clone):
                self.assertTrue(gates.check_venue_compliance(tree).ok, str(tree))

    def test_release_refuses_failed_and_deferred_results_with_names(self):
        for result, reason in ((gates.GateResult(False, {"failures": [{"reason": "fixture"}]}), "release_gate_failed"),
                               (gates.GateResult(True, {}, "not_yet_due"), "release_gate_not_yet_due")):
            with self.subTest(reason=reason):
                red = gates.gate_release_readiness({"prereg_conformance": result})
                self.assertFalse(red.ok)
                self.assertIn(reason, reasons(red))
                self.assertEqual(red.details["failures"][0]["subject"], "prereg_conformance")

    def test_release_outcome_transition_reaches_all_entrypoints(self):
        for state in ("backlog", "done", "reported"):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                scaffold_release_ready_repo(root)
                # The assembler's historical fixture completion is unrelated
                # to this new program's stage; keep only its testing task.
                for task in (root / ".orchestrator/done").glob("*.md"):
                    if task.name != "README.md":
                        task.unlink()
                starter, _ = gates.load_prereg_lock(ROOT / "docs/prereg/analysis_plan.lock.md", expected_phase="2b")
                _write_lock(root, "2b", starter["body"] + "\n- H1: A hypothesis\n")
                swarm_events.append_event(root, {"event": "prereg_locked", "phase": "2b", "status": "locked"})
                write_task(root, "backlog", "T901", schema="v2", task_kind="analysis",
                           state="done" if state != "backlog" else state,
                           extra_frontmatter={"hypothesis_ids": ["H1"]})
                if state == "reported":
                    write_text(root, "reports/paper/outcomes.md", "H1 is inconclusive.\n")
                    init_git_fixture_repo(root)
                    write_json(root, "docs/prereg/outcomes.yaml", {"outcomes": [
                        {"hypothesis_id": "H1", "outcome": "inconclusive", "reported_in": "reports/paper/outcomes.md"}]})
                with chdir(root):
                    outcome = gates.gate_prereg_conformance()
                    self.assertEqual(outcome.stage_status, "not_yet_due" if state == "backlog" else "due")
                    with patch.object(gates, "_collect_gate_results", return_value={"prereg_conformance": outcome}), \
                         patch.object(gates, "check_program_conformance", return_value=gates.GateResult(True, {})):
                        perimeter = gates.gate_program_conformance(release_perimeter=True)
                        self.assertEqual(perimeter.ok, state == "reported", perimeter.details)
                        with patch("sys.stdout"):
                            self.assertEqual(gates.main(["--release"]), 0 if state == "reported" else 1)
                collected = {name: {"ok": True, "details": {}} for name in release_assembly.REQUIRED_RELEASE_GATE_NAMES}
                collected["program_conformance"] = {"ok": perimeter.ok, "details": perimeter.details}
                collected["prereg_conformance"] = {"ok": outcome.ok, "details": outcome.details}
                with patch.object(release_assembly, "_collect_stage4_gate_results", return_value=collected):
                    integrity = release_assembly.check_release_integrity(root, enforce_required_gates=False)
                    self.assertEqual("required_stage4_gate_failed:program_conformance" in integrity["failures"],
                                     state != "reported")
                    if state != "reported":
                        self.assertTrue(any(failure.endswith(":prereg_conformance") for failure in integrity["failures"]))
                    if state == "reported":
                        release_assembly.assemble_release_manifest(root, date(2026, 11, 25), allow_gate_failures=True)
                    else:
                        with self.assertRaisesRegex(SystemExit, "release_assembly_blocked:.*release_gate_(not_yet_due|failed):prereg_conformance"):
                            release_assembly.assemble_release_manifest(root, date(2026, 11, 25), allow_gate_failures=True)
        self.assertTrue({"prereg_conformance", "statistical_reporting"}.issubset(release_assembly.REQUIRED_RELEASE_GATE_NAMES))

    def test_kernel_completion_after_lock_makes_unlinked_outcome_due(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            locked_fixture(root)
            with chdir(root):
                self.assertEqual(gates.gate_prereg_conformance().stage_status, "not_yet_due")
                swarm_events.append_event(root, {"event": "task_done", "task_id": "T901"})
                # The completion must travel with the task tree, not only the journal.
                write_task(root, "done", "T901", schema="v2", task_kind="analysis", state="done")
                self.assertIn("missing_hypothesis_outcome", reasons(gates.gate_prereg_conformance()))

    def test_outcome_is_due_at_test_completion_but_its_report_anchor_at_reporting(self):
        # A hypothesis-testing task records the terminal outcome when it completes; where the
        # outcome is reported is a manuscript fact, due once reporting starts (or at release).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            locked_fixture(root)
            write_task(root, "done", "T901", schema="v2", task_kind="analysis", state="done",
                       extra_frontmatter={"hypothesis_ids": ["H1"]})
            outcomes = root / "docs/prereg/outcomes.yaml"
            outcomes.write_text(json.dumps({"schema_version": "research_swarm.prereg_outcomes.v1",
                                            "outcomes": [{"hypothesis_id": "H1", "outcome": "supported"}]}),
                                encoding="utf-8")
            with chdir(root):
                result = gates.gate_prereg_conformance()
                self.assertNotIn("missing_hypothesis_outcome", reasons(result))
                self.assertNotIn("outcome_missing_reported_in", reasons(result))
                self.assertTrue(result.ok, result.details)
            write_task(root, "active", "T902", schema="v2", task_kind="writing", state="active")
            with chdir(root):
                self.assertIn("outcome_missing_reported_in", reasons(gates.gate_prereg_conformance()))

    def test_scalar_hypothesis_and_untagged_reporting_are_due(self):
        for kind, state, metadata in (("analysis", "done", {"hypothesis_id": "H1"}),
                                      ("writing", "active", {}), ("analysis", "done", {})):
            with self.subTest(kind=kind, metadata=metadata), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                locked_fixture(root)
                write_task(root, "backlog", "T901", schema="v2", task_kind=kind, state=state,
                           workstream="custom_pack_workstream", extra_frontmatter=metadata)
                with chdir(root):
                    self.assertIn("missing_hypothesis_outcome", reasons(gates.gate_prereg_conformance()))
                    self.assertTrue(gates._reporting_started() or gates._outcome_due("H1")[0])
                    if metadata:
                        self.assertEqual(gates._outcome_due("H1")[1]["any_of"][0]["task_ids"], ["T901"])
                    stats = gates.gate_statistical_reporting()
                    self.assertEqual(stats.stage_status, "due")
                    self.assertIn("regime_break_manifest_required", reasons(stats))
                    if kind == "writing":
                        self.assertEqual(gates.check_program_conformance(root).stage_status, "due")

    def test_missing_or_unreadable_stage_evidence_is_due(self):
        for evidence in ("task", "task_tree", "malformed_task"):
            with self.subTest(evidence=evidence), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                locked_fixture(root)
                task = write_task(root, "active", "T901", schema="v2", task_kind="writing", state="active")
                if evidence == "task_tree":
                    import shutil
                    shutil.rmtree(root / ".orchestrator")
                elif evidence == "malformed_task":
                    task.write_text("Malformed task record\n")
                original = Path.read_text
                def read(path, *args, **kwargs):
                    if evidence == "task" and path.resolve() == task.resolve():
                        raise PermissionError("fixture unreadable task")
                    return original(path, *args, **kwargs)
                with chdir(root), patch.object(Path, "read_text", read):
                    self.assertTrue(gates._outcome_due("H1")[0])
                    self.assertNotEqual(gates.gate_prereg_conformance().stage_status, "not_yet_due")
                    self.assertEqual(gates.gate_statistical_reporting().stage_status, "due")

    def test_malformed_journal_is_a_named_failure_without_traceback(self):
        for line in ("{torn\n", "\n", "[]\n", "\ufffd\n"):
            with self.subTest(line=line), tempfile.TemporaryDirectory() as tmp:
                root = copy_reference(Path(tmp) / "repo")
                write_text(root, "reports/status/events/events.jsonl", line)
                self.assertIn("journal_malformed", reasons(gates.check_venue_compliance(root)))
                suite = run(root, "python3.11", "scripts/quality_gates.py", "--json")
                self.assertEqual(suite.returncode, 1, suite.stderr)
                self.assertIn("venue_compliance", json.loads(suite.stdout)["results"])
                self.assertNotIn("Traceback", suite.stderr)

    def test_prelock_registration_uses_ancestry_for_nested_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            repository = Path(tmp)
            pack = repository / "packs/example"
            scaffold_runtime_repo(pack)
            old = {"claim_id": "old", "type": "descriptive"}
            new = {"claim_id": "backdated", "type": "descriptive"}
            write_json(pack, "contracts/claims.yaml", {"claims": [old]})
            init_git_fixture_repo(repository)
            base = run(repository, "git", "rev-parse", "HEAD").stdout.strip()
            _write_lock(pack, "2b", "# Plan\n- H1: A hypothesis\n")
            lock_commit = commit(repository, "Lock")
            subprocess.run(["git", "checkout", "-b", "side", base], cwd=repository, check=True, capture_output=True)
            write_json(pack, "contracts/claims.yaml", {"claims": [old, new]})
            commit(repository, "Backdated claim", backdated=True)
            subprocess.run(["git", "merge", "--no-edit", lock_commit], cwd=repository, check=True, capture_output=True)
            with chdir(pack):
                lock, _ = gates.load_prereg_lock(Path("docs/prereg/analysis_plan.lock.md"), expected_phase="2b")
                policies = gates._prelock_claims([old, new], lock)
                self.assertIn("old", policies)
                self.assertNotIn("backdated", policies)

    def test_interface_migration_and_decision_record_are_explicit(self):
        text = (ROOT / "docs/runbook_gate_staging.md").read_text()
        self.assertIn("## Interface 3.0.0 migration", text)
        self.assertIn("## Decision record", text)
        self.assertIn("A gate reads only evidence that travels with the tree", text)
        self.assertIn("At release nothing is deferred and nothing is failing", text)
        self.assertIn("gate staging", (ROOT / "contracts/CHANGELOG.md").read_text().lower())

    def test_done_tasks_are_counted_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = write_task(root, "done", "T901", schema="v2", state="done", task_kind="analysis",
                              extra_frontmatter={"hypothesis_ids": ["H1"]})
            with chdir(root):
                records = gates._program_tasks(root)
                self.assertEqual([record["task_id"] for record in records], ["T901"])
                ids = gates._outcome_due("H1")[1]["any_of"][0]["task_ids"]
                self.assertEqual(ids, ["T901"])

    def test_lock_validator_rejects_duplicate_hypotheses_before_activation(self):
        with chdir(ROOT):
            lock, _ = gates.load_prereg_lock(Path("docs/prereg/analysis_plan.lock.md"), expected_phase="2b")
            body = lock["body"] + "\n- H1: First statement\n- H1: Duplicated statement\n"
            failures = gates.validate_analysis_lock_body(body)
            self.assertIn("duplicate_prereg_hypothesis", {failure["reason"] for failure in failures})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scaffold_runtime_repo(root)
            _write_lock(root, "2b", body)
            with chdir(root):
                self.assertIn("duplicate_prereg_hypothesis", reasons(gates.gate_prereg_conformance()))
                self.assertEqual(failures, gates._active_statistical_config()[2])

    def test_disclosure_inventory_hashes_all_source_file_bytes(self):
        for namespace in ("swarm_runs", "reviews", "swarm_runs/annotations"):
            with self.subTest(namespace=namespace), tempfile.TemporaryDirectory() as tmp:
                root = copy_reference(Path(tmp) / "repo")
                path = write_json(root, f"reports/status/{namespace}/fixture.json", {"classification": "fixture"})
                generate_disclosure.generate_disclosure(root, Path("reports/paper/disclosure.md"))
                source = next(item for item in generate_disclosure.collect_disclosure_evidence(root)["sources"]
                              if item["path"] == path.relative_to(root).as_posix())
                self.assertEqual(source.get("sha256"), hashlib.sha256(path.read_bytes()).hexdigest())
                path.write_text(json.dumps({"classification": "fixture", "outside_projection": True}))
                self.assertIn("venue_compliance_disclosure_not_regenerable", reasons(gates.check_venue_compliance(root)))


if __name__ == "__main__":
    unittest.main()
