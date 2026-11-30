from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from test_m6_gate_staging import ROOT, copy_reference, gates, reasons, run, swarm_events
from test_m6_gate_staging_round1 import commit
from test_m3a_science_gates import _write_lock
from runtime_test_utils import chdir, init_git_fixture_repo, scaffold_runtime_repo, write_json, write_task, write_text


def lock_hypotheses(root: Path, *identifiers: str) -> None:
    starter, _ = gates.load_prereg_lock(ROOT / "docs/prereg/analysis_plan.lock.md", expected_phase="2b")
    _write_lock(root, "2b", starter["body"] + "\n" + "\n".join(
        f"- {identifier}: A hypothesis" for identifier in identifiers) + "\n")


def staged_results(root: Path):
    with chdir(root):
        return gates.gate_prereg_conformance(), gates.gate_statistical_reporting()


class GateStagingRoundTwoTests(unittest.TestCase):
    def test_linked_outcomes_advance_independently(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = copy_reference(Path(tmp) / "repo")
            lock_hypotheses(root, "H1", "H2")
            write_task(root, "done", "T901", schema="v2", task_kind="analysis", state="done",
                       extra_frontmatter={"hypothesis_id": "H1"})
            write_task(root, "active", "T902", schema="v2", task_kind="analysis", state="active",
                       extra_frontmatter={"hypothesis_ids": ["H2"]})
            write_task(root, "done", "T903", schema="v2", task_kind="etl", state="done")
            write_text(root, "reports/paper/outcomes.md", "H1 is inconclusive.\n")
            write_json(root, "docs/prereg/outcomes.yaml", {"outcomes": [
                {"hypothesis_id": "H1", "outcome": "inconclusive", "reported_in": "reports/paper/outcomes.md"}]})
            estimated = run(root, "python3.11", "scripts/estimate_regimes.py")
            self.assertEqual(estimated.returncode, 0, estimated.stdout + estimated.stderr)
            commit(root, "Report only the completed hypothesis")
            outcome, stats = staged_results(root)
            self.assertTrue(outcome.ok, outcome.details)
            self.assertEqual(outcome.stage_status, "not_yet_due")
            self.assertEqual([item["subject"] for item in outcome.details["deferred_checks"]], ["H2"])
            self.assertTrue(stats.ok, stats.details)
            self.assertEqual(stats.stage_status, "due")

    def test_estimation_plan_does_not_advance_linked_hypotheses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scaffold_runtime_repo(root)
            lock_hypotheses(root, "H1", "H2")
            for number, identifier in enumerate(("H1", "H2"), 901):
                write_task(root, "active", f"T{number}", schema="v2", task_kind="analysis", state="active",
                           extra_frontmatter={"hypothesis_ids": [identifier]})
            write_task(root, "done", "T903", schema="v2", task_kind="analysis", state="done",
                       extra_frontmatter={"program_node": "estimation_plan"})
            for result in staged_results(root):
                self.assertTrue(result.ok, result.details)
                self.assertEqual(result.stage_status, "not_yet_due")
                self.assertNotIn("journaled_task_done_after_lock", json.dumps(result.due_when))
            with chdir(root):
                for identifier in ("H1", "H2"):
                    due, condition = gates._outcome_due(identifier)
                    self.assertFalse(due)
                    self.assertNotIn("analysis_task_terminal", json.dumps(condition))

    def test_unlinked_fallback_requires_non_exempt_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scaffold_runtime_repo(root)
            lock_hypotheses(root, "H1", "H2", "H3")
            for number, identifier in enumerate(("H1", "H2"), 901):
                write_task(root, "active", f"T{number}", schema="v2", task_kind="analysis", state="active",
                           extra_frontmatter={"hypothesis_ids": [identifier]})
            write_task(root, "done", "T903", schema="v2", task_kind="etl", state="done")
            historical = write_task(root, "done", "T904", schema="v2", task_kind="analysis", state="done")
            write_json(root, "contracts/historical_exemptions.json", {"tasks": [{
                "path": historical.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(historical.read_bytes()).hexdigest()}]})
            for result in staged_results(root):
                self.assertTrue(result.ok, result.details)
                self.assertEqual(result.stage_status, "not_yet_due")
            write_task(root, "done", "T905", schema="v2", task_kind="analysis", state="done")
            with chdir(root):
                self.assertTrue(gates._outcome_due("H3")[0])
                self.assertFalse(gates._outcome_due("H1")[0])
                self.assertFalse(gates._outcome_due("H2")[0])
            outcome, stats = staged_results(root)
            missing = [item["subject"] for item in outcome.details["failures"]
                       if item["reason"] == "missing_hypothesis_outcome"]
            self.assertEqual(missing, ["H3"])
            self.assertEqual(stats.stage_status, "due")
            self.assertIn("regime_break_manifest_required", reasons(stats))

    def test_journal_completion_is_not_tree_evidence_in_primary_or_clone(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            scaffold_runtime_repo(root)
            lock_hypotheses(root, "H1", "H2")
            write_task(root, "active", "T901", schema="v2", task_kind="analysis", state="active",
                       extra_frontmatter={"hypothesis_ids": ["H1", "H2"]})
            init_git_fixture_repo(root)
            clone = Path(tmp) / "clone"
            cloned = run(root, "git", "clone", "--local", str(root), str(clone))
            self.assertEqual(cloned.returncode, 0, cloned.stderr)
            swarm_events.append_event(root, {"event": "prereg_locked", "phase": "2b", "status": "locked"})
            swarm_events.append_event(root, {"event": "task_done", "task_id": "T901"})
            primary = staged_results(root)
            clean = staged_results(clone)
            self.assertEqual(run(root, "git", "rev-parse", "HEAD").stdout,
                             run(clone, "git", "rev-parse", "HEAD").stdout)
            self.assertFalse((clone / "reports/status/events/events.jsonl").exists())
            self.assertEqual(primary, clean)
            for result in primary:
                self.assertTrue(result.ok, result.details)
                self.assertEqual(result.stage_status, "not_yet_due")
            # A torn machine-local journal must not change staging either.
            write_text(root, "reports/status/events/events.jsonl", "{torn\n")
            self.assertEqual(staged_results(root), clean)

    def test_working_tree_lock_uses_claims_present_at_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scaffold_runtime_repo(root)
            old = {"claim_id": "old", "type": "descriptive"}
            new = {"claim_id": "new", "type": "descriptive"}
            write_json(root, "contracts/claims.yaml", {"claims": [old]})
            init_git_fixture_repo(root)
            boundary = run(root, "git", "rev-parse", "HEAD").stdout.strip()
            lock_hypotheses(root, "H1")
            with chdir(root):
                lock, _ = gates.load_prereg_lock(Path("docs/prereg/analysis_plan.lock.md"), expected_phase="2b")
                policies = gates._prelock_claims([old, new], lock)
                self.assertEqual(set(policies), {"old"})
                self.assertEqual(policies["old"]["registration_evidence_commit"], boundary)
            commit(root, "Commit the working-tree lock")
            with chdir(root):
                self.assertEqual(set(gates._prelock_claims([old, new], lock)), {"old"})

    def test_forged_identical_lock_on_branch_cannot_grandfather_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            repository = Path(tmp)
            root = repository / "packs/example"
            scaffold_runtime_repo(root)
            old = {"claim_id": "old", "type": "descriptive"}
            forged = {"claim_id": "forged", "type": "descriptive"}
            write_json(root, "contracts/claims.yaml", {"claims": [old]})
            init_git_fixture_repo(repository)
            base = run(repository, "git", "rev-parse", "HEAD").stdout.strip()
            lock_hypotheses(root, "H1")
            locked_bytes = (root / "docs/prereg/analysis_plan.lock.md").read_bytes()
            main_lock = commit(repository, "Register the genuine lock")
            self.assertEqual(run(repository, "git", "checkout", "-b", "forged", base).returncode, 0)
            write_json(root, "contracts/claims.yaml", {"claims": [old, forged]})
            commit(repository, "Add a post-lock claim on the pre-lock branch")
            (root / "docs/prereg/analysis_plan.lock.md").write_bytes(locked_bytes)
            commit(repository, "Copy the genuine lock byte for byte")
            merged = run(repository, "git", "merge", "--no-edit", main_lock)
            self.assertEqual(merged.returncode, 0, merged.stdout + merged.stderr)
            self.assertEqual(run(repository, "git", "diff", "--name-only", main_lock).stdout.strip(),
                             "packs/example/contracts/claims.yaml")
            with chdir(root):
                lock, _ = gates.load_prereg_lock(Path("docs/prereg/analysis_plan.lock.md"), expected_phase="2b")
                self.assertEqual(gates._prelock_claims([old, forged], lock), {})


    def test_shallow_clone_nonCanonical_header_and_malformed_ledger_grandfather_nothing_wrongly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            scaffold_runtime_repo(root)
            old = {"claim_id": "old", "type": "descriptive"}
            new = {"claim_id": "new", "type": "descriptive"}
            write_json(root, "contracts/claims.yaml", {"claims": {"malformed": True}})
            init_git_fixture_repo(root)
            write_json(root, "contracts/claims.yaml", {"claims": [old]})
            commit(root, "Register the old claim")
            lock_hypotheses(root, "H1")
            path = root / "docs/prereg/analysis_plan.lock.md"
            path.write_text(path.read_text().replace("status: locked", 'status: "locked"', 1))
            commit(root, "Lock with a quoted status line")
            write_json(root, "contracts/claims.yaml", {"claims": [old, new]})
            commit(root, "Add a post-lock claim")
            with chdir(root):
                lock, _ = gates.load_prereg_lock(Path("docs/prereg/analysis_plan.lock.md"), expected_phase="2b")
                self.assertEqual(set(gates._prelock_claims([old, new], lock)), {"old"})
            shallow = Path(tmp) / "shallow"
            cloned = run(root, "git", "clone", "--depth", "1", root.as_uri(), str(shallow))
            self.assertEqual(cloned.returncode, 0, cloned.stderr)
            with chdir(shallow):
                self.assertEqual(gates._prelock_claims([old, new], lock), {})

if __name__ == "__main__":
    unittest.main()
