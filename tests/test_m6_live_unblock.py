"""Attended owner records, advisory reviews and merge recovery through real CLIs.

All model executables are offline fixtures; git uses a local bare remote.
The fixture post-merge suite runs the production calibration and venue gates.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from runtime_test_utils import REPO_ROOT, init_git_fixture_repo, scaffold_runtime_repo, write_json, write_task, write_text


KERNEL_ROOT = Path(os.environ.get("M6_UNBLOCK_KERNEL_ROOT", REPO_ROOT))


class LiveUnblockTests(unittest.TestCase):
    def fixture(self, tmp, *, mode="empirical", advisory=True, objection=False, fail=False, production=False):
        root = Path(tmp) / "repo"
        if production:
            shutil.copytree(KERNEL_ROOT, root, ignore=shutil.ignore_patterns(
                ".git", ".xv", ".local", ".swarm", "__pycache__", "*.pyc"))
        else:
            scaffold_runtime_repo(root, mode=mode)
        framework = json.loads((REPO_ROOT / "contracts/framework.json").read_text())
        framework["review_bundle"]["min_separation_seconds"] = 0
        write_json(root, "contracts/framework.json", framework)
        write_text(root, f"contracts/program_templates/{mode}.yaml",
                   (REPO_ROOT / f"contracts/program_templates/{mode}.yaml").read_text())
        write_task(root, "backlog", "T990", schema="v2", task_kind="repair" if production else "analysis", workstream="W1",
                   extra_frontmatter={"repair_source_task": "T060", "repair_source_task_kind": "analysis",
                                      "repair_source_complexity_tier": "M"} if production else None,
                   complexity_tier="M", allowed_paths=["reports/tables/cycle.txt"],
                   outputs=["reports/tables/cycle.txt"], gates=["python scripts/noop_gate.py"],
                   recon_waiver="The offline fixture writes a fixed declared output.",
                   success_criteria=[{"id": "SC1", "statement": "Declared output exists",
                                      "verification": "python scripts/noop_gate.py"}])
        for rel in (() if production else ("docs/prereg/analysis_plan.lock.md", "docs/prereg/lock_a.md")):
            path = root / rel
            front, body = path.read_text().split("\n---\n", 1)
            front = front.replace("status: draft", "status: locked").replace("locked_at_utc: null", "locked_at_utc: 2026-07-10T12:00:00Z")
            front = front.replace("locked_sha256: null", "locked_sha256: " + hashlib.sha256(body.encode()).hexdigest())
            front = front.replace("locked_by: null", "locked_by: Fixture Owner").replace("lock_version: 0", "lock_version: 1")
            path.write_text(front + "\n---\n" + body)
        for rel in ("contracts/venue.yaml", "contracts/authorship.yaml", "contracts/manuscript_sections.yaml",
                    "reports/paper/index.qmd", "reports/paper/registry.json"):
            write_text(root, rel, (REPO_ROOT / rel).read_text())
        # Keep the fixture suite narrow while running both production gates.
        # It also proves the suite sees the committed done candidate.
        gate = f'''import sys
from pathlib import Path
sys.path.insert(0, {str(KERNEL_ROOT / "scripts")!r})
import quality_gates as q
import inspect
release = "--release" in sys.argv
results = {{"referee_calibration": q.gate_referee_calibration(release=release),
           "venue_compliance": q.gate_venue_compliance(**({{"release": release}} if "release" in inspect.signature(q.gate_venue_compliance).parameters else {{}}))}}
for name, result in results.items():
    print(name, "ok=" + str(result.ok), result.details)
if not release:
    assert Path(".orchestrator/done/T990_task.md").is_file()
raise SystemExit({int(fail)} or int(any(not result.ok for result in results.values())))
'''
        if not production:
            write_text(root, "scripts/quality_gates.py", gate)
        init_git_fixture_repo(root)
        bindir = Path(tmp) / "bin"
        bindir.mkdir()
        claude = f'''#!{sys.executable}
import json, sys
from pathlib import Path
if "--version" in sys.argv:
    print("offline fixture")
    raise SystemExit(0)
prompt = sys.stdin.read()
if "Return referee_family exactly as" in prompt:
    c, _ = json.JSONDecoder().raw_decode(prompt.split("\\nCONTEXT:\\n", 1)[1])
    verdict = {("not_supported" if objection else "supported")!r}
    p = {{"referee_family": "claude", "overall": verdict,
         "verdicts": [{{s["identifier_key"]: k, "verdict": verdict,
                       "evidence_pointer": c["declared_outputs"][0]["path"] + ":1", "note": "Offline evidence"}}
                      for k, s in c["required_verdicts"].items()],
         "opened_artifacts": [{{"path": a["path"], "quoted_span": Path(a["path"]).read_text().splitlines()[a["challenge_line"] - 1]}}
                              for a in c["kernel_sampled_artifacts"]]}}
else:
    p = {{"proposals": [{{"action": "triage_confirm", "task_id": "T990", "note": "Bounded offline task"}}]}}
print(json.dumps({{"result": "```json\\n" + json.dumps(p) + "\\n```",
                  "modelUsage": {{"fixture-model": {{"inputTokens": 10, "outputTokens": 10}}}}, "total_cost_usd": 0}}))
'''
        write_text(bindir, "claude", claude).chmod(0o755)
        write_text(bindir, "codex", f'''#!{sys.executable}
from pathlib import Path
p = Path("reports/tables/cycle.txt")
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text("Offline cycle output.\\n")
print("offline Worker complete")
''').chmod(0o755)
        self.env = {**os.environ, "PATH": str(bindir) + os.pathsep + os.environ["PATH"],
                    "SWARM_UNATTENDED_I_UNDERSTAND": "1"}
        for name in ("SWARM_EVENT_REPO_ROOT", "SWARM_REFEREE_OUTPUT_ROOT", "SWARM_CONTAINS_MOCK_SCIENCE"):
            self.env.pop(name, None)
        self.worktrees = Path(tmp) / "worktrees"
        if advisory:
            self.cli(root, "referee-advisory", "--human-id", "Owner", "--reason", "Attended fixture")
        self.cli(root, "triage", "--task", "T990", "--planner-backend", "claude")
        return root

    def cli(self, root, *args, ok=True):
        cp = subprocess.run([sys.executable, str(KERNEL_ROOT / "scripts/swarm.py"), *args],
                            cwd=root, env={**self.env, "SWARM_REPO_ROOT": str(root)},
                            text=True, capture_output=True, timeout=60)
        if ok:
            self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        return cp

    def cycle(self, root, *extra):
        return self.cli(root, "supervise", "--once", "--runner", "local", "--executor-backend", "codex",
                        "--planner-backend", "claude", "--referee-backend", "claude",
                        "--worktree-parent", str(self.worktrees), *extra)

    def prepare(self, tmp, **kwargs):
        root = self.fixture(tmp, **kwargs)
        self.cycle(root)
        self.cycle(root)
        return root

    def git(self, root, *args):
        return subprocess.run(["git", "-C", str(root), *args], check=True, text=True, capture_output=True).stdout.strip()

    def review(self):
        path = sorted((self.worktrees / "wt-T990/reports/status/reviews").glob("T990_*.json"))[-1]
        return path, json.loads(path.read_text())

    def events(self, root):
        return [json.loads(line) for line in (root / "reports/status/events/events.jsonl").read_text().splitlines()]

    def approve(self, root):
        return self.cli(root, "approve-merge", "T990", "--human-id", "Owner")

    def kernel(self, root, code, *, ok=True):
        prefix = f"import sys; sys.path.insert(0, {str(KERNEL_ROOT / 'scripts')!r}); "
        cp = subprocess.run([sys.executable, "-c", prefix + code], cwd=root,
                            env={**self.env, "SWARM_REPO_ROOT": str(root)},
                            text=True, capture_output=True, timeout=180)
        if ok:
            self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        return cp

    def merge_step(self, root, *, unattended=False):
        args = ["supervise", "--once", "--worktree-parent", str(self.worktrees)]
        if unattended:
            args.append("--unattended")
        return json.loads(self.kernel(root, f"import swarm, json; print(json.dumps(swarm._step_merge(swarm.build_parser().parse_args({args!r}))))").stdout.splitlines()[-1])

    def interrupt_merge(self, root, *, done=False, verified=False):
        self.approve(root)
        pre = self.git(root, "rev-parse", "HEAD")
        tip = self.git(root, "rev-parse", "T990_task")
        if done:
            cp = self.kernel(root, f"""import swarm
from unittest.mock import patch
original = swarm.swarm_events.append_event
def append(repo, event, **kwargs):
    if event['event'] == 'merge_verified':
        if {verified!r}:
            original(repo, event, **kwargs)
        raise SystemExit('fixture_merge_interrupted')
    return original(repo, event, **kwargs)
with patch.object(swarm.swarm_events, 'append_event', side_effect=append):
    swarm._step_merge(swarm.build_parser().parse_args(['supervise', '--once']))
""", ok=False)
            self.assertIn("fixture_merge_interrupted", cp.stderr)
            self.assertTrue((root / ".orchestrator/done/T990_task.md").is_file())
        else:
            cp = self.kernel(root, """import swarm
from unittest.mock import patch
original = swarm._run
def run(command, **kwargs):
    result = original(command, **kwargs)
    if command[:3] == ['git', 'merge', '--ff-only']:
        raise SystemExit('fixture_merge_interrupted')
    return result
with patch.object(swarm, '_run', side_effect=run):
    swarm._step_merge(swarm.build_parser().parse_args(['supervise', '--once']))
""", ok=False)
            self.assertIn("fixture_merge_interrupted", cp.stderr)
        return pre, tip

    def test_cycle_aborts_when_merge_mismatch_journal_append_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.approve(root)
            dirty = root / "README.md"
            dirty.write_text(dirty.read_text() + "\nOwner work\n")
            head = self.git(root, "rev-parse", "HEAD")
            remote = self.git(root, "ls-remote", "origin", "refs/heads/main")
            args = ['supervise', '--once', '--worktree-parent', str(self.worktrees)]
            self.kernel(root, f"""import swarm
from contextlib import ExitStack
from unittest.mock import patch
original_run, original_append = swarm._run, swarm.swarm_events.append_event
mutations, later_steps = [], []
def run(command, **kwargs):
    if command[0] == 'git' and (command[1] in ('reset', 'add', 'commit', 'push')
            or command[1:3] == ['worktree', 'remove'] or command[1:3] in (['branch', '-d'], ['branch', '-D'])):
        mutations.append(command)
    return original_run(command, **kwargs)
def append(repo, event, **kwargs):
    if event['event'] == 'merge_state_mismatch':
        raise OSError('fixture_journal_unwritable')
    return original_append(repo, event, **kwargs)
with ExitStack() as stack:
    stack.enter_context(patch.object(swarm, '_run', side_effect=run))
    stack.enter_context(patch.object(swarm.swarm_events, 'append_event', side_effect=append))
    for name in ('sync', 'reap', 'tick', 'referee', 'judge'):
        stack.enter_context(patch.object(swarm, '_step_' + name, return_value={{}}))
    for name in ('sweep', 'clean', 'repair', 'plan', 'escalate', 'account'):
        stack.enter_context(patch.object(swarm, '_step_' + name,
                                        side_effect=lambda *a, step=name, **kw: later_steps.append(step) or {{}}))
    error = None
    try:
        swarm._supervise_cycle(swarm.build_parser().parse_args({args!r}))
    except OSError as exc:
        error = str(exc)
assert not later_steps, later_steps
assert not mutations, mutations
assert error == 'fixture_journal_unwritable', error
""")
            self.assertEqual(self.git(root, "rev-parse", "HEAD"), head)
            self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main"), remote)
            self.assertTrue(dirty.read_text().endswith("\nOwner work\n"))
            self.assertTrue((self.worktrees / "wt-T990").is_dir())
            self.assertTrue(self.git(root, "rev-parse", "--verify", "T990_task"))

    def test_cycle_recovers_before_reaping_unclaimed_active_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.interrupt_merge(root, done=True)
            orphan = write_task(root, "active", "T991", state="active")
            self.git(root, "add", str(orphan))
            self.git(root, "commit", "-m", "Fixture active task without claim or worktree")
            head = self.git(root, "rev-parse", "HEAD")
            remote = self.git(root, "ls-remote", "origin", "refs/heads/main")
            orphan_bytes = orphan.read_bytes()
            start = len(self.events(root))
            args = ['supervise', '--once', '--worktree-parent', str(self.worktrees)]
            self.kernel(root, f"""import swarm
from unittest.mock import patch
repo = swarm._repo_root()
assert swarm._merge_inflight_task_ids(repo) == {{'T990'}}
assert swarm._merge_journal_records(repo, 'T990')[1] is None
assert 'T991' not in swarm.swarm_claims.read_claims(repo, 'origin')
assert not (swarm.Path({str(self.worktrees)!r}) / 'wt-T991').exists()
original = swarm._run
mutations = []
def run(command, **kwargs):
    if command[0] == 'git' and (command[1] in ('reset', 'add', 'commit', 'push')
            or command[1:3] == ['worktree', 'remove'] or command[1:3] in (['branch', '-d'], ['branch', '-D'])):
        mutations.append(command)
    return original(command, **kwargs)
with patch.object(swarm, '_run', side_effect=run):
    result = swarm._supervise_cycle(swarm.build_parser().parse_args({args!r}))
assert not mutations, mutations
assert result['held'], result
assert result['merge']['held'], result
""")
            self.assertEqual(self.git(root, "rev-parse", "HEAD"), head)
            self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main"), remote)
            self.assertEqual(orphan.read_bytes(), orphan_bytes)
            self.assertFalse((root / ".orchestrator/backlog/T991_task.md").exists())
            self.assertTrue((self.worktrees / "wt-T990").is_dir())
            self.assertTrue(self.git(root, "rev-parse", "--verify", "T990_task"))
            events = self.events(root)[start:]
            self.assertEqual([e['step'] for e in events if e['event'] == 'supervisor_step_completed'], ['MERGE'])
            self.assertEqual(len([e for e in events if e['event'] == 'merge_state_mismatch']), 1)

    def test_merge_pins_approved_tip_during_branch_advance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.approve(root)
            tip = self.git(root, "rev-parse", "T990_task")
            self.kernel(root, f"""import swarm
from unittest.mock import patch
original = swarm._run
def run(command, **kwargs):
    if command[:3] == ['git', 'merge', '--ff-only']:
        original(['git', 'commit', '--allow-empty', '-m', 'Unapproved extra commit'],
                 cwd={str(self.worktrees / 'wt-T990')!r}, check=True)
    return original(command, **kwargs)
with patch.object(swarm, '_run', side_effect=run):
    result = swarm._step_merge(swarm.build_parser().parse_args(['supervise', '--once']))
assert result['merged'] == ['T990'], result
""")
            extra = self.git(root, "rev-parse", "T990_task")
            self.assertNotEqual(extra, tip)
            self.assertEqual(self.git(root, "merge-base", "HEAD", extra), tip)
            started = [e for e in self.events(root) if e["event"] == "merge_started"][-1]
            self.assertEqual(started["tip_sha"], tip)

    def test_merge_refuses_unexpected_head_after_fast_forward(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.approve(root)
            tip = self.git(root, "rev-parse", "T990_task")
            remote = self.git(root, "ls-remote", "origin", "refs/heads/main")
            self.kernel(root, """import swarm
from unittest.mock import patch
original = swarm._run
def run(command, **kwargs):
    result = original(command, **kwargs)
    if command[:3] == ['git', 'merge', '--ff-only']:
        original(['git', 'commit', '--allow-empty', '-m', 'Unexpected HEAD'], cwd=swarm._repo_root(), check=True)
    return result
with patch.object(swarm, '_run', side_effect=run):
    result = swarm._step_merge(swarm.build_parser().parse_args(['supervise', '--once']))
assert not result['merged'] and result['refused'], result
""")
            self.assertEqual(self.git(root, "rev-parse", "HEAD^"), tip)
            self.assertEqual(self.git(root, "log", "-1", "--format=%s"), "Unexpected HEAD")
            self.assertTrue((root / "reports/tables/cycle.txt").exists())
            self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main"), remote)
            mismatches = [e for e in self.events(root) if e["event"] == "merge_state_mismatch"]
            self.assertEqual(len(mismatches), 1)
            self.assertEqual(mismatches[0]["expected"]["head"], [tip])
            self.assertEqual(mismatches[0]["actual"]["head"], self.git(root, "rev-parse", "HEAD"))

    def test_interrupted_recovery_preserves_unrelated_commit(self):
        for done in (False, True):
            with self.subTest(done=done), tempfile.TemporaryDirectory() as tmp:
                root = self.prepare(tmp)
                self.interrupt_merge(root, done=done)
                self.git(root, "commit", "--allow-empty", "-m", "Unrelated owner work")
                head = self.git(root, "rev-parse", "HEAD")
                remote = self.git(root, "rev-parse", "origin/main")
                task = next((root / ".orchestrator").glob("*/T990_task.md"))
                task_bytes = task.read_bytes()
                result = self.merge_step(root)
                self.assertEqual(self.git(root, "rev-parse", "HEAD"), head)
                self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main").split()[0], remote)
                self.assertEqual(result["refused"], [{"task_id": "T990", "reason": "merge_state_mismatch"}])
                self.assertEqual(task.read_bytes(), task_bytes)
                self.assertTrue(any(e["event"] == "merge_state_mismatch" and e["escalation"] for e in self.events(root)))

    def test_interrupted_recovery_preserves_unrelated_dirty_file(self):
        for done, staged in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(done=done, staged=staged), tempfile.TemporaryDirectory() as tmp:
                root = self.prepare(tmp)
                self.interrupt_merge(root, done=done)
                head = self.git(root, "rev-parse", "HEAD")
                dirty = root / "README.md"
                dirty.write_text(dirty.read_text() + "\nUnrelated owner work\n")
                content = dirty.read_bytes()
                if staged:
                    self.git(root, "add", "README.md")
                index = self.git(root, "diff", "--cached")
                result = self.merge_step(root)
                self.assertEqual(dirty.read_bytes(), content)
                self.assertEqual(self.git(root, "rev-parse", "HEAD"), head)
                self.assertEqual(self.git(root, "diff", "--cached"), index)
                self.assertEqual(result["refused"], [{"task_id": "T990", "reason": "merge_state_mismatch"}])

    def test_verified_recovery_refuses_unattended_advisory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.interrupt_merge(root, done=True, verified=True)
            head = self.git(root, "rev-parse", "HEAD")
            remote = self.git(root, "rev-parse", "origin/main")
            result = self.merge_step(root, unattended=True)
            self.assertEqual(result["refused"], [{"task_id": "T990", "reason": "advisory_requires_owner"}])
            self.assertEqual(self.git(root, "rev-parse", "HEAD"), head)
            self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main").split()[0], remote)
            self.assertTrue(any(e.get("escalation_class") == "advisory_requires_owner" for e in self.events(root)))

    def test_verified_recovery_refuses_moved_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.interrupt_merge(root, done=True, verified=True)
            self.git(root, "commit", "--allow-empty", "-m", "Unverified owner work")
            head = self.git(root, "rev-parse", "HEAD")
            remote = self.git(root, "rev-parse", "origin/main")
            result = self.merge_step(root)
            self.assertEqual(result["refused"], [{"task_id": "T990", "reason": "merge_state_mismatch"}])
            self.assertEqual(self.git(root, "rev-parse", "HEAD"), head)
            self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main").split()[0], remote)

    def test_verified_recovery_requires_matching_owner_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.interrupt_merge(root, done=True, verified=True)
            journal = root / "reports/status/events/events.jsonl"
            journal.write_text("\n".join(json.dumps(e) for e in self.events(root) if e["event"] != "approve_merge") + "\n")
            remote = self.git(root, "rev-parse", "origin/main")
            result = self.merge_step(root)
            self.assertEqual(result["refused"], [{"task_id": "T990", "reason": "merge_state_mismatch"}])
            self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main").split()[0], remote)

    def test_recovery_uses_recorded_review_after_branch_authority_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            _, tip = self.interrupt_merge(root, done=True, verified=True)
            head = self.git(root, "rev-parse", "HEAD")
            remote = self.git(root, "ls-remote", "origin", "refs/heads/main")
            path, review = self.review()
            review["referee_authority"] = "gating"
            path.write_text(json.dumps(review))
            self.git(self.worktrees / "wt-T990", "add", str(path))
            self.git(self.worktrees / "wt-T990", "commit", "-m", "Changed review authority")
            result = self.merge_step(root, unattended=True)
            self.assertFalse(result["merged"])
            self.assertIn(result["refused"][0]["reason"], {"merge_state_mismatch", "advisory_requires_owner"})
            self.assertEqual(self.git(root, "rev-parse", "HEAD"), head)
            self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main"), remote)
            started = [e for e in self.events(root) if e["event"] == "merge_started"][-1]
            owner = [e for e in self.events(root) if e["event"] == "approve_merge"][-1]
            self.assertEqual(started["tip_sha"], tip)
            self.assertEqual(started["referee_authority"], "advisory")
            blob = subprocess.run(["git", "show", f"{tip}:{started['review_path']}"], cwd=root,
                                  check=True, capture_output=True).stdout
            self.assertEqual(started["review_sha256"], hashlib.sha256(blob).hexdigest())
            self.assertEqual(started["owner_record_sha256"], owner["owner_record_sha256"])

    def test_recovery_rejects_missing_or_changed_review_and_owner_bindings(self):
        fields = ("tip_sha", "review_path", "review_sha256", "referee_authority", "owner_record_sha256")
        cases = [(field, None) for field in fields] + [
            ("review_sha256", "0" * 64), ("referee_authority", "gating"), ("owner_record_sha256", "0" * 64)]
        for field, value in cases:
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as tmp:
                root = self.prepare(tmp)
                self.interrupt_merge(root, done=True, verified=True)
                head = self.git(root, "rev-parse", "HEAD")
                remote = self.git(root, "ls-remote", "origin", "refs/heads/main")
                events = self.events(root)
                started = [e for e in events if e["event"] == "merge_started"][-1]
                if value is None:
                    started.pop(field, None)
                else:
                    started[field] = value
                (root / "reports/status/events/events.jsonl").write_text(
                    "\n".join(json.dumps(e) for e in events) + "\n")
                result = self.merge_step(root)
                self.assertEqual(result["refused"], [{"task_id": "T990", "reason": "merge_state_mismatch"}])
                self.assertEqual(self.git(root, "rev-parse", "HEAD"), head)
                self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main"), remote)
                self.assertEqual(len([e for e in self.events(root) if e["event"] == "merge_state_mismatch"]), 1)

    def test_recovery_preserves_edited_copied_reports_and_index(self):
        for change in ("untracked", "staged", "unstaged_after_copy", "changed_source"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                root = self.prepare(tmp)
                self.interrupt_merge(root)
                head = self.git(root, "rev-parse", "HEAD")
                remote = self.git(root, "ls-remote", "origin", "refs/heads/main")
                _, review = self.review()
                rel = next(iter(review["referee_reports"]))
                source, report = root / ".swarm/referee_pending" / rel, root / rel
                report.parent.mkdir(parents=True, exist_ok=True)
                report.write_bytes(source.read_bytes())
                if change == "unstaged_after_copy":
                    self.git(root, "add", rel)
                edited = report.read_bytes() + b"\nOwner report edit\n"
                report.write_bytes(edited)
                if change == "staged":
                    self.git(root, "add", rel)
                if change == "changed_source":
                    source.write_bytes(edited)
                index = self.git(root, "diff", "--cached")
                task = next((root / ".orchestrator").glob("*/T990_task.md"))
                task_bytes = task.read_bytes()
                result = self.merge_step(root)
                self.assertEqual(report.read_bytes(), edited)
                self.assertEqual(self.git(root, "rev-parse", "HEAD"), head)
                self.assertEqual(self.git(root, "diff", "--cached"), index)
                self.assertEqual(task.read_bytes(), task_bytes)
                self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main"), remote)
                self.assertEqual(result["refused"], [{"task_id": "T990", "reason": "merge_state_mismatch"}])
                mismatch = [e for e in self.events(root) if e["event"] == "merge_state_mismatch"]
                self.assertEqual(len(mismatch), 1)
                if change == "changed_source":
                    self.assertIn(rel, mismatch[0]["actual"]["error"])
                else:
                    self.assertTrue(any(rel in line for line in mismatch[0]["actual"]["dirty"]))

    def test_mismatch_cycle_preserves_projection_and_recovery_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.interrupt_merge(root, done=True, verified=True)
            pending = write_task(root, "active", "T991", state="blocked")
            self.git(root, "add", str(pending))
            self.git(root, "commit", "-m", "Owner work with pending projection")
            head = self.git(root, "rev-parse", "HEAD")
            remote = self.git(root, "ls-remote", "origin", "refs/heads/main")
            task_bytes = pending.read_bytes()
            start = len(self.events(root))
            cycle = self.cycle(root)
            self.assertEqual(self.git(root, "rev-parse", "HEAD"), head)
            self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main"), remote)
            self.assertEqual(pending.read_bytes(), task_bytes)
            self.assertFalse((root / ".orchestrator/blocked/T991_task.md").exists())
            self.assertTrue((self.worktrees / "wt-T990").is_dir())
            self.assertTrue(self.git(root, "rev-parse", "--verify", "T990_task"))
            self.assertIn('"held": true', cycle.stdout)
            events = self.events(root)[start:]
            self.assertEqual(len([e for e in events if e["event"] == "merge_state_mismatch"]), 1)
            steps = [e["step"] for e in events if e["event"] == "supervisor_step_completed"]
            self.assertEqual(steps, ["MERGE"])  # an inflight merge recovers before any other step

    def test_hold_survives_next_cycle_until_owner_clears_all_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.fixture(tmp)
            self.kernel(root, """import swarm
repo = swarm._repo_root()
for task_id in ('T989', 'T990'):
    swarm._record_swarm_event(repo, {'event': 'merge_state_mismatch', 'task_id': task_id})
# An unbound record must not clear the hold.
swarm._record_swarm_event(repo, {'event': 'clear_merge_hold', 'actor': 'HumanOwner'})
""")
            before = self.events(root)
            head = self.git(root, "rev-parse", "HEAD")
            remote = self.git(root, "ls-remote", "origin", "refs/heads/main")
            cycle = self.cycle(root)
            added = self.events(root)[len(before):]
            self.assertEqual([e["event"] for e in added], ["supervisor_held"])
            self.assertTrue(json.loads(cycle.stdout)["held"])
            self.assertEqual(added[0]["mismatch_event"], before[-2])
            self.assertEqual(self.git(root, "rev-parse", "HEAD"), head)
            self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main"), remote)
            self.cli(root, "clear-merge-hold", "--human-id", "Owner", "--reason", "State reconciled")
            cleared = self.events(root)[-1]
            self.assertEqual(cleared["event"], "clear_merge_hold")
            self.assertEqual(cleared["human_id"], "Owner")
            self.assertEqual(cleared["reason"], "State reconciled")
            resumed_at = len(self.events(root))
            self.cycle(root)
            self.assertTrue(any(e.get("step") == "SYNC" for e in self.events(root)[resumed_at:]))
            self.assertEqual(len([e for e in self.events(root) if e["event"] == "supervisor_held"]), 1)
            self.kernel(root, "import swarm; swarm._record_swarm_event(swarm._repo_root(), {'event': 'merge_state_mismatch', 'task_id': 'T992'})")
            self.assertTrue(json.loads(self.cycle(root).stdout)["held"])

    def test_clear_merge_hold_requires_main_integration_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.fixture(tmp)
            linked = Path(tmp) / "linked"
            self.git(root, "worktree", "add", "-b", "other", str(linked))
            for checkout in (linked, root):
                with self.subTest(checkout=checkout):
                    if checkout == root:
                        self.git(root, "checkout", "-b", "other-main")
                    before = self.events(root)
                    cp = self.cli(checkout, "clear-merge-hold", "--human-id", "Owner",
                                  "--reason", "Reconciled", ok=False)
                    self.assertNotEqual(cp.returncode, 0)
                    self.assertIn("clear_merge_hold_requires_main_integration_checkout", cp.stderr)
                    self.assertEqual(self.events(root), before)

    def test_recovery_validates_pending_reports_before_any_mutation(self):
        for done, verified in ((False, False), (True, False), (True, True)):
            for change in ("changed", "missing"):
                with self.subTest(done=done, verified=verified, change=change), tempfile.TemporaryDirectory() as tmp:
                    root = self.prepare(tmp)
                    self.interrupt_merge(root, done=done, verified=verified)
                    _, review = self.review()
                    rel = next(iter(review["referee_reports"]))
                    source = root / ".swarm/referee_pending" / rel
                    # Verified/done candidates contain public reports; preserve the
                    # absent-copy witness for the interrupted fast-forward case.
                    if not done:
                        self.assertFalse((root / rel).exists())
                    if change == "changed":
                        source.write_bytes(source.read_bytes() + b"\nChanged pending report\n")
                    else:
                        source.unlink()
                    head = self.git(root, "rev-parse", "HEAD")
                    remote = self.git(root, "ls-remote", "origin", "refs/heads/main")
                    args = ['supervise', '--once', '--executor-backend', 'codex', '--planner-backend', 'claude',
                            '--referee-backend', 'claude', '--worktree-parent', str(self.worktrees)]
                    self.kernel(root, f"""import swarm
from unittest.mock import patch
original = swarm._run
mutations = []
def run(command, **kwargs):
    if command[0] == 'git' and command[1] in ('reset', 'add', 'commit', 'push'):
        mutations.append(command)
    return original(command, **kwargs)
with patch.object(swarm, '_run', side_effect=run), patch.object(swarm, '_block_base_task', wraps=swarm._block_base_task) as block:
    result = swarm._supervise_cycle(swarm.build_parser().parse_args({args!r}))
assert not mutations, mutations
assert not block.called, block.call_args_list
assert result['held'], result
assert result['merge']['refused'] == [{{'task_id': 'T990', 'reason': 'merge_state_mismatch'}}], result
""")
                    self.assertEqual(self.git(root, "rev-parse", "HEAD"), head)
                    self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main"), remote)
                    mismatch = [e for e in self.events(root) if e["event"] == "merge_state_mismatch"][-1]
                    self.assertIn("referee_report_binding_invalid", mismatch["actual"]["error"])
                    self.assertTrue((self.worktrees / "wt-T990").is_dir())

    def test_unverified_done_recovery_holds_without_blocking_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.interrupt_merge(root, done=True)
            head = self.git(root, "rev-parse", "HEAD")
            remote = self.git(root, "ls-remote", "origin", "refs/heads/main")
            args = ['supervise', '--once', '--worktree-parent', str(self.worktrees)]
            self.kernel(root, f"""import swarm
from unittest.mock import patch
with patch.object(swarm, '_block_base_task', wraps=swarm._block_base_task) as block:
    result = swarm._supervise_cycle(swarm.build_parser().parse_args({args!r}))
assert not block.called, block.call_args_list
assert result['held'], result
""")
            self.assertEqual(self.git(root, "rev-parse", "HEAD"), head)
            self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main"), remote)
            self.assertTrue((root / ".orchestrator/done/T990_task.md").is_file())
            self.assertTrue((self.worktrees / "wt-T990").is_dir())

    def test_state_mismatch_stops_before_other_merge_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.approve(root)
            dirty = root / "README.md"
            dirty.write_text(dirty.read_text() + "\nOwner work\n")
            head = self.git(root, "rev-parse", "HEAD")
            self.kernel(root, """import swarm
from unittest.mock import patch
contexts = swarm._task_branch_contexts(swarm._repo_root())
contexts['T991'] = dict(contexts['T990'], task_id='T991')
original = swarm._latest_approving_review
def latest(context):
    assert context['task_id'] != 'T991', 'merge continued after mismatch'
    return original(context)
with patch.object(swarm, '_task_branch_contexts', return_value=contexts), patch.object(swarm, '_latest_approving_review', side_effect=latest):
    result = swarm._step_merge(swarm.build_parser().parse_args(['supervise', '--once']))
assert result['refused'] == [{'task_id': 'T990', 'reason': 'dirty_base'}], result
""")
            self.assertEqual(self.git(root, "rev-parse", "HEAD"), head)
            self.assertTrue(dirty.read_text().endswith("\nOwner work\n"))
            self.assertEqual(len([e for e in self.events(root) if e["event"] == "merge_state_mismatch"]), 1)
            self.assertFalse(next(e for e in self.events(root) if e["event"] == "merge_skipped_dirty_base").get("escalation", False))

    def test_normal_publication_preserves_concurrent_commit_and_pins_verified_sha(self):
        for boundary in ("verified", "push"):
            with self.subTest(boundary=boundary), tempfile.TemporaryDirectory() as tmp:
                root = self.prepare(tmp)
                self.approve(root)
                remote = self.git(root, "ls-remote", "origin", "refs/heads/main").split()[0]
                self.kernel(root, f"""import swarm
from unittest.mock import patch
original_run, original_append = swarm._run, swarm.swarm_events.append_event
def advance():
    original_run(['git', 'commit', '--allow-empty', '-m', 'Concurrent owner commit'], cwd=swarm._repo_root(), check=True)
def append(repo, event, **kwargs):
    result = original_append(repo, event, **kwargs)
    if event['event'] == 'merge_verified' and {boundary!r} == 'verified':
        advance()
    return result
def run(command, **kwargs):
    if command[:3] == ['git', 'push', 'origin'] and {boundary!r} == 'push' and any(':main' in arg or ':refs/heads/main' in arg for arg in command):
        advance()
    return original_run(command, **kwargs)
with patch.object(swarm, '_run', side_effect=run), patch.object(swarm.swarm_events, 'append_event', side_effect=append):
    swarm._step_merge(swarm.build_parser().parse_args(['supervise', '--once']))
""")
                verified = [e for e in self.events(root) if e["event"] == "merge_verified"][-1]["post_merge_sha"]
                self.assertEqual(self.git(root, "log", "-1", "--format=%s"), "Concurrent owner commit")
                self.assertEqual(self.git(root, "rev-parse", "HEAD^"), verified)
                published = self.git(root, "ls-remote", "origin", "refs/heads/main").split()[0]
                self.assertIn(published, {remote, verified})
                if boundary == "verified":
                    self.assertEqual(published, remote)
                    self.assertEqual(len([e for e in self.events(root) if e["event"] == "merge_state_mismatch"]), 1)
                else:
                    self.assertEqual(published, verified)

    def test_recovery_publication_pins_verified_sha_with_existing_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            pre, _ = self.interrupt_merge(root, done=True, verified=True)
            verified = self.git(root, "rev-parse", "HEAD")
            self.kernel(root, f"""import swarm
from unittest.mock import patch
original = swarm._run
def run(command, **kwargs):
    if command[:3] == ['git', 'push', 'origin']:
        assert {f'{verified}:refs/heads/main'!r} in command, command
        assert {f'--force-with-lease=main:{pre}'!r} in command, command
        original(['git', 'commit', '--allow-empty', '-m', 'Recovery owner commit'], cwd=swarm._repo_root(), check=True)
    return original(command, **kwargs)
with patch.object(swarm, '_run', side_effect=run):
    result = swarm._step_merge(swarm.build_parser().parse_args(['supervise', '--once']))
assert result['merged'] == ['T990'], result
""")
            self.assertEqual(self.git(root, "log", "-1", "--format=%s"), "Recovery owner commit")
            self.assertEqual(self.git(root, "rev-parse", "HEAD^"), verified)
            self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main").split()[0], verified)

    def test_unattended_uses_committed_advisory_authority(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            path, review = self.review()
            review["referee_authority"] = "gating"
            path.write_text(json.dumps(review))
            result = self.merge_step(root, unattended=True)
            self.assertEqual(result["refused"], [{"task_id": "T990", "reason": "advisory_requires_owner"}])
            self.assertFalse((root / ".orchestrator/done/T990_task.md").exists())

    def test_approval_refuses_uncommitted_review_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            path, _ = self.review()
            path.write_bytes(path.read_bytes() + b"\n")
            cp = self.cli(root, "approve-merge", "T990", "--human-id", "Owner", ok=False)
            self.assertNotEqual(cp.returncode, 0)
            self.assertIn("review_worktree_differs", cp.stdout + cp.stderr)

    def test_approval_expect_tip_refuses_stale_tip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            tip = self.git(root, "rev-parse", "T990_task")
            cp = self.cli(root, "approve-merge", "T990", "--human-id", "Owner", "--expect-tip", "0" * 40, ok=False)
            self.assertIn("tip_changed", cp.stdout + cp.stderr)
            self.cli(root, "approve-merge", "T990", "--human-id", "Owner", "--expect-tip", tip)

    def test_waiting_for_approval_does_not_rejudge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            tip = self.git(root, "rev-parse", "T990_task")
            reviews = len([e for e in self.events(root) if e["event"] == "review_recorded"])
            self.cycle(root)
            self.assertEqual(self.git(root, "rev-parse", "T990_task"), tip)
            self.assertEqual(len([e for e in self.events(root) if e["event"] == "review_recorded"]), reviews)

    def test_blocked_task_is_not_awaiting_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            # The base projection can be active after dispatch.
            task = next(p for p in (root / ".orchestrator").glob("*/T990_task.md"))
            task.write_text(task.read_text().replace("State: active", "State: blocked").replace("State: backlog", "State: blocked"))
            self.assertNotIn("T990", json.loads(self.cli(root, "status", "--json").stdout)["awaiting_owner_approval"])

    def test_deleted_report_blocks_only_its_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.approve(root)
            # Keep the next context separate and observe that it is visited.
            result = self.kernel(root, """import swarm
from unittest.mock import patch
contexts = swarm._task_branch_contexts(swarm._repo_root())
context = contexts['T990']
contexts['T991'] = dict(context, task_id='T991')
original = swarm._latest_approving_review
def latest(candidate):
    if candidate['task_id'] == 'T991':
        print('next_task_visited')
        return None
    return original(candidate)
for report in (swarm._repo_root() / swarm.REFEREE_PENDING_DIR).rglob('T990_*.json'):
    report.unlink()
with patch.object(swarm, '_task_branch_contexts', return_value=contexts), patch.object(swarm, '_latest_approving_review', side_effect=latest):
    result = swarm._step_merge(swarm.build_parser().parse_args(['supervise', '--once']))
assert result['refused'] == [{'task_id': 'T990', 'reason': 'referee_report_binding_invalid'}], result
assert swarm.load_tasks(swarm.load_framework_contract(swarm._repo_root()))['T990'].state == 'blocked'
""")
            self.assertIn("next_task_visited", result.stdout)
            self.assertTrue(any(e['event'] == 'merge_refused_review_binding' for e in self.events(root)))

    def test_recovery_precheck_refusal_cleans_copied_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            pre, _ = self.interrupt_merge(root)
            for source in (root / ".swarm/referee_pending/reports/status/referee_reports").glob("*.json"):
                write_text(root, "reports/status/referee_reports/" + source.name, source.read_text())
            result = self.merge_step(root, unattended=True)
            self.assertEqual(result["refused"][0]["reason"], "advisory_requires_owner")
            self.assertEqual(self.git(root, "rev-parse", "HEAD"), pre)
            self.assertFalse(list((root / "reports/status/referee_reports").glob("*.json")))
            self.assertTrue(any(e['event'] == 'merge_reverted' and e['pre_merge_sha'] == pre for e in self.events(root)))
            self.assertNotIn("dirty_base", str(self.merge_step(root)))

    def test_default_and_release_perimeter_require_attestation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.approve(root)
            self.cycle(root)
            self.kernel(root, """import quality_gates as q
from unittest.mock import patch
assert not q.gate_referee_calibration().ok
with patch.object(q, 'check_program_conformance', return_value=q.GateResult(True, {})), patch.object(q, '_collect_gate_results', return_value={}):
    assert not q.gate_program_conformance(release_perimeter=True).ok
""")
            self.cli(root, "attest-release", "--human-id", "Owner", "--reason", "Release fixture", "--tasks", "T990")
            self.kernel(root, "import quality_gates as q; assert q.gate_referee_calibration().ok")

    def test_release_assembly_write_requires_attestation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.approve(root)
            self.cycle(root)
            # Inventory-only members used by the release-assembly fixtures.
            for rel in ("contracts/schemas/release_manifest_v1.yaml", "contracts/schemas/kernel_interface_v1.json",
                        "contracts/schemas/pack_config_v1.json"):
                write_text(root, rel, (REPO_ROOT / rel).read_text())
            for rel in ("reports/paper/references.bib", "reports/paper/_quarto.yml", "reports/paper/paper_values.json",
                        "data/processed/panels/daily_rollup_panel.csv", "data/processed/l1_rent/daily_l1_rent_decomposition.csv"):
                write_text(root, rel, "{}\n")
            write_text(root, "reports/status/releases/README.md", "# Release fixtures\n")
            code = """import release_assembly as r
q = r._load_quality_gates_module()
# Keep production calibration, venue and perimeter calls. The fixture does
# not supply the unrelated paper, retention and empirical release surfaces.
from unittest.mock import patch
from contextlib import ExitStack
with ExitStack() as stack:
    for name in r.ALL_STAGE4_GATE_NAMES:
        if name not in {'referee_calibration', 'program_conformance', 'venue_compliance'}:
            stack.enter_context(patch.object(q, 'gate_' + name, return_value=q.GateResult(True, {})))
    stack.enter_context(patch.object(q, 'check_program_conformance', return_value=q.GateResult(True, {})))
    stack.enter_context(patch.object(q, '_collect_gate_results', return_value={}))
    r.main(['--write', '--release-date', '2026-11-26'])
"""
            cp = self.kernel(root, code, ok=False)
            self.assertNotEqual(cp.returncode, 0)
            self.assertIn("referee_calibration", cp.stdout + cp.stderr)
            self.cli(root, "attest-release", "--human-id", "Owner", "--reason", "Release fixture", "--tasks", "T990")
            self.kernel(root, "import generate_disclosure as d; from pathlib import Path; d.generate_disclosure(Path.cwd(), Path('reports/paper/disclosure.md'))")
            self.kernel(root, code)
            self.assertTrue((root / "reports/status/releases/release_2026-11-26.json").is_file())

    def test_post_merge_gates_portable_and_release_journal_disclosed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.approve(root)
            self.cycle(root)
            self.assertTrue((root / ".orchestrator/done/T990_task.md").is_file())
            disclosure = (root / "reports/paper/disclosure.md").read_text()
            self.assertNotIn('"event":"approve_merge"', disclosure)
            self.assertNotIn('"event":"referee_advisory"', disclosure)
            self.assertNotIn('"event":"attest_release"', disclosure)
            linked, clone = Path(tmp) / "second-task", Path(tmp) / "clone"
            self.git(root, "worktree", "add", "-b", "T991_task", str(linked))
            self.git(root, "clone", "--local", str(root), str(clone))
            for checkout in (linked, clone):
                self.assertFalse((checkout / "reports/status/events/events.jsonl").exists())
                self.kernel(checkout, """import quality_gates as q
assert q.gate_referee_calibration(release=False).ok
assert q.gate_venue_compliance().ok
""")
            cp = self.kernel(root, "import quality_gates as q; assert q.gate_referee_calibration(release=True).ok", ok=False)
            self.assertNotEqual(cp.returncode, 0)
            self.cli(root, "attest-release", "--human-id", "Owner", "--reason", "Release portable evidence", "--tasks", "T990")
            self.kernel(root, """import generate_disclosure as d, quality_gates as q
from pathlib import Path
d.generate_disclosure(Path.cwd(), Path('reports/paper/disclosure.md'))
assert q.gate_referee_calibration(release=True).ok
assert q.gate_venue_compliance(release=True).ok
""")
            self.assertIn("Release portable evidence", (root / "reports/paper/disclosure.md").read_text())

    def test_full_production_gate_set_after_merge_in_worktree_and_clone(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp, production=True)
            self.assertTrue(self.git(root, "ls-remote", "origin", "refs/swarm/claims/T990"))
            self.approve(root)
            merged = self.cycle(root)
            self.assertTrue((root / ".orchestrator/done/T990_task.md").is_file(), merged.stdout)
            self.assertFalse(self.git(root, "ls-remote", "origin", "refs/swarm/claims/T990"))
            linked, clone = Path(tmp) / "second-task", Path(tmp) / "clone"
            self.git(root, "worktree", "add", "-b", "T991_task", str(linked))
            self.git(root, "clone", "--local", str(root), str(clone))
            for checkout in (linked, clone):
                self.assertFalse((checkout / "reports/status/events/events.jsonl").exists())
                cp = self.kernel(checkout, "import quality_gates as q; raise SystemExit(q.main(['--json']))", ok=False)
                results = json.loads(cp.stdout)["results"]
                self.assertTrue(all(result["ok"] for result in results.values()),
                                {name: result for name, result in results.items() if not result["ok"]})

    def test_live_claim_held_until_verified_candidate_pushed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            ref = "refs/swarm/claims/T990"
            claim_sha = self.git(root, "rev-parse", ref)
            pre = self.git(root, "rev-parse", "HEAD")
            second = Path(tmp) / "second-session"
            self.git(root, "clone", str(root) + ".origin.git", str(second))
            marker = Path(tmp) / "competing-claim.json"
            real_git = shutil.which("git")
            # Observe the real CLI immediately before its verified-candidate
            # push; all git operations and the competing claim remain real.
            write_text(Path(tmp) / "bin", "git", f'''#!{sys.executable}
import dataclasses, json, os, subprocess, sys
from pathlib import Path
if sys.argv[1:3] == ['push', 'origin'] and sys.argv[3].endswith((':main', ':refs/heads/main')):
    root = Path({str(root)!r})
    def git(*args):
        return subprocess.run([{real_git!r}, '-C', str(root), *args], text=True, capture_output=True, check=True).stdout.strip()
    events = [json.loads(line) for line in (root / 'reports/status/events/events.jsonl').read_text().splitlines()]
    assert any(e['event'] == 'merge_verified' and e.get('task_id') == 'T990' for e in events)
    assert not git('for-each-ref', '--format=%(objectname)', {ref!r})
    assert git('ls-remote', 'origin', {ref!r}).split()[0] == {claim_sha!r}
    assert git('ls-remote', 'origin', 'refs/heads/main').split()[0] == {pre!r}
    sys.path.insert(0, {str(KERNEL_ROOT / 'scripts')!r})
    import swarm_claims
    result = swarm_claims.claim_task(Path({str(second)!r}), 'origin', 'T990', session_id='second-session', branch='T990_competing')
    assert not result.ok and result.reason == 'claim_exists', result
    Path({str(marker)!r}).write_text(json.dumps(dataclasses.asdict(result)))
os.execv({real_git!r}, [{real_git!r}, *sys.argv[1:]])
''').chmod(0o755)
            self.approve(root)
            merged = self.cycle(root)
            self.assertTrue((root / ".orchestrator/done/T990_task.md").is_file(), merged.stdout)
            self.assertEqual(json.loads(marker.read_text())["reason"], "claim_exists")
            self.assertEqual(self.git(root, "ls-remote", "origin", "refs/heads/main").split()[0],
                             self.git(root, "rev-parse", "HEAD"))
            self.assertFalse(self.git(root, "ls-remote", "origin", ref))
            events = [e for e in self.events(root) if e.get("task_id") == "T990"]
            names = [e["event"] for e in events]
            self.assertLess(names.index("merge_local_claim_removed"), names.index("merge_verified"))
            self.assertLess(names.index("merge_verified"), names.index("task_done"))
            self.assertLess(names.index("task_done"), names.index("claim_released"))
            removed = next(e for e in events if e["event"] == "merge_local_claim_removed")
            self.assertEqual((removed["ref"], removed["sha"]), (ref, claim_sha))

    def test_calibration_keeps_uncovered_family_evaluation_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.approve(root)
            self.cycle(root)
            self.kernel(root, """import quality_gates as q
from pathlib import Path
from unittest.mock import patch
report = next(Path('reports/status/referee_reports').glob('*.json'))
other = report.with_name('T991_other.json')
other.write_text('{"referee_family":"codex"}')
Path('reports/status/referee_calibration.json').write_text('{}')
def calibration(**kwargs):
    return [] if kwargs.get('required_family') else ['claude:failing_evaluation']
with patch.object(q, 'calibration_report_failures', side_effect=calibration):
    result = q.gate_referee_calibration(release=False)
assert not result.ok, result
assert any('failing_evaluation' in failure for failure in result.details['failures']), result
""")

    def test_attended_without_marker_and_unchanged_containment_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.fixture(tmp, advisory=False)
            self.assertFalse((root / ".swarm/containment.json").exists())
            self.cycle(root)
            for command in (("supervise", "--once", "--unattended"), ("loop",), ("tmux-start",)):
                cp = self.cli(root, *command, "--executor-backend", "codex", "--planner-backend", "claude",
                              "--referee-backend", "claude", ok=False)
                self.assertNotEqual(cp.returncode, 0)
                self.assertIn("containment", cp.stdout + cp.stderr)

    def test_wait_then_approved_merge_reports_and_gates_in_every_mode(self):
        for mode in ("empirical", "modeling", "hybrid"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = self.prepare(tmp, mode=mode)
                _, review = self.review()
                self.assertEqual(review["decision"]["outcome"], "approve", review)
                self.assertEqual(review["referee_authority"], "advisory")
                self.assertFalse(list((root / "reports/status/referee_reports").glob("*.json")))
                self.assertTrue(list((root / ".swarm/referee_pending").rglob("T990_*.json")))
                status = json.loads(self.cli(root, "status", "--json").stdout)
                self.assertEqual(status["awaiting_owner_approval"], ["T990"])
                self.approve(root)
                merged = self.cycle(root)
                self.assertTrue((root / ".orchestrator/done/T990_task.md").is_file(), merged.stdout)
                changed = self.git(root, "show", "--format=", "--name-only", "HEAD").splitlines()
                self.assertIn(".orchestrator/done/T990_task.md", changed)
                self.assertTrue(any(p.startswith("reports/status/referee_reports/") for p in changed))
                for event in self.events(root):
                    if event["event"] in {"merge_started", "task_done"}:
                        self.assertTrue(event["attended"])
                        self.assertEqual(event["human_id"], "Owner")
                self.assertTrue(any(e["event"] == "merge_verified" for e in self.events(root)))

    def test_changed_tip_invalidates_merge_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.approve(root)
            self.git(self.worktrees / "wt-T990", "commit", "--allow-empty", "-m", "New tip")
            self.cycle(root)
            self.assertIn("T990", json.loads(self.cli(root, "status", "--json").stdout)["awaiting_owner_approval"])
            self.assertFalse((root / ".orchestrator/done/T990_task.md").exists())

    def test_changed_review_invalidates_merge_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.approve(root)
            path, _ = self.review()
            path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
            self.cycle(root)
            self.assertIn("T990", json.loads(self.cli(root, "status", "--json").stdout)["awaiting_owner_approval"])
            self.assertFalse((root / ".orchestrator/done/T990_task.md").exists())

    def test_judge_refuses_without_advisory_setting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.fixture(tmp, advisory=False)
            self.cli(root, "referee-advisory", "--human-id", "Owner", "--reason", "No advisory authority", "--off")
            self.cycle(root)
            self.cycle(root)
            _, review = self.review()
            self.assertIn("referee_panel_uncalibrated:claude", str(review))
            self.assertNotEqual(review["decision"]["outcome"], "approve")

    def test_objecting_advisory_referee_still_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp, objection=True)
            _, review = self.review()
            self.assertEqual(review["referee_authority"], "advisory")
            self.assertNotEqual(review["decision"]["outcome"], "approve")
            self.assertFalse((root / ".orchestrator/done/T990_task.md").exists())

    def test_unattended_escalates_advisory_even_with_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.approve(root)
            waivers = [arg for kind in ("aws_credentials", "ssh_private_key", "gcloud_adc", "netrc", "docker_auth")
                       for arg in ("--waive-credential-class", kind)]
            self.cli(root, "attest-containment", "--attested-by", "Owner", "--note", "Offline fixture only", *waivers)
            self.cli(root, "ack-vendor-policy", "--vendor", "fixture", "--acked-by", "Owner", "--note", "Offline fixture only")
            self.cycle(root, "--unattended")
            self.assertFalse((root / ".orchestrator/done/T990_task.md").exists())
            self.assertTrue(any(e.get("escalation_class") == "advisory_requires_owner" for e in self.events(root)))

    def rollback(self, tmp, *, crash):
        root = self.prepare(tmp, fail=True)
        self.approve(root)
        pre = self.git(root, "rev-parse", "HEAD")
        if crash:
            self.interrupt_merge(root)
        self.cycle(root)
        self.assertEqual(self.git(root, "rev-parse", "HEAD^"), pre)
        self.assertTrue((root / ".orchestrator/blocked/T990_task.md").is_file())
        self.assertFalse((root / "reports/tables/cycle.txt").exists())
        self.assertFalse(list((root / "reports/status/referee_reports").glob("*.json")))
        reverted = [e for e in self.events(root) if e["event"] == "merge_reverted"]
        self.assertEqual(reverted[-1]["pre_merge_sha"], pre)
        # Both production gates must have passed on the done candidate before
        # the fixture's deliberate suite failure triggered rollback.
        self.assertIn("venue_compliance ok=True", reverted[-1]["quality_output_tail"])
        self.assertIn("referee_calibration ok=True", reverted[-1]["quality_output_tail"])

    def test_failed_suite_rolls_back_done_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.rollback(tmp, crash=False)

    def test_crash_after_fast_forward_reuses_recorded_pre_merge_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.rollback(tmp, crash=True)

    def test_release_attestation_binds_manifest_and_is_disclosed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            self.approve(root)
            self.cycle(root)
            def release():
                return subprocess.run([sys.executable, "scripts/quality_gates.py", "--release"], cwd=root,
                                      text=True, capture_output=True, env=self.env, timeout=30)
            self.assertNotEqual(release().returncode, 0)
            record = json.loads(self.cli(root, "attest-release", "--human-id", "Owner", "--reason", "Owner accepts advisory review",
                                         "--tasks", "T990").stdout)
            self.assertIn("T990", record["run_manifest_sha256s"])
            self.cli(root, "attest-release", "--human-id", "Owner", "--reason", "All advisory tasks", "--all-advisory")
            subprocess.run([sys.executable, str(KERNEL_ROOT / "scripts/generate_disclosure.py"), "--repo-root", str(root)],
                           check=True, capture_output=True, env=self.env)
            self.assertEqual(release().returncode, 0, release().stdout)
            disclosure = (root / "reports/paper/disclosure.md").read_text()
            for fact in ("referee authority `advisory`", "advisory setting", "attest_release", "Owner accepts advisory review"):
                self.assertIn(fact, disclosure)
            manifest = next((root / "reports/status/swarm_runs").glob("T990_*.json"))
            manifest.write_text(manifest.read_text() + "\n")
            self.assertNotEqual(release().returncode, 0)
            self.assertNotEqual(self.cli(root, "attest-release", "--human-id", "Owner", "--reason", "Changed run",
                                         "--all-advisory", ok=False).returncode, 0)

    def test_owner_records_refuse_linked_checkout_and_wrong_branch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.prepare(tmp)
            linked = self.worktrees / "wt-T990"
            commands = [("approve-merge", "T990", "--human-id", "Owner"),
                        ("referee-advisory", "--human-id", "Owner", "--reason", "Fixture"),
                        ("attest-release", "--human-id", "Owner", "--reason", "Fixture", "--all-advisory")]
            for args in commands:
                cp = self.cli(linked, *args, ok=False)
                self.assertIn("requires_main_integration_checkout", cp.stdout + cp.stderr)
            self.git(root, "checkout", "-b", "wrong-owner-branch")
            for args in commands:
                cp = self.cli(root, *args, ok=False)
                self.assertIn("requires_main_integration_checkout", cp.stdout + cp.stderr)


if __name__ == "__main__":
    unittest.main()
