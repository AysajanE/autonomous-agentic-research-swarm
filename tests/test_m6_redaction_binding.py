from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import posixpath
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from runtime_test_utils import (
    REPO_ROOT, chdir, init_git_fixture_repo, scaffold_runtime_repo, write_json, write_text,
)
from test_m3a_science_gates import _write_lock
from test_m3b_referee import (
    RefereeFixture, _fixture_root, _materialize_release_surface, quality_gates as gates, swarm,
)
import test_m3b_batch2 as literature_tests
from swarm_taskfile import (
    HOST_CONFIGURATION_ALLOWLIST, RUN_RECORD_SYSTEM_ROOTS, _redact_host_paths, run_record_host_paths,
)


VERIFIED_TEXT = '+/- df["a"]/df["b"] (p-c)/p β/γ "/data/raw"'
literature = literature_tests.literature


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def _reasons(result) -> set[str]:
    return {failure["reason"] for failure in result.details.get("failures", [])}


def _legacy_sample_redaction(text: str) -> str:
    """Frozen pre-lane detector/replacement for the root-free 100 KB sample."""
    boundary = r'(?:(?<![A-Za-z0-9_./~<\\])|(?<=\\n)|(?<=\\t)|(?<=\\")|(?<=(?<![\w./~-])-[A-Za-z]))'
    path_chars = r'''[^\s"'<>`\\,;)\]}]'''
    right = r'''(?=$|[\s"',;)\]}])'''
    allowed = {"/tmp", "/dev/null"} | {
        path for paths in HOST_CONFIGURATION_ALLOWLIST.values() for path in paths if path.startswith("/")
    }
    exemptions = [match.span() for match in re.finditer(
        boundary + r'''(?!file:)[A-Za-z][A-Za-z0-9+.-]*://[^\s"'<>]+''', text, re.IGNORECASE)]
    exemptions.extend(match.span() for match in re.finditer(
        r'<(?:CHECKOUT|HOME|WORKTREE|HOST_PATH)>(?:/' + path_chars + r'*)?', text))
    exemptions.extend(match.span() for match in re.finditer(
        boundary + '(?:' + '|'.join(re.escape(path) for path in sorted(allowed)) + ')' + right, text))
    matches = [match for match in re.finditer(boundary + '/' + path_chars + '+', text)
               if not any(start <= match.start() < end for start, end in exemptions)
               and not posixpath.normpath(match.group()).startswith(RUN_RECORD_SYSTEM_ROOTS)]
    for match in reversed(matches):
        text = text[:match.start()] + "<HOST_PATH>" + text[match.end():]
    return text


class RedactionBindingTests(unittest.TestCase):
    def test_referee_source_hash_survives_redaction_and_rejects_changed_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer_root = Path(tmp) / "writer"
            fixture = RefereeFixture(writer_root)
            source = VERIFIED_TEXT + f" {writer_root}/source {Path.home()}/source"
            artifact = write_text(writer_root, "reports/validation/referee_sample.txt", source + "\n")
            ledger_path = writer_root / "contracts/claims.yaml"
            ledger = json.loads(ledger_path.read_text())
            ledger["claims"][0]["supporting_artifacts"][0]["sha256"] = _sha(artifact)
            write_json(writer_root, "contracts/claims.yaml", ledger)
            fixture.write_mock()
            self.assertEqual(fixture.run()[0], 0)
            path, report = fixture.latest_report()
            opened = report["opened_artifacts"][0]
            self.assertEqual(opened["quoted_span_sha256"], hashlib.sha256(source.encode()).hexdigest())
            self.assertIn("<CHECKOUT>/source <HOME>/source", opened["quoted_span"])
            self.assertFalse(gates._run_record_has_host_path(path.read_text()))
            root = Path(tmp) / "gate"
            shutil.copytree(writer_root, root)
            path = root / path.relative_to(writer_root)
            artifact = root / artifact.relative_to(writer_root)
            self.assertNotEqual(opened["quoted_span"], _redact_host_paths(source, root))
            with chdir(root):
                result = gates.gate_referee_report_validity()
            self.assertTrue(result.ok, result.details)

            # Change only a character swallowed by redaction. Refresh whole-file
            # bindings so the source-line hash, rather than a stale file hash,
            # must catch it even though the displayed quote stays identical.
            artifact.write_text(source.replace("/df", "/dg", 1) + "\n")
            ledger["claims"][0]["supporting_artifacts"][0]["sha256"] = _sha(artifact)
            write_json(root, "contracts/claims.yaml", ledger)
            opened["sha256"] = _sha(artifact)
            sampled = swarm._kernel_sampled_artifacts(root, fixture.task_id)
            report["sampled_artifacts"] = [swarm._public_sampled_artifact(item) for item in sampled]
            write_json(root, path.relative_to(root).as_posix(), report)
            with chdir(root):
                result = gates.gate_referee_report_validity()
            self.assertFalse(result.ok)
            self.assertTrue(any("referee_opened_artifact_quote_mismatch" in f for f in result.details["failures"]), result.details)

    def test_referee_display_is_informational_and_hash_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RefereeFixture(Path(tmp) / "repo")
            fixture.write_mock()
            self.assertEqual(fixture.run()[0], 0)
            path, original = fixture.latest_report()
            for mutation in ("display", "missing_hash", "bad_hash"):
                with self.subTest(mutation=mutation):
                    report = json.loads(json.dumps(original))
                    opened = report["opened_artifacts"][0]
                    if mutation == "display":
                        opened["quoted_span"] += "!"
                    elif mutation == "missing_hash":
                        opened.pop("quoted_span_sha256")
                    else:
                        opened["quoted_span_sha256"] = "0" * 64
                    write_json(fixture.root, path.relative_to(fixture.root).as_posix(), report)
                    with chdir(fixture.root):
                        result = gates.gate_referee_report_validity()
                    self.assertEqual(result.ok, mutation == "display", result.details)

    def test_surrogate_quote_is_invalid_and_escalates_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RefereeFixture(Path(tmp) / "repo")
            fixture.write_mock(quoted_span_override="\ud83d")
            code, output = fixture.run()
            self.assertEqual(code, 1)
            self.assertTrue(any("referee_opened_artifact_quote_mismatch" in f for f in output["failures"]))
            _, report = fixture.latest_report()
            self.assertFalse(report["valid"])
            self.assertEqual(report["opened_artifacts"][0]["quoted_span_sha256"],
                             hashlib.sha256(b"primary evidence").hexdigest())
            events = swarm.swarm_events.read_events(fixture.root)[0]
            self.assertTrue(any(event.get("event") == "referee_report_invalid"
                                and event.get("escalation") is True for event in events))
            escalations = fixture.root / "reports/status/events/escalations.jsonl"
            self.assertTrue(any(json.loads(line).get("event") == "referee_report_invalid"
                                for line in escalations.read_text().splitlines()))

    def test_multi_paragraph_artifact_uses_same_nonblank_challenge_in_writer_and_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = RefereeFixture(Path(tmp) / "repo")
            artifact = write_text(fixture.root, "reports/validation/referee_sample.txt",
                                  "\nFirst paragraph.\n\n  \nSecond paragraph.\n\nThird paragraph.\n")
            for seed in range(20):
                challenge = dict(raw=artifact.read_bytes(), seed=str(seed), task_id=fixture.task_id,
                                 claim_id="FIXTURE-CLAIM", path="reports/validation/referee_sample.txt")
                self.assertEqual(swarm._artifact_quote_challenge(**challenge),
                                 gates._referee_quote_challenge(**challenge))
            ledger = json.loads((fixture.root / "contracts/claims.yaml").read_text())
            ledger["claims"][0]["supporting_artifacts"][0]["sha256"] = _sha(artifact)
            write_json(fixture.root, "contracts/claims.yaml", ledger)
            fixture.write_mock()
            self.assertEqual(fixture.run()[0], 0)
            with chdir(fixture.root):
                result = gates.gate_referee_report_validity()
            self.assertTrue(result.ok, result.details)

    def test_owner_waiver_hash_binds_journaled_pair_and_rejects_changed_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            fixture = RefereeFixture(root, task_kind="writing", workstream="W7")
            fixture.write_mock()
            self.assertEqual(fixture.run()[0], 0)
            _materialize_release_surface(fixture)
            with _fixture_root(root), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(swarm.cmd_referee_waiver(argparse.Namespace(
                    task=fixture.task_id, human_id="owner-1", reason=VERIFIED_TEXT)), 0)
            manifest_sha = _sha(fixture.manifest)
            recorded = swarm._referee_owner_waiver(root, task_id=fixture.task_id, run_manifest_sha256=manifest_sha)
            self.assertIsNotNone(recorded)
            self.assertEqual(recorded["reason"], _redact_host_paths(VERIFIED_TEXT, root))
            with chdir(root):
                result = gates.gate_referee_release_evidence()
            self.assertTrue(result.ok, result.details)
            journal = root / "reports/status/events/events.jsonl"
            events = [json.loads(line) for line in journal.read_text().splitlines()]
            for event in events:
                if event.get("event") == "referee_owner_waiver":
                    event["reason"] += "!"
            journal.write_text("".join(json.dumps(event) + "\n" for event in events))
            self.assertIsNone(swarm._referee_owner_waiver(root, task_id=fixture.task_id, run_manifest_sha256=manifest_sha))
            with chdir(root):
                result = gates.gate_referee_release_evidence()
            self.assertFalse(result.ok)
            self.assertTrue(any("referee_release_panel_quorum" in failure
                                for failure in result.details["failures"]), result.details)

    def test_recall_gate_uses_source_hash_across_roots_and_rejects_changed_strategy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _, corpus_path = literature_tests.LiteratureTest()._corpus(root)
            corpus = json.loads(corpus_path.read_text())
            primary = corpus["search_strategy"]
            source = VERIFIED_TEXT + f" {root}/source {Path.home()}/source"
            primary["inclusion_criteria"] = [source]
            write_json(root, corpus_path.relative_to(root).as_posix(), corpus)
            for name, family in (("primary", "codex"), ("recall", "claude")):
                write_json(root, f"reports/status/swarm_runs/{name}.json", {"run_id": name, "executor": {"tool": family}})
            search = write_json(root, "recall.json", {
                "schema_version": literature.RECALL_REQUEST_SCHEMA_VERSION,
                "primary_run_manifest": "reports/status/swarm_runs/primary.json",
                "recall_run_manifest": "reports/status/swarm_runs/recall.json",
                "primary_search_strategy": primary,
                "search_strategy": {"databases": ["recall"], "queries": ["recall"],
                    "inclusion_criteria": [source], "executor_family": "claude"},
                "retrieved": [],
            })
            output = root / "reports/status/recall_audit/audit.json"
            literature.recall_audit(repo=root, search_path=search, output=output, cluster_threshold=2)
            original = json.loads(output.read_text())
            self.assertFalse(gates._run_record_has_host_path(output.read_text()))
            writer_root = root
            root = Path(tmp) / "gate"
            shutil.copytree(writer_root, root)
            output = root / output.relative_to(writer_root)
            search = root / search.relative_to(writer_root)
            self.assertNotEqual(original["primary_search_strategy"], _redact_host_paths(primary, root))
            with chdir(root):
                result = gates.gate_recall_audit()
            self.assertTrue(result.ok, result.details)
            for field in ("primary_search_strategy", "recall_search_strategy"):
                with self.subTest(field=field):
                    report = json.loads(json.dumps(original))
                    report[field]["inclusion_criteria"][0] += "!"
                    write_json(root, output.relative_to(root).as_posix(), report)
                    with chdir(root):
                        result = gates.gate_recall_audit()
                    self.assertTrue(result.ok, result.details)
            write_json(root, output.relative_to(root).as_posix(), original)
            original_search = json.loads(search.read_text())
            for field in ("primary_search_strategy", "search_strategy"):
                with self.subTest(source_field=field):
                    payload = json.loads(json.dumps(original_search))
                    payload[field]["inclusion_criteria"][0] = source.replace("/df", "/dg", 1)
                    write_json(root, "recall.json", payload)
                    with chdir(root):
                        result = gates.gate_recall_audit()
                    self.assertFalse(result.ok)
                    self.assertIn("recall_audit_query_manifest_unverified", _reasons(result))

    def test_dense_writer_matches_legacy_100kb_and_redacts_1mb_under_five_seconds(self):
        block = "/srv/a /srv/b /opt/custom/file " * 30 + "https://up/a/b <HOST_PATH>/cache /usr/bin/tool /dev/null\n"
        text = (block * (1_000_000 // len(block) + 1))[:1_000_000]
        sample = text[:100_000]
        self.assertEqual(_redact_host_paths(sample, Path("/unused/repo")), _legacy_sample_redaction(sample))
        self._assert_redacted_under_five_seconds(text)

    def _assert_redacted_under_five_seconds(self, text):
        started = time.perf_counter()
        try:
            result = subprocess.run([
                sys.executable, "-c",
                "import sys; from pathlib import Path; "
                "sys.path.insert(0, sys.argv[1]); "
                "from swarm_taskfile import _redact_host_paths; "
                "sys.stdout.write(_redact_host_paths(sys.stdin.read(), Path('/unused/repo')))",
                str(REPO_ROOT / "scripts"),
            ], input=text, text=True, capture_output=True, timeout=5, check=True)
        except subprocess.TimeoutExpired:
            self.fail("1 MB redaction exceeded 5 seconds")
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 5.0, f"1 MB redaction took {elapsed:.3f}s")
        self.assertFalse(run_record_host_paths(result.stdout))

    def test_url_exposure_chain_1mb_redacts_under_five_seconds(self):
        chain = "/a?u=x://b),"
        self._assert_redacted_under_five_seconds((chain * (1_000_000 // len(chain) + 1))[:1_000_000])

    def test_scheme_like_run_1mb_redacts_under_five_seconds(self):
        self._assert_redacted_under_five_seconds("a+" * 500_000)

    def test_url_scheme_scan_preserves_existing_exemptions(self):
        for scheme in ("https", "a+" * 1_000 + "x", "İ", "ı", "ſ", "K", "x-file", "file+http"):
            text = f"{scheme}://up/a),/internal/b"
            with self.subTest(scheme=scheme[:20]):
                self.assertFalse(run_record_host_paths(text))
        self.assertTrue(run_record_host_paths("file:///internal/a"))

    def test_replacement_rechecks_url_exemptions(self):
        text = "GET /proxy?u=http://up/a),/internal/b"
        self.assertEqual(_redact_host_paths(text, Path("/unused/repo")), "GET <HOST_PATH>),<HOST_PATH>")

    def test_seeded_20000_writer_outputs_pass_host_path_gate(self):
        rng = random.Random(20261126)
        tokens = ["GET ", "/proxy?u=", "http://up/a", "https://up/b", "/internal/b", "/srv/a",
                  "),", ",", " ", "(", ")", '"', "'", ";", "[", "]", "a", "=", "β/γ",
                  "file:///srv/a", "<HOST_PATH>/x", "\\n", "\\t", "//up/a", "/tmp", "/usr/bin/x"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            scaffold_runtime_repo(root)
            init_git_fixture_repo(root)
            outputs = []
            for index in range(20_000):
                text = "".join(rng.choices(tokens, k=rng.randint(1, 20)))
                output = _redact_host_paths(text, root)
                self.assertFalse(run_record_host_paths(output), (index, text, output))
                outputs.append(output)
            write_json(root, "reports/status/swarm_runs/fuzz.json", outputs)
            _git(root, "add", "reports/status/swarm_runs/fuzz.json")
            with chdir(root):
                result = gates.gate_run_record_host_paths()
            self.assertTrue(result.ok, result.details)

    def test_shallow_clone_names_missing_history_only_with_active_lock(self):
        for mode, phase in (("empirical", "2b"), ("modeling", "lock_a"), ("hybrid", "2b")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "repo"
                scaffold_runtime_repo(root, mode=mode)
                init_git_fixture_repo(root)
                if phase == "2b":
                    starter, _ = gates.load_prereg_lock(REPO_ROOT / "docs/prereg/analysis_plan.lock.md", expected_phase=phase)
                    body = starter["body"]
                else:
                    body = "# Registered model\n"
                analysis_path = root / gates.PREREG_PHASE_FILES["2b"]
                analysis_draft = analysis_path.read_text()
                path, _ = _write_lock(root, phase, body)
                if phase != "2b":
                    path.replace(root / gates.PREREG_PHASE_FILES[phase])
                    analysis_path.write_text(analysis_draft)
                _git(root, "add", ".")
                _git(root, "commit", "-m", "Activate lock")
                shallow = Path(tmp) / "shallow"
                _git(root, "clone", "--depth", "1", root.as_uri(), str(shallow))
                self.assertEqual(_git(shallow, "rev-parse", "--is-shallow-repository"), "true")
                with chdir(shallow):
                    lock, _ = gates.load_prereg_lock(Path(gates.PREREG_PHASE_FILES[phase]), expected_phase=phase)
                    self.assertEqual(gates._prelock_claims([{"claim_id": "C1"}], lock), {})
                    for gate in (gates.gate_prereg_conformance, gates.gate_prereg_lock_coverage, gates.gate_statistical_reporting):
                        result = gate()
                        self.assertFalse(result.ok, result.details)
                        self.assertIn("prereg_history_shallow", _reasons(result), result.details)
                    lock_path = shallow / gates.PREREG_PHASE_FILES[phase]
                    locked_text = lock_path.read_text()
                    lock_path.write_text(locked_text.replace("status: locked", "status: draft"))
                    self.assertEqual(gates._prereg_history_failures(), [])
                    lock_path.write_text(locked_text)
                _git(shallow, "fetch", "--unshallow")
                with chdir(shallow):
                    self.assertEqual(gates._prereg_history_failures(), [])
                    self.assertIn("active_prereg_lock_missing_journal_event", _reasons(gates.gate_prereg_lock_coverage()))

    def test_locked_clone_and_linked_worktree_need_matching_journal_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            scaffold_runtime_repo(root)
            init_git_fixture_repo(root)
            starter, _ = gates.load_prereg_lock(REPO_ROOT / "docs/prereg/analysis_plan.lock.md", expected_phase="2b")
            lock_path, _ = _write_lock(root, "2b", starter["body"])
            _git(root, "add", ".")
            _git(root, "commit", "-m", "Activate lock")
            lock, _ = gates.load_prereg_lock(lock_path, expected_phase="2b")
            event = {"event": "prereg_locked", **{key: lock[key] for key in (
                "phase", "status", "locked_at_utc", "locked_sha256", "lock_version")}}
            swarm.swarm_events.append_event(root, event)
            linked, clone = Path(tmp) / "linked", Path(tmp) / "clone"
            _git(root, "worktree", "add", "--detach", str(linked))
            _git(root, "clone", root.as_uri(), str(clone))
            for tree in (linked, clone):
                with self.subTest(tree=tree.name), chdir(tree):
                    self.assertEqual(gates._prereg_history_failures(), [])
                    result = gates.gate_prereg_lock_coverage()
                    self.assertFalse(result.ok)
                    self.assertIn("active_prereg_lock_missing_journal_event", _reasons(result))
                    swarm.swarm_events.append_event(tree, event)
                    result = gates.gate_prereg_lock_coverage()
                    self.assertTrue(result.ok, result.details)


    def test_last_pass_keeps_legitimate_urls_when_text_is_already_clean(self):
        import swarm_taskfile
        value = "GET /proxy?u=http://up/a),/internal/b see https://example.org/docs/page"
        out = swarm_taskfile._redact_host_paths(value, Path("/nonexistent-root-for-redaction-test"))
        self.assertIn("https://example.org/docs/page", out)
        self.assertNotIn("/internal/b", out)
        self.assertEqual(swarm_taskfile.run_record_host_paths(out), [])

if __name__ == "__main__":
    unittest.main()
