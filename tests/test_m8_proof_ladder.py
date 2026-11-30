from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/m8_proof_ladder"
spec = importlib.util.spec_from_file_location("proof_ladder", ROOT / "scripts/proof_ladder.py")
ladder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ladder)
DATE = "2026-01-01T00:00:00Z"
UPDATED = "2026-01-02T00:00:00Z"


class PackFixture:
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.repo = self.base / "pack"
        self.repo.mkdir()
        self.claims = []

    def put(self, path, content):
        target = self.repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def put_json(self, path, value):
        return self.put(path, json.dumps(value, indent=2) + "\n")

    def ref(self, path):
        return {"path": path, "sha256": ladder.sha(self.repo / path)}

    def write_ledger(self):
        self.put_json("contracts/claims.yaml", {"schema_version": "research_swarm.claims.v1", "claims": self.claims})

    def status_path(self, cid):
        return f"reports/proofs/{cid}/status.json"

    def status(self, cid="TH-1"):
        return ladder.read_json(self.repo / self.status_path(cid))

    def save(self, status):
        self.put_json(self.status_path(status["claim_id"]), status)

    def snapshot(self, cid="TH-1"):
        return ladder.read_json(self.repo / f"reports/proofs/{cid}/verification.json")

    def add(self, level="P4", cid="TH-1", headline=False):
        claim = {"claim_id": cid, "type": "theoretical", "headline": headline,
                 "falsification_spec": {"domain": {"x": [-1, 1]}, "seed": 5,
                                        "inequalities": ["x ** 2 >= 0"], "comparative_statics": []}}
        self.claims.append(claim)
        self.write_ledger()
        prefix = f"reports/proofs/{cid}"
        self.put(f"{prefix}/statement.md", "For every declared input the stated relation holds.\n")
        status = {"schema_version": "research_swarm.proof_status.v1", "claim_id": cid,
                  "level": level, "author_vendor": "vendor-a", "created_at": DATE,
                  "updated_at": UPDATED, "manuscript": self.ref(f"{prefix}/statement.md")}
        if level == "P4":
            project = f"{prefix}/lean"
            self.put(f"{project}/Challenge.lean", "theorem result : True := by sorry\n")
            self.put(f"{project}/Solution.lean", "theorem result : True := True.intro\n")
            self.put(f"{project}/lean-toolchain", self.pin + "\n")
            self.put(f"{project}/lakefile.toml", 'name = "fixture"\n[leanOptions]\nautoImplicit = false\nrelaxedAutoImplicit = false\n[[lean_lib]]\nname = "Challenge"\nroots = ["Challenge"]\n[[lean_lib]]\nname = "Solution"\nroots = ["Solution"]\n')
            self.put_json(f"{project}/lake-manifest.json", {"version": "1.1.0", "packagesDir": ".lake/packages", "packages": [], "name": "fixture", "lakeDir": ".lake"})
            status["evidence"] = {"project_dir": project, "challenge_module": "Challenge",
                                  "solution_module": "Solution", "theorem_names": ["result"],
                                  "statement_surface": [f"{project}/Challenge.lean"]}
        elif level == "P3":
            self.put(f"{prefix}/identity.py", "assert (2 + 3) ** 2 == 2 ** 2 + 2 * 2 * 3 + 3 ** 2\nprint('identity verified')\n")
            status["evidence"] = {"script": self.ref(f"{prefix}/identity.py"), "inputs": [],
                                  "assumptions": ["The declared algebraic domain applies"],
                                  "output_sha256": hashlib.sha256(b"identity verified\n").hexdigest()}
        elif level == "P2":
            derivations = []
            for i, vendor in enumerate(["vendor-a", "vendor-b"]):
                path = f"{prefix}/derivation-{i}.md"
                self.put(path, f"Independent derivation {i}.\n")
                derivations.append({**self.ref(path), "vendor": vendor})
            events = []
            for i, d in enumerate(derivations):
                events.append({"event": "created", **d, "timestamp": f"2026-01-01T00:00:0{i}+00:00"})
            for i, d in enumerate(derivations):
                events.append({"event": "read", "vendor": d["vendor"],
                               **{k: v for k, v in derivations[1-i].items() if k != "vendor"},
                               "timestamp": f"2026-01-01T00:00:0{i+2}+00:00"})
            self.put(f"{prefix}/journal.jsonl", "".join(json.dumps(e) + "\n" for e in events))
            self.put_json(f"{prefix}/falsification.json", {"ok": True, "results": [{"claim_id": cid, "ok": True, "failures": []}]})
            status["evidence"] = {"derivations": derivations, "journal": self.ref(f"{prefix}/journal.jsonl"),
                                  "falsification": self.ref(f"{prefix}/falsification.json")}
        else:
            self.put_json(f"{prefix}/attestation.json", {"claim_id": cid, "name": "Owner", "date": "2026-01-01"})
            status["evidence"] = {"attestation": self.ref(f"{prefix}/attestation.json")}
        self.save(status)
        if level in {"P4", "P3"}:
            self.make_review(status)
        return status

    def make_review(self, status, **changes):
        evidence = status["evidence"]
        paths = {status["manuscript"]["path"]}
        if status["level"] == "P4":
            paths.update(evidence["statement_surface"])
            paths.update(f"{evidence['project_dir']}/{name}" for name in ladder.CONFIG_FILES)
        else:
            paths.update([evidence["script"]["path"], *(x["path"] for x in evidence["inputs"])])
        hashes = {p: ladder.sha(self.repo / p) for p in sorted(paths)}
        record = {"schema_version": "research_swarm.proof_review.v1", "claim_id": status["claim_id"],
                  "reviewer_vendor": "vendor-b", "verdict": "faithful", "added_hypotheses": [],
                  "bound_hashes": hashes, "created_at": DATE}
        if status["level"] == "P4":
            inventory = {"file_hashes": hashes, **{key: evidence[key] for key in
                         ("challenge_module", "solution_module", "theorem_names")}}
            record.update(theorem_names=evidence["theorem_names"], p4_inventory_sha256=ladder.digest(inventory),
                          challenge_module=evidence["challenge_module"], solution_module=evidence["solution_module"],
                          no_auto_bound_implicits=True)
        record.update(changes)
        path = f"reports/proofs/{status['claim_id']}/review.json"
        self.put_json(path, record)
        status["review"] = self.ref(path)
        self.save(status)

    def refresh(self, cid="TH-1", ok=True, extra=()):
        with contextlib.redirect_stdout(io.StringIO()):
            code = ladder.main(["--repo-root", str(self.repo), "verify", "--claim", cid, *extra])
        snapshot = self.snapshot(cid)
        self.assertEqual(code, (ladder.ADVISORY_EXIT if snapshot['result'] == 'advisory_pass' else 0) if ok else 1, snapshot)
        return snapshot

    def assert_rule(self, rule, cid="TH-1", **kwargs):
        result = ladder.check(self.repo, **kwargs)
        self.assertFalse(result["ok"])
        self.assertTrue(any(e["rule"] == rule and e["claim_id"] == cid for e in result["failures"]), result)


class ProofLadderTests(PackFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.pin = "fixture/toolchain:v" + ".".join(map(str, sys.version_info[:3]))
        self.elan = self.base / "elan"
        self.binary = self.elan / "toolchains" / self.pin.replace("/", "--").replace(":", "---") / "bin/lake"
        self.binary.parent.mkdir(parents=True)
        shutil.copyfile(FIXTURES / "lake", self.binary)
        self.binary.chmod(0o755)
        shutil.copyfile(FIXTURES / "leanexport", self.binary.with_name("leanexport"))
        self.binary.with_name("leanexport").chmod(0o755)
        shutil.copyfile(FIXTURES / "lean", self.binary.with_name("lean"))
        self.binary.with_name("lean").chmod(0o755)
        self.scenario_path = self.binary.parent / "scenario.json"
        self.scenario()
        self.enterContext(mock.patch.dict(os.environ, {"ELAN_HOME": str(self.elan)}))
        real_which = ladder.shutil.which
        self.enterContext(mock.patch.object(ladder.shutil, 'which', side_effect=lambda name, **kw:
                                           None if name == 'bwrap' else real_which(name, **kw)))

    def scenario(self, **changes):
        value = {"report": ladder.read_json(FIXTURES / "accepted_report.json")}
        value.update(changes)
        self.scenario_path.write_text(json.dumps(value))

    def rejected(self, rule, **changes):
        self.scenario(**changes)
        snapshot = self.refresh(ok=False)
        self.assertEqual(snapshot["result"], "fail")
        self.assertIn(rule, [e["rule"] for e in snapshot["failures"]], snapshot)
        self.assertFalse(ladder.check(self.repo)["ok"])
        return snapshot

    def add_dependency(self, status):
        packages = self.base / "packages"
        package = packages / "dep"
        package.mkdir(parents=True)
        def git(*args):
            return subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", *args], cwd=package, check=True, capture_output=True).stdout.decode().strip()
        git("init")
        (package / "source.txt").write_text("bound dependency source\n")
        git("add", "source.txt")
        git("commit", "-m", "fixture")
        rev = git("rev-parse", "HEAD")
        manifest_path = status["evidence"]["project_dir"] + "/lake-manifest.json"
        manifest = ladder.read_json(self.repo / manifest_path)
        manifest["packages"] = [{"name": "dep", "type": "git", "rev": rev, "configFile": "lakefile.toml"}]
        self.put_json(manifest_path, manifest)
        config_path = status['evidence']['project_dir'] + '/lakefile.toml'
        self.put(config_path, (self.repo / config_path).read_text() + '\n[[require]]\nname = "dep"\ngit = "https://example.invalid/dep"\nrev = "' + rev + '"\n')
        self.make_review(status)
        return packages, package, rev


    def test_all_schema_patterns_are_anchored_for_search_semantics(self):
        def patterns(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if key == "pattern":
                        yield item
                    else:
                        yield from patterns(item)
            elif isinstance(value, list):
                for item in value:
                    yield from patterns(item)
        for schema in ["proof_status_v1.json", "proof_review_v1.json"]:
            for pattern in patterns(ladder.read_json(ROOT / "contracts/schemas" / schema)):
                with self.subTest(schema=schema, pattern=pattern):
                    self.assertTrue(pattern.startswith("^") and pattern.endswith("$"))
                    value = "a" * 64 if "{64}" in pattern else "Core.result"
                    self.assertIsNotNone(re.search(pattern, value))
                    self.assertIsNone(re.search(pattern, "!" + value + "!"))

    def test_p3_matches(self):
        self.add("P3")
        self.refresh()
        self.assertTrue(ladder.check(self.repo)["ok"])

    def test_p3_changed_output_hash(self):
        s = self.add("P3")
        s["evidence"]["output_sha256"] = "0" * 64
        self.save(s)
        self.refresh(ok=False)
        self.assertEqual(self.snapshot()["failures"][0]["rule"], "output_hash_mismatch")
        self.assert_rule("verification_failed")

    def test_p3_nonzero_exit_and_binary_output(self):
        s = self.add("P3")
        path = s["evidence"]["script"]["path"]
        self.put(path, "raise SystemExit(2)\n")
        s["evidence"]["script"] = self.ref(path)
        self.make_review(s)
        self.refresh(ok=False)
        self.assertEqual(self.snapshot()["failures"][0]["rule"], "execution_failed")
        self.put(path, "import sys\nsys.stdout.buffer.write(b'\\xff\\x00')\n")
        s["evidence"]["script"] = self.ref(path)
        s["evidence"]["output_sha256"] = hashlib.sha256(b"\xff\x00").hexdigest()
        self.make_review(s)
        self.refresh()
        self.assertTrue(ladder.check(self.repo)["ok"])

    def test_p3_rerun_cannot_modify_reviewed_inputs(self):
        s = self.add("P3")
        path = s["evidence"]["script"]["path"]
        self.put(path, "from pathlib import Path\nPath(__file__).write_text('changed')\nprint('identity verified')\n")
        s["evidence"]["script"] = self.ref(path)
        self.make_review(s)
        self.refresh(ok=False)
        self.assertEqual(self.snapshot()["failures"][0]["rule"], "execution_changed_input")

    def test_p3_missing_review(self):
        s = self.add("P3")
        s.pop("review")
        self.save(s)
        self.refresh(ok=False)
        self.assert_rule("missing_review")

    def test_p3_script_changes_require_new_review_and_verification(self):
        s = self.add("P3")
        self.refresh()
        self.put(s["evidence"]["script"]["path"], "print('changed')\n")
        self.assert_rule("stale_verification")

    def test_p2_valid(self):
        self.add("P2")
        self.refresh()
        self.assertTrue(ladder.check(self.repo)["ok"])

    def test_p2_same_vendor_twice(self):
        s = self.add("P2")
        s["evidence"]["derivations"][1]["vendor"] = "vendor-a"
        self.save(s)
        self.refresh(ok=False)
        self.assert_rule("derivation_same_vendor")

    def test_p2_missing_falsification_record(self):
        s = self.add("P2")
        (self.repo / s["evidence"]["falsification"]["path"]).unlink()
        self.refresh(ok=False)
        self.assert_rule("missing_evidence")

    def test_p2_numeric_falsification_rejects_false_claim(self):
        self.add("P2")
        self.claims[0]["falsification_spec"]["inequalities"] = ["x ** 2 < 0"]
        self.write_ledger()
        self.refresh(ok=False)
        self.assert_rule("numeric_falsification")

    def test_p2_derivation_created_after_peer_read_fails(self):
        s = self.add("P2")
        ref = s["evidence"]["journal"]
        events = [json.loads(line) for line in (self.repo / ref["path"]).read_text().splitlines()]
        events[0]["timestamp"] = "2026-01-01T00:00:04+00:00"
        events.sort(key=lambda x: x["timestamp"])
        self.put(ref["path"], "".join(json.dumps(e) + "\n" for e in events))
        s["evidence"]["journal"] = self.ref(ref["path"])
        self.save(s)
        self.refresh(ok=False)
        self.assert_rule("derivation_not_independent")

    def test_headline_p2_fails(self):
        self.add("P2", headline=True)
        self.refresh()
        self.assert_rule("headline_requires_P4_or_P3_exception")

    def test_headline_p3_requires_exception(self):
        self.add("P3", headline=True)
        self.refresh()
        self.assert_rule("headline_P3_exception_required")

    def test_headline_p3_exception_and_hypotheses_printed(self):
        s = self.add("P3", headline=True)
        s["p3_exception"] = {"reason": "Formal library support is unavailable", "recorded_at": DATE}
        self.make_review(s, verdict="faithful-with-notes", notes="The restriction is disclosed.", added_hypotheses=["The input is bounded"])
        self.refresh()
        self.assertTrue(ladder.check(self.repo)["ok"])
        text, ok = ladder.table(self.repo)
        self.assertTrue(ok)
        self.assertIn(s["p3_exception"]["reason"], text)
        self.assertIn("The input is bounded", text)

    def test_p1_attestation_checked_but_insufficient_for_theory(self):
        self.add("P1")
        self.refresh()
        self.assert_rule("supporting_requires_P2")

    def test_status_schema_and_missing_theoretical_certificate(self):
        s = self.add()
        s["unexpected"] = True
        self.save(s)
        self.refresh(ok=False)
        self.assert_rule("status_schema")
        (self.repo / self.status_path("TH-1")).unlink()
        self.assert_rule("missing_evidence")

    def test_snapshot_required_and_bound_to_status(self):
        s = self.add("P3")
        self.assert_rule("missing_or_invalid_verification")
        self.refresh()
        s["evidence"]["assumptions"].append("Another domain restriction")
        self.save(s)
        self.assert_rule("stale_verification")

    def test_review_must_bind_every_source_and_notes_need_explanation(self):
        s = self.add()
        self.make_review(s, bound_hashes={s["manuscript"]["path"]: s["manuscript"]["sha256"]})
        self.refresh(ok=False)
        self.assert_rule("review_stale")
        self.make_review(s, verdict="faithful-with-notes")
        self.refresh(ok=False)
        self.assert_rule("review_notes_missing")

    def test_verify_all_and_claim_selection(self):
        self.add("P3", "TH-A")
        self.add("P3", "TH-B")
        self.refresh("TH-A")
        self.assertFalse((self.repo / "reports/proofs/TH-B/verification.json").exists())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ladder.main(["--repo-root", str(self.repo), "verify"]), 0)
        self.assertTrue(ladder.check(self.repo)["ok"])

    def test_check_and_table_are_pure_and_do_not_run_tools(self):
        self.add()
        self.refresh()
        before = {p: p.read_bytes() for p in self.repo.rglob("*") if p.is_file()}
        with mock.patch.object(ladder.subprocess, "run", side_effect=AssertionError("gate must not execute")), mock.patch.object(ladder.subprocess, "Popen", side_effect=AssertionError("gate must not execute")):
            self.assertTrue(ladder.check(self.repo)["ok"])
            self.assertEqual(ladder.table(self.repo), ladder.table(self.repo))
        self.assertEqual(before, {p: p.read_bytes() for p in self.repo.rglob("*") if p.is_file()})

    def test_paths_cannot_escape_or_follow_symlinks(self):
        s = self.add()
        s["manuscript"]["path"] = "../outside.md"
        self.save(s)
        self.refresh(ok=False)
        self.assert_rule("unsafe_path")

        outside = self.base / 'outside-status.json'
        outside.write_text(json.dumps(s))
        path = self.repo / self.status_path('TH-1')
        path.unlink()
        path.symlink_to(outside)
        original_read = ladder.read_json
        def guarded_read(path):
            self.assertNotEqual(path.resolve(), outside, 'preflight must refuse a status symlink before reading')
            return original_read(path)
        with mock.patch.object(ladder, 'read_json', side_effect=guarded_read):
            report = ladder.preflight(self.repo, self.claims[0])
        self.assertIn('unsafe_path', {e['rule'] for e in report['failures']})
        path.unlink()
        s["manuscript"]["path"] = "linked.md"
        (self.repo / "linked.md").symlink_to(self.base / "outside.md")
        self.save(s)
        self.refresh(ok=False)
        self.assert_rule("unsafe_path")

    def test_mode_fixtures_and_stable_table(self):
        for mode in ["modeling", "hybrid", "empirical"]:
            with self.subTest(mode=mode):
                shutil.rmtree(self.repo)
                self.repo.mkdir()
                self.claims = []
                fixture = ladder.read_json(FIXTURES / f"{mode}.json")
                for claim in fixture["claims"]:
                    if claim["type"] == "theoretical":
                        self.add(claim["fixture_level"], claim["claim_id"], claim.get("headline", False))
                    else:
                        self.claims.append(claim)
                self.write_ledger()
                for claim in self.claims:
                    if claim["type"] == "theoretical":
                        self.refresh(claim["claim_id"])
                result = ladder.check(self.repo)
                self.assertTrue(result["ok"], result)
                text, ok = ladder.table(self.repo)
                self.assertTrue(ok)
                self.assertEqual(text, ladder.table(self.repo)[0])
                for claim in fixture["claims"]:
                    if claim["type"] == "theoretical":
                        self.assertIn(claim["claim_id"], text)
                        self.assertIn(claim["fixture_level"], text)
                if mode == "empirical":
                    self.assertEqual(result["result"], "no_theoretical_claims")
                if mode == "hybrid":
                    (self.repo / self.status_path("TH-COMPONENT")).unlink()
                    self.assert_rule("missing_evidence", "TH-COMPONENT")

    def test_cli_check_table_and_unknown_claim(self):
        s = self.add("P3")
        self.refresh()
        for command in ["check", "table"]:
            completed = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/proof_ladder.py"),
                                        "--repo-root", str(self.repo), command], capture_output=True)
            self.assertEqual(completed.returncode, 0, completed.stdout)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ladder.main(["--repo-root", str(self.repo), "verify", "--claim", "unknown"]), 1)

    def test_p4_sandboxed_pass_and_only_checkout_write_is_verification(self):
        status = self.add()
        before = {p.relative_to(self.repo): p.read_bytes() for p in self.repo.rglob('*') if p.is_file()}
        snapshot = self.refresh()
        self.assertEqual(snapshot['result'], 'pass')
        self.assertEqual(snapshot['isolation'], 'comparator_sandbox')
        self.assertTrue(snapshot['paranoid'])
        self.assertEqual(snapshot['timeout_seconds'], 3600)
        self.assertEqual(snapshot['inventory_sha256'], ladder.digest(snapshot['file_hashes']))
        self.assertEqual(snapshot['observations']['comparator_report_sha256'], ladder.digest(snapshot['observations']['comparator_report']))
        for name in ['Challenge.lean', 'Solution.lean', *ladder.CONFIG_FILES]:
            self.assertIn(status['evidence']['project_dir'] + '/' + name, snapshot['file_hashes'])
        self.assertIn(status['manuscript']['path'], snapshot['file_hashes'])
        self.assertIn(status['review']['path'], snapshot['file_hashes'])
        self.assertTrue(ladder.check(self.repo)['ok'])
        after = {p.relative_to(self.repo): p.read_bytes() for p in self.repo.rglob('*') if p.is_file()}
        after.pop(Path('reports/proofs/TH-1/verification.json'))
        self.assertEqual(before, after)
        self.assertEqual(status, self.status())
        self.assertFalse((self.repo / status['evidence']['project_dir'] / '.lake').exists())
        for key in ['surface_build', 'comparator']:
            self.assertFalse(Path(snapshot['observations'][key]['argv'][0]).is_relative_to(self.repo))
        self.assertFalse(Path(snapshot['observations']['comparator']['argv'][4]).exists())

    def test_verify_continues_after_a_claim_without_a_report_directory(self):
        self.add(cid='TH-missing')
        shutil.rmtree(self.repo / 'reports/proofs/TH-missing')
        self.add(cid='TH-present')
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = ladder.main(['--repo-root', str(self.repo), 'verify'])
        report = json.loads(output.getvalue())
        self.assertEqual(code, 1)
        self.assertEqual([(row['claim_id'], row['result']) for row in report['claims']],
                         [('TH-missing', 'fail'), ('TH-present', 'pass')])
        self.assertEqual(report['claims'][0]['failures'][0]['rule'], 'missing_evidence')
        self.assertEqual(report['failures'][0]['claim_id'], 'TH-missing')
        self.assertNotIn('ledger', [failure['claim_id'] for failure in report['failures']])
        self.assertEqual(self.snapshot('TH-present')['result'], 'pass')
        self.assertIn('comparator', self.snapshot('TH-present')['observations'])

    def test_p4_advisory_result_requires_explicit_check_option_and_disclosure(self):
        self.add()
        report = ladder.read_json(FIXTURES / 'accepted_report.json')
        report['sandboxed'] = False
        self.scenario(report=report)
        self.assertEqual(self.refresh()['result'], 'advisory_pass')
        self.assert_rule('p4_build_not_sandboxed')
        self.assertTrue(ladder.check(self.repo, allow_advisory=True)['ok'])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(ladder.main(['--repo-root', str(self.repo), 'check', '--allow-advisory']), 0)
        self.assertIn('ADVISORY TH-1', output.getvalue())
        self.assertIn('machine-checked; build not sandboxed', ladder.table(self.repo, allow_advisory=True)[0])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(ladder.main(['--repo-root', str(self.repo), 'verify']), ladder.ADVISORY_EXIT)
        result = json.loads(output.getvalue())
        self.assertFalse(result['ok'])
        self.assertEqual(result['result'], 'advisory_pass')
        self.assertEqual(result['claims'], [{'claim_id': 'TH-1', 'result': 'advisory_pass', 'sandboxed': False,
                                            'reason_code': 'p4_build_not_sandboxed', 'failures': []}])

    def test_surface_only_export_provenance_is_required_and_hash_bound(self):
        status = self.add()
        self.put(status['evidence']['project_dir'] + '/Unreviewed.lean', '-- never in surface\n')
        snapshot = self.refresh()
        observed = snapshot['observations']
        self.assertEqual(observed['challenge_export'], {'origin': 'surface_only_export',
                         'sha256': hashlib.sha256(b'{"fixture":"surface-only export"}\n').hexdigest()})
        argv = observed['surface_export']['argv']
        self.assertEqual(Path(argv[0]), self.binary.with_name('leanexport'))
        self.assertEqual(argv[1:], ['Challenge', '--', *ladder.EXPORT_BUILTINS, 'result',
                                   *ladder.STANDARD_AXIOMS, *ladder.EXPORT_PRIMITIVES])
        self.assertIn('--challenge-from-export', observed['comparator']['argv'])
        for step in ['build_challenge', 'export_challenge']:
            self.assertEqual(observed['comparator_report']['report'][step]['judgement'], 'skipped')
        observed['challenge_export']['sha256'] = '0' * 64
        self.put_json('reports/proofs/TH-1/verification.json', snapshot)
        self.assert_rule('verification_failed')

    def test_no_fallback_without_export_option_or_exporter(self):
        self.add()
        self.scenario(no_challenge_export=True)
        snapshot = self.refresh(ok=False)
        self.assertEqual(snapshot['result'], 'cannot_verify')
        self.assertIn('toolchain_has_no_challenge_from_export', snapshot['failures'][0]['detail'])
        self.assertNotIn('surface_build', snapshot['observations'])
        self.scenario()
        self.binary.with_name('leanexport').unlink()
        snapshot = self.refresh(ok=False)
        self.assertEqual(snapshot['result'], 'cannot_verify')
        self.assertIn('toolchain_has_no_leanexport', snapshot['failures'][0]['detail'])
        self.assertNotIn('comparator', snapshot['observations'])

    def test_failed_surface_export_never_runs_comparator(self):
        self.add()
        snapshot = self.rejected('challenge_export_failed', export_exit=1)
        self.assertNotIn('comparator', snapshot['observations'])

    def test_lakefile_refuses_each_unreviewable_key_by_name_before_build(self):
        status = self.add()
        path = status['evidence']['project_dir'] + '/lakefile.toml'
        original = (self.repo / path).read_text()
        cases = [(key, key + ' = []\n' + original) for key in [
            'defaultTargets', 'srcDir', 'packagesDir', 'buildDir', 'moreLeanArgs',
            'weakLeanArgs', 'plugins', 'dynlibs', 'precompileModules', 'extraDepTargets',
            'needs', 'lean_exe', 'extern_lib', 'driver', 'unknownKey']]
        cases += [('lean_lib.' + key, original + '\n[[lean_lib]]\nname = "Extra"\nroots = ["Extra"]\n' + key + ' = []\n')
                  for key in ['globs', 'srcDir', 'leanOptions', 'moreLeanArgs', 'weakLeanArgs',
                              'plugins', 'dynlibs', 'precompileModules', 'extraDepTargets', 'needs']]
        cases += [('require.' + key, original + '\n[[require]]\nname = "dep"\n' + key + ' = "local"\n')
                  for key in ['path', 'unknownKey']]
        cases += [('leanOptions.' + key, original.replace('[leanOptions]', '[leanOptions]\n' + key + ' = false'))
                  for key in ['debug.skipKernelTC', 'compiler.postponeCompile', 'unknownOption']]
        # A quoted dotted key is one key, not an executable configuration table.
        cases.append(('lean_lib.globs', '"lean_lib.globs" = []\n' + original))
        for key, text in cases:
            with self.subTest(key=key):
                self.put(path, text)
                self.make_review(status)
                snapshot = self.refresh(ok=False)
                self.assertEqual(snapshot['failures'][0]['rule'], 'lakefile_key_not_allowed:' + key, snapshot)
                self.assertNotIn('surface_build', snapshot['observations'])

    def test_lakefile_real_toml_types_and_required_roots(self):
        status = self.add()
        path = status['evidence']['project_dir'] + '/lakefile.toml'
        original = (self.repo / path).read_text()
        for text in [original.replace('roots = ["Challenge"]', 'roots = []'),
                     original.replace('roots = ["Challenge"]', 'roots = "Challenge"'),
                     original.replace('roots = ["Challenge"]', ''),
                     original.replace('roots = ["Challenge"]', 'roots = ["../Other"]'),
                     'description = 5\n' + original, original + '\n[[invalid syntax']:
            with self.subTest(text=text):
                self.put(path, text)
                self.make_review(status)
                self.assertEqual(self.refresh(ok=False)['failures'][0]['rule'], 'lakefile_invalid')
        self.put(path, 'description = "Metadata"\nkeywords = ["proof"]\nlicense = "MIT"\n' + original.replace(
            '[leanOptions]', '[leanOptions]\npp.universes = true\nlinter.unusedVariables = false\nweak.linter.unusedVariables = false\nmaxSynthPendingDepth = 10\nmaxRecDepth = 100\nmaxHeartbeats = 10000\nsynthInstance.maxHeartbeats = 100\nsynthInstance.maxSize = 100'))
        self.make_review(status)
        self.refresh()

    def test_automatic_binding_must_be_explicitly_disabled(self):
        status = self.add()
        path = status['evidence']['project_dir'] + '/lakefile.toml'
        original = (self.repo / path).read_text()
        for key in ['autoImplicit', 'relaxedAutoImplicit']:
            for replacement in ['', key + ' = true', key + ' = 0']:
                with self.subTest(key=key, replacement=replacement):
                    self.put(path, original.replace(key + ' = false', replacement))
                    self.make_review(status)
                    snapshot = self.refresh(ok=False)
                    self.assertEqual(snapshot['failures'][0]['rule'], 'auto_bound_implicits_not_disabled')
                    self.assertNotIn('surface_build', snapshot['observations'])

    def test_dotted_options_match_lake_nested_tables_and_refuse_quoted_components(self):
        status = self.add()
        path = status['evidence']['project_dir'] + '/lakefile.toml'
        original = (self.repo / path).read_text()
        for option in ['pp.unicode.fun', 'linter.unusedVariables', 'weak.linter.mathlibStandardSet',
                       'synthInstance.maxHeartbeats', 'synthInstance.maxSize']:
            with self.subTest(option=option):
                value = '10' if option.startswith('synthInstance') else 'true'
                self.put(path, original.replace('[leanOptions]', '[leanOptions]\n' + option + ' = ' + value))
                self.make_review(status)
                self.refresh()
                self.put(path, original.replace('[leanOptions]', '[leanOptions]\n"' + option + '" = ' + value))
                self.make_review(status)
                snapshot = self.refresh(ok=False)
                self.assertIn('lean_option_quoted_dotted_key', [e['rule'] for e in snapshot['failures']])
                self.assertNotIn('surface_build', snapshot['observations'])
        self.put(path, original + '\n[leanOptions.pp.unicode]\nfun = true\n[leanOptions.weak.linter]\nmathlibStandardSet = true\n')
        self.make_review(status)
        self.refresh()
        self.put(path, original.replace('[leanOptions]', '[leanOptions]\nweak.autoImplicit = true\ndebug.skipKernelTC = true'))
        self.make_review(status)
        rules = {e['rule'] for e in self.refresh(ok=False)['failures']}
        self.assertIn('lakefile_key_not_allowed:leanOptions.weak.autoImplicit', rules)
        self.assertIn('lakefile_key_not_allowed:leanOptions.debug.skipKernelTC', rules)
        self.put(path, original + '\n[leanOptions.pp]\n"unicode.fun" = true\n')
        self.make_review(status)
        self.assertIn('lean_option_quoted_dotted_key', {e['rule'] for e in self.refresh(ok=False)['failures']})

    def test_preflight_needs_no_review_and_writes_nothing_or_runs_proof_tools(self):
        status = self.add()
        packages, package, _ = self.add_dependency(status)
        (self.repo / status['review']['path']).unlink()
        status.pop('review')
        self.save(status)
        before = {p: p.read_bytes() for root in [self.repo, packages] for p in root.rglob('*') if p.is_file()}
        real = ladder.run_observed
        def git_only(argv, *args):
            self.assertEqual(argv[0], 'git')
            return real(argv, *args)
        output = io.StringIO()
        with mock.patch.object(ladder, 'run_observed', side_effect=git_only), contextlib.redirect_stdout(output):
            code = ladder.main(['--repo-root', str(self.repo), 'preflight', '--claim', 'TH-1', '--packages-dir', str(packages)])
        report = json.loads(output.getvalue())
        self.assertEqual(code, 0, report)
        self.assertTrue(report['ok'])
        self.assertEqual(report['observations']['packages_dir'], str(packages))
        self.assertEqual(report['observations']['dependency_checks'][0]['directory'], str(package))
        after = {p: p.read_bytes() for root in [self.repo, packages] for p in root.rglob('*') if p.is_file()}
        self.assertEqual(before, after)
        self.assertFalse((self.repo / 'reports/proofs/TH-1/verification.json').exists())

    def test_preflight_and_verify_report_all_independent_problems_before_review(self):
        status = self.add()
        packages, package, rev = self.add_dependency(status)
        (package / 'source.txt').write_text('dirty\n')
        project = status['evidence']['project_dir']
        manifest = ladder.read_json(self.repo / project / 'lake-manifest.json')
        manifest['unknownKey'] = True
        manifest['lakeDir'] = 'elsewhere'
        manifest['packages'][0]['rev'] = '0' * 40
        manifest['packages'].append({'name': 'absent', 'type': 'git', 'rev': rev, 'configFile': 'lakefile.toml'})
        self.put_json(project + '/lake-manifest.json', manifest)
        original = (self.repo / project / 'lakefile.toml').read_text()
        self.put(project + '/lakefile.toml', 'defaultTargets = []\nsrcDir = "elsewhere"\n' + original.replace(
            'autoImplicit = false', '"pp.unicode.fun" = true').replace('relaxedAutoImplicit = false', 'weak.autoImplicit = true'))
        self.put(project + '/lean-toolchain', 'unreleased-local-toolchain\n')
        (self.repo / status['review']['path']).unlink()
        status.pop('review')
        status['author_vendor'] = ''
        status['created_at'] = 'not a date'
        self.save(status)
        report = ladder.preflight(self.repo, self.claims[0], packages_dir=packages)
        rules = {e['rule'] for e in report['failures']}
        self.assertTrue({'status_schema', 'manifest_key_not_allowed:unknownKey', 'manifest_value_not_allowed:lakeDir',
                         'lakefile_key_not_allowed:defaultTargets', 'lakefile_key_not_allowed:srcDir',
                         'lean_option_quoted_dotted_key', 'auto_bound_implicits_not_disabled',
                         'lakefile_key_not_allowed:leanOptions.weak.autoImplicit', 'toolchain_not_released',
                         'dependency_revision_mismatch', 'dependency_modified', 'dependency_missing'} <= rules, report)
        self.assertEqual(len([e for e in report['failures'] if e['rule'] == 'auto_bound_implicits_not_disabled']), 2)
        self.assertGreaterEqual(len([e for e in report['failures'] if e['rule'] == 'status_schema']), 2)
        snapshot = self.refresh(ok=False, extra=['--packages-dir', str(packages)])
        self.assertEqual(report['failures'], snapshot['failures'])
        self.assertNotIn('surface_build', snapshot['observations'])
        self.assertNotIn('missing_review', rules)

    def test_preflight_reports_all_missing_config_and_surface_files(self):
        status = self.add()
        project = status['evidence']['project_dir']
        for name in ['lakefile.toml', 'lean-toolchain', 'Challenge.lean', 'Solution.lean']:
            (self.repo / project / name).unlink()
        failures = ladder.preflight(self.repo, self.claims[0])['failures']
        missing = {e['detail'] for e in failures if e['rule'] == 'missing_evidence'}
        for name in ['lakefile.toml', 'lean-toolchain', 'Challenge.lean', 'Solution.lean']:
            self.assertIn(project + '/' + name, missing)

    def test_every_requirement_must_have_a_git_manifest_entry(self):
        status = self.add()
        path = status['evidence']['project_dir'] + '/lakefile.toml'
        self.put(path, (self.repo / path).read_text() + '\n[[require]]\nname = "missing"\ngit = "https://example.invalid/missing"\n')
        self.make_review(status)
        self.assertEqual(self.refresh(ok=False)['failures'][0]['rule'], 'lakefile_requirement_missing_manifest')
        manifest_path = status['evidence']['project_dir'] + '/lake-manifest.json'
        manifest = ladder.read_json(self.repo / manifest_path)
        manifest['packages'] = [{'name': 'missing', 'type': 'path', 'rev': '0' * 40}]
        self.put_json(manifest_path, manifest)
        self.make_review(status)
        self.assertEqual(self.refresh(ok=False)['failures'][0]['rule'], 'manifest_value_not_allowed:type')

    def test_manifest_must_explicitly_bind_default_packages_directory(self):
        status = self.add()
        path = status['evidence']['project_dir'] + '/lake-manifest.json'
        original = ladder.read_json(self.repo / path)
        for value in [None, 'other-packages']:
            manifest = dict(original)
            manifest.pop('packagesDir')
            if value is not None:
                manifest['packagesDir'] = value
            self.put_json(path, manifest)
            self.make_review(status)
            snapshot = self.refresh(ok=False)
            self.assertEqual(snapshot['failures'][0]['rule'], 'manifest_value_not_allowed:packagesDir')
            self.assertNotIn('surface_build', snapshot['observations'])

    def test_manifest_refuses_unlisted_keys_before_build(self):
        status = self.add()
        path = status['evidence']['project_dir'] + '/lake-manifest.json'
        original = ladder.read_json(self.repo / path)
        for section, keys in [('top', ['configFile', 'subDir', 'unknownKey']),
                              ('package', ['dir', 'path', 'copy', 'opts', 'unknownKey'])]:
            for key in keys:
                with self.subTest(section=section, key=key):
                    manifest = {**original, 'packages': [{'name': 'dep', 'type': 'git', 'rev': '0' * 40, 'configFile': 'lakefile.toml'}]}
                    target = manifest if section == 'top' else manifest['packages'][0]
                    target[key] = 'unreviewed'
                    self.put_json(path, manifest)
                    self.make_review(status)
                    snapshot = self.refresh(ok=False)
                    self.assertEqual(snapshot['failures'][0]['rule'], 'manifest_key_not_allowed:' + key)
                    self.assertNotIn('surface_build', snapshot['observations'])

    def test_manifest_refuses_each_unsafe_value_before_build(self):
        status = self.add()
        path = status['evidence']['project_dir'] + '/lake-manifest.json'
        original = ladder.read_json(self.repo / path)
        names = ['', '.', '..', '../dep', '/dep', 'dep/other', 'dep\\other', '«../dep»', None,
                 'dep.01', '007', 'dep-with-hyphen', '.dep', '-dep', 'dep..name', 'dep.']
        cases = [('top', 'name', names), ('package', 'name', names),
                 ('top', 'version', [None, 1, True, [], {}]),
                 ('top', 'fixedToolchain', [None, 0, 1, 'false', [], {}]),
                 ('top', 'lakeDir', [None, '', '../.lake', '/other', {}]),
                 ('top', 'packagesDir', [None, '', '../packages', '/packages', []]),
                 ('package', 'type', [None, 'path', '', {}]),
                 ('package', 'subDir', ['', '.', '../../../Support', '/Support', [], False]),
                 ('package', 'configFile', [None, '', 'lakefile', '../lakefile.lean', '/lakefile.lean', 'other.toml', []]),
                 ('package', 'manifestFile', ['', '../lake-manifest.json', '/lake-manifest.json', False, {}])]
        for section, key, values in cases:
            for value in values:
                with self.subTest(section=section, key=key, value=value):
                    manifest = {**original, 'packages': [{'name': 'dep', 'type': 'git', 'rev': '0' * 40, 'configFile': 'lakefile.toml'}]}
                    target = manifest if section == 'top' else manifest['packages'][0]
                    target[key] = value
                    self.put_json(path, manifest)
                    self.make_review(status)
                    snapshot = self.refresh(ok=False)
                    self.assertEqual(snapshot['failures'][0]['rule'], 'manifest_value_not_allowed:' + key)
                    self.assertNotIn('surface_build', snapshot['observations'])

    def test_manifest_accepts_boolean_fixed_toolchain(self):
        status = self.add()
        path = status['evidence']['project_dir'] + '/lake-manifest.json'
        manifest = ladder.read_json(self.repo / path)
        for fixed in [False, True]:
            with self.subTest(fixed=fixed):
                manifest['fixedToolchain'] = fixed
                self.put_json(path, manifest)
                self.make_review(status)
                self.refresh()

    def test_manifest_accepts_only_the_declared_path_defaults(self):
        status = self.add()
        packages, _, rev = self.add_dependency(status)
        path = status['evidence']['project_dir'] + '/lake-manifest.json'
        manifest = ladder.read_json(self.repo / path)
        package = manifest['packages'][0]
        package.update(url='https://example.invalid/dep', inputRev=rev, scope='', inherited=False)
        for config in ['lakefile.lean', 'lakefile.toml']:
            for manifest_file in [None, 'lake-manifest.json']:
                with self.subTest(config=config, manifest=manifest_file):
                    package.update(configFile=config, manifestFile=manifest_file, subDir=None)
                    self.put_json(path, manifest)
                    self.make_review(status)
                    self.refresh(extra=['--packages-dir', str(packages)])
        for name in ['«dep-with-hyphen»', '.dep', '-dep', '_dep', 'dep.1']:
            self.assertEqual(ladder.package_name(name), name.removeprefix('«').removesuffix('»'))

    def test_manifest_refuses_absent_config_file_and_non_string_revision(self):
        status = self.add()
        packages, _, rev = self.add_dependency(status)
        path = status['evidence']['project_dir'] + '/lake-manifest.json'
        for change, rule in [({'configFile': None}, 'manifest_value_not_allowed:configFile'),
                             ({'rev': int('1' * 40)}, 'dependency_manifest_invalid')]:
            with self.subTest(change=change):
                manifest = ladder.read_json(self.repo / path)
                package = manifest['packages'][0]
                package.update({'rev': rev, 'configFile': 'lakefile.toml', **change})
                package = {k: v for k, v in package.items() if v is not None}
                manifest['packages'] = [package]
                self.put_json(path, manifest)
                self.make_review(status)
                snapshot = self.refresh(ok=False, extra=['--packages-dir', str(packages)])
                self.assertEqual(snapshot['failures'][0]['rule'], rule)

    def test_surface_integrity_after_build_environment_and_export(self):
        self.add()
        real = ladder.run_observed
        for phase in ['surface_build', 'surface_environment', 'surface_export']:
            for action, name in [('change', 'Challenge.lean'), ('remove', 'lean-toolchain'),
                                 ('create', 'Injected.lean'), ('create', '.lake/injected.json'),
                                 ('link', 'Challenge.lean')]:
                with self.subTest(phase=phase, action=action, path=name):
                    def run(argv, cwd, env, timeout, observed, key):
                        result = real(argv, cwd, env, timeout, observed, key)
                        if key == phase:
                            target = cwd / name
                            if action in {'remove', 'link'}:
                                target.unlink()
                            if action == 'link':
                                target.symlink_to(self.repo / 'reports/proofs/TH-1/lean/Challenge.lean')
                            elif action != 'remove':
                                target.write_text('changed during challenge stage\n')
                        return result
                    with mock.patch.object(ladder, 'run_observed', side_effect=run):
                        snapshot = self.refresh(ok=False)
                    self.assertEqual(snapshot['failures'][0]['rule'], 'surface_changed_during_build')
                    self.assertIn(name, snapshot['failures'][0]['detail'])
                    self.assertNotIn('comparator', snapshot['observations'])
                    if phase == 'surface_build':
                        self.assertNotIn('surface_export', snapshot['observations'])

    def test_surface_accepts_only_lake_build_and_config_cache_shapes(self):
        self.add()
        allowed = ['.lake/build/nested/output', '.lake/config/0/lakefile.olean',
                   '.lake/config/1/lakefile.olean.trace', '.lake/config/12/lakefile.olean.lock']
        self.scenario(build_files=allowed)
        self.refresh()
        for name in ['.lake/other', '.lake/config/0/other.olean', '.lake/config/0/lakefile.ilean',
                     '.lake/config/-1/lakefile.olean', '.lake/config/01/lakefile.olean',
                     '.lake/config/name/lakefile.olean', '.lake/config/0/nested/lakefile.olean',
                     '.lake/config/0/lakefile.olean.extra', 'new-file']:
            with self.subTest(path=name):
                snapshot = self.rejected('surface_changed_during_build', build_files=[*allowed, name])
                self.assertIn(name, snapshot['failures'][0]['detail'])
                self.assertNotIn('surface_export', snapshot['observations'])
                self.assertNotIn('comparator', snapshot['observations'])

    def test_surface_integrity_records_all_three_comparisons_and_allowed_cache_paths(self):
        self.add()
        self.scenario(build_files=['.lake/config/0/lakefile.olean', '.lake/config/0/lakefile.olean.lock'])
        integrity = self.refresh()['observations']['surface_integrity']
        baseline = integrity['baseline']
        self.assertEqual(baseline['file_count'], 4)  # Three config files and Challenge.lean.
        self.assertEqual(baseline['inventory_sha256'], ladder.digest(baseline['inventory']))
        self.assertEqual([entry['point'] for entry in integrity['comparisons']],
                         ['after_build', 'after_environment', 'after_export'])
        for entry in integrity['comparisons']:
            self.assertEqual(entry['file_count'], 4)
            self.assertEqual(entry['inventory_sha256'], baseline['inventory_sha256'])
            self.assertRegex(entry['actual_inventory_sha256'], r'^[0-9a-f]{64}$')
            self.assertTrue(entry['matched'])
            self.assertIn('.lake/build', entry['cache_paths'])
            self.assertIn('.lake/config/0/lakefile.olean', entry['cache_paths'])
        self.assertIn('.lake/config/0/lakefile.olean.lock', integrity['cache_paths'])

    def test_surface_rejects_new_links_and_unlisted_empty_directories(self):
        self.add()
        real = ladder.run_observed
        for name, link in [('.lake/config/1/lakefile.olean', True), ('.lake/build', True),
                           ('.lake/config/1', True), ('.lake/injected', False), ('injected', False)]:
            with self.subTest(path=name, link=link):
                def run(argv, cwd, env, timeout, observed, key):
                    result = real(argv, cwd, env, timeout, observed, key)
                    if key == 'surface_build':
                        target = cwd / name
                        if target.is_dir():
                            shutil.rmtree(target)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        if link:
                            target.symlink_to(self.base, target_is_directory=True)
                        else:
                            target.mkdir()
                    return result
                with mock.patch.object(ladder, 'run_observed', side_effect=run):
                    snapshot = self.refresh(ok=False)
                self.assertEqual(snapshot['failures'][0]['rule'], 'surface_changed_during_build')
                self.assertNotIn('comparator', snapshot['observations'])

    def test_package_overrides_refused_before_build_and_at_every_surface_check(self):
        status = self.add()
        path = status['evidence']['project_dir'] + '/.lake/package-overrides.json'
        target = self.put_json(path, [])
        snapshot = self.refresh(ok=False)
        self.assertEqual(snapshot['failures'][0]['rule'], 'package_overrides_present')
        self.assertNotIn('surface_build', snapshot['observations'])
        target.unlink()
        self.rejected('package_overrides_present', build_files=['.lake/package-overrides.json'])
        self.scenario()
        real = ladder.run_observed
        for phase in ['surface_environment', 'surface_export']:
            with self.subTest(phase=phase):
                def run(argv, cwd, env, timeout, observed, key):
                    result = real(argv, cwd, env, timeout, observed, key)
                    if key == phase:
                        (cwd / '.lake/package-overrides.json').write_text('[]')
                    return result
                with mock.patch.object(ladder, 'run_observed', side_effect=run):
                    snapshot = self.refresh(ok=False)
                self.assertEqual(snapshot['failures'][0]['rule'], 'package_overrides_present')
                self.assertNotIn('comparator', snapshot['observations'])

    def test_unverified_package_entries_refused_before_build(self):
        status = self.add()
        packages, package, _ = self.add_dependency(status)
        for name, kind in [('sibling', 'directory'), ('other-file', 'file'), ('alias', 'link')]:
            with self.subTest(kind=kind):
                entry = packages / name
                if kind == 'directory':
                    entry.mkdir()
                elif kind == 'file':
                    entry.write_text('unverified')
                else:
                    entry.symlink_to(package, target_is_directory=True)
                snapshot = self.refresh(ok=False, extra=['--packages-dir', str(packages)])
                self.assertEqual(snapshot['failures'][0]['rule'], 'unverified_package_directory')
                self.assertNotIn('surface_build', snapshot['observations'])
                entry.rmdir() if kind == 'directory' else entry.unlink()

    def test_dependency_symlink_escape_refused_before_build(self):
        status = self.add()
        packages, package, _ = self.add_dependency(status)
        outside = self.base / 'outside-checkout'
        package.rename(outside)
        package.symlink_to(outside, target_is_directory=True)
        snapshot = self.refresh(ok=False, extra=['--packages-dir', str(packages)])
        self.assertEqual(snapshot['failures'][0]['rule'], 'dependency_path_escapes')
        self.assertNotIn('surface_build', snapshot['observations'])

    def test_dependency_paths_must_still_be_the_verified_checkouts(self):
        status = self.add()
        packages, package, _ = self.add_dependency(status)
        real = ladder.run_observed
        def run(argv, cwd, env, timeout, observed, key):
            result = real(argv, cwd, env, timeout, observed, key)
            if key == 'surface_build':
                unverified = packages / 'unverified'
                package.rename(unverified)
                package.symlink_to(unverified, target_is_directory=True)
            return result
        with mock.patch.object(ladder, 'run_observed', side_effect=run):
            snapshot = self.refresh(ok=False, extra=['--packages-dir', str(packages)])
        self.assertEqual(snapshot['failures'][0]['rule'], 'dependency_path_escapes')
        self.assertNotIn('surface_export', snapshot['observations'])

    def test_toolchain_must_name_a_released_origin_and_version(self):
        status = self.add()
        path = status['evidence']['project_dir'] + '/lean-toolchain'
        for pin in ['linked-local', 'stable', 'nightly', '/local/toolchain', '../toolchain',
                    'fixture/toolchain:custom', 'fixture/toolchain:nightly', self.pin + '\nlocal']:
            with self.subTest(pin=pin):
                self.put(path, pin + '\n')
                self.make_review(status)
                snapshot = self.refresh(ok=False)
                self.assertEqual(snapshot['failures'][0]['rule'], 'toolchain_not_released')
                self.assertNotIn('surface_build', snapshot['observations'])

    def test_p4_review_requires_true_no_auto_bound_implicits_attestation(self):
        status = self.add()
        path = status['review']['path']
        original = ladder.read_json(self.repo / path)
        for value in [None, False, 'true']:
            review = dict(original)
            review.pop('no_auto_bound_implicits')
            if value is not None:
                review['no_auto_bound_implicits'] = value
            self.put_json(path, review)
            status['review'] = self.ref(path)
            self.save(status)
            self.refresh(ok=False)
            self.assert_rule('review_schema')

    def test_p4_rejects_failure_judgement(self):
        self.add()
        report = ladder.read_json(FIXTURES / 'accepted_report.json')
        report['judgement'] = 'failure'
        self.rejected('comparator_rejected', report=report)

    def test_p4_rejects_each_unsuccessful_step(self):
        self.add()
        for step in ladder.STEPS:
            for judgement in (['failure', 'success'] if step in {'build_challenge', 'export_challenge'} else ['failure', 'skipped']):
                with self.subTest(step=step, judgement=judgement):
                    report = ladder.read_json(FIXTURES / 'accepted_report.json')
                    report['report'][step]['judgement'] = judgement
                    snapshot = self.rejected('comparator_step_failed', report=report)
                    self.assertIn(step, snapshot['failures'][0]['detail'])

    def test_p4_rejects_each_unsuccessful_kernel(self):
        self.add()
        for kernel in ['Lean default', 'Fixture external']:
            for judgement in ['failure', 'skipped']:
                with self.subTest(kernel=kernel, judgement=judgement):
                    report = ladder.read_json(FIXTURES / 'accepted_report.json')
                    report['report']['kernel_reports'][kernel]['judgement'] = judgement
                    self.rejected('comparator_kernel_failed', report=report)

    def test_p4_rejects_missing_default_kernel(self):
        self.add()
        report = ladder.read_json(FIXTURES / 'accepted_report.json')
        del report['report']['kernel_reports']['Lean default']
        self.rejected('comparator_default_kernel_missing', report=report)

    def test_p4_rejects_nonzero_exit_even_when_report_accepts(self):
        self.add()
        for code in [1, 2]:
            with self.subTest(code=code):
                self.rejected('comparator_exit_nonzero', exit=code)

    def test_comparator_rejection_reports_step_judgement_and_named_theorems_at_exit_one(self):
        self.add()
        for step in ['check_axioms', 'compare_statements', 'export_solution']:
            with self.subTest(step=step):
                report = ladder.read_json(FIXTURES / 'accepted_report.json')
                report['judgement'] = 'failure'
                report['report'][step] = {'judgement': 'failure', 'output': {'str': {'string':
                    'Theorem reported.result failed: comparator explanation'}}}
                self.scenario(report=report, exit=1)
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    code = ladder.main(['--repo-root', str(self.repo), 'verify', '--claim', 'TH-1'])
                self.assertEqual(code, 1)
                printed = json.loads(output.getvalue())
                snapshot = self.snapshot()
                rule = 'comparator_rejected:' + step
                self.assertEqual(snapshot['reason_code'], rule)
                detail = json.loads(snapshot['failures'][0]['detail'])
                self.assertEqual(detail['judgement'], 'failure')
                self.assertIn('reported.result', snapshot['failures'][0]['detail'])
                self.assertEqual(printed['claims'][0]['reason_code'], rule)
                self.assertIn('reported.result', printed['claims'][0]['failures'][0]['detail'])
                self.assertEqual(snapshot['observations']['comparator_report'], report | {
                    'report': report['report'] | {'config': ladder.comparator_config(self.status()['evidence'])}})

    def test_p4_rejects_configuration_mismatch(self):
        status = self.add()
        for key, value in [('challenge_module', 'Other'), ('solution_module', 'Other'),
                           ('theorem_names', ['other']), ('permitted_axioms', ['sorryAx']),
                           ('definition_names', ['hole']), ('external_kernels', {'fake': ['true']})]:
            with self.subTest(key=key):
                report = ladder.read_json(FIXTURES / 'accepted_report.json')
                config = ladder.comparator_config(status['evidence'])
                config[key] = value
                report['report']['config'] = config
                self.rejected('comparator_config_mismatch', report=report)

    def test_p4_rejects_unreadable_and_malformed_reports(self):
        self.add()
        cases = ['not JSON', '[]', '{}', 'null', '{"version":"a","version":"b"}', 'NaN']
        report = ladder.read_json(FIXTURES / 'accepted_report.json')
        report['report'].pop('export_solution')
        cases.append(json.dumps(report))
        report = ladder.read_json(FIXTURES / 'accepted_report.json')
        report['sandboxed'] = 'true'
        cases.append(json.dumps(report))
        report = ladder.read_json(FIXTURES / 'accepted_report.json')
        report['report']['check_axioms']['output'] = {'str': {'string': 1}}
        cases.append(json.dumps(report))
        for raw in cases:
            with self.subTest(raw=raw[:80]):
                self.rejected('comparator_report_unreadable', raw=raw)

    def test_p4_report_output_is_truncated_and_hash_bound(self):
        self.add()
        report = ladder.read_json(FIXTURES / 'accepted_report.json')
        report['report']['build_solution']['output']['proc']['stdout'] = 'x' * (ladder.OUTPUT_LIMIT + 100)
        self.scenario(report=report)
        snapshot = self.refresh()
        observed = snapshot['observations']
        self.assertEqual(len(observed['comparator_report']['report']['build_solution']['output']['proc']['stdout']), ladder.OUTPUT_LIMIT)
        self.assertTrue(observed['comparator']['stdout_truncated'])
        self.assertIn('build_solution.stdout', observed['report_outputs_truncated'])
        self.assertTrue(ladder.check(self.repo)['ok'])
        observed['comparator_report']['judgement'] = 'failure'
        self.put_json('reports/proofs/TH-1/verification.json', snapshot)
        self.assert_rule('verification_failed')

    def test_p4_surface_closure_failure(self):
        status = self.add()
        self.put(status['evidence']['project_dir'] + '/Helper.lean', 'def helper : Nat := 1\n')
        snapshot = self.rejected('statement_surface_incomplete', build_exit=1, source_dependencies=['Helper.lean'])
        self.assertIn('Helper', snapshot['failures'][0]['detail'])

    def test_complete_surface_build_error_is_not_an_incomplete_surface_and_tail_is_redacted(self):
        self.add()
        snapshot = self.rejected('challenge_build_failed', build_exit=1,
                                 build_stdout='x' * (ladder.OUTPUT_LIMIT + 1000) + '\n' + str(self.repo / 'syntax.lean') + ': syntax error\n',
                                 build_stderr='/some/other/private/file.lean: failure at end')
        observed = snapshot['observations']
        tail = observed['challenge_build_failure_tail']
        self.assertLessEqual(len(tail.encode('utf-8')), ladder.OUTPUT_LIMIT + 2)
        self.assertIn('syntax error', tail)
        self.assertIn('failure at end', tail)
        self.assertNotIn(str(self.repo), tail)
        self.assertNotIn('/some/other/private', tail)
        self.assertNotIn('statement_surface_incomplete', {e['rule'] for e in snapshot['failures']})
        self.assertEqual(snapshot['failures'][0]['detail'], tail)
        self.assertNotIn('comparator', observed)

    def test_table_discloses_review_notes_and_outcomes_with_reason_codes(self):
        status = self.add()
        self.make_review(status, verdict='faithful-with-notes', notes='Review qualification | with a\nnew line')
        self.refresh()
        text, ok = ladder.table(self.repo)
        self.assertTrue(ok)
        self.assertIn('faithful-with-notes', text)
        self.assertIn('Review qualification \\| with a new line', text)
        self.assertIn('pass (comparator_accepted)', text)
        report = ladder.read_json(FIXTURES / 'accepted_report.json')
        report['sandboxed'] = False
        self.scenario(report=report)
        self.refresh()
        self.assertIn('advisory_pass (p4_build_not_sandboxed)', ladder.table(self.repo)[0])
        report['judgement'] = 'failure'
        report['report']['check_axioms']['judgement'] = 'failure'
        self.scenario(report=report, exit=1)
        self.refresh(ok=False)
        self.assertIn('fail (comparator_rejected:check_axioms)', ladder.table(self.repo)[0])

    def test_p4_declarative_configuration_required(self):
        status = self.add()
        self.put(status['evidence']['project_dir'] + '/lakefile.lean', '-- must be refused\n')
        self.assertIn('lakefile_not_declarative', [e['rule'] for e in self.refresh(ok=False)['failures']])

    def test_p4_definition_holes_are_refused_even_when_empty(self):
        status = self.add()
        for value in [[], ['hole']]:
            status['evidence']['definition_names'] = value
            self.save(status)
            self.assertIn('definition_names_not_supported', [e['rule'] for e in self.refresh(ok=False)['failures']])

    def test_p4_configuration_and_declared_files_must_exist(self):
        status = self.add()
        project = self.repo / status['evidence']['project_dir']
        for name in [*ladder.CONFIG_FILES, 'Challenge.lean', 'Solution.lean']:
            with self.subTest(file=name):
                data = (project / name).read_bytes()
                (project / name).unlink()
                self.assertIn('missing_evidence', [e['rule'] for e in self.refresh(ok=False)['failures']])
                (project / name).write_bytes(data)

    def test_p4_dependencies_use_git_pin_cleanliness_and_external_cache(self):
        status = self.add()
        packages, package, revision = self.add_dependency(status)
        before = {p.relative_to(package): p.read_bytes() for p in package.rglob('*') if p.is_file()}
        snapshot = self.refresh(extra=['--packages-dir', str(packages)])
        self.assertEqual(snapshot['observations']['dependencies'], [{'name': 'dep', 'rev': revision}])
        self.assertEqual(before, {p.relative_to(package): p.read_bytes() for p in package.rglob('*') if p.is_file()})
        self.assertTrue(ladder.check(self.repo)['ok'])

    def test_p4_dependency_git_worktree_indirection(self):
        status = self.add()
        packages, package, revision = self.add_dependency(status)
        external = self.base / 'worktree-cache'
        external.mkdir()
        subprocess.run(['git', 'worktree', 'add', '--detach', str(external / 'dep')], cwd=package, check=True, capture_output=True)
        self.assertTrue((external / 'dep/.git').is_file())
        self.refresh(extra=['--packages-dir', str(external)])

    def test_empty_dot_git_cannot_inherit_parent_checkout(self):
        status = self.add()
        packages, package, revision = self.add_dependency(status)
        (package / '.git').rename(packages / '.git')
        (package / '.git').mkdir()
        snapshot = self.refresh(ok=False, extra=['--packages-dir', str(packages)])
        self.assertEqual(snapshot['failures'][0]['rule'], 'dependency_not_git')
        self.assertNotIn('surface_build', snapshot['observations'])

    def test_dependency_index_flags_cannot_hide_source_modifications(self):
        status = self.add()
        packages, package, revision = self.add_dependency(status)
        for flag in ['assume-unchanged', 'skip-worktree']:
            with self.subTest(flag=flag):
                subprocess.run(['git', 'update-index', '--' + flag, 'source.txt'], cwd=package, check=True)
                (package / 'source.txt').write_text('hidden modification\n')
                index = (package / '.git/index').read_bytes()
                snapshot = self.refresh(ok=False, extra=['--packages-dir', str(packages)])
                self.assertEqual(snapshot['failures'][0]['rule'], 'dependency_index_flags')
                self.assertEqual(index, (package / '.git/index').read_bytes())
                subprocess.run(['git', 'update-index', '--no-' + flag, 'source.txt'], cwd=package, check=True)
                (package / 'source.txt').write_text('bound dependency source\n')

    def test_git_checks_use_ceiling_and_status_never_refreshes_index(self):
        status = self.add()
        packages, package, revision = self.add_dependency(status)
        os.utime(package / 'source.txt', (100, 100))
        index = (package / '.git/index').read_bytes()
        real = ladder.run_observed
        def run(argv, cwd, env, *args):
            if argv[0] == 'git':
                self.assertEqual(env['GIT_CEILING_DIRECTORIES'], str(package.parent))
                if 'status' in argv:
                    self.assertEqual(argv, ['git', '--no-optional-locks', 'status', '--porcelain'])
            return real(argv, cwd, env, *args)
        with mock.patch.object(ladder, 'run_observed', side_effect=run):
            self.refresh(extra=['--packages-dir', str(packages)])
        self.assertEqual(index, (package / '.git/index').read_bytes())

    def test_hyphenated_manifest_package_name_with_guillemets(self):
        status = self.add()
        packages, package, revision = self.add_dependency(status)
        package.rename(packages / 'dep-with-hyphen')
        path = status['evidence']['project_dir'] + '/lake-manifest.json'
        manifest = ladder.read_json(self.repo / path)
        manifest['packages'][0]['name'] = '«dep-with-hyphen»'
        self.put_json(path, manifest)
        path = status['evidence']['project_dir'] + '/lakefile.toml'
        self.put(path, (self.repo / path).read_text().replace('name = "dep"', 'name = "dep-with-hyphen"'))
        self.make_review(status)
        snapshot = self.refresh(extra=['--packages-dir', str(packages)])
        self.assertEqual(snapshot['observations']['dependencies'], [{'name': 'dep-with-hyphen', 'rev': revision}])

    def test_sandbox_refuses_packages_hidden_by_covered_mounts_before_running(self):
        status = self.add()
        packages, package, revision = self.add_dependency(status)
        real_resolve, real_is_dir = Path.resolve, Path.is_dir
        real_which = ladder.shutil.which
        for root in ['/home', '/root', '/run/user', '/tmp', '/run', '/var']:
            hidden = Path(root) / 'proof-fixture/packages'
            with self.subTest(path=hidden), mock.patch.object(Path, 'resolve', autospec=True, side_effect=lambda p: hidden if p == packages else real_resolve(p)), mock.patch.object(Path, 'is_dir', autospec=True, side_effect=lambda p: True if p == hidden else real_is_dir(p)), mock.patch.object(ladder.shutil, 'which', side_effect=lambda name, **kw: '/fixture/bwrap' if name == 'bwrap' else real_which(name, **kw)):
                snapshot = self.refresh(ok=False, extra=['--packages-dir', str(packages)])
                self.assertEqual(snapshot['failures'][0]['rule'], 'packages_unreachable_in_sandbox')
                self.assertEqual(snapshot['failures'][0]['detail'], str(hidden))
                self.assertNotIn('dependency_checks', snapshot['observations'])
                self.assertNotIn('surface_build', snapshot['observations'])
                self.assertNotIn('comparator', snapshot['observations'])

    def test_p4_rejects_dependency_revision_mismatch(self):
        status = self.add()
        packages, package, revision = self.add_dependency(status)
        path = status['evidence']['project_dir'] + '/lake-manifest.json'
        manifest = ladder.read_json(self.repo / path)
        manifest['packages'][0]['rev'] = '0' * 40
        self.put_json(path, manifest)
        self.make_review(status)
        snapshot = self.refresh(ok=False, extra=['--packages-dir', str(packages)])
        self.assertIn('dependency_revision_mismatch', [e['rule'] for e in snapshot['failures']])
        self.assertNotIn('surface_build', snapshot['observations'])

    def test_p4_rejects_modified_dependency(self):
        status = self.add()
        packages, package, revision = self.add_dependency(status)
        (package / 'source.txt').write_text('modified')
        snapshot = self.refresh(ok=False, extra=['--packages-dir', str(packages)])
        self.assertIn('dependency_modified', [e['rule'] for e in snapshot['failures']])

    def test_p4_rejects_missing_dependency(self):
        status = self.add()
        packages, package, revision = self.add_dependency(status)
        shutil.rmtree(package)
        snapshot = self.refresh(ok=False, extra=['--packages-dir', str(packages)])
        self.assertIn('dependency_missing', [e['rule'] for e in snapshot['failures']])

    def test_p4_default_packages_directory(self):
        status = self.add()
        packages, package, revision = self.add_dependency(status)
        cache = self.repo / status['evidence']['project_dir'] / '.lake/packages'
        cache.parent.mkdir()
        cache.symlink_to(packages, target_is_directory=True)
        self.refresh()

    def test_p4_toolchain_absent_or_comparator_unavailable(self):
        self.add()
        unavailable = self.binary.with_name('lake-unavailable')
        self.binary.rename(unavailable)
        snapshot = self.refresh(ok=False)
        unavailable.rename(self.binary)
        self.assertEqual(snapshot['result'], 'cannot_verify')
        self.assert_rule('verification_failed')
        self.scenario(no_comparator=True)
        snapshot = self.refresh(ok=False)
        self.assertEqual(snapshot['result'], 'cannot_verify')
        self.assertIn('toolchain_has_no_comparator', snapshot['failures'][0]['detail'])
        self.assert_rule('verification_failed')

    def test_p4_timeout_records_diagnostic_and_override(self):
        self.add()
        self.scenario(timeout=True)
        snapshot = self.refresh(ok=False, extra=['--timeout', '1'])
        self.assertIn('execution_timeout', [e['rule'] for e in snapshot['failures']])
        observed = snapshot['observations']['comparator']
        self.assertEqual(observed['timeout_seconds'], 1)
        self.assertTrue(observed['timeout'])
        self.assertIn('fixture timeout diagnostic', observed['stdout'])

    def test_p4_uses_minimal_environment_closed_stdin_and_sandbox_flag(self):
        self.add()
        self.enterContext(mock.patch.dict(os.environ, {'LEAN_PATH': '/untrusted', 'COMPARATOR_BWRAP': '/untrusted'}))
        real = ladder.run_observed
        seen = []
        def run(argv, cwd, env, timeout, observations, key):
            if key == 'surface_export':
                self.assertEqual(env['LEAN_PATH'], '.lake/build/lib/lean')
            else:
                self.assertNotIn('LEAN_PATH', env)
            self.assertNotIn('COMPARATOR_BWRAP', env)
            self.assertEqual(timeout, 3600)
            seen.append(argv)
            return real(argv, cwd, env, timeout, observations, key)
        real_which = ladder.shutil.which
        for bwrap in [False, True]:
            with self.subTest(bwrap=bwrap), mock.patch.object(ladder, 'run_observed', side_effect=run), mock.patch.object(ladder.shutil, 'which', side_effect=lambda name, **kw: '/fixture/bwrap' if name == 'bwrap' and bwrap else None if name == 'bwrap' else real_which(name, **kw)):
                snapshot = self.refresh()
                argv = snapshot['observations']['comparator']['argv']
                self.assertEqual('--inadvisably-no-sandbox' in argv, not bwrap)
                self.assertIn('--paranoid', argv)

    def test_p4_same_vendor_review(self):
        status = self.add()
        self.make_review(status, reviewer_vendor=' VENDOR-A ')
        self.refresh(ok=False)
        self.assert_rule('review_same_vendor')

    def test_p4_not_faithful_review(self):
        status = self.add()
        self.make_review(status, verdict='not-faithful')
        self.refresh(ok=False)
        self.assert_rule('review_verdict')

    def test_p4_review_theorem_names_must_equal_status_exactly(self):
        status = self.add()
        self.make_review(status, theorem_names=['different'])
        self.refresh(ok=False)
        self.assert_rule('review_theorems_mismatch')

    def test_review_both_or_neither_fields_are_enforced_in_code(self):
        status = self.add()
        path = status['review']['path']
        original = ladder.read_json(self.repo / path)
        for omitted in ['theorem_names', 'p4_inventory_sha256', 'challenge_module', 'solution_module']:
            review = dict(original)
            review.pop(omitted)
            self.put_json(path, review)
            status['review'] = self.ref(path)
            self.save(status)
            self.refresh(ok=False)
            self.assert_rule('review_schema')

    def test_non_object_review_fails_per_claim_and_continues(self):
        status = self.add()
        self.add('P2', cid='TH-2')
        for value in [[], None]:
            with self.subTest(review=value):
                self.put_json(status['review']['path'], value)
                status['review'] = self.ref(status['review']['path'])
                self.save(status)
                for command in ['verify', 'check', 'table']:
                    with self.subTest(command=command), contextlib.redirect_stdout(io.StringIO()) as output:
                        code = ladder.main(['--repo-root', str(self.repo), command])
                    self.assertEqual(code, 1, output.getvalue())
                    if command == 'table':
                        self.assertIn('TH-1', output.getvalue())
                        self.assertIn('TH-2', output.getvalue())
                    else:
                        result = json.loads(output.getvalue())
                        self.assertTrue(any(f['claim_id'] == 'TH-1' and f['rule'] == 'review_schema'
                                            for f in result['failures']), result)
                        self.assertFalse(any(f['claim_id'] == 'TH-2' for f in result['failures']), result)
                self.assertEqual(self.snapshot('TH-2')['result'], 'pass')

    def test_live_setup_skips_unreleased_candidates_and_prints_reason(self):
        class Probe(LiveComparatorTests):
            pass
        root = self.base / 'toolchains'
        candidates = [root / name / 'bin/lake' for name in
                      ['aaa--toolchain---nightly', 'bbb-locally-linked',
                       self.pin.replace('/', '--').replace(':', '---')]]
        result = subprocess.CompletedProcess([], 0, b'--paranoid --json --challenge-from-export', b'')
        with mock.patch.object(ladder.shutil, 'which', return_value=None), \
                mock.patch.object(Path, 'glob', return_value=candidates), \
                mock.patch.object(subprocess, 'run', return_value=result) as run, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            Probe.setUpClass()
        self.assertEqual(Probe.pin, self.pin)
        self.assertEqual(run.call_count, 1)
        self.assertIn('toolchain_not_released', output.getvalue())
        self.assertIn('nightly', output.getvalue())
        self.assertIn('locally-linked', output.getvalue())

    def test_p4_module_identity_is_reviewed_and_part_of_the_inventory_digest(self):
        status = self.add()
        project = status['evidence']['project_dir']
        self.put(project + '/Challenge.lean', 'theorem result : 1 = 1 := by sorry\n')
        weaker = project + '/Helper.lean'
        self.put(weaker, 'theorem result : True := by sorry\n')
        status['evidence']['statement_surface'].append(weaker)
        self.make_review(status)
        old_review = ladder.read_json(self.repo / status['review']['path'])
        self.refresh()
        for field in ['challenge_module', 'solution_module']:
            with self.subTest(field=field):
                status['evidence'][field] = 'Helper'
                self.save(status)
                self.assert_rule('review_stale')
                snapshot = self.refresh(ok=False)
                self.assertEqual(snapshot['failures'][0]['rule'], 'review_stale')
                self.assertNotIn('surface_build', snapshot['observations'])
                self.make_review(status)
                new_review = ladder.read_json(self.repo / status['review']['path'])
                self.assertNotEqual(new_review['p4_inventory_sha256'], old_review['p4_inventory_sha256'])
                # Editing the module field alone cannot repair the bound digest.
                new_review['p4_inventory_sha256'] = old_review['p4_inventory_sha256']
                self.put_json(status['review']['path'], new_review)
                status['review'] = self.ref(status['review']['path'])
                self.save(status)
                self.assert_rule('review_stale')
                status['evidence'][field] = 'Challenge' if field == 'challenge_module' else 'Solution'
                self.make_review(status)

    def test_changed_valid_build_manifest_and_toolchain_pins_stale_the_review(self):
        status = self.add()
        self.refresh()
        project = status['evidence']['project_dir']
        replacements = {'lakefile.toml': lambda text: text.replace('fixture', 'renamed'),
                        'lake-manifest.json': lambda text: text.replace('fixture', 'renamed'),
                        'lean-toolchain': lambda text: text.replace('fixture/', 'another/')}
        for name, change in replacements.items():
            with self.subTest(name=name):
                path = self.repo / project / name
                original = path.read_text()
                path.write_text(change(original))
                self.assert_rule('review_stale')
                snapshot = self.refresh(ok=False)
                self.assertEqual(snapshot['failures'][0]['rule'], 'review_stale')
                self.assertNotIn('surface_build', snapshot['observations'])
                path.write_text(original)
        # Offline check still detects the stale review; verify diagnoses invalid
        # configuration before needing that review.
        path = self.repo / project / 'lean-toolchain'
        path.write_text('locally-linked\n')
        self.assert_rule('review_stale')
        self.assertEqual(self.refresh(ok=False)['failures'][0]['rule'], 'toolchain_not_released')

    def test_p4_status_and_review_pass_shared_schema_validator(self):
        from quality_gates import _schema_failures
        status = self.add()
        review = ladder.read_json(self.repo / status['review']['path'])
        self.assertEqual(_schema_failures(status, ROOT / 'contracts/schemas/proof_status_v1.json'), [])
        self.assertEqual(_schema_failures(review, ROOT / 'contracts/schemas/proof_review_v1.json'), [])

    def test_p4_surface_and_config_edits_review_stale_and_verification(self):
        status = self.add()
        self.refresh()
        for path in [*status['evidence']['statement_surface'], status['manuscript']['path'],
                     *(status['evidence']['project_dir'] + '/' + name for name in ladder.CONFIG_FILES)]:
            with self.subTest(path=path):
                original = (self.repo / path).read_bytes()
                (self.repo / path).write_bytes(original + b'\n')
                self.assert_rule('review_stale')
                self.assert_rule('stale_verification')
                (self.repo / path).write_bytes(original)

    def test_p4_any_project_source_change_or_addition_stales_verification(self):
        status = self.add()
        self.refresh()
        path = status['evidence']['project_dir'] + '/Solution.lean'
        self.put(path, 'theorem result : True := by trivial\n')
        self.assert_rule('stale_verification')
        # A proof-only edit does not require re-reviewing an unchanged statement.
        self.refresh()
        self.put(status['evidence']['project_dir'] + '/__pycache__/Extra.lean', '-- source\n')
        self.assert_rule('stale_verification')

    def test_p4_review_overwrite_requires_status_refresh(self):
        status = self.add()
        self.refresh()
        review = ladder.read_json(self.repo / status['review']['path'])
        review['added_hypotheses'].append('A newly recorded assumption')
        self.put_json(status['review']['path'], review)
        self.assert_rule('review_stale')

    def test_headline_p4_requires_paranoid_even_with_advisory_override(self):
        self.add(headline=True)
        self.refresh(extra=['--no-paranoid'])
        self.assert_rule('headline_requires_paranoid', allow_advisory=True)
        self.assertNotIn('--paranoid', self.snapshot()['observations']['comparator']['argv'])


class LiveComparatorTests(PackFixture, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        candidates = []
        on_path = shutil.which('lake')
        if on_path:
            candidates.append(Path(on_path).resolve())
        elan = Path(os.environ.get('ELAN_HOME', str(Path.home() / '.elan')))
        candidates.extend(sorted((elan / 'toolchains').glob('*/bin/lake')))
        reasons = []
        for candidate in dict.fromkeys(candidates):
            # Never launch an elan shim, whose first action might be a download.
            if candidate.name != 'lake' or candidate.parent.parent.parent.name != 'toolchains':
                reasons.append('PATH lake is not a directly named installed toolchain')
                continue
            pin = candidate.parent.parent.name.replace('---', ':', 1).replace('--', '/')
            if not re.fullmatch(ladder.RELEASED_TOOLCHAIN, pin):
                reason = 'toolchain_not_released: ' + pin
                reasons.append(reason)
                print('LIVE comparator candidate SKIPPED: ' + reason, flush=True)
                continue
            try:
                with tempfile.TemporaryDirectory() as temporary:
                    result = subprocess.run([str(candidate), 'comparator', '--help'], cwd=temporary,
                                            stdin=subprocess.DEVNULL, capture_output=True, timeout=15)
                if result.returncode == 0 and b'--paranoid' in result.stdout and b'--json' in result.stdout:
                    cls.live_binary = candidate
                    cls.pin = pin
                    return
                reasons.append('installed toolchain has no comparator')
            except (OSError, subprocess.TimeoutExpired) as exc:
                reasons.append(str(exc))
        reason = '; '.join(reasons) or 'no real toolchain on PATH or under ELAN_HOME'
        print('LIVE comparator SKIPPED: ' + reason, flush=True)
        raise unittest.SkipTest(reason)

    def setUp(self):
        super().setUp()
        self.enterContext(mock.patch.dict(os.environ, {'PATH': str(self.live_binary.parent) + os.pathsep + os.environ.get('PATH', os.defpath)}))

    def live(self, name, challenge, solution, expected_step=None, helper=None, status=None, extra=()):
        status = status or self.add(headline=True)
        project = status['evidence']['project_dir']
        self.put(project + '/Challenge.lean', challenge)
        self.put(project + '/Solution.lean', solution)
        if helper:
            self.put(project + '/Helper.lean', helper)
        self.make_review(status)
        snapshot = self.refresh(ok=expected_step is None, extra=extra)
        observed = snapshot['observations']
        print(f"LIVE comparator {name}: result={snapshot['result']}; elapsed={snapshot['elapsed_seconds']:.3f}s", flush=True)
        if expected_step == 'surface':
            self.assertIn('statement_surface_incomplete', [f['rule'] for f in snapshot['failures']])
            self.assertNotIn('comparator', observed)
        elif expected_step:
            self.assertEqual(snapshot['result'], 'fail')
            self.assertEqual(observed['comparator_report']['report'][expected_step]['judgement'], 'failure', observed)
            self.assertEqual(snapshot['reason_code'], 'comparator_rejected:' + expected_step)
        else:
            self.assertIn(snapshot['result'], ['pass', 'advisory_pass'])
            self.assertEqual(observed['kernels']['Lean default'], 'success')
            self.assertGreaterEqual(len(observed['kernels']), 2)
            print('LIVE comparator kernels: ' + ', '.join(sorted(observed['kernels'])), flush=True)
            self.assertTrue(ladder.check(self.repo, allow_advisory=True)['ok'])
            if snapshot['result'] == 'advisory_pass':
                self.assert_rule('p4_build_not_sandboxed')
        return snapshot

    def test_generated_manifest_is_accepted_without_hand_edits(self):
        status = self.add(headline=True)
        project = self.repo / status['evidence']['project_dir']
        manifest = project / 'lake-manifest.json'
        manifest.unlink()
        env_root = self.base / 'update-env'
        env_root.mkdir()
        env = ladder.offline_environment(env_root, self.pin)
        env['PATH'] = str(self.live_binary.parent) + os.pathsep + env['PATH']
        result = subprocess.run([str(self.live_binary), 'update'], cwd=project, env=env,
                                stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        generated = manifest.read_bytes()
        self.assertIs(type(ladder.read_json(manifest)['fixedToolchain']), bool)
        self.live('lake update manifest', 'theorem result : True := by sorry\n',
                  'theorem result : True := True.intro\n', status=status)
        self.assertEqual(manifest.read_bytes(), generated)
        print('LIVE lake update: ' + (result.stdout + result.stderr).decode().strip(), flush=True)

    def test_local_git_dependency_with_lean_configuration(self):
        status = self.add(headline=True)
        packages, package, _ = ProofLadderTests.add_dependency(self, status)
        (package / 'lakefile.lean').write_text('import Lake\nopen Lake DSL\npackage dep\nlean_lib Dep\n')
        (package / 'Dep.lean').write_text('def dependencyTruth : Prop := True\n')
        (package / '.gitignore').write_text('.lake/\n')
        subprocess.run(['git', 'add', '.'], cwd=package, check=True, capture_output=True)
        subprocess.run(['git', '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                        'commit', '-m', 'Lean dependency fixture'], cwd=package, check=True, capture_output=True)
        rev = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=package, check=True, capture_output=True).stdout.decode().strip()
        project = status['evidence']['project_dir']
        path = project + '/lake-manifest.json'
        manifest = ladder.read_json(self.repo / path)
        manifest['packages'][0].update(url=package.as_uri(), rev=rev, inputRev=rev, scope='', inherited=False,
                                      configFile='lakefile.lean', manifestFile='lake-manifest.json', subDir=None)
        self.put_json(path, manifest)
        config = project + '/lakefile.toml'
        text = (self.repo / config).read_text()
        self.put(config, text[:text.index('[[require]]')] + '\n[[require]]\nname = "dep"\ngit = ' +
                 json.dumps(package.as_uri()) + '\nrev = ' + json.dumps(rev) + '\n')
        cached = []
        real = ladder.run_observed
        def run(argv, cwd, env, timeout, observed, key):
            result = real(argv, cwd, env, timeout, observed, key)
            if key == 'surface_build':
                cached.extend(p.relative_to(cwd).as_posix() for p in (cwd / '.lake/config').rglob('*') if p.is_file())
            return result
        with mock.patch.object(ladder, 'run_observed', side_effect=run):
            self.live('local git dependency with lakefile.lean',
                      'import Dep\ntheorem result : dependencyTruth := by sorry\n',
                      'import Dep\ntheorem result : dependencyTruth := True.intro\n',
                      status=status, extra=['--packages-dir', str(packages)])
        self.assertTrue(any(p.endswith('/lakefile.olean') for p in cached), cached)
        self.assertTrue(any(p.endswith('/lakefile.olean.trace') for p in cached), cached)
        print('LIVE dependency config cache: ' + ', '.join(sorted(cached)), flush=True)

    def test_package_directory_names_match_lake(self):
        names = ['dep', 'dep.0', 'dep.1', '0', '7', '_dep', 'A_1.X2',
                 '«package-name»', '«dep.01»', '«007»', '«.dep»', '«-dep»', '«a..b»', '«dep.»']
        probe = self.base / 'Names.lean'
        probe.write_text('import Lake.Load.Manifest\ndef main : IO Unit := do\n'
            '  for raw in (' + json.dumps(names, ensure_ascii=False) + ' : List String) do\n'
            '    let json := Lean.Json.mkObj [("name", Lean.toJson raw), ("type", Lean.toJson "git"),\n'
            '      ("url", Lean.toJson "fixture"), ("rev", Lean.toJson "fixture"), ("inherited", Lean.toJson false)]\n'
            '    let entry ← IO.ofExcept (Lake.PackageEntry.fromJson? json)\n'
            '    IO.println entry.dirName\n')
        env_root = self.base / 'name-env'
        env_root.mkdir()
        env = ladder.offline_environment(env_root, self.pin)
        env['PATH'] = str(self.live_binary.parent) + os.pathsep + env['PATH']
        result = subprocess.run([str(self.live_binary.with_name('lean')), '--run', str(probe)],
                                cwd=self.base, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.decode().splitlines(), [ladder.package_name(name) for name in names])
        print('LIVE package names: all ' + str(len(names)) + ' directory names equal Lake dirName', flush=True)

    def test_normalized_names_and_unverified_sibling_never_execute_configuration(self):
        status = self.add()
        packages, package, rev = ProofLadderTests.add_dependency(self, status)
        marker = self.base / 'unverified-package-ran'
        path = status['evidence']['project_dir'] + '/lake-manifest.json'
        manifest = ladder.read_json(self.repo / path)
        for raw, sibling, rule in [('dep.01', 'dep.1', 'manifest_value_not_allowed:name'),
                                   ('007', '7', 'manifest_value_not_allowed:name'),
                                   ('dep', 'dep.1', 'unverified_package_directory')]:
            with self.subTest(name=raw):
                package.rename(packages / raw)
                package = packages / raw
                extra = packages / sibling
                extra.mkdir()
                (extra / 'lakefile.lean').write_text('import Lake\nopen Lake DSL\n'
                    '#eval IO.FS.writeFile ' + json.dumps(str(marker)) + ' "unverified"\npackage dep\n')
                manifest['packages'][0].update(name=raw, url=package.as_uri(), inputRev=rev,
                                              inherited=False, configFile='lakefile.lean')
                self.put_json(path, manifest)
                self.make_review(status)
                snapshot = self.refresh(ok=False, extra=['--packages-dir', str(packages)])
                self.assertEqual(snapshot['failures'][0]['rule'], rule)
                self.assertNotIn('surface_build', snapshot['observations'])
                self.assertFalse(marker.exists())
                shutil.rmtree(extra)
                print('LIVE package ' + raw + ': ' + rule + '; sibling marker absent', flush=True)

    def test_accepting(self):
        self.live('accepting', 'theorem result : True := by sorry\n', 'theorem result : True := True.intro\n')

    def test_dotted_lean_options_are_accepted_and_build(self):
        status = self.add(headline=True)
        path = status['evidence']['project_dir'] + '/lakefile.toml'
        original = (self.repo / path).read_text()
        self.put(path, original.replace('[leanOptions]', '[leanOptions]\npp.unicode.fun = true\nweak.linter.mathlibStandardSet = true\nweak.linter.unusedVariables = false\nsynthInstance.maxHeartbeats = 1000'))
        self.live('dotted options', 'theorem result : True := by sorry\n',
                  'theorem result : True := True.intro\n', status=status)

    def test_complete_surface_with_syntax_error_is_a_build_failure(self):
        status = self.add()
        self.put(status['evidence']['project_dir'] + '/Challenge.lean', 'theorem result : True := by invalid_tactic_here\n')
        self.make_review(status)
        snapshot = self.refresh(ok=False)
        self.assertEqual(snapshot['reason_code'], 'challenge_build_failed')
        tail = snapshot['observations']['challenge_build_failure_tail']
        self.assertIn('unknown tactic', tail)
        self.assertNotIn(str(self.repo), tail)
        self.assertNotIn(str(self.live_binary.parent.parent), tail)
        print(f"LIVE comparator complete surface build failure: {snapshot['elapsed_seconds']:.3f}s", flush=True)

    def test_nested_missing_surface_import_is_named_without_elaboration(self):
        status = self.add()
        marker = self.base / 'missing-import-was-elaborated'
        project = status['evidence']['project_dir']
        self.put(project + '/Challenge.lean', 'import Hidden.Helper\ntheorem result : True := by sorry\n')
        self.put(project + '/Hidden/Helper.lean', '#eval IO.FS.writeFile ' + json.dumps(str(marker)) + ' "bad"\n')
        self.make_review(status)
        snapshot = self.refresh(ok=False)
        self.assertEqual(snapshot['reason_code'], 'statement_surface_incomplete')
        self.assertIn('Hidden.Helper', snapshot['failures'][0]['detail'])
        self.assertFalse(marker.exists())
        self.assertNotIn('comparator', snapshot['observations'])
        print(f"LIVE comparator missing Hidden.Helper: {snapshot['elapsed_seconds']:.3f}s; marker absent", flush=True)

    def test_sorry(self):
        self.live('sorry', 'theorem result : True := by sorry\n', 'theorem result : True := by sorry\n', 'check_axioms')

    def test_weaker_statement(self):
        self.live('weaker statement', 'theorem result : 1 = 1 := by sorry\n', 'theorem result : True := True.intro\n', 'compare_statements')

    def test_changed_definition(self):
        self.live('changed definition', 'def premise : Prop := False\ntheorem result : premise := by sorry\n',
                  'def premise : Prop := True\ntheorem result : premise := True.intro\n', 'compare_statements')

    def test_added_axiom(self):
        self.live('added axiom', 'theorem result : True := by sorry\n',
                  'axiom extra : True\ntheorem result : True := extra\n', 'check_axioms')

    def test_native_decide(self):
        self.live('native_decide', 'theorem result : 1 = 1 := by sorry\n',
                  'theorem result : 1 = 1 := by native_decide\n', 'check_axioms')

    def test_missing_theorem(self):
        self.live('missing theorem', 'theorem result : True := by sorry\n',
                  'theorem other : True := True.intro\n', 'export_solution')

    def test_incomplete_surface(self):
        self.live('incomplete surface', 'import Helper\ntheorem result : True := by sorry\n',
                  'theorem result : True := True.intro\n', 'surface', helper='def extra := 1\n')

    def test_glob_configuration_is_refused_before_build(self):
        status = self.add()
        path = status['evidence']['project_dir'] + '/lakefile.toml'
        self.put(path, (self.repo / path).read_text().replace('roots = ["Challenge"]',
                                                         'roots = ["Challenge"]\nglobs = ["Challenge.*"]'))
        self.make_review(status)
        snapshot = self.refresh(ok=False)
        self.assertEqual(snapshot['failures'][0]['rule'], 'lakefile_key_not_allowed:lean_lib.globs')
        self.assertNotIn('surface_build', snapshot['observations'])
        print('LIVE comparator glob: refused before build', flush=True)

    def test_manifest_redirect_is_refused_without_running_target_configuration(self):
        status = self.add()
        project = status['evidence']['project_dir']
        packages, package, rev = ProofLadderTests.add_dependency(self, status)
        marker = self.base / 'redirect-configuration-ran'
        support = self.base / 'Support'
        support.mkdir()
        (support / 'lakefile.lean').write_text('import Lake\nopen Lake DSL\n'
            '#eval IO.FS.writeFile ' + json.dumps(str(marker)) + ' "redirected"\npackage dep\n')
        path = project + '/lake-manifest.json'
        manifest = ladder.read_json(self.repo / path)
        manifest['packages'][0].update(url=package.as_uri(), inputRev=rev, inherited=False,
                                      configFile='lakefile.lean', subDir='../../Support')
        self.put_json(path, manifest)
        self.make_review(status)
        snapshot = self.refresh(ok=False, extra=['--packages-dir', str(packages)])
        self.assertEqual(snapshot['failures'][0]['rule'], 'manifest_value_not_allowed:subDir')
        self.assertNotIn('surface_build', snapshot['observations'])
        self.assertFalse(marker.exists())
        # Establish that this exact redirect target executes without the guard.
        control = self.base / 'redirect-control'
        shutil.copytree(self.repo / project, control)
        (control / '.lake').mkdir()
        (control / '.lake/packages').symlink_to(packages, target_is_directory=True)
        env_root = self.base / 'redirect-env'
        env_root.mkdir()
        env = ladder.offline_environment(env_root, self.pin)
        env['PATH'] = str(self.live_binary.parent) + os.pathsep + env['PATH']
        result = subprocess.run([str(self.live_binary), 'env'], cwd=control, env=env,
                                stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(marker.is_file(), 'the redirect target must execute in the unprotected control')
        marker.unlink()
        self.refresh(ok=False, extra=['--packages-dir', str(packages)])
        self.assertFalse(marker.exists())
        print('LIVE comparator manifest subDir: refused before build; target marker absent; '
              'unprotected control executed target', flush=True)

    def test_surface_export_excludes_executable_non_surface_file_even_without_allowlist(self):
        status = self.add(headline=True)
        project = status['evidence']['project_dir']
        marker = self.base / 'unreviewed-elaboration-ran'
        # Keep the glob's directory present in the reviewed surface itself.
        reviewed = project + '/Challenge/Reviewed.lean'
        self.put(reviewed, 'def reviewedHelper : Nat := 1\n')
        self.put(project + '/Challenge.lean', 'import Challenge.Reviewed\ntheorem result : True := by sorry\n')
        status['evidence']['statement_surface'].append(reviewed)
        self.put(project + '/Challenge/Unreviewed.lean',
                 'import Challenge\n#eval IO.FS.writeFile ' + json.dumps(str(marker)) + ' "unreviewed"\n')
        path = project + '/lakefile.toml'
        self.put(path, (self.repo / path).read_text().replace('roots = ["Challenge"]',
                                                         'roots = ["Challenge"]\nglobs = ["Challenge.*"]'))
        self.make_review(status)
        # Confirm this exact fixture executes at elaboration in the old challenge
        # build location. Use only disposable files and the installed toolchain.
        control = self.base / 'unprotected-control'
        shutil.copytree(self.repo / project, control)
        env_root = self.base / 'control-env'
        env_root.mkdir()
        env = ladder.offline_environment(env_root, self.pin)
        env['PATH'] = str(self.live_binary.parent) + os.pathsep + env['PATH']
        control_run = subprocess.run([str(self.live_binary), 'build', 'Challenge'], cwd=control,
                                     env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
        self.assertEqual(control_run.returncode, 0, control_run.stdout + control_run.stderr)
        self.assertTrue(marker.is_file(), 'the rejecting control must demonstrate elaboration')
        marker.unlink()
        # This layer must work independently of TOML restrictions. Deliberately
        # bypass only that guard, keeping the reviewed config and closure build.
        with mock.patch.object(ladder, 'validate_lakefile'):
            snapshot = self.refresh()
            self.assertTrue(ladder.check(self.repo, allow_advisory=True)['ok'])
        self.assertFalse(marker.exists())
        self.assertEqual(snapshot['observations']['challenge_export']['origin'], 'surface_only_export')
        for key in ['build_challenge', 'export_challenge']:
            self.assertEqual(snapshot['observations']['comparator_report']['report'][key]['judgement'], 'skipped')
        print(f"LIVE comparator non-surface elaboration: result={snapshot['result']}; marker absent; elapsed={snapshot['elapsed_seconds']:.3f}s", flush=True)


if __name__ == '__main__':
    unittest.main()
