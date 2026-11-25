"""Offline store and integration contracts, exercised against real temporary Git repos."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest
import venv
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from artifact_store import (ArtifactStore, ArtifactStoreError, collect_outputs, prepare_inputs)
from program_integration import (IntegrationError, admit, assemble, changed_paths, merge_order, path_in_scope)
from runtime_test_utils import disable_git_background_maintenance

FIXTURES = ROOT / "tests/fixtures/m10_store_integration"
AUTHOR = dict(node_id="producer", session_id="session-a", role="Worker", family="codex",
              backend="stub", resolved_model="stub-model-a", resolved_effort=None)


def git(repo, *args):
    cp = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    return cp.stdout.decode().strip()


def write(root, path, content):
    p = root / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return p


def digest(content):
    return hashlib.sha256(content).hexdigest()


def init(repo):
    repo.mkdir()
    git(repo, "init", "-b", "main")
    disable_git_background_maintenance(repo)
    git(repo, "config", "user.name", "fixture")
    git(repo, "config", "user.email", "fixture@example.invalid")
    git(repo, "config", "commit.gpgsign", "false")
    write(repo, ".gitignore", ".swarm/\n")
    write(repo, "shared.txt", "base\n")
    write(repo, "d/old.txt", "old\n")
    write(repo, "d/other.txt", "other\n")
    # Commands may write here: this is a temporary integration worktree.
    write(repo, "check.py", "import os, pathlib, sys\n"
          "assert sys.stdin.read() == ''\n"
          "assert not (set(os.environ) - {'PATH','HOME','LANG','LC_ALL','TMPDIR','LC_CTYPE','__CF_USER_TEXT_ENCODING'})\n"
          "assert 'M10_PRIVATE_SENTINEL' not in os.environ\n"
          "pathlib.Path('.swarm').mkdir(exist_ok=True)\n"
          "pathlib.Path('.swarm/acceptance.cwd').write_text(str(pathlib.Path.cwd()))\n"
          "print(sys.executable)\n")
    write(repo, "fail.py", "print('failure-marker')\nraise SystemExit(7)\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "base")


class TempCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.store = ArtifactStore(self.root / "store")

    def put(self, content=b"bytes", artifact_id="artifact", **kwargs):
        p = self.workspace / "output.bin"
        p.write_bytes(content)
        return self.store.put(p, program_id="program", artifact_id=artifact_id, author=AUTHOR, **kwargs)

    def code(self, code, func, *args, **kwargs):
        with self.assertRaises((ArtifactStoreError, IntegrationError)) as caught:
            func(*args, **kwargs)
        self.assertEqual(caught.exception.code, code, str(caught.exception))
        return caught.exception


class StoreTests(TempCase):
    def test_unsafe_artifact_ids(self):
        for artifact_id in ("..", "nested/id", "line\nbreak", "trailing\n"):
            with self.subTest(artifact_id=artifact_id):
                self.code("invalid_reference", self.put, artifact_id=artifact_id)

    def test_containment_attestation_attack(self):
        repo = self.root / "repo"
        init(repo)
        source = write(self.workspace, "containment.json", '{"contained": true}')
        # Reproduce an old filing, before artifact ids were validated.
        ref = self.store.put(source, program_id="program", artifact_id="safe", author=AUTHOR)
        record = json.loads(self.store.records.read_text())
        record["artifact_id"] = ref["artifact_id"] = ".."
        self.store.records.write_text(json.dumps(record) + "\n")
        self.code("invalid_reference", prepare_inputs, self.store, repo, [{"ref": ref}])
        self.assertFalse((repo / ".swarm/containment.json").exists())

    def test_default_input_stays_under_inputs(self):
        ref = self.put()
        outside = self.workspace / ".swarm/other"
        outside.mkdir(parents=True)
        (self.workspace / ".swarm/inputs").symlink_to(outside, target_is_directory=True)
        self.code("input_path_outside_inputs", prepare_inputs, self.store, self.workspace, [{"ref": ref}])
        self.assertEqual(list(outside.iterdir()), [])

    def test_artifact_id_schema_patterns(self):
        for filename in ("artifact_ref_v1.json", "artifact_record_v1.json"):
            schema = json.loads((ROOT / "contracts/schemas" / filename).read_text())
            fields = [schema["properties"]["artifact_id"]]
            if filename == "artifact_record_v1.json":
                fields.append(schema["properties"]["inputs"]["items"]["properties"]["artifact_id"])
            for field in fields:
                pattern = field.get("pattern", "")
                for value in ("..", "a/b", "a\nb", "a\n"):
                    with self.subTest(filename=filename, value=value):
                        self.assertTrue(re.search(pattern, value) is None
                                        or re.search(field.get("not", {}).get("pattern", "(?!)"), value) is not None)
                self.assertIsNotNone(re.search(pattern, "artifact-1.v2_a"))

    def test_default_source_path_through_worktree_symlink(self):
        repo = self.root / "repo"
        init(repo)
        linked = self.root / "linked-repo"
        linked.symlink_to(repo, target_is_directory=True)
        path = write(linked, "outputs/result.txt", "linked worktree bytes")
        ref = self.store.put(path, program_id="program", artifact_id="linked", author=AUTHOR)
        self.assertEqual(self.store.record_for(ref)[0]["source_path"], "outputs/result.txt")

    def test_default_source_path_outside_reported_top(self):
        # A changed worktree path must still have a named refusal.
        with mock.patch("artifact_store._git_top", return_value=self.root / "elsewhere"):
            self.code("source_path_outside_worktree", self.put)

    def test_read_only_api_does_not_create_store(self):
        ref = self.put()
        local = self.workspace / "output.bin"
        for existing_root in (False, True):
            missing = self.root / f"missing-{existing_root}"
            if existing_root:
                missing.mkdir()
            store = ArtifactStore(missing)
            calls = [
                (store.verify, (ref,), {}), (store.verify_all, (), {}),
                (store.resolve, ("program", "artifact"), {}), (store.record_for, (ref,), {}),
                (store.check_file, (ref, local), {}),
                (store.materialize, (ref, "absent-copy"), {"workspace": self.workspace}),
            ]
            for func, args, kwargs in calls:
                with self.subTest(root_exists=existing_root, method=func.__name__):
                    self.code("store_not_found", func, *args, **kwargs)
                    self.assertEqual(list(missing.rglob("*")), [])
                    self.assertEqual(missing.exists(), existing_root)
                    self.assertFalse((self.workspace / "absent-copy").exists())

    def test_read_only_cli_does_not_create_store(self):
        ref = self.put()
        ref_file = write(self.root, "ref.json", json.dumps(ref))
        commands = [("verify", "--ref", str(ref_file)), ("verify", "--all"),
                    ("resolve", "--program-id", "program", "--artifact-id", "artifact"),
                    ("materialize", "--ref", str(ref_file), "--dest", "missing-copy", "--workspace", str(self.workspace)),
                    ("check-file", "--ref", str(ref_file), str(self.workspace / "output.bin"))]
        for command in commands:
            with self.subTest(command=command):
                missing = self.root / "missing-cli"
                cp = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/artifact_store.py"),
                                     *command, "--store", str(missing)], capture_output=True)
                self.assertNotEqual(cp.returncode, 0, cp.stdout + cp.stderr)
                self.assertEqual(json.loads(cp.stdout)["code"], "store_not_found")
                self.assertFalse(missing.exists())

    def test_round_trip_per_mode(self):
        for mode in ("empirical", "modeling", "hybrid"):
            with self.subTest(mode=mode):
                fixture = FIXTURES / mode
                metadata = json.loads((fixture / "fixture.json").read_text())
                refs = []
                for i, name in enumerate(metadata["files"]):
                    edges = [dict(ref, edge="evidentiary" if j == 0 else "context") for j, ref in enumerate(refs)]
                    if len(edges) == 1:
                        edges.append(dict(refs[0], edge="context"))
                    ref = self.store.put(fixture / name, program_id=mode, artifact_id=f"{mode}-{i}",
                                         author=AUTHOR, inputs=edges, labels=metadata["labels"], source_path=name)
                    self.assertEqual(set(ref), {"schema_version", "artifact_id", "sha256", "size_bytes"})
                    self.store.verify(ref)
                    records = self.store.resolve(mode, ref["artifact_id"])
                    self.assertEqual(records, self.store.record_for(ref))
                    self.assertEqual(records[0]["author"], AUTHOR)
                    self.assertEqual(records[0]["inputs"], edges)
                    self.assertEqual(records[0]["labels"], metadata["labels"])
                    dest = self.store.materialize(ref, f"{mode}/{name}", workspace=self.workspace)
                    self.assertEqual(dest.read_bytes(), (fixture / name).read_bytes())
                    self.assertFalse(dest.stat().st_mode & 0o222)
                    self.assertFalse(self.store.verify(ref).stat().st_mode & 0o222)
                    self.assertNotEqual(dest.stat().st_ino, self.store.verify(ref).stat().st_ino)
                    refs.append(ref)
        self.assertEqual(self.store.verify_all(), [])

    def test_declared_hash_mismatch(self):
        self.code("declared_hash_mismatch", self.put, declared_sha256="0" * 64)
        self.assertEqual(list(self.store.objects.iterdir()), [])

    def corrupt(self):
        ref = self.put()
        obj = self.store.verify(ref)
        obj.chmod(0o644)
        obj.write_bytes(b"wrong")
        return ref

    def test_corrupt_object_verify(self):
        self.code("store_object_corrupt", self.store.verify, self.corrupt())

    def test_corrupt_object_materialize(self):
        self.code("store_object_corrupt", self.store.materialize, self.corrupt(), "in", workspace=self.workspace)

    def test_corrupt_object_sweep(self):
        ref = self.corrupt()
        failures = self.store.verify_all()
        self.assertTrue(any(f["code"] == "store_object_corrupt" and ref["sha256"] in f.get("path", "") for f in failures))
        self.assertTrue(any(f.get("record_line") == 1 for f in failures))

    def test_put_rehashes_existing_object(self):
        self.corrupt()
        self.code("store_object_corrupt", self.put)

    def test_modified_materialization(self):
        ref = self.put()
        path = self.store.materialize(ref, "copy", workspace=self.workspace)
        path.chmod(0o644)
        path.write_bytes(b"wrong")
        self.code("file_hash_mismatch", self.store.check_file, ref, path)
        self.store.verify(ref)

    def test_missing_object(self):
        ref = self.put()
        self.store.verify(ref).unlink()
        self.code("store_object_missing", self.store.verify, ref)

    def test_wrong_size(self):
        ref = self.put()
        ref["size_bytes"] += 1
        self.code("size_mismatch", self.store.verify, ref)

    def test_store_inside_worktree(self):
        repo = self.root / "repo"
        init(repo)
        exc = self.code("store_inside_worktree", ArtifactStore, repo / ".swarm/store")
        self.assertIn(str(repo), str(exc))
        other = self.root / "linked"
        git(repo, "worktree", "add", "-b", "linked", str(other))
        self.code("store_inside_worktree", ArtifactStore, other / "store")

    def test_absolute_destination_escape(self):
        self.code("path_outside_workspace", self.store.materialize, self.put(), self.root / "escape", workspace=self.workspace)

    def test_parent_destination_escape(self):
        self.code("path_outside_workspace", self.store.materialize, self.put(), "../escape", workspace=self.workspace)

    def test_symlink_destination_escape(self):
        (self.workspace / "link").symlink_to(self.root, target_is_directory=True)
        self.code("path_outside_workspace", self.store.materialize, self.put(), "link/escape", workspace=self.workspace)

    def test_overwrite_different_content(self):
        write(self.workspace, "existing", "other")
        self.code("destination_content_mismatch", self.store.materialize, self.put(), "existing", workspace=self.workspace)

    def test_overwrite_equal_content(self):
        ref = self.put()
        first = self.store.materialize(ref, "existing", workspace=self.workspace)
        self.assertEqual(first, self.store.materialize(ref, "existing", workspace=self.workspace))

    def test_symlinked_output(self):
        source = write(self.workspace, "real", "text")
        (self.workspace / "link").symlink_to(source)
        self.code("symlink_refused", collect_outputs, self.store, self.workspace,
                  [{"artifact_id": "linked-artifact", "path": "link"}], program_id="program", author=AUTHOR, inputs=[])

    def test_symlink_put(self):
        source = write(self.workspace, "real", "text")
        link = self.workspace / "link"
        link.symlink_to(source)
        self.code("symlink_refused", self.store.put, link, program_id="program", artifact_id="a", author=AUTHOR)

    def test_missing_output(self):
        exc = self.code("output_missing", collect_outputs, self.store, self.workspace,
                        [{"artifact_id": "absent-artifact", "path": "absent"}], program_id="program", author=AUTHOR, inputs=[])
        self.assertIn("absent-artifact", str(exc))

    def test_output_escape(self):
        exc = self.code("path_outside_workspace", collect_outputs, self.store, self.workspace,
                        [{"artifact_id": "escaped-artifact", "path": "../absent"}], program_id="program", author=AUTHOR, inputs=[])
        self.assertIn("escaped-artifact", str(exc))

    def test_input_not_ignored(self):
        repo = self.root / "repo"
        init(repo)
        self.code("input_path_not_ignored", prepare_inputs, self.store, repo,
                  [{"ref": self.put(), "materialize_as": "tracked-input.bin"}])
        self.assertFalse((repo / "tracked-input.bin").exists())

    def test_across_worktrees(self):
        repo = self.root / "repo"
        init(repo)
        producer, consumer = self.root / "producer", self.root / "consumer"
        git(repo, "worktree", "add", "-b", "producer", str(producer))
        git(repo, "worktree", "add", "-b", "consumer", str(consumer))
        write(producer, "out.bin", "cross-worktree bytes")
        ref = collect_outputs(self.store, producer, [{"artifact_id": "handoff", "path": "out.bin"}],
                              program_id="program", author=AUTHOR, inputs=[])[0]
        git(repo, "worktree", "remove", "--force", str(producer))
        self.assertFalse(producer.exists())
        result = prepare_inputs(self.store, consumer, [{"ref": ref}])[0]
        self.assertEqual(Path(result["path"]).read_text(), "cross-worktree bytes")
        self.assertEqual(Path(result["path"]), consumer / ".swarm/inputs/handoff/out.bin")
        self.assertEqual(git(consumer, "status", "--porcelain"), "")
        self.assertFalse(Path(result["path"]).stat().st_mode & 0o222)

    def test_concurrent_filings(self):
        processes = []
        for i in range(8):
            path = write(self.workspace, f"{i}.txt", f"bytes-{i % 3}")
            processes.append(subprocess.Popen([sys.executable, "-B", str(ROOT / "scripts/artifact_store.py"),
                 "put", "--store", str(self.store.root), "--program-id", "concurrent", "--artifact-id", str(i),
                 "--author", json.dumps(AUTHOR), str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE))
        refs = []
        for proc in processes:
            out, err = proc.communicate(timeout=30)
            self.assertEqual(proc.returncode, 0, err.decode())
            refs.append(json.loads(out))
        lines = self.store.records.read_text().splitlines()
        self.assertEqual(len(lines), 8)
        self.assertEqual(len([json.loads(line) for line in lines]), 8)
        self.assertEqual(len(list(self.store.objects.iterdir())), 3)
        self.assertEqual(self.store.verify_all(), [])
        for ref in refs:
            self.store.verify(ref)

    def test_resolve_append_order_and_null_labels(self):
        a = self.put(b"a")
        b = self.put(b"b")
        records = self.store.resolve("program", "artifact")
        self.assertEqual([r["sha256"] for r in records], [a["sha256"], b["sha256"]])
        self.assertIsNone(records[0]["labels"])

    def test_record_corruption_sweep(self):
        self.put()
        with self.store.records.open("a") as out:
            out.write("broken\n")
        self.assertEqual(self.store.verify_all()[0]["code"], "store_record_corrupt")
        self.code("store_record_corrupt", self.store.resolve, "program", "artifact")

    def test_cli_round_trip(self):
        ref = self.put()
        ref_file = write(self.root, "ref.json", json.dumps(ref))
        def cli(*args):
            cp = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/artifact_store.py"), *args], capture_output=True)
            self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
            return json.loads(cp.stdout)
        self.assertTrue(cli("verify", "--store", str(self.store.root), "--ref", str(ref_file))["ok"])
        self.assertEqual(cli("verify", "--store", str(self.store.root), "--all"), [])
        self.assertEqual(len(cli("resolve", "--store", str(self.store.root), "--program-id", "program", "--artifact-id", "artifact")), 1)
        dest = cli("materialize", "--store", str(self.store.root), "--ref", str(ref_file), "--workspace", str(self.workspace), "--dest", "cli-copy")
        self.assertTrue(cli("check-file", "--store", str(self.store.root), "--ref", str(ref_file), dest)["ok"])


class IntegrationTests(TempCase):
    def setUp(self):
        super().setUp()
        self.repo = self.root / "repo"
        init(self.repo)
        self.base = git(self.repo, "rev-parse", "main")
        self.counter = 0

    def branch(self, node, files, allowed=None, depends=(), interface=(), remove=()):
        git(self.repo, "checkout", "-b", node, self.base)
        for name in remove:
            git(self.repo, "rm", name)
        for name, data in files.items():
            write(self.repo, name, data)
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-m", node)
        git(self.repo, "checkout", "main")
        return dict(node_id=node, branch=node, allowed_paths=allowed or list(files) + list(remove),
                    depends_on=list(depends), interface_outputs=list(interface))

    def request(self, *branches, **kwargs):
        return dict(schema_version="research_swarm.integration_request.v1", program_id="program", node_id="integrate",
                    base_ref="main", shared_surfaces=kwargs.get("shared", []), ignore_paths=kwargs.get("ignore", []),
                    acceptance=kwargs.get("acceptance", ["python check.py"]), branches=list(branches))

    def assemble(self, request, admission=None, **kwargs):
        self.counter += 1
        return assemble(self.repo, request, admission or admit(self.repo, request),
                        worktree_dir=kwargs.pop("worktree_dir", self.root / f"candidate-{self.counter}"),
                        branch_name=f"candidate-{self.counter}", **kwargs)

    def failure(self, code, request, **kwargs):
        admission = admit(self.repo, request, **kwargs)
        self.assertFalse(admission["ok"])
        self.assertIn(code, [f["code"] for f in admission["failures"]])
        return admission

    def test_positive_per_mode(self):
        for mode in ("empirical", "modeling", "hybrid"):
            with self.subTest(mode=mode):
                fixture = FIXTURES / mode
                name = json.loads((fixture / "fixture.json").read_text())["files"][-1]
                data = (fixture / name).read_text()
                interface_path = f"{mode}/interface/{name}"
                interface = self.branch(f"{mode}-z-interface", {interface_path: data},
                                        interface=[dict(artifact_id=mode, path=interface_path, sha256=digest(data.encode()))])
                a = self.branch(f"{mode}-a", {f"{mode}/a.txt": "a"}, depends=[interface["node_id"]])
                b = self.branch(f"{mode}-b", {f"{mode}/b.txt": "b"}, depends=[interface["node_id"]])
                shared = self.branch(f"{mode}-shared", {"shared.txt": mode})
                request = self.request(b, shared, a, interface, shared=["shared.txt"])
                self.store.put(fixture / name, program_id=request["program_id"], artifact_id=mode, author=AUTHOR)
                admission = admit(self.repo, request, store=self.store)
                self.assertTrue(admission["ok"], admission)
                self.assertEqual(merge_order(request, admission), [interface["node_id"], a["node_id"], b["node_id"], shared["node_id"]])
                # A dirty main checkout is preserved, including untracked bytes.
                write(self.repo, "main-only.txt", "do not touch")
                (self.repo / "shared.txt").write_text("main dirty bytes")
                before = (git(self.repo, "rev-parse", "main"), git(self.repo, "rev-parse", "HEAD"), git(self.repo, "status", "--porcelain"))
                with mock.patch.dict(os.environ, {"M10_PRIVATE_SENTINEL": "secret"}):
                    record = self.assemble(request, admission)
                self.assertTrue(record["ok"], record)
                candidate = self.root / f"candidate-{self.counter}"
                self.assertEqual((candidate / interface_path).read_text(), data)
                self.assertEqual((candidate / f"{mode}/a.txt").read_text(), "a")
                self.assertEqual((candidate / f"{mode}/b.txt").read_text(), "b")
                self.assertEqual((candidate / "shared.txt").read_text(), mode)
                self.assertEqual((candidate / ".swarm/acceptance.cwd").read_text(), str(candidate))
                self.assertEqual([x["class"] for x in record["merged"]], ["interface", "disjoint", "disjoint", "shared_surface"])
                self.assertEqual(len(git(candidate, "rev-list", "--merges", f"{self.base}..HEAD").splitlines()), 4)
                self.assertEqual(record["commands"][0]["argv"][0], record["interpreter"]["path"])
                self.assertEqual((git(self.repo, "rev-parse", "main"), git(self.repo, "rev-parse", "HEAD"), git(self.repo, "status", "--porcelain")), before)
                self.assertEqual((self.repo / "shared.txt").read_text(), "main dirty bytes")
                (self.repo / "main-only.txt").unlink()
                (self.repo / "shared.txt").write_text("base\n")

    def test_scope_violation(self):
        self.failure("scope_violation", self.request(self.branch("bad", {"outside": "x"}, allowed=["inside/"])))

    def test_merge_revert_cannot_undo_earlier_node(self):
        j = self.branch("J", {"j/file": "J's change"}, allowed=["j/"])
        j_tip = git(self.repo, "rev-parse", "J")
        git(self.repo, "checkout", "-b", "K", self.base)
        git(self.repo, "merge", "--no-ff", "--no-edit", "J")
        git(self.repo, "revert", "--no-edit", j_tip)
        write(self.repo, "k/file", "K's change")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-m", "K's own output")
        git(self.repo, "checkout", "main")
        k = dict(node_id="K", branch="K", allowed_paths=["k/"], depends_on=["J"], interface_outputs=[])
        remaining = self.branch("L", {"l/file": "queued"}, depends=["K"])
        request = self.request(j, k, remaining)
        admission = admit(self.repo, request)
        self.assertEqual(admission["branches"][1]["changed_paths"], ["k/file"])
        # Exercise assembly's independent guard using the admission the old
        # implementation accepted for exactly this graph.
        admission["failures"] = []
        admission["ok"] = True
        before = (git(self.repo, "rev-parse", "main"), git(self.repo, "status", "--porcelain"))
        record = self.assemble(request, admission)
        self.assertFalse(record["ok"], record)
        self.assertEqual(record["failures"][0]["code"], "merge_outside_admitted_paths")
        self.assertEqual(record["failures"][0]["paths"], ["j/file"])
        self.assertEqual([b["node_id"] for b in record["merged"]], ["J"])
        self.assertEqual(record["queued"], ["K", "L"])
        candidate = self.root / "candidate-1"
        self.assertEqual((candidate / "j/file").read_text(), "J's change")
        self.assertFalse((candidate / "k/file").exists())
        self.assertEqual(git(candidate, "status", "--porcelain"), "")
        self.assertEqual(record["candidate_tip"], git(candidate, "rev-parse", "HEAD"))
        self.assertEqual(record["commands"], [])
        self.assertEqual(before, (git(self.repo, "rev-parse", "main"), git(self.repo, "status", "--porcelain")))

    def test_tips_share_history(self):
        j = self.branch("J", {"j/file": "same"})
        git(self.repo, "checkout", "-b", "K", "J")
        write(self.repo, "k/file", "same")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-m", "K")
        git(self.repo, "checkout", "main")
        k = dict(node_id="K", branch="K", allowed_paths=["j/", "k/"], depends_on=["J"], interface_outputs=[])
        admission = self.failure("tips_share_history", self.request(j, k, shared=["j/"]))
        failure = next(f for f in admission["failures"] if f["code"] == "tips_share_history")
        self.assertEqual(failure["node_ids"], ["J", "K"])

    def test_multiple_merge_bases(self):
        left = self.branch("left", {"left/file": "left"})
        right = self.branch("right", {"right/file": "right"})
        git(self.repo, "checkout", "main")
        git(self.repo, "merge", "--no-ff", "--no-edit", "left", "right")
        git(self.repo, "checkout", "-b", "cross", "right")
        git(self.repo, "merge", "--no-ff", "--no-edit", "left")
        write(self.repo, "cross/file", "cross")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-m", "cross output")
        git(self.repo, "checkout", "main")
        self.assertEqual(len(git(self.repo, "merge-base", "--all", "main", "cross").splitlines()), 2)
        cross = dict(left, node_id="cross", branch="cross", allowed_paths=["cross/"])
        admission = self.failure("multiple_merge_bases", self.request(cross))
        self.assertEqual(admission["failures"][0]["node_id"], "cross")

    def test_merge_content_matches_tip(self):
        text = "".join(f"line {i}\n" for i in range(20))
        write(self.repo, "combined.txt", text)
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-m", "common file")
        self.base = git(self.repo, "rev-parse", "main")
        a = self.branch("a", {"combined.txt": text.replace("line 0\n", "tip line\n")})
        write(self.repo, "combined.txt", text.replace("line 19\n", "base line\n"))
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-m", "base independently advanced")
        request = self.request(a)
        record = self.assemble(request)
        self.assertFalse(record["ok"], record)
        self.assertEqual(record["failures"][0]["code"], "merge_content_mismatch")
        self.assertEqual(record["failures"][0]["paths"], ["combined.txt"])
        self.assertEqual(record["merged"], [])
        self.assertEqual(record["queued"], ["a"])
        candidate = self.root / "candidate-1"
        self.assertEqual((candidate / "combined.txt").read_text(), text.replace("line 19\n", "base line\n"))
        self.assertEqual(git(candidate, "status", "--porcelain"), "")

    def test_shared_surface_content_can_combine(self):
        text = "".join(f"line {i}\n" for i in range(20))
        write(self.repo, "shared.txt", text)
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-m", "common shared file")
        self.base = git(self.repo, "rev-parse", "main")
        a = self.branch("a", {"shared.txt": text.replace("line 0\n", "first\n")})
        b = self.branch("b", {"shared.txt": text.replace("line 19\n", "second\n")})
        record = self.assemble(self.request(a, b, shared=["shared.txt"]))
        self.assertTrue(record["ok"], record)
        self.assertEqual((self.root / "candidate-1/shared.txt").read_text(),
                         text.replace("line 0\n", "first\n").replace("line 19\n", "second\n"))

    def test_empty_normalized_prefixes(self):
        branch = self.branch("a", {"a/file": "a"})
        schema = json.loads((ROOT / "contracts/schemas/integration_request_v1.json").read_text())
        for field in ("allowed_paths", "ignore_paths", "shared_surfaces"):
            definition = (schema["properties"]["branches"]["items"]["properties"] if field == "allowed_paths"
                          else schema["properties"])
            for value in ("", " ", "./", " ././ ", ".\\"):
                with self.subTest(field=field, value=value):
                    req = self.request(dict(branch))
                    (req["branches"][0] if field == "allowed_paths" else req)[field] = [value]
                    self.code("invalid_request", admit, self.repo, req)
                    self.assertIsNone(re.search(definition[field]["items"].get("pattern", ""), value))

    def test_rename_out_of_scope(self):
        b = self.branch("rename", {"e/old.txt": "old\n"}, allowed=["e/"], remove=["d/old.txt"])
        self.failure("scope_violation", self.request(b))
        self.assertEqual(changed_paths(self.repo, "main", "rename"), ["d/old.txt", "e/old.txt"])

    def test_path_collision(self):
        self.failure("scope_collision", self.request(self.branch("a", {"same": "a"}), self.branch("b", {"same": "b"})))

    def test_file_directory_collision(self):
        self.failure("scope_collision", self.request(self.branch("a", {"nested": "a"}), self.branch("b", {"nested/file": "b"})))

    def test_interface_hash_mismatch(self):
        b = self.branch("a", {"interface": "actual"}, interface=[dict(artifact_id="a", path="interface", sha256="0" * 64)])
        self.failure("interface_hash_mismatch", self.request(b))

    def test_interface_not_published(self):
        b = self.branch("a", {"interface": "actual"}, interface=[dict(artifact_id="a", path="interface", sha256=digest(b"actual"))])
        self.failure("interface_not_published", self.request(b), store=self.store)

    def test_interface_requires_matching_filing(self):
        b = self.branch("a", {"interface": "actual"}, interface=[dict(artifact_id="a", path="interface", sha256=digest(b"actual"))])
        req = self.request(b)
        source = write(self.workspace, "interface", "actual")
        for program_id, artifact_id in (("program", "other"), ("other", "a")):
            self.store.put(source, program_id=program_id, artifact_id=artifact_id, author=AUTHOR)
            self.failure("interface_not_published", req, store=self.store)
        self.store.put(source, program_id="program", artifact_id="a", author=AUTHOR)
        self.assertTrue(admit(self.repo, req, store=self.store)["ok"])

    def test_interpreter_symlink_is_executed(self):
        executable = self.root / "venv/bin/python"
        venv.EnvBuilder(with_pip=False, symlinks=True).create(executable.parent.parent)
        self.assertTrue(executable.is_symlink())
        write(self.root / "venv", f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/fixture_env.py",
              "VALUE = 'virtual environment only'\n")
        b = self.branch("a", {"interpreter.py": "import sys, fixture_env\n"
                                              "assert fixture_env.VALUE == 'virtual environment only'\n"
                                              "print(sys.executable)\n"})
        req = self.request(b, acceptance=["python interpreter.py"])
        record = self.assemble(req, interpreter=executable)
        self.assertTrue(record["ok"], record)
        self.assertEqual(record["commands"][0]["argv"][0], str(executable))
        self.assertEqual(record["commands"][0]["output"].strip(), str(executable))
        self.assertEqual(record["interpreter"]["path"], str(executable))
        self.assertEqual(record["interpreter"]["resolved_target"], str(executable.resolve()))

    def test_candidate_moved_during_acceptance(self):
        for mode in ("commit", "tracked", "untracked", "staged"):
            with self.subTest(mode=mode):
                script = ("import pathlib, subprocess\n"
                          "before = subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip()\n"
                          "pathlib.Path('.swarm').mkdir(exist_ok=True)\n"
                          "pathlib.Path('.swarm/before').write_text(before)\n")
                if mode == "commit":
                    script += "subprocess.run(['git', 'commit', '--allow-empty', '-m', 'moved'], check=True)\n"
                elif mode == "tracked":
                    script += "pathlib.Path('shared.txt').write_text('changed')\n"
                else:
                    script += "pathlib.Path('untracked').write_text('unexpected')\n"
                    if mode == "staged":
                        script += "subprocess.run(['git', 'add', 'untracked'], check=True)\n"
                b = self.branch(f"a-{mode}", {"mutate.py": script})
                record = self.assemble(self.request(b, acceptance=["python mutate.py"]))
                self.assertFalse(record["ok"], record)
                self.assertEqual(record["failures"][0]["code"], "candidate_moved_during_acceptance")
                candidate = self.root / f"candidate-{self.counter}"
                self.assertEqual(record["candidate_tip"], (candidate / ".swarm/before").read_text())
                if mode == "commit":
                    self.assertNotEqual(record["candidate_tip"], git(candidate, "rev-parse", "HEAD"))

    def test_acceptance_failed(self):
        r = self.assemble(self.request(self.branch("a", {"a": "a"}), acceptance=["python3 fail.py"]))
        self.assertFalse(r["ok"])
        self.assertEqual(r["commands"][0]["returncode"], 7)
        self.assertIn("failure-marker", r["commands"][0]["output"])
        self.assertEqual(r["failures"][0]["code"], "acceptance_failed")

    def test_gate_command_rejected(self):
        r = self.assemble(self.request(self.branch("a", {"a": "a"}), acceptance=["python3.11 check.py"]))
        self.assertFalse(r["ok"])
        self.assertEqual(r["failures"][0]["code"], "acceptance_command_rejected")
        self.assertIsNone(r["commands"][0]["returncode"])

    def test_worktree_inside_checkout(self):
        req = self.request(self.branch("a", {"a": "a"}))
        self.code("worktree_inside_checkout", self.assemble, req, worktree_dir=self.repo / "candidate")
        self.assertFalse((self.repo / "candidate").exists())

    def test_failed_admission(self):
        req = self.request(self.branch("a", {"a": "a"}, allowed=["b"]))
        self.code("admission_failed", self.assemble, req, admit(self.repo, req))

    def test_base_moved(self):
        req = self.request(self.branch("a", {"a": "a"}))
        admission = admit(self.repo, req)
        write(self.repo, "base-new", "new")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-m", "base moved")
        self.code("base_moved", self.assemble, req, admission)

    def test_deleted_base_is_base_moved(self):
        req = self.request(self.branch("a", {"a": "a"}))
        git(self.repo, "branch", "base-snapshot", "main")
        req["base_ref"] = "base-snapshot"
        admission = admit(self.repo, req)
        git(self.repo, "branch", "-D", "base-snapshot")
        self.code("base_moved", self.assemble, req, admission)
        self.assertFalse((self.root / "candidate-1").exists())

    def test_shared_surface_conflict(self):
        a = self.branch("a", {"shared.txt": "first\n"})
        b = self.branch("b", {"shared.txt": "second\n"})
        c = self.branch("c", {"shared.txt": "third\n"})
        req = self.request(c, b, a, shared=["shared.txt"])
        admission = admit(self.repo, req)
        self.assertTrue(admission["ok"])
        r = self.assemble(req, admission)
        self.assertFalse(r["ok"])
        self.assertEqual(r["failures"][0]["code"], "shared_surface_conflict")
        self.assertEqual(r["queued"], ["b", "c"])
        candidate = self.root / "candidate-1"
        self.assertEqual((candidate / "shared.txt").read_text(), "first\n")
        self.assertEqual(git(candidate, "status", "--porcelain"), "")
        self.assertFalse((Path(git(candidate, "rev-parse", "--absolute-git-dir")) / "MERGE_HEAD").exists())
        self.assertEqual(r["commands"], [])

    def test_directory_rename_does_not_relocate_addition(self):
        a = self.branch("a", {"e/old.txt": "old\n", "e/other.txt": "other\n"}, remove=["d/old.txt", "d/other.txt"])
        b = self.branch("b", {"d/new.txt": "author path"}, allowed=["d/new.txt"])
        req = self.request(a, b)
        admission = admit(self.repo, req)
        self.assertTrue(admission["ok"], admission)
        r = self.assemble(req, admission)
        self.assertTrue(r["ok"], r)
        candidate = self.root / "candidate-1"
        self.assertEqual((candidate / "d/new.txt").read_text(), "author path")
        self.assertFalse((candidate / "e/new.txt").exists())

    def test_ignore_only_listed_prefixes(self):
        branch = self.branch("a", {"scope/a": "a", "run/ok/record": "record", "run/other/record": "no"}, allowed=["scope/"])
        req = self.request(branch, ignore=["run/ok/"])
        a = self.failure("scope_violation", req)
        self.assertEqual([f["path"] for f in a["failures"]], ["run/other/record"])
        req["ignore_paths"].append("run/other/")
        self.assertTrue(admit(self.repo, req)["ok"])

    def test_ignored_paths_still_collide(self):
        a = self.branch("a", {"run/record": "a"}, allowed=["a"])
        b = self.branch("b", {"run/record": "b"}, allowed=["b"])
        self.failure("scope_collision", self.request(a, b, ignore=["run/"]))

    def test_path_scope_table(self):
        for path, allowed, expected in [
            ("src/a", ["src/a"], True), ("src/ab.py", ["src/a"], True),
            ("src/ab.py", ["src/a/"], False), ("src/a", ["src/a/"], True),
            ("src/a/x", ["src/a/"], True), ("src/b", ["src/a"], False),
            ("other", ["src/"], False), ("src/a", [], False),
            (" ./src/a ", ["src/"], True), ("src\\a", ["./src/"], True)]:
            with self.subTest(path=path, allowed=allowed):
                self.assertEqual(path_in_scope(path, allowed), expected)

    def test_dependency_cycle(self):
        a = self.branch("a", {"a": "a"}, depends=["b"])
        b = self.branch("b", {"b": "b"}, depends=["a"])
        self.failure("dependency_cycle", self.request(a, b))

    def test_shared_surface_dependency(self):
        a = self.branch("a", {"shared.txt": "shared"})
        b = self.branch("b", {"b": "b"}, depends=["a"])
        self.failure("shared_surface_dependency", self.request(a, b, shared=["shared.txt"]))

    def test_free_interface_precedes_free_disjoint(self):
        a = self.branch("a", {"a": "a"})
        z = self.branch("z", {"z": "z"})
        zz = self.branch("zz", {"zz": "zz"}, depends=["z"])
        req = self.request(a, z, zz)
        self.assertEqual(merge_order(req, admit(self.repo, req)), ["z", "a", "zz"])

    def test_unexpected_conflict(self):
        b = self.branch("a", {"shared.txt": "branch bytes"})
        write(self.repo, "shared.txt", "new base bytes")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-m", "base changed before admission")
        req = self.request(b)
        admission = admit(self.repo, req)
        self.assertTrue(admission["ok"])
        r = self.assemble(req, admission)
        self.assertFalse(r["ok"])
        self.assertEqual(r["failures"][0]["code"], "unexpected_conflict")
        self.assertIn("impossible", r["failures"][0]["detail"])
        self.assertEqual(r["queued"], ["a"])
        candidate = self.root / "candidate-1"
        self.assertEqual((candidate / "shared.txt").read_text(), "new base bytes")
        self.assertEqual(git(candidate, "status", "--porcelain"), "")

    def test_already_integrated_tip_cannot_claim_merge_commit(self):
        git(self.repo, "branch", "empty", self.base)
        b = dict(node_id="empty", branch="empty", allowed_paths=["unused"], depends_on=[], interface_outputs=[])
        r = self.assemble(self.request(b))
        self.assertFalse(r["ok"])
        self.assertEqual(r["failures"][0]["code"], "merge_failed")
        self.assertEqual(r["merged"], [])
        self.assertEqual(r["queued"], ["empty"])

    def test_moved_branch_uses_admitted_tip(self):
        b = self.branch("a", {"a": "admitted"})
        req = self.request(b)
        admission = admit(self.repo, req)
        git(self.repo, "checkout", "a")
        write(self.repo, "outside", "not admitted")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-m", "later")
        git(self.repo, "checkout", "main")
        r = self.assemble(req, admission)
        self.assertTrue(r["ok"])
        self.assertFalse((self.root / "candidate-1/outside").exists())

    def test_admission_request_mismatch(self):
        req = self.request(self.branch("a", {"a": "a"}))
        admission = admit(self.repo, req)
        req["acceptance"] = ["python fail.py"]
        self.code("admission_request_mismatch", self.assemble, req, admission)

    def test_timeout_kills_process_group(self):
        child = "import pathlib,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); p=pathlib.Path('.swarm/heartbeat'); exec('while True:\\n p.write_text(str(time.monotonic_ns()))\\n time.sleep(0.02)')"
        script = ("import pathlib, signal, subprocess, sys, time\n"
                  "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                  "pathlib.Path('.swarm').mkdir(exist_ok=True)\n"
                  f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
                  "time.sleep(30)\n")
        b = self.branch("a", {"timeout.py": script})
        r = self.assemble(self.request(b, acceptance=["python timeout.py"]), timeout_seconds=0.5)
        self.assertFalse(r["ok"])
        self.assertEqual(r["failures"][0]["code"], "acceptance_timeout")
        heartbeat = self.root / "candidate-1/.swarm/heartbeat"
        before = heartbeat.read_text()
        time.sleep(0.15)
        self.assertEqual(heartbeat.read_text(), before)

    def test_acceptance_spawn_contract(self):
        req = self.request(self.branch("a", {"a": "a"}))
        real_popen = subprocess.Popen
        with mock.patch("program_integration.subprocess.Popen", wraps=real_popen) as calls:
            r = self.assemble(req)
        self.assertTrue(r["ok"], r)
        spawned = [c for c in calls.call_args_list if c.kwargs.get("start_new_session")]
        self.assertEqual(len(spawned), 1)
        options = spawned[0].kwargs
        self.assertLessEqual(set(options["env"]), {"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR"})
        self.assertEqual(options["stdin"], subprocess.DEVNULL)
        self.assertFalse(options.get("shell", False))

    def test_make_acceptance(self):
        b = self.branch("a", {"Makefile": "check:\n\t@pwd\n"})
        r = self.assemble(self.request(b, acceptance=["make check"]))
        self.assertTrue(r["ok"], r)
        self.assertIn(str(self.root / "candidate-1"), r["commands"][0]["output"])

    def test_clipped_command_output(self):
        b = self.branch("a", {"verbose.py": "print('x' * 20000)\n"})
        r = self.assemble(self.request(b, acceptance=["python verbose.py"]))
        self.assertTrue(r["ok"])
        self.assertEqual(len(r["commands"][0]["output"]), 16000)

    def test_cli_admit_and_assemble(self):
        req = self.request(self.branch("a", {"a": "a"}))
        reqfile = write(self.root, "request.json", json.dumps(req))
        prefix = [sys.executable, "-B", str(ROOT / "scripts/program_integration.py")]
        cp = subprocess.run(prefix + ["admit", "--repo", str(self.repo), "--request", str(reqfile)], capture_output=True)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        admfile = write(self.root, "admission.json", cp.stdout.decode())
        out = self.root / "record.json"
        cp = subprocess.run(prefix + ["assemble", "--repo", str(self.repo), "--request", str(reqfile),
             "--admission", str(admfile), "--worktree-dir", str(self.root / "cli-candidate"),
             "--branch", "cli-candidate", "--out", str(out)], capture_output=True)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertTrue(json.loads(out.read_text())["ok"])


if __name__ == "__main__":
    unittest.main()
