"""Local content-addressed file artifacts. Python 3.11+, POSIX, stdlib only."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import tempfile

REF_VERSION = "research_swarm.artifact_ref.v1"
RECORD_VERSION = "research_swarm.artifact_record.v1"


class ArtifactStoreError(ValueError):
    def __init__(self, code, detail=""):
        self.code = code
        super().__init__(f"{code}: {detail}")


def _ref(ref):
    if (not isinstance(ref, dict)
            or set(ref) != {"schema_version", "artifact_id", "sha256", "size_bytes"}
            or ref["schema_version"] != REF_VERSION
            or not isinstance(ref["artifact_id"], str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", ref["artifact_id"])
            or not isinstance(ref["sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", ref["sha256"])
            or type(ref["size_bytes"]) is not int or ref["size_bytes"] < 0):
        raise ArtifactStoreError("invalid_reference", repr(ref))
    return ref


def _metadata(author, inputs, labels, source_path):
    keys = {"node_id", "session_id", "role", "family", "backend",
            "resolved_model", "resolved_effort"}
    if (not isinstance(author, dict) or set(author) != keys
            or any(not isinstance(author[k], str) or not author[k]
                   for k in keys - {"resolved_model", "resolved_effort"})
            or any(author[k] is not None and not isinstance(author[k], str)
                   for k in ("resolved_model", "resolved_effort"))):
        raise ArtifactStoreError("invalid_metadata", "author")
    for item in inputs:
        if not isinstance(item, dict) or "edge" not in item:
            raise ArtifactStoreError("invalid_metadata", "input edge")
        _ref({k: v for k, v in item.items() if k != "edge"})
        if item["edge"] not in ("evidentiary", "context"):
            raise ArtifactStoreError("invalid_metadata", "input edge")
    if labels is not None and (
            not isinstance(labels, dict)
            or set(labels) != {"data_origin", "execution", "evidential_status"}
            or any(not isinstance(v, str) for v in labels.values())):
        raise ArtifactStoreError("invalid_metadata", "labels")
    p = PurePosixPath(source_path)
    if not source_path or p.is_absolute() or ".." in p.parts or str(p) == ".":
        raise ArtifactStoreError("invalid_metadata", f"source_path={source_path}")


def _open_file(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError as exc:
        raise ArtifactStoreError("file_missing", str(path)) from exc
    except OSError as exc:
        if Path(path).is_symlink():
            raise ArtifactStoreError("symlink_refused", str(path)) from exc
        raise
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ArtifactStoreError("not_regular_file", str(path))
    return os.fdopen(fd, "rb")


def _digest(path):
    h, size = hashlib.sha256(), 0
    with _open_file(path) as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _git_top(path):
    path = Path(path).resolve()
    while not path.exists():
        path = path.parent
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    while True:
        cp = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel"],
                            capture_output=True, text=True, env=env)
        if cp.returncode == 0:
            return Path(cp.stdout.strip()).resolve()
        if path == path.parent:
            return None
        path = path.parent


def _inside(path, workspace, artifact_id=""):
    workspace = Path(workspace).resolve()
    path = Path(path)
    dest = (path if path.is_absolute() else workspace / path).resolve()
    if not dest.is_relative_to(workspace) or dest == workspace:
        raise ArtifactStoreError("path_outside_workspace", f"{artifact_id}: {path}")
    return dest


class ArtifactStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        top = _git_top(self.root)
        if top is not None:
            raise ArtifactStoreError("store_inside_worktree", str(top))
        self.objects = self.root / "objects" / "sha256"
        self.records = self.root / "records.jsonl"

    def _require_store(self):
        if not self.objects.is_dir():
            raise ArtifactStoreError("store_not_found", str(self.root))

    @contextmanager
    def _lock(self, exclusive=False):
        with (self.root / "records.lock").open("a+b" if exclusive else "rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def put(self, path, *, program_id, artifact_id, author, inputs=(), labels=None,
            declared_sha256=None, source_path=None):
        path = Path(path)
        if source_path is None:
            top = _git_top(path.parent)
            try:
                source_path = (path.parent.resolve() / path.name).relative_to(top).as_posix() if top else path.name
            except ValueError as exc:
                raise ArtifactStoreError("source_path_outside_worktree", str(path)) from exc
        inputs = list(inputs)
        _metadata(author, inputs, labels, source_path)
        if not isinstance(program_id, str) or not program_id:
            raise ArtifactStoreError("invalid_metadata", "program_id")
        self.objects.mkdir(parents=True, exist_ok=True)
        (self.root / "tmp").mkdir(exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.root / "tmp")
        tmp = Path(tmp)
        try:
            h, size = hashlib.sha256(), 0
            with os.fdopen(fd, "wb") as output, _open_file(path) as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    output.write(chunk)
                    h.update(chunk)
                    size += len(chunk)
                output.flush()
                os.fsync(output.fileno())
            digest = h.hexdigest()
            ref = _ref(dict(schema_version=REF_VERSION, artifact_id=artifact_id,
                            sha256=digest, size_bytes=size))
            if declared_sha256 is not None and declared_sha256 != digest:
                raise ArtifactStoreError("declared_hash_mismatch", str(path))
            record = dict(ref, schema_version=RECORD_VERSION, program_id=program_id,
                          kind="file", source_path=source_path, author=author,
                          inputs=inputs, labels=labels)
            with self._lock(exclusive=True):
                target = self.objects / digest
                if target.exists() or target.is_symlink():
                    self.verify(ref)
                    target.chmod(0o444)
                else:
                    tmp.chmod(0o444)
                    os.replace(tmp, target)
                record["created_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
                with self.records.open("a", encoding="utf-8") as records:
                    records.write(json.dumps(record, sort_keys=True) + "\n")
                    records.flush()
                    os.fsync(records.fileno())
            return ref
        finally:
            tmp.unlink(missing_ok=True)

    def verify(self, ref):
        self._require_store()
        _ref(ref)
        path = self.objects / ref["sha256"]
        try:
            digest, size = _digest(path)
        except ArtifactStoreError as exc:
            code = "store_object_missing" if exc.code == "file_missing" else "store_object_corrupt"
            raise ArtifactStoreError(code, str(path)) from exc
        if digest != ref["sha256"]:
            raise ArtifactStoreError("store_object_corrupt", str(path))
        if size != ref["size_bytes"]:
            raise ArtifactStoreError("size_mismatch", str(path))
        return path

    def _records(self):
        self._require_store()
        if not self.records.exists():
            return []
        with self._lock():
            try:
                return [json.loads(line) for line in self.records.read_text().splitlines()]
            except (ValueError, UnicodeError) as exc:
                raise ArtifactStoreError("store_record_corrupt", str(self.records)) from exc

    def verify_all(self):
        """Return failures (empty means healthy); inspect each line independently."""
        self._require_store()
        failures = []
        for path in sorted(self.objects.iterdir()):
            try:
                digest, _ = _digest(path)
                if digest != path.name:
                    raise ArtifactStoreError("store_object_corrupt", str(path))
            except (ArtifactStoreError, OSError) as exc:
                failures.append(dict(code="store_object_corrupt", path=str(path), detail=str(exc)))
        lines = []
        if self.records.exists():
            with self._lock():
                lines = self.records.read_text().splitlines()
        for number, line in enumerate(lines, 1):
            try:
                record = json.loads(line)
                ref = {k: record[k] for k in ("artifact_id", "sha256", "size_bytes")}
                ref["schema_version"] = REF_VERSION
                _metadata(record["author"], record["inputs"], record["labels"], record["source_path"])
                if (record["schema_version"] != RECORD_VERSION or record["kind"] != "file"
                        or not record["program_id"] or not record["created_at_utc"]):
                    raise ValueError("record header")
                self.verify(ref)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                failures.append(dict(code=getattr(exc, "code", "store_record_corrupt"),
                                     record_line=number, detail=str(exc)))
        return failures

    def materialize(self, ref, dest, *, workspace):
        target = _inside(dest, workspace, ref.get("artifact_id", ""))
        source = self.verify(ref)
        if target.exists():
            try:
                self.check_file(ref, target)
            except ArtifactStoreError as exc:
                raise ArtifactStoreError("destination_content_mismatch", str(target)) from exc
            target.chmod(0o444)
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=target.parent)
        tmp = Path(tmp)
        try:
            with os.fdopen(fd, "wb") as output, _open_file(source) as stream:
                shutil.copyfileobj(stream, output)
                output.flush()
                os.fsync(output.fileno())
            self.check_file(ref, tmp)
            tmp.chmod(0o444)
            # Exclusive publication cannot overwrite a concurrently created file.
            try:
                os.link(tmp, target)
            except FileExistsError:
                try:
                    self.check_file(ref, target)
                except ArtifactStoreError as exc:
                    raise ArtifactStoreError("destination_content_mismatch", str(target)) from exc
        finally:
            tmp.unlink(missing_ok=True)
        self.check_file(ref, target)
        target.chmod(0o444)
        return target

    def check_file(self, ref, path):
        self._require_store()
        _ref(ref)
        digest, size = _digest(path)
        if size != ref["size_bytes"]:
            raise ArtifactStoreError("size_mismatch", str(path))
        if digest != ref["sha256"]:
            raise ArtifactStoreError("file_hash_mismatch", str(path))

    def resolve(self, program_id, artifact_id):
        return [r for r in self._records()
                if r["program_id"] == program_id and r["artifact_id"] == artifact_id]

    def record_for(self, ref):
        _ref(ref)
        return [r for r in self._records() if all(r[k] == ref[k]
                for k in ("artifact_id", "sha256", "size_bytes"))]


def collect_outputs(store, workspace, outputs, *, program_id, author, inputs, labels=None):
    refs = []
    inputs = list(inputs)
    for output in outputs:
        artifact_id = output["artifact_id"]
        original = Path(workspace) / output["path"]
        if original.is_symlink():
            raise ArtifactStoreError("symlink_refused", artifact_id)
        path = _inside(output["path"], workspace, artifact_id)
        if not path.is_file():
            raise ArtifactStoreError("output_missing", artifact_id)
        refs.append(store.put(path, program_id=program_id, artifact_id=artifact_id,
                              author=author, inputs=inputs, labels=labels,
                              source_path=path.relative_to(Path(workspace).resolve()).as_posix()))
    return refs


def prepare_inputs(store, workspace, inputs):
    prepared = []
    for item in inputs:
        ref = item["ref"]
        store.verify(ref)
        dest = item.get("materialize_as")
        if dest is None:
            records = store.record_for(ref)
            if not records:
                raise ArtifactStoreError("store_record_missing", ref["artifact_id"])
            dest = Path(".swarm/inputs") / ref["artifact_id"] / PurePosixPath(records[0]["source_path"]).name
            input_root = Path(workspace).resolve() / ".swarm/inputs"
            default_target = (Path(workspace) / dest).resolve()
            if default_target == input_root or not default_target.is_relative_to(input_root):
                raise ArtifactStoreError("input_path_outside_inputs", f"{ref['artifact_id']}: {default_target}")
        target = _inside(dest, workspace, ref["artifact_id"])
        top = _git_top(workspace)
        if top is not None:
            relative = target.relative_to(top).as_posix()
            cp = subprocess.run(["git", "-C", str(top), "check-ignore", "-q", "--", relative],
                                capture_output=True)
            if cp.returncode != 0:
                raise ArtifactStoreError("input_path_not_ignored", f"{ref['artifact_id']}: {target}")
        path = store.materialize(ref, target, workspace=workspace)
        prepared.append(dict(artifact_id=ref["artifact_id"], sha256=ref["sha256"], path=str(path)))
    return prepared


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("put", "verify", "materialize", "check-file", "resolve"):
        p = commands.add_parser(name)
        p.add_argument("--store", required=True)
        if name == "put":
            p.add_argument("path")
            for key in ("program-id", "artifact-id", "author"):
                p.add_argument("--" + key, required=True)
            p.add_argument("--inputs", default="[]", help="JSON array")
            p.add_argument("--labels", default="null", help="JSON object or null")
            p.add_argument("--declared-sha256")
            p.add_argument("--source-path")
        elif name == "resolve":
            p.add_argument("--program-id", required=True)
            p.add_argument("--artifact-id", required=True)
        else:
            p.add_argument("--ref", help="reference JSON file", required=name != "verify")
            if name == "verify":
                p.add_argument("--all", action="store_true")
            elif name == "materialize":
                p.add_argument("--dest", required=True)
                p.add_argument("--workspace", required=True)
            else:
                p.add_argument("path")
    args = parser.parse_args(argv)
    try:
        store = ArtifactStore(args.store)
        if args.command == "put":
            result = store.put(args.path, program_id=args.program_id, artifact_id=args.artifact_id,
                               author=json.loads(args.author), inputs=json.loads(args.inputs),
                               labels=json.loads(args.labels), declared_sha256=args.declared_sha256,
                               source_path=args.source_path)
        elif args.command == "resolve":
            result = store.resolve(args.program_id, args.artifact_id)
        elif args.command == "verify" and args.all:
            result = store.verify_all()
            print(json.dumps(result, indent=2))
            return int(bool(result))
        else:
            if not args.ref:
                parser.error("verify requires --ref or --all")
            ref = json.loads(Path(args.ref).read_text())
            if args.command == "materialize":
                result = str(store.materialize(ref, args.dest, workspace=args.workspace))
            elif args.command == "check-file":
                store.check_file(ref, args.path)
                result = {"ok": True}
            else:
                store.verify(ref)
                result = {"ok": True}
        print(json.dumps(result, indent=2))
        return 0
    except (ArtifactStoreError, OSError, ValueError) as exc:
        print(json.dumps(dict(ok=False, code=getattr(exc, "code", "io_error"), detail=str(exc))))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
