"""Admit real branch diffs and assemble an isolated candidate; POSIX, stdlib only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import signal
import subprocess
import sys

if __package__:
    from .swarm_taskfile import gate_command_violation
else:
    from swarm_taskfile import gate_command_violation

REQUEST_VERSION = "research_swarm.integration_request.v1"
RECORD_VERSION = "research_swarm.integration_record.v1"
OUTPUT_LIMIT = 16000


class IntegrationError(ValueError):
    def __init__(self, code, detail=""):
        self.code = code
        super().__init__(f"{code}: {detail}")


def _git(repo, *args, check=True):
    # Do not inherit a caller's GIT_DIR, index, or worktree redirection.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    cp = subprocess.run(["git", "--literal-pathspecs", "-C", str(repo),
                         "-c", "core.hooksPath=/dev/null", *args],
                        stdin=subprocess.DEVNULL, capture_output=True, env=env)
    if check and cp.returncode:
        raise IntegrationError("git_error", cp.stderr.decode(errors="replace").strip())
    return cp


def _commit(repo, ref):
    return _git(repo, "rev-parse", "--verify", "--end-of-options",
                ref + "^{commit}").stdout.decode().strip()


def _normalize_prefix(value):
    value = value.strip().replace("\\", "/")
    while value.startswith("./"):
        value = value[2:]
    return value


def path_in_scope(path, allowed_paths):
    path = _normalize_prefix(path)
    return any(path == _normalize_prefix(prefix).rstrip("/") or path.startswith(_normalize_prefix(prefix))
               for prefix in allowed_paths)


def _diff_paths(repo, before, after):
    raw = _git(repo, "diff", "--no-renames", "--name-only", "-z", before, after, "--").stdout
    return sorted(os.fsdecode(p) for p in raw.split(b"\0") if p)


def changed_paths(repo, base_ref, branch):
    base, tip = _commit(repo, base_ref), _commit(repo, branch)
    ancestors = _git(repo, "merge-base", "--all", base, tip).stdout.decode().splitlines()
    if len(ancestors) != 1:
        raise IntegrationError("multiple_merge_bases", f"{base} {tip}")
    return _diff_paths(repo, ancestors[0], tip)


def _fingerprint(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _validate(request):
    def require(condition):
        if not condition:
            raise ValueError("request field")
    try:
        keys = {"schema_version", "program_id", "node_id", "base_ref", "shared_surfaces",
                "ignore_paths", "acceptance", "branches"}
        require(set(request) == keys and request["schema_version"] == REQUEST_VERSION)
        require(all(isinstance(request[k], str) and request[k] for k in ("program_id", "node_id", "base_ref")))
        for key in ("shared_surfaces", "ignore_paths", "acceptance"):
            require(isinstance(request[key], list) and all(isinstance(s, str) for s in request[key]))
        for key in ("shared_surfaces", "ignore_paths"):
            require(all(_normalize_prefix(s) for s in request[key]))
        require(isinstance(request["branches"], list) and request["branches"])
        ids = set()
        for branch in request["branches"]:
            require(set(branch) == {"node_id", "branch", "allowed_paths", "depends_on", "interface_outputs"})
            require(all(isinstance(branch[k], str) and branch[k] for k in ("node_id", "branch")))
            require(branch["node_id"] not in ids)
            ids.add(branch["node_id"])
            for key in ("allowed_paths", "depends_on"):
                require(isinstance(branch[key], list) and all(isinstance(s, str) and s for s in branch[key]))
            require(all(_normalize_prefix(s) for s in branch["allowed_paths"]))
            require(isinstance(branch["interface_outputs"], list))
            for output in branch["interface_outputs"]:
                require(set(output) == {"artifact_id", "path", "sha256"})
                require(all(isinstance(v, str) and v for v in output.values()))
                require(len(output["sha256"]) == 64 and all(c in "0123456789abcdef" for c in output["sha256"]))
                p = PurePosixPath(output["path"])
                require(not p.is_absolute() and ".." not in p.parts)
        for branch in request["branches"]:
            require(set(branch["depends_on"]) <= ids and branch["node_id"] not in branch["depends_on"])
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise IntegrationError("invalid_request", "request fields, references or paths") from exc


def admit(repo, request, *, store=None):
    _validate(request)
    base = _commit(repo, request["base_ref"])
    depended = {node for branch in request["branches"] for node in branch["depends_on"]}
    admission = dict(program_id=request["program_id"], node_id=request["node_id"],
                     request_sha256=_fingerprint(request), base_commit=base, branches=[], failures=[], ok=False)
    failures = admission["failures"]
    for branch in request["branches"]:
        node = branch["node_id"]
        tip = _commit(repo, branch["branch"])
        try:
            paths = changed_paths(repo, base, tip)
        except IntegrationError as exc:
            if exc.code != "multiple_merge_bases":
                raise
            failures.append(dict(code=exc.code, node_id=node, detail=str(exc)))
            paths = []
        category = ("shared_surface" if any(path_in_scope(p, request["shared_surfaces"]) for p in paths)
                    else "interface" if node in depended else "disjoint")
        admission["branches"].append(dict(node_id=node, branch=branch["branch"], tip=tip,
                                           changed_paths=paths, **{"class": category}))
        for path in paths:
            if not path_in_scope(path, branch["allowed_paths"] + request["ignore_paths"]):
                failures.append(dict(code="scope_violation", node_id=node, path=path))
        for output in branch["interface_outputs"]:
            path = output["path"]
            entry = _git(repo, "ls-tree", "-z", tip, "--", path).stdout
            blob = _git(repo, "show", f"{tip}:{path}", check=False)
            if (not entry.startswith((b"100644 blob ", b"100755 blob ")) or blob.returncode
                    or hashlib.sha256(blob.stdout).hexdigest() != output["sha256"]):
                failures.append(dict(code="interface_hash_mismatch", node_id=node, path=path))
                continue
            if store is not None:
                ref = dict(schema_version="research_swarm.artifact_ref.v1",
                           artifact_id=output["artifact_id"], sha256=output["sha256"], size_bytes=len(blob.stdout))
                try:
                    store.verify(ref)
                    if not any(r["program_id"] == request["program_id"] for r in store.record_for(ref)):
                        raise ValueError("no filing for this reference and program")
                except (ValueError, OSError) as exc:
                    failures.append(dict(code="interface_not_published", node_id=node,
                                         path=path, detail=str(exc)))
    branches = admission["branches"]
    for i, left in enumerate(branches):
        for right in branches[i + 1:]:
            ancestors = _git(repo, "merge-base", "--all", left["tip"], right["tip"]).stdout.decode().splitlines()
            if any(_git(repo, "merge-base", "--is-ancestor", ancestor, base, check=False).returncode
                   for ancestor in ancestors):
                failures.append(dict(code="tips_share_history", node_ids=[left["node_id"], right["node_id"]]))
            for a in left["changed_paths"]:
                for b in right["changed_paths"]:
                    if (a == b or a.startswith(b + "/") or b.startswith(a + "/")) and not (
                            path_in_scope(a, request["shared_surfaces"])
                            and path_in_scope(b, request["shared_surfaces"])):
                        failures.append(dict(code="scope_collision", node_ids=[left["node_id"], right["node_id"]],
                                             paths=[a, b]))
    try:
        merge_order(request, admission)
    except IntegrationError as exc:
        failures.append(dict(code=exc.code, detail=str(exc)))
    admission["ok"] = not failures
    return admission


def merge_order(request, admission):
    ranks = {"interface": 0, "disjoint": 1, "shared_surface": 2}
    classes = {b["node_id"]: b["class"] for b in admission["branches"]}
    pending = {b["node_id"]: set(b["depends_on"]) for b in request["branches"]}
    order = []
    while pending:
        free = [node for node, deps in pending.items() if not deps]
        if not free:
            raise IntegrationError("dependency_cycle", ", ".join(sorted(pending)))
        node = min(free, key=lambda n: (ranks[classes[n]], n))
        order.append(node)
        del pending[node]
        for deps in pending.values():
            deps.discard(node)
    shared_seen = False
    for node in order:
        if classes[node] == "shared_surface":
            shared_seen = True
        elif shared_seen:
            raise IntegrationError("shared_surface_dependency", "a non-shared branch depends on a shared surface")
    return order


def _main_checkout(repo):
    raw = _git(repo, "worktree", "list", "--porcelain", "-z").stdout
    first = raw.split(b"\0", 1)[0]
    if not first.startswith(b"worktree "):
        raise IntegrationError("git_error", "no primary worktree")
    return Path(os.fsdecode(first[len(b"worktree "):])).resolve()


def _outside_checkout(repo, path):
    path = Path(path).resolve()
    main = _main_checkout(repo)
    current = Path(os.fsdecode(_git(repo, "rev-parse", "--show-toplevel").stdout).strip()).resolve()
    if path.is_relative_to(main) or path.is_relative_to(current):
        raise IntegrationError("worktree_inside_checkout", str(path))
    return path


def _accept(command, workspace, interpreter, timeout_seconds):
    violation = gate_command_violation(command)
    if violation:
        return dict(command=command, argv=[], returncode=None, output="", code="acceptance_command_rejected",
                    detail=violation)
    argv = shlex.split(command)
    if argv[0] in ("python", "python3"):
        argv[0] = interpreter
    env = {k: v for k, v in os.environ.items() if k in {"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR"}}
    try:
        with subprocess.Popen(argv, cwd=workspace, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              start_new_session=True) as proc:
            try:
                output, _ = proc.communicate(timeout=timeout_seconds)
                code = None if proc.returncode == 0 else "acceptance_failed"
            except subprocess.TimeoutExpired:
                # Kill the group even if the parent exits first; children may own stdout.
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    output, _ = proc.communicate(timeout=1)
                except subprocess.TimeoutExpired:
                    output = b""
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                output, _ = proc.communicate()
                code = "acceptance_timeout"
            result = dict(command=command, argv=argv, returncode=proc.returncode,
                          output=output.decode(errors="replace")[:OUTPUT_LIMIT])
            if code:
                result["code"] = code
            return result
    except OSError as exc:
        return dict(command=command, argv=argv, returncode=None, output=str(exc)[:OUTPUT_LIMIT],
                    code="acceptance_execution_error")


def assemble(repo, request, admission, *, worktree_dir, branch_name, interpreter=None, timeout_seconds=600):
    _validate(request)
    if not admission.get("ok") or admission.get("failures"):
        raise IntegrationError("admission_failed", "admission has failures")
    if admission.get("request_sha256") != _fingerprint(request):
        raise IntegrationError("admission_request_mismatch", "request changed after admission")
    workspace = _outside_checkout(repo, worktree_dir)
    try:
        current_base = _commit(repo, request["base_ref"])
    except IntegrationError as exc:
        raise IntegrationError("base_moved", request["base_ref"]) from exc
    if current_base != admission["base_commit"]:
        raise IntegrationError("base_moved", request["base_ref"])
    if timeout_seconds <= 0:
        raise IntegrationError("invalid_timeout", str(timeout_seconds))
    order = merge_order(request, admission)
    resolved = shutil.which(str(interpreter or sys.executable))
    if resolved is None:
        raise IntegrationError("interpreter_unavailable", str(interpreter))
    resolved = os.path.abspath(resolved)
    cp = subprocess.run([resolved, "--version"], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                        timeout=10)
    if cp.returncode:
        raise IntegrationError("interpreter_unavailable", resolved)
    record = dict(schema_version=RECORD_VERSION, program_id=request["program_id"], node_id=request["node_id"],
                  base_commit=admission["base_commit"], candidate_branch=branch_name, candidate_tip=None,
                  interpreter=dict(path=resolved, resolved_target=str(Path(resolved).resolve()),
                                   version=(cp.stdout + cp.stderr).strip()),
                  merged=[], commands=[], queued=[], failures=[], ok=False)
    _git(repo, "worktree", "add", "-b", branch_name, str(workspace), admission["base_commit"])
    branches = {b["node_id"]: b for b in admission["branches"]}
    for position, node in enumerate(order):
        branch = branches[node]
        previous = _commit(workspace, "HEAD")
        cp = _git(workspace, "-c", "merge.renames=false", "-c", "diff.renames=false",
                  "merge", "--no-ff", "--no-edit", "--no-gpg-sign", "-X", "no-renames", branch["tip"], check=False)
        if cp.returncode:
            # A merge error need not leave MERGE_HEAD (e.g. local Git configuration).
            conflicted = _git(workspace, "rev-parse", "--verify", "MERGE_HEAD", check=False).returncode == 0
            if conflicted:
                _git(workspace, "merge", "--abort")
            code = ("shared_surface_conflict" if branch["class"] == "shared_surface"
                    else "unexpected_conflict") if conflicted else "merge_failed"
            detail = ("Admission should have made a non-shared conflict impossible. "
                      if code == "unexpected_conflict" else "")
            record["failures"].append(dict(code=code, node_id=node,
                                           detail=detail + (cp.stdout + cp.stderr).decode(errors="replace")[:OUTPUT_LIMIT]))
            record["queued"] = order[position:]
            break
        if _commit(workspace, "HEAD") == previous:
            record["failures"].append(dict(code="merge_failed", node_id=node,
                detail="Git reported already up-to-date; the required merge commit was not created."))
            record["queued"] = order[position:]
            break
        outside = sorted(set(_diff_paths(workspace, previous, "HEAD")) - set(branch["changed_paths"]))
        mismatched = [path for path in branch["changed_paths"]
                      if not path_in_scope(path, request["shared_surfaces"])
                      and _git(workspace, "ls-tree", "-z", "HEAD", "--", path).stdout
                      != _git(workspace, "ls-tree", "-z", branch["tip"], "--", path).stdout]
        if outside or mismatched:
            _git(workspace, "reset", "--hard", previous)
            for code, paths in (("merge_outside_admitted_paths", outside), ("merge_content_mismatch", mismatched)):
                if paths:
                    record["failures"].append(dict(code=code, node_id=node, paths=paths))
            record["queued"] = order[position:]
            break
        record["merged"].append(dict(node_id=node, branch=branch["branch"], tip=branch["tip"],
                                      position=position + 1, **{"class": branch["class"]}))
    record["candidate_tip"] = _commit(workspace, "HEAD")
    if not record["failures"]:
        for command in request["acceptance"]:
            result = _accept(command, workspace, resolved, timeout_seconds)
            record["commands"].append(result)
            if "code" in result:
                record["failures"].append(dict(code=result["code"], command=command))
        after_acceptance = _commit(workspace, "HEAD")
        dirty = _git(workspace, "status", "--porcelain", "-z", "--untracked-files=all").stdout
        if after_acceptance != record["candidate_tip"] or dirty:
            record["failures"].append(dict(code="candidate_moved_during_acceptance",
                detail=f"expected HEAD {record['candidate_tip']}; observed {after_acceptance}; dirty={bool(dirty)}"))
    record["ok"] = not record["failures"] and not record["queued"]
    out = workspace / ".swarm" / "integration_record.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("admit", "assemble"):
        p = commands.add_parser(name)
        p.add_argument("--repo", required=True)
        p.add_argument("--request", required=True)
        if name == "admit":
            p.add_argument("--store")
        else:
            for key in ("admission", "worktree-dir", "branch", "out"):
                p.add_argument("--" + key, required=True)
    args = parser.parse_args(argv)
    try:
        request = json.loads(Path(args.request).read_text())
        if args.command == "admit":
            if args.store:
                if __package__:
                    from .artifact_store import ArtifactStore
                else:
                    from artifact_store import ArtifactStore
                store = ArtifactStore(args.store)
            else:
                store = None
            record = admit(args.repo, request, store=store)
        else:
            out = _outside_checkout(args.repo, args.out)
            admission = json.loads(Path(args.admission).read_text())
            record = assemble(args.repo, request, admission, worktree_dir=args.worktree_dir, branch_name=args.branch)
            out.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record, indent=2))
        return int(not record["ok"])
    except (IntegrationError, ValueError, OSError) as exc:
        print(json.dumps(dict(ok=False, code=getattr(exc, "code", "io_error"), detail=str(exc))))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
