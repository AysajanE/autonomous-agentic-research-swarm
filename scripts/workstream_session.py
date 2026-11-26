"""POSIX workstream supervision. Caller thread owns all durable state transitions."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import functools
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import re
import signal
import socket
import stat
import subprocess
import sys
import threading
import tempfile
import time
import uuid

import process_control

from swarm_claims import claim_task, renew_lease, release_claim, read_claims
from swarm_events import append_event, ESCALATION_CLASSES

KINDS = {"note", "step_done", "checkpoint", "blocked", "done"}
PLACEHOLDERS = {"python", "workspace", "exchange_dir", "brief_path", "resume_path",
                "program_id", "node_id", "family", "effort"}
PROTOCOL_DIR = Path(__file__).resolve().parents[1] / "contracts/execution/session"
MAX_LINE = 65536
MAX_EXCHANGE_BYTES = 4 * 1024 * 1024
MAX_DRAIN_BYTES = 16 * 1024 * 1024
MAX_DRAIN_SECONDS = 5
MAX_ARTIFACT_BYTES = 16 * 1024 * 1024 * 1024
MAX_REPORTED_STRING = 4096
PROCESS_ERRORS = {"launcher_process_group_required", "process_inspection_unavailable", "process_group_not_gone"}
MAX_USAGE_NUMBER = 2**63 - 1
EXCHANGE_NAMES = ("progress.jsonl", "usage.json", "resume.json", "inputs.json", "brief.md")
USAGE_KEYS = ("input_tokens", "output_tokens", "total_tokens", "cost_usd")


class SessionError(ValueError):
    def __init__(self, code, detail=None):
        self.code = code
        self.detail = detail
        super().__init__(code if detail is None else f"{code}: {detail}")


class _RejectedInput(Exception):
    """The rejection has already been journaled by the workspace reader."""


def _stamp(moment=None):
    return dt.datetime.fromtimestamp(time.time() if moment is None else moment,
                                     dt.timezone.utc).isoformat()


def _time(now):
    return now.timestamp() if isinstance(now, dt.datetime) else time.time() if now is None else float(now)


def _atomic(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _append(path, value):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _git(path, *args):
    return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True)


def _worktree(path):
    ancestor = Path(path).resolve()
    while not ancestor.exists():
        ancestor = ancestor.parent
    return _git(ancestor, "rev-parse", "--show-toplevel").returncode == 0


def _inspect(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except process_control.ProcessControlError as exc:
        raise SessionError(exc.code, exc.detail) from exc
    except PermissionError as exc:
        raise SessionError("process_inspection_unavailable", "permission denied") from exc


def validate_profile(profile):
    errors = []
    def bad(code, field):
        errors.append({"code": code, "field": field})
    if not isinstance(profile, dict):
        return [{"code": "invalid_profile", "field": "profile"}]
    if profile.get("schema_version") != "research_swarm.launch_profile.v1":
        bad("invalid_profile", "schema_version")
    for key in ("name", "backend"):
        if not isinstance(profile.get(key), str) or not profile[key]:
            bad("invalid_profile", key)
    for key in ("argv", "terminate_argv"):
        args = profile.get(key, [] if key == "terminate_argv" else None)
        if not isinstance(args, list) or (key == "argv" and not args):
            bad("empty_argv" if key == "argv" else "invalid_profile", key)
            continue
        for arg in args:
            if not isinstance(arg, str) or "\x00" in arg:
                bad("invalid_profile", key)
                continue
            # Only literal named substitutions; no attribute/index access or format syntax.
            stripped = re.sub(r"\{([a-z_]+)\}", lambda m: "" if m[1] in PLACEHOLDERS else m[0], arg)
            if "{" in stripped or "}" in stripped:
                bad("unknown_placeholder", key)
            if profile.get("backend") == "codex" and (
                "{family}" in arg or "{effort}" in arg or
                re.search(r"(^|\s)(?:-m(?:\S*)|--model(?:=|\s|$)|--[^\s=]*effort(?:=|\s|$))", arg) or
                re.search(r"(?:model|(?:reasoning_)?effort)\s*=", arg)):
                bad("codex_model_override", key)
    if profile.get("prompt_delivery") not in {"file", "stdin", "argv"}:
        bad("invalid_profile", "prompt_delivery")
    if profile.get("usage_source") not in {"exchange_file", "none"}:
        bad("invalid_profile", "usage_source")
    names = profile.get("env_passthrough")
    env_set = profile.get("env_set")
    if not isinstance(names, list) or not all(isinstance(n, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n) for n in names):
        bad("invalid_profile", "env_passthrough")
    if not isinstance(env_set, dict) or not all(isinstance(k, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k)
                                               and isinstance(v, str) and "\x00" not in v for k, v in env_set.items()):
        bad("invalid_profile", "env_set")
    maximum = profile.get("max_attempt_seconds")
    if maximum is not None and not _positive(maximum):
        bad("invalid_profile", "max_attempt_seconds")
    return errors


def _positive(value):
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0
    except ArithmeticError:
        return False


def _launch(argv, cwd, env, stdin, stdout_path, stderr_path):
    with open(stdout_path, "ab", buffering=0) as out, open(stderr_path, "ab", buffering=0) as err:
        return subprocess.Popen(argv, cwd=cwd, env=env, stdin=stdin, stdout=out,
                                stderr=err, start_new_session=True)


def _supervised(method):
    @functools.wraps(method)
    def guarded(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except BaseException as exc:
            # Cleanup must precede any journal write, and must not replace the error.
            if self.record["attempts"] and self.record["attempts"][-1]["ended_at_utc"] is None:
                try:
                    self._input_error(exc)
                except BaseException:
                    pass
            raise
    return guarded


class Session:
    def __init__(self, state_dir, record, *, launcher=None, checkpoint_sink=None, on_exit=None):
        self.state_dir = Path(state_dir).resolve()
        self.record = record
        self.session_id = record["session_id"]
        self.session_dir = self.state_dir / "sessions" / self.session_id
        self.spec = record["spec"]
        self.workspace = Path(record["workspace"])
        if self.state_dir.is_relative_to(self.workspace):
            raise SessionError("invalid_spec", "state_dir_in_workspace")
        self.exchange_dir = self.workspace / ".swarm/session"
        self.launcher = launcher or _launch
        self.checkpoint_sink = checkpoint_sink
        self.on_exit = on_exit
        self._process = None
        self._thread = None
        self._exits = queue.Queue()
        self._wake = threading.Event()
        self._produced = []
        self._reader_failures = {}
        self._owns_attempt = False

    @classmethod
    def create(cls, spec, state_dir, *, launcher=None, checkpoint_sink=None, on_exit=None):
        if os.name != "posix":
            raise SessionError("posix_required")
        spec = copy.deepcopy(spec)
        unresolved_roots = {"state_dir": str(Path(state_dir).absolute()),
                            "workspace": str(Path(spec["workspace"]).absolute())}
        state_dir = Path(state_dir).resolve()
        if _worktree(state_dir):
            raise SessionError("state_dir_in_worktree")
        errors = validate_profile(spec.get("profile"))
        if errors:
            raise SessionError("invalid_profile", errors)
        if spec.get("binding", {}).get("backend") != spec["profile"]["backend"]:
            raise SessionError("invalid_spec", "binding.backend")
        for key in ("program_id", "node_id"):
            if not isinstance(spec.get(key), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", spec[key]):
                raise SessionError("invalid_spec", key)
        workspace = Path(spec["workspace"]).resolve(strict=True)
        if not workspace.is_dir():
            raise SessionError("invalid_spec", "workspace")
        if state_dir.is_relative_to(workspace):
            raise SessionError("invalid_spec", "state_dir_in_workspace")
        exchange = workspace / ".swarm/session"
        if not exchange.resolve().is_relative_to(workspace):
            raise SessionError("invalid_spec", "exchange_dir")
        if _worktree(workspace):
            for name in ("brief.md", "inputs.json", "resume.json", "progress.jsonl", "usage.json", ".ignore-probe"):
                if _git(workspace, "check-ignore", "-q", "--no-index", ".swarm/session/" + name).returncode:
                    raise SessionError("exchange_dir_not_ignored")
        evidence = spec.get("confinement_evidence")
        evidence_sha = None
        enforced = False
        if spec.get("isolation") not in {"none", "confined"}:
            raise SessionError("invalid_spec", "isolation")
        envelope = spec.get("envelope", {})
        for key in ("max_tokens", "max_spend_usd"):
            if envelope.get(key) is not None and not (envelope[key] == 0 or _positive(envelope[key])):
                raise SessionError("invalid_spec", key)
        limited = any(envelope.get(k) is not None for k in ("max_tokens", "max_spend_usd"))
        if spec.get("strict") and limited and spec["profile"]["usage_source"] == "none":
            raise SessionError("envelope_unenforceable")
        if spec.get("strict") and spec.get("lease") is None:
            raise SessionError("lease_required")
        limits = spec["limits"]
        if (not _positive(limits.get("stall_after_seconds")) or
            not _positive(limits.get("term_grace_seconds")) or
            type(limits.get("max_artifact_bytes", MAX_ARTIFACT_BYTES)) is not int or
            limits.get("max_artifact_bytes", MAX_ARTIFACT_BYTES) < 1 or
            type(limits.get("max_drain_bytes", MAX_DRAIN_BYTES)) is not int or
            limits.get("max_drain_bytes", MAX_DRAIN_BYTES) < 1 or
            not _positive(limits.get("max_drain_seconds", MAX_DRAIN_SECONDS)) or
            not isinstance(limits.get("max_attempts"), int) or limits["max_attempts"] < 1 or
            (limits.get("checkpoint_due_seconds") is not None and not _positive(limits["checkpoint_due_seconds"]))):
            raise SessionError("invalid_spec", "limits")
        if spec.get("lease") and (not isinstance(spec["lease"]["ttl_seconds"], int) or spec["lease"]["ttl_seconds"] < 2):
            raise SessionError("invalid_spec", "lease.ttl_seconds")
        text = spec["brief_text"]
        if hashlib.sha256(text.encode()).hexdigest() != spec["brief_sha256"]:
            raise SessionError("brief_hash_mismatch")
        protocol = (PROTOCOL_DIR / "protocol.md").read_bytes()
        manifest = json.loads((PROTOCOL_DIR / "manifest.json").read_text())
        if hashlib.sha256(protocol).hexdigest() != manifest["sha256"]:
            raise SessionError("protocol_hash_mismatch")
        rendered = text.rstrip() + "\n\n" + protocol.decode()
        spec["workspace"] = str(workspace)
        sid = uuid.uuid4().hex
        now = time.time()
        binding = spec["binding"]
        record = {
            "schema_version": "research_swarm.session_record.v1", "session_id": sid,
            "program_id": spec["program_id"], "node_id": spec["node_id"], "state": "created",
            "supervisor": {"id": spec["supervisor_id"], "host": socket.gethostname(), "pid": os.getpid(), "process_started": None},
            "binding": {"role": binding["role"], "family_requested": binding["family"], "effort_requested": binding["effort"],
                        "backend": binding["backend"], "resolved_model": None, "resolved_effort": None, "resolved_source": "unavailable"},
            "brief": {"sha256": spec["brief_sha256"], "rendered_sha256": hashlib.sha256(rendered.encode()).hexdigest()},
            "workspace": str(workspace), "state_dir": str(state_dir), "unresolved_roots": unresolved_roots,
            "lease": {"mode": "claim_ref" if spec.get("lease") else "none", "ref": None, "transport": None,
                      "ttl_seconds": spec["lease"]["ttl_seconds"] if spec.get("lease") else None,
                      "lease_id": None, "takeover": False, "sha": None, "held": False},
            "confinement": {"mode": "evidence" if evidence_sha else "none", "evidence_sha256": evidence_sha, "enforced": enforced},
            "envelope": {"max_tokens": envelope.get("max_tokens"), "max_spend_usd": envelope.get("max_spend_usd"),
                         "enforcement": "unverifiable" if limited else "not_enforced"},
            "usage": {**dict.fromkeys(USAGE_KEYS), "source": "unavailable"},
            "obligations": [{**o, "sha256": None, "met": False} for o in spec.get("obligations", [])],
            "attempts": [], "ledger_entries": 0, "rejected_entries": 0,
            "created_at_utc": _stamp(now), "updated_at_utc": _stamp(now), "ended_at_utc": None,
            "spec": spec, "rendered_brief": rendered,
        }
        session = cls(state_dir, record, launcher=launcher, checkpoint_sink=checkpoint_sink, on_exit=on_exit)
        session.session_dir.mkdir(parents=True)
        for name in ("ledger.jsonl", "events.jsonl", "escalations.jsonl"):
            (session.session_dir / name).touch()
        try:
            if evidence is not None:
                try:
                    path = Path(evidence).resolve(strict=True)
                    if path.is_relative_to(workspace):
                        data, _ = session._read_workspace(str(path.relative_to(workspace)), kind="confinement")
                    else:
                        data, _ = session._read_workspace(path.name, kind="confinement", root=path.parent)
                    evidence_sha = hashlib.sha256(data).hexdigest()
                    enforced = json.loads(data).get("enforced") is True
                except _RejectedInput:
                    pass
                except Exception as exc:
                    session._reject("confinement_invalid_json", exception_class=type(exc).__name__)
                record["confinement"].update(mode="evidence" if evidence_sha else "none",
                                              evidence_sha256=evidence_sha, enforced=enforced)
            if spec["isolation"] == "confined" and not enforced:
                raise SessionError("confinement_required")
            record["supervisor"]["process_started"] = _inspect(process_control.identity, os.getpid())
            session._acquire()
        except Exception:
            # Preserve refusal evidence outside the checkout, without owning a lease.
            record["state"] = "refused"
            session._save()
            raise
        session._save()
        session._event("session_created")
        return session

    @classmethod
    def load(cls, state_dir, session_id, **kwargs):
        if not re.fullmatch(r"[a-f0-9]{32}", session_id):
            raise SessionError("invalid_session_id")
        if _worktree(state_dir):
            raise SessionError("state_dir_in_worktree")
        record = json.loads((Path(state_dir) / "sessions" / session_id / "session.json").read_text())
        session = cls(state_dir, record, **kwargs)
        # The append-only ledger is authoritative if a crash preceded the atomic record write.
        entries = session.ledger()
        record["ledger_entries"] = len(entries)
        for attempt in record["attempts"]:
            seqs = [e["seq"] for e in entries if e["attempt"] == attempt["n"]]
            attempt["expected_seq"] = max(seqs, default=0) + 1
            accepted = [e for e in entries if e["attempt"] == attempt["n"]]
            attempt["done"] = any(e["kind"] == "done" for e in accepted)
            questions = [e["question"] for e in accepted if e["kind"] == "blocked"]
            attempt["question"] = questions[-1] if questions else None
        return session

    def _save(self):
        self.record["updated_at_utc"] = _stamp()
        _atomic(self.session_dir / "session.json", self.record)

    def _event(self, event, **fields):
        value = append_event(self.session_dir, {"event": event, "session_id": self.session_id, **fields},
                             actor_session=self.record["supervisor"]["id"], journal_path=Path("events.jsonl"))
        self._produced.append(value)
        return value

    def _escalate(self, reason, escalation_class=None, **fields):
        value = {"escalation": True, "reason": reason, "session_id": self.session_id, "ts_utc": _stamp(), **fields}
        if escalation_class is not None:
            if escalation_class not in ESCALATION_CLASSES:
                raise ValueError(escalation_class)
            value["escalation_class"] = escalation_class
        _append(self.session_dir / "escalations.jsonl", value)
        self._event("session_escalated", **value)

    def _lease_args(self):
        lease = self.spec["lease"]
        repo = Path(lease["repo"])
        remote = lease.get("remote")
        if remote is None:
            # Recheck before every operation: local transport must never become a push.
            remote = "swarm-local-" + self.session_id
            if _git(repo, "remote", "get-url", remote).returncode == 0:
                raise SessionError("local_transport_unavailable")
        elif _git(repo, "remote", "get-url", remote).returncode:
            raise SessionError("remote_unavailable")
        return repo, remote, f'{self.record["program_id"]}/{self.record["node_id"]}'

    def _acquire(self, *, takeover=False, dead=False):
        if self.spec.get("lease") is None:
            return
        repo, remote, key = self._lease_args()
        current = read_claims(repo, remote).get(key)
        if current is not None:
            expired = current.expired(now=dt.datetime.now(dt.timezone.utc))
            own_dead = dead and current.session_id == self.session_id
            if not expired and not own_dead:
                raise SessionError("lease_held")
            result = release_claim(repo, remote, key, expected_sha=current.sha, reason="session_takeover")
            if not result.ok:
                raise SessionError("lease_held", result.reason)
            takeover = True
        result = claim_task(repo, remote, key, session_id=self.session_id, branch="session/" + self.session_id,
                            ttl_seconds=self.spec["lease"]["ttl_seconds"])
        if not result.ok:
            raise SessionError("lease_held", result.reason)
        self.record["lease"].update(ref="refs/swarm/claims/" + key, transport=result.transport,
                                    lease_id=result.lease_id, sha=result.sha, held=True,
                                    takeover=takeover or self.record["lease"]["takeover"])
        # Claims stamp seconds, so schedule from their actual timestamp, not end of the git call.
        beat = read_claims(repo, remote, fetch=False)[key].payload["heartbeat_at_utc"]
        self.record["lease"]["renew_at"] = dt.datetime.fromisoformat(beat.replace("Z", "+00:00")).timestamp() + self.spec["lease"]["ttl_seconds"] / 3

    def release(self):
        lease = self.record["lease"]
        if lease["held"]:
            for attempt in self.record["attempts"]:
                if attempt.get("pgid") and not attempt.get("group_gone"):
                    local = attempt.get("host", self.record["supervisor"]["host"]) == socket.gethostname()
                    if not attempt["ended_at_utc"] or not local or not _inspect(process_control.group_gone, attempt["pgid"]):
                        raise SessionError("process_group_not_gone")
                    attempt["group_gone"] = True
            repo, remote, key = self._lease_args()
            result = release_claim(repo, remote, key, expected_sha=lease["sha"], reason=self.record["state"])
            self._event("lease_released" if result.ok else "lease_release_refused", reason=result.reason)
            lease["held"] = False
            self._save()

    def _renew(self, now, *, force=False):
        lease = self.record["lease"]
        if not lease["held"] or (not force and now < lease["renew_at"]):
            return
        repo, remote, key = self._lease_args()
        result = renew_lease(repo, remote, key, expected_sha=lease["sha"], session_id=self.session_id,
                             now=dt.datetime.fromtimestamp(now, dt.timezone.utc))
        if not result.ok:
            lease["held"] = False
            if force:
                self.record.update(state="lease_lost", ended_at_utc=_stamp())
                self._event("lease_lost", reason=result.reason)
                self._save()
                raise SessionError("lease_lost")
            self._stop("lease_lost", "lease_lost")
            return
        lease.update(sha=result.sha, lease_id=result.lease_id, transport=result.transport)
        # Same-second renewals still form new commits. Avoid a past deadline/busy loop.
        lease["renew_at"] = now + self.spec["lease"]["ttl_seconds"] / 3
        self._event("lease_renewed", lease_id=result.lease_id)
        self._save()

    def _workspace_parent(self, parts, *, create=False, root=None, deadline=None):
        fd = os.open(self.workspace if root is None else root,
                     os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            for part in parts[:-1]:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("workspace traversal deadline")
                if create:
                    try:
                        os.mkdir(part, dir_fd=fd)
                    except FileExistsError:
                        pass
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
                os.close(fd)
                fd = child
            return fd
        except BaseException:
            os.close(fd)
            raise

    def _read_workspace(self, raw, *, kind, limit=MAX_EXCHANGE_BYTES, missing_ok=False, root=None, offset=0, hash_only=False, deadline=None):
        # Sole reader of ALL agent-writable paths, including exchange snapshots and
        # artifact rehashes. Never open/read an exchange path anywhere else.
        identity = (None, None)
        failure_key = (str(root), str(raw), kind)
        deadline = min(deadline if deadline is not None else math.inf,
                       time.monotonic() + self.spec["limits"].get("max_drain_seconds", MAX_DRAIN_SECONDS))
        try:
            if time.monotonic() >= deadline:
                raise SessionError(kind + "_read_timeout")
            if not isinstance(raw, str) or not raw or Path(raw).is_absolute() or ".." in Path(raw).parts:
                raise SessionError(kind + "_path_forbidden")
            root = self.workspace if root is None else root
            path = root / raw
            if kind == "artifact":
                # Preserve internal links, but never follow replacements during open.
                try:
                    path = path.resolve(strict=True)
                except FileNotFoundError:
                    raise SessionError("artifact_missing")
                except (RuntimeError, OSError):
                    raise SessionError("artifact_path_forbidden")
                if not path.is_relative_to(root):
                    raise SessionError("artifact_path_forbidden")
            parts = path.relative_to(root).parts
            parent = self._workspace_parent(parts, root=root, deadline=deadline)
            try:
                info = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
                identity = (info.st_dev, info.st_ino)
                fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            finally:
                os.close(parent)
            try:
                before = os.fstat(fd)
                if not stat.S_ISREG(before.st_mode):
                    raise SessionError(kind + "_not_regular")
                if kind != "progress" and before.st_size > limit:
                    raise SessionError("artifact_max_artifact_bytes_exceeded" if hash_only else kind + "_too_large")
                if hash_only:
                    digest = hashlib.sha256()
                    count = 0
                    while count <= limit:
                        if time.monotonic() >= deadline:
                            raise SessionError(kind + "_read_timeout")
                        chunk = os.read(fd, min(1024 * 1024, limit - count + 1))
                        if not chunk:
                            break
                        count += len(chunk)
                        if count > limit:
                            raise SessionError("artifact_max_artifact_bytes_exceeded")
                        digest.update(chunk)
                    data = digest.hexdigest()
                else:
                    os.lseek(fd, offset, os.SEEK_SET)
                    data = os.read(fd, min(max(0, before.st_size - offset), limit))
                if time.monotonic() >= deadline:
                    raise SessionError(kind + "_read_timeout")
                after = os.fstat(fd)
                if kind == "artifact" and ((before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
                                           or count != before.st_size):
                    raise SessionError("artifact_changed")
            finally:
                os.close(fd)
            self._reader_failures.pop(failure_key, None)
            return data, before
        except FileNotFoundError as exc:
            if missing_ok:
                self._reader_failures.pop(failure_key, None)
                return None
            reason = kind + "_missing"
        except Exception as exc:
            reason = (exc.code if isinstance(exc, SessionError) else kind + "_read_timeout" if isinstance(exc, TimeoutError)
                      else kind + "_io_error" if isinstance(exc, OSError) else kind + "_read_error")
            exception_class = type(exc).__name__
        if reason.endswith("_missing"):
            exception_class = "FileNotFoundError"
        previous_identity, reasons = self._reader_failures.get(failure_key, (None, set()))
        if previous_identity != identity:
            reasons = set()
        polled = kind in {"progress", "usage", "snapshot"}
        if not polled or reason not in reasons:
            if polled:
                reasons.add(reason)
                self._reader_failures[failure_key] = (identity, reasons)
            self._reject(reason, exception_class=exception_class, device=identity[0], inode=identity[1])
        raise _RejectedInput from None

    def _write_exchange(self, name, data):
        parts = (".swarm", "session", name)
        parent = self._workspace_parent(parts, create=True)
        try:
            try:
                os.unlink(name, dir_fd=parent)
            except FileNotFoundError:
                pass
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_NONBLOCK,
                         0o600, dir_fd=parent)
            with os.fdopen(fd, "wb") as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
        finally:
            os.close(parent)

    def _remove_exchange_tree(self, parent, name, deadline, remaining):
        if time.monotonic() >= deadline or remaining[0] <= 0:
            raise OSError("exchange removal budget exhausted")
        remaining[0] -= len(os.fsencode(name)) + 1
        try:
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            return
        if not stat.S_ISDIR(info.st_mode):
            os.unlink(name, dir_fd=parent)
            return
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        try:
            with os.scandir(fd) as entries:
                for entry in entries:
                    self._remove_exchange_tree(fd, entry.name, deadline, remaining)
        finally:
            os.close(fd)
        os.rmdir(name, dir_fd=parent)

    def _hash_artifact(self, raw, *, deadline=None):
        digest, info = self._read_workspace(raw, kind="artifact",
            limit=self.spec["limits"].get("max_artifact_bytes", MAX_ARTIFACT_BYTES), hash_only=True, deadline=deadline)
        return self.workspace / raw, digest, info.st_size

    def ledger(self):
        entries = []
        for line in (self.session_dir / "ledger.jsonl").read_text().splitlines(keepends=True):
            if not line.endswith("\n"):
                break
            try:
                entries.append(json.loads(line))
            except ValueError:
                pass  # a torn final write is not an accepted checkpoint
        return entries

    def _repair_ledger_tail(self):
        # Only a lease-owning recovery/resume may repair a torn append. A status read
        # must never truncate a live writer's unfinished line.
        path = self.session_dir / "ledger.jsonl"
        data = path.read_bytes()
        complete = data[:data.rfind(b"\n") + 1]
        if complete != data:
            with path.open("r+b") as f:
                f.truncate(len(complete))
                f.flush()
                os.fsync(f.fileno())

    def _checkpoints(self):
        # A later checkpoint replaces the same artifact; a hash from an old version cannot satisfy it.
        checkpoints = {}
        for entry in self.ledger():
            if entry["kind"] == "checkpoint":
                for artifact in entry.get("artifacts", []):
                    checkpoints[artifact["artifact_id"], artifact["path"]] = {**artifact, "step": entry["step"]}
        return list(checkpoints.values())

    def _surviving(self):
        surviving, lost = [], []
        deadline = time.monotonic() + self.spec["limits"].get("max_drain_seconds", MAX_DRAIN_SECONDS)
        for item in self._checkpoints():
            if time.monotonic() >= deadline:
                raise SessionError("artifact_read_timeout")
            try:
                valid = self._hash_artifact(item["path"], deadline=deadline)[1] == item["sha256"]
            except _RejectedInput:
                valid = False
            (surviving if valid else lost).append({**item, "status": "present" if valid else "lost"})
        return surviving, lost

    @_supervised
    def start(self):
        if self.record["state"] != "created":
            raise SessionError("invalid_state")
        return self._start()

    def _start(self, resume=None):
        if self.spec.get("lease") and not self.record["lease"]["held"]:
            self._acquire()
        # A held bit is not authority: CAS the claim before touching the workspace.
        self._renew(time.time(), force=True)
        if (self.workspace / ".swarm").is_symlink():
            raise SessionError("exchange_path_forbidden")
        self.record["supervisor"].update(host=socket.gethostname(), pid=os.getpid(), process_started=_inspect(process_control.identity, os.getpid()))
        written = {"brief.md": self.record["rendered_brief"].encode(),
                   "inputs.json": (json.dumps(self.spec.get("inputs", []), allow_nan=False) + "\n").encode()}
        if resume is not None:
            written["resume.json"] = (json.dumps(resume, allow_nan=False) + "\n").encode()
        try:
            parent = self._workspace_parent((".swarm", "session"), create=True)
            try:
                # Rename the object itself, never its target. This handles directories,
                # files, FIFOs and links without traversing agent-controlled contents.
                retired = ".session-retired-" + uuid.uuid4().hex
                try:
                    os.rename("session", retired,
                              src_dir_fd=parent, dst_dir_fd=parent)
                except FileNotFoundError:
                    pass
                os.mkdir("session", dir_fd=parent)
                self._remove_exchange_tree(parent, retired,
                    time.monotonic() + self.spec["limits"].get("max_drain_seconds", MAX_DRAIN_SECONDS),
                    [self.spec["limits"].get("max_drain_bytes", MAX_DRAIN_BYTES)])
            finally:
                os.close(parent)
            for name, data in written.items():
                self._write_exchange(name, data)
        except Exception as exc:
            raise SessionError("exchange_prepare_failed") from exc
        n = len(self.record["attempts"]) + 1
        directory = self.session_dir / "attempts" / str(n)
        directory.mkdir(parents=True)
        for name in ("stdout.log", "stderr.log"):
            (directory / name).touch()
        profile = self.spec["profile"]
        substitutions = {"python": sys.executable, "workspace": str(self.workspace), "exchange_dir": str(self.exchange_dir),
                         "brief_path": str(self.exchange_dir / "brief.md"), "resume_path": str(self.exchange_dir / "resume.json"),
                         "program_id": self.record["program_id"], "node_id": self.record["node_id"],
                         "family": self.spec["binding"]["family"], "effort": self.spec["binding"]["effort"]}
        argv = [arg.format_map(substitutions) for arg in profile["argv"]]
        if profile["prompt_delivery"] == "argv":
            argv.append(self.record["rendered_brief"])
        env = {name: os.environ[name] for name in profile["env_passthrough"] if name in os.environ}
        env.update(profile["env_set"])
        env.update({"SWARM_SESSION_" + key: str(value) for key, value in {
            "ID": self.session_id, "ATTEMPT": n, "WORKSPACE": self.workspace,
            **{key: self.exchange_dir / name for key, name in {"BRIEF": "brief.md", "INPUTS": "inputs.json", "RESUME": "resume.json", "PROGRESS": "progress.jsonl", "USAGE": "usage.json"}.items()}}.items()})
        _atomic(directory / "launch.json", {"argv": argv, "cwd": str(self.workspace), "environment_names": sorted(env)})
        now = time.time()
        attempt = {"n": n, "host": socket.gethostname(), "pid": None, "pgid": None, "process_started": None, "started_at_utc": _stamp(now),
                   "ended_at_utc": None, "returncode": None, "signal": None, "end_reason": None,
                   "usage": {}, "progress_offset": 0, "expected_seq": 1, "discarding_line": False,
                   "last_activity": now, "last_progress": now, "sizes": {}, "done": False, "question": None,
                   "scan_at": now, "scan_delay": 0.02, "started_at": now}
        attempt["exchange_hashes"] = {name: hashlib.sha256(data).hexdigest() for name, data in written.items()}
        self.record["attempts"].append(attempt)
        self._owns_attempt = True
        self._enforcement()
        self.record["state"] = "running"
        self.record["ended_at_utc"] = None
        self.record["binding"].update(resolved_model=None, resolved_effort=None, resolved_source="unavailable",
                                      resolved_model_truncated=False, resolved_effort_truncated=False)
        self._save()
        self._process = None
        self._orphan_confirmed = False
        try:
            # Stage stdin outside the workspace; never reopen the agent-writable brief.
            stdin = subprocess.DEVNULL
            stream = None
            if profile["prompt_delivery"] == "stdin":
                stream = tempfile.TemporaryFile(dir=self.session_dir)
                stream.write(self.record["rendered_brief"].encode())
                stream.seek(0)
                stdin = stream
            try:
                self._process = self.launcher(argv=argv, cwd=self.workspace, env=env, stdin=stdin,
                                              stdout_path=directory / "stdout.log", stderr_path=directory / "stderr.log")
            finally:
                if stream is not None:
                    stream.close()
            attempt.update(pid=self._process.pid, pgid=self._process.pid)
            try:
                group = os.getpgid(self._process.pid) if self._process.pid else None
            except ProcessLookupError:
                group = self._process.pid
            if group != self._process.pid:
                self._process.kill()
                self._process.wait(timeout=5)
                attempt["pgid"] = None
                raise SessionError("launcher_process_group_required")
            attempt["process_started"] = _inspect(process_control.identity, self._process.pid)
            attempt["group_identities"] = _inspect(process_control.group_members, self._process.pid) if self._process.pid else []
        except Exception as exc:
            if self._process is not None:
                if isinstance(exc, SessionError) and exc.code in PROCESS_ERRORS:
                    try:
                        self._input_error(exc)
                    except Exception:
                        pass
                    raise
                self._input_error(exc)
                raise
            self._finish("failed", "launch_failed", None)
            raise
        self._save()
        self._event("attempt_started", attempt=n, pid=attempt["pid"])
        proc = self._process
        def wait():
            try:
                rc = process_control.child_exit(proc) if proc.pid else proc.wait()
            except (OSError, process_control.ProcessControlError):
                # Without a pinned leader, only a recognised member authorises kill.
                rc = proc.wait()
            self._notify_exit(self.session_id, rc)
        self._thread = threading.Thread(target=wait, name="session-wait-" + self.session_id, daemon=True)
        self._thread.start()
        return self

    def _notify_exit(self, sid, rc):
        self._exits.put(rc)
        self._wake.set()
        if self.on_exit is not None:
            self.on_exit(sid, rc)

    def _attempt_dir(self):
        return self.session_dir / "attempts" / str(self.record["attempts"][-1]["n"])

    def _reject(self, reason, **fields):
        self.record["rejected_entries"] += 1
        self._event("progress_rejected", reason=reason,
                    attempt=self.record["attempts"][-1]["n"] if self.record["attempts"] else None, **fields)

    def _ingest(self, now, *, limit=MAX_EXCHANGE_BYTES, deadline=None):
        attempt = self.record["attempts"][-1]
        deadline = min(deadline if deadline is not None else math.inf,
                       time.monotonic() + self.spec["limits"].get("max_drain_seconds", MAX_DRAIN_SECONDS))
        try:
            result = self._read_workspace(".swarm/session/progress.jsonl", kind="progress", missing_ok=True,
                                          offset=attempt["progress_offset"], limit=limit, deadline=deadline)
        except _RejectedInput:
            return 0
        if result is None:
            return 0
        data, info = result
        file_size = info.st_size
        window_offset = attempt["progress_offset"]
        identity = [info.st_dev, info.st_ino]
        if file_size > attempt["sizes"].get("progress", 0):
            attempt["last_activity"] = now
        attempt["sizes"]["progress"] = file_size
        with io.BytesIO(data) as source:
            if file_size < attempt["progress_offset"]:
                if attempt.get("truncated_file") != identity or file_size < attempt.get("truncated_size", file_size):
                    self._reject("progress_truncated")
                attempt.update(truncated_file=identity, truncated_size=file_size)
                return 0
            attempt.pop("truncated_file", None)
            attempt.pop("truncated_size", None)
            while time.monotonic() < deadline:
                begin = source.tell()
                line = source.readline(MAX_LINE + 1)
                if not line:
                    break
                if attempt["discarding_line"]:
                    attempt["progress_offset"] = window_offset + source.tell()
                    if line.endswith(b"\n"):
                        attempt["discarding_line"] = False
                    continue
                if len(line) > MAX_LINE:
                    self._reject("line_too_large")
                    attempt["progress_offset"] = window_offset + source.tell()
                    attempt["discarding_line"] = not line.endswith(b"\n")
                    continue
                if not line.endswith(b"\n"):
                    source.seek(begin)
                    break
                attempt["progress_offset"] = window_offset + source.tell()
                validating = True
                try:
                    entry = json.loads(line)
                    if not isinstance(entry, dict):
                        raise SessionError("invalid_entry")
                    if entry.get("kind") not in KINDS:
                        raise SessionError("unknown_kind")
                    if type(entry.get("seq")) is not int or entry["seq"] != attempt["expected_seq"]:
                        raise SessionError("invalid_seq")
                    if not all(isinstance(entry.get(k), str) for k in ("step", "summary")):
                        raise SessionError("invalid_entry")
                    if entry["kind"] == "blocked" and not (isinstance(entry.get("question"), str) and entry["question"].strip()):
                        raise SessionError("question_required")
                    artifacts = entry.get("artifacts", [])
                    if not isinstance(artifacts, list):
                        raise SessionError("invalid_artifacts")
                    validated = []
                    for item in artifacts:
                        if not isinstance(item, dict) or not isinstance(item.get("artifact_id"), str) or not item["artifact_id"]:
                            raise SessionError("invalid_artifacts")
                        file, digest, size = self._hash_artifact(item.get("path"), deadline=deadline)
                        validated.append(({"artifact_id": item["artifact_id"], "path": item["path"],
                                           "sha256": digest, "size_bytes": size, "stored": False}, file))
                    validating = False
                    # Validation is all-or-nothing; sinks run only after every artifact passed.
                    stored = []
                    for item, file in validated:
                        if self.checkpoint_sink is not None:
                            try:
                                result = self.checkpoint_sink(file, item["artifact_id"], item["sha256"])
                                item["stored"] = result is not False
                            except Exception:
                                self._event("checkpoint_store_failed", artifact_id=item["artifact_id"])
                        stored.append(item)
                    accepted = {key: entry[key] for key in ("seq", "kind", "step", "summary")}
                    if entry["kind"] == "blocked":
                        accepted["question"] = entry["question"]
                    for key in ("summary", "question"):
                        if len(accepted.get(key, "")) > MAX_REPORTED_STRING:
                            accepted[key] = accepted[key][:MAX_REPORTED_STRING - len("[truncated]")] + "[truncated]"
                            accepted.setdefault("truncated_fields", []).append(key)
                    accepted.update(artifacts=stored, ingested_at_utc=_stamp(now), attempt=attempt["n"])
                    _append(self.session_dir / "ledger.jsonl", accepted)
                    attempt["expected_seq"] += 1
                    attempt["last_progress"] = now
                    attempt["done"] |= entry["kind"] == "done"
                    if entry["kind"] == "blocked":
                        attempt["question"] = accepted["question"]
                    self.record["ledger_entries"] += 1
                    self._event("progress_accepted", seq=entry["seq"], kind=entry["kind"], attempt=attempt["n"])
                except _RejectedInput:
                    pass
                except (ValueError, UnicodeError, TypeError, RecursionError) as exc:
                    if not validating:
                        raise
                    self._reject(exc.code if isinstance(exc, SessionError) else "invalid_json" if isinstance(exc, (json.JSONDecodeError, UnicodeError, RecursionError)) else "invalid_entry")

        return len(data)

    def _drain(self):
        # The group must be confirmed gone before taking this single size snapshot.
        attempt = self.record["attempts"][-1]
        if attempt.get("pgid") and not attempt.get("group_gone"):
            return
        limits = self.spec["limits"]
        remaining = limits.get("max_drain_bytes", MAX_DRAIN_BYTES)
        deadline = time.monotonic() + limits.get("max_drain_seconds", MAX_DRAIN_SECONDS)
        try:
            result = self._read_workspace(".swarm/session/progress.jsonl", kind="progress",
                                          missing_ok=True, limit=0, deadline=deadline)
        except _RejectedInput:
            return
        if result is None:
            return
        end = result[1].st_size
        while remaining > 0 and time.monotonic() < deadline:
            offset = attempt["progress_offset"]
            if offset >= end:
                break
            self._renew(time.time())
            if attempt["ended_at_utc"] is not None:
                return
            count = self._ingest(time.time(), limit=min(MAX_EXCHANGE_BYTES, remaining, end - offset), deadline=deadline)
            remaining -= count
            if attempt["progress_offset"] <= offset:
                break  # Missing/hostile file or an unfinished final line; never spin.
        unread = max(0, end - attempt["progress_offset"])
        if unread and (remaining <= 0 or time.monotonic() >= deadline):
            self._reject("progress_drain_budget_exhausted", bytes_left_unread=unread)

    def _enforcement(self):
        limits = self.record["envelope"]
        required = [metric for limit, metric in (("max_tokens", "total_tokens"), ("max_spend_usd", "cost_usd"))
                    if limits[limit] is not None]
        attempts = self.record["attempts"]
        verified = bool(attempts) and all(all(k in a["usage"] for k in required) for a in attempts)
        limits["enforcement"] = "enforced" if required and verified else "unverifiable" if required else "not_enforced"

    def _usage(self):
        try:
            if self.spec["profile"]["usage_source"] == "none":
                return
            attempt = self.record["attempts"][-1]
            result = self._read_workspace(".swarm/session/usage.json", kind="usage", missing_ok=True)
            if result is None:
                return
            data, _ = result
            fingerprint = hashlib.sha256(data).hexdigest()
            if fingerprint == attempt.get("usage_fingerprint"):
                return
            attempt["usage_fingerprint"] = fingerprint
            try:
                reported = json.loads(data)
            except (ValueError, UnicodeError, RecursionError):
                raise SessionError("usage_invalid_json")
            if not isinstance(reported, dict):
                raise SessionError("usage_invalid_entry")
            values = {}
            for key in USAGE_KEYS:
                if key not in reported or reported[key] is None:
                    continue
                value = reported[key]
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise SessionError("usage_invalid_number")
                if not math.isfinite(value) or not 0 <= value <= MAX_USAGE_NUMBER:
                    raise SessionError("usage_number_out_of_range")
                if key != "cost_usd" and type(value) is not int:
                    raise SessionError("usage_invalid_number")
                values[key] = max(value, attempt["usage"].get(key, 0))
            attempt["usage"].update(values)
            if "input_tokens" in attempt["usage"] and "output_tokens" in attempt["usage"]:
                attempt["usage"]["total_tokens"] = max(attempt["usage"].get("total_tokens", 0), attempt["usage"]["input_tokens"] + attempt["usage"]["output_tokens"])
            for key in ("resolved_model", "resolved_effort"):
                if isinstance(reported.get(key), str):
                    value = reported[key]
                    truncated = len(value) > MAX_REPORTED_STRING
                    self.record["binding"][key] = value[:MAX_REPORTED_STRING - len("[truncated]")] + "[truncated]" if truncated else value
                    self.record["binding"][key + "_truncated"] = truncated
            binding = self.record["binding"]
            binding["resolved_source"] = "tool_reported" if binding["resolved_model"] is not None or binding["resolved_effort"] is not None else "unavailable"
            totals = self.record["usage"]
            for key in USAGE_KEYS:
                values = [a["usage"][key] for a in self.record["attempts"] if key in a["usage"]]
                totals[key] = sum(values) if values else None
            totals["source"] = "exchange_file" if any(v is not None for k, v in totals.items() if k in USAGE_KEYS) else "unavailable"
        except _RejectedInput:
            pass
        except ArithmeticError as exc:
            self._reject("usage_number_out_of_range", exception_class=type(exc).__name__)
        except SessionError as exc:
            self._reject(exc.code)
        finally:
            self._enforcement()

    def _breach(self):
        return any(self.record["envelope"][limit] is not None and self.record["usage"][metric] is not None and
                   self.record["usage"][metric] > self.record["envelope"][limit]
                   for limit, metric in (("max_tokens", "total_tokens"), ("max_spend_usd", "cost_usd")))

    @_supervised
    def poll(self, now=None):
        self._produced = []
        return self._poll(now)

    def _poll(self, now=None):
        if self.record["state"] != "running":
            return []
        now = _time(now)
        attempt = self.record["attempts"][-1]
        if attempt.get("pending_stop"):
            self._stop(**attempt["pending_stop"])
            return list(self._produced)
        members = _inspect(process_control.group_members, attempt["pgid"]) if attempt.get("pgid") else []
        recorded = attempt.get("group_identities", []) + [attempt.get("process_started")]
        if process_control.recognized(members, recorded):
            attempt["group_identities"] = [m for m in members if m.get("start") is not None]
        changed = False
        for path in (self._attempt_dir() / "stdout.log", self._attempt_dir() / "stderr.log"):
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                size = 0
            if size > attempt["sizes"].get(str(path), 0):
                attempt["last_activity"] = now
                changed = True
            attempt["sizes"][str(path)] = size
        self._ingest(now)
        self._usage()
        if self._breach():
            self._stop("envelope_breached", "envelope_breached", escalation={
                "reason": "envelope_breached", "escalation_class": "budget_breach"})
        elif attempt["question"]:
            self._stop("blocked", "blocked", escalation={"reason": "blocked",
                "escalation_class": "blocked_with_human", "question": attempt["question"]})
        else:
            try:
                rc = self._exits.get_nowait()
            except queue.Empty:
                rc = (_inspect(process_control.child_exit, self._process, nohang=True)
                      if self._process is not None and self._process.pid and self._process.returncode is None
                      else self._process.returncode if self._process is not None else None)
            if rc is not None:
                self.handle_exit(rc)
            else:
                self._renew(now)
                if self.record["state"] == "running":
                    limits = self.spec["limits"]
                    clock = "activity" if now - attempt["last_activity"] >= limits["stall_after_seconds"] else (
                        "checkpoint" if limits["checkpoint_due_seconds"] is not None and now - attempt["last_progress"] >= limits["checkpoint_due_seconds"] else None)
                    maximum = self.spec["profile"].get("max_attempt_seconds")
                    if clock:
                        self._stop("stalled", clock + "_clock", escalation={"reason": "stalled", "clock": clock})
                    elif maximum is not None and now - attempt["started_at"] >= maximum:
                        self._stop("interrupted", "max_attempt_seconds")
        attempt["scan_delay"] = 0.02 if changed else min(0.25, attempt["scan_delay"] * 1.5)
        attempt["scan_at"] = now + attempt["scan_delay"]
        self._save()
        return list(self._produced)

    def next_deadline(self):
        if self.record["state"] != "running":
            return None
        attempt = self.record["attempts"][-1]
        limits = self.spec["limits"]
        deadlines = [attempt["scan_at"], attempt["last_activity"] + limits["stall_after_seconds"]]
        if limits["checkpoint_due_seconds"] is not None:
            deadlines.append(attempt["last_progress"] + limits["checkpoint_due_seconds"])
        if self.record["lease"]["held"]:
            deadlines.append(self.record["lease"]["renew_at"])
        if self.spec["profile"].get("max_attempt_seconds") is not None:
            deadlines.append(attempt["started_at"] + self.spec["profile"]["max_attempt_seconds"])
        return min(deadlines)

    def _kill_group(self, *, emergency=False):
        try:
            self._kill_group_checked(emergency=emergency)
        except BaseException:
            # The child handle remains authority over the direct child when
            # inspection is unavailable. Retain the lease for an unconfirmed group.
            if self._process is not None and self._process.returncode is None:
                try:
                    process_control.child_exit(self._process, nohang=True)
                    os.kill(self._process.pid, signal.SIGKILL)
                except (OSError, process_control.ProcessControlError):
                    pass
            raise

    def _kill_group_checked(self, *, emergency=False):
        attempt = self.record["attempts"][-1]
        pgid = attempt["pgid"]
        if not pgid:
            return
        members = _inspect(process_control.group_members, pgid)
        recorded = attempt.get("group_identities", []) + [attempt["process_started"]]
        if process_control.recognized(members, recorded):
            attempt["group_identities"] = [m for m in members if m.get("start") is not None]
        hook_failed = False
        profile = self.spec["profile"]
        if not emergency and profile.get("terminate_argv") and not _inspect(process_control.group_gone, pgid):
            substitutions = {"python": sys.executable, "workspace": str(self.workspace), "exchange_dir": str(self.exchange_dir),
                             "brief_path": str(self.exchange_dir / "brief.md"), "resume_path": str(self.exchange_dir / "resume.json"),
                             "program_id": self.record["program_id"], "node_id": self.record["node_id"],
                             "family": self.spec["binding"]["family"], "effort": self.spec["binding"]["effort"]}
            try:
                hook = _launch([a.format_map(substitutions) for a in profile["terminate_argv"]], self.workspace, {}, subprocess.DEVNULL,
                               self._attempt_dir() / "terminate.stdout.log", self._attempt_dir() / "terminate.stderr.log")
                expected = _inspect(process_control.group_members, hook.pid)
                try:
                    hook.wait(timeout=self.spec["limits"]["term_grace_seconds"])
                except subprocess.TimeoutExpired:
                    pass
                _inspect(process_control.terminate_group, hook.pid, expected,
                         self.spec["limits"]["term_grace_seconds"], 5)
                hook.wait(timeout=35)
            except (OSError, subprocess.TimeoutExpired):
                hook_failed = True
        result = _inspect(process_control.terminate_group, pgid,
                          attempt.get("group_identities", []) + [attempt["process_started"]],
                          self.spec["limits"]["term_grace_seconds"], 5, owned_child=self._process)
        attempt["group_gone"] = result["group_gone"]
        if self._process is not None:
            # Waiter observes WNOWAIT; only the caller reaps after group cleanup.
            if self._thread is not None:
                self._thread.join(timeout=35)
            self._process.wait(timeout=35)
        if result["signals"]:
            attempt["supervisor_signal"] = result["signals"][-1]
        if hook_failed:
            try:
                self._event("termination_hook_failed")
            except Exception:
                pass

    def _snapshot(self):
        expected = self.record["attempts"][-1].get("exchange_hashes", {})
        deadline = time.monotonic() + self.spec["limits"].get("max_drain_seconds", MAX_DRAIN_SECONDS)
        for name in EXCHANGE_NAMES:
            try:
                result = self._read_workspace(".swarm/session/" + name, kind="snapshot", missing_ok=name not in expected, deadline=deadline)
                if result is None:
                    continue
                data, _ = result
                if name in expected and hashlib.sha256(data).hexdigest() != expected[name]:
                    self._reject("exchange_content_changed", exchange_file=name)
                    continue
                (self._attempt_dir() / name).write_bytes(data)
            except _RejectedInput:
                pass

    def _input_error(self, exc, *, state="failed", reason="supervisor_input_error", rc=None):
        """Kill and wait before any fallible write; never rewrite a settled attempt."""
        attempt = self.record["attempts"][-1] if self.record["attempts"] else None
        cleanup_error = None
        if attempt and attempt["ended_at_utc"] is None and not self._owns_attempt:
            # A refused takeover cannot kill, journal over, or settle another holder's open attempt.
            return
        if attempt and attempt["ended_at_utc"] is None and not attempt.get("group_gone") and (
                self._process is not None or getattr(self, "_orphan_confirmed", False)):
            try:
                self._kill_group(emergency=True)
                if self._process is not None:
                    rc = self._process.wait(timeout=5)
            except BaseException as cleanup:
                cleanup_error = cleanup
        try:
            self._reject("supervisor_input_error", exception_class=type(exc).__name__)
            if cleanup_error is not None:
                self._event("supervisor_cleanup_error", exception_class=type(cleanup_error).__name__)
        except BaseException:
            pass
        if attempt and attempt["ended_at_utc"] is None:
            attempt["input_error"] = type(exc).__name__
            pending = attempt.get("pending_stop")
            if pending:
                state, reason = pending["state"], pending["reason"]
            if cleanup_error is not None:
                try:
                    self._save()
                except BaseException:
                    pass
                return
            if pending and pending.get("escalation"):
                try:
                    self._pending_escalation(pending)
                except BaseException:
                    pass
            for obligation in self.record["obligations"]:
                obligation.update(met=False, sha256=None)
            try:
                self._settle(state, reason, rc)
            except BaseException:
                pass
        elif attempt and (not attempt.get("pgid") or attempt.get("group_gone")):
            try:
                self.release()
            except Exception:
                pass

    def _finish(self, state, reason, rc):
        attempt = self.record["attempts"][-1]
        if attempt["ended_at_utc"] is not None:
            return
        try:
            surviving, _ = self._surviving()
        except Exception as exc:
            self._input_error(exc, state=state if state in {"stalled", "blocked", "envelope_breached", "lease_lost"} else "failed",
                              reason=reason if state in {"stalled", "blocked", "envelope_breached", "lease_lost"} else "supervisor_input_error", rc=rc)
            raise
        for obligation in self.record["obligations"]:
            match = next((c for c in surviving if c["artifact_id"] == obligation["artifact_id"] and c["path"] == obligation["path"]), None)
            obligation.update(met=match is not None, sha256=match["sha256"] if match else None)
        if state == "complete" and not all(o["met"] for o in self.record["obligations"]):
            state = reason = "incomplete"
        try:
            self._snapshot()
        except Exception as exc:
            self._input_error(exc, state=state if state in {"stalled", "blocked", "envelope_breached", "lease_lost"} else "failed",
                              reason=reason if state in {"stalled", "blocked", "envelope_breached", "lease_lost"} else "supervisor_input_error", rc=rc)
            raise
        self._settle(state, reason, rc)

    def _settle(self, state, reason, rc):
        if not self.record["attempts"] or self.record["attempts"][-1]["ended_at_utc"] is not None:
            return
        self._enforcement()
        self.record.update(state=state, ended_at_utc=_stamp())
        if self.record["attempts"]:
            attempt = self.record["attempts"][-1]
            attempt.update(ended_at_utc=_stamp(), returncode=rc, signal=-rc if rc is not None and rc < 0 else None, end_reason=reason)
            _atomic(self._attempt_dir() / "exit.json", {k: attempt.get(k) for k in ("returncode", "signal", "supervisor_signal", "end_reason", "ended_at_utc", "group_gone")})
        self._save()
        self._event("attempt_ended", state=state, reason=reason, returncode=rc)
        if not attempt.get("pgid") or attempt.get("group_gone"):
            self.release()

    def _pending_escalation(self, pending):
        if pending.get("escalation"):
            self._escalate(**pending["escalation"])
            pending.pop("escalation")

    def _stop(self, state, reason, escalation=None):
        pending = {"state": state, "reason": reason}
        if escalation:
            pending["escalation"] = escalation
        self.record["attempts"][-1]["pending_stop"] = pending
        self._kill_group()
        rc = None
        if self._process is not None:
            rc = self._process.wait(timeout=5)
        self._drain()
        self._usage()
        self._pending_escalation(pending)
        self._finish(state, reason, rc)

    @_supervised
    def terminate(self, reason):
        if self.record["state"] == "running":
            self._stop("interrupted", reason)
        return self.record

    @_supervised
    def handle_exit(self, returncode):
        return self._handle_exit(returncode)

    def _handle_exit(self, returncode):
        if self.record["state"] != "running":
            return self.record
        attempt = self.record["attempts"][-1]
        self._kill_group()  # A successful parent must not leave background descendants running.
        self._drain()
        self._usage()
        pending = attempt.get("pending_stop")
        if pending:
            self._pending_escalation(pending)
            self._finish(pending["state"], pending["reason"], returncode)
            return self.record
        if self._breach():
            self._escalate("envelope_breached", "budget_breach")
            state = "envelope_breached"
        elif attempt["question"]:
            self._escalate("blocked", "blocked_with_human", question=attempt["question"])
            state = "blocked"
        elif returncode < 0:
            state = "interrupted"
        elif returncode != 0:
            state = "failed"
        else:
            state = "complete" if attempt["done"] else "incomplete"
        self._finish(state, state, returncode)
        return self.record

    @_supervised
    def resume(self, *, operator_note=None, envelope=None):
        state = self.record["state"]
        if state not in {"failed", "interrupted", "incomplete", "stalled", "blocked", "envelope_breached"}:
            raise SessionError("invalid_state")
        if len(self.record["attempts"]) >= self.spec["limits"]["max_attempts"]:
            raise SessionError("attempts_exhausted")
        for attempt in self.record["attempts"]:
            if attempt.get("pgid") and not attempt.get("group_gone"):
                local = attempt.get("host", self.record["supervisor"]["host"]) == socket.gethostname()
                if not local or not _inspect(process_control.group_gone, attempt["pgid"]):
                    raise SessionError("process_group_not_gone")
                attempt["group_gone"] = True
        if state in {"stalled", "blocked"} and not (isinstance(operator_note, str) and operator_note.strip()):
            raise SessionError("operator_note_required")
        if envelope is not None:
            for limit in ("max_tokens", "max_spend_usd"):
                if envelope.get(limit) is not None and not (envelope[limit] == 0 or _positive(envelope[limit])):
                    raise SessionError("invalid_spec", limit)
            if self.spec.get("strict") and self.spec["profile"]["usage_source"] == "none" and any(
                    envelope.get(k) is not None for k in ("max_tokens", "max_spend_usd")):
                raise SessionError("envelope_unenforceable")
        candidate = envelope if envelope is not None else self.record["envelope"]
        if state == "envelope_breached" and (envelope is None or any(
            candidate.get(limit) is not None and self.record["usage"][metric] is not None and candidate[limit] <= self.record["usage"][metric]
            for limit, metric in (("max_tokens", "total_tokens"), ("max_spend_usd", "cost_usd")))):
            raise SessionError("envelope_exhausted")
        if self.spec.get("lease") and not self.record["lease"]["held"]:
            self._acquire()
        self._renew(time.time(), force=True)
        self._repair_ledger_tail()
        if envelope is not None:
            self.record["envelope"].update({k: envelope.get(k) for k in ("max_tokens", "max_spend_usd")})
            self.spec["envelope"] = envelope
        self._enforcement()
        try:
            if self.record["attempts"]:
                self._ingest(time.time())  # Includes final complete lines after an external signal.
            surviving, lost = self._surviving()
        except Exception as exc:
            self._input_error(exc)
            if isinstance(exc, SessionError):
                raise
            raise SessionError("supervisor_input_error") from exc
        ledger = self.ledger()
        lost_steps = {c["step"] for c in lost}
        steps = list(dict.fromkeys(e["step"] for e in ledger if e["kind"] in {"step_done", "checkpoint"} and e["step"] not in lost_steps))
        payload = {"attempt": len(self.record["attempts"]) + 1, "steps_done": steps,
                   "last_summary": ledger[-1]["summary"] if ledger else None, "checkpoints": surviving, "lost": lost}
        if operator_note:
            self._event("operator_resume", operator_note=operator_note)
        self._event("session_resumed", lost=lost, steps_done=steps)
        # Join before draining: a settled process's callback may still be en route.
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._exits = queue.Queue()
        return self._start(payload)

    @_supervised
    def recover(self):
        if self.record["state"] != "running":
            raise SessionError("invalid_state")
        supervisor = self.record["supervisor"]
        attempt = self.record["attempts"][-1]
        attempt.setdefault("host", supervisor["host"])
        local = supervisor["host"] == socket.gethostname()
        try:
            current_supervisor = _inspect(process_control.identity, supervisor["pid"]) if local else None
        except SessionError as exc:
            if exc.code != "process_inspection_unavailable" or exc.detail != "permission denied":
                raise
            current_supervisor = {"inspectable": False}
        recorded_supervisor = supervisor["process_started"]
        dead = local and (current_supervisor is None or
                          (current_supervisor.get("inspectable") is not False and
                           isinstance(recorded_supervisor, dict) and recorded_supervisor.get("start") is not None and any(
                               current_supervisor.get(key) != recorded_supervisor.get(key)
                               for key in ("platform", "pid", "start"))))
        # A live/unverifiable local supervisor cannot be displaced just because a record is old.
        if not dead:
            if not self.spec.get("lease"):
                raise SessionError("lease_held")
            repo, remote, key = self._lease_args()
            current = read_claims(repo, remote).get(key)
            if current is None or not current.expired(now=dt.datetime.now(dt.timezone.utc)):
                raise SessionError("lease_held")
        self._acquire(takeover=True, dead=dead)
        self._owns_attempt = True
        members = _inspect(process_control.group_members, attempt["pgid"]) if local and attempt.get("pgid") else []
        self._orphan_confirmed = local and process_control.recognized(
            members, attempt.get("group_identities", []) + [attempt["process_started"]])
        if self._orphan_confirmed:
            self._kill_group()
        else:
            if local and attempt.get("pgid") and _inspect(process_control.group_gone, attempt["pgid"]):
                attempt["group_gone"] = True
            self._event("orphan_process_unconfirmed", pid=attempt["pid"])
        self._repair_ledger_tail()
        self._drain()
        self._usage()
        self.record["supervisor"].update(host=socket.gethostname(), pid=os.getpid(), process_started=_inspect(process_control.identity, os.getpid()))
        self._finish("interrupted", "supervisor_lost", None)
        return self.record


@_supervised
def run_to_completion(session):
    if session.record["state"] == "created":
        session.start()
    while session.record["state"] == "running":
        session._wake.clear()
        session.poll()
        deadline = session.next_deadline()
        if deadline is not None:
            session._wake.wait(max(0, deadline - time.time()))
    return session.record


def export_redacted(record, replacements):
    record = copy.deepcopy(record)
    pairs = dict(replacements)
    for key, replacement in (("state_dir", "<state_dir>"), ("workspace", "<workspace>")):
        if record.get(key):
            pairs.setdefault(record[key], replacement)
            unresolved = record.get("unresolved_roots", {}).get(key)
            if unresolved:
                pairs.setdefault(unresolved, replacement)
    pairs.setdefault(str(Path.home()), "<home>")
    # Include aliases seen in nested fields, including records made before roots
    # were retained. On macOS /var and /private/var resolve to the same tree.
    def aliases(value):
        if isinstance(value, str):
            for token in re.findall(r"/[^\s\"'<>]+", value):
                for root, replacement in list(pairs.items()):
                    root = str(root)
                    if token == root or token.startswith(root.rstrip("/") + "/"):
                        continue
                    for ancestor in (Path(token), *Path(token).parents):
                        try:
                            if ancestor.resolve() == Path(root).resolve():
                                pairs.setdefault(str(ancestor), replacement)
                                break
                        except (RuntimeError, OSError, ValueError, UnicodeError):
                            pass
        elif isinstance(value, list):
            for item in value:
                aliases(item)
        elif isinstance(value, dict):
            for item in value.values():
                aliases(item)
    spec = record.get("spec", {})
    aliases(record.get("unresolved_roots", {}))
    aliases((spec.get("lease") or {}).get("repo"))
    aliases(spec.get("confinement_evidence"))
    aliases([item.get("path") for item in spec.get("inputs", [])])
    pairs = sorted(((str(k), str(v)) for k, v in pairs.items() if str(k)), key=lambda p: len(p[0]), reverse=True)
    def redact(value):
        if isinstance(value, str):
            for before, after in pairs:
                value = value.replace(before, after)
            return value
        if isinstance(value, list):
            return [redact(x) for x in value]
        if isinstance(value, dict):
            return {redact(k): redact(v) for k, v in value.items()}
        return value
    return redact(record)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "resume", "recover", "status", "ledger", "export"):
        sub = subs.add_parser(name)
        sub.add_argument("--state-dir", required=True, type=Path)
        if name == "run":
            sub.add_argument("--spec", required=True, type=Path)
        else:
            sub.add_argument("--session-id", required=True)
        if name == "resume":
            sub.add_argument("--operator-note")
            sub.add_argument("--envelope", type=Path)
        if name == "export":
            sub.add_argument("--redacted", required=True, action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            session = Session.create(json.loads(args.spec.read_text()), args.state_dir)
            print(json.dumps({"session_id": session.session_id}), flush=True)
            value = run_to_completion(session)
        else:
            session = Session.load(args.state_dir, args.session_id)
            if args.command == "resume":
                session.resume(operator_note=args.operator_note, envelope=json.loads(args.envelope.read_text()) if args.envelope else None)
                value = run_to_completion(session)
            elif args.command == "recover":
                value = session.recover()
            elif args.command == "ledger":
                value = session.ledger()
            elif args.command == "export":
                value = export_redacted(session.record, {})
            else:
                value = session.record
        print(json.dumps(value, sort_keys=True), flush=True)
        return 0
    except SessionError as exc:
        print(json.dumps({"code": exc.code, "detail": exc.detail}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
