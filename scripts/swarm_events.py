"""Durable event journal and offline escalation delivery for the swarm runtime."""

from __future__ import annotations

import datetime as dt
from contextvars import ContextVar
from contextlib import contextmanager
import hashlib
import json
import os
import re
from pathlib import Path
import shlex
import subprocess
import time
import uuid
from typing import Callable


EVENT_SCHEMA_VERSION = "research_swarm.event.v1"
EVENT_JOURNAL_PATH = Path("reports/status/events/events.jsonl")
BINDING_DIRECTORY = Path("reports/status/binding")
# Seeded-defect drills write here, NOT to the compliance journal above.  The
# disclosure/compliance surface consumes only EVENT_JOURNAL_PATH, so rehearsal
# drill events can never pollute a released artifact's provenance.  This path is
# gitignored: running drills must never dirty the committed tree.
DRILL_JOURNAL_PATH = Path("reports/status/drills/drill_events.jsonl")
DEFAULT_ESCALATION_SINK = {
    "type": "file",
    "target": "reports/status/events/escalations.jsonl",
}

# §5.4's standing human-escalation channel.  The operator runbook is checked
# against this registry so adding a class cannot silently omit its playbook.
ESCALATION_CLASSES = (
    "judge_disagreement",
    "budget_breach",
    "blocked_with_human",
    "unsatisfiable_constraints",
    "hypothesis_task_retirement",
    "binding_change",
    "advisory_requires_owner",
    "merge_state_mismatch",
)

CONTAINS_MOCK_SCIENCE = ContextVar("contains_mock_science", default=False)
_CLI_VERSIONS: dict[str, str] = {}
BINDING_ROLES = ("planner", "referee", "integrity_audit")
BINDING_FIELDS = (
    "alias", "primary_model", "effort", "cli_version", "instruction_sha256s",
)

MOCK_SCIENCE_ENV = "SWARM_CONTAINS_MOCK_SCIENCE"


def contains_mock_science() -> bool:
    return CONTAINS_MOCK_SCIENCE.get() or os.environ.get(MOCK_SCIENCE_ENV) == "1"


@contextmanager
def mock_science_scope(enabled: bool):
    previous = os.environ.get(MOCK_SCIENCE_ENV)
    token = CONTAINS_MOCK_SCIENCE.set(contains_mock_science() or enabled)
    if CONTAINS_MOCK_SCIENCE.get():
        os.environ[MOCK_SCIENCE_ENV] = "1"
    try:
        yield
    finally:
        CONTAINS_MOCK_SCIENCE.reset(token)
        if previous is None:
            os.environ.pop(MOCK_SCIENCE_ENV, None)
        else:
            os.environ[MOCK_SCIENCE_ENV] = previous


def model_config_failures(framework: dict, config: dict) -> list[str]:
    """Validate Claude routing against declarations, never version pins."""
    raw_backend = config.get("backend")
    backend = raw_backend.strip().casefold() if isinstance(raw_backend, str) else None
    failures = [] if raw_backend == backend and backend else ["backend_not_canonical"]
    if backend != "claude":
        return failures
    families = framework.get("model_families", {})
    aliases = families.get("claude") if isinstance(families, dict) else None
    if (
        not isinstance(aliases, list) or not aliases
        or any(not isinstance(alias, str) or not alias or any(c.isdigit() or c == "." for c in alias) for alias in aliases)
    ):
        failures.append("model_families_invalid")
        aliases = []
    model = config.get("model")
    if not isinstance(model, str) or model not in aliases or any(c.isdigit() or c == "." for c in model):
        failures.append("model_not_declared_alias")
    efforts = framework.get("effort_levels")
    if not isinstance(efforts, list) or not efforts or any(not isinstance(item, str) or not item for item in efforts):
        failures.append("effort_levels_invalid")
        efforts = []
    if "effort" in config and config["effort"] not in efforts:
        failures.append("effort_not_declared")
    return failures


def claude_model_args(framework: dict, config: dict) -> list[str]:
    failures = model_config_failures(framework, config)
    if failures:
        raise ValueError("executor_routing_invalid:" + ",".join(failures))
    args = ["--model", config["model"]]
    if "effort" in config:
        args.extend(["--effort", config["effort"]])
    return args


def primary_checkout(repo: Path) -> Path:
    """Linked worktrees share the primary checkout's program binding ledger."""
    repo = repo.resolve()
    if (repo / ".git").is_file():
        # The first worktree record is git's primary checkout, regardless of
        # which linked checkout issued this command (including detached ones).
        cp = subprocess.run(["git", "worktree", "list", "--porcelain"], cwd=repo,
                            capture_output=True, text=True, check=True,
                            env={key: value for key, value in os.environ.items()
                                 if key in {"PATH", "HOME", MOCK_SCIENCE_ENV}})
        first = next(iter(cp.stdout.splitlines()), "")
        if not first.startswith("worktree "):
            raise ValueError("binding_primary_checkout_unavailable")
        return Path(first.removeprefix("worktree ")).resolve()
    return repo


def _binding_path(repo: Path, role: str) -> Path:
    if role not in BINDING_ROLES:
        raise ValueError(f"binding_role_invalid:{role}")
    return primary_checkout(repo) / BINDING_DIRECTORY / f"{role}.json"


def is_kernel_runtime_path(repo: Path, path: str) -> bool:
    """Machine-local state in the primary checkout, never merge content."""
    if path.startswith(BINDING_DIRECTORY.as_posix() + "/") or path == EVENT_JOURNAL_PATH.as_posix():
        return True
    sink = escalation_sink_config(repo)
    if sink.get("type") == "file":
        try:
            target = (repo / str(sink["target"])).resolve().relative_to(repo.resolve())
        except (KeyError, ValueError):
            return False
        return path == target.as_posix()
    return False


def _write_binding(path: Path, record: dict) -> None:
    from swarm import _redact_host_paths
    record = _redact_host_paths(record, path.parents[len(BINDING_DIRECTORY.parts)])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def binding_digest(binding: dict) -> str:
    return hashlib.sha256(_compact_json(binding).encode("utf-8")).hexdigest()


def pending_bindings(repo: Path) -> dict:
    pending = {}
    for role in BINDING_ROLES:
        path = _binding_path(repo, role)
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(record.get("pending_binding"), dict):
                pending[role] = {"binding": record["pending_binding"],
                                 "digest": binding_digest(record["pending_binding"])}
    return pending


def _complete_binding(binding: object) -> bool:
    return (
        isinstance(binding, dict) and all(field in binding for field in BINDING_FIELDS)
        and all(isinstance(binding[field], str) and binding[field]
                for field in ("alias", "primary_model", "cli_version"))
        and (binding["effort"] is None or isinstance(binding["effort"], str))
        and isinstance(binding["instruction_sha256s"], dict)
    )


def _journaled_binding(repo: Path, role: str) -> tuple[bool, dict | None]:
    """Failed invocations neither establish a baseline nor supply recovery bytes."""
    events, _ = read_events(repo)
    existed = False
    latest = None
    for event in events:
        if (event.get("role") == role
                and event.get("event") in {"binding_accepted", "binding_drift", "binding_restored"}):
            existed = True
        if (event.get("event") == f"{role}_invocation"
                and "error" in event and event["error"] is None
                and _complete_binding(event.get("binding"))):
            existed = True
            latest = {field: event["binding"][field] for field in BINDING_FIELDS}
    return existed, latest


def missing_bindings(repo: Path) -> dict:
    repo = primary_checkout(repo)
    missing = {}
    for role in BINDING_ROLES:
        if not _binding_path(repo, role).exists():
            existed, binding = _journaled_binding(repo, role)
            if existed:
                missing[role] = {"binding": binding,
                                 "digest": binding_digest(binding) if binding is not None else None}
    return missing


def restore_binding(repo: Path, role: str, reason: str, accepted_by: str, digest: str) -> dict:
    if not reason.strip() or not accepted_by.strip():
        raise ValueError("binding_acceptance_reason_and_actor_required")
    repo = primary_checkout(repo)
    path = _binding_path(repo, role)
    if path.exists():
        raise ValueError(f"binding_restore_record_exists:{role}")
    _, binding = _journaled_binding(repo, role)
    if binding is None:
        raise ValueError(f"binding_restore_unavailable:{role}")
    if binding_digest(binding) != digest:
        raise ValueError(f"binding_restore_digest_mismatch:{role}")
    restoration = {"reason": reason, "accepted_by": accepted_by,
                   "accepted_at_utc": _utc_now_iso(), "digest": digest}
    append_event(repo, {"event": "binding_restored", "role": role,
                        "binding": binding, **restoration})
    _write_binding(path, {"role": role, **binding, "restoration": restoration})
    return binding


def check_binding(repo: Path, role: str, binding: dict, *, preflight: bool = False) -> None:
    repo = primary_checkout(repo)
    path = _binding_path(repo, role)
    candidate = {field: binding.get(field) for field in BINDING_FIELDS}
    if not path.exists():
        existed, _ = _journaled_binding(repo, role)
        if existed:
            raise ValueError(f"binding_record_missing:{role}")
        if not preflight:
            _write_binding(path, {"role": role, **candidate})
        return
    record = json.loads(path.read_text(encoding="utf-8"))
    fields = tuple(field for field in BINDING_FIELDS if not preflight or field != "primary_model")
    if preflight:
        candidate["primary_model"] = record.get("primary_model")
    if any(record.get(field) != candidate[field] for field in fields):
        digest = binding_digest(candidate)
        _write_binding(path, {**record, "pending_binding": candidate, "pending_binding_digest": digest})
        escalate(repo, {"event": "binding_drift", "escalation_class": "binding_change", "role": role,
                        "previous_binding": {field: record.get(field) for field in BINDING_FIELDS},
                        "binding": candidate, "pending_binding_digest": digest})
        raise ValueError(f"binding_drift:{role}:pending_digest={digest}")
    if not preflight and "pending_binding" in record:
        record.pop("pending_binding")
        record.pop("pending_binding_digest", None)
        _write_binding(path, record)


def accept_binding(repo: Path, role: str, reason: str, accepted_by: str, pending_digest: str) -> dict:
    if not reason.strip() or not accepted_by.strip():
        raise ValueError("binding_acceptance_reason_and_actor_required")
    repo = primary_checkout(repo)
    path = _binding_path(repo, role)
    record = json.loads(path.read_text(encoding="utf-8"))
    candidate = record.get("pending_binding")
    if not isinstance(candidate, dict):
        raise ValueError(f"binding_change_not_pending:{role}")
    if binding_digest(candidate) != pending_digest:
        raise ValueError(f"binding_pending_digest_mismatch:{role}")
    acceptance = {"reason": reason, "accepted_by": accepted_by, "accepted_at_utc": _utc_now_iso(),
                  "pending_binding_digest": pending_digest}
    append_event(repo, {"event": "binding_accepted", "role": role, "previous_binding": {
        field: record.get(field) for field in BINDING_FIELDS}, "binding": candidate, **acceptance})
    _write_binding(path, {"role": role, **candidate, "acceptance": acceptance})
    return candidate


def parse_claude_envelope(stdout: str) -> tuple[str, dict]:
    try:
        envelope = json.loads(stdout)
    except (ValueError, TypeError) as exc:
        raise ValueError("claude_output_not_json") from exc
    if not isinstance(envelope, dict) or not isinstance(envelope.get("result"), str):
        raise ValueError("claude_output_invalid_envelope")
    usage = envelope.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    model_usage = envelope.get("modelUsage")
    model_usage = model_usage if isinstance(model_usage, dict) else {}
    model_fields = ("inputTokens", "cacheCreationInputTokens", "cacheReadInputTokens",
                    "outputTokens", "costUSD", "canonicalModel")
    model_usage = {name: {key: item[key] for key in model_fields if key in item}
                   for name, item in model_usage.items() if isinstance(item, dict)}
    models = set(model_usage)
    if isinstance(envelope.get("model"), str) and envelope["model"]:
        models.add(envelope["model"])
    if not models:
        raise ValueError("claude_resolved_model_missing")

    def number(value):
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else 0

    primary = min(model_usage, key=lambda name: (-number(model_usage[name].get("outputTokens")),
                  -number(model_usage[name].get("costUSD")), name)) if model_usage else envelope["model"]
    output_details = usage.get("output_tokens_details")
    metrics = {
        "resolved_models": sorted(models), "primary_model": primary, "model_usage": model_usage,
        "input_tokens": usage.get("input_tokens"),
        "cache_creation_input_tokens": usage.get("cache_creation_input_tokens"),
        "cache_read_input_tokens": usage.get("cache_read_input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "thinking_tokens": output_details.get("thinking_tokens") if isinstance(output_details, dict) else None,
        "cost_usd": envelope.get("total_cost_usd"),
        "duration_ms": envelope.get("duration_ms"), "duration_api_ms": envelope.get("duration_api_ms"),
        "num_turns": envelope.get("num_turns"), "is_error": envelope.get("is_error") is True,
    }
    for field, model_field in (("input_tokens", "inputTokens"), ("output_tokens", "outputTokens"),
                               ("cache_creation_input_tokens", "cacheCreationInputTokens"),
                               ("cache_read_input_tokens", "cacheReadInputTokens"), ("cost_usd", "costUSD")):
        values = [item.get(model_field) for item in model_usage.values()]
        if metrics[field] is None and values and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
            metrics[field] = sum(values)
    return envelope["result"], metrics


def invoke_claude(
    *, repo: Path, cwd: Path, role: str, argv: list[str], prompt: str,
    env: dict[str, str], timeout: int, instruction_sha256s: dict | None = None,
    rubric_sha256s: dict | None = None,
    before_record: Callable[[], None] | None = None,
) -> tuple[str, dict]:
    """Journal actual CLI telemetry even on failure; never parse stdout as prose."""
    from swarm import _invoke_executor, _host_configuration, _transcript_record, _redact_host_paths, _executor_output_bytes

    binding = {
        "alias": argv[argv.index("--model") + 1],
        "effort": argv[argv.index("--effort") + 1] if "--effort" in argv else None,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "rubric_sha256s": rubric_sha256s or {},
        "instruction_sha256s": instruction_sha256s or {},
        "cli_version": None, "resolved_models": [],
        "input_tokens": None, "output_tokens": None, "cost_usd": None,
    }
    started = time.perf_counter()
    error = None
    returncode = None
    stderr_tail = ""
    raw_output = ""
    timed_out = False
    host_configuration = _host_configuration("claude")
    caught = None
    try:
        repo = primary_checkout(repo)
        env = dict(env)
        if contains_mock_science():
            env[MOCK_SCIENCE_ENV] = "1"
        if argv[0] not in _CLI_VERSIONS:
            version = _invoke_executor(command=[argv[0], "--version"], cwd=cwd, env=env,
                                       timeout_seconds=timeout, merge_stderr=False)
            if version.returncode or not version.stdout.strip():
                raise ValueError("claude_version_unavailable")
            _CLI_VERSIONS[argv[0]] = version.stdout.strip()
        binding["cli_version"] = _CLI_VERSIONS[argv[0]]
        check_binding(repo, role, binding, preflight=True)
        cp = _invoke_executor(command=argv, cwd=cwd, env=env, timeout_seconds=timeout,
                              merge_stderr=False, input_text=prompt)
        returncode = cp.returncode
        raw_output = getattr(cp, "raw_stdout", cp.stdout or "")
        stderr_tail = str(_redact_host_paths(cp.stderr or "", cwd))[-2000:]
        if cp.returncode:
            # Keep allowlisted usage if a failed call supplied an envelope, but
            # never replace its exit diagnostics with a JSON parsing error.
            try:
                _, metrics = parse_claude_envelope(cp.stdout or "")
                binding.update(metrics)
            except ValueError:
                pass
            raise ValueError(f"claude_cli_failed:{cp.returncode}")
        response, metrics = parse_claude_envelope(cp.stdout or "")
        binding.update(metrics)
        if binding.get("is_error"):
            raise ValueError("claude_result_error")
        if before_record is not None:
            before_record()
            before_record = None
        check_binding(repo, role, binding)
        return response, binding
    except Exception as exc:
        caught = exc
        error = str(exc)
        if isinstance(exc, subprocess.TimeoutExpired):
            timed_out = True
            returncode = -9
            raw_output = exc.stdout or ""
            stderr_tail = str(_redact_host_paths(_executor_output_bytes(exc.stderr).decode("utf-8", errors="replace"), cwd))[-2000:]
        raise
    finally:
        if before_record is not None:
            before_record()
        binding["wall_clock_seconds"] = round(time.perf_counter() - started, 3)
        binding["host_configuration"] = host_configuration
        binding["transcript"] = _transcript_record(repo, f"{role}_{uuid.uuid4().hex}", raw_output)
        binding["returncode"] = returncode
        binding["timed_out"] = timed_out
        binding["stderr_tail"] = stderr_tail
        if caught is not None:
            caught.call_record = binding
        append_event(repo, _redact_host_paths({"event": f"{role}_invocation", "role": role, "backend": "claude",
                            "binding": binding, "error": error, "returncode": returncode, "stderr_tail": stderr_tail,
                            "timed_out": timed_out, "elapsed_seconds": binding["wall_clock_seconds"],
                            "host_configuration": host_configuration, "transcript": binding["transcript"]}, cwd))


def _utc_now_iso() -> str:
    return (
        dt.datetime.now(tz=dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _compact_json(record: dict) -> str:
    return json.dumps(record, separators=(",", ":"), sort_keys=True)


def _append_json_line(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = _compact_json(record) + "\n"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def append_event(
    repo: Path,
    event: dict,
    *,
    actor_session: str | None = None,
    journal_path: Path | None = None,
) -> dict:
    """Append one enriched event to a crash-durable journal.

    Defaults to the compliance journal (``EVENT_JOURNAL_PATH``).  Callers that
    must stay out of the compliance/disclosure surface — the seeded-defect
    drills — pass ``journal_path=DRILL_JOURNAL_PATH`` so their events land in a
    separate ledger the disclosure never reads.
    """
    event_name = event.get("event")
    if not isinstance(event_name, str) or not event_name.strip():
        raise ValueError("event must be a non-empty string")

    record = dict(event)
    if contains_mock_science():
        record["contains_mock_science"] = True
    record["schema_version"] = EVENT_SCHEMA_VERSION
    record["ts_utc"] = _utc_now_iso()
    record["actor_session"] = (
        actor_session if actor_session is not None else event.get("actor_session")
    )
    from swarm import _redact_host_paths
    record = _redact_host_paths(record, Path(repo))
    _append_json_line(Path(repo) / (journal_path or EVENT_JOURNAL_PATH), record)
    return record


def read_events(repo: Path, *, journal_path: Path | None = None) -> tuple[list[dict], int]:
    """Read valid journal records, skipping malformed/torn lines.

    Defaults to the compliance journal; pass ``journal_path=DRILL_JOURNAL_PATH``
    to read the seeded-defect drill ledger.
    """
    path = Path(repo) / (journal_path or EVENT_JOURNAL_PATH)
    if not path.is_file():
        return [], 0

    events: list[dict] = []
    malformed_count = 0
    with open(path, "rb") as handle:
        for raw_line in handle:
            try:
                line = raw_line.decode("utf-8")
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                malformed_count += 1
                continue
            if not isinstance(record, dict):
                malformed_count += 1
                continue
            events.append(record)
    return events, malformed_count


def escalation_sink_config(repo: Path) -> dict:
    """Return the configured offline escalation sink or its file default."""
    path = Path(repo) / "contracts" / "framework.json"
    try:
        framework = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return dict(DEFAULT_ESCALATION_SINK)

    sink = framework.get("escalation_sink") if isinstance(framework, dict) else None
    if not isinstance(sink, dict):
        return dict(DEFAULT_ESCALATION_SINK)
    sink_type = sink.get("type")
    target = sink.get("target")
    if sink_type not in {"file", "command", "webhook"}:
        return dict(DEFAULT_ESCALATION_SINK)
    if not isinstance(target, str) or not target.strip():
        return dict(DEFAULT_ESCALATION_SINK)
    return {"type": sink_type, "target": target}


def escalation_class_of(event: dict) -> str | None:
    """Validate and return an event's human-escalation class, if any.

    Escalations form two tiers.  ``escalation=True`` alone marks an *operational*
    notable event (auto-recovery, refusal, retry) that needs no human playbook.
    An event that additionally carries an ``escalation_class`` is a *human*
    escalation on §5.4's standing channel — every such class MUST be one of the
    registered ``ESCALATION_CLASSES`` (which ``runbook_staleness`` then forces to
    carry a playbook).  A new human-escalation class therefore cannot ship
    without being registered here and documented in the runbook.
    """
    escalation_class = event.get("escalation_class")
    if escalation_class is None:
        return None
    if escalation_class not in ESCALATION_CLASSES:
        raise ValueError(f"unregistered_escalation_class:{escalation_class}")
    return escalation_class


def escalate(
    repo: Path,
    event: dict,
    *,
    actor_session: str | None = None,
) -> dict:
    """Journal an escalation, then deliver it without raising delivery errors."""
    escalation_class_of(event)  # reject an unregistered human-escalation class
    record = append_event(
        Path(repo),
        {**event, "escalation": True},
        actor_session=actor_session,
    )
    sink = escalation_sink_config(Path(repo))
    sink_type = sink["type"]
    target = sink["target"]

    if sink_type == "webhook":
        record["delivery"] = "deferred:webhook"
        return record

    if sink_type == "file":
        try:
            _append_json_line(Path(repo) / target, record)
            record["delivery"] = "delivered:file"
        except OSError as exc:
            record["delivery_error"] = f"{type(exc).__name__}:{exc}"
        return record

    try:
        argv = shlex.split(target)
        if not argv:
            raise ValueError("empty command target")
        completed = subprocess.run(
            argv,
            input=_compact_json(record) + "\n",
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
            shell=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            suffix = f":{detail[:200]}" if detail else ""
            record["delivery_error"] = f"command_exit:{completed.returncode}{suffix}"
        else:
            record["delivery"] = "delivered:command"
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        record["delivery_error"] = f"{type(exc).__name__}:{exc}"
    return record
