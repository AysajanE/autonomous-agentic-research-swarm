#!/usr/bin/env python3.11
"""Run, validate and summarize blind venue reviewer panels (stdlib only)."""
from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
VENUES = ROOT / "contracts/venues"
SCHEMAS = ROOT / "contracts/schemas"
DECISIONS = ("desk_reject", "reject_after_review", "major_revision", "minor_revision", "accept")
PROVIDERS = {"claude": "anthropic", "codex": "openai"}
DEFAULT_TIMEOUT = 3600
ISOLATION = {"claude": "enforced_no_tools", "codex": "audited_read_only_sandbox", "mock": "mock_fixture"}
ROUTING_OVERRIDES = {
    "claude": ("CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY", "ANTHROPIC_BASE_URL"),
    "codex": ("OPENAI_BASE_URL", "OPENAI_API_BASE"),
}


def reject_constant(value):
    raise ValueError(f"non-finite JSON number: {value}")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def finite_number(value) -> bool:
    return type(value) is int or type(value) is float and math.isfinite(value)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def schema_errors(value, schema, document=None, path="$") -> list[str]:
    """The JSON Schema keywords used by the two venue contracts; no dependencies."""
    if schema is True:
        return []
    if schema is False:
        return [f"{path}: forbidden property"]
    document = schema if document is None else document
    if "$ref" in schema:
        target = document
        for part in schema["$ref"].removeprefix("#/").split("/"):
            target = target[part.replace("~1", "/").replace("~0", "~")]
        return schema_errors(value, target, document, path)
    errors = []
    if "oneOf" in schema:
        if sum(not schema_errors(value, child, document, path) for child in schema["oneOf"]) != 1:
            errors.append(f"{path}: oneOf mismatch (backend-specific fields)")
    types = {"object": isinstance(value, dict), "array": isinstance(value, list),
             "string": isinstance(value, str),
             "number": finite_number(value)}
    if "type" in schema and not types[schema["type"]]:
        return errors + [f"{path}: expected {schema['type']}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value outside enum")
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: incorrect constant")
    if isinstance(value, dict):
        errors.extend(f"{path}.{key}: required" for key in schema.get("required", []) if key not in value)
        properties = schema.get("properties", {})
        for key, item in value.items():
            child = properties.get(key, schema.get("additionalProperties", True))
            errors.extend(schema_errors(item, child, document, f"{path}.{key}"))
    if isinstance(value, list):
        for keyword, wrong in (("minItems", len(value) < schema.get("minItems", 0)),
                               ("maxItems", len(value) > schema.get("maxItems", len(value)))):
            if wrong:
                errors.append(f"{path}: {keyword}")
        if schema.get("uniqueItems") and len({json.dumps(x, sort_keys=True) for x in value}) != len(value):
            errors.append(f"{path}: uniqueItems")
        for index, item in enumerate(value):
            errors.extend(schema_errors(item, schema.get("items", True), document, f"{path}[{index}]"))
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errors.append(f"{path}: minLength")
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            errors.append(f"{path}: pattern mismatch")
    if type(value) in (int, float):
        for keyword, wrong in (("minimum", value < schema.get("minimum", -math.inf)),
                               ("maximum", value > schema.get("maximum", math.inf)),
                               ("exclusiveMinimum", value <= schema.get("exclusiveMinimum", -math.inf))):
            if wrong or not finite_number(value):
                errors.append(f"{path}: {keyword} or non-finite number")
    return errors


def validate_plan(plan: dict) -> None:
    errors = schema_errors(plan, read_json(SCHEMAS / "venue_panel_plan_v1.json"))
    if not errors:
        ids = [seat["id"] for seat in plan["seats"]]
        if len(ids) != len(set(ids)):
            errors.append("seat ids must be unique")
        # Python/JSON Schema '$' also matches before a final newline.
        if any("\n" in value for value in [plan["venue"], *ids, *(s["model_alias"] for s in plan["seats"])]):
            errors.append("venue, ids and model aliases must be single-line names")
    if errors:
        raise ValueError("invalid plan: " + "; ".join(errors))


def validate_report(report, role: str | None = None) -> list[str]:
    errors = schema_errors(report, read_json(SCHEMAS / "venue_panel_report_v1.json"))
    if errors:
        return errors
    probabilities = report["decision_probabilities"]
    if abs(math.fsum(probabilities.values()) - 1) > 1e-6:
        errors.append("decision_probabilities must sum to 1 within 1e-6")
    if probabilities[report["decision"]] != max(probabilities.values()):
        errors.append("decision must have the highest probability")
    ids = [concern["id"] for concern in report["concerns"]]
    if len(ids) != len(set(ids)):
        errors.append("concern ids must be unique")
    if not set(report["top_three_concern_ids"]).issubset(ids):
        errors.append("top-three ids must exist in concerns")
    if role is not None and report["role"] != role:
        errors.append("report role differs from assigned role")
    return errors


def checked_texts(venue: str) -> tuple[str, str, dict]:
    manifest = read_json(VENUES / "manifest.json")["sha256"]
    paths = ("reviewer_instructions.md", f"profiles/{venue}.md")
    texts, hashes = [], {}
    for name in paths:
        data = (VENUES / name).read_bytes()
        if manifest.get(name) != sha(data):
            raise ValueError(f"manifest mismatch: {name}")
        texts.append(data.decode("utf-8"))
        hashes["instruction_sha256" if name == paths[0] else "profile_sha256"] = sha(data)
    return *texts, hashes


def build_prompt(instructions: str, profile: str, role: str, document: str) -> str:
    if "{ROLE}" not in instructions or "{VENUE_PROFILE}" not in instructions:
        raise ValueError("instruction text lacks required slots")
    return (instructions.replace("{ROLE}", role).replace("{VENUE_PROFILE}", profile)
            + "\n\n===== THE MANUSCRIPT FOLLOWS =====\n\n" + document)


def claude_argv(alias: str) -> list[str]:
    return ["claude", "-p", "--model", alias, "--tools", "", "--strict-mcp-config",
            "--mcp-config", '{"mcpServers":{}}', "--output-format", "json"]


def codex_argv(cwd: Path, output: Path) -> list[str]:
    return ["codex", "exec", "--sandbox", "read-only", "--skip-git-repo-check", "--json",
            "-o", str(output), "-C", str(cwd), "-"]


def extract_report(text: str):
    blocks = re.findall(r"```json\s*(.*?)```", text, flags=re.DOTALL)
    if len(blocks) != 1:
        raise ValueError("expected exactly one fenced JSON report")
    return json.loads(blocks[0], parse_constant=reject_constant)


def audit_codex(events: str, cwd: Path) -> dict:
    """Conservative shell-path audit, not a proof of arbitrary program behavior."""
    commands, violations, seen = [], [], set()

    def outside(raw: str, base: Path) -> bool:
        path = Path(raw).expanduser()
        return not (path if path.is_absolute() else base / path).resolve().is_relative_to(cwd.resolve())

    def inspect(command: str, base: Path) -> None:
        if not base.resolve().is_relative_to(cwd.resolve()):
            violations.append({"command": command, "path": str(base)})
        # Expansion and embedded programs can hide paths: fail closed for these.
        if any(mark in command for mark in ("$", "`", "<(", ">(", "\n")):
            violations.append({"command": command, "reason": "unresolved shell expansion or multiline command"})
        try:
            lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>()")
            lexer.whitespace_split = True
            tokens = list(lexer)
        except ValueError:
            violations.append({"command": command, "reason": "unparseable shell command"})
            return
        # Inspect every simple command, including those following a nested shell.
        simple = []
        for token in [*tokens, ";"]:
            if re.fullmatch(r"[;&|()]+", token):
                if simple:
                    inspect_simple(simple, base)
                    simple = []
            else:
                simple.append(token)

    def inspect_simple(tokens: list[str], base: Path) -> None:
        command = shlex.join(tokens)
        executable = Path(tokens[0])
        name = executable.name
        shells = ("sh", "bash", "zsh", "dash", "ksh", "fish")
        interpreter = name in (*shells, "node", "nodejs", "perl", "ruby", "php", "lua", "Rscript") or re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", name)
        if interpreter:
            violations.append({"command": command, "reason": "interpreter file access cannot be inferred from shell argv"})
        if name in shells:
            for index, token in enumerate(tokens[1:], 1):
                if re.fullmatch(r"-[a-zA-Z]*c[a-zA-Z]*", token) and index + 1 < len(tokens):
                    inspect(tokens[index + 1], base)
                    break
        if name == "git":
            violations.append({"command": command, "reason": "git invocation exposes repository context"})
        system_dirs = {Path(path).resolve() for path in ("/bin", "/sbin", "/usr/bin", "/usr/sbin")}
        if not (executable.is_absolute() and executable.parent.resolve() in system_dirs) and outside(tokens[0], base):
            violations.append({"command": command, "path": tokens[0]})
        for token in tokens[1:]:
            # Extract attached options/assignments and paths embedded in expressions.
            candidates = [token.split("=", 1)[-1]]
            candidates += re.findall(r"(?<![\w./~-])(?:/|\.\./|~/)[^\s'\";,|&<>]*", token)
            if token.startswith("-") and "/" in token and "=" not in token:
                candidates.append(token[token.index("/"):])
            for candidate in candidates:
                if candidate and not candidate.startswith("-") and outside(candidate, base):
                    violations.append({"command": command, "path": candidate})
        if name in ("cd", "pushd", "source", ".", "eval", "exec"):
            violations.append({"command": command, "reason": "shell context change requires manual audit"})

    def walk(value):
        if isinstance(value, dict):
            kind = value.get("type")
            if kind is not None and kind not in allowed_types:
                violations.append({"item_type": kind, "excerpt": json.dumps(value, sort_keys=True)[:240],
                                   "reason": "unapproved event/item type"})
            if isinstance(value.get("command"), (str, list)):
                command = value["command"]
                command = command if isinstance(command, str) else shlex.join(command)
                key = (json.dumps(value.get("id"), sort_keys=True), command)
                if key not in seen:
                    seen.add(key)
                    commands.append(command)
                    base = Path(value.get("cwd") or cwd)
                    inspect(command, base if base.is_absolute() else cwd / base)
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    lifecycle = {"thread.started", "turn.started", "turn.completed", "turn.failed", "error"}
    item_events = {"item.started", "item.updated", "item.completed"}
    item_types = {"agent_message", "reasoning", "command_execution"}
    allowed_types = lifecycle | item_events | item_types
    for line in events.splitlines():
        try:
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("event must be an object")
            if event.get("type") not in lifecycle | item_events:
                violations.append({"item_type": event.get("type"), "excerpt": line[:240],
                                   "reason": "unapproved event type"})
            if event.get("type") in item_events:
                item = event.get("item")
                if not isinstance(item, dict) or "type" not in item:
                    raise ValueError("item event lacks typed item")
                if item.get("type") not in item_types and item.get("type") in allowed_types:
                    violations.append({"item_type": item["type"], "excerpt": json.dumps(item, sort_keys=True)[:240],
                                       "reason": "lifecycle type used as item"})
                if item.get("type") == "command_execution" and not isinstance(item.get("command"), (str, list)):
                    raise ValueError("command item lacks command")
            walk(event)
        except (ValueError, TypeError):
            violations.append({"reason": "malformed event log"})
    if not events.strip():
        violations.append({"reason": "empty event log"})
    return {"commands_run": commands, "audit_violations": violations, "audit_clean": not violations}


def cli_metadata(value, meta: dict) -> None:
    """Capture model/cost fields when the CLI includes them, otherwise leave null."""
    if isinstance(value, dict):
        for child in value.values():
            cli_metadata(child, meta)
        for key in ("model", "resolved_model"):
            if isinstance(value.get(key), str):
                meta["resolved_models"] = sorted(set(meta["resolved_models"]) | {value[key]})
        if isinstance(value.get("modelUsage"), dict):
            meta["resolved_models"] = sorted(set(meta["resolved_models"]) | value["modelUsage"].keys())
        for key in ("cost_usd", "total_cost_usd"):
            cost = value.get(key)
            if finite_number(cost):
                meta["cost_usd"] = cost
    elif isinstance(value, list):
        for child in value:
            cli_metadata(child, meta)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_event(out_dir: Path, lock: threading.Lock, event: dict) -> None:
    with lock, (out_dir / "invocations.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()


def context_markers(cwd: Path) -> list[str]:
    return [str(parent / name) for parent in (cwd, *cwd.parents)
            for name in (".git", "CLAUDE.md", "AGENTS.md") if (parent / name).exists()]


def run_seat(seat: dict, plan: dict, instructions: str, profile: str, hashes: dict,
             out_dir: Path, lock: threading.Lock) -> dict:
    seat_dir = out_dir / seat["id"]
    seat_dir.mkdir()
    cwd = Path(tempfile.mkdtemp(prefix="")).resolve()
    backend = seat["backend"]
    vendor = seat["vendor"] if backend == "mock" else PROVIDERS[backend]
    meta = {"seat": seat["id"], "role": seat["role"], "backend": backend, "vendor": vendor,
            "model_alias": seat["model_alias"], "resolved_models": [], "cost_usd": None,
            "isolation": ISOLATION[backend], "working_directory": str(cwd),
            "json_parsed": False, "validated": False, "exit_status": None, **hashes}
    if backend != "mock":
        meta["host_configuration"] = "user_level_loaded"
    child_env = os.environ.copy()
    child_env["GIT_CEILING_DIRECTORIES"] = str(cwd.parent)
    routing_overrides = [name for name in ROUTING_OVERRIDES.get(backend, ()) if name in child_env]
    contamination = context_markers(cwd)
    if cwd.is_relative_to(out_dir):
        contamination.append("working directory is inside run output")
    output_name = "events.jsonl" if backend == "codex" else "raw.json"
    meta["raw_output_file"] = output_name
    started = time.monotonic()
    raw, stderr, report_text = b"", b"", ""
    argv = (claude_argv(seat["model_alias"]) if backend == "claude" else
            codex_argv(cwd, seat_dir / "last_message.txt") if backend == "codex" else
            ["mock", "--fixture", seat["fixture"]])
    try:
        document = Path(seat["document"]).read_bytes()
        prompt = build_prompt(instructions, profile, seat["role"], document.decode("utf-8"))
        meta.update(document_sha256=sha(document), prompt_sha256=sha(prompt.encode("utf-8")))
        for name in ("prompt", "document", "instruction", "profile"):
            (seat_dir / f"{name}.sha256").write_text(meta[f"{name}_sha256"] + "\n", encoding="ascii")
    except (OSError, ValueError) as exc:
        meta["error"] = str(exc)
        meta["status"] = "failed_input"
    # Even a refused/input-failed attempt receives a paired journal record.
    append_event(out_dir, lock, {"event": "start", "seat": seat["id"], "prompt_sha256": meta.get("prompt_sha256"),
                                 "argv": argv, "start_time": now()})
    try:
        if "error" in meta:
            pass
        elif routing_overrides:
            meta.update(status="refused_provider_routing_override", provider_routing_override_variables=routing_overrides)
        elif vendor not in seat["document_providers_allowed"]:
            meta["status"] = "refused_provider_not_allowed"
        elif contamination:
            meta.update(status="refused_context_contamination", context_contamination=contamination)
        else:
            timeout = seat.get("timeout_seconds", plan.get("timeout_seconds", DEFAULT_TIMEOUT))
            if backend == "mock":
                raw = Path(seat["fixture"]).read_bytes()
                # Fixtures are JSON objects; the report follows the real extraction path.
                report_text = "```json\n" + raw.decode("utf-8") + "\n```"
                meta["exit_status"] = 0
            else:
                proc = subprocess.run(argv, input=prompt.encode("utf-8"), capture_output=True,
                                      cwd=cwd, timeout=timeout, check=False, env=child_env)
                raw, stderr = proc.stdout, proc.stderr
                meta["exit_status"] = proc.returncode
                if backend == "claude":
                    envelope = json.loads(raw)
                    result = envelope.get("result")
                    if not isinstance(result, str):
                        raise ValueError("Claude result is not text")
                    report_text = result
                    cli_metadata(envelope, meta)
                    if envelope.get("is_error"):
                        meta["error"] = "CLI reported is_error"
                else:
                    report_text = (seat_dir / "last_message.txt").read_text(encoding="utf-8")
                    # Some CLI versions include the resolved model/cost in events.
                    for line in raw.decode("utf-8").splitlines():
                        cli_metadata(json.loads(line), meta)
            report = extract_report(report_text)
            meta["json_parsed"] = True
            write_json(seat_dir / "report.json", report)
            errors = validate_report(report, seat["role"])
            meta.update(validated=not errors, validation_errors=errors)
            meta["status"] = "completed" if not errors and not meta.get("error") and meta["exit_status"] == 0 else "failed"
    except subprocess.TimeoutExpired as exc:
        raw, stderr = exc.stdout or b"", exc.stderr or b""
        meta.update(status="timed_out", error=f"timeout after {exc.timeout} seconds")
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        meta.update(status="failed", error=str(exc))
    finally:
        (seat_dir / output_name).write_bytes(raw)
        (seat_dir / "stderr.txt").write_bytes(stderr)
        (seat_dir / "report.md").write_text(report_text, encoding="utf-8")
        if backend == "codex":
            meta.update(audit_codex(raw.decode("utf-8", errors="replace"), cwd))
            if not meta["audit_clean"] and meta["status"] == "completed":
                meta["status"] = "failed_audit"
        meta.update(duration_seconds=round(time.monotonic() - started, 6), output_sha256=sha(raw))
        meta["report_sha256"] = sha((seat_dir / "report.json").read_bytes()) if (seat_dir / "report.json").exists() else None
        write_json(seat_dir / "meta.json", meta)
        append_event(out_dir, lock, {"event": "end", "seat": seat["id"], "exit_status": meta["exit_status"],
                                     "status": meta["status"], "output_sha256": sha(raw), "end_time": now()})
        shutil.rmtree(cwd)
    return meta


def run_plan(plan_path: Path, max_parallel: int = 6, out_dir: Path | None = None,
             allow_in_repo: bool = False) -> int:
    plan = read_json(plan_path)
    validate_plan(plan)
    if max_parallel < 1:
        raise ValueError("max-parallel must be positive")
    instructions, profile, hashes = checked_texts(plan["venue"])
    # All plan paths are relative to the plan file, never to a child cwd.
    base = plan_path.resolve().parent
    plan["out_dir"] = str(out_dir.resolve() if out_dir is not None else (base / plan["out_dir"]).resolve())
    for seat in plan["seats"]:
        for key in ("document", "fixture"):
            if key in seat:
                seat[key] = str((base / seat[key]).resolve())
    out_dir = Path(plan["out_dir"])
    if not allow_in_repo and any((parent / ".git").exists() for parent in (out_dir, *out_dir.parents)):
        raise ValueError("run directory is inside a git work tree; use --out-dir outside it or --allow-in-repo")
    # A new directory prevents journal/seat reuse and stale reports after a failure.
    if out_dir.exists():
        raise FileExistsError(f"run directory already exists: {out_dir}; choose a new --out-dir")
    out_dir.mkdir(parents=True, exist_ok=False)
    write_json(out_dir / "plan.json", plan)
    write_json(out_dir / "inputs.json", {"venue": plan["venue"], **hashes})
    lock = threading.Lock()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_parallel) as pool:
        futures = [pool.submit(run_seat, seat, plan, instructions, profile, hashes, out_dir, lock)
                   for seat in plan["seats"]]
        results = [future.result() for future in futures]
    print(json.dumps({"run_dir": str(out_dir), "seats": results}, indent=2, sort_keys=True))
    return 0 if all(meta["status"] == "completed" for meta in results) else 1


def manifest_drift(inputs: dict) -> dict:
    try:
        current = read_json(VENUES / "manifest.json")["sha256"]
    except (OSError, ValueError, KeyError):
        return {"manifest_drift": True, "manifest_drift_files": ["manifest.json"]}
    names = {"reviewer_instructions.md": "instruction_sha256", f"profiles/{inputs['venue']}.md": "profile_sha256"}
    differing = sorted(name for name, key in names.items() if current.get(name) != inputs.get(key))
    return {"manifest_drift": bool(differing), "manifest_drift_files": differing}


def inspect_run(run_dir: Path) -> tuple[list[dict], list[str], dict]:
    """Recheck reports and their invocation evidence instead of trusting meta flags."""
    if not (run_dir / "plan.json").is_file():
        errors = ["missing run plan"]
        errors.extend(f"{path.relative_to(run_dir)}: unjournaled report" for path in run_dir.rglob("report.json"))
        return [], errors, {}
    plan = read_json(run_dir / "plan.json")
    validate_plan(plan)
    errors, rows, events = [], [], []
    try:
        events = [json.loads(line) for line in (run_dir / "invocations.jsonl").read_text(encoding="utf-8").splitlines()]
        if not all(isinstance(event, dict) for event in events):
            raise ValueError("journal entries must be objects")
    except (OSError, ValueError) as exc:
        errors.append(f"invocation journal: {exc}")
        events = []
    expected = {seat["id"] for seat in plan["seats"]}
    expected_reports = {run_dir / sid / "report.json" for sid in expected}
    for path in run_dir.rglob("report.json"):
        if path not in expected_reports:
            errors.append(f"{path.relative_to(run_dir)}: unjournaled/unplanned report")
    for event in events:
        if event.get("seat") not in expected:
            errors.append("invocation journal contains unplanned seat")
    hashes = {}
    try:
        inputs = read_json(run_dir / "inputs.json")
        if inputs["venue"] != plan["venue"]:
            raise ValueError("input venue differs from run plan")
        for key in ("instruction_sha256", "profile_sha256"):
            if not isinstance(inputs.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", inputs[key]):
                raise ValueError(f"invalid input hash: {key}")
            hashes[key] = inputs[key]
        plan.update(manifest_drift(inputs))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"run inputs: {exc}")
    for seat in plan["seats"]:
        sid, seat_dir = seat["id"], run_dir / seat["id"]
        problems = []
        seat_events = [event for event in events if event.get("seat") == sid]
        if [event.get("event") for event in seat_events] != ["start", "end"]:
            problems.append("unjournaled: expected exactly one start then one end")
        try:
            meta = read_json(seat_dir / "meta.json")
            if not isinstance(meta, dict):
                raise ValueError("metadata must be an object")
            report = read_json(seat_dir / "report.json")
            problems.extend(validate_report(report, seat["role"]))
            vendor = seat["vendor"] if seat["backend"] == "mock" else PROVIDERS[seat["backend"]]
            for key, value in {"seat": sid, "role": seat["role"], "backend": seat["backend"],
                               "vendor": vendor, "model_alias": seat["model_alias"],
                               "isolation": ISOLATION[seat["backend"]], **hashes}.items():
                if meta.get(key) != value:
                    problems.append(f"metadata mismatch: {key}")
            cwd = Path(meta["working_directory"])
            if not cwd.is_absolute():
                problems.append("working directory must be absolute")
            if seat["backend"] != "mock" and meta.get("host_configuration") != "user_level_loaded":
                problems.append("metadata mismatch: host_configuration")
            for key in ("prompt", "document", "instruction", "profile"):
                if (seat_dir / f"{key}.sha256").read_text().strip() != meta.get(f"{key}_sha256"):
                    problems.append(f"hash record mismatch: {key}")
            raw_file = "events.jsonl" if seat["backend"] == "codex" else "raw.json"
            output_sha = sha((seat_dir / raw_file).read_bytes())
            if output_sha != meta.get("output_sha256") or sha((seat_dir / "report.json").read_bytes()) != meta.get("report_sha256"):
                problems.append("output/report hash mismatch")
            if len(seat_events) == 2:
                start, end = seat_events
                argv = start.get("argv")
                if (start.get("prompt_sha256") != meta.get("prompt_sha256") or not start.get("start_time")
                        or not isinstance(argv, list) or not argv or argv[0] != seat["backend"] or not end.get("end_time")
                        or end.get("output_sha256") != output_sha or end.get("exit_status") != meta.get("exit_status")
                        or end.get("status") != meta.get("status")):
                    problems.append("journal evidence mismatch")
                if seat["backend"] != "mock":
                    expected_argv = (claude_argv(seat["model_alias"]) if seat["backend"] == "claude" else
                                     codex_argv(cwd, Path(plan["out_dir"]) / sid / "last_message.txt"))
                    if argv != expected_argv:
                        problems.append("journal argv differs from backend launch builder")
            if (meta.get("status") != "completed" or meta.get("exit_status") != 0
                    or meta.get("json_parsed") is not True or meta.get("validated") is not True
                    or vendor not in seat["document_providers_allowed"]):
                problems.append(f"seat not successful: {meta.get('status')}")
            if seat["backend"] == "codex":
                audit = audit_codex((seat_dir / raw_file).read_text(), cwd)
                if not audit["audit_clean"] or meta.get("audit_clean") is not True:
                    problems.append("Codex audit not clean")
            rows.append({"seat": sid, "vendor": vendor, "model_alias": seat["model_alias"],
                         "role": seat["role"], "decision": report["decision"],
                         "decision_probabilities": report["decision_probabilities"]})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            problems.append(str(exc))
        errors.extend(f"{sid}: {problem}" for problem in problems)
    return rows, errors, plan


def summarize(run_dir: Path) -> dict:
    rows, errors, plan = inspect_run(run_dir)
    if errors:
        raise ValueError("cannot summarize invalid run: " + "; ".join(errors))
    vendors = {}
    for vendor in sorted({row["vendor"] for row in rows}):
        members = [row for row in rows if row["vendor"] == vendor]
        vendors[vendor] = {decision: math.fsum(row["decision_probabilities"][decision] for row in members) / len(members)
                           for decision in DECISIONS}
    contains_mock = any(seat["backend"] == "mock" for seat in plan["seats"])
    summary = {"venue": plan["venue"], "contains_mock": contains_mock, "live_run": not contains_mock,
               "manifest_drift": plan["manifest_drift"], "manifest_drift_files": plan["manifest_drift_files"],
               "seats": rows, "vendor_probabilities": vendors,
               "panel_probabilities": {decision: math.fsum(v[decision] for v in vendors.values()) / len(vendors)
                                       for decision in DECISIONS}}
    write_json(run_dir / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--max-parallel", type=int, default=6)
    run.add_argument("--out-dir", type=Path, help="override plan out_dir (relative to the current directory)")
    run.add_argument("--allow-in-repo", action="store_true", help="allow run output inside a git work tree")
    for name in ("validate", "summarize"):
        commands.add_parser(name).add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return run_plan(args.plan, args.max_parallel, args.out_dir, args.allow_in_repo)
        if args.command == "validate":
            _, errors, plan = inspect_run(args.run_dir.resolve())
            print(json.dumps({"valid": not errors, "errors": errors,
                              "manifest_drift": plan.get("manifest_drift", False),
                              "manifest_drift_files": plan.get("manifest_drift_files", [])}, indent=2))
            return int(bool(errors))
        print(json.dumps(summarize(args.run_dir.resolve()), indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"venue_panel: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
