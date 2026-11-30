#!/usr/bin/env python3.11
"""Run, validate and summarize blind venue reviewer panels (stdlib only)."""
from __future__ import annotations

import argparse
import concurrent.futures
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import http.client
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
from urllib import request, error as urlerror, parse as urlparse


ROOT = Path(__file__).resolve().parents[1]
VENUES = ROOT / "contracts/venues"
SCHEMAS = ROOT / "contracts/schemas"
INSTRUCTION_FILES = {"v1": "reviewer_instructions.md", "v2": "reviewer_instructions_v2.md"}
DECISIONS = ("desk_reject", "reject_after_review", "major_revision", "minor_revision", "accept")
DEFAULT_TIMEOUT = 3600
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
GROK_KNOWN_TOOLS = (
    "run_terminal_command", "read_file", "search_replace", "list_dir", "grep",
    "kill_command_or_subagent", "todo_write", "get_command_or_subagent_output",
    "scheduler_create", "scheduler_delete", "scheduler_list", "monitor", "search_tool",
    "use_tool", "workflow", "enter_plan_mode", "exit_plan_mode", "ask_user_question",
    "send_feedback", "image_gen", "image_edit", "image_to_video", "reference_to_video", "write",
)
GROK_PROBES = {}
GROK_PROBE_LOCK = threading.Lock()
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


def event_lines(data: bytes) -> list[bytes]:
    lines = data.split(b"\n")
    return lines[:-1] if lines[-1] == b"" else lines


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


def validate_plan(plan: dict, models: dict | None = None) -> None:
    errors = schema_errors(plan, read_json(SCHEMAS / "venue_panel_plan_v1.json"))
    if not errors:
        ids = [seat["id"] for seat in plan["seats"]]
        if len(ids) != len(set(ids)):
            errors.append("seat ids must be unique")
        # Python/JSON Schema '$' also matches before a final newline.
        if any("\n" in value for value in [plan["venue"], *ids, *(s.get("model_alias", "") for s in plan["seats"])]):
            errors.append("venue, ids and model aliases must be single-line names")
        models = read_json(VENUES / "models.json") if models is None else models
        for seat in plan["seats"]:
            if seat["role"] == "referee_modeling" and plan["instructions_version"] != "v2":
                errors.append(f"{seat['id']}: referee_modeling requires instructions_version v2")
            allowed = models[seat["backend"]]
            alias = seat.get("model_alias", default_alias(seat["backend"]))
            if seat["backend"] in ("codex", "grok") and alias != "default":
                errors.append(f"{seat['id']}: refused_model_alias_not_default")
            if seat["backend"] == "codex" and "effort" in seat:
                errors.append(f"{seat['id']}: refused_effort_unsupported")
            if alias not in allowed["aliases"]:
                errors.append(f"{seat['id']}: model_alias outside models allowlist")
            if "effort" in seat and seat["effort"] not in allowed["efforts"]:
                errors.append(f"{seat['id']}: effort outside models allowlist")
    models = read_json(VENUES / "models.json") if models is None else models
    if isinstance(plan, dict) and isinstance(plan.get("seats"), list):
        for seat in plan["seats"]:
            if not isinstance(seat, dict) or not isinstance(seat.get("backend"), str):
                continue
            minimum = models.get(seat.get("backend"), {}).get("blind_seat_min_effort")
            effort = seat.get("effort")
            if minimum and (effort not in EFFORT_LEVELS or
                            EFFORT_LEVELS.index(effort) < EFFORT_LEVELS.index(minimum)):
                errors.append(f"{seat.get('id')}: effort_below_minimum")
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


def checked_texts(venue: str, version: str) -> tuple[str, str, dict]:
    manifest = read_json(VENUES / "manifest.json")["sha256"]
    paths = (*INSTRUCTION_FILES.values(), f"profiles/{venue}.md", "models.json")
    texts = {}
    for name in paths:
        data = (VENUES / name).read_bytes()
        if manifest.get(name) != sha(data):
            raise ValueError(f"manifest mismatch: {name}")
        texts[name] = data
    instruction, profile = texts[INSTRUCTION_FILES[version]], texts[f"profiles/{venue}.md"]
    hashes = {"instructions_version": version, "instruction_sha256": sha(instruction),
              "profile_sha256": sha(profile), "models_sha256": sha(texts["models.json"])}
    return instruction.decode("utf-8"), profile.decode("utf-8"), hashes


def build_prompt(instructions: str, profile: str, role: str, document: str) -> str:
    if "{ROLE}" not in instructions or "{VENUE_PROFILE}" not in instructions:
        raise ValueError("instruction text lacks required slots")
    return (instructions.replace("{ROLE}", role).replace("{VENUE_PROFILE}", profile)
            + "\n\n===== THE MANUSCRIPT FOLLOWS =====\n\n" + document)


def claude_argv(alias: str, effort: str | None = None) -> list[str]:
    return ["claude", "-p", "--model", alias, "--tools", "", "--strict-mcp-config",
            "--mcp-config", '{"mcpServers":{}}', "--output-format", "json"] + (["--effort", effort] if effort else [])


def codex_argv(cwd: Path, output: Path, models: dict | None = None) -> list[str]:
    models = read_json(VENUES / "models.json") if models is None else models
    disabled = [part for feature in models["codex"]["disable_features"] for part in ("--disable", feature)]
    return ["codex", "exec", "--ignore-user-config", *disabled, "--sandbox", "read-only", "--skip-git-repo-check", "--json",
            "-o", str(output), "-C", str(cwd), "-"]


def extract_report(text: str):
    blocks = re.findall(r"```json\s*(.*?)```", text, flags=re.DOTALL)
    if len(blocks) != 1:
        raise ValueError("expected exactly one fenced JSON report")
    return json.loads(blocks[0], parse_constant=reject_constant)


def audit_codex(events: str | bytes, cwd: Path) -> dict:
    """Any command fails blindness; path inspection supplies additional detail."""
    commands, violations, seen = [], [], set()

    def outside(raw: str, base: Path) -> bool:
        try:
            path = Path(raw).expanduser()
        except RuntimeError:
            return True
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
            lexer.commenters = ""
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
                    violations.append({"command": command, "reason": "blind seat ran a command"})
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
    for raw_line in event_lines(events.encode("utf-8") if isinstance(events, str) else events):
        line = raw_line.decode("utf-8", errors="replace")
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


def effort_record(seat: dict, raw: bytes) -> dict:
    """Read structured tool metadata only, never report text or the requested setting."""
    requested = None if seat["backend"] == "codex" else seat.get("effort")
    reported_values, tokens = [], None
    if seat["backend"] != "mock":
        lines = event_lines(raw) if seat["backend"] in ("codex", "grok") else [raw]
        for line in lines:
            try:
                event = json.loads(line, parse_constant=reject_constant)
            except (ValueError, UnicodeDecodeError):
                continue
            if not isinstance(event, dict):
                continue
            # These are envelope/event fields; manuscript and assistant content are not evidence.
            for key, value in event.items():
                if (key in ("effort", "reasoning_effort", "model_reasoning_effort") and
                        isinstance(value, str) and value and value.lower() not in reported_values):
                    reported_values.append(value.lower())
            usage = event.get("usageMetadata" if seat["backend"] == "gemini_api" else "usage")
            if isinstance(usage, dict):
                candidates = [usage.get("reasoning_tokens"), usage.get("thoughtsTokenCount")]
                if seat["backend"] == "codex" and event.get("type") == "turn.completed":
                    candidates.append(usage.get("reasoning_output_tokens"))
                for key in ("output_tokens_details", "completion_tokens_details"):
                    details = usage.get(key)
                    if isinstance(details, dict):
                        candidates.append(details.get("reasoning_tokens"))
                for value in candidates:
                    if type(value) is int and value >= 0:
                        tokens = value
    evidence = "unreported"
    reported = reported_values[0] if len(reported_values) == 1 else None
    if len(reported_values) > 1:
        evidence = "reported_mismatch"
    elif requested is not None and reported is not None:
        evidence = "reported_match" if reported == requested else "reported_mismatch"
    return {"effort_requested": requested, "effort_reported": reported,
            "effort_reported_values": reported_values,
            "reasoning_tokens": tokens, "effort_evidence": evidence}


def effort_flags(seat: dict, record: dict, models: dict) -> list[str]:
    flags = ["effort_not_requestable"] if seat["backend"] == "codex" else []
    minimum = models[seat["backend"]].get("blind_seat_min_effort")
    if (record["effort_evidence"] == "reported_mismatch" or
            minimum and any(reported in EFFORT_LEVELS and
                            EFFORT_LEVELS.index(reported) < EFFORT_LEVELS.index(minimum)
                            for reported in record["effort_reported_values"])):
        flags.append("effort_below_request")
    return flags


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_event(out_dir: Path, lock: threading.Lock, event: dict) -> None:
    with lock, (out_dir / "invocations.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()


def context_markers(cwd: Path) -> list[str]:
    return [str(parent / name) for parent in (cwd, *cwd.parents)
            for name in (".git", "CLAUDE.md", "AGENTS.md") if (parent / name).exists()]



class Refusal(ValueError):
    def __init__(self, status: str):
        super().__init__(status)
        self.status = status


def default_alias(backend: str) -> str:
    return "sonnet" if backend == "claude" else "default"


def grok_argv(binary: str, prompt_path: str, cwd: Path, effort: str,
              tools: list[str]) -> list[str]:
    return [binary, "--prompt-file", prompt_path, "--verbatim", "--output-format",
            "streaming-messages-json", "--reasoning-effort", effort, "--max-turns", "1",
            "--disable-web-search", "--no-subagents", "--no-plan", "--sandbox", "read-only",
            "--cwd", str(cwd), "--disallowed-tools", ",".join(sorted(set(tools) | set(GROK_KNOWN_TOOLS)))]


def gemini_url(alias: str) -> str:
    return "https://generativelanguage.googleapis.com/v1beta/models/" + urlparse.quote(alias, safe="") + ":generateContent"


def gemini_request(seat: dict, prompt: str, key: str) -> request.Request:
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    if seat.get("effort"):
        body["generationConfig"] = {"thinkingConfig": {"thinkingLevel": seat["effort"].upper()}}
    return request.Request(gemini_url(seat["model_alias"]), data=json.dumps(body).encode("utf-8"),
                           headers={"Content-Type": "application/json", "x-goog-api-key": key}, method="POST")


def grok_init(event: dict, meta: dict, enforce: bool) -> None:
    tools = event.get("tools")
    if not isinstance(tools, list) or any(not isinstance(tool, str) or not tool or "," in tool for tool in tools):
        raise ValueError("Grok init lacks a valid tools list")
    servers = event.get("mcp_servers", [])
    if not isinstance(servers, list) or any(not isinstance(server, dict) for server in servers):
        raise ValueError("Grok init lacks a valid MCP server list")
    if not all(isinstance(event.get(key, []), list) for key in ("skills", "slash_commands")):
        raise ValueError("Grok init lacks valid skill/command lists")
    meta.update(tools=tools, mcp_servers=servers, skills_count=len(event.get("skills", [])),
                slash_commands_count=len(event.get("slash_commands", [])))
    cli_metadata(event, meta)
    if enforce and tools:
        meta["tools_present"] = tools
        raise Refusal("refused_tools_present")
    # Unknown statuses fail closed as well: a future CLI cannot silently add a connection state.
    inactive = {"needs-auth", "pending", "disconnected", "disabled", "failed", "error", "unavailable"}
    if any(str(server.get("status", "")).lower() not in inactive for server in servers):
        raise Refusal("refused_mcp_connected")
    if enforce:
        meta["isolation"] = "enforced_no_tools"


def grok_stream(argv: list[str], cwd: Path, env: dict, timeout: float, meta: dict,
                enforce: bool = True) -> tuple[bytes, bytes, str]:
    """Inspect init while the child is running, stopping before accepting any report."""
    with grok_environment(env, meta) as isolated_env:
        return _grok_stream(argv, cwd, isolated_env, timeout, meta, enforce)


@contextmanager
def grok_environment(env: dict, meta: dict):
    # Check metadata only. The CLI alone may open the operator's authentication file.
    auth_path = Path.home().resolve() / ".grok/auth.json"
    if not auth_path.is_file():
        raise Refusal("refused_not_authenticated")
    temporary = tempfile.TemporaryDirectory(prefix="")
    try:
        with temporary as directory:
            removed = sorted(key for key in env if key.startswith(("GROK_", "XAI_")))
            meta["grok_environment_removed"] = removed
            child_env = {key: value for key, value in env.items() if key not in removed}
            child_env.update(GROK_HOME=str(Path(directory).resolve()), GROK_AUTH_PATH=str(auth_path),
                             GROK_MEMORY="0", GROK_DISABLE_AUTOUPDATER="1", GROK_DISABLE_EXPERIMENTS="1")
            yield child_env
    finally:
        meta["grok_home_removed"] = not Path(temporary.name).exists()


def _grok_stream(argv: list[str], cwd: Path, env: dict, timeout: float, meta: dict,
                 enforce: bool) -> tuple[bytes, bytes, str]:
    chunks, initialized, result = [], False, None
    expired = threading.Event()
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors,
                              cwd=cwd, env=env) as proc:
            def expire():
                expired.set()
                proc.kill()
            timer = threading.Timer(timeout, expire)
            timer.start()
            try:
                for line in proc.stdout:
                    chunks.append(line)
                    try:
                        event = json.loads(line, parse_constant=reject_constant)
                    except ValueError:
                        if b"You are not authenticated." in line:
                            raise Refusal("refused_not_authenticated") from None
                        raise
                    if not isinstance(event, dict):
                        if b"You are not authenticated." in line:
                            raise Refusal("refused_not_authenticated")
                        raise ValueError("Grok event is not an object")
                    if event.get("type") == "system" and event.get("subtype") == "init":
                        if initialized:
                            raise ValueError("duplicate Grok init event")
                        initialized = True
                        grok_init(event, meta, enforce)
                    elif not initialized:
                        raise Refusal("refused_no_init_event")
                    elif event.get("type") == "result":
                        result = event
                    elif event.get("type") == "assistant":
                        cli_metadata(event.get("message", {}), meta)
                meta["exit_status"] = proc.wait()
                errors.seek(0)
                stderr = errors.read()
                if b"You are not authenticated." in stderr:
                    raise Refusal("refused_not_authenticated")
                if expired.is_set():
                    raise subprocess.TimeoutExpired(argv, timeout, b"".join(chunks), stderr)
                if not initialized:
                    raise Refusal("refused_no_init_event")
                if not isinstance(result, dict) or not isinstance(result.get("result"), str):
                    raise ValueError("Grok result is not text")
                meta.update(cost_usd=result.get("total_cost_usd"), usage=result.get("usage"))
                if result.get("is_error") or result.get("subtype") != "success":
                    raise ValueError("Grok result reported failure")
                return b"".join(chunks), stderr, result["result"]
            except BaseException as exc:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                errors.seek(0)
                # Preserve partial evidence even when init refuses the running child.
                exc.raw_output = b"".join(chunks)
                exc.stderr_output = errors.read()
                meta["exit_status"] = proc.returncode
                if b"You are not authenticated." in exc.stderr_output:
                    refusal = Refusal("refused_not_authenticated")
                    refusal.raw_output, refusal.stderr_output = exc.raw_output, exc.stderr_output
                    raise refusal from None
                raise
            finally:
                timer.cancel()


def prepare_grok(meta: dict, cwd: Path, env: dict, timeout: float) -> None:
    binary = os.environ.get("GROK_BIN") or shutil.which("grok") or "grok"
    meta.update(grok_binary=binary, grok_discovered_tools=[])
    deadline = time.monotonic() + timeout
    with GROK_PROBE_LOCK:
        remaining = max(.001, deadline - time.monotonic())
        with grok_environment(env, meta) as isolated_env:
            version = subprocess.run([binary, "--version"], stdin=subprocess.DEVNULL, capture_output=True,
                                     timeout=remaining, cwd=cwd, env=isolated_env, check=False)
        if b"You are not authenticated." in version.stdout + version.stderr:
            raise Refusal("refused_not_authenticated")
        if version.returncode != 0 or not version.stdout.strip():
            raise ValueError("cannot determine Grok CLI version")
        cli_version = version.stdout.decode("utf-8").strip()
        meta["grok_cli_version"] = cli_version
        cache_key = (binary, cli_version)
        cached = GROK_PROBES.get(cache_key)
        if cached is None:
            probe = {"resolved_models": [], "cost_usd": None}
            with tempfile.TemporaryDirectory(prefix="") as directory:
                path = Path(directory).resolve() / "prompt.txt"
                path.write_text("Reply only OK. Do not use tools.", encoding="utf-8")
                argv = grok_argv(binary, str(path), cwd, "low", [])
                probe["argv"] = grok_argv(binary, "<prompt-file>", cwd, "low", [])
                try:
                    grok_stream(argv, cwd, env, max(.001, deadline - time.monotonic()), probe, enforce=False)
                finally:
                    meta["probe_cost_usd"] = probe.get("cost_usd")
                    meta["probe_usage"] = probe.get("usage")
                    meta["grok_probe"] = probe
            if probe.get("exit_status") != 0:
                raise ValueError("Grok discovery probe failed")
            cached = {"tools": probe["tools"], "cost_usd": probe.get("cost_usd"), "usage": probe.get("usage")}
            GROK_PROBES[cache_key] = cached
            meta["probe_cache_hit"] = False
        else:
            meta.update(probe_cache_hit=True, probe_cost_usd=0, probe_usage=None)
        meta["grok_discovered_tools"] = cached["tools"]


def invoke_mock(seat, prompt, cwd, seat_dir, env, timeout, meta, argv):
    raw = Path(seat["fixture"]).read_bytes()
    meta["exit_status"] = 0
    return raw, b"", "```json\n" + raw.decode("utf-8") + "\n```"


def invoke_claude(seat, prompt, cwd, seat_dir, env, timeout, meta, argv):
    proc = subprocess.run(argv, input=prompt.encode("utf-8"), capture_output=True,
                          cwd=cwd, timeout=timeout, check=False, env=env)
    meta["exit_status"] = proc.returncode
    try:
        envelope = json.loads(proc.stdout)
        if not isinstance(envelope.get("result"), str):
            raise ValueError("Claude result is not text")
        cli_metadata(envelope, meta)
        if envelope.get("is_error"):
            meta["error"] = "CLI reported is_error"
        return proc.stdout, proc.stderr, envelope["result"]
    except (ValueError, AttributeError) as exc:
        exc.raw_output, exc.stderr_output = proc.stdout, proc.stderr
        raise


def invoke_codex(seat, prompt, cwd, seat_dir, env, timeout, meta, argv):
    proc = subprocess.run(argv, input=prompt.encode("utf-8"), capture_output=True,
                          cwd=cwd, timeout=timeout, check=False, env=env)
    meta["exit_status"] = proc.returncode
    try:
        for line in event_lines(proc.stdout):
            cli_metadata(json.loads(line), meta)
        return proc.stdout, proc.stderr, (seat_dir / "last_message.txt").read_text(encoding="utf-8")
    except (OSError, ValueError) as exc:
        exc.raw_output, exc.stderr_output = proc.stdout, proc.stderr
        raise


def invoke_grok(seat, prompt, cwd, seat_dir, env, timeout, meta, argv):
    with tempfile.TemporaryDirectory(prefix="") as directory:
        path = Path(directory).resolve() / "prompt.txt"
        path.write_text(prompt, encoding="utf-8")
        launch = list(argv)
        launch[launch.index("--prompt-file") + 1] = str(path)
        return grok_stream(launch, cwd, env, timeout, meta)


def invoke_gemini(seat, prompt, cwd, seat_dir, env, timeout, meta, argv):
    key = env.get("GEMINI_API_KEY")
    if not key:
        raise Refusal("refused_not_authenticated")
    try:
        with request.urlopen(gemini_request(seat, prompt, key), timeout=timeout) as response:
            raw = response.read()
    except urlerror.HTTPError as exc:
        raise ValueError(f"Gemini HTTP error: {exc.code}") from None
    except http.client.HTTPException as exc:
        failure = ValueError("provider_response_unusable")
        failure.raw_output = getattr(exc, "partial", b"").replace(key.encode("utf-8"), b"[redacted]")
        raise failure from None
    except (urlerror.URLError, OSError, ValueError):
        raise ValueError("Gemini request failed") from None
    # Do not persist credentials even if a provider echoes one in its response.
    raw = raw.replace(key.encode("utf-8"), b"[redacted]")
    try:
        envelope = json.loads(raw, parse_constant=reject_constant)
        if not isinstance(envelope, dict):
            raise ValueError("response is not an object")
        meta.update(usageMetadata=envelope.get("usageMetadata"), modelVersion=envelope.get("modelVersion"), exit_status=0)
        if isinstance(envelope.get("modelVersion"), str):
            meta["resolved_models"] = [envelope["modelVersion"]]
        candidates = envelope.get("candidates", [])
        if len(candidates) != 1:
            raise ValueError("expected exactly one Gemini candidate")
        if isinstance(candidates[0], dict) and isinstance(candidates[0].get("finishReason"), str):
            meta["finish_reason"] = candidates[0]["finishReason"]
        parts = candidates[0]["content"]["parts"]
        text = "".join(part["text"] for part in parts if "text" in part and not part.get("thought"))
        if not text.strip():
            raise ValueError("response has no report text")
        return raw, b"", text
    except (ValueError, LookupError, TypeError, AttributeError):
        failure = ValueError("provider_response_unusable" +
                             (f": finish_reason={meta['finish_reason']}" if "finish_reason" in meta else ""))
        failure.raw_output = raw
        raise failure from None


BACKENDS = {
    "claude": {"vendor": "anthropic", "isolation": "enforced_no_tools", "host_configuration": "user_level_loaded",
               "argv": lambda s, c, d, m, meta: claude_argv(s["model_alias"], s.get("effort")), "invoke": invoke_claude},
    "codex": {"vendor": "openai", "isolation": "enforced_no_tools", "host_configuration": "user_config_ignored",
              "argv": lambda s, c, d, m, meta: codex_argv(c, d / "last_message.txt", m), "invoke": invoke_codex},
    "grok": {"vendor": "xai", "isolation": "enforced_no_tools", "host_configuration": "isolated_home",
             "argv": lambda s, c, d, m, meta: grok_argv(meta.get("grok_binary", "grok"), "<prompt-file>", c,
                                                       s["effort"], meta.get("grok_discovered_tools", [])),
             "invoke": invoke_grok},
    "gemini_api": {"vendor": "google", "isolation": "enforced_no_tools", "host_configuration": "not_loaded",
                   "argv": lambda s, c, d, m, meta: ["gemini_api", "POST", gemini_url(s["model_alias"])],
                   "invoke": invoke_gemini},
    "mock": {"vendor": "mock", "isolation": "mock_fixture",
             "argv": lambda s, c, d, m, meta: ["mock", "--fixture", s["fixture"]], "invoke": invoke_mock},
}
PROVIDERS = {name: backend["vendor"] for name, backend in BACKENDS.items() if name != "mock"}
ISOLATION = {name: backend["isolation"] for name, backend in BACKENDS.items()}


def seat_vendor(seat: dict) -> str:
    return seat["vendor"] if seat["backend"] == "mock" else BACKENDS[seat["backend"]]["vendor"]

def run_seat(seat: dict, plan: dict, instructions: str, profile: str, hashes: dict,
             out_dir: Path, lock: threading.Lock, models: dict) -> dict:
    seat_dir = out_dir / seat["id"]
    seat_dir.mkdir()
    cwd = Path(tempfile.mkdtemp(prefix="")).resolve()
    backend = BACKENDS[seat["backend"]]
    meta = {"seat": seat["id"], "role": seat["role"], "backend": seat["backend"], "vendor": seat_vendor(seat),
            "model_alias": seat["model_alias"], "effort": seat.get("effort"), "resolved_models": [], "cost_usd": None,
            "isolation": "mock_fixture" if seat["backend"] == "mock" else "unverified", "working_directory": str(cwd),
            "json_parsed": False, "validated": False, "exit_status": None, **hashes}
    if "host_configuration" in backend:
        meta["host_configuration"] = backend["host_configuration"]
    child_env = os.environ.copy()
    child_env["GIT_CEILING_DIRECTORIES"] = str(cwd.parent)
    output_name = "events.jsonl" if seat["backend"] in ("codex", "grok") else "raw.json"
    meta["raw_output_file"] = output_name
    started = time.monotonic()
    deadline = started + seat.get("timeout_seconds", plan.get("timeout_seconds", DEFAULT_TIMEOUT))
    raw, stderr, report_text = b"", b"", ""
    prompt = ""
    argv, journal_started = [], False
    try:
        try:
            document = Path(seat["document"]).read_bytes()
            prompt = build_prompt(instructions, profile, seat["role"], document.decode("utf-8"))
            meta.update(document_sha256=sha(document), prompt_sha256=sha(prompt.encode("utf-8")))
            for name in ("prompt", "document", "instruction", "profile"):
                (seat_dir / f"{name}.sha256").write_text(meta[f"{name}_sha256"] + "\n", encoding="ascii")
            routing = [name for name in ROUTING_OVERRIDES.get(seat["backend"], ()) if name in child_env]
            contamination = context_markers(cwd)
            if cwd.is_relative_to(out_dir):
                contamination.append("working directory is inside run output")
            if meta["vendor"] not in seat["document_providers_allowed"]:
                raise Refusal("refused_provider_not_allowed")
            if routing:
                meta["provider_routing_override_variables"] = routing
                raise Refusal("refused_provider_routing_override")
            if contamination:
                meta["context_contamination"] = contamination
                raise Refusal("refused_context_contamination")
            if seat["backend"] == "grok":
                prepare_grok(meta, cwd, child_env, max(.001, deadline - time.monotonic()))
        except (OSError, ValueError, TypeError, AttributeError, subprocess.TimeoutExpired) as exc:
            meta.update(status=exc.status if isinstance(exc, Refusal) else "failed_input", error=str(exc))
            raw, stderr = getattr(exc, "raw_output", b""), getattr(exc, "stderr_output", b"")
        argv = backend["argv"](seat, cwd, seat_dir, models, meta)
        append_event(out_dir, lock, {"event": "start", "seat": seat["id"], "prompt_sha256": meta.get("prompt_sha256"),
                                     "argv": argv, "backend": seat["backend"], "start_time": now()})
        journal_started = True
        try:
            if "status" not in meta:
                if seat["backend"] in ("claude", "codex", "grok"):
                    meta["applied_settings"] = {
                        "model": argv[argv.index("--model") + 1] if "--model" in argv else None,
                        "effort": next((argv[i + 1] for i, arg in enumerate(argv)
                                        if arg in ("--effort", "--reasoning-effort")), None),
                    }
                    meta["effort"] = meta["applied_settings"]["effort"]
                raw, stderr, report_text = backend["invoke"](seat, prompt, cwd, seat_dir, child_env,
                                                             (max(.001, deadline - time.monotonic()) if seat["backend"] == "grok" else
                                                              seat.get("timeout_seconds", plan.get("timeout_seconds", DEFAULT_TIMEOUT))), meta, argv)
                meta["isolation"] = backend["isolation"]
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
            raw, stderr = getattr(exc, "raw_output", raw), getattr(exc, "stderr_output", stderr)
            meta.update(status=exc.status if isinstance(exc, Refusal) else "failed", error=str(exc))
    except Exception as exc:
        raw, stderr = getattr(exc, "raw_output", raw), getattr(exc, "stderr_output", stderr)
        meta.update(status="failed", error=type(exc).__name__, error_type=type(exc).__name__)
    finally:
        try:
            if not journal_started:
                append_event(out_dir, lock, {"event": "start", "seat": seat["id"], "prompt_sha256": meta.get("prompt_sha256"),
                                             "argv": argv, "backend": seat["backend"], "start_time": now()})
            meta.setdefault("status", "failed")
            (seat_dir / output_name).write_bytes(raw)
            (seat_dir / "stderr.txt").write_bytes(stderr)
            (seat_dir / "report.md").write_text(report_text, encoding="utf-8")
            try:
                if seat["backend"] == "codex" and "applied_settings" in meta:
                    meta.update(audit_codex(raw, cwd))
                    if not meta["audit_clean"]:
                        meta["isolation"] = "audited_read_only_sandbox"
                        if meta["status"] == "completed":
                            meta["status"] = "failed_audit"
            except Exception as exc:
                meta.update(status="failed_audit", isolation="audited_read_only_sandbox", audit_clean=False, error=f"audit failed: {exc}")
            finally:
                meta.update(effort_record(seat, raw))
                meta.update(duration_seconds=round(time.monotonic() - started, 6), output_sha256=sha(raw))
                meta["report_sha256"] = sha((seat_dir / "report.json").read_bytes()) if (seat_dir / "report.json").exists() else None
                write_json(seat_dir / "meta.json", meta)
                append_event(out_dir, lock, {"event": "end", "seat": seat["id"], "exit_status": meta["exit_status"],
                                             "status": meta["status"], "output_sha256": sha(raw), "end_time": now()})
        finally:
            shutil.rmtree(cwd)
    return meta


def run_plan(plan_path: Path, max_parallel: int = 6, out_dir: Path | None = None,
             allow_in_repo: bool = False) -> int:
    plan = read_json(plan_path)
    if plan.get("instructions_version") not in ("v1", "v2"):
        raise ValueError("invalid plan: instructions_version must be v1 or v2")
    instructions, profile, hashes = checked_texts(plan["venue"], plan["instructions_version"])
    models_text = (VENUES / "models.json").read_text(encoding="utf-8")
    models = json.loads(models_text)
    validate_plan(plan, models)
    if max_parallel < 1:
        raise ValueError("max-parallel must be positive")
    if out_dir is None and "out_dir" not in plan:
        raise ValueError("plan requires --out-dir when out_dir is omitted")
    for seat in plan["seats"]:
        seat.setdefault("model_alias", default_alias(seat["backend"]))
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
    write_json(out_dir / "inputs.json", {"venue": plan["venue"], "models_text": models_text, **hashes})
    lock = threading.Lock()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_parallel) as pool:
        futures = [pool.submit(run_seat, seat, plan, instructions, profile, hashes, out_dir, lock, models)
                   for seat in plan["seats"]]
        results = [future.result() for future in futures]
    print(json.dumps({"run_dir": str(out_dir), "seats": results}, indent=2, sort_keys=True))
    return 0 if all(meta["status"] == "completed" for meta in results) else 1


def manifest_drift(inputs: dict) -> dict:
    try:
        current = read_json(VENUES / "manifest.json")["sha256"]
    except (OSError, ValueError, KeyError):
        return {"manifest_drift": True, "manifest_drift_files": ["manifest.json"]}
    names = {INSTRUCTION_FILES[inputs.get("instructions_version", "v1")]: "instruction_sha256",
             f"profiles/{inputs['venue']}.md": "profile_sha256"}
    if "models_sha256" in inputs:
        names["models.json"] = "models_sha256"
    differing = sorted(name for name, key in names.items() if current.get(name) != inputs.get(key))
    return {"manifest_drift": bool(differing), "manifest_drift_files": differing}


def check_instruction_hash(record: dict) -> None:
    if not isinstance(record, dict):
        raise ValueError("instruction_record_not_object")
    version = record.get("instructions_version", "v1")
    name = INSTRUCTION_FILES.get(version)
    pins = read_json(VENUES / "manifest.json")["sha256"]
    if name is None or not pins.get(name) or record.get("instruction_sha256") != pins[name]:
        raise ValueError(f"instructions_version_hash_mismatch: {version}")


def inspect_run(run_dir: Path) -> tuple[list[dict], list[str], dict]:
    """Recheck reports and their invocation evidence instead of trusting meta flags."""
    if not (run_dir / "plan.json").is_file():
        errors = ["missing run plan"]
        errors.extend(f"{path.relative_to(run_dir)}: unjournaled report" for path in run_dir.rglob("report.json"))
        return [], errors, {}
    plan = read_json(run_dir / "plan.json")
    legacy_instructions = "instructions_version" not in plan
    if legacy_instructions:
        plan["instructions_version"] = "v1"
    errors, rows, events = [], [], []
    try:
        events = [json.loads(line) for line in event_lines((run_dir / "invocations.jsonl").read_bytes())]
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
        check_instruction_hash(inputs)
        if inputs["venue"] != plan["venue"]:
            raise ValueError("input venue differs from run plan")
        version = inputs.get("instructions_version", "v1" if legacy_instructions else None)
        if version != plan["instructions_version"]:
            raise ValueError("input instructions_version differs from run plan")
        if "models_text" in inputs:
            models_snapshot = "present"
            models_text = inputs["models_text"]
            if sha(models_text.encode("utf-8")) != inputs.get("models_sha256"):
                raise ValueError("models snapshot hash mismatch")
        else:
            models_snapshot = "absent_used_current"
            models_text = (VENUES / "models.json").read_text(encoding="utf-8")
            if sha(models_text.encode("utf-8")) != read_json(VENUES / "manifest.json")["sha256"].get("models.json"):
                raise ValueError("current models manifest mismatch")
        models = json.loads(models_text)
        if models_snapshot == "absent_used_current":
            for seat in plan["seats"]:
                if seat["backend"] in ("claude", "grok"):
                    minimum = models[seat["backend"]]["blind_seat_min_effort"]
                    effort = seat.get("effort")
                    if effort not in EFFORT_LEVELS or EFFORT_LEVELS.index(effort) < EFFORT_LEVELS.index(minimum):
                        raise ValueError("run_predates_effort_contract: live run must be re-run")
        validate_plan(plan, models)
        plan["models_snapshot"] = models_snapshot
        hash_keys = ["instruction_sha256", "profile_sha256"]
        if "models_sha256" in inputs:
            hash_keys.append("models_sha256")
        for key in hash_keys:
            if not isinstance(inputs.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", inputs[key]):
                raise ValueError(f"invalid input hash: {key}")
            hashes[key] = inputs[key]
        hashes["instructions_version"] = version
        plan["instruction_sha256"] = inputs["instruction_sha256"]
        plan["profile_sha256"] = inputs["profile_sha256"]
        plan.update(manifest_drift(inputs))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"run inputs: {exc}")
        models = read_json(VENUES / "models.json")
    plan["run_errors"] = list(errors)
    plan["excluded_seats"] = []
    plan["effort_seats"] = []
    for seat in plan["seats"]:
        sid, seat_dir = seat["id"], run_dir / seat["id"]
        problems, status, run_refusal = [], None, None
        effort = effort_record(seat, b"")
        seat_events = [event for event in events if event.get("seat") == sid]
        if [event.get("event") for event in seat_events] != ["start", "end"]:
            problems.append("unjournaled: expected exactly one start then one end")
        try:
            meta = read_json(seat_dir / "meta.json")
            if not isinstance(meta, dict):
                raise ValueError("metadata must be an object")
            status = meta.get("status")
            try:
                check_instruction_hash(meta)
            except ValueError:
                run_refusal = "instructions_version_hash_mismatch"
                raise
            if len(seat_events) == 2 and seat_events[1].get("status") != status:
                run_refusal = "journal_binding_mismatch"
                problems.append("journal_binding_mismatch: metadata status differs from journal end status")
            if seat["backend"] == "grok" and meta.get("host_configuration") != "isolated_home":
                run_refusal = "run_predates_effort_contract"
                raise ValueError("run_predates_effort_contract: live run must be re-run")
            if seat["backend"] != "mock" and "host_configuration" not in meta:
                run_refusal = "recorded_before_backend_registry"
                raise ValueError("recorded_before_backend_registry: live run must be re-run")
            if legacy_instructions:
                meta.setdefault("instructions_version", "v1")
            vendor = seat_vendor(seat)
            for key, value in {"seat": sid, "role": seat["role"], "backend": seat["backend"],
                               "vendor": vendor, "model_alias": seat["model_alias"], "effort": seat.get("effort"),
                               "isolation": ISOLATION[seat["backend"]], **hashes}.items():
                if meta.get(key) != value:
                    problems.append(f"metadata mismatch: {key}")
            cwd = Path(meta["working_directory"])
            if not cwd.is_absolute():
                problems.append("working directory must be absolute")
            if (seat["backend"] != "mock" and meta.get("host_configuration")
                    != BACKENDS[seat["backend"]]["host_configuration"]):
                problems.append("metadata mismatch: host_configuration")
            for key in ("prompt", "document", "instruction", "profile"):
                if (seat_dir / f"{key}.sha256").read_text().strip() != meta.get(f"{key}_sha256"):
                    problems.append(f"hash record mismatch: {key}")
            raw_file = "events.jsonl" if seat["backend"] in ("codex", "grok") else "raw.json"
            raw = (seat_dir / raw_file).read_bytes()
            output_sha = sha(raw)
            effort = effort_record(seat, raw)
            if any(key in meta for key in effort):
                for key, value in effort.items():
                    if key not in meta or meta[key] != value:
                        problems.append(f"metadata mismatch: {key}")
            if output_sha != meta.get("output_sha256"):
                problems.append("output_hash_mismatch: output/report hash mismatch")
            if len(seat_events) == 2:
                start, end = seat_events
                argv = start.get("argv")
                if (start.get("prompt_sha256") != meta.get("prompt_sha256") or not start.get("start_time")
                        or not isinstance(argv, list) or not argv or start.get("backend", seat["backend"]) != seat["backend"] or not end.get("end_time")
                        or end.get("output_sha256") != output_sha or end.get("exit_status") != meta.get("exit_status")):
                    problems.append("journal_binding_mismatch: journal evidence mismatch")
                if seat["backend"] != "mock":
                    expected_argv = BACKENDS[seat["backend"]]["argv"](
                        seat, cwd, Path(plan["out_dir"]) / sid, models, meta)
                    if argv != expected_argv:
                        problems.append("journal_binding_mismatch: journal argv differs from backend launch builder")
            if (meta.get("status") != "completed" or meta.get("exit_status") != 0
                    or meta.get("json_parsed") is not True or meta.get("validated") is not True
                    or vendor not in seat["document_providers_allowed"]):
                problems.append(f"seat not successful: {meta.get('status')}")
            if seat["backend"] == "codex":
                audit = audit_codex((seat_dir / raw_file).read_bytes(), cwd)
                if not audit["audit_clean"] or meta.get("audit_clean") is not True:
                    problems.append("Codex audit not clean")
            if seat["backend"] == "grok":
                audit_meta = {"resolved_models": [], "cost_usd": None}
                stream = [json.loads(line) for line in event_lines((seat_dir / raw_file).read_bytes())]
                if not all(isinstance(event, dict) for event in stream):
                    raise ValueError("Grok invalid_event: JSON event must be an object")
                init = [event for event in stream if event.get("type") == "system" and event.get("subtype") == "init"]
                if len(init) != 1:
                    problems.append("Grok audit: expected exactly one init event")
                else:
                    grok_init(init[0], audit_meta, True)
                    for key in ("tools", "mcp_servers", "skills_count", "slash_commands_count"):
                        if meta.get(key) != audit_meta.get(key):
                            problems.append(f"Grok audit metadata mismatch: {key}")
            report = read_json(seat_dir / "report.json")
            problems.extend(validate_report(report, seat["role"]))
            if sha((seat_dir / "report.json").read_bytes()) != meta.get("report_sha256"):
                problems.append("report_hash_mismatch: report hash mismatch")
            if not problems:
                rows.append({"seat": sid, "vendor": vendor, "model_alias": seat["model_alias"],
                             "effort": seat.get("effort"), "role": seat["role"], "decision": report["decision"],
                             "decision_probabilities": report["decision_probabilities"]})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            problems.append(str(exc))
        plan["effort_seats"].append({"seat": sid, "vendor": seat_vendor(seat), "role": seat["role"],
                                     "status": status, **effort, "flags": effort_flags(seat, effort, models)})
        if problems:
            if run_refusal or status == "completed" or not isinstance(status, str) or not status:
                reason = run_refusal or ("completed_seat_evidence_invalid" if status == "completed" else "seat_status_unavailable")
                plan["run_errors"].append(f"{reason}: {sid}: " + "; ".join(problems))
            else:
                plan["excluded_seats"].append({"id": sid, "vendor": seat_vendor(seat), "role": seat["role"],
                                               "reason": status, "details": problems})
        errors.extend(f"{sid}: {problem}" for problem in problems)
    return rows, errors, plan


def summarize(run_dir: Path, strict: bool = False) -> dict:
    rows, errors, plan = inspect_run(run_dir)
    if (strict and errors) or plan.get("run_errors") or not plan:
        raise ValueError("cannot summarize invalid run: " + "; ".join(plan.get("run_errors") or errors))
    vendors = {}
    for vendor in sorted({row["vendor"] for row in rows}):
        members = [row for row in rows if row["vendor"] == vendor]
        vendors[vendor] = {decision: math.fsum(row["decision_probabilities"][decision] for row in members) / len(members)
                           for decision in DECISIONS}
    contains_mock = any(seat["backend"] == "mock" for seat in plan["seats"])
    effort_seats = plan["effort_seats"]
    summary = {"venue": plan["venue"], "contains_mock": contains_mock, "live_run": not contains_mock,
               "instructions_version": plan["instructions_version"], "instruction_sha256": plan["instruction_sha256"],
               "profile_sha256": plan["profile_sha256"],
               "manifest_drift": plan["manifest_drift"], "manifest_drift_files": plan["manifest_drift_files"],
               "models_snapshot": plan["models_snapshot"],
               "seats": rows, "excluded_seats": plan["excluded_seats"], "vendor_probabilities": vendors,
               "effort_seats": effort_seats,
               "vendor_effort_counts": {
                   vendor: {
                       group: {"like_for_like": sum(row["effort_evidence"] == "reported_match" and not row["flags"]
                                                    for row in members),
                               "not_like_for_like": sum(row["effort_evidence"] != "reported_match" or bool(row["flags"])
                                                        for row in members)}
                       for group, ids in (("voting", {row["seat"] for row in rows}),
                                          ("excluded", {row["id"] for row in plan["excluded_seats"]}))
                       for members in [[row for row in effort_seats if row["vendor"] == vendor and row["seat"] in ids]]}
                   for vendor in sorted({seat_vendor(seat) for seat in plan["seats"]})},
               "vendor_seat_counts": {vendor: sum(row["vendor"] == vendor for row in rows)
                                      for vendor in sorted({seat_vendor(seat) for seat in plan["seats"]})},
               "missing_vote": sorted({seat_vendor(seat) for seat in plan["seats"]} - vendors.keys()),
               "insufficient_vendors": len(vendors) < 2,
               "panel_probabilities": {decision: math.fsum(v[decision] for v in vendors.values()) / len(vendors) if vendors else None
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
        sub = commands.add_parser(name)
        sub.add_argument("--run-dir", type=Path, required=True)
        if name == "summarize":
            sub.add_argument("--strict", action="store_true", help="refuse any failed or invalid seat")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return run_plan(args.plan, args.max_parallel, args.out_dir, args.allow_in_repo)
        if args.command == "validate":
            _, errors, plan = inspect_run(args.run_dir.resolve())
            print(json.dumps({"valid": not errors, "errors": errors,
                              "instructions_version": plan.get("instructions_version"),
                              "instruction_sha256": plan.get("instruction_sha256"),
                              "models_snapshot": plan.get("models_snapshot"),
                              "manifest_drift": plan.get("manifest_drift", False),
                              "manifest_drift_files": plan.get("manifest_drift_files", [])}, indent=2))
            return int(bool(errors))
        print(json.dumps(summarize(args.run_dir.resolve(), strict=args.strict), indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"venue_panel: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
