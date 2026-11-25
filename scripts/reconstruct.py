#!/usr/bin/env python3.11
"""Blind result reconstruction and offline provenance checks; standard library only."""
from __future__ import annotations

import argparse
from decimal import Decimal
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


ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "contracts/schemas"
TEMPLATE = ROOT / "contracts/reconstruction/BRIEF_TEMPLATE.md"
VENDORS = {"codex": "openai", "claude": "anthropic"}
TIMEOUT = 1800


def reject_constant(value):
    raise ValueError(f"non-finite JSON number: {value}")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject_constant)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(value):
    return type(value) is int or type(value) is float and math.isfinite(value)


def schema_errors(value, schema, document=None, path="$"):
    """Validate the deliberately small JSON Schema vocabulary used by this module."""
    if isinstance(schema, bool):
        return [] if schema else [f"{path}: forbidden property"]
    document = schema if document is None else document
    if "$ref" in schema:
        target = document
        for part in schema["$ref"].removeprefix("#/").split("/"):
            target = target[part]
        return schema_errors(value, target, document, path)
    errors = []
    if "oneOf" in schema and sum(not schema_errors(value, s, document, path) for s in schema["oneOf"]) != 1:
        errors.append(f"{path}: oneOf mismatch")
    types = {"object": isinstance(value, dict), "array": isinstance(value, list),
             "string": isinstance(value, str), "number": number(value),
             "integer": type(value) is int, "boolean": type(value) is bool, "null": value is None}
    expected = schema.get("type", list(types))
    if not any(types[t] for t in ([expected] if isinstance(expected, str) else expected)):
        return errors + [f"{path}: incorrect type"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: outside enum")
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: incorrect constant")
    if isinstance(value, dict):
        errors.extend(f"{path}.{k}: required" for k in schema.get("required", []) if k not in value)
        for key, child in value.items():
            errors.extend(schema_errors(child, schema.get("properties", {}).get(
                key, schema.get("additionalProperties", True)), document, f"{path}.{key}"))
    if isinstance(value, list):
        if "contains" in schema and not any(not schema_errors(child, schema["contains"], document) for child in value):
            errors.append(f"{path}: contains mismatch")
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{path}: minItems")
        for i, child in enumerate(value):
            errors.extend(schema_errors(child, schema.get("items", True), document, f"{path}[{i}]"))
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0) or ("pattern" in schema and re.fullmatch(schema["pattern"], value) is None):
            errors.append(f"{path}: invalid string")
    if number(value) and value < schema.get("minimum", -math.inf):
        errors.append(f"{path}: below minimum")
    return errors


def validate(value, schema):
    errors = schema_errors(value, read_json(SCHEMAS / schema))
    if errors:
        raise ValueError("invalid document: " + "; ".join(errors))


def resolve(base, name):
    return (base / name).resolve()


def inside(workspace, name):
    path = resolve(workspace, name)
    if not path.is_relative_to(workspace.resolve()):
        raise ValueError(f"outside workspace: {name}")
    return path


def context_markers(workspace):
    return [str(parent / name) for parent in (workspace, *workspace.parents)
            for name in (".git", "CLAUDE.md", "AGENTS.md") if (parent / name).exists()]


def published(base, pointer):
    path = resolve(base, pointer["path"])
    # Decimal preserves the precision of numeric JSON literals without a display field.
    value = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal, parse_constant=reject_constant)
    key = pointer["key"]
    for part in key[1:].split("/") if key.startswith("/") else [key]:
        part = part.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, list) else value[part]
    display = value.get("display") if isinstance(value, dict) else None
    value = value["value"] if isinstance(value, dict) else value
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)) or (isinstance(value, Decimal) and not math.isfinite(value)):
        raise ValueError(f"paper value must be a finite number: {path}:{key}")
    literal = str(value)
    if display is not None:
        match = re.match(r"[+-]?(?:\d[\d,]*)(?:\.\d+)?(?:[eE][+-]?\d+)?", display)
        if not match:
            raise ValueError("paper display must start with a numeric literal")
        literal = match.group()
    return {"path": str(path), "key": key, "sha256": sha(path), "value": value if type(value) is int else float(value),
            "literals": sorted({literal, literal.replace(",", ""), str(value)})}


def evidence_dir(workspace):
    """A separate branch of the temp tree, never an ancestor/sibling of workspace."""
    workspace = Path(workspace).resolve()
    return workspace.parent.parent / (workspace.parent.name + ".evidence")


def repository_path(root, path):
    path = Path(path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"path outside repository root: {path}")
    return path.relative_to(root).as_posix()


def manifests(spec_path, spec, root):
    inputs = [{"source": repository_path(root, resolve(spec_path.parent, item["path"])),
               "path": f"input_{n:03d}{Path(item['path']).suffix}",
               "sha256": item["sha256"]} for n, item in enumerate(spec["inputs"], 1)]
    pointers = {q["id"]: {"path": repository_path(root, resolve(spec_path.parent, q["paper_value"]["path"])),
                          "key": q["paper_value"]["key"],
                          "sha256": sha(resolve(spec_path.parent, q["paper_value"]["path"]))}
                for q in spec["quantities"]}
    return inputs, pointers


def scan_leaks(text, paper, source):
    for qid, value in paper.items():
        for literal in value["literals"]:
            # Letters/units and sentence punctuation do not extend a number.
            magnitude = literal.lstrip("+-")
            for candidate in {literal, magnitude}:
                if re.search(r"(?<![0-9])(?<![0-9][.])" + re.escape(candidate)
                             + r"(?![0-9]|[.][0-9])", text):
                    raise ValueError(f"value_leak_suspected: input={source} quantity={qid}")


def prepare(spec_path, root=ROOT):
    root = Path(root).resolve()
    spec_path = Path(spec_path).resolve()
    spec_name = repository_path(root, spec_path)
    spec = read_json(spec_path)
    validate(spec, "reconstruction_spec_v1.json")
    ids = [q["id"] for q in spec["quantities"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate quantity ids")
    inputs, pointers = manifests(spec_path, spec, root)
    if len({i["source"] for i in inputs}) != len(inputs):
        raise ValueError("duplicate inputs")
    # Values are used transiently for the blind-input scan, never persisted pre-run.
    paper = {q["id"]: published(spec_path.parent, q["paper_value"]) for q in spec["quantities"]}
    parent = Path(tempfile.mkdtemp(prefix="")).resolve()
    workspace = Path(tempfile.mkdtemp(prefix="", dir=parent)).resolve()
    evidence = evidence_dir(workspace)
    try:
        markers = context_markers(workspace)
        if markers:
            raise ValueError("refused_context_contamination: " + ", ".join(markers))
        for item in inputs:
            source = root / item["source"]
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"input_hash_mismatch: {source}")
            scan_leaks(data.decode("latin-1"), paper, source)
            (workspace / item["path"]).write_bytes(data)
        quantities = [{k: q[k] for k in ("id", "definition", "unit", "tolerance")} for q in spec["quantities"]]
        # Scan spec-contributed text before insertion, not the rendered template.
        # These are all its text fields (including roles and filename suffixes),
        # so no spec text is missed; kernel names, digests and tolerances are exempt.
        for q in quantities:
            for key in ("id", "definition", "unit"):
                scan_leaks(q[key], paper, f"{q['id']}.{key}")
        for source in spec["inputs"]:
            scan_leaks(Path(source["path"]).suffix, paper, "BRIEF.md")
            scan_leaks(source["role"], paper, "BRIEF.md")
        prompt = TEMPLATE.read_text(encoding="utf-8")
        prompt = prompt.replace("{INPUT_LIST}", json.dumps(
            [{"path": i["path"], "sha256": i["sha256"], "role": source["role"]}
             for i, source in zip(inputs, spec["inputs"])], indent=2))
        prompt = prompt.replace("{QUANTITY_LIST}", json.dumps(quantities, indent=2))
        (workspace / "BRIEF.md").write_text(prompt, encoding="utf-8")
        meta = {"workspace": str(workspace), "root": str(root), "spec_path": spec_name,
                "spec_sha256": sha(spec_path), "inputs": inputs, "paper_values": pointers,
                "interpreter": str(Path(sys.executable).resolve()),
                "brief_sha256": sha(workspace / "BRIEF.md"), "template_sha256": sha(TEMPLATE)}
        evidence.mkdir(mode=0o700)
        write_json(evidence / "workspace.json", meta)
        return workspace
    except BaseException:
        shutil.rmtree(parent)
        if evidence.exists():
            shutil.rmtree(evidence)
        raise


def save_workspace(workspace, meta):
    write_json(evidence_dir(workspace) / "workspace.json", {k: v for k, v in meta.items() if k != "spec"})


def load_workspace(workspace, *, root=None, retained=False):
    workspace = Path(workspace).resolve()
    meta = read_json(evidence_dir(workspace) / "workspace.json")
    if meta["workspace"] != str(workspace):
        raise ValueError("workspace identity mismatch")
    root = Path(root if root is not None else meta["root"]).resolve()
    spec_path = inside(root, meta["spec_path"])
    if sha(spec_path) != meta["spec_sha256"]:
        raise ValueError("stale_record: spec changed")
    spec = read_json(spec_path)
    validate(spec, "reconstruction_spec_v1.json")
    inputs, pointers = manifests(spec_path, spec, root)
    if meta["inputs"] != inputs or meta["paper_values"] != pointers:
        raise ValueError("stale_record: source or published manifest differs")
    for item in inputs:
        if sha(inside(root, item["source"])) != item["sha256"]:
            raise ValueError("stale_record: input changed")
        if not retained and sha(inside(workspace, item["path"])) != item["sha256"]:
            raise ValueError("stale_record: workspace input changed")
    artifacts = evidence_dir(workspace) / "artifacts" if retained else workspace
    if sha(inside(artifacts, "BRIEF.md")) != meta["brief_sha256"]:
        raise ValueError("stale_record: brief changed")
    meta["spec"] = spec  # Only in memory; never copy the spec into workspace.json.
    return workspace, meta


def codex_argv(workspace, output):
    return ["codex", "exec", "--sandbox", "workspace-write", "--skip-git-repo-check", "--json",
            "-c", "sandbox_workspace_write.network_access=false", "-c", 'web_search="disabled"',
            "-o", str(output), "-C", str(workspace), "-"]


def claude_argv(alias):
    return ["claude", "-p", "--model", alias, "--output-format", "json", "--verbose",
            "--tools", "Read,Write,Edit,Bash", "--allowedTools", "Read,Write,Edit,Bash",
            "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}']


def shell_tokens(raw):
    """Small literal-shell grammar: preserve operators, quotes and newline boundaries."""
    # Tokenize literal words with shlex, but retain quoted operators as arguments.
    word = r'''(?:[^\s;&|{}!<>()'"\\]+|'[^']*'|"(?:\\.|[^"\\])*"|\\[^\n])+'''
    pattern = re.compile(r"[ \t\r]+|\n|&&|\|\||<<-?|>>|[;&|{}!<>()]|" + word)
    tokens, offset = [], 0
    for match in pattern.finditer(raw):
        if match.start() != offset:
            raise ValueError("unparseable shell syntax")
        offset = match.end()
        token = match.group()
        if token.isspace() and token != "\n":
            continue
        if re.fullmatch(r"\n|&&|\|\||<<-?|>>|[;&|{}!<>()]", token):
            tokens.append((token, True, token))
        else:
            lexer = shlex.shlex(token, posix=True)
            lexer.commenters = ""
            lexer.whitespace_split = True
            values = list(lexer)
            if len(values) != 1 or any(c in token for c in ("$", "`")):
                raise ValueError("nonliteral shell word")
            tokens.append((values[0], False, token))
    if offset != len(raw):
        raise ValueError("unparseable shell syntax")
    return tokens


def command_violations(raw, workspace, interpreter, *, harness_wrapper=False):
    """Allow only saved Python scripts, bounded file utilities, and literal writes.

    harness_wrapper is true only for Codex command_execution events: that harness runs an
    argument list, so its one shell wrapper is a faithful quoting and may be unwrapped. A
    wrapper typed into a Claude Bash call goes through a real shell, which expands the
    wrapper's argument before the inner shell runs, so it is always refused there.
    """
    try:
        wrapper = shlex.split(raw)
    except ValueError:
        # A bare heredoc body may contain unmatched quotes; its grammar handles it.
        wrapper = []
    if wrapper and wrapper[0] in ("sh", "bash", "zsh", "/bin/sh", "/bin/bash", "/bin/zsh",
                                  "/usr/bin/sh", "/usr/bin/bash", "/usr/bin/zsh"):
        if not harness_wrapper or len(wrapper) != 3 or wrapper[1] not in ("-c", "-lc"):
            return [f"unapproved shell wrapper: {raw}"]
        # Unwrap exactly the harness layer. A nested wrapper fails the grammar below.
        raw = wrapper[2]
    violations = []

    def bad(simple, reason):
        violations.append(f"{reason}: {simple}")

    def relative(value):
        return (bool(value) and not value.startswith(("/", "~", "-")) and ".." not in value
                and not any(c in value for c in "$`*?[]:")
                and resolve(workspace, value).is_relative_to(workspace))

    # Collect only shell headers. Heredoc data are never tokenized as commands.
    headers, pending = [], []
    try:
        for line in raw.splitlines(keepends=True):
            if pending:
                delimiter, tabs, quoted = pending[0]
                body = line.rstrip("\r\n")
                if (body.lstrip("\t") if tabs else body) == delimiter:
                    pending.pop(0)
                elif not quoted and ("$" in body or "`" in body or body.endswith("\\")):
                    bad(raw, "nonliteral heredoc expansion")
                continue
            tokens = shell_tokens(line)
            for index, (value, operator, _) in enumerate(tokens):
                if operator and value in ("<<", "<<-"):
                    if index + 1 >= len(tokens) or tokens[index + 1][1]:
                        raise ValueError("missing heredoc delimiter")
                    delimiter, _, spelling = tokens[index + 1]
                    pending.append((delimiter, value == "<<-", "'" in spelling or '"' in spelling))
            headers.extend(tokens)
        if pending:
            raise ValueError("unterminated heredoc")
    except ValueError as exc:
        return [f"{exc}: {raw}"]

    allowed = {
        "ls": (r"-[alhtrSdRF]+|--all|--almost-all", set()),
        "cat": (r"-[bnsvET]+|--number", set()),
        "head": (r"-[0-9]+|-[qv]+", {"-n", "-c"}),
        "tail": (r"-[0-9]+|-[qv]+", {"-n", "-c"}),
        "wc": (r"-[clmwL]+", set()),
        "sort": (r"-[bdfgMhnruVs]+", {"-k", "-t", "-o", "-T"}),
        "uniq": (r"-[cdui]+", {"-f", "-s", "-w"}),
        "cut": (r"-s|--complement", {"-b", "-c", "-f", "-d"}),
        "mkdir": (r"-[pv]+", set()),
        "pwd": (r"-[LP]", set()),
        "shasum": (r"-[bctUw]+|--check", {"-a"}),
        "sha256sum": (r"-[bctw]+|--check|--tag", set()),
        "diff": (r"-[qsurbiwBEZa]+|--brief|--recursive", {"-U", "-C"}),
    }

    def simple(tokens, piped):
        label = " ".join(t[2] for t in tokens)
        words, redirects = [], []
        index = 0
        while index < len(tokens):
            value, operator, _ = tokens[index]
            if operator:
                if value not in ("<", ">", ">>", "<<", "<<-") or index + 1 == len(tokens) or tokens[index + 1][1]:
                    bad(label, "unapproved shell syntax")
                    return
                target = tokens[index + 1][0]
                if value not in ("<<", "<<-") and not relative(target):
                    bad(label, "outside or nonliteral redirection")
                redirects.append((value, target))
                index += 2
            else:
                words.append(value)
                index += 1
        writes = any(op in (">", ">>") for op, _ in redirects)
        heredoc = any(op in ("<<", "<<-") for op, _ in redirects)
        if not words:
            if not writes:
                bad(label, "missing executable or file write")
            return
        assignments = []
        while words and re.match(r"[A-Za-z_][A-Za-z_0-9]*=", words[0]):
            assignments.append(words.pop(0))
        if not words:
            bad(label, "assignment without interpreter")
            return
        exe, *args = words
        if exe in ("python3.11", "python3", interpreter):
            if any(not re.fullmatch(r"(?:PYTHONHASHSEED|PYTHONDONTWRITEBYTECODE|OMP_NUM_THREADS)=[0-9]+", a)
                   for a in assignments):
                bad(label, "unapproved environment assignment")
            if not args or not relative(args[0]):
                bad(label, "interpreter requires a workspace script without flags")
            if piped or any(op in ("<", "<<", "<<-") for op, _ in redirects):
                bad(label, "interpreter stdin is forbidden")
            for arg in args[1:]:
                candidate = arg.split("=", 1)[-1]
                if not relative(candidate.lstrip("-")):
                    bad(label, "outside or nonliteral script argument")
            return
        if assignments:
            bad(label, "assignments require the project interpreter")
        # A literal printf is supported only as a workspace file write.
        if exe == "printf":
            if not writes or heredoc or not args or args[0] not in ("%s", "%s\\n"):
                bad(label, "printf requires a literal workspace file write")
            return
        if exe not in allowed:
            bad(label, "unapproved executable")
            return
        if heredoc and (exe != "cat" or not writes):
            bad(label, "heredoc requires a workspace file write")
        switches, parameters = allowed[exe]
        options = True
        for arg in args:
            if arg == "--" and options:
                options = False
            elif options and arg in parameters:
                continue
            elif options and arg.startswith("-"):
                if re.fullmatch(switches, arg) is None:
                    bad(label, "unapproved utility option")
            elif not relative(arg):
                bad(label, "outside or nonliteral utility argument")

    parts, separators, part = [], [], []
    for token in headers:
        if token[1] and token[0] in (";", "&&", "||", "|", "\n", "{", "}", "!"):
            if part:
                parts.append(part)
                separators.append(token[0])
                part = []
            elif token[0] == "|":
                bad(raw, "empty pipeline command")
        else:
            part.append(token)
    if part:
        parts.append(part)
        separators.append("")
    for index, part in enumerate(parts):
        simple(part, index > 0 and separators[index - 1] == "|")
    if not parts:
        bad(raw, "no simple command")
    return violations


def audit_log(text, workspace, interpreter=None, *, require_work=False):
    """The transcript allowlist is advisory; it never establishes OS confinement."""
    workspace = Path(workspace).resolve()
    interpreter = interpreter or str(Path(sys.executable).resolve())
    violations, commands, file_events = [], [], []

    def command(raw, cwd=None, harness_wrapper=False):
        if isinstance(raw, list) and all(isinstance(t, str) for t in raw):
            raw = shlex.join(raw)
        if not isinstance(raw, str) or not raw.strip():
            violations.append("missing command")
            return
        commands.append(raw)
        base = resolve(workspace, cwd or ".")
        if not base.is_relative_to(workspace) or (cwd and ".." in str(cwd)):
            violations.append(f"outside command cwd: {base}: {raw}")
        violations.extend(command_violations(raw, base, interpreter, harness_wrapper=harness_wrapper))

    def content(block):
        if not isinstance(block, dict):
            violations.append("malformed content block")
        elif block.get("type") in ("text", "thinking", "redacted_thinking", "tool_result"):
            return
        elif block.get("type") == "tool_use":
            name, args = block.get("name"), block.get("input")
            if not isinstance(args, dict):
                violations.append("malformed tool input")
            elif name == "Bash":
                command(args.get("command"))
            elif name in ("Read", "Write", "Edit"):
                path = args.get("file_path")
                if not isinstance(path, str) or not path or ".." in path or not resolve(workspace, path).is_relative_to(workspace):
                    violations.append(f"outside or missing file-tool path: {name}: {path}")
                else:
                    file_events.append({"tool": name, "path": path})
            else:
                violations.append(f"unapproved tool: {name}")
        else:
            violations.append(f"unapproved content type: {block.get('type')}")

    def event(item):
        if not isinstance(item, dict):
            violations.append("malformed event")
            return
        kind = item.get("type")
        if kind in ("thread.started", "turn.started", "turn.completed"):
            return
        if kind in ("item.started", "item.updated", "item.completed"):
            child = item.get("item", {})
            if child.get("type") not in ("agent_message", "reasoning", "command_execution"):
                violations.append(f"unapproved item type: {child.get('type')}")
            else:
                event(child)
        elif kind == "command_execution":
            command(item.get("command"), item.get("cwd"), harness_wrapper=True)
        elif kind in ("agent_message", "reasoning", "message"):
            if isinstance(item.get("content"), list):
                for block in item["content"]:
                    content(block)
        elif kind in ("assistant", "user"):
            blocks = item.get("message", {}).get("content", [])
            if not isinstance(blocks, list):
                violations.append("malformed message content")
            else:
                for block in blocks:
                    content(block)
        elif kind == "system" and item.get("subtype") == "init":
            return
        elif kind == "result" and item.get("is_error") is False:
            return
        else:
            violations.append(f"unapproved event type: {kind}")

    try:
        if not text.strip():
            raise ValueError("empty event log")
        try:
            parsed = json.loads(text)
            events = parsed if isinstance(parsed, list) else [parsed]
        except json.JSONDecodeError:
            events = [json.loads(line) for line in text.splitlines() if line.strip()]
        if not events:
            raise ValueError("empty event log")
        for item in events:
            event(item)
    except (ValueError, TypeError, AttributeError):
        violations.append("malformed or empty event log")
    if require_work and not commands and not file_events:
        violations.append("no_work_observed")
    return {"audit_clean": not violations, "violations": violations, "commands": commands, "file_events": file_events}


def backend_metadata(text):
    models, efforts = set(), set()

    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in ("model", "resolved_model") and isinstance(child, str):
                    models.add(child)
                if key in ("effort", "reasoning_effort") and isinstance(child, str):
                    efforts.add(child)
                if key == "modelUsage" and isinstance(child, dict):
                    models.update(child)
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    try:
        walk(json.loads(text))
    except ValueError:
        for line in text.splitlines():
            try:
                walk(json.loads(line))
            except ValueError:
                pass
    return {"resolved_model": next(iter(models)) if len(models) == 1 else None,
            "effort": next(iter(efforts)) if len(efforts) == 1 else None}


def run(workspace, backend, isolation_evidence=None):
    workspace, meta = load_workspace(workspace)
    reconstructor = meta["spec"]["reconstructor"]
    if backend != reconstructor["backend"]:
        raise ValueError("backend differs from spec")
    vendor = reconstructor.get("vendor") if backend == "mock" else VENDORS[backend]
    if vendor == meta["spec"]["author_vendor"]:
        raise ValueError("refused_same_vendor")
    if context_markers(workspace):
        raise ValueError("refused_context_contamination")
    expected = {"BRIEF.md", *(i["path"] for i in meta["inputs"])}
    if "run" in meta or {p.name for p in workspace.iterdir()} != expected:
        raise ValueError("run requires a fresh prepared workspace")
    evidence = evidence_dir(workspace)
    transcript = evidence / "events.jsonl"
    confinement = None
    if isolation_evidence is not None:
        source = Path(isolation_evidence).resolve()
        confinement = {"path": str(evidence / "isolation-evidence.json"), "sha256": sha(source)}
        shutil.copyfile(source, confinement["path"])
    if backend == "mock":
        fixture = resolve((Path(meta["root"]) / meta["spec_path"]).parent, reconstructor["fixture"])
        for name in ("RESULTS.json", "REPORT.md"):
            shutil.copyfile(fixture / name, workspace / name)
        # Mock code is included only so rerunnable synthetic calculations can be checked.
        for path in fixture.glob("*.py"):
            shutil.copyfile(path, workspace / path.name)
        canned = fixture / "events.jsonl"
        transcript.write_bytes(canned.read_bytes() if canned.exists() else b'{"type":"agent_message","text":"fixture"}\n')
        returncode = 0
    else:
        env = os.environ.copy()
        overrides = ("OPENAI_BASE_URL", "OPENAI_API_BASE") if backend == "codex" else (
            "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY")
        if any(env.get(key) for key in overrides):
            raise ValueError("refused_vendor_routing_override")
        env["GIT_CEILING_DIRECTORIES"] = str(workspace.parent)
        argv = codex_argv(workspace, evidence / "last_message.txt") if backend == "codex" else claude_argv(reconstructor["model_alias"])
        try:
            result = subprocess.run(argv, cwd=workspace, input=(workspace / "BRIEF.md").read_bytes(),
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=TIMEOUT)
            output, error, returncode = result.stdout, result.stderr, result.returncode
        except subprocess.TimeoutExpired as exc:
            output, error, returncode = exc.stdout or b"", exc.stderr or b"", None
        except OSError as exc:
            output, error, returncode = b"", str(exc).encode(), None
        transcript.write_bytes(output)
        (evidence / "stderr.txt").write_bytes(error)
    event_text = transcript.read_text(encoding="utf-8", errors="replace")
    audit = audit_log(event_text, workspace, meta["interpreter"], require_work=backend != "mock")
    if returncode != 0:
        audit["violations"].append("backend failed or timed out")
        audit["audit_clean"] = False
    meta["run"] = {"backend": backend, "vendor": vendor, "isolation": "audited", "contains_mock": backend == "mock",
                   "returncode": returncode, "transcript_sha256": sha(transcript), "audit": audit,
                   "isolation_evidence": confinement,
                   **backend_metadata(event_text),
                   "output_hashes": {p.relative_to(workspace).as_posix(): sha(inside(workspace, p))
                                     for p in workspace.rglob("*")
                                     if p.is_file() and p.relative_to(workspace).as_posix() not in expected}}
    artifacts = evidence / "artifacts"
    artifacts.mkdir()
    for name in ("BRIEF.md", *meta["run"]["output_hashes"]):
        source = inside(workspace, name)
        target = artifacts / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    save_workspace(workspace, meta)
    return meta["run"]


def results_rows(workspace, quantities):
    path = inside(workspace, "RESULTS.json")
    rows = read_json(path) if path.exists() else []
    if not isinstance(rows, list):
        raise ValueError("RESULTS.json must be an array")
    grouped = {q["id"]: [] for q in quantities}
    scripts = {}
    for row in rows:
        fields = {"id", "reading", "primary", "value", "ci_low", "ci_high", "ci_method", "n", "script"}
        if not isinstance(row, dict) or set(row) != fields or not isinstance(row["id"], str) or row["id"] not in grouped:
            raise ValueError("invalid result entry or unknown quantity")
        if type(row["primary"]) is not bool or not isinstance(row["reading"], str) or not row["reading"].strip():
            raise ValueError("invalid reading or primary marker")
        if any(row[k] is not None and not number(row[k]) for k in ("value", "ci_low", "ci_high")):
            raise ValueError("non-numeric result")
        if (row["ci_low"] is None) != (row["ci_high"] is None) or (row["ci_low"] is not None and row["ci_low"] > row["ci_high"]):
            raise ValueError("invalid interval")
        if row["n"] is not None and (type(row["n"]) is not int or row["n"] < 0):
            raise ValueError("invalid sample size")
        if row["ci_method"] is not None and not isinstance(row["ci_method"], str):
            raise ValueError("invalid interval method")
        if not isinstance(row["script"], str) or not row["script"] or ".." in row["script"] or Path(row["script"]).is_absolute():
            raise ValueError("script must be workspace-relative")
        script = inside(workspace, row["script"])
        scripts[row["script"]] = sha(script)
        grouped[row["id"]].append(row)
    for entries in grouped.values():
        if entries and (sum(e["primary"] for e in entries) != 1 or len({e["reading"] for e in entries}) != len(entries)):
            raise ValueError("each quantity needs unique readings and exactly one primary")
    return grouped, scripts


def matches(value, paper, tolerance):
    if value is None:
        return False
    return value == paper if tolerance == "exact" else abs(value - paper) <= max(tolerance["abs"], tolerance["rel"] * abs(paper))


def referee_section(text):
    match = re.search(r"^## Things a referee should know\s*\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
    return match[1].strip() if match else None


def compare(workspace, *, persist=True, root=None, retained=False):
    workspace, meta = load_workspace(workspace, root=root, retained=retained)
    root = Path(root if root is not None else meta["root"]).resolve()
    artifacts = evidence_dir(workspace) / "artifacts" if retained else workspace
    executed = meta["run"]
    reconstructor = meta["spec"]["reconstructor"]
    backend = reconstructor["backend"]
    vendor = reconstructor["vendor"] if backend == "mock" else VENDORS[backend]
    if executed["backend"] != backend or executed["vendor"] != vendor or executed["contains_mock"] != (backend == "mock"):
        raise ValueError("run provenance differs from spec")
    if vendor == meta["spec"]["author_vendor"]:
        raise ValueError("refused_same_vendor")
    evidence = evidence_dir(workspace)
    transcript = evidence / "events.jsonl"
    if sha(transcript) != executed["transcript_sha256"]:
        raise ValueError("stale_record: transcript changed")
    reasons = []
    for name, digest in executed["output_hashes"].items():
        try:
            unchanged = sha(inside(artifacts, name)) == digest
        except OSError:
            unchanged = False
        if not unchanged:
            if name != "RESULTS.json":
                raise ValueError("stale_record: output changed")
            reasons.append("stale_run_output: RESULTS.json")
    quantities = meta["spec"]["quantities"]
    try:
        grouped, scripts = results_rows(artifacts, quantities)
    except (OSError, ValueError, KeyError, TypeError, UnicodeError, OverflowError) as exc:
        grouped, scripts = {q["id"]: [] for q in quantities}, {}
        detail = "missing or unreadable result/script" if isinstance(exc, OSError) else str(exc)
        reasons.append(f"malformed_results: {detail}")
    audit = audit_log(transcript.read_text(encoding="utf-8", errors="replace"), workspace,
                      meta["interpreter"], require_work=backend != "mock")
    if executed["returncode"] != 0:
        audit["violations"].append("backend failed or timed out")
        audit["audit_clean"] = False
    audit["audit_clean"] = audit["audit_clean"] and executed["audit"]["audit_clean"]
    audit["violations"] = sorted(set(audit["violations"] + executed["audit"]["violations"]))
    table = []
    for q in quantities:
        entries = grouped[q["id"]]
        primary = next((e["value"] for e in entries if e["primary"]), None)
        paper = published((root / meta["spec_path"]).parent, q["paper_value"])["value"]
        verdict = "match" if matches(primary, paper, q["tolerance"]) else (
            "match_non_primary" if any(not e["primary"] and matches(e["value"], paper, q["tolerance"]) for e in entries)
            else "mismatch" if any(e["value"] is not None for e in entries) else "not_computed")
        table.append({"id": q["id"], "claim_id": q.get("claim_id"), "headline": q["headline"], "unit": q["unit"],
                      "tolerance": q["tolerance"], "verdict": verdict, "paper_value": paper,
                      "primary_value": primary, "difference": None if primary is None else primary - paper, "readings": entries})
        if q["headline"] and verdict != "match":
            reasons.append(f"{q['id']}: {verdict}")
    if not audit["audit_clean"]:
        reasons.append("audit_not_clean")
    if executed["contains_mock"]:
        reasons.append("contains_mock")
    report_path = inside(artifacts, "REPORT.md")
    referee = referee_section(report_path.read_text(encoding="utf-8")) if report_path.exists() else None
    if referee is None:
        reasons.append("missing_referee_section")
    if "RESULTS.json" not in executed["output_hashes"] or "REPORT.md" not in executed["output_hashes"]:
        reasons.append("missing_run_output")
    if executed["isolation"] != "audited":
        reasons.append("unsupported_isolation")
    confinement = executed.get("isolation_evidence")
    if confinement and sha(confinement["path"]) != confinement["sha256"]:
        raise ValueError("stale_record: isolation evidence changed")
    record = {"schema_version": "reconstruction_record_v1", "id": meta["spec"]["id"], "level": meta["spec"]["level"],
              "workspace": str(workspace), "spec_path": meta["spec_path"], "spec_sha256": meta["spec_sha256"],
              "inputs": [dict(i, role=source["role"]) for i, source in zip(meta["inputs"], meta["spec"]["inputs"])],
              "paper_values": {qid: dict(pointer, **{k: value for k, value in published(root, pointer).items()
                                                     if k in ("value", "literals")})
                               for qid, pointer in meta["paper_values"].items()},
              "brief_sha256": meta["brief_sha256"],
              "results_sha256": executed["output_hashes"].get("RESULTS.json"),
              "report_sha256": executed["output_hashes"].get("REPORT.md"), "scripts": scripts,
              "transcript_sha256": sha(transcript), "reconstructor": {"backend": backend, "vendor": vendor,
              **backend_metadata(transcript.read_text(encoding="utf-8", errors="replace"))},
              "author_vendor": meta["spec"]["author_vendor"], "isolation": "audited",
              "isolation_evidence": confinement, "audit_clean": audit["audit_clean"],
              "audit": audit, "contains_mock": executed["contains_mock"], "quantities": table,
              "things_a_referee_should_know": referee, "overall": "fail" if reasons else "advisory_pass", "reasons": reasons}
    validate(record, "reconstruction_record_v1.json")
    path = evidence / "record.json"
    if persist:
        write_json(path, record)
    return path, record


def check(record_path, root, *, allow_advisory=False):
    record_path = Path(record_path).resolve()
    record = read_json(record_path)
    validate(record, "reconstruction_record_v1.json")
    try:
        # Rebuild from durable output evidence and the explicitly selected repository.
        # The original temporary workspace is neither read nor required.
        _, derived = compare(record["workspace"], persist=False, root=Path(root), retained=True)
        if derived != record:
            raise ValueError("record differs from bound evidence")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"stale_record: {exc}") from exc
    if record["contains_mock"]:
        raise ValueError("mock_record")
    if not record["audit_clean"] or record["overall"] == "fail":
        raise ValueError("reconstruction_failed")
    if record["overall"] == "advisory_pass" and not allow_advisory:
        raise ValueError("advisory_only")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--spec", required=True)
    prepare_parser.add_argument("--root", default=str(ROOT))
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--workspace", required=True)
    run_parser.add_argument("--backend", choices=("codex", "claude", "mock"), required=True)
    sub.add_parser("compare").add_argument("--workspace", required=True)
    run_parser.add_argument("--isolation-evidence")
    check_parser = sub.add_parser("check")
    check_parser.add_argument("--record", required=True)
    check_parser.add_argument("--root", required=True)
    check_parser.add_argument("--allow-advisory", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            print(json.dumps({"workspace": str(prepare(args.spec, args.root))}))
        elif args.command == "run":
            result = run(args.workspace, args.backend, args.isolation_evidence)
            print(json.dumps(result, sort_keys=True))
            return 0 if result["audit"]["audit_clean"] else 1
        elif args.command == "compare":
            path, record = compare(args.workspace)
            print(json.dumps({"record": str(path), "overall": record["overall"], "reasons": record["reasons"]}))
            return 0 if record["overall"] == "pass" else 1
        else:
            check(args.record, args.root, allow_advisory=args.allow_advisory)
            print(json.dumps({"ok": True}))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
