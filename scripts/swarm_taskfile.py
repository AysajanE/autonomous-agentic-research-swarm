"""Shared parsing and linting for research-swarm task files.

The frontmatter parser intentionally implements only the repository's YAML
subset.  In addition to the historical scalar and list forms, task schema v2
accepts inline mappings (used by ``budgets``) and exactly one nested
list-of-mappings level for ``success_criteria`` and ``inputs``::

    success_criteria:
      - id: SC1
        statement: "The output exists"
        verification: "test -f reports/output.json"
    inputs:
      - path: data/processed_manifest/input.json
        sha256: 0123...cdef
        comparison_basis: true

No general-purpose YAML features (anchors, folded scalars, or deeper nesting)
are supported.  Historical task parsing remains unchanged for all other list
keys, including its quote-stripping behavior.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import posixpath
import re
from typing import Iterable, Mapping, Sequence


# Finite instruction/configuration names; never scan homes or open token stores.
HOST_CONFIGURATION_ALLOWLIST = {
    "codex": ("~/.codex/AGENTS.md", "~/.codex/AGENTS.override.md", "~/.codex/config.toml",
              "~/.codex/memories/MEMORY.md", "~/.codex/memories/memory_summary.md",
              "/etc/codex/AGENTS.md", "/etc/codex/config.toml", "/etc/codex/managed_config.toml",
              "/etc/codex/requirements.toml"),
    "claude": ("~/.claude/CLAUDE.md", "~/.claude/settings.json", "~/.claude/settings.local.json",
               "/Library/Application Support/ClaudeCode/CLAUDE.md",
               "/Library/Application Support/ClaudeCode/managed-settings.json",
               "/etc/claude-code/CLAUDE.md", "/etc/claude-code/managed-settings.json"),
}
RUN_RECORD_SYSTEM_ROOTS = ("/usr/", "/bin/", "/opt/homebrew/")


def run_record_host_paths(text: str, *, ignore_url_exemptions: bool = False) -> list[re.Match[str]]:
    """The machine-independent host-path detector shared by writers and gate.

    Matches retain spans so the writer replaces exactly what the gate rejects.
    URL paths (except file:), known placeholders, pinned executable roots and
    exact configuration/sandbox tokens are the only exemptions. The writer's
    final cleanup can ignore URL exemptions without changing gate detection.
    """
    # An option prefix counts only at a token start, so `plan-b/x.csv` stays a relative identifier.
    boundary = r'(?:(?<![A-Za-z0-9_./~<\\])|(?<=\\n)|(?<=\\t)|(?<=\\")|(?<=(?<![\w./~-])-[A-Za-z]))'
    path_chars = r'''[^\s"'<>`\\,;)\]}]'''
    right = r'''(?=$|[\s"',;)\]}])'''
    allowed = {"/tmp", "/dev/null"} | {
        path for paths in HOST_CONFIGURATION_ALLOWLIST.values()
        for path in paths if path.startswith("/")
    }
    exemptions = []
    if not ignore_url_exemptions:
        # Find the delimiter before scanning the scheme, so scheme-like runs
        # without :// cannot trigger repeated, overlapping regex searches.
        scheme_start = re.compile(boundary + r'(?!file:)[A-Za-z]', re.IGNORECASE)
        # Match the old IGNORECASE character class, including its four Unicode letters.
        scheme_chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+.-İıſK'
        url_body = re.compile(r'''[^\s"'<>]+''')
        consumed = 0
        for delimiter in re.finditer('://', text):
            if delimiter.start() < consumed:
                continue
            start = delimiter.start()
            while start > consumed and text[start - 1] in scheme_chars:
                start -= 1
            scheme = scheme_start.search(text, start, delimiter.start() + 1)
            body = url_body.match(text, delimiter.end()) if scheme is not None else None
            if body is not None:
                exemptions.append((scheme.start(), body.end()))
                consumed = body.end()
    exemptions.extend(match.span() for match in re.finditer(
        r'<(?:CHECKOUT|HOME|WORKTREE|HOST_PATH)>(?:/' + path_chars + r'*)?', text))
    exemptions.extend(match.span() for match in re.finditer(
        boundary + '(?:' + '|'.join(re.escape(path) for path in sorted(allowed)) + ')' + right, text))
    starts: list[int] = []
    ends: list[int] = []
    for start, end in sorted(exemptions):
        starts.append(start)
        ends.append(max(end, ends[-1] if ends else 0))
    return [match for match in re.finditer(boundary + '/' + path_chars + '+', text)
            if not ((index := bisect_right(starts, match.start()) - 1) >= 0
                    and match.start() < ends[index])
            and not posixpath.normpath(match.group()).startswith(RUN_RECORD_SYSTEM_ROOTS)]


def _redact_host_paths(value: object, repo: Path) -> object:
    if isinstance(value, str):
        # Redaction must never lose the record it guards: an unresolvable root falls back to
        # its literal text, and the detector still placeholders any absolute path left.
        try:
            resolved = str(repo.resolve())
        except (OSError, RuntimeError):
            resolved = str(repo)
        roots = {resolved, str(repo), resolved.removeprefix("/private")}
        for checkout in sorted(roots, key=len, reverse=True):
            if len(checkout) > 1:
                value = re.sub(re.escape(checkout) + r"(?![\w.-])", "<CHECKOUT>", value)
        home = str(Path.home())
        if len(home) > 1:
            value = re.sub(re.escape(home) + r"(?![\w.-])", "<HOME>", value)
        # Replacements can expose paths previously covered by a URL. Bound the
        # work to three passes; the last ignores URLs to remove every such path.
        for ignore_urls in (False, False, True):
            if ignore_urls and not run_record_host_paths(value):
                return value  # Already clean with URL exemptions: keep legitimate URLs.
            matches = run_record_host_paths(value, ignore_url_exemptions=ignore_urls)
            if not matches:
                return value
            pieces: list[str] = []
            end = 0
            for match in matches:
                pieces.extend((value[end:match.start()], "<HOST_PATH>"))
                end = match.end()
            pieces.append(value[end:])
            value = "".join(pieces)
        return value
    if isinstance(value, (list, tuple)):
        return [_redact_host_paths(item, repo) for item in value]
    if isinstance(value, dict):
        return {_redact_host_paths(key, repo): ("<WORKTREE>" if key == "worktree" and isinstance(item, str)
                       and item.startswith("/")
                       else _redact_host_paths(item, repo)) for key, item in value.items()}
    return value


def artifact_quote_challenge(
    *, raw: bytes, seed: str, task_id: str, claim_id: str, path: str,
) -> tuple[int, str]:
    """Select one deterministic non-blank line; zero means no challenge exists."""
    lines = raw.decode("utf-8", errors="replace").splitlines()
    candidates = [(number, text) for number, text in enumerate(lines, start=1) if text.strip()]
    if not candidates:
        return 0, ""
    selector = hashlib.sha256(
        f"{seed}\0{task_id}\0{claim_id}\0{path}\0quoted-span".encode("utf-8")
    ).digest()
    index = int.from_bytes(selector[:8], "big") % len(candidates)
    return candidates[index]


TASK_SCHEMA_VERSION = "research_swarm.task.v2"
TASK_SCHEMA_MARKER = "task_schema"
TASK_KIND_VALUES = (
    "etl",
    "analysis",
    "validation",
    "writing",
    "lit_review",
    "model",
    "proof",
    "bridge",
    "ops",
    "integrity_audit",
    "repair",
)
COMPLEXITY_TIER_VALUES = ("S", "M", "L")
CHECKPOINT_CONTRACT_VALUES = ("none", "progress_file")
NETWORK_COMMAND_TOKENS = ("curl", "wget", "http://", "https://")

REQUIRED_FRONTMATTER_KEYS = (
    "task_id",
    "title",
    "workstream",
    "role",
    "priority",
    "dependencies",
    "allowed_paths",
    "disallowed_paths",
    "outputs",
    "gates",
    "stop_conditions",
)
TASK_V2_REQUIRED_FRONTMATTER_KEYS = (
    TASK_SCHEMA_MARKER,
    "task_kind",
    "complexity_tier",
    "success_criteria",
    "budgets",
    # checkpoint_contract is required only for L tasks (§4.4); S/M default
    # to "none" when absent — enforced in the tier rule below
    "recon_required",
    "inputs",
)
SUCCESS_CRITERION_KEYS = ("id", "statement", "verification")
TASK_BUDGET_KEYS = ("max_wall_clock", "max_tokens", "max_cost_usd")
TASK_INPUT_REFERENCE_KEYS = ("path", "manifest")
PREREG_LOCK_SCHEMA_VERSION = "research_swarm.prereg_lock.v1"
PREREG_PHASE_FILES = {
    "2a": "docs/prereg/data_construction.lock.md",
    "2b": "docs/prereg/analysis_plan.lock.md",
    "lock_a": "docs/prereg/lock_a.md",
    "lock_b": "docs/prereg/lock_b.md",
}

_NESTED_MAPPING_LIST_KEYS = {"success_criteria", "inputs"}
_NESTED_MAPPING_BLOCK_KEYS = {"budgets", "triage"}
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_DURATION_RE = re.compile(r"^(?P<value>(?:\d+(?:\.\d*)?|\.\d+))(?P<unit>[hms])$", re.IGNORECASE)
_TOKEN_COUNT_RE = re.compile(r"^(?P<value>(?:\d+(?:\.\d*)?|\.\d+))(?P<unit>[kmb]?)$", re.IGNORECASE)
_PREREG_HYPOTHESIS_RE = re.compile(
    r"^\s*-\s+(?P<id>H[A-Za-z0-9._-]+):\s+(?P<statement>\S.*)$",
    re.MULTILINE,
)


import shlex as _shlex

GATE_INTERPRETER_ALLOWLIST = ("python", "python3", "make")


def gate_command_violation(gate: str) -> str | None:
    """One rule for both lint and execution (§4.0 #12 hardened for M2): a
    gate is only `make <target>...` or `python[3] <repo-relative .py> [args]`.
    Inline code (-c), module execution (-m), and stdin (-) are rejected — an
    autonomously-authored gate can never be an arbitrary-code channel."""
    if not isinstance(gate, str) or not gate.strip():
        return "gate_empty"
    if gate.rstrip().endswith(("'", '"')):
        return "gate_ends_in_quote"
    try:
        argv = _shlex.split(gate)
    except ValueError as exc:
        return f"gate_parse_error:{exc}"
    if not argv:
        return "gate_empty"
    interpreter = argv[0]
    if interpreter != Path(interpreter).name:
        return f"gate_interpreter_path_qualified:{interpreter}"
    if interpreter not in GATE_INTERPRETER_ALLOWLIST:
        return f"gate_interpreter_not_allowlisted:{interpreter}"
    rest = argv[1:]
    if interpreter == "make":
        # No flags at all: `make <target>...` only. -C (and any other flag)
        # is rejected outright — an approved gate must never point make at an
        # external directory's Makefile (verification-pass BLOCKER).
        for token in rest:
            if token.startswith("-"):
                return f"gate_make_flag_forbidden:{token}"
        return None
    # python / python3
    for token in rest:
        if token in ("-c", "-m", "-"):
            return f"gate_code_execution_forbidden:{token}"
        # --task-kind is kernel-injected authority (the Judge/merge queue supply
        # the frontmatter-authoritative kind); a task that authors it — or any
        # abbreviated prefix argparse would resolve to it (--task-k...) — into
        # its own gate command is attempting to select a weaker science-gate form.
        if token.startswith("--task-k"):
            return "gate_task_kind_author_supplied"
    script = next((token for token in rest if not token.startswith("-")), None)
    if script is None:
        return "gate_python_requires_script"
    if not script.endswith(".py"):
        return f"gate_python_script_must_be_py:{script}"
    if script.startswith("/") or script.startswith("~") or ".." in script.replace("\\", "/").split("/"):
        return f"gate_python_script_outside_repo:{script}"
    return None


TASK_ID_BRANCH_RE = re.compile(r"^(T\d{3})(?=[_-]|$)")


def _parse_new_scalar(value: str) -> object:
    """Parse scalar types only inside v2 mappings.

    Top-level and historical list scalars deliberately retain their old string
    representation so existing task files remain byte-compatible at the parser
    boundary.
    """
    stripped = value.strip()
    if stripped.startswith('"') and stripped.endswith('"'):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(parsed, str):
                return parsed
    stripped = stripped.strip("'\"")
    lowered = stripped.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if re.fullmatch(r"[-+]?\d+", stripped):
        try:
            return int(stripped)
        except ValueError:
            pass
    if re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+)", stripped):
        try:
            return float(stripped)
        except ValueError:
            pass
    return stripped


def _split_inline_mapping_items(value: str) -> list[str] | None:
    items: list[str] = []
    start = 0
    quote: str | None = None
    escaped = False
    for index, char in enumerate(value):
        if escaped:
            escaped = False
            continue
        if char == "\\" and quote is not None:
            escaped = True
            continue
        if quote is not None:
            if char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
        elif char == ",":
            items.append(value[start:index].strip())
            start = index + 1
    if quote is not None:
        return None
    items.append(value[start:].strip())
    return items


def _split_inline_mapping(value: str) -> dict[str, object] | None:
    if not (value.startswith("{") and value.endswith("}")):
        return None
    inner = value[1:-1].strip()
    if not inner:
        return {}
    out: dict[str, object] = {}
    items = _split_inline_mapping_items(inner)
    if items is None:
        return None
    for item in items:
        if ":" not in item:
            return None
        key, raw_value = item.split(":", 1)
        key = key.strip()
        if not key:
            return None
        out[key] = _parse_new_scalar(raw_value)
    return out


def _parse_nested_mapping_scalar(list_key: str, field_key: str, value: str) -> object:
    """Keep hashes and criterion text as strings; type only declared booleans."""
    if list_key == "inputs" and field_key == "comparison_basis":
        return _parse_new_scalar(value)
    return value.strip().strip("'\"")


def parse_task_id_from_branch(branch_name: str) -> str | None:
    match = TASK_ID_BRANCH_RE.match(branch_name)
    return match.group(1) if match else None


def parse_prereg_lock_text(
    text: str,
    *,
    expected_phase: str | None = None,
) -> tuple[dict[str, object] | None, str | None]:
    """Parse one phased preregistration lock without a YAML dependency.

    The body hash is over the exact UTF-8 bytes following the closing header
    delimiter. Header fields are intentionally scalar-only.
    """
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return None, "missing_prereg_header"
    end_index = next(
        (index for index in range(1, len(lines)) if lines[index].strip() == "---"),
        None,
    )
    if end_index is None:
        return None, "unterminated_prereg_header"

    header: dict[str, object] = {}
    for raw_line in lines[1:end_index]:
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if ":" not in line:
            return None, f"invalid_prereg_header_line:{line}"
        key, raw_value = line.split(":", 1)
        key = key.strip()
        value = raw_value.strip().strip("'\"")
        if not key or key in header:
            return None, f"invalid_prereg_header_key:{key}"
        if value.lower() in {"null", "~"}:
            header[key] = None
        elif key == "lock_version" and re.fullmatch(r"\d+", value):
            header[key] = int(value)
        else:
            header[key] = value

    if header.get("schema_version") != PREREG_LOCK_SCHEMA_VERSION:
        return None, f"invalid_prereg_schema:{header.get('schema_version')}"
    phase = header.get("phase")
    if phase not in PREREG_PHASE_FILES:
        return None, f"invalid_prereg_phase:{phase}"
    if expected_phase is not None and phase != expected_phase:
        return None, f"prereg_phase_mismatch:{phase}!={expected_phase}"
    if header.get("status") not in {"draft", "locked"}:
        return None, f"invalid_prereg_status:{header.get('status')}"

    body = "".join(lines[end_index + 1 :])
    body_sha256 = hashlib.sha256(body.encode("utf-8")).hexdigest()
    locked_sha256 = header.get("locked_sha256")
    active = (
        header.get("status") == "locked"
        and isinstance(locked_sha256, str)
        and bool(_SHA256_RE.fullmatch(locked_sha256))
        and locked_sha256.lower() == body_sha256
    )
    hypotheses = [
        {"hypothesis_id": match.group("id"), "statement": match.group("statement").strip()}
        for match in _PREREG_HYPOTHESIS_RE.finditer(body)
    ]
    return {
        **header,
        "body": body,
        "body_sha256": body_sha256,
        "active": active,
        "hypotheses": hypotheses,
    }, None


def load_prereg_lock(
    path: Path,
    *,
    expected_phase: str | None = None,
) -> tuple[dict[str, object] | None, str | None]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return None, f"prereg_lock_read_error:{type(exc).__name__}:{exc}"
    return parse_prereg_lock_text(text, expected_phase=expected_phase)


def active_prereg_hypothesis_ids(repo_root: Path) -> set[str] | None:
    """Return the active analysis-lock namespace, or None while still draft."""
    path = repo_root / PREREG_PHASE_FILES["2b"]
    lock, error = load_prereg_lock(path, expected_phase="2b")
    if error is not None or lock is None or lock.get("active") is not True:
        return None
    return {
        item["hypothesis_id"]
        for item in lock.get("hypotheses", [])
        if isinstance(item, dict) and isinstance(item.get("hypothesis_id"), str)
    }


def parse_task_frontmatter(text: str) -> dict[str, object] | None:
    lines = text.splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        return None

    end_idx = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            end_idx = index
            break
    if end_idx is None:
        return None

    has_schema_marker = any(
        re.match(rf"^\s*{re.escape(TASK_SCHEMA_MARKER)}\s*:", raw_line)
        for raw_line in lines[1:end_idx]
    )

    data: dict[str, object] = {}
    current_list_key: str | None = None
    current_mapping: dict[str, object] | None = None
    current_mapping_block: str | None = None
    for raw_line in lines[1:end_idx]:
        line = raw_line.split("#", 1)[0].rstrip()
        if line.strip() == "":
            continue

        # block-style nested mapping (budgets:/triage: with indented fields —
        # the §4.4 snippet's own notation)
        if current_mapping_block is not None:
            block_field = re.match(r"^\s+([A-Za-z_][A-Za-z0-9_]*):\s*(.*)\s*$", line)
            if block_field is not None and line.startswith((" ", "\t")):
                target = data.get(current_mapping_block)
                if isinstance(target, dict):
                    target[block_field.group(1)] = _parse_nested_mapping_scalar(
                        current_mapping_block,
                        block_field.group(1),
                        block_field.group(2),
                    )
                continue
            current_mapping_block = None

        list_match = re.match(r"^\s*-\s+(.*)\s*$", line)
        if current_list_key is not None and list_match is not None:
            current = data.get(current_list_key)
            value = list_match.group(1).strip()
            if (
                has_schema_marker
                and current_list_key in _NESTED_MAPPING_LIST_KEYS
                and ":" in value
            ):
                key, rest = value.split(":", 1)
                key = key.strip()
                current_mapping = {
                    key: _parse_nested_mapping_scalar(current_list_key, key, rest)
                }
                if isinstance(current, list):
                    current.append(current_mapping)
            else:
                current_mapping = None
                if isinstance(current, list):
                    current.append(
                        value
                        if has_schema_marker and current_list_key == "gates"
                        else value.strip("'\"")
                    )
            continue

        mapping_field_match = re.match(r"^\s+([A-Za-z_][A-Za-z0-9_]*):\s*(.*)\s*$", line)
        if (
            has_schema_marker
            and current_list_key in _NESTED_MAPPING_LIST_KEYS
            and current_mapping is not None
            and mapping_field_match is not None
        ):
            field_key = mapping_field_match.group(1)
            current_mapping[field_key] = _parse_nested_mapping_scalar(
                current_list_key,
                field_key,
                mapping_field_match.group(2),
            )
            continue

        current_list_key = None
        current_mapping = None
        if ":" not in line:
            continue

        key, rest = line.split(":", 1)
        key = key.strip()
        rest = rest.strip()

        if rest == "":
            if has_schema_marker and key in _NESTED_MAPPING_BLOCK_KEYS:
                data[key] = {}
                current_mapping_block = key
                current_list_key = None
                continue
            data[key] = []
            current_list_key = key
            continue

        if rest.startswith("[") and rest.endswith("]"):
            inner = rest[1:-1].strip()
            if inner == "":
                data[key] = []
            else:
                data[key] = [item.strip().strip("'\"") for item in inner.split(",") if item.strip()]
            continue

        if has_schema_marker:
            inline_mapping = _split_inline_mapping(rest)
            if inline_mapping is not None:
                data[key] = inline_mapping
                continue

        data[key] = rest.strip("'\"")

    return data


def _string(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    return None


def _positive_number(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) and number > 0 else None


def parse_wall_clock_seconds(value: object) -> float | None:
    numeric = _positive_number(value)
    if numeric is not None:
        return numeric
    if not isinstance(value, str):
        return None
    match = _DURATION_RE.fullmatch(value.strip())
    if match is None:
        return None
    amount = float(match.group("value"))
    if not math.isfinite(amount) or amount <= 0:
        return None
    multiplier = {"h": 3600.0, "m": 60.0, "s": 1.0}[match.group("unit").lower()]
    result = amount * multiplier
    return result if math.isfinite(result) else None


def parse_token_count(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) and number > 0 else None
    if not isinstance(value, str):
        return None
    match = _TOKEN_COUNT_RE.fullmatch(value.strip())
    if match is None:
        return None
    amount = float(match.group("value"))
    if not math.isfinite(amount) or amount <= 0:
        return None
    multiplier = {"": 1.0, "k": 1_000.0, "m": 1_000_000.0, "b": 1_000_000_000.0}[
        match.group("unit").lower()
    ]
    result = amount * multiplier
    return result if math.isfinite(result) else None


@dataclass(frozen=True)
class TaskV2Fields:
    """Typed accessors for task-schema-v2 frontmatter fields."""

    frontmatter: Mapping[str, object]

    @property
    def task_schema(self) -> str | None:
        return _string(self.frontmatter.get(TASK_SCHEMA_MARKER))

    @property
    def task_kind(self) -> str | None:
        return _string(self.frontmatter.get("task_kind"))

    @property
    def complexity_tier(self) -> str | None:
        return _string(self.frontmatter.get("complexity_tier"))

    @property
    def checkpoint_contract(self) -> str | None:
        return _string(self.frontmatter.get("checkpoint_contract"))

    @property
    def recon_required(self) -> bool | None:
        return _bool(self.frontmatter.get("recon_required"))

    @property
    def recon_waiver(self) -> str | None:
        return _string(self.frontmatter.get("recon_waiver"))

    @property
    def constructed_by(self) -> str | None:
        return _string(self.frontmatter.get("constructed_by"))

    @property
    def success_criteria(self) -> tuple[Mapping[str, object], ...] | None:
        value = self.frontmatter.get("success_criteria")
        if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
            return None
        return tuple(value)

    @property
    def budgets(self) -> Mapping[str, object] | None:
        value = self.frontmatter.get("budgets")
        return value if isinstance(value, dict) else None

    @property
    def inputs(self) -> tuple[Mapping[str, object], ...] | None:
        value = self.frontmatter.get("inputs")
        if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
            return None
        return tuple(value)

    @property
    def triage(self) -> Mapping[str, object] | None:
        value = self.frontmatter.get("triage")
        return value if isinstance(value, dict) else None


@dataclass(frozen=True)
class TaskLintDiagnostic:
    task: str
    field: str
    reason: str
    expected: object
    actual: object

    def as_dict(self) -> dict[str, object]:
        return {
            "task": self.task,
            "field": self.field,
            "reason": self.reason,
            "expected": self.expected,
            "actual": self.actual,
        }


def _task_relative_path(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _task_label(path: Path, frontmatter: Mapping[str, object] | None, repo_root: Path) -> str:
    if frontmatter is not None:
        task_id = _string(frontmatter.get("task_id"))
        if task_id is not None:
            return task_id
    return _task_relative_path(path, repo_root)


def _diagnostic(
    diagnostics: list[TaskLintDiagnostic],
    task: str,
    field: str,
    reason: str,
    expected: object,
    actual: object,
) -> None:
    diagnostics.append(
        TaskLintDiagnostic(task=task, field=field, reason=reason, expected=expected, actual=actual)
    )


def lint_task_files(
    task_paths: Sequence[Path],
    *,
    repo_root: Path,
    network_workstreams: Iterable[str],
    v1_exemptions: Mapping[str, Mapping[str, object]],
    task_texts: Mapping[Path, str] | None = None,
) -> list[TaskLintDiagnostic]:
    """Lint a complete task set so validation tasks can resolve construction inputs.

    ``task_texts`` supplies proposed content for paths that must be validated
    before a Planner write reaches disk.
    """
    proposed_texts = {
        Path(path).resolve(): text for path, text in (task_texts or {}).items()
    }
    framework: dict[str, object] = {}
    try:
        loaded_framework = json.loads(
            (repo_root / "contracts" / "framework.json").read_text(encoding="utf-8")
        )
        if isinstance(loaded_framework, dict):
            framework = loaded_framework
    except (OSError, json.JSONDecodeError):
        pass
    raw_tier_ceilings = framework.get("complexity_tier_ceilings")
    tier_ceilings = raw_tier_ceilings if isinstance(raw_tier_ceilings, dict) else {}
    active_hypotheses = active_prereg_hypothesis_ids(repo_root)
    parsed: dict[Path, dict[str, object] | None] = {}
    tasks_by_id: dict[str, Mapping[str, object]] = {}
    for path in task_paths:
        try:
            text = proposed_texts.get(path.resolve())
            if text is None:
                text = path.read_text(encoding="utf-8")
            frontmatter = parse_task_frontmatter(text)
        except OSError:
            frontmatter = None
        parsed[path] = frontmatter
        if frontmatter is not None:
            task_id = _string(frontmatter.get("task_id"))
            if task_id is not None:
                tasks_by_id[task_id] = frontmatter

    diagnostics: list[TaskLintDiagnostic] = []
    network_workstream_set = set(network_workstreams)
    for path in task_paths:
        frontmatter = parsed[path]
        task = _task_label(path, frontmatter, repo_root)
        rel_path = _task_relative_path(path, repo_root)
        if frontmatter is None:
            _diagnostic(diagnostics, task, "frontmatter", "missing_yaml_frontmatter", "mapping", None)
            continue

        if TASK_SCHEMA_MARKER not in frontmatter:
            if rel_path not in v1_exemptions:
                _diagnostic(
                    diagnostics,
                    task,
                    TASK_SCHEMA_MARKER,
                    "unexempted_v1_task",
                    "path listed under historical_exemptions.tasks",
                    rel_path,
                )
            else:
                exemption = v1_exemptions[rel_path]
                expected_sha = _string(exemption.get("sha256"))
                if exemption.get("schema_version") != "fixture":
                    proposed = proposed_texts.get(path.resolve())
                    actual_bytes = (
                        proposed.encode("utf-8") if proposed is not None else path.read_bytes()
                    )
                    actual_sha = hashlib.sha256(actual_bytes).hexdigest()
                    if expected_sha is None or actual_sha != expected_sha:
                        _diagnostic(
                            diagnostics,
                            task,
                            TASK_SCHEMA_MARKER,
                            "historical_exemption_sha256_mismatch",
                            expected_sha,
                            actual_sha,
                        )
            continue

        fields = TaskV2Fields(frontmatter)
        if fields.task_schema != TASK_SCHEMA_VERSION:
            _diagnostic(
                diagnostics,
                task,
                TASK_SCHEMA_MARKER,
                "invalid_task_schema",
                TASK_SCHEMA_VERSION,
                fields.task_schema,
            )

        for key in TASK_V2_REQUIRED_FRONTMATTER_KEYS:
            if key not in frontmatter:
                _diagnostic(diagnostics, task, key, "missing_required_field", "present", None)

        # Program-template workstreams are deliberately closed-shaped.  A
        # Planner must bind every new task to one exact template node while the
        # task is still in development; release-time program_conformance is too
        # late to prevent an improvised W6/W7/W8 DAG.  Historical v1 tasks have
        # already returned through the exemption branch above.
        workstream = _string(frontmatter.get("workstream"))
        if workstream in {"W6", "W7", "W8"}:
            for field in ("program_id", "program_node"):
                value = _string(frontmatter.get(field))
                if value is None:
                    _diagnostic(
                        diagnostics,
                        task,
                        field,
                        "template_program_tag_required",
                        f"non-empty {field} for {workstream}",
                        frontmatter.get(field),
                    )

        if fields.task_kind not in TASK_KIND_VALUES:
            _diagnostic(
                diagnostics, task, "task_kind", "invalid_task_kind", list(TASK_KIND_VALUES), fields.task_kind
            )

        if fields.task_kind == "lit_review":
            allow_network = frontmatter.get("allow_network")
            if allow_network not in {True, "true", "True"}:
                _diagnostic(
                    diagnostics,
                    task,
                    "allow_network",
                    "lit_review_requires_network",
                    True,
                    allow_network,
                )
            phase = _string(frontmatter.get("search_phase"))
            if phase not in {"acquisition", "recall_audit"}:
                _diagnostic(
                    diagnostics,
                    task,
                    "search_phase",
                    "invalid_literature_search_phase",
                    "acquisition or recall_audit",
                    phase,
                )
            for field in ("search_databases", "search_queries", "inclusion_criteria"):
                value = frontmatter.get(field)
                if not isinstance(value, list) or not value or not all(
                    isinstance(item, str) and item.strip() for item in value
                ):
                    _diagnostic(
                        diagnostics,
                        task,
                        field,
                        "literature_search_strategy_missing",
                        "non-empty list of strings",
                        value,
                    )
            family = _string(frontmatter.get("search_family"))
            if family is None:
                _diagnostic(
                    diagnostics,
                    task,
                    "search_family",
                    "literature_search_family_missing",
                    "non-empty model family",
                    family,
                )
            if phase == "recall_audit":
                primary_id = _string(frontmatter.get("recall_audit_of"))
                primary = tasks_by_id.get(primary_id or "")
                if primary_id is None or primary is None:
                    _diagnostic(
                        diagnostics,
                        task,
                        "recall_audit_of",
                        "recall_primary_task_missing",
                        "existing lit_review task id",
                        primary_id,
                    )
                else:
                    primary_family = _string(primary.get("search_family"))
                    if family is not None and family == primary_family:
                        _diagnostic(
                            diagnostics,
                            task,
                            "search_family",
                            "recall_audit_family_of_primary",
                            f"different from {primary_family}",
                            family,
                        )
                    for field in ("search_databases", "search_queries"):
                        current = frontmatter.get(field)
                        original = primary.get(field)
                        if isinstance(current, list) and isinstance(original, list) and set(current) == set(original):
                            _diagnostic(
                                diagnostics,
                                task,
                                field,
                                "recall_audit_search_not_independent",
                                "different set from primary search",
                                current,
                            )

        if fields.complexity_tier not in COMPLEXITY_TIER_VALUES:
            _diagnostic(
                diagnostics,
                task,
                "complexity_tier",
                "invalid_complexity_tier",
                list(COMPLEXITY_TIER_VALUES),
                fields.complexity_tier,
            )

        effective_checkpoint = fields.checkpoint_contract
        if effective_checkpoint is None and fields.complexity_tier in {"S", "M"}:
            effective_checkpoint = "none"
        if effective_checkpoint not in CHECKPOINT_CONTRACT_VALUES:
            _diagnostic(
                diagnostics,
                task,
                "checkpoint_contract",
                "invalid_checkpoint_contract",
                list(CHECKPOINT_CONTRACT_VALUES),
                fields.checkpoint_contract,
            )
        elif fields.complexity_tier == "L" and effective_checkpoint != "progress_file":
            _diagnostic(
                diagnostics,
                task,
                "checkpoint_contract",
                "checkpoint_required_for_l",
                "progress_file",
                fields.checkpoint_contract,
            )

        if fields.complexity_tier in {"M", "L"} and fields.recon_required is not True:
            if not (fields.recon_required is False and fields.recon_waiver is not None):
                _diagnostic(
                    diagnostics,
                    task,
                    "recon_required",
                    "recon_required_for_tier",
                    "true or explicit false with non-empty recon_waiver",
                    fields.recon_required,
                )
        elif "recon_required" in frontmatter and fields.recon_required is None:
            _diagnostic(
                diagnostics,
                task,
                "recon_required",
                "invalid_boolean",
                "true or false",
                frontmatter.get("recon_required"),
            )

        if "triage" in frontmatter:
            triage = fields.triage
            if triage is None:
                _diagnostic(
                    diagnostics,
                    task,
                    "triage",
                    "invalid_triage",
                    "{status: confirmed|split, by: planner, note: non-empty string}",
                    frontmatter.get("triage"),
                )
            else:
                status = _string(triage.get("status"))
                by = _string(triage.get("by"))
                note = _string(triage.get("note"))
                if status not in {"confirmed", "split"}:
                    _diagnostic(
                        diagnostics,
                        task,
                        "triage.status",
                        "invalid_triage_status",
                        "confirmed or split",
                        status,
                    )
                if by != "planner":
                    _diagnostic(
                        diagnostics,
                        task,
                        "triage.by",
                        "invalid_triage_actor",
                        "planner",
                        by,
                    )
                if note is None:
                    _diagnostic(
                        diagnostics,
                        task,
                        "triage.note",
                        "empty_triage_note",
                        "non-empty string",
                        note,
                    )

        criteria = fields.success_criteria
        if not criteria:
            _diagnostic(
                diagnostics,
                task,
                "success_criteria",
                "invalid_success_criteria",
                "non-empty list of mappings",
                frontmatter.get("success_criteria"),
            )
        else:
            seen_ids: set[str] = set()
            for index, criterion in enumerate(criteria):
                criterion_id = _string(criterion.get("id"))
                if criterion_id is None:
                    _diagnostic(
                        diagnostics,
                        task,
                        f"success_criteria[{index}].id",
                        "empty_success_criterion_id",
                        "non-empty string",
                        criterion.get("id"),
                    )
                elif criterion_id in seen_ids:
                    _diagnostic(
                        diagnostics,
                        task,
                        f"success_criteria[{index}].id",
                        "duplicate_success_criterion_id",
                        "unique id",
                        criterion_id,
                    )
                else:
                    seen_ids.add(criterion_id)
                for key in ("statement", "verification"):
                    if _string(criterion.get(key)) is None:
                        _diagnostic(
                            diagnostics,
                            task,
                            f"success_criteria[{index}].{key}",
                            f"empty_success_criterion_{key}",
                            "non-empty string",
                            criterion.get(key),
                        )

        budgets = fields.budgets
        if budgets is None:
            _diagnostic(
                diagnostics, task, "budgets", "invalid_budgets", "mapping", frontmatter.get("budgets")
            )
        else:
            budget_validators = {
                "max_wall_clock": parse_wall_clock_seconds,
                "max_tokens": parse_token_count,
                "max_cost_usd": _positive_number,
            }
            ceiling_keys = {
                "max_wall_clock": "max_wall_clock_seconds",
                "max_tokens": "max_tokens",
                "max_cost_usd": "max_cost_usd",
            }
            tier_ceiling = tier_ceilings.get(fields.complexity_tier)
            for key, validator in budget_validators.items():
                value = budgets.get(key)
                normalized = validator(value)
                if normalized is None:
                    _diagnostic(
                        diagnostics,
                        task,
                        f"budgets.{key}",
                        "invalid_budget_value",
                        "positive numeric value" + (" or duration such as 4h/90m/3600s" if key == "max_wall_clock" else ""),
                        value,
                    )
                    continue
                raw_ceiling = (
                    tier_ceiling.get(ceiling_keys[key])
                    if isinstance(tier_ceiling, dict)
                    else None
                )
                ceiling = _positive_number(raw_ceiling) if raw_ceiling is not None else None
                if raw_ceiling is not None and ceiling is None:
                    _diagnostic(
                        diagnostics,
                        task,
                        f"complexity_tier_ceilings.{fields.complexity_tier}.{ceiling_keys[key]}",
                        "invalid_tier_ceiling",
                        "positive finite numeric value",
                        raw_ceiling,
                    )
                    continue
                if ceiling is not None and normalized > ceiling:
                    _diagnostic(
                        diagnostics,
                        task,
                        f"budgets.{key}",
                        "budget_exceeds_tier_ceiling",
                        {"tier": fields.complexity_tier, "maximum": ceiling},
                        normalized,
                    )

        hypothesis_ids = frontmatter.get("hypothesis_ids")
        if hypothesis_ids is not None:
            if not isinstance(hypothesis_ids, list) or not all(
                isinstance(item, str) and item.strip() for item in hypothesis_ids
            ):
                _diagnostic(
                    diagnostics,
                    task,
                    "hypothesis_ids",
                    "invalid_hypothesis_ids",
                    "list of non-empty hypothesis id strings",
                    hypothesis_ids,
                )
            elif active_hypotheses is not None:
                for index, hypothesis_id in enumerate(hypothesis_ids):
                    if hypothesis_id.strip() not in active_hypotheses:
                        _diagnostic(
                            diagnostics,
                            task,
                            f"hypothesis_ids[{index}]",
                            "hypothesis_id_not_in_prereg",
                            sorted(active_hypotheses),
                            hypothesis_id,
                        )

        gates = frontmatter.get("gates")
        if not isinstance(gates, list) or not gates:
            _diagnostic(diagnostics, task, "gates", "invalid_gates", "non-empty list", gates)
        else:
            workstream = _string(frontmatter.get("workstream"))
            for index, gate in enumerate(gates):
                if not isinstance(gate, str) or not gate.strip():
                    _diagnostic(
                        diagnostics, task, f"gates[{index}]", "invalid_gate", "non-empty string", gate
                    )
                    continue
                violation = gate_command_violation(gate)
                if violation is not None:
                    _diagnostic(
                        diagnostics,
                        task,
                        f"gates[{index}]",
                        violation.split(":", 1)[0],
                        "make <target> or python[3] <repo .py>; no -c/-m/stdin",
                        gate,
                    )
                if workstream not in network_workstream_set:
                    hits = sorted(token for token in NETWORK_COMMAND_TOKENS if token in gate.lower())
                    if hits:
                        _diagnostic(
                            diagnostics,
                            task,
                            f"gates[{index}]",
                            "network_string_in_gate",
                            "offline command in non-network workstream",
                            hits,
                        )

        inputs = fields.inputs
        comparison_hashes: list[str] = []
        if inputs is None:
            _diagnostic(
                diagnostics,
                task,
                "inputs",
                "invalid_inputs",
                "list of {path (or manifest), sha256} mappings",
                frontmatter.get("inputs"),
            )
        else:
            for index, item in enumerate(inputs):
                references = {
                    key: value
                    for key in TASK_INPUT_REFERENCE_KEYS
                    if (value := _string(item.get(key))) is not None
                }
                if not references:
                    _diagnostic(
                        diagnostics,
                        task,
                        f"inputs[{index}]",
                        "missing_input_reference",
                        "non-empty path or manifest",
                        item,
                    )
                elif len(references) > 1:
                    _diagnostic(
                        diagnostics,
                        task,
                        f"inputs[{index}]",
                        "multiple_input_references",
                        "exactly one of path or manifest",
                        sorted(references),
                    )
                digest = _string(item.get("sha256"))
                if digest is None or _SHA256_RE.fullmatch(digest) is None:
                    _diagnostic(
                        diagnostics,
                        task,
                        f"inputs[{index}].sha256",
                        "invalid_input_sha256",
                        "64 hexadecimal characters",
                        digest,
                    )
                else:
                    normalized_digest = digest.lower()
                    comparison_basis = _bool(item.get("comparison_basis"))
                    if comparison_basis is True:
                        comparison_hashes.append(normalized_digest)
                    elif "comparison_basis" in item and comparison_basis is None:
                        _diagnostic(
                            diagnostics,
                            task,
                            f"inputs[{index}].comparison_basis",
                            "invalid_boolean",
                            "true or false",
                            item.get("comparison_basis"),
                        )

        if fields.task_kind == "validation":
            if fields.constructed_by is None:
                _diagnostic(
                    diagnostics,
                    task,
                    "constructed_by",
                    "missing_constructed_by",
                    "construction task id such as T035",
                    None,
                )
            elif fields.constructed_by not in tasks_by_id:
                _diagnostic(
                    diagnostics,
                    task,
                    "constructed_by",
                    "constructed_by_task_not_found",
                    "existing task id",
                    fields.constructed_by,
                )
            if not comparison_hashes:
                _diagnostic(
                    diagnostics,
                    task,
                    "inputs",
                    "missing_comparison_basis",
                    "at least one valid input with comparison_basis: true",
                    comparison_hashes,
                )
            def _input_ref(item: object) -> str | None:
                if not isinstance(item, dict):
                    return None
                for key in TASK_INPUT_REFERENCE_KEYS:
                    ref = _string(item.get(key))
                    if ref is not None:
                        # canonicalize: `path` and `./path` and `a//b` are the
                        # same artifact (C6 verification-pass hardening)
                        norm = ref.strip().replace("\\", "/")
                        while norm.startswith("./"):
                            norm = norm[2:]
                        while "//" in norm:
                            norm = norm.replace("//", "/")
                        return norm.rstrip("/")
                return None

            comparison_paths = {
                ref
                for item in (fields.inputs or ())
                if isinstance(item, dict)
                and _bool(item.get("comparison_basis")) is True
                and (ref := _input_ref(item)) is not None
            }
            if fields.constructed_by in tasks_by_id and comparison_hashes:
                construction_fields = TaskV2Fields(tasks_by_id[fields.constructed_by])
                construction_hashes = {
                    digest.lower()
                    for item in (construction_fields.inputs or ())
                    if (digest := _string(item.get("sha256"))) is not None
                    and _SHA256_RE.fullmatch(digest) is not None
                }
                construction_paths = {
                    ref
                    for item in (construction_fields.inputs or ())
                    if (ref := _input_ref(item)) is not None
                }
                if not construction_hashes:
                    _diagnostic(
                        diagnostics,
                        task,
                        "constructed_by",
                        "construction_inputs_missing",
                        "referenced task with hash-declared inputs",
                        fields.constructed_by,
                    )
                else:
                    if overlap := sorted(set(comparison_hashes) & construction_hashes):
                        _diagnostic(
                            diagnostics,
                            task,
                            "inputs",
                            "comparison_basis_not_disjoint",
                            "all comparison-basis sha256 values absent from construction inputs",
                            overlap,
                        )
                    # C6: same underlying artifact under different declared
                    # hashes is not independence — the PATH must differ too
                    if path_overlap := sorted(comparison_paths & construction_paths):
                        _diagnostic(
                            diagnostics,
                            task,
                            "inputs",
                            "comparison_basis_path_not_disjoint",
                            "comparison-basis input paths absent from construction inputs",
                            path_overlap,
                        )

    return diagnostics


def _section_bounds(text: str, heading: str) -> tuple[int, int] | None:
    match = re.search(rf"^## {re.escape(heading)}[ \t]*\r?$", text, flags=re.MULTILINE)
    if match is None:
        return None

    start = match.end()
    if start < len(text) and text[start] == "\n":
        start += 1

    next_heading = re.search(r"^(?:## |# )", text[start:], flags=re.MULTILINE)
    end = len(text) if next_heading is None else start + next_heading.start()
    return start, end


def extract_section(text: str, heading: str) -> str | None:
    bounds = _section_bounds(text, heading)
    if bounds is None:
        return None
    start, end = bounds
    return text[start:end]


def parse_status_value(text: str, field: str) -> str | None:
    status_section = extract_section(text, "Status")
    if status_section is None:
        return None
    pattern = rf"^[ \t]*-[ \t]*{re.escape(field)}:[ \t]*(.+?)[ \t]*$"
    match = re.search(pattern, status_section, flags=re.MULTILINE)
    if match is None:
        return None
    return match.group(1).strip()


def _utc_today() -> str:
    return dt.datetime.now(tz=dt.timezone.utc).date().isoformat()


def update_task_status_and_notes(
    *,
    task_path: Path,
    new_state: str,
    note_line: str,
    allowed_states: Iterable[str],
) -> None:
    if new_state not in set(allowed_states):
        raise ValueError(f"invalid_state:{new_state}")

    task_path = Path(task_path)
    text = task_path.read_text(encoding="utf-8")
    status_bounds = _section_bounds(text, "Status")
    if status_bounds is None:
        raise SystemExit(f"missing_state_line:{task_path}")

    status_start, status_end = status_bounds
    status_section = text[status_start:status_end]
    updated_status, state_subs = re.subn(
        r"^[ \t]*-[ \t]*State:[ \t]*.+?[ \t]*$",
        f"- State: {new_state}",
        status_section,
        flags=re.MULTILINE,
    )
    if state_subs == 0:
        raise SystemExit(f"missing_state_line:{task_path}")

    today = _utc_today()
    updated_status, last_updated_subs = re.subn(
        r"^[ \t]*-[ \t]*Last updated:[ \t]*\d{4}-\d{2}-\d{2}[ \t]*$",
        f"- Last updated: {today}",
        updated_status,
        flags=re.MULTILINE,
    )
    if last_updated_subs == 0:
        raise SystemExit(f"missing_last_updated_line:{task_path}")

    updated_text = text[:status_start] + updated_status + text[status_end:]
    notes_bounds = _section_bounds(updated_text, "Notes / Decisions")
    if notes_bounds is None:
        raise SystemExit(f"missing_notes_heading:{task_path}")

    notes_start, notes_end = notes_bounds
    notes_section = updated_text[notes_start:notes_end]
    notes_content = notes_section.rstrip()
    trailing = notes_section[len(notes_content) :]
    heading_separator = "" if notes_start == 0 or updated_text[notes_start - 1] == "\n" else "\n"
    if notes_content:
        note_prefix = notes_content + "\n"
    elif trailing:
        note_prefix = "\n"
    else:
        note_prefix = ""
    note_suffix = trailing or "\n"
    updated_notes = f"{heading_separator}{note_prefix}- {today}: {note_line}{note_suffix}"
    updated_text = updated_text[:notes_start] + updated_notes + updated_text[notes_end:]
    task_path.write_text(updated_text, encoding="utf-8")


class WorktreeCollisionError(RuntimeError):
    def __init__(self, worktree_path: Path):
        self.worktree_path = Path(worktree_path)
        self.path = self.worktree_path
        super().__init__(f"worktree_path_already_exists:{self.worktree_path}")
