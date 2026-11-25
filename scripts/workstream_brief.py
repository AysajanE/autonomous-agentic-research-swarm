"""Lint and render fixed-section workstream briefs without launching agents.

Every caller of render_brief must first validate_graph against the kernel's
mode template. The render CLI performs that validation before writing anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

try:
    from .swarm_taskfile import gate_command_violation, NETWORK_COMMAND_TOKENS
except ImportError:
    from swarm_taskfile import gate_command_violation, NETWORK_COMMAND_TOKENS

SECTIONS = ("Goal", "Context", "Allowed paths", "Constraints", "Non-goals", "Done", "Evidence obligations")
TOKEN = re.compile(r"\{[A-Za-z_][A-Za-z0-9_.-]*\}")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class BriefIncompleteError(ValueError):
    pass


def _sections(text):
    matches = list(re.finditer(r"^##[ \t]+(.+?)[ \t]*$", text, re.MULTILINE))
    return [(m.group(1), text[m.end(): matches[i + 1].start() if i + 1 < len(matches) else len(text)])
            for i, m in enumerate(matches)]


def _codes(text):
    return re.findall(r"`([^`\n]+)`", text)


def _mentions(text, token):
    return re.search(r"(?<!\w)" + re.escape(token) + r"(?!\w)", text) is not None


def _version_hits(text, policy):
    aliases = sorted({alias for families in policy["backends"].values() for alias in families})
    return re.findall(r"(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, aliases)) + r")[._-]?[0-9][\w.-]*", text, re.IGNORECASE)


def _lint(text, node, graph, policy):
    failures = []

    def fail(code, section, detail):
        failures.append({"code": code, "section": section, "detail": detail})

    if not text.splitlines() or text.splitlines()[0] != f"# Workstream brief: {node['node_id']}":
        fail("brief_heading_invalid", "heading", "first line must identify the assigned node")
    entries = _sections(text)
    names = [name for name, _ in entries]
    for name in SECTIONS:
        if name not in names:
            fail("brief_section_missing", name, "required section is absent")
        if names.count(name) > 1:
            fail("brief_section_repeated", name, "section appears more than once")
    for name, body in entries:
        if name not in SECTIONS:
            fail("brief_section_unknown", name, "unknown second-level section")
        if not body.strip() or not re.sub(r"[\s`*#_>-]", "", body):
            fail("brief_section_empty", name, "section has no content")
    known = [name for name in names if name in SECTIONS]
    if known != sorted(known, key=SECTIONS.index):
        fail("brief_section_order", "sections", "sections must follow the fixed order")
    bodies = dict(entries)
    first_section = re.search(r"^##[ \t]+", text, re.MULTILINE)
    preamble = text[:first_section.start()] if first_section else text
    for name, body in [("heading", preamble), *entries]:
        if re.search(r"\b(?:TODO|TBD)\b", body, re.IGNORECASE) or TOKEN.search(body) or re.search(r"<[A-Za-z_][A-Za-z0-9_ .-]*>", body):
            fail("brief_placeholder", name, "unresolved placeholder")
        hits = _version_hits(body, policy)
        if hits:
            fail("brief_family_version", name, hits)
    paths = set(_codes(bodies.get("Allowed paths", "")))
    expected_paths = set(node.get("allowed_paths", []))
    if paths - expected_paths:
        fail("brief_paths_widened", "Allowed paths", sorted(paths - expected_paths))
    if expected_paths - paths:
        fail("brief_paths_narrowed", "Allowed paths", sorted(expected_paths - paths))
    context = bodies.get("Context", "")
    for item in node["inputs"]:
        if not _mentions(context, item["artifact_id"]):
            fail("brief_input_missing", "Context", item["artifact_id"])
    if graph["design_lock"] and not _mentions(context, graph["design_lock"]["sha256"]):
        fail("brief_design_lock_missing", "Context", "cite the design-lock sha256")
    done = bodies.get("Done", "")
    if re.search(r"^[ \t]*(?:(?:>|[-+*]|[0-9]+[.)])[ \t]*)*(?:`{3,}|~{3,})", done, re.MULTILINE):
        fail("done_fenced_block", "Done", "commands must be inline, one per bullet; fenced blocks are forbidden")
    commands = _codes(done)
    if not commands:
        fail("brief_command_missing", "Done", "at least one backticked acceptance command is required")
    for command in commands:
        violation = gate_command_violation(command)
        if violation:
            fail("brief_command_invalid", "Done", {"command": command, "violation": violation})
        if any(token in command.lower() for token in NETWORK_COMMAND_TOKENS):
            fail("brief_command_network", "Done", command)
    evidence = bodies.get("Evidence obligations", "")
    outputs = {o["artifact_id"]: o["path"] for o in node["outputs"]}
    for aid, path in outputs.items():
        if not any(_mentions(line, aid) and path in line for line in evidence.splitlines()):
            fail("brief_output_missing", "Evidence obligations", {"artifact_id": aid, "path": path})
    # Evidence rows start with a backticked artifact id and give its path.
    # Also catch plain-text mentions of other graph artifacts.
    known_artifacts = {o["artifact_id"] for n in graph["nodes"] for o in n["outputs"]} | {i["artifact_id"] for i in graph["external_inputs"]}
    named = {span for span in _codes(evidence) if span not in outputs.values()}
    named.update(aid for aid in known_artifacts if _mentions(evidence, aid))
    for aid in sorted(named - outputs.keys()):
        fail("brief_output_unknown", "Evidence obligations", aid)
    return failures


def lint_brief(text, node, graph) -> list[dict]:
    # The interface has no repo argument; aliases come from the installed contract.
    path = Path(__file__).resolve().parents[1] / "contracts/execution/routing/policy.json"
    return _lint(text, node, graph, json.loads(path.read_text(encoding="utf-8")))


def _hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render_brief(text, node, graph, *, policy, input_refs, charter_text, extra_blocks=()) -> dict:
    """Render a graph already validated by the caller against its kernel template."""
    try:
        from .program_graph import node_binding, _graph_string_errors, CONTROL
    except ImportError:
        from program_graph import node_binding, _graph_string_errors, CONTROL
    context_failures = _graph_string_errors(graph) + _graph_string_errors(node)
    if context_failures:
        raise BriefIncompleteError(json.dumps(context_failures, sort_keys=True))
    if not isinstance(input_refs, dict):
        raise BriefIncompleteError("input references must be an object")
    for aid, ref in input_refs.items():
        if isinstance(ref, dict) and isinstance(ref.get("path"), str) and CONTROL.search(ref["path"]):
            raise BriefIncompleteError(f"input reference path contains a control character: {aid}")
    failures = _lint(text, node, graph, policy)
    if failures:
        raise BriefIncompleteError(json.dumps(failures, sort_keys=True))
    bound = node_binding(graph, policy, node["node_id"])
    breadth = graph["binding"]["roles"]["breadth"]["family"]
    lines = ["## Kernel context", f"Program: {graph['program_id']}", f"Node: {node['node_id']}",
             f"Kind: {node['kind']}", f"Role: {bound['role']}", f"Family: {bound['family']}",
             "Effort: " + json.dumps(bound["effort"]), f"Sub-lane allowance: {node['sublanes']}",
             f"Breadth family: {breadth}", "Inputs:"]
    for item in node["inputs"]:
        aid = item["artifact_id"]
        ref = input_refs.get(aid, {})
        if not isinstance(ref, dict) or not isinstance(ref.get("sha256"), str) or not SHA256.fullmatch(ref["sha256"]) or not isinstance(ref.get("path"), str) or not ref["path"].strip():
            raise BriefIncompleteError(f"input reference needs sha256 and local path: {aid}")
        pin = next((i["sha256"] for i in graph["external_inputs"] if i["artifact_id"] == aid), None)
        if pin is not None and ref["sha256"] != pin:
            raise BriefIncompleteError(f"input reference sha256 contradicts external input pin: {aid}")
        lines.append(f"- {aid}: sha256={ref['sha256']}; edge={item['edge']}; path={ref['path']}")
    lines.append("Outputs:")
    lines.extend(f"- {o['artifact_id']}: {o['path']}" for o in node["outputs"])
    lines.append("Session envelope: " + json.dumps(node["envelope"], sort_keys=True))
    rendered = text + "\n\n" + "\n".join(lines) + "\n\n"
    for block in extra_blocks:
        rendered += block + "\n\n"
    rendered += charter_text
    required = [node["node_id"], *node["allowed_paths"], *_codes(dict(_sections(text))["Done"]),
                *(input_refs[i["artifact_id"]]["sha256"] for i in node["inputs"])]
    if any(value not in rendered for value in required) or TOKEN.search(rendered):
        raise BriefIncompleteError("rendered prompt is missing required facts or has an unresolved token")
    return dict(text=rendered, brief_sha256=_hash(text), charter_sha256=_hash(charter_text), rendered_sha256=_hash(rendered))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["lint", "render"])
    parser.add_argument("--program", type=Path, required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--charter", type=Path)
    parser.add_argument("--extra", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        try:
            from .program_graph import load_graph, load_policy, validate_graph, kernel_template_path
        except ImportError:
            from program_graph import load_graph, load_policy, validate_graph, kernel_template_path
        graph = load_graph(args.program)
        failures = validate_graph(graph, repo=args.repo, template_path=kernel_template_path(args.repo, graph)) if args.command == "render" else []
        if not failures:
            node = next(n for n in graph["nodes"] if n["node_id"] == args.node)
            try:
                text = (args.repo / node["brief"]).read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                failures = [{"code": "brief_not_utf8", "section": "brief", "node": args.node, "detail": str(exc)}]
            else:
                failures = lint_brief(text, node, graph)
        result = {"failures": failures}
        if args.command == "render" and not failures:
            if any(v is None for v in (args.inputs, args.charter, args.out)):
                raise BriefIncompleteError("render requires --inputs, --charter and --out")
            rendered = render_brief(text, node, graph, policy=load_policy(args.repo), input_refs=load_graph(args.inputs),
                                    charter_text=args.charter.read_text(encoding="utf-8"),
                                    extra_blocks=[p.read_text(encoding="utf-8") for p in args.extra])
            args.out.write_text(rendered.pop("text"), encoding="utf-8")
            result.update(rendered)
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
        result = {"failures": [{"code": "brief_command_error", "section": "command", "detail": str(exc)}]}
    print(json.dumps(result, indent=2, sort_keys=True))
    return int(bool(result["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
