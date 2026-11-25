"""Offline program graph validation and pure scheduling inputs; no execution."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

SCHEMAS = Path(__file__).resolve().parents[1] / "contracts/schemas"
POLICY_PATH = "contracts/execution/routing/policy.json"
ARTIFACT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _failure(code, node, detail):
    return {"code": code, "node": node, "detail": detail}


def _schema_errors(value, schema, root=None, location="$"):
    """Evaluate the JSON Schema vocabulary used by our two shipped schemas.

    Deliberately private: this is not a general-purpose JSON Schema library.
    Unsupported schema keywords are not needed by the versioned contracts.
    """
    root = schema if root is None else root
    if "$ref" in schema:
        target = root
        for part in schema["$ref"].removeprefix("#/").split("/"):
            target = target[part]
        return _schema_errors(value, target, root, location)
    errors = []

    def fail(code, detail):
        errors.append(_failure("schema_" + code, location, detail))

    types = {"object": lambda v: isinstance(v, dict),
             "array": lambda v: isinstance(v, list),
             "string": lambda v: isinstance(v, str),
             "boolean": lambda v: isinstance(v, bool),
             "null": lambda v: v is None,
             "number": lambda v: type(v) is int or type(v) is float and math.isfinite(v),
             "integer": lambda v: type(v) is int}
    expected = schema.get("type")
    if expected is not None:
        names = expected if isinstance(expected, list) else [expected]
        if not any(types[name](value) for name in names):
            fail("type", f"expected {expected}")
            return errors
    if "const" in schema and (type(value) is not type(schema["const"]) or value != schema["const"]):
        fail("const", f"expected {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        fail("enum", f"expected one of {schema['enum']}")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            fail("min_length", "string is empty")
        if "pattern" in schema and re.fullmatch(schema["pattern"], value) is None:
            fail("pattern", f"does not match {schema['pattern']}")
    if type(value) in (int, float) and "minimum" in schema and value < schema["minimum"]:
        fail("minimum", f"must be at least {schema['minimum']}")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                fail("required", f"missing {key}")
        if len(value) < schema.get("minProperties", 0):
            fail("min_properties", "object has too few properties")
        for key, item in value.items():
            child = schema.get("properties", {}).get(key)
            if child is None:
                child = schema.get("additionalProperties", True)
            if child is False:
                fail("additional_property", f"unknown property {key}")
            elif isinstance(child, dict):
                errors.extend(_schema_errors(item, child, root, f"{location}.{key}"))
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            fail("min_items", "array has too few items")
        if schema.get("uniqueItems") and len({json.dumps(v, sort_keys=True) for v in value}) != len(value):
            fail("unique_items", "duplicate array item")
        for index, item in enumerate(value):
            errors.extend(_schema_errors(item, schema.get("items", {}), root, f"{location}[{index}]"))
    for child in schema.get("allOf", []):
        errors.extend(_schema_errors(value, child, root, location))
    if "anyOf" in schema:
        alternatives = [_schema_errors(value, child, root, location) for child in schema["anyOf"]]
        if all(alternatives):
            fail("any_of", "no permitted alternative matches")
            for alternative in alternatives:
                errors.extend(alternative)
    if "not" in schema and not _schema_errors(value, schema["not"], root, location):
        fail("forbidden", "forbidden field combination")
    if "if" in schema:
        branch = "else" if _schema_errors(value, schema["if"], root, location) else "then"
        errors.extend(_schema_errors(value, schema.get(branch, {}), root, location))
    return errors


class PolicyError(ValueError):
    def __init__(self, code, detail):
        self.code = code
        super().__init__(detail)


def load_policy(repo) -> dict:
    repo = Path(repo)
    path = repo / POLICY_PATH
    manifest = json.loads((path.parent / "manifest.json").read_text())
    if not isinstance(manifest, dict):
        raise PolicyError("policy_manifest_invalid", "routing manifest must be an object")
    if manifest.get("path") != POLICY_PATH or manifest.get("sha256") != _digest(path):
        raise PolicyError("policy_manifest_mismatch", "routing policy differs from its manifest")
    policy = json.loads(path.read_text())
    failures = _schema_errors(policy, json.loads((SCHEMAS / "routing_policy_v1.json").read_text()))
    aliases = [family for families in policy.get("backends", {}).values() for family in families] if not failures else []
    if failures or len(aliases) != len(set(aliases)) or any(
        family not in aliases for role in policy.get("roles", {}).values() for family in role["families"]
    ):
        raise PolicyError("policy_invalid", "invalid routing schema or ambiguous/unknown backend alias")
    return policy


def load_graph(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_template(path) -> dict:
    """Templates have JSON content, including those with a YAML extension."""
    template = load_graph(path)
    failures = _schema_errors(template, load_graph(SCHEMAS / "program_template_v1.yaml"))
    if failures:
        raise ValueError(f"invalid template: {failures}")
    return template


def required_template_nodes(template) -> list[dict]:
    return [{"program_id": program["program_id"], **node}
            for program in template["programs"] for node in program["nodes"] if node["required"]]


def _producers(graph):
    return {output["artifact_id"]: node["node_id"] for node in graph["nodes"] for output in node["outputs"]}


def dependencies(graph) -> dict[str, set[str]]:
    producers = _producers(graph)
    result = {}
    for node in graph["nodes"]:
        deps = set(node["depends_on"]) | set(node.get("integrates", []))
        artifacts = [item["artifact_id"] for item in node["inputs"]] + node.get("verifies", [])
        deps.update(producers[artifact] for artifact in artifacts if artifact in producers)
        if isinstance(node["base"], dict):
            deps.add(node["base"]["integration"])
        result[node["node_id"]] = deps
    return result


def _normal(path):
    path = path.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def scopes_overlap(a, b) -> bool:
    """Accept two lists of prefixes (or individual prefix strings)."""
    a = [a] if isinstance(a, str) else a
    b = [b] if isinstance(b, str) else b
    return any(_normal(x).startswith(_normal(y)) or _normal(y).startswith(_normal(x)) for x in a for y in b)


def _scope_pairs(a, b):
    return [(x, y) for x in a.get("allowed_paths", []) for y in b.get("allowed_paths", []) if scopes_overlap(x, y)]


def _inside(path, prefix):
    path, prefix = _normal(path), _normal(prefix)
    return path == prefix.rstrip("/") or path.startswith(prefix)


def _graph_string_errors(value, location="$", artifact=False):
    """Keep graph strings single-line and artifact ids single-token, also for render."""
    errors = []
    if isinstance(value, str):
        if CONTROL.search(value):
            errors.append(_failure("graph_string_invalid", location, "control character or line separator"))
        if artifact and ARTIFACT_ID.fullmatch(value) is None:
            errors.append(_failure("artifact_id_invalid", location, "artifact id must be a single token"))
    elif isinstance(value, dict):
        for key, item in value.items():
            errors.extend(_graph_string_errors(key, location))
            errors.extend(_graph_string_errors(item, f"{location}.{key}", key in ("artifact_id", "verifies")))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            errors.extend(_graph_string_errors(item, f"{location}[{index}]", artifact))
    return errors


def kernel_template_path(repo, graph):
    """Resolve the trusted floor by mode, never from a graph's template declaration."""
    mode = graph.get("mode") if isinstance(graph, dict) else None
    if mode not in ("empirical", "modeling", "hybrid"):
        return None  # Structural validation reports an invalid mode.
    return Path(repo).resolve() / "contracts/program_templates" / (mode + ".yaml")


def _safe_path(path):
    path = _normal(path)
    return bool(path) and path not in (".", "/") and not path.startswith(("/", "~")) and not re.match(r"^[A-Za-z]:", path) and all(p not in ("..", ".", "") for p in path.rstrip("/").split("/"))


def _ancestors(deps, node):
    found, queue = set(), list(deps.get(node, ()))
    while queue:
        current = queue.pop()
        if current not in found:
            found.add(current)
            queue.extend(deps.get(current, ()))
    return found


def node_binding(graph, policy, node_id) -> dict:
    node = next(n for n in graph["nodes"] if n["node_id"] == node_id)
    if node["kind"] == "integration":
        return dict(role=None, family=None, effort=None, backend=None)
    role = node["role"]
    bound = graph["binding"]["roles"].get(role, {})
    family = node.get("family", bound.get("family"))
    backend = next((backend for backend, families in policy["backends"].items() if family in families), None)
    return dict(role=role, family=family, effort=node.get("effort", bound.get("effort")), backend=backend)


def validate_graph(graph, *, repo, policy=None, template_path=None, check_briefs=True) -> list[dict]:
    """Validate against a caller-trusted template_path; omission fails as unchecked."""
    repo = Path(repo)
    failures = _schema_errors(graph, load_graph(SCHEMAS / "program_graph_v1.json"))
    failures.extend(_graph_string_errors(graph))
    if template_path is None:
        failures.append({**_failure("template_floor_unchecked", "template", "caller must supply the kernel template"),
                         "template_floor": "unchecked"})
    if failures:
        return failures

    def fail(code, node, detail):
        failures.append(_failure(code, node, detail))

    try:
        loaded_policy = load_policy(repo)
        if policy is not None and policy != loaded_policy:
            fail("policy_binding_mismatch", "binding", "supplied policy differs from the pinned policy file")
            return failures
        policy = loaded_policy if policy is None else policy
    except PolicyError as exc:
        fail(exc.code, "binding", str(exc))
        return failures
    except (OSError, ValueError) as exc:
        fail("policy_unreadable", "binding", str(exc))
        return failures
    if graph["binding"]["policy_sha256"] != _digest(repo / POLICY_PATH):
        fail("policy_binding_mismatch", "binding", "policy hash differs from frozen binding")
    for role in set(policy["roles"]) - set(graph["binding"]["roles"]):
        fail("role_binding_missing", role, "every policy role needs a binding")
    for role, bound in graph["binding"]["roles"].items():
        if role not in policy["roles"]:
            fail("unknown_role", role, "binding role not in routing policy")
        elif bound["family"] not in policy["roles"][role]["families"]:
            fail("family_not_permitted", role, "binding family is not permitted for role")
        if bound["family"] in policy["backends"].get("codex", []) and bound["effort"] is not None:
            fail("codex_effort_forbidden", role, "codex binding effort must be null")
    principal = policy["roles"].get("principal", {})
    expected_principal = {"family": principal.get("families", [None])[0], "effort": principal.get("effort")}
    if graph["binding"]["roles"].get("principal") != expected_principal:
        fail("principal_downgraded", "principal", "principal must retain the policy default family and effort")

    nodes = {node["node_id"]: node for node in graph["nodes"]}
    if len(nodes) != len(graph["nodes"]):
        fail("duplicate_node_id", "nodes", "node ids must be unique")
    producers = {}
    external = set()
    for item in graph["external_inputs"]:
        aid = item["artifact_id"]
        if aid in external:
            fail("duplicate_external_input", aid, "external artifact declared twice")
        external.add(aid)
    for node in graph["nodes"]:
        for output in node["outputs"]:
            aid = output["artifact_id"]
            if aid in producers:
                fail("duplicate_artifact", aid, "artifact produced by multiple outputs")
            if aid in external:
                fail("external_artifact_produced", aid, "external artifact also produced by a node")
            producers[aid] = node["node_id"]
    for prefix in graph["shared_surfaces"]:
        if not _safe_path(prefix):
            fail("invalid_scope", "shared_surfaces", prefix)
    for key in ("template", "design_lock"):
        if graph[key] and not _safe_path(graph[key]["path"]):
            fail("invalid_path", key, graph[key]["path"])
    bindings = {}
    for nid, node in nodes.items():
        for item in node["inputs"]:
            if item["artifact_id"] not in producers and item["artifact_id"] not in external:
                fail("input_unresolved", nid, item["artifact_id"])
        for target in node["depends_on"]:
            if target not in nodes:
                fail("dependency_unknown", nid, target)
        for aid in node.get("verifies", []):
            if aid not in producers:
                fail("verification_target_invalid", nid, f"{aid}: verification needs a graph producer")
        for target in node.get("integrates", []):
            if target not in nodes:
                fail("integration_target_invalid", nid, target)
        if isinstance(node["base"], dict):
            target = node["base"]["integration"]
            if target not in nodes or nodes[target]["kind"] != "integration":
                fail("base_not_integration", nid, target)
        for prefix in node.get("allowed_paths", []):
            if not _safe_path(prefix):
                fail("invalid_scope", nid, prefix)
        if "brief" in node and not _safe_path(node["brief"]):
            fail("invalid_path", nid, node["brief"])
        for output in node["outputs"]:
            if not _safe_path(output["path"]):
                fail("invalid_path", nid, output["path"])
            elif node["kind"] != "integration" and not any(_inside(output["path"], p) for p in node["allowed_paths"]):
                fail("output_outside_scope", nid, output["path"])
        if node["kind"] == "integration":
            # Import exactly the shared command rule and network tokens, never a runner.
            try:
                from .swarm_taskfile import gate_command_violation, NETWORK_COMMAND_TOKENS
            except ImportError:
                from swarm_taskfile import gate_command_violation, NETWORK_COMMAND_TOKENS
            for command in node["acceptance"]:
                if gate_command_violation(command) or any(t in command.lower() for t in NETWORK_COMMAND_TOKENS):
                    fail("integration_acceptance_invalid", nid, command)
            continue
        bound = bindings[nid] = node_binding(graph, policy, nid)
        role_policy = policy["roles"].get(node["role"])
        if role_policy is None:
            fail("unknown_role", nid, node["role"])
        else:
            if node["kind"] not in role_policy["node_kinds"]:
                fail("role_kind_not_permitted", nid, node["kind"])
            if bound["family"] not in role_policy["families"]:
                fail("family_not_permitted", nid, str(bound["family"]))
        if node["kind"] == "synthesis":
            if node["role"] != "principal":
                fail("synthesis_role_invalid", nid, "synthesis requires principal")
            if node["sublanes"] != 0:
                fail("synthesis_sublanes_forbidden", nid, "synthesis runs in one context")
        if node["role"] == "principal" and any(bound[k] != expected_principal[k] for k in ("family", "effort")):
            fail("principal_downgraded", nid, "principal override differs from policy")
        if bound["backend"] == "codex" and bound["effort"] is not None:
            fail("codex_effort_forbidden", nid, "codex effort must be null")
        if node["kind"] == "verification":
            if node["sublanes"] != 0:
                fail("verification_sublanes_forbidden", nid, "verification cannot fan out")
            if sum(output.get("verdict") is True for output in node["outputs"]) != 1:
                fail("verification_verdict_invalid", nid, "exactly one verdict output is required")
        if node["role"] == "breadth":
            for output in node["outputs"]:
                if not any(other.get("role") not in (None, "breadth") and any(i["artifact_id"] == output["artifact_id"] for i in other["inputs"]) for other in nodes.values()):
                    fail("breadth_output_final", nid, output["artifact_id"])
    for nid, node in nodes.items():
        if node["kind"] == "verification":
            for aid in node["verifies"]:
                author = bindings.get(producers.get(aid))
                if author is None or author["backend"] == bindings[nid]["backend"]:
                    fail("verifier_not_independent", nid, aid)
    deps = dependencies(graph)
    ancestors = {nid: _ancestors(deps, nid) for nid in nodes}
    if any(nid in ancestors[nid] for nid in nodes):
        fail("dependency_cycle", "nodes", "derived dependencies contain a cycle")
    for a, b in itertools.combinations(nodes.values(), 2):
        if a["node_id"] in ancestors[b["node_id"]] or b["node_id"] in ancestors[a["node_id"]]:
            continue
        for x, y in _scope_pairs(a, b):
            overlap = max((_normal(x), _normal(y)), key=len)
            if not any(overlap.startswith(_normal(shared)) for shared in graph["shared_surfaces"]):
                fail("undeclared_scope_overlap", a["node_id"], {"other_node": b["node_id"], "prefixes": [x, y]})
    if _safe_path(graph["template"]["path"]):
        path = Path(template_path)
        if not path.is_absolute():
            path = repo / path
        try:
            expected_hash = _digest(path)
            if (repo / graph["template"]["path"]).resolve() != path.resolve() or expected_hash != graph["template"]["sha256"]:
                fail("template_not_kernel_template", "template", "template path and hash must match the caller's kernel template")
            if expected_hash != graph["template"]["sha256"]:
                fail("template_changed", "template", "template hash differs from pinned bytes")
            template = load_template(path)
            if template["mode"] != graph["mode"]:
                fail("template_mode_mismatch", "template", template["mode"])
            expected = {(p["program_id"], n["node_id"]): n for p in template["programs"] for n in p["nodes"]}
            represented = set()
            for nid, node in nodes.items():
                mapping = node["template_node"]
                if mapping is None:
                    continue
                key = (mapping["program_id"], mapping["node_id"])
                spec = expected.get(key)
                if spec is None:
                    fail("template_node_unknown", nid, list(key))
                    continue
                if node["task_kind"] != spec["task_kind"]:
                    fail("template_task_kind_mismatch", nid, spec["task_kind"])
                if node["kernel_role"] != spec["role"]:
                    fail("template_kernel_role_mismatch", nid, spec["role"])
                if any(o["artifact_id"] == spec["produces"] for o in node["outputs"]):
                    represented.add(key)
            for key, spec in expected.items():
                if spec["required"] and key not in represented:
                    fail("required_template_node_missing", "/".join(key), spec["produces"])
                downstream = producers.get(spec["produces"])
                for upstream_id in spec["depends_on"]:
                    upstream_spec = expected.get((key[0], upstream_id))
                    upstream = producers.get(upstream_spec["produces"]) if upstream_spec else None
                    if upstream_spec and not upstream_spec["required"] and not upstream:
                        continue
                    if downstream and (not upstream or upstream not in ancestors[downstream]):
                        fail("template_order_violated", downstream, f"must follow {key[0]}/{upstream_id}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            fail("template_unreadable", "template", str(exc))
    if check_briefs:
        try:
            from .workstream_brief import lint_brief
        except ImportError:
            from workstream_brief import lint_brief
        for nid, node in nodes.items():
            if "brief" not in node or not _safe_path(node["brief"]):
                continue
            path = repo / node["brief"]
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                fail("brief_not_utf8", nid, str(exc))
                continue
            except OSError as exc:
                fail("brief_missing", nid, str(exc))
                continue
            failures.extend({**item, "node": nid} for item in lint_brief(text, node, graph))
    return failures


def ready_nodes(graph, states, artifacts) -> list[str]:
    deps = dependencies(graph)
    nodes = {n["node_id"]: n for n in graph["nodes"]}
    attached = {aid for n in nodes.values() for aid in n.get("verifies", [])}
    ready = []
    for nid, node in nodes.items():
        if states.get(nid) != "pending" or any(states.get(d) != "complete" for d in deps[nid]):
            continue
        inputs = list(node["inputs"])
        if node["kind"] == "integration":
            inputs.extend({"artifact_id": o["artifact_id"], "requires_verified": False}
                          for target in node["integrates"] for o in nodes[target]["outputs"])
        if all((record := artifacts.get(item["artifact_id"], {})).get("available") is True
               and record.get("flagged") is False
               and (not (item["requires_verified"] or node["kind"] in ("synthesis", "integration") and item["artifact_id"] in attached)
                    or record.get("verified") == "agree") for item in inputs):
            ready.append(nid)
    return sorted(ready, key=lambda nid: (-nodes[nid]["priority"], nid))


def parallel_plan(graph) -> dict:
    nodes = {n["node_id"]: n for n in graph["nodes"]}
    deps, depths = dependencies(graph), {}
    remaining = set(nodes)
    while remaining:
        layer = [n for n in remaining if all(d in depths for d in deps[n])]
        if not layer:
            raise ValueError("cyclic or unresolved dependencies")
        for nid in layer:
            depths[nid] = 1 + max((depths[d] for d in deps[nid]), default=-1)
        remaining.difference_update(layer)
    waves = []
    for depth in sorted(set(depths.values())):
        bins = []
        for nid in sorted((n for n in nodes if depths[n] == depth), key=lambda n: (-nodes[n]["priority"], n)):
            wave = next((w for w in bins if all(not _scope_pairs(nodes[nid], nodes[other]) for other in w)), None)
            if wave is None:
                wave = []
                bins.append(wave)
            wave.append(nid)
        waves.extend(bins)
    serialized = []
    for a, b in itertools.combinations(sorted(nodes), 2):
        pairs = _scope_pairs(nodes[a], nodes[b])
        if pairs:
            ordered = a in _ancestors(deps, b) or b in _ancestors(deps, a)
            serialized.append({"nodes": [a, b], "prefixes": [list(pair) for pair in pairs],
                               "reason": "dependency" if ordered else "scope_overlap"})
    return {"waves": waves, "serialized": serialized}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "plan", "ready", "explain"])
    parser.add_argument("--program", required=True, type=Path)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--template", type=Path)
    parser.add_argument("--no-briefs", action="store_true")
    parser.add_argument("--state", type=Path)
    parser.add_argument("--node")
    args = parser.parse_args(argv)
    try:
        graph = load_graph(args.program)
        template = kernel_template_path(args.repo, graph)
        failures = validate_graph(graph, repo=args.repo, template_path=template, check_briefs=not args.no_briefs)
        if args.template is not None:
            supplied = args.template if args.template.is_absolute() else args.repo / args.template
            if template is None or supplied.resolve() != template.resolve():
                failures.append(_failure("template_not_kernel_template", "template", "--template must be the repository's mode template"))
        result = {"failures": failures}
        if not failures:
            if args.command == "plan":
                result.update(parallel_plan(graph))
            elif args.command == "ready":
                if args.state is None:
                    raise ValueError("ready requires --state with states and artifacts mappings")
                state = load_graph(args.state)
                if not isinstance(state, dict) or not isinstance(state.get("states"), dict) or not isinstance(state.get("artifacts"), dict):
                    raise ValueError("state must contain states and artifacts mappings")
                for aid, record in state["artifacts"].items():
                    if (not isinstance(record, dict) or type(record.get("available")) is not bool
                            or type(record.get("flagged")) is not bool or "verified" not in record
                            or record["verified"] not in (None, "agree", "disagree", "cannot_verify")):
                        failures.append(_failure("artifact_record_invalid", aid, "expected available/flagged booleans and a verified verdict or null"))
                if not failures:
                    result["ready"] = ready_nodes(graph, state["states"], state["artifacts"])
            elif args.command == "explain":
                nodes = {n["node_id"]: n for n in graph["nodes"]}
                if args.node not in nodes:
                    raise ValueError("explain requires a known --node")
                deps = dependencies(graph)
                result.update(binding=node_binding(graph, load_policy(args.repo), args.node),
                              upstream=sorted(_ancestors(deps, args.node)),
                              downstream=sorted(n for n in nodes if args.node in _ancestors(deps, n)),
                              scope_conflicts=[p for p in parallel_plan(graph)["serialized"] if args.node in p["nodes"]],
                              template_node=nodes[args.node]["template_node"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result = {"failures": [_failure("command_error", args.node, str(exc))]}
    print(json.dumps(result, indent=2, sort_keys=True))
    return int(bool(result["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
