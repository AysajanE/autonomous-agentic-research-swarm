#!/usr/bin/env python3
"""Offline artifact-label, confirmation-partition checks (stdlib)."""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re


GRAPH_VERSION = "research_swarm.artifact_graph.v1"
SEAL_VERSION = "research_swarm.partition_seal.v1"
ORIGINS = {"observed", "synthetic_by_design", "mixed_observed_synthetic", "illustrative", "fixture"}
LABELS = {
    "data_origin": ORIGINS,
    "execution": {"executed", "not_executed"},
    "evidential_status": {"confirmatory", "exploratory"},
}
CLAIM_TYPES = {"descriptive", "associational", "causal", "theoretical", "computational", "counterfactual"}
SHA = re.compile(r"[0-9a-f]{64}\Z")


class Refusal(ValueError):
    def __init__(self, failures):
        self.failures = failures
        super().__init__("; ".join(failures))


def fail(artifact, rule, claim="<none>"):
    return f"artifact={artifact} claim={claim} rule={rule}"


def require(condition, message):
    if not condition:
        raise Refusal([message])


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def timestamp(value):
    if not nonempty(value) or "T" not in value:
        return False
    try:
        return datetime.fromisoformat(value).utcoffset() is not None
    except ValueError:
        return False


def file_errors(path, digest, artifact):
    if not isinstance(digest, str) or not SHA.fullmatch(digest):
        return [fail(artifact, "invalid sha256")]
    if not path.is_file():
        return [fail(artifact, "file missing")]
    if sha256(path) != digest:
        return [fail(artifact, "file sha256 mismatch")]
    return []


def join_labels(inputs):
    origins = {labels["data_origin"] for labels in inputs}
    if "fixture" in origins:
        origin = "fixture"
    elif "illustrative" in origins:
        origin = "illustrative"
    elif "mixed_observed_synthetic" in origins or len(origins) > 1:
        origin = "mixed_observed_synthetic"
    else:
        origin = next(iter(origins))
    return {
        "data_origin": origin,
        "execution": "not_executed" if any(x["execution"] == "not_executed" for x in inputs) else "executed",
        "evidential_status": "exploratory" if any(x["evidential_status"] == "exploratory" for x in inputs) else "confirmatory",
    }


def inspect_graph(path):
    """Validate structure/hashes; derive using evidentiary edges, never cached labels."""
    graph = read_json(path)
    require(isinstance(graph, dict) and graph.get("schema_version") == GRAPH_VERSION,
            fail(path, "invalid graph version"))
    require(isinstance(graph.get("mode"), str) and graph["mode"] in {"empirical", "modeling", "hybrid"},
            fail(path, "invalid mode"))
    require(isinstance(graph.get("nodes"), list) and graph["nodes"] and isinstance(graph.get("edges"), list),
            fail(path, "nodes must be nonempty and edges a list"))
    nodes, parents, children, indegree = {}, {}, {}, {}
    resolved_paths = set()
    errors = []
    for node in graph["nodes"]:
        require(isinstance(node, dict) and nonempty(node.get("path")), fail(path, "node needs path"))
        name = node["path"]
        require(name not in nodes, fail(name, "duplicate node"))
        # Reject aliases of a single file: they could otherwise carry different root labels.
        resolved = (Path(path).parent / name).resolve()
        require(resolved not in resolved_paths, fail(name, "duplicate file alias"))
        resolved_paths.add(resolved)
        labels = node.get("declared_labels")
        require(isinstance(labels, dict), fail(name, "declared_labels must be an object"))
        for key, allowed in LABELS.items():
            require(key in labels and isinstance(labels[key], str) and labels[key] in allowed,
                    fail(name, f"missing or invalid declared {key}"))
        require(labels.keys() == LABELS.keys(), fail(name, "unknown declared label"))
        require("producing_run_id" in node and (node["producing_run_id"] is None or nonempty(node["producing_run_id"])),
                fail(name, "producing_run_id must be null or nonempty text"))
        errors.extend(file_errors(resolved, node.get("sha256"), name))
        nodes[name], parents[name], children[name], indegree[name] = node, [], [], 0
    seen = set()
    for edge in graph["edges"]:
        require(isinstance(edge, dict) and isinstance(edge.get("kind"), str)
                and edge["kind"] in {"evidentiary", "context"}, fail(path, "invalid edge kind"))
        source, target = edge.get("source"), edge.get("target")
        require(isinstance(source, str) and isinstance(target, str) and source in nodes and target in nodes,
                fail(f"{source}->{target}", "edge references missing node"))
        key = (source, target, edge["kind"])
        require(key not in seen, fail(target, "duplicate edge"))
        seen.add(key)
        children[source].append(target)
        indegree[target] += 1
        if edge["kind"] == "evidentiary":
            parents[target].append(source)
    queue = deque(name for name, count in indegree.items() if count == 0)
    derived = {}
    while queue:
        name = queue.popleft()
        derived[name] = join_labels([derived[p] for p in parents[name]]) if parents[name] else dict(nodes[name]["declared_labels"])
        for child in children[name]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if len(derived) != len(nodes):
        errors.append(fail(",".join(name for name, count in indegree.items() if count), "cycle in artifact graph"))
    if errors:
        raise Refusal(errors)
    return graph, nodes, parents, derived


def label_errors(nodes, parents, derived):
    errors = []
    for name, node in nodes.items():
        declared = node["declared_labels"]
        for key in LABELS:
            if declared[key] != derived[name][key]:
                errors.append(fail(name, f"declared {key}={declared[key]} disagrees with derived {derived[name][key]}"))
        if declared["execution"] == "executed" and not nonempty(node.get("producing_run_id")):
            errors.append(fail(name, "executed requires producing run id"))
        if not parents[name]:
            if declared["data_origin"] == "mixed_observed_synthetic":
                errors.append(fail(name, "mixed origin requires observed and synthetic evidentiary inputs"))
            if declared["data_origin"] == "synthetic_by_design":
                seed = node.get("seed")
                if (not nonempty(node.get("generator_command")) or isinstance(seed, bool)
                        or not (type(seed) is int or nonempty(seed))):
                    errors.append(fail(name, "synthetic root requires generator command and seed"))
    return errors


def ancestors(name, parents):
    found, pending = set(), list(parents[name])
    while pending:
        item = pending.pop()
        if item not in found:
            found.add(item)
            pending.extend(parents[item])
    return found


def check(graph_path, claims_path, sources_path, seal_path, mode):
    graph, nodes, parents, derived = inspect_graph(graph_path)
    require(graph["mode"] == mode, fail(graph_path, "graph_mode_mismatch"))
    digests = read_seal(seal_path)
    errors = label_errors(nodes, parents, derived)
    for name, node in nodes.items():
        if (not parents[name] and node["declared_labels"]["evidential_status"] == "confirmatory"
                and node["sha256"] not in digests):
            errors.append(fail(name, "unsealed_root_declared_confirmatory"))
    ledger = read_json(claims_path)
    require(isinstance(ledger, dict) and isinstance(ledger.get("claims"), list) and ledger["claims"],
            fail(claims_path, "claims must be a nonempty list"))
    claims = {}
    for row in ledger["claims"]:
        require(isinstance(row, dict) and nonempty(row.get("claim_id")), fail(claims_path, "claim needs id"))
        cid = row["claim_id"]
        require(cid not in claims and isinstance(row.get("type"), str) and row["type"] in CLAIM_TYPES,
                fail(claims_path, "duplicate claim or unsupported claim type", cid))
        claims[cid] = row["type"]
    sources = read_json(sources_path)
    require(isinstance(sources, list), fail(sources_path, "paper sources must be a JSON list"))
    covered = set()
    for row in sources:
        require(isinstance(row, dict) and nonempty(row.get("claim_id")), fail(sources_path, "source row needs claim id"))
        cid, ctype = row["claim_id"], row.get("claim_type")
        require(cid in claims and ctype == claims[cid], fail(sources_path, "claim type must match ledger", cid))
        require(cid not in covered, fail(sources_path, "duplicate claim mapping", cid))
        covered.add(cid)
        paths = row.get("source_artifacts")
        require(isinstance(paths, list) and paths and all(nonempty(p) for p in paths),
                fail(sources_path, "claim needs nonempty source_artifacts", cid))
        claim_lineage = set()
        for name in paths:
            require(name in nodes, fail(name, "paper source missing from graph", cid))
            claim_lineage.update(ancestors(name, parents) | {name})
        for item in sorted(claim_lineage):
            labels = derived[item]
            if labels["execution"] != "executed":
                errors.append(fail(item, "paper evidence must be executed", cid))
            if labels["evidential_status"] != "confirmatory":
                errors.append(fail(item, "paper evidence must be confirmatory", cid))
            origin = labels["data_origin"]
            if origin in {"fixture", "illustrative"}:
                errors.append(fail(item, f"paper evidence refuses {origin}", cid))
            elif origin == "synthetic_by_design" and ctype not in {"theoretical", "computational", "counterfactual"}:
                errors.append(fail(item, f"{ctype} requires observed evidence", cid))
            elif origin == "mixed_observed_synthetic":
                if ctype != "counterfactual" or mode != "hybrid":
                    errors.append(fail(item, "mixed origin requires a hybrid counterfactual claim", cid))
        if mode == "hybrid" and ctype == "counterfactual":
            root_origins = {
                name: {derived[item]["data_origin"] for item in ancestors(name, parents) | {name}
                       if not parents[item]}
                for name in paths
            }
            for name, origins in root_origins.items():
                if origins == {"synthetic_by_design"}:
                    errors.append(fail(name, "hybrid counterfactual refuses synthetic-only cited source", cid))
            bridged = any({"observed", "synthetic_by_design"} <= origins
                          for origins in root_origins.values())
            if not bridged:
                errors.append(fail(",".join(paths), "hybrid counterfactual requires observed and synthetic evidentiary roots in one cited source lineage", cid))
    for cid in sorted(claims.keys() - covered):
        errors.append(fail(sources_path, "claim missing paper-source mapping", cid))
    if errors:
        raise Refusal(errors)
    return {"artifacts": len(nodes), "claims": len(covered)}


def seal(rule, files, out):
    require(nonempty(rule), fail(out, "seal requires partition rule"))
    out = Path(out).resolve()
    require(not out.exists(), fail(out, "seal is append-only; choose a new output path"))
    records = []
    for name in files:
        path = Path(name).resolve()
        require(path.is_file(), fail(name, "sealed file missing"))
        records.append({"path": os.path.relpath(path, out.parent), "sha256": sha256(path)})
    require(records and len({r["path"] for r in records}) == len(records), fail(out, "seal requires unique files"))
    payload = {"schema_version": SEAL_VERSION, "rule": rule,
               "sealed_at": datetime.now(timezone.utc).isoformat(), "files": records}
    # Exclusive creation preserves the first seal even if two callers race.
    with out.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return {"sealed_files": len(records), "seal": str(out)}


def read_seal(path):
    payload = read_json(path)
    require(isinstance(payload, dict) and payload.get("schema_version") == SEAL_VERSION
            and nonempty(payload.get("rule")) and timestamp(payload.get("sealed_at")), fail(path, "invalid seal"))
    records = payload.get("files")
    require(isinstance(records, list) and records, fail(path, "seal requires files"))
    names = set()
    for row in records:
        require(isinstance(row, dict) and nonempty(row.get("path")) and row["path"] not in names
                and isinstance(row.get("sha256"), str) and SHA.fullmatch(row["sha256"]), fail(path, "invalid sealed file"))
        names.add(row["path"])
    return {row["sha256"] for row in records}


def verify_workspace(seal_path, workspace):
    digests = read_seal(seal_path)
    workspace = Path(workspace)
    require(workspace.is_dir(), fail(workspace, "workspace must exist"))
    errors = []
    # Follow directory symlinks too; avoid loops, and inspect linked files by content.
    visited = set()
    def unreadable(error):
        raise error

    for directory, subdirs, files in os.walk(workspace, followlinks=True, onerror=unreadable):
        resolved = Path(directory).resolve()
        if resolved in visited:
            subdirs[:] = []
            continue
        visited.add(resolved)
        for name in files:
            path = Path(directory) / name
            require(path.is_file(), fail(path, "workspace member is not a readable regular file"))
            if sha256(path) in digests:
                errors.append(fail(path, "exploration workspace contains sealed content"))
    if errors:
        raise Refusal(errors)
    return {"workspace": str(workspace)}


def verify_confirmatory(seal_path, graph_path, artifact):
    digests = read_seal(seal_path)
    _, nodes, parents, derived = inspect_graph(graph_path)
    require(artifact in nodes, fail(artifact, "artifact missing from graph"))
    errors = label_errors(nodes, parents, derived)
    lineage = ancestors(artifact, parents)
    if not any(nodes[name]["sha256"] in digests for name in lineage):
        errors.append(fail(artifact, "confirmatory run requires sealed evidentiary ancestor"))
    for name in sorted(lineage | {artifact}):
        if derived[name]["evidential_status"] == "exploratory":
            errors.append(fail(name, "confirmatory run refuses exploratory evidence"))
        if not parents[name] and nodes[name]["sha256"] not in digests:
            errors.append(fail(name, "unsealed_evidentiary_data_root"))
    if derived[artifact]["execution"] != "executed":
        errors.append(fail(artifact, "confirmatory artifact must be executed"))
    if errors:
        raise Refusal(errors)
    return {"artifact": artifact, "sealed_ancestor": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    derive = commands.add_parser("derive", help="write derived_labels into the supplied graph")
    derive.add_argument("--graph", required=True, type=Path)
    checker = commands.add_parser("check")
    checker.add_argument("--graph", required=True, type=Path)
    checker.add_argument("--claims", required=True, type=Path)
    checker.add_argument("--paper-sources", required=True, type=Path)
    checker.add_argument("--seal", required=True, type=Path)
    checker.add_argument("--mode", required=True, choices=("empirical", "modeling", "hybrid"))
    sealer = commands.add_parser("seal")
    sealer.add_argument("--rule", required=True)
    sealer.add_argument("--files", required=True, nargs="+", type=Path)
    sealer.add_argument("--out", required=True, type=Path)
    workspace = commands.add_parser("verify-workspace")
    workspace.add_argument("--seal", required=True, type=Path)
    workspace.add_argument("--workspace", required=True, type=Path)
    confirm = commands.add_parser("verify-confirmatory")
    confirm.add_argument("--seal", required=True, type=Path)
    confirm.add_argument("--graph", required=True, type=Path)
    confirm.add_argument("--artifact", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "derive":
            graph, nodes, _, derived = inspect_graph(args.graph)
            for name, node in nodes.items():
                node["derived_labels"] = derived[name]
            write_json(args.graph, graph)
            result = {"artifacts": len(nodes)}
        elif args.command == "check":
            result = check(args.graph, args.claims, args.paper_sources, args.seal, args.mode)
        elif args.command == "seal":
            result = seal(args.rule, args.files, args.out)
        elif args.command == "verify-workspace":
            result = verify_workspace(args.seal, args.workspace)
        elif args.command == "verify-confirmatory":
            result = verify_confirmatory(args.seal, args.graph, args.artifact)
    except (Refusal, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, **getattr(exc, "result", {}),
                          "failures": exc.failures if isinstance(exc, Refusal) else [str(exc)]}))
        return 1
    print(json.dumps({"ok": True, **result}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
