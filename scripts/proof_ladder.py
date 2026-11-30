#!/usr/bin/env python3
"""Hash-bound, offline proof certificates. No proof tools run in check or table."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import signal
import tomllib

# Importing this module, including from tests, must not create checkout caches.
sys.dont_write_bytecode = True
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from falsify_claims import evaluate_falsification_spec


KERNEL = Path(__file__).resolve().parents[1]
VERSION = "research_swarm.proof_verification.v1"
STANDARD_AXIOMS = ["propext", "Quot.sound", "Classical.choice"]
CONFIG_FILES = ("lakefile.toml", "lean-toolchain", "lake-manifest.json")
STEPS = ("resolve_dependencies", "build_challenge", "build_solution", "export_challenge",
         "export_solution", "compare_statements", "check_axioms")
OUTPUT_LIMIT = 16384  # UTF-8 bytes per process-output field in the durable record.
ADVISORY_EXIT = 3
# Lake/CLI/Check.lean: builtinTargets and primitiveTargets, in export order.
EXPORT_BUILTINS = ["Quot", "Quot.mk", "Quot.lift", "Quot.ind"]
EXPORT_PRIMITIVES = [
    "Nat.add", "Nat.sub", "Nat.mul", "Nat.pow", "Nat.gcd", "Nat.div", "Nat.mod",
    "Nat.beq", "Nat.ble", "Nat.land", "Nat.lor", "Nat.xor", "Nat.shiftLeft",
    "Nat.shiftRight", "String.ofList", "Char.ofNat", "List", "eagerReduce", "Nat",
    "String", "String.mk", "Char", "optParam", "autoParam", "semiOutParam", "outParam",
]
MODULE_NAME = r"[A-Za-z_][A-Za-z_0-9']*(?:\.[A-Za-z_][A-Za-z_0-9']*)*"
RELEASED_TOOLCHAIN = r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+:v[0-9]+\.[0-9]+\.[0-9]+(?:-rc[0-9]+)?"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode("utf-8")).hexdigest()


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    def constant(value):
        raise ValueError(f"non-finite JSON constant: {value}")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


class Invalid(ValueError):
    def __init__(self, rule, detail):
        super().__init__(detail)
        self.rule = rule


class Problems(Invalid):
    def __init__(self, problems):
        super().__init__(problems[0].rule, str(problems[0]))
        self.problems = problems


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return strict_json(path.read_text(encoding="utf-8"))


def timestamp(value):
    if not isinstance(value, str):
        raise ValueError("timestamp must be a string")
    result = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("timestamp needs a timezone")
    return result


def schema_errors(value, schema, document=None, where="$"):
    """Validate exactly the JSON Schema vocabulary used by our certificate schemas."""
    if isinstance(schema, bool):
        return [] if schema else [f"{where}: unexpected property"]
    document = schema if document is None else document
    if "$ref" in schema:
        target = document
        for part in schema["$ref"].removeprefix("#/").split("/"):
            target = target[part]
        return schema_errors(value, target, document, where)
    errors = []
    types = {"object": isinstance(value, dict), "array": isinstance(value, list),
             "string": isinstance(value, str), "integer": type(value) is int,
             "boolean": type(value) is bool}
    if "type" in schema and not types[schema["type"]]:
        return [f"{where}: expected {schema['type']}"]
    for key in ("const", "enum"):
        if key in schema and (value != schema[key] if key == "const" else value not in schema[key]):
            errors.append(f"{where}: {key}")
    if "oneOf" in schema and sum(not schema_errors(value, s, document, where)
                                  for s in schema["oneOf"]) != 1:
        errors.append(f"{where}: level-specific certificate incomplete (oneOf)")
    if isinstance(value, dict):
        errors.extend(f"{where}.{key}: required" for key in schema.get("required", []) if key not in value)
        for key, item in value.items():
            child = schema.get("properties", {}).get(key, schema.get("additionalProperties", True))
            errors.extend(schema_errors(item, child, document, f"{where}.{key}"))
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", len(value)):
            errors.append(f"{where}: item count")
        if schema.get("uniqueItems") and len({json.dumps(x, sort_keys=True) for x in value}) != len(value):
            errors.append(f"{where}: duplicate items")
        for i, item in enumerate(value):
            errors.extend(schema_errors(item, schema.get("items", True), document, f"{where}[{i}]"))
    if isinstance(value, str):
        if len(value.strip()) < schema.get("minLength", 0):
            errors.append(f"{where}: empty string")
        if "pattern" in schema and re.fullmatch(schema["pattern"], value) is None:
            errors.append(f"{where}: pattern")
        try:
            if schema.get("format") == "date-time":
                timestamp(value)
            elif schema.get("format") == "date":
                dt.date.fromisoformat(value)
        except ValueError:
            errors.append(f"{where}: {schema['format']}")
    return errors


def safe_path(repo, relative):
    path = Path(relative)
    if path.is_absolute() or not path.parts or any(p in {".", ".."} for p in path.parts):
        raise Invalid("unsafe_path", relative)
    target = repo / path
    if any(p.is_symlink() for p in [target, *target.parents] if p != repo.parent):
        raise Invalid("unsafe_path", f"symlink: {relative}")
    if not target.resolve().is_relative_to(repo):
        raise Invalid("unsafe_path", relative)
    return target


class Inputs:
    def __init__(self, repo):
        self.repo = repo
        self.hashes = {}

    def file(self, relative):
        path = safe_path(self.repo, relative)
        if not path.is_file():
            raise Invalid("missing_evidence", relative)
        self.hashes[relative] = sha(path)
        return path

    def artifact(self, ref, rule="evidence_hash_mismatch"):
        path = self.file(ref["path"])
        if self.hashes[ref["path"]] != ref["sha256"]:
            raise Invalid(rule, ref["path"])
        return path


def ledger(repo):
    value = read_json(safe_path(repo, "contracts/claims.yaml"))
    claims = value.get("claims") if isinstance(value, dict) else None
    if not isinstance(claims, list):
        raise Invalid("invalid_ledger", "claims must be a list")
    seen = set()
    for claim in claims:
        if not isinstance(claim, dict) or not isinstance(claim.get("claim_id"), str):
            raise Invalid("invalid_ledger", "claim_id required")
        cid = claim["claim_id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", cid) or cid in seen:
            raise Invalid("invalid_ledger", f"invalid or duplicate claim_id: {cid}")
        if not isinstance(claim.get("type"), str) or type(claim.get("headline", False)) is not bool:
            raise Invalid("invalid_ledger", f"type/headline invalid: {cid}")
        seen.add(cid)
    return claims


def load_status(inputs, cid):
    path = inputs.file(f"reports/proofs/{cid}/status.json")
    status = read_json(path)
    problems = []
    if isinstance(status, dict) and status.get("level") == "P4" and isinstance(status.get("evidence"), dict) and "definition_names" in status["evidence"]:
        problems.append(Invalid("definition_names_not_supported", "definition holes are not supported"))
    schema = read_json(KERNEL / "contracts/schemas/proof_status_v1.json")
    errors = schema_errors(status, schema)
    if isinstance(status, dict):
        for branch in schema["oneOf"]:
            if status.get("level") == branch["properties"]["level"]["const"]:
                errors.extend(schema_errors(status, branch, schema))
                break
    errors = list(dict.fromkeys(errors))
    problems.extend(Invalid("status_schema", error) for error in errors)
    if isinstance(status, dict) and status.get("claim_id") != cid:
        problems.append(Invalid("claim_id_mismatch", cid))
    if not errors and timestamp(status["updated_at"]) < timestamp(status["created_at"]):
        problems.append(Invalid("status_timestamp", "updated_at precedes created_at"))
    if problems:
        raise Problems(problems)
    return status


def collect(problems, function, *args, **kwargs):
    """Continue independent read-only checks after a refusal."""
    try:
        return function(*args, **kwargs)
    except Problems as exc:
        problems.extend(exc.problems)
    except (Invalid, OSError, ValueError, KeyError, TypeError) as exc:
        problems.append(exc if isinstance(exc, Invalid) else Invalid("invalid_certificate", str(exc)))


def p4_inputs(inputs, status):
    evidence = status["evidence"]
    project = safe_path(inputs.repo, evidence["project_dir"])
    if not project.is_dir():
        raise Invalid("missing_project", evidence["project_dir"])
    problems = []
    overrides = project / ".lake/package-overrides.json"
    if overrides.exists() or overrides.is_symlink():
        problems.append(Invalid("package_overrides_present", str(overrides)))
    if (project / "lakefile.lean").exists() or (project / "lakefile.lean").is_symlink():
        problems.append(Invalid("lakefile_not_declarative", "only lakefile.toml is supported"))
    configs = {(Path(evidence["project_dir"]) / name).as_posix() for name in CONFIG_FILES}
    for path in sorted(configs):
        collect(problems, inputs.file, path)
    sources = set()
    for directory, dirs, files in os.walk(project, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in {".lake", ".git"})
        for name in dirs:
            collect(problems, safe_path, inputs.repo, (Path(directory) / name).relative_to(inputs.repo).as_posix())
        for name in sorted(files):
            if name.endswith(".lean"):
                relative = (Path(directory) / name).relative_to(inputs.repo).as_posix()
                collect(problems, inputs.file, relative)
                sources.add(relative)
    # Configuration is always part of the reviewed surface.
    declared = evidence.get("statement_surface", [])
    surface = {path for path in declared if isinstance(path, str)} | configs if isinstance(declared, list) else configs
    for path in sorted(surface):
        collect(problems, inputs.file, path)
        if path not in sources | configs:
            problems.append(Invalid("statement_surface_invalid", path))
    for key in ("challenge_module", "solution_module"):
        module = evidence.get(key)
        if not isinstance(module, str) or not re.fullmatch(MODULE_NAME, module):
            continue  # The status schema reports this invalid module name.
        path = (Path(evidence["project_dir"]) / (module.replace(".", "/") + ".lean")).as_posix()
        collect(problems, inputs.file, path)
        if key == "challenge_module" and path not in surface:
            problems.append(Invalid("statement_surface_incomplete", "challenge module must be in the surface: " + module))
    if problems:
        raise Problems(problems)
    toolchain = (project / "lean-toolchain").read_text(encoding="utf-8").strip()
    return configs, sources, surface, toolchain


def package_name(value):
    if isinstance(value, str) and value.startswith("«") and value.endswith("»"):
        value = value[1:-1]
    if (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", value)
            or value in {".", ".."}):
        raise Invalid("dependency_manifest_invalid", "invalid package name")
    return value


def manifest_dependencies(inputs, directory, problems=None):
    errors = [] if problems is None else problems
    start = len(errors)

    def issue(rule, detail):
        errors.append(Invalid(rule, detail))

    def keys(table, allowed):
        for key in table:
            if key not in allowed:
                issue("manifest_key_not_allowed:" + key, key)

    def value(key):
        issue("manifest_value_not_allowed:" + key, key)

    def name(table):
        raw = table.get("name")
        if (isinstance(raw, str) and not (raw.startswith("«") and raw.endswith("»"))
                and not re.fullmatch(r"(?:[A-Za-z_][A-Za-z0-9_]*|0|[1-9][0-9]*)(?:\.(?:[A-Za-z_][A-Za-z0-9_]*|0|[1-9][0-9]*))*", raw)):
            value("name")
            return None
        try:
            return package_name(raw)
        except Invalid:
            value("name")
            return None

    manifest = read_json(inputs.file((Path(directory) / "lake-manifest.json").as_posix()))
    if not isinstance(manifest, dict):
        raise Invalid("dependency_manifest_invalid", "manifest must be an object")
    keys(manifest, {"version", "fixedToolchain", "packagesDir", "packages", "name", "lakeDir"})
    if "version" in manifest and not isinstance(manifest["version"], str):
        value("version")
    if "fixedToolchain" in manifest and type(manifest["fixedToolchain"]) is not bool:
        value("fixedToolchain")
    if manifest.get("packagesDir") != ".lake/packages":
        value("packagesDir")
    if "lakeDir" in manifest and manifest["lakeDir"] != ".lake":
        value("lakeDir")
    if "name" in manifest:
        name(manifest)
    packages = manifest.get("packages")
    if not isinstance(packages, list):
        issue("dependency_manifest_invalid", "packages must be a list")
        packages = []
    dependencies = []
    for package in packages:
        if not isinstance(package, dict):
            issue("dependency_manifest_invalid", "package must be an object")
            continue
        keys(package, {"name", "type", "url", "rev", "inputRev", "scope", "inherited",
                       "configFile", "manifestFile", "subDir"})
        if package.get("type") != "git":
            value("type")
        if package.get("subDir") is not None:
            value("subDir")
        # An absent or extension-less name lets Lake prefer an unpinned lakefile.lean.
        if package.get("configFile") not in ("lakefile.lean", "lakefile.toml"):
            value("configFile")
        if package.get("manifestFile") not in (None, "lake-manifest.json"):
            value("manifestFile")
        valid_revision = isinstance(package.get("rev"), str) and re.fullmatch(
            r"[0-9a-fA-F]{40}(?:[0-9a-fA-F]{24})?", package["rev"])
        if not valid_revision:
            issue("dependency_manifest_invalid", "each package needs a name and full pinned Git revision")
        package_id = name(package)
        if package_id is not None and valid_revision and package.get("type") == "git":
            dependencies.append({"name": package_id, "rev": package["rev"]})
    if len({d["name"] for d in dependencies}) != len(dependencies):
        issue("dependency_manifest_invalid", "duplicate dependency name")
    if problems is None and len(errors) > start:
        raise Problems(errors)
    return sorted(dependencies, key=lambda d: d["name"])


def validate_lakefile(path, dependencies, problems=None):
    """Match Lake's nested option names and collect independent configuration errors."""
    try:
        config = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise Invalid("lakefile_invalid", str(exc)) from exc
    errors = [] if problems is None else problems
    start = len(errors)

    def issue(rule, detail):
        errors.append(Invalid(rule, detail))

    def keys(table, allowed, prefix=""):
        for key in table:
            if key not in allowed:
                dotted = prefix + key
                issue("lakefile_key_not_allowed:" + dotted, dotted)

    def invalid(key):
        issue("lakefile_invalid", key)

    metadata = {"name", "version", "keywords", "description", "license", "homepage"}
    keys(config, metadata | {"leanOptions", "require", "lean_lib"})
    for key in metadata & config.keys():
        value = config[key]
        if not (isinstance(value, str) or isinstance(value, list)
                and all(isinstance(item, str) for item in value)):
            invalid(key)
    for section, allowed in [("lean_lib", {"name", "roots"}),
                             ("require", {"name", "scope", "git", "rev"})]:
        entries = config.get(section, [])
        if not isinstance(entries, list):
            invalid(section)
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                invalid(section)
                continue
            keys(entry, allowed, section + ".")
            if not isinstance(entry.get("name"), str):
                invalid(section + ".name")
            if section == "lean_lib":
                roots = entry.get("roots")
                if (not isinstance(roots, list) or not roots
                        or any(not isinstance(root, str) or not re.fullmatch(MODULE_NAME, root) for root in roots)):
                    invalid("lean_lib.roots")
                if not isinstance(entry.get("name"), str) or not re.fullmatch(MODULE_NAME, entry["name"]):
                    invalid("lean_lib.name")
            else:
                for key, value in entry.items():
                    if not isinstance(value, str):
                        invalid("require." + key)
                try:
                    package_id = package_name(entry.get("name"))
                except Invalid as exc:
                    errors.append(exc)
                    continue
                if package_id not in {d["name"] for d in dependencies}:
                    issue("lakefile_requirement_missing_manifest", package_id)
    options = config.get("leanOptions", {})
    flattened = {}

    def flatten(table, prefix=""):
        # Lake/Load/Toml.lean decodeLeanOptionsAux joins nested Name components.
        for key, value in table.items():
            name = prefix + key
            if "." in key:
                issue("lean_option_quoted_dotted_key", "leanOptions." + name)
                continue
            if isinstance(value, dict):
                flatten(value, name + ".")
            else:
                flattened[name] = value

    if not isinstance(options, dict):
        invalid("leanOptions")
    else:
        flatten(options)
    limits = {"maxSynthPendingDepth", "maxRecDepth", "maxHeartbeats",
              "synthInstance.maxHeartbeats", "synthInstance.maxSize"}
    for key, value in flattened.items():
        if (key not in limits | {"autoImplicit", "relaxedAutoImplicit"}
                and not key.startswith(("pp.", "linter.", "weak.linter."))):
            keys({key: value}, set(), "leanOptions.")
        if not isinstance(value, (str, bool, int, float)):
            invalid("leanOptions." + key)
    for key in ("autoImplicit", "relaxedAutoImplicit"):
        if flattened.get(key) is not False:
            issue("auto_bound_implicits_not_disabled", "leanOptions." + key + " must explicitly be false")
    if problems is None and len(errors) > start:
        raise Problems(errors)


def review_certificate(inputs, status, required, inventory_digest=None):
    ref = status.get("review")
    if ref is None:
        raise Invalid("missing_review", "cross-vendor statement review required")
    stale = "review_stale"
    review = read_json(inputs.artifact(ref, stale))
    if not isinstance(review, dict):
        raise Invalid("review_schema", "review must be an object")
    errors = schema_errors(review, read_json(KERNEL / "contracts/schemas/proof_review_v1.json"))
    p4_fields = {"theorem_names", "p4_inventory_sha256", "challenge_module", "solution_module"}
    if p4_fields & review.keys() and not p4_fields.issubset(review):
        errors.append("theorem_names, p4_inventory_sha256, challenge_module and solution_module must occur together")
    if errors:
        raise Invalid("review_schema", "; ".join(errors))
    if review["claim_id"] != status["claim_id"]:
        raise Invalid("review_claim_mismatch", review["claim_id"])
    if review["reviewer_vendor"].strip().casefold() == status["author_vendor"].strip().casefold():
        raise Invalid("review_same_vendor", review["reviewer_vendor"])
    if review["verdict"] not in {"faithful", "faithful-with-notes"}:
        raise Invalid("review_verdict", review["verdict"])
    if review["verdict"] == "faithful-with-notes" and not review.get("notes", "").strip():
        raise Invalid("review_notes_missing", "faithful-with-notes needs notes")
    if status["level"] == "P4":
        if review.get("no_auto_bound_implicits") is not True:
            raise Invalid("review_schema", "P4 review requires no_auto_bound_implicits: true")
        if not p4_fields.issubset(review):
            raise Invalid("review_schema", "P4 review requires " + ", ".join(sorted(p4_fields)))
        for key in ("challenge_module", "solution_module"):
            if review[key] != status["evidence"][key]:
                raise Invalid(stale, key + " changed")
        if review["theorem_names"] != status["evidence"]["theorem_names"]:
            raise Invalid("review_theorems_mismatch", "review and status theorem lists must match exactly, including order")
        if review["p4_inventory_sha256"] != inventory_digest:
            raise Invalid(stale, "P4 input inventory changed")
    if not required.issubset(review["bound_hashes"]):
        raise Invalid(stale, "review does not bind every statement/source input")
    for path, digest in review["bound_hashes"].items():
        if sha(inputs.file(path)) != digest:
            raise Invalid(stale, path)
    if timestamp(review["created_at"]) > timestamp(status["updated_at"]):
        raise Invalid("status_timestamp", "status predates its review")
    return review


def independence(inputs, evidence):
    derivations = evidence["derivations"]
    vendors = [d["vendor"].strip().casefold() for d in derivations]
    if len(set(vendors)) != 2:
        raise Invalid("derivation_same_vendor", "two different vendors required")
    if len({d["path"] for d in derivations}) != 2:
        raise Invalid("derivation_not_independent", "two distinct files required")
    for derivation in derivations:
        inputs.artifact(derivation)
    journal = inputs.artifact(evidence["journal"])
    events = [json.loads(line) for line in journal.read_text().splitlines() if line.strip()]
    times, created, read = [], {}, {}
    for event in events:
        if not isinstance(event, dict) or set(event) != {"event", "vendor", "path", "sha256", "timestamp"}:
            raise Invalid("independence_journal", "invalid journal entry")
        when = timestamp(event["timestamp"])
        times.append(when)
        if not isinstance(event["vendor"], str):
            raise Invalid("independence_journal", "vendor must be a string")
        vendor = event["vendor"].strip().casefold()
        if vendor not in vendors or event["event"] not in {"created", "read"}:
            raise Invalid("independence_journal", "unknown event/vendor")
        own = derivations[vendors.index(vendor)]
        other = derivations[1 - vendors.index(vendor)]
        ref = own if event["event"] == "created" else other
        entries = created if event["event"] == "created" else read
        if event["path"] != ref["path"] or event["sha256"] != ref["sha256"] or vendor in entries:
            raise Invalid("independence_journal", "duplicate event or incorrect artifact")
        entries[vendor] = when
    if times != sorted(set(times)) or set(created) != set(vendors) or set(read) != set(vendors):
        raise Invalid("independence_journal", "ordered creation and first-peer-read entries required")
    if any(created[v] >= read[v] for v in vendors):
        raise Invalid("derivation_not_independent", "a derivation was created after reading its peer")


def certificate(inputs, claim, status):
    """Validate the declared certificate without executing any external process."""
    evidence, level = status["evidence"], status["level"]
    required = {status["manuscript"]["path"]}
    safe_path(inputs.repo, status["manuscript"]["path"])
    observations = {}
    if level == "P3":
        refs = [evidence["script"], *evidence["inputs"]]
        required.update(ref["path"] for ref in refs)
        for path in required:
            safe_path(inputs.repo, path)
        # Check the review independently of status-declared artifact hashes. An
        # edited source invalidates its old review even if its status is also old.
        observations["review"] = review_certificate(inputs, status, required)
    if level == "P4":
        configs, sources, surface, toolchain = p4_inputs(inputs, status)
        required.update(configs | surface)
        for path in required:
            inputs.file(path)
        review_digest = digest({"file_hashes": {path: inputs.hashes[path] for path in sorted(required)},
                                **{key: evidence[key] for key in
                                   ("challenge_module", "solution_module", "theorem_names")}})
        observations["review"] = review_certificate(inputs, status, required, review_digest)
        if not re.fullmatch(RELEASED_TOOLCHAIN, toolchain):
            raise Invalid("toolchain_not_released", "expected origin/project:vMAJOR.MINOR.PATCH (optionally -rcN)")
        observations["toolchain"] = toolchain
        observations["dependencies"] = manifest_dependencies(inputs, evidence["project_dir"])
        validate_lakefile(inputs.repo / evidence["project_dir"] / "lakefile.toml", observations["dependencies"])
    elif level == "P3":
        for ref in [evidence["script"], *evidence["inputs"]]:
            inputs.artifact(ref)
            required.add(ref["path"])
    elif level == "P2":
        independence(inputs, evidence)
        record = read_json(inputs.artifact(evidence["falsification"]))
        results = record.get("results", []) if isinstance(record, dict) else []
        matching = [r for r in results if isinstance(r, dict) and r.get("claim_id") == claim["claim_id"]]
        if not isinstance(record, dict) or record.get("ok") is not True or len(matching) != 1 or matching[0].get("ok") is not True or matching[0].get("failures") != []:
            raise Invalid("falsification_record", "successful claim-specific falsify_claims output required")
        failures = evaluate_falsification_spec(claim.get("falsification_spec"))
        if failures:
            raise Invalid("numeric_falsification", json.dumps(failures, sort_keys=True))
        observations["numeric_falsification"] = {"ok": True, "failures": []}
    elif level == "P1":
        record = read_json(inputs.artifact(evidence["attestation"]))
        if not isinstance(record, dict) or record.get("claim_id") != claim["claim_id"] or not isinstance(record.get("name"), str) or not record["name"].strip():
            raise Invalid("owner_attestation", "claim_id, owner name and ISO date required")
        dt.date.fromisoformat(record["date"])
    inputs.artifact(status["manuscript"])
    return observations


def offline_environment(temp, toolchain=None):
    """Deny Git transports and cache downloaders; never invoke an elan shim."""
    home = temp / "home"
    home.mkdir()
    blockers = temp / "blocked"
    blockers.mkdir()
    for name in ("curl", "wget", "elan"):
        path = blockers / name
        path.write_text("#!/bin/sh\necho 'proof verification forbids downloads' >&2\nexit 97\n")
        path.chmod(0o755)
    env = {"PATH": str(blockers) + os.pathsep + os.environ.get("PATH", os.defpath),
           "HOME": str(home), "TMPDIR": str(temp), "LANG": "C.UTF-8",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
           "GIT_ALLOW_PROTOCOL": "", "GIT_TERMINAL_PROMPT": "0",
           "GIT_CONFIG_NOSYSTEM": "1", "GIT_OPTIONAL_LOCKS": "0", "GIT_CONFIG_GLOBAL": os.devnull,
           "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9",
           "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9",
           "ALL_PROXY": "http://127.0.0.1:9", "NO_PROXY": ""}
    if toolchain:
        env["ELAN_TOOLCHAIN"] = toolchain
    return env


def truncated(data):
    return data[:OUTPUT_LIMIT].decode("utf-8", errors="replace")


def run_observed(argv, cwd, env, timeout, observations, key):
    started = time.monotonic()
    with subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          start_new_session=True) as process:
        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
        record = {"argv": argv, "returncode": process.returncode, "timeout": timed_out,
                  "timeout_seconds": timeout, "elapsed_seconds": time.monotonic() - started,
                  "stdout": truncated(stdout), "stderr": truncated(stderr),
                  "stdout_sha256": hashlib.sha256(stdout).hexdigest(),
                  "stdout_truncated": len(stdout) > OUTPUT_LIMIT,
                  "stderr_truncated": len(stderr) > OUTPUT_LIMIT}
        # P3 output hashes bind raw bytes, including non-UTF-8. P4 keeps its parsed report.
        if key == "script":
            record["stdout_hex"] = stdout.hex()
        observations[key] = record
        if key == "surface_build" and process.returncode != 0:
            record["stdout_tail"] = stdout[-OUTPUT_LIMIT:].decode("utf-8", errors="replace")
            record["stderr_tail"] = stderr[-OUTPUT_LIMIT:].decode("utf-8", errors="replace")
        if timed_out:
            raise Invalid("execution_timeout", key)
        return process.returncode, stdout


def installed_lake(pin):
    """Resolve a pinned installed toolchain directly, never invoke a downloading shim."""
    encoded = pin.replace("/", "--").replace(":", "---")
    elan = Path(os.environ.get("ELAN_HOME", str(Path.home() / ".elan")))
    candidates = [elan / "toolchains" / encoded / "bin/lake"]
    on_path = shutil.which("lake")
    if on_path:
        resolved = Path(on_path).resolve()
        if resolved.parent.parent.name == encoded:
            candidates.append(resolved)
    for binary in candidates:
        if binary.is_file() and os.access(binary, os.X_OK):
            return binary.resolve()
    raise Invalid("cannot_verify", f"toolchain_not_installed: {pin}; no download attempted")


def dependency_paths(dependencies, packages, verified=None):
    root = packages.resolve()
    paths = [(packages / dependency["name"]).resolve() for dependency in dependencies]
    for path in paths:
        if (path == root or not path.is_relative_to(root)
                or verified is not None and path not in verified):
            raise Invalid("dependency_path_escapes", str(path))
    if verified is not None:
        names = {dependency["name"] for dependency in dependencies}
        for entry in sorted(packages.iterdir()):
            if entry.name not in names or not entry.is_dir() or entry.resolve() not in verified:
                raise Invalid("unverified_package_directory", str(entry))
    return paths


def dependency_revisions(dependencies, packages, env, timeout, observations, problems=None):
    errors = [] if problems is None else problems
    records = []
    observations["dependency_checks"] = records
    verified = set()
    for dependency in dependencies:
        paths = collect(errors, dependency_paths, [dependency], packages)
        if not paths:
            continue
        package = paths[0]
        observed = {}
        records.append({**dependency, "directory": str(package), "observations": observed})
        start = len(errors)
        if not package.is_dir():
            errors.append(Invalid("dependency_missing", dependency["name"]))
            continue
        # Require the package itself to be the checkout root, not a parent repo.
        if not (package / ".git").exists():
            errors.append(Invalid("dependency_not_git", dependency["name"]))
            continue
        git_env = {**env, "GIT_CEILING_DIRECTORIES": str(package.parent)}
        checks = [
            ("root", ["git", "rev-parse", "--show-toplevel"], "dependency_not_git",
             lambda output: Path(os.fsdecode(output).strip()).resolve() == package),
            ("head", ["git", "rev-parse", "HEAD"], "dependency_revision_mismatch",
             lambda output: output.decode("utf-8", errors="replace").strip().lower() == dependency["rev"].lower()),
            ("index_flags", ["git", "ls-files", "-v", "-z"], "dependency_index_flags",
             lambda output: not any(entry[:1].islower() or entry[:1] == b"S" for entry in output.split(b"\0") if entry)),
            ("status", ["git", "--no-optional-locks", "status", "--porcelain"], "dependency_modified",
             lambda output: not output.strip()),
        ]
        for key, argv, rule, accepts in checks:
            result = collect(errors, run_observed, argv, package, git_env, timeout, observed, key)
            if result is not None and (result[0] or not accepts(result[1])):
                errors.append(Invalid(rule, dependency["name"]))
        if len(errors) == start:
            verified.add(package)
    if packages.is_dir():
        names = {dependency["name"] for dependency in dependencies}
        for entry in sorted(packages.iterdir()):
            if entry.name not in names or not entry.is_dir():
                errors.append(Invalid("unverified_package_directory", str(entry)))
    if problems is None and errors:
        raise Problems(errors)
    return verified


def preflight_inputs(inputs, cid, timeout=3600, packages_dir=None):
    """Inspect a claim without a review, build, exporter, or checkout write."""
    problems, observations = [], {}
    collect(problems, inputs.file, "contracts/claims.yaml")
    status = collect(problems, load_status, inputs, cid)
    raw = status
    if raw is None:
        path = collect(problems, inputs.file, f"reports/proofs/{cid}/status.json")
        if path is not None:
            raw = collect(problems, read_json, path)
    if not isinstance(raw, dict):
        return status, observations, problems
    if status is not None:
        collect(problems, inputs.artifact, status["manuscript"])
    evidence = raw.get("evidence")
    if raw.get("level") != "P4" or not isinstance(evidence, dict) or not isinstance(evidence.get("project_dir"), str):
        return status, observations, problems
    project = collect(problems, safe_path, inputs.repo, evidence["project_dir"])
    if project is None:
        return status, observations, problems
    # Inspect every independently addressable input, even when status is invalid.
    collect(problems, p4_inputs, inputs, raw)
    for name in CONFIG_FILES:
        collect(problems, inputs.file, (Path(evidence["project_dir"]) / name).as_posix())
    toolchain_path = project / "lean-toolchain"
    if toolchain_path.is_file() and not toolchain_path.is_symlink():
        pin = collect(problems, toolchain_path.read_text, encoding="utf-8")
        if pin is not None:
            pin = pin.strip()
            observations["toolchain"] = pin
            if not re.fullmatch(RELEASED_TOOLCHAIN, pin):
                problems.append(Invalid("toolchain_not_released", "expected origin/project:vMAJOR.MINOR.PATCH (optionally -rcN)"))
    dependencies = collect(problems, manifest_dependencies, inputs, evidence["project_dir"], problems)
    dependencies = dependencies or []
    observations["dependencies"] = dependencies
    if (Path(evidence["project_dir"]) / "lakefile.toml").as_posix() in inputs.hashes:
        collect(problems, validate_lakefile, project / "lakefile.toml", dependencies, problems)
    observations["packages_dir"] = None
    if dependencies:
        packages = (Path(packages_dir) if packages_dir is not None else project / ".lake/packages").resolve()
        observations["packages_dir"] = str(packages)
        unreachable = shutil.which("bwrap") and any(packages.is_relative_to(path) for path in
                                                    ("/home", "/root", "/run", "/tmp", "/var"))
        if unreachable:
            problems.append(Invalid("packages_unreachable_in_sandbox", str(packages)))
        if not packages.is_dir():
            problems.append(Invalid("dependency_missing", str(packages)))
        if not unreachable:
            with tempfile.TemporaryDirectory(prefix="proof-preflight-") as temporary:
                env = offline_environment(Path(temporary))
                collect(problems, dependency_revisions, dependencies, packages, env, timeout, observations, problems)
    # The same missing file can be encountered by inventory and config inspection.
    unique = {(problem.rule, str(problem)): problem for problem in problems}
    return status, observations, list(unique.values())


def preflight(repo, claim, timeout=3600, packages_dir=None):
    _, observed, problems = preflight_inputs(Inputs(repo), claim["claim_id"], timeout, packages_dir)
    return {"claim_id": claim["claim_id"], "ok": not problems, "observations": observed,
            "failures": [failure(claim["claim_id"], problem.rule, problem) for problem in problems]}


def comparator_config(evidence):
    return {"challenge_module": evidence["challenge_module"],
            "solution_module": evidence["solution_module"],
            "theorem_names": evidence["theorem_names"],
            "permitted_axioms": STANDARD_AXIOMS}


def comparator_verdict(report, returncode, config):
    """Read the toolchain's structured judgement; never interpret Lean source or logs."""
    def unreadable(detail):
        raise Invalid("comparator_report_unreadable", detail)
    def step(value):
        if not isinstance(value, dict) or set(value) != {"judgement", "output"}:
            unreadable("invalid step report")
        if not isinstance(value["judgement"], str) or value["judgement"] not in {"success", "failure", "skipped"}:
            unreadable("invalid step judgement")
        output = value["output"]
        if not isinstance(output, dict):
            unreadable("invalid step output")
        if set(output) == {"str"}:
            fields = output["str"]
            keys = {"string"}
        elif set(output) == {"proc"}:
            fields = output["proc"]
            keys = {"stdout", "stderr"}
        else:
            unreadable("invalid output variant")
        if not isinstance(fields, dict) or set(fields) != keys or not all(isinstance(x, str) for x in fields.values()):
            unreadable("invalid output fields")
    if not isinstance(report, dict) or set(report) != {"version", "sandboxed", "judgement", "report"}:
        unreadable("expected a comparator report object")
    if (not isinstance(report["version"], str) or not report["version"]
            or type(report["sandboxed"]) is not bool
            or not isinstance(report["judgement"], str) or report["judgement"] not in {"accepted", "failure"}):
        unreadable("invalid report header")
    body = report["report"]
    if not isinstance(body, dict) or set(body) != set(STEPS) | {"kernel_reports", "config"}:
        unreadable("missing or unexpected report steps")
    for key in STEPS:
        step(body[key])
    kernels = body["kernel_reports"]
    if not isinstance(kernels, dict) or not all(isinstance(k, str) and k for k in kernels):
        unreadable("invalid kernel reports")
    for value in kernels.values():
        step(value)
    actual = body["config"]
    if not isinstance(actual, dict) or not set(config).issubset(actual):
        unreadable("invalid reported configuration")
    if (any(actual[k] != value for k, value in config.items())
            or actual.get("definition_names") not in (None, [])
            or actual.get("external_kernels") not in (None, {})
            or actual.get("enable_nanoda") not in (None, False)
            or set(actual) - set(config) - {"definition_names", "external_kernels", "enable_nanoda"}):
        raise Invalid("comparator_config_mismatch", "report does not match the kernel-written configuration")
    if report["judgement"] != "accepted":
        for key, value in [(key, body[key]) for key in STEPS] + list(kernels.items()):
            if value["judgement"] == "failure":
                # Preserve the comparator's own theorem names and explanation.
                raise Invalid("comparator_rejected:" + key, json.dumps({
                    "step": key, "judgement": value["judgement"],
                    "output": {kind: {field: truncated(text.encode("utf-8"))
                                       for field, text in fields.items()}
                               for kind, fields in value["output"].items()}}, ensure_ascii=True))
        raise Invalid("comparator_rejected", report["judgement"])
    if returncode != 0:
        raise Invalid("comparator_exit_nonzero", str(returncode))
    for key in STEPS:
        # Export-supplied challenge steps are deliberately never run by Lake.
        expected = "skipped" if key in {"build_challenge", "export_challenge"} else "success"
        if body[key]["judgement"] != expected:
            raise Invalid("comparator_step_failed", key + ": " + body[key]["judgement"])
    if "Lean default" not in kernels:
        raise Invalid("comparator_default_kernel_missing", "Lean default is required")
    for key, value in kernels.items():
        if value["judgement"] != "success":
            raise Invalid("comparator_kernel_failed", key + ": " + value["judgement"])


def trim_report(report):
    """Bound only process/string outputs, keeping every verdict and config intact."""
    report = strict_json(json.dumps(report))
    trimmed = []
    body = report["report"]
    for name, entry in [(key, body[key]) for key in STEPS] + list(body["kernel_reports"].items()):
        for fields in entry["output"].values():
            for key, value in fields.items():
                raw = value.encode("utf-8")
                if len(raw) > OUTPUT_LIMIT:
                    fields[key] = truncated(raw)
                    trimmed.append(name + "." + key)
    return report, trimmed


def copy_tree(inputs, project_dir, paths, destination, packages):
    destination.mkdir()
    project = Path(project_dir)
    for relative in sorted(paths):
        target = destination / Path(relative).relative_to(project)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(inputs.repo / relative, target)
        if sha(target) != inputs.hashes[relative]:
            raise Invalid("stale_verification", "input changed while copying: " + relative)
    if packages is not None:
        (destination / ".lake").mkdir()
        (destination / ".lake/packages").symlink_to(packages, target_is_directory=True)


def surface_hashes(tree):
    """Inventory files, directories and links without traversing build output."""
    overrides = tree / ".lake/package-overrides.json"
    if overrides.exists() or overrides.is_symlink():
        raise Invalid("package_overrides_present", str(overrides))
    hashes = {}
    for directory, dirs, files in os.walk(tree, followlinks=False):
        parent = Path(directory)
        for name in list(dirs):
            path = parent / name
            if path.is_symlink():
                files.append(name)
                dirs.remove(name)
            else:
                hashes[path.relative_to(tree).as_posix()] = "directory"
                if path == tree / ".lake/build":
                    dirs.remove(name)
        for name in files:
            path = parent / name
            relative = path.relative_to(tree).as_posix()
            hashes[relative] = ("symlink:" + os.readlink(path) if path.is_symlink()
                                else sha(path) if path.is_file() else "not_regular_file")
    return hashes


def unchanged_surface(tree, expected, integrity=None, point=None):
    actual = surface_hashes(tree)
    # Only new Lake outputs are exempt; copied entries must remain identical.
    def allowed(path, value):
        if value == "directory":
            return (path in {".lake", ".lake/build", ".lake/config"}
                    or re.fullmatch(r"\.lake/config/(?:0|[1-9][0-9]*)", path) is not None)
        return (re.fullmatch(r"\.lake/config/(?:0|[1-9][0-9]*)/lakefile\.olean(?:\.trace|\.lock)?", path) is not None
                and re.fullmatch(r"[0-9a-f]{64}", value) is not None)
    changed = sorted({path for path in expected if actual.get(path) != expected[path]}
                     | {path for path in actual.keys() - expected.keys() if not allowed(path, actual[path])})
    if integrity is not None:
        compared = {path: actual.get(path) for path in sorted(expected)}
        cache_paths = sorted(path for path in actual.keys() - expected.keys() if allowed(path, actual[path]))
        integrity["comparisons"].append({
            "point": point, "file_count": sum(re.fullmatch(r"[0-9a-f]{64}", value) is not None
                                               for value in expected.values()),
            "inventory_sha256": digest(compared), "actual_inventory_sha256": digest(actual),
            "cache_paths": cache_paths, "matched": not changed})
        integrity["cache_paths"] = sorted(set(integrity["cache_paths"]) | set(cache_paths))
    if changed:
        raise Invalid("surface_changed_during_build", ", ".join(changed))


def missing_surface_imports(binary, inputs, sources, surface, closure, env, timeout, observations):
    """Ask Lean's header reader for source dependencies; never elaborate a file."""
    project = safe_path(inputs.repo, observations["project_dir"])
    lean = binary.with_name("lean")
    checks = observations.setdefault("closure_import_checks", {})
    missing = set()
    if not lean.is_file():
        return missing
    # Lake knows dependency source-directory overrides. Use its resolved search
    # path instead of guessing those from dependency configuration text.
    _, workspace = run_observed([str(binary), "env"], closure, env, timeout,
                                observations, "closure_environment")
    search = [str(project)]
    for line in workspace.decode("utf-8", errors="replace").splitlines():
        key, sep, value = line.partition("=")
        if sep and key == "LEAN_SRC_PATH":
            search.extend(str((closure / path).resolve()) for path in value.split(os.pathsep) if path)
    source_env = {**env, "LEAN_SRC_PATH": os.pathsep.join(search)}
    for source in sorted(surface & sources):
        result = run_observed([str(lean), "--src-deps", str(inputs.repo / source)],
                              project, source_env, timeout, checks, source)
        # Even a failed header check can have resolved earlier imports.
        for line in os.fsdecode(result[1]).splitlines():
            path = Path(line.strip())
            if not path.is_absolute():
                path = project / path
            resolved = path.resolve()
            if resolved.is_relative_to(project) and resolved.is_file():
                relative = resolved.relative_to(inputs.repo).as_posix()
                if relative in sources - surface:
                    missing.add(resolved.relative_to(project).with_suffix("").as_posix().replace("/", "."))
    return missing


def build_output_tail(observed, replacements):
    text = observed["stdout_tail"] + "\n" + observed["stderr_tail"]
    aliases = {}
    for path, label in replacements:
        for alias in {str(path), str(Path(path).resolve())}:
            aliases[alias] = label
            if alias.startswith("/private/"):
                aliases[alias.removeprefix("/private")] = label
    for path in sorted(aliases, key=len, reverse=True):
        text = text.replace(path, aliases[path])
    # Redact any remaining absolute path, including paths embedded in search lists.
    text = re.sub(r"(?<![A-Za-z0-9_>])/(?:[^\s\"'<>:]+)", "<path>", text)
    return text.encode("utf-8")[-OUTPUT_LIMIT:].decode("utf-8", errors="ignore")


def execute(inputs, status, observations, timeout, paranoid=True, packages_dir=None):
    evidence = status["evidence"]
    with tempfile.TemporaryDirectory(prefix="proof-ladder-") as temporary:
        temp = Path(temporary)
        if status["level"] == "P4":
            pin = observations["toolchain"]
            binary = installed_lake(pin)
            env = offline_environment(temp, pin)
            env["PATH"] = str(binary.parent) + os.pathsep + env["PATH"]
            observations["lake_sha256"] = sha(binary)
            rc, version = run_observed([str(binary), "--version"], temp, env, timeout, observations, "lake_version")
            if rc:
                raise Invalid("cannot_verify", "toolchain_version_unavailable")
            observations["lake_version_output"] = truncated(version)
            rc, help_text = run_observed([str(binary), "comparator", "--help"], temp, env, timeout, observations, "comparator_help")
            if rc or b"--json" not in help_text or b"--paranoid" not in help_text:
                raise Invalid("cannot_verify", "toolchain_has_no_comparator")
            if b"--challenge-from-export" not in help_text:
                raise Invalid("cannot_verify", "toolchain_has_no_challenge_from_export")
            exporter = binary.with_name("leanexport")
            if not exporter.is_file() or not os.access(exporter, os.X_OK):
                raise Invalid("cannot_verify", "toolchain_has_no_leanexport")
            observations["leanexport_sha256"] = sha(exporter)
            sandboxed = bool(shutil.which("bwrap", path=env["PATH"]))
            dependencies = observations["dependencies"]
            project = safe_path(inputs.repo, evidence["project_dir"])
            observations["project_dir"] = evidence["project_dir"]
            packages = None
            verified_packages = set()
            if dependencies:
                packages = (Path(packages_dir) if packages_dir is not None else project / ".lake/packages").resolve()
                if not packages.is_dir():
                    raise Invalid("dependency_missing", str(packages))
                if sandboxed and any(packages.is_relative_to(path) for path in
                                     ("/home", "/root", "/run", "/tmp", "/var")):
                    raise Invalid("packages_unreachable_in_sandbox", str(packages))
                verified_packages = {Path(record["directory"]) for record in observations["dependency_checks"]}
                dependency_paths(dependencies, packages, verified_packages)
            configs, sources, surface, _ = p4_inputs(inputs, status)
            closure = temp / "surface"
            copy_tree(inputs, evidence["project_dir"], configs | surface, closure, packages)
            before_build = surface_hashes(closure)
            integrity = {"baseline": {"inventory": dict(sorted(before_build.items())),
                                       "inventory_sha256": digest(before_build),
                                       "file_count": sum(re.fullmatch(r"[0-9a-f]{64}", value) is not None
                                                         for value in before_build.values())},
                         "comparisons": [], "cache_paths": []}
            observations["surface_integrity"] = integrity
            if dependencies:
                dependency_paths(dependencies, closure / ".lake/packages", verified_packages)
            rc, _ = run_observed([str(binary), "build", evidence["challenge_module"]], closure,
                                 env, timeout, observations, "surface_build")
            unchanged_surface(closure, before_build, integrity, "after_build")
            if dependencies:
                dependency_paths(dependencies, closure / ".lake/packages", verified_packages)
            if rc:
                tail = build_output_tail(observations["surface_build"], [
                    (temp, "<temporary>"), (inputs.repo, "<repo>"),
                    (binary.parent.parent, "<toolchain>"), (Path.home(), "<home>")])
                observations["challenge_build_failure_tail"] = tail
                observations["surface_build"].pop("stdout_tail")
                observations["surface_build"].pop("stderr_tail")
                missing = missing_surface_imports(binary, inputs, sources, surface, closure, env, timeout, observations)
                unchanged_surface(closure, before_build, integrity, "after_failed_build_diagnostics")
                if missing:
                    raise Invalid("statement_surface_incomplete", "project imports outside statement surface: " + ", ".join(sorted(missing)))
                raise Invalid("challenge_build_failed", tail)
            # Match safeResolveWorkspace + withSafeExport in Lake/CLI/Check.lean:
            # obtain Lake's search paths, then invoke this toolchain's exporter
            # directly with the complete comparator target list.
            rc, workspace = run_observed([str(binary), "env"], closure, env, timeout,
                                         observations, "surface_environment")
            paths = {}
            for line in workspace.decode("utf-8").splitlines():
                key, sep, value = line.partition("=")
                if sep and key in {"LEAN_PATH", "PATH"}:
                    paths[key] = value
            if rc or not paths.get("LEAN_PATH") or not paths.get("PATH"):
                raise Invalid("challenge_export_failed", "lake env did not report search paths")
            unchanged_surface(closure, before_build, integrity, "after_environment")
            if dependencies:
                dependency_paths(dependencies, closure / ".lake/packages", verified_packages)
            export_env = {**env, **paths, "LEAN_ABORT_ON_PANIC": "1"}
            targets = EXPORT_BUILTINS + evidence["theorem_names"] + STANDARD_AXIOMS + EXPORT_PRIMITIVES
            rc, exported = run_observed([str(exporter), evidence["challenge_module"], "--", *targets],
                                        closure, export_env, timeout, observations, "surface_export")
            unchanged_surface(closure, before_build, integrity, "after_export")
            if dependencies:
                dependency_paths(dependencies, closure / ".lake/packages", verified_packages)
            if rc or not exported.strip():
                raise Invalid("challenge_export_failed", "surface-only leanexport failed or produced no export")
            export_path = temp / "challenge.ndjson"
            export_path.write_bytes(exported)
            observations["challenge_export"] = {"origin": "surface_only_export", "sha256": sha(export_path)}
            work = temp / "comparison"
            copy_tree(inputs, evidence["project_dir"], configs | sources, work, packages)
            if dependencies:
                dependency_paths(dependencies, work / ".lake/packages", verified_packages)
            config = comparator_config(evidence)
            config_path = work / "proof-ladder-comparator.json"
            config_path.write_text(json.dumps(config) + "\n", encoding="utf-8")
            argv = [str(binary), "comparator", "--json", "--config", str(config_path),
                    "--challenge-from-export", str(export_path)]
            if paranoid:
                argv.append("--paranoid")
            if not sandboxed:
                argv.append("--inadvisably-no-sandbox")
            rc, output = run_observed(argv, work, env, timeout, observations, "comparator")
            if sha(export_path) != observations["challenge_export"]["sha256"]:
                raise Invalid("challenge_export_changed", "export changed during comparison")
            try:
                report = strict_json(output.decode("utf-8"))
            except (ValueError, UnicodeError) as exc:
                raise Invalid("comparator_report_unreadable", str(exc)) from exc
            # Retain even a validly structured rejecting report. Malformed reports
            # keep the bounded raw stdout/stderr and their hashes instead.
            observations["comparator_report"] = report
            try:
                comparator_verdict(report, rc, config)
            finally:
                try:
                    saved, trimmed = trim_report(report)
                    observations["comparator_report"] = saved
                    observations["comparator_report_sha256"] = digest(saved)
                    observations["report_outputs_truncated"] = trimmed
                    observations["kernels"] = {k: v["judgement"] for k, v in saved["report"]["kernel_reports"].items()}
                    observations["isolation"] = "comparator_sandbox" if saved["sandboxed"] is True else "none"
                except (KeyError, TypeError, AttributeError):
                    observations.pop("comparator_report", None)
        elif status["level"] == "P3":
            work = temp / "repo"
            work.mkdir()
            for relative in inputs.hashes:
                target = work / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(inputs.repo / relative, target)
                if sha(target) != inputs.hashes[relative]:
                    raise Invalid("stale_verification", "input changed while copying: " + relative)
            env = offline_environment(temp)
            rc, output = run_observed([sys.executable, "-B", str(work / evidence["script"]["path"])],
                                     work, env, timeout, observations, "script")
            if rc:
                raise Invalid("execution_failed", "script")
            observations["output_sha256"] = hashlib.sha256(output).hexdigest()
            if observations["output_sha256"] != evidence["output_sha256"]:
                raise Invalid("output_hash_mismatch", observations["output_sha256"])
            for relative, file_digest in inputs.hashes.items():
                path = work / relative
                if not path.is_file() or path.is_symlink() or sha(path) != file_digest:
                    raise Invalid("execution_changed_input", relative)


def kernel_hashes():
    paths = ["scripts/proof_ladder.py", "scripts/falsify_claims.py",
             "contracts/schemas/proof_status_v1.json", "contracts/schemas/proof_review_v1.json"]
    return {p: sha(KERNEL / p) for p in paths}


def failure(cid, rule, detail):
    return {"claim_id": cid, "rule": rule, "detail": str(detail)}


def inspect_claim(repo, claim, refresh=False, timeout=3600, paranoid=True,
                  packages_dir=None, allow_advisory=False):
    cid = claim["claim_id"]
    inputs = Inputs(repo)
    observations, errors, status = {}, [], None
    started = time.monotonic()
    try:
        if refresh:
            status, observations, problems = preflight_inputs(inputs, cid, timeout, packages_dir)
            errors.extend(failure(cid, problem.rule, problem) for problem in problems)
        else:
            inputs.file("contracts/claims.yaml")
            status = load_status(inputs, cid)
        if not errors:
            observations.update(certificate(inputs, claim, status))
            if refresh:
                execute(inputs, status, observations, timeout, paranoid, packages_dir)
    except Problems as exc:
        errors.extend(failure(cid, problem.rule, problem) for problem in exc.problems)
    except (Invalid, OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(failure(cid, exc.rule if isinstance(exc, Invalid) else "invalid_certificate", exc))
    if refresh:
        try:
            if any(not safe_path(repo, p).is_file() or sha(repo / p) != value for p, value in inputs.hashes.items()):
                raise Invalid("stale_verification", "inputs changed during verification")
            # Also catch a source added or removed during verification.
            if status and status["level"] == "P4" and not errors:
                current = Inputs(repo)
                certificate(current, claim, status)
                if current.hashes != {p: value for p, value in inputs.hashes.items()
                                      if p not in {"contracts/claims.yaml", f"reports/proofs/{cid}/status.json"}}:
                    raise Invalid("stale_verification", "project inventory changed during verification")
        except (Invalid, OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(failure(cid, "stale_verification", exc))
        result = ("cannot_verify" if any(e["rule"] == "cannot_verify" for e in errors)
                  else "fail" if errors else "advisory_pass"
                  if status["level"] == "P4" and observations["isolation"] == "none" else "pass")
        snapshot = {"schema_version": VERSION, "claim_id": cid,
                    "level": status["level"] if status else None,
                    "verified_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "result": result, "file_hashes": dict(sorted(inputs.hashes.items())),
                    "reason_code": (errors[0]["rule"] if errors else "p4_build_not_sandboxed"
                                    if result == "advisory_pass" else "comparator_accepted"
                                    if status["level"] == "P4" else "certificate_verified"),
                    "inventory_sha256": digest(inputs.hashes), "kernel_hashes": kernel_hashes(),
                    "paranoid": paranoid if status and status["level"] == "P4" else False,
                    "timeout_seconds": timeout, "elapsed_seconds": time.monotonic() - started,
                    "output_limit_bytes": OUTPUT_LIMIT,
                    "isolation": observations.get("isolation", "none"),
                    "observations": observations, "failures": errors}
        destination = safe_path(repo, f"reports/proofs/{cid}/verification.json")
        if not destination.parent.is_dir():
            return status, observations, errors or [failure(cid, "missing_status", "status directory missing")]
        destination.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        try:
            snapshot = read_json(safe_path(repo, f"reports/proofs/{cid}/verification.json"))
            if snapshot["schema_version"] != VERSION or snapshot["claim_id"] != cid:
                raise Invalid("verification_failed", "snapshot identity differs")
            if (status is None or snapshot["level"] != status["level"]
                    or snapshot["file_hashes"] != inputs.hashes
                    or snapshot["inventory_sha256"] != digest(inputs.hashes)
                    or snapshot["kernel_hashes"] != kernel_hashes()
                    or timestamp(snapshot["verified_at"]) < timestamp(status["updated_at"])):
                raise Invalid("stale_verification", "snapshot does not cover current inputs/status/kernel")
            if snapshot["result"] not in {"pass", "advisory_pass"} or snapshot["failures"]:
                raise Invalid("verification_failed", snapshot.get("result"))
            observed = snapshot["observations"]
            if status["level"] == "P4":
                report = observed["comparator_report"]
                if digest(report) != observed["comparator_report_sha256"]:
                    raise Invalid("verification_failed", "comparator report hash differs")
                comparator_verdict(report, observed["comparator"]["returncode"], comparator_config(status["evidence"]))
                isolation = "comparator_sandbox" if report["sandboxed"] else "none"
                if snapshot["isolation"] != isolation or observed["surface_build"]["returncode"] != 0:
                    raise Invalid("verification_failed", "inconsistent isolation/surface build")
                export = observed["challenge_export"]
                if (export["origin"] != "surface_only_export"
                        or not re.fullmatch(r"[0-9a-f]{64}", export["sha256"])
                        or export["sha256"] != observed["surface_export"]["stdout_sha256"]
                        or observed["surface_export"]["returncode"] != 0
                        or observed["surface_environment"]["returncode"] != 0):
                    raise Invalid("verification_failed", "inconsistent surface-only challenge export")
                if snapshot["result"] != ("pass" if isolation == "comparator_sandbox" else "advisory_pass"):
                    raise Invalid("verification_failed", "inconsistent overall result")
                observations["advisory"] = isolation == "none"
                if isolation == "none" and not allow_advisory:
                    raise Invalid("p4_build_not_sandboxed", "comparator build had no sandbox")
                if claim.get("headline", False) and snapshot["paranoid"] is not True:
                    raise Invalid("headline_requires_paranoid", "headline P4 needs --paranoid")
            if status["level"] == "P3":
                actual = hashlib.sha256(bytes.fromhex(observed["script"]["stdout_hex"])).hexdigest()
                if observed["script"]["returncode"] != 0 or actual != observed["output_sha256"] or actual != status["evidence"]["output_sha256"]:
                    raise Invalid("output_hash_mismatch", "script snapshot differs from recorded output")
        except (Invalid, OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(failure(cid, exc.rule if isinstance(exc, Invalid) else "missing_or_invalid_verification", exc))
    return status, observations, errors


def policy(claim, status):
    if not status or claim["type"] != "theoretical":
        return []
    cid, level = claim["claim_id"], status["level"]
    if claim.get("headline", False):
        if level not in {"P4", "P3"}:
            return [failure(cid, "headline_requires_P4_or_P3_exception", level)]
        if level == "P3" and not status.get("p3_exception", {}).get("reason", "").strip():
            return [failure(cid, "headline_P3_exception_required", "why P4 is infeasible must be recorded")]
    elif level == "P1":
        return [failure(cid, "supporting_requires_P2", level)]
    return []


def check(repo, allow_advisory=False):
    repo = Path(repo).resolve()
    claims = ledger(repo)
    theory = {c["claim_id"]: c for c in claims if c["type"] == "theoretical"}
    statuses = sorted((repo / "reports/proofs").glob("*/status.json"))
    ids = set(theory) | {p.parent.name for p in statuses}
    by_id = {c["claim_id"]: c for c in claims}
    failures = []
    rows = []
    for cid in sorted(ids):
        claim = by_id.get(cid)
        if claim is None:
            failures.append(failure(cid, "claim_not_in_ledger", cid))
            continue
        status, observed, errors = inspect_claim(repo, claim, allow_advisory=allow_advisory)
        failures.extend(errors + policy(claim, status))
        rows.append({"claim_id": cid, "level": status["level"] if status else "missing",
                     "ok": not errors and not policy(claim, status), "advisory": observed.get("advisory", False)})
    return {"ok": not failures, "result": "failed" if failures else "verified" if theory else "no_theoretical_claims",
            "claims": rows, "failures": failures}


def table(repo, allow_advisory=False):
    repo = Path(repo).resolve()
    report = check(repo, allow_advisory=allow_advisory)
    rows = ["| Claim | Level | Outcome (reason) | Review verdict | Review notes | What was verified | What remains unverified | Added hypotheses |",
            "|---|---|---|---|---|---|---|---|"]
    descriptions = {"P4": ("Machine-checked by Lean comparator; cross-vendor statement review", "Challenge imports, dependency compiled objects and review faithfulness remain trusted"),
                    "P3": ("Symbolic script rerun and output hash; cross-vendor statement review", "No Lean proof; symbolic assumptions rely on the reviewed script"),
                    "P2": ("Two hash-bound derivations; independence journal; numeric falsification", "No formal or symbolic proof; finite samples do not prove a theorem"),
                    "P1": ("Named, dated owner attestation", "Proof correctness has not been independently verified")}
    for row in report["claims"]:
        cid = row["claim_id"]
        verdict, notes = "Unknown", "Unknown"
        failures = [e for e in report["failures"] if e["claim_id"] == cid]
        outcome = "fail (" + (failures[0]["rule"] if failures else "missing_or_invalid_verification") + ")"
        try:
            status = load_status(Inputs(repo), cid)
            verified, remaining = descriptions[status["level"]]
            if row["advisory"]:
                verified = "machine-checked; build not sandboxed"
            if not row["ok"]:
                verified = "NOT VERIFIED: " + "; ".join(sorted({e["rule"] for e in report["failures"] if e["claim_id"] == cid}))
            review = read_json(safe_path(repo, status["review"]["path"])) if status.get("review") else {}
            if not isinstance(review, dict):
                raise Invalid("review_schema", "review must be an object")
            verdict, notes = review.get("verdict", "None"), review.get("notes") or "None"
            hypotheses = "; ".join(review.get("added_hypotheses", [])) or "None declared"
            snapshot = read_json(safe_path(repo, f"reports/proofs/{cid}/verification.json"))
            if not failures or all(e["rule"] == "p4_build_not_sandboxed" for e in failures):
                outcome = snapshot["result"] + " (" + snapshot["reason_code"] + ")"
            elif snapshot["result"] == "fail" and snapshot.get("failures") and all(e["rule"] == "verification_failed" for e in failures):
                outcome = "fail (" + snapshot["failures"][0]["rule"] + ")"
            if status.get("p3_exception"):
                remaining += "; P3 exception: " + status["p3_exception"]["reason"]
        except (Invalid, OSError, ValueError, KeyError, TypeError):
            verified, remaining, hypotheses = "NOT VERIFIED", "Certificate missing or invalid", "Unknown"
        cells = [cid, row["level"], outcome, verdict, notes, verified, remaining, hypotheses]
        rows.append("| " + " | ".join(str(x).replace("|", "\\|").replace("\n", " ").replace("\r", " ") for x in cells) + " |")
    if report["result"] == "no_theoretical_claims":
        rows.append("\nno_theoretical_claims")
    return "\n".join(rows) + "\n", report["ok"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="Refresh verification.json without editing status.json")
    verify.add_argument("--claim")
    verify.add_argument("--timeout", type=int, default=3600)
    verify.add_argument("--no-paranoid", action="store_true")
    verify.add_argument("--packages-dir", type=Path)
    precheck = commands.add_parser("preflight", help="Read-only input and dependency checks; no review required")
    precheck.add_argument("--claim", required=True)
    precheck.add_argument("--packages-dir", type=Path)
    precheck.add_argument("--timeout", type=int, default=3600)
    for command, help_text in [("check", "Pure offline certificate gate"), ("table", "Print a stable Markdown disclosure")]:
        subparser = commands.add_parser(command, help=help_text)
        subparser.add_argument("--allow-advisory", action="store_true", help="Local inspection only; forbidden in release gates")
    args = parser.parse_args(argv)
    try:
        repo = args.repo_root.resolve()
        if args.command == "check":
            result = check(repo, allow_advisory=args.allow_advisory)
            if args.allow_advisory:
                for row in result["claims"]:
                    if row["advisory"]:
                        print("ADVISORY " + row["claim_id"] + ": machine-checked; build not sandboxed")
        elif args.command == "table":
            rendered, ok = table(repo, allow_advisory=args.allow_advisory)
            print(rendered, end="")
            return 0 if ok else 1
        elif args.command == "preflight":
            if args.timeout <= 0:
                parser.error("--timeout must be positive")
            selected = [claim for claim in ledger(repo) if claim["claim_id"] == args.claim]
            if not selected:
                raise Invalid("claim_not_in_ledger", args.claim)
            result = preflight(repo, selected[0], args.timeout, args.packages_dir)
        else:
            if args.timeout <= 0:
                parser.error("--timeout must be positive")
            claims = ledger(repo)
            selected = [c for c in claims if c["claim_id"] == args.claim] if args.claim else [
                c for c in claims if c["type"] == "theoretical" or (repo / f"reports/proofs/{c['claim_id']}/status.json").is_file()]
            if args.claim and not selected:
                raise Invalid("claim_not_in_ledger", args.claim)
            failures, outcomes = [], []
            for claim in selected:
                _, _, errors = inspect_claim(repo, claim, refresh=True, timeout=args.timeout,
                                             paranoid=not args.no_paranoid, packages_dir=args.packages_dir)
                failures.extend(errors)
                snapshot_path = safe_path(repo, f"reports/proofs/{claim['claim_id']}/verification.json")
                if not snapshot_path.is_file():
                    outcomes.append({"claim_id": claim["claim_id"], "result": "fail",
                                     "reason_code": errors[0]["rule"] if errors else "missing_status",
                                     "sandboxed": False, "failures": errors})
                    continue
                snapshot = read_json(snapshot_path)
                outcomes.append({"claim_id": claim["claim_id"], "result": snapshot["result"],
                                 "reason_code": snapshot["reason_code"], "failures": snapshot["failures"],
                                 "sandboxed": snapshot["isolation"] == "comparator_sandbox"})
            advisory = any(row["result"] == "advisory_pass" for row in outcomes)
            result = {"ok": not failures and not advisory,
                      "result": "failed" if failures else "advisory_pass" if advisory else "pass" if selected else "no_theoretical_claims",
                      "claims": outcomes, "failures": failures}
            if advisory and not failures:
                print(json.dumps(result, indent=2, sort_keys=True))
                return ADVISORY_EXIT
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["ok"] else 1
    except (Invalid, OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"ok": False, "failures": [failure("ledger", exc.rule if isinstance(exc, Invalid) else "invalid_input", exc)]}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
