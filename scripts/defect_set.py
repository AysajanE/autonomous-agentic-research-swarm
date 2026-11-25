#!/usr/bin/env python3
"""Freeze and measure blind defect/control snapshots; no kernel imports."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import string
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "manifest.json"
METRICS = ("caught", "missed", "false_alarm", "not_run", "detector_error", "control_unavailable")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encoded(value) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def read_json(path: Path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def constant(value):
        raise ValueError(f"non-finite JSON: {value}")

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs, parse_constant=constant)


def write_json(path: Path, value) -> None:
    path.write_bytes(encoded(value))


def require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def pointer(value, path: str):
    require(path == "" or path.startswith("/"), "invalid JSON pointer")
    if path:
        for token in path[1:].split("/"):
            require(re.search(r"~(?![01])", token) is None, "invalid JSON pointer escape")
            key = token.replace("~1", "/").replace("~0", "~")
            if isinstance(value, list):
                require(re.fullmatch(r"0|[1-9][0-9]*", key), "invalid JSON array index")
                value = value[int(key)]
            else:
                value = value[key]
    return value


def validate(value, schema: dict, document=None, location="$") -> None:
    """The small structural schema subset used by these four contracts."""
    document = schema if document is None else document
    if "$ref" in schema:
        return validate(value, pointer(document, schema["$ref"][1:]), document, location)
    types = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None),
             "integer": int, "number": (int, float)}
    if "type" in schema:
        kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        require(any(isinstance(value, types[kind]) and not (kind in {"integer", "number"} and isinstance(value, bool))
                    for kind in kinds), f"{location}: expected {kinds}")
    if "const" in schema:
        require(value == schema["const"], f"{location}: wrong constant")
    if "enum" in schema:
        require(value in schema["enum"], f"{location}: invalid enum")
    if isinstance(value, dict):
        require(set(schema.get("required", [])) <= value.keys(), f"{location}: missing required fields")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            require(value.keys() <= props.keys(), f"{location}: unexpected fields")
        require(len(value) >= schema.get("minProperties", 0), f"{location}: too few fields")
        for key, child in value.items():
            rule = props.get(key, schema.get("additionalProperties", {}))
            if isinstance(rule, dict):
                validate(child, rule, document, f"{location}.{key}")
    elif isinstance(value, list):
        require(len(value) >= schema.get("minItems", 0), f"{location}: too few items")
        if schema.get("uniqueItems"):
            require(len({encoded(item) for item in value}) == len(value), f"{location}: duplicate items")
        for child in value:
            validate(child, schema.get("items", {}), document, location + "[]")
    elif isinstance(value, str):
        require(len(value.strip()) >= schema.get("minLength", 0), f"{location}: empty string")
        if "pattern" in schema:
            require(re.fullmatch(schema["pattern"], value) is not None, f"{location}: pattern mismatch")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        require(math.isfinite(value) and value >= schema.get("minimum", -math.inf), f"{location}: below minimum")
        require(value <= schema.get("maximum", math.inf), f"{location}: above maximum")


def schema_check(value, name: str) -> None:
    validate(value, read_json(ROOT / f"contracts/schemas/defect_{name}_v1.json"))


def inventory(root: Path) -> dict:
    require(root.is_dir(), "set directory missing")
    found, directories = {}, []
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), f"symlinks forbidden: {path}")
        require(path.is_file() or path.is_dir(), f"special file forbidden: {path}")
        if path.is_file() and path != root / MANIFEST:
            found[path.relative_to(root).as_posix()] = digest(path.read_bytes())
        elif path.is_dir():
            directories.append(path.relative_to(root).as_posix())
    return {"files": found, "directories": directories}


def anchored(pattern: str) -> None:
    require(pattern.startswith("^") and pattern.endswith("$"), "regex matcher must be anchored at both ends")
    re.compile(pattern)


def registry(path: Path) -> dict:
    require(not path.is_symlink(), "registry symlink forbidden")
    value = read_json(path)
    schema_check(value, "detectors")
    result = {}
    for entry in value["detectors"]:
        require(entry["id"] not in result, "duplicate detector id")
        exits = entry["exit_status"]
        require(not set(exits["clear"]) & set(exits["findings"]), "exit statuses overlap")
        require(exits["clear"] or exits["findings"], "no accepted exit status")
        for arg in entry["argv"]:
            for _, field, spec, conversion in string.Formatter().parse(arg):
                if field is not None:
                    require(field in {"snapshot", "output", "kernel", "python"} and not spec and not conversion,
                            "unknown or formatted argv placeholder")
        reader = entry["read"]
        require(reader["source"] != "file" or "path" in reader, "file reader needs path")
        require(reader["source"] == "file" or "path" not in reader, "stdout reader cannot have path")
        if reader["source"] == "file":
            rel = Path(reader["path"])
            require(not rel.is_absolute() and ".." not in rel.parts, "result file must stay inside output directory")
        if reader["format"] == "json":
            require("pointer" in reader, "JSON reader needs pointer")
            require(reader["pointer"] == "" or reader["pointer"].startswith("/"), "invalid JSON pointer")
        else:
            require("pointer" not in reader and "reason_key" not in reader, "line reader cannot have JSON fields")
        result[entry["id"]] = entry
    return result


def cases(root: Path, detectors: dict) -> list[tuple[dict, Path]]:
    rows = []
    case_root = root / "cases"
    require(case_root.is_dir(), "cases directory missing")
    for directory in sorted(case_root.iterdir()):
        require(directory.is_dir(), "cases must contain only case directories")
        case = read_json(directory / "case.json")
        schema_check(case, "case")
        require(case["id"] == directory.name, "case id differs from directory")
        require((directory / "defect").is_dir(), "defect snapshot missing")
        impossible = case.get("control_impossible", False)
        require(bool(case.get("control_impossible_reason", "").strip()) == impossible,
                "control impossibility needs a reason, and only when impossible")
        require((directory / "control").is_dir() != impossible, "control snapshot missing or contradicts impossibility")
        seen = set()
        for expectation in case["expected"]:
            name = expectation["detector_id"]
            require(name in detectors, f"unknown detector: {name}")
            require(name not in seen, "one matcher per detector per case")
            seen.add(name)
            matcher = expectation["matcher"]
            require(len(matcher) == 1, "matcher needs exactly one of reason_code or regex")
            if "regex" in matcher:
                anchored(matcher["regex"])
        rows.append((case, directory))
    require(rows, "empty defect set")
    return rows


def validate_bar(bar: dict, rows: list[tuple[dict, Path]]) -> None:
    schema_check(bar, "bar")
    actual = {}
    for case, _ in rows:
        name = case["defect_class"]
        actual[name] = actual.get(name, 0) + 1
    wanted = {}
    for rule in bar["classes"]:
        require(rule["defect_class"] not in wanted, "duplicate bar class")
        require(rule["minimum_caught"] <= rule["cases"], "bar minimum exceeds cases")
        require(rule["maximum_false_alarms"] <= rule["cases"], "bar false alarm limit exceeds cases")
        wanted[rule["defect_class"]] = rule["cases"]
    require(actual == wanted, "bar classes/case denominators differ from set")


def freeze(root: Path, detector_path: Path) -> None:
    require(not (root / MANIFEST).exists(), "frozen set cannot be modified in place; create a new set")
    contents = inventory(root)
    detectors = registry(detector_path)
    validate_bar(read_json(root / "bar.json"), cases(root, detectors))
    try:
        registry_path = detector_path.relative_to(root).as_posix()
        registry_base = "set"
    except ValueError:
        if detector_path.is_relative_to(ROOT):
            registry_path = detector_path.relative_to(ROOT).as_posix()
            registry_base = "kernel"
        else:
            registry_path, registry_base = str(detector_path), "absolute"
    manifest = {"schema_version": "defect_manifest.v1", **contents,
                "detector_registry": {"base": registry_base, "path": registry_path,
                                      "sha256": digest(detector_path.read_bytes())}}
    with (root / MANIFEST).open("xb") as stream:
        stream.write(encoded(manifest))


def verify_set(root: Path) -> tuple[dict, dict, list]:
    require(not (root / MANIFEST).is_symlink(), "manifest symlink forbidden")
    manifest = read_json(root / MANIFEST)
    require(manifest.get("schema_version") == "defect_manifest.v1", "invalid set manifest")
    require(inventory(root) == {key: manifest[key] for key in ("files", "directories")},
            "frozen set files/directories do not match manifest")
    pin = manifest["detector_registry"]
    path = Path(pin["path"])
    base = pin["base"]
    require(base in {"set", "kernel", "absolute"}, "invalid registry base")
    require(path.is_absolute() == (base == "absolute") and ".." not in path.parts, "invalid registry path")
    path = path if base == "absolute" else (ROOT if base == "kernel" else root) / path
    require(digest(path.read_bytes()) == pin["sha256"], "detector registry hash differs from manifest")
    detectors = registry(path)
    rows = cases(root, detectors)
    validate_bar(read_json(root / "bar.json"), rows)
    return manifest, detectors, rows


def in_git(path: Path) -> bool:
    return any((parent / ".git").exists() for parent in (path, *path.parents))


def writable_output(path: Path) -> None:
    require(not any((parent / MANIFEST).is_file() for parent in (path, *path.parents)),
            "output cannot modify a frozen set")


def reasons_from(data: bytes, reader: dict) -> list[str]:
    text = data.decode("utf-8")
    if reader["format"] == "lines":
        return [line for line in text.splitlines() if line]
    selected = [json.loads(text)]
    path = reader["pointer"]
    wildcard = False
    for token in path[1:].split("/") if path else []:
        if token == "*":
            expanded = []
            for value in selected:
                require(isinstance(value, (dict, list)), "wildcard needs an object or array")
                expanded.extend(value.values() if isinstance(value, dict) else value)
            selected, wildcard = expanded, True
        else:
            expanded = []
            for value in selected:
                try:
                    expanded.append(pointer(value, "/" + token))
                except (KeyError, IndexError):
                    if not wildcard:
                        raise
            selected = expanded
    gathered = []
    for value in selected:
        require(isinstance(value, list), "result is not a list of reasons")
        for item in value:
            if isinstance(item, dict) and "reason_key" in reader:
                item = item.get(reader["reason_key"])
            require(isinstance(item, str), "reason item must be a string or carry reason_key")
            gathered.append(item)
    return gathered


def detector_scripts(detectors: dict) -> dict:
    """Pin file arguments resolved inside this kernel, using portable paths."""
    substitutions = {"kernel": str(ROOT), "python": sys.executable,
                     "snapshot": "/defect-snapshot", "output": "/defect-output"}
    hashes = {}
    for name, detector in sorted(detectors.items()):
        scripts = {}
        for arg in detector["argv"]:
            path = Path(arg.format_map(substitutions))
            if not path.is_absolute():
                continue
            path = path.resolve()
            if path.is_relative_to(ROOT) and path.is_file():
                scripts[path.relative_to(ROOT).as_posix()] = digest(path.read_bytes())
        hashes[name] = scripts
    return hashes


def invoke(snapshot: Path, detector: dict, matcher: dict, journal, identity: dict, *, live=False) -> dict:
    """Stage snapshot only. This is blind staging, not OS access confinement."""
    with tempfile.TemporaryDirectory(prefix="defect-invocation-") as temporary:
        base = Path(temporary).resolve()
        work = base / "snapshot"
        shutil.copytree(snapshot, work)
        output = base / "output"
        output.mkdir()
        substitutions = {"snapshot": str(work), "output": str(output), "kernel": str(ROOT), "python": sys.executable}
        argv = [arg.format_map(substitutions) for arg in detector["argv"]]
        env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "LANG") if key in os.environ}
        env.update(HOME=str(output), TMPDIR=str(output), TMP=str(output), TEMP=str(output),
                   PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
        passed = {}
        config_home = "empty"
        if detector["kind"] == "model" and live:
            passed = {name: os.environ[name] for name in detector.get("env_passthrough", []) if name in os.environ}
            env.update(passed)
            config_home = detector.get("config_home", "empty")
            env["HOME"] = str(Path.home()) if config_home == "inherit" else str(output)
            if config_home == "inherit":
                passed["HOME"] = env["HOME"]

        # Detector output and exception messages can echo credentials, including
        # JSON-escaped values. Redact before any record is serialized or returned.
        secrets = {form for value in passed.values() if value
                   for form in (value, json.dumps(value)[1:-1], json.dumps(value, ensure_ascii=False)[1:-1])}

        def redact(value):
            for secret in sorted(secrets, key=len, reverse=True):
                value = value.replace(secret, "[REDACTED]")
            return value
        start = time.monotonic()
        stdout, stderr, returncode, error = b"", b"", None, None
        process = None
        try:
            process = subprocess.Popen(argv, cwd=work, env=env, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
            try:
                stdout, stderr = process.communicate(timeout=detector["timeout_seconds"])
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                stdout, stderr = process.communicate()
                error = "timeout"
            returncode = process.returncode
        except OSError as exc:
            error = type(exc).__name__
        elapsed = time.monotonic() - start
        outputs = {"stdout": stdout, "stderr": stderr}
        reasons = []
        try:
            if error:
                raise ValueError(error)
            exits = detector["exit_status"]
            require(returncode in exits["clear"] + exits["findings"], "unexpected_exit_status")
            reader = detector["read"]
            if reader["source"] == "file":
                path = output / reader["path"]
                require(path.resolve().is_relative_to(output) and not path.is_symlink(), "result escapes output")
                outputs["result_file"] = path.read_bytes()
                data = outputs["result_file"]
            else:
                data = stdout
            reasons = reasons_from(data, reader)
            require(bool(reasons) == (returncode in exits["findings"]), "exit status contradicts reported reasons")
        except (ValueError, OSError, KeyError, IndexError, TypeError, RecursionError) as exc:
            error = redact(str(exc))
        hashes = {name: digest(data) for name, data in sorted(outputs.items())}
        environment = {"env_passthrough": sorted(passed), "config_home": config_home}
        journal.write(json.dumps({**identity, "argv": [redact(arg) for arg in argv], **environment, "exit_status": returncode,
                                  "elapsed_seconds": elapsed, "output_sha256": digest(encoded(hashes)),
                                  "output_hashes": hashes, "error": "timeout" if error == "timeout" else
                                  "detector_error" if error else None}, sort_keys=True) + "\n")
        journal.flush()
        matched = any(reason == matcher["reason_code"] if "reason_code" in matcher
                      else re.fullmatch(matcher["regex"], reason) is not None for reason in reasons)
        return {"outcome": "detector_error" if error else "matched" if matched else "clear",
                "reasons": [redact(reason) for reason in reasons], "error": error, "exit_status": returncode,
                **environment,
                "output_hashes": hashes,
                "outputs": {name: redact(data.decode("utf-8", errors="replace")) for name, data in sorted(outputs.items())}}


def counts(rows: list[dict], *, group_cases: bool) -> dict:
    groups = {}
    for row in rows:
        groups.setdefault(row["case_id"] if group_cases else (row["case_id"], row["detector_id"]), []).append(row)
    total = len(groups)
    controls = sum(any(r["control_outcome"] != "unavailable" for r in group) for group in groups.values())
    values = {key: 0 for key in METRICS}
    for group in groups.values():
        values["caught"] += all(row["outcome"] == "caught" for row in group)
        for key in ("missed", "not_run", "detector_error"):
            values[key] += any(row["outcome"] == key for row in group)
        values["false_alarm"] += any(row["control_outcome"] == "false_alarm" for row in group)
        values["control_unavailable"] += all(row["control_outcome"] == "unavailable" for row in group)
    return {key: {"count": values[key], "denominator": controls if key == "false_alarm" else total} for key in METRICS}


def aggregate(rows: list[dict]) -> dict:
    return {"overall": counts(rows, group_cases=True),
            "by_class": {name: counts([r for r in rows if r["defect_class"] == name], group_cases=True)
                         for name in sorted({r["defect_class"] for r in rows})},
            "by_detector": {name: counts([r for r in rows if r["detector_id"] == name], group_cases=False)
                            for name in sorted({r["detector_id"] for r in rows})}}


def run(root: Path, out: Path, live: bool = False, allow_in_repo: bool = False) -> dict:
    manifest, detectors, case_rows = verify_set(root)
    writable_output(out)
    require(allow_in_repo or not in_git(out), "detailed results inside git work tree require --allow-in-repo")
    require(not out.exists(), "output directory already exists; preserve earlier run")
    manifest_hash = digest((root / MANIFEST).read_bytes())
    bar_hash = digest((root / "bar.json").read_bytes())
    script_hashes = detector_scripts(detectors)
    out.mkdir(parents=True)
    rows, details = [], []
    with (out / "invocations.jsonl").open("x", encoding="utf-8") as journal:
        for case, directory in case_rows:
            for expected in sorted(case["expected"], key=lambda entry: entry["detector_id"]):
                detector = detectors[expected["detector_id"]]
                row = {"case_id": case["id"], "defect_class": case["defect_class"], "mode": case["mode"],
                       "detector_id": detector["id"]}
                if detector["kind"] == "model" and not live:
                    row.update(outcome="not_run", control_outcome="unavailable" if case.get("control_impossible") else "not_run")
                else:
                    invocations = {}
                    for variant in ("defect", "control"):
                        if variant == "control" and case.get("control_impossible"):
                            continue
                        invocations[variant] = invoke(directory / variant, detector, expected["matcher"], journal,
                                                      {"case_id": case["id"], "detector_id": detector["id"], "variant": variant},
                                                      live=live)
                    defect = invocations["defect"]["outcome"]
                    control = invocations.get("control", {}).get("outcome", "unavailable")
                    row["control_outcome"] = "false_alarm" if control == "matched" else control
                    row["outcome"] = ("detector_error" if "detector_error" in {defect, control}
                                      else "caught" if defect == "matched" else "missed")
                    details.append({"case_id": case["id"], "detector_id": detector["id"], "invocations": invocations})
                rows.append(row)
    # Detect accidental source/registry mutation by a detector before publishing results.
    verify_set(root)
    require(digest((root / MANIFEST).read_bytes()) == manifest_hash, "manifest changed during run")
    require(detector_scripts(detectors) == script_hashes, "detector scripts changed during run")
    safe = {"schema_version": "defect_counts.v1", "rows": rows, "counts": aggregate(rows)}
    result = {"schema_version": "defect_results.v1", "set_path": str(root), "set_manifest_sha256": manifest_hash,
              "bar_sha256": bar_hash, "detector_registry_sha256": manifest["detector_registry"]["sha256"],
              "detector_scripts_sha256": script_hashes,
              "isolation": "blind_temporary_copy_not_os_sandbox", "live_enabled": live,
              "rows": rows, "counts": safe["counts"], "details": details, "journal": "invocations.jsonl"}
    schema_check(result, "results")
    write_json(out / "results.json", result)
    write_json(out / "counts.json", safe)
    return result


def load_results(path: Path) -> dict:
    result = read_json(path)
    schema_check(result, "results")
    require(result["counts"] == aggregate(result["rows"]), "result counts disagree with rows")
    keys = [(row["case_id"], row["detector_id"]) for row in result["rows"]]
    require(len(keys) == len(set(keys)), "duplicate result row")
    return result


def check(results_path: Path, bar_path: Path, set_path: Path | None = None, *, allow_detector_drift=False) -> list[str]:
    result = load_results(results_path)
    root = (set_path or Path(result["set_path"])).resolve()
    manifest, detectors, case_rows = verify_set(root)
    require(digest((root / MANIFEST).read_bytes()) == result["set_manifest_sha256"], "set manifest hash differs from recorded hash")
    require(digest(bar_path.read_bytes()) == result["bar_sha256"], "bar hash differs from recorded hash")
    require(digest((root / "bar.json").read_bytes()) == result["bar_sha256"], "bar hash differs from frozen bar")
    require(manifest["detector_registry"]["sha256"] == result["detector_registry_sha256"], "registry hash differs from recorded hash")
    current = detector_scripts(detectors)
    recorded = result["detector_scripts_sha256"]
    require(recorded.keys() == current.keys(), "detector script pins do not cover registry")
    drifted = sorted(name for name in current if recorded[name] != current[name])
    require(allow_detector_drift or not drifted, "detector script drift: " + ", ".join(drifted))
    if drifted:
        print("allowed detector script drift: " + ", ".join(drifted))
    bar = read_json(bar_path)
    validate_bar(bar, case_rows)
    actual = {(r["case_id"], r["detector_id"], r["defect_class"], r["mode"]) for r in result["rows"]}
    wanted = {(c["id"], e["detector_id"], c["defect_class"], c["mode"]) for c, _ in case_rows for e in c["expected"]}
    require(actual == wanted, "results do not cover the frozen set")
    failures = []
    for rule in bar["classes"]:
        name = rule["defect_class"]
        stats = result["counts"]["by_class"][name]
        for failed, label in (
            (stats["caught"]["count"] < rule["minimum_caught"], "minimum_caught"),
            (stats["false_alarm"]["count"] > rule["maximum_false_alarms"], "maximum_false_alarms"),
            (stats["not_run"]["count"] and not rule["allow_not_run"], "not_run_not_tolerated"),
            (stats["detector_error"]["count"] > 0, "detector_error"),
        ):
            if failed:
                failures.append(f"{name}: {label}")
    return failures


def report(results_path: Path, out: Path) -> None:
    result = load_results(results_path)
    writable_output(out)
    require(not out.exists(), "report output already exists")
    lines = ["# Defect-set measurement", "", "Synthetic or private provenance is determined by the frozen input set.",
             "Blind temporary copies; no OS sandbox is claimed.", ""]
    for section, field in (("class", "defect_class"), ("detector", "detector_id")):
        lines += [f"## By {section}", "", "| ID | Caught | Missed | False alarms | Not run | Detector errors | Missed case IDs | Not run case IDs | Detector error case IDs | False alarm case IDs |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for name, stats in result["counts"][f"by_{section}"].items():
            rates = [f"{stats[key]['count']}/{stats[key]['denominator']}" for key in ("caught", "missed", "false_alarm", "not_run", "detector_error")]
            ids = []
            for outcome in ("missed", "not_run", "detector_error", "false_alarm"):
                key = "control_outcome" if outcome == "false_alarm" else "outcome"
                selected = sorted({row["case_id"] for row in result["rows"] if row[field] == name and row[key] == outcome})
                ids.append(", ".join(selected) or "none")
            lines.append("| " + " | ".join([name, *rates, *ids]) + " |")
        lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_parser = commands.add_parser("freeze")
    freeze_parser.add_argument("--set", type=Path, required=True)
    freeze_parser.add_argument("--detectors", type=Path, default=ROOT / "contracts/defects/detectors.json")
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--set", type=Path, required=True)
    run_parser.add_argument("--out", type=Path, required=True)
    run_parser.add_argument("--live", action="store_true")
    run_parser.add_argument("--allow-in-repo", action="store_true")
    check_parser = commands.add_parser("check")
    check_parser.add_argument("--results", type=Path, required=True)
    check_parser.add_argument("--bar", type=Path, required=True)
    check_parser.add_argument("--set", type=Path, help="relocated frozen set; defaults to recorded path")
    check_parser.add_argument("--allow-detector-drift", action="store_true")
    report_parser = commands.add_parser("report")
    report_parser.add_argument("--results", type=Path, required=True)
    report_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            freeze(args.set.resolve(), args.detectors.resolve())
        elif args.command == "run":
            result = run(args.set.resolve(), args.out.resolve(), args.live, args.allow_in_repo)
            print(json.dumps(result["counts"]["overall"], sort_keys=True))
        elif args.command == "check":
            failures = check(args.results.resolve(), args.bar.resolve(), args.set,
                             allow_detector_drift=args.allow_detector_drift)
            for failure in failures:
                print(failure, file=sys.stderr)
            return int(bool(failures))
        else:
            report(args.results.resolve(), args.out.resolve())
        return 0
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        print(f"defect_set: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
