"""Offline rival declarations, evidence checks and reproduction (stdlib only)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile


SCHEMA_VERSION = "research_swarm.rival_registry.v1"
MODES = ("empirical", "modeling", "hybrid")
STATUSES = {"declared", "tested", "not_applicable", "untestable"}
CLASSIFICATIONS = {"ruled_out", "supported", "undecidable_with_this_data"}
BASE_FIELDS = {"id", "claim_id", "family", "rival", "test", "decision_rule", "status"}
RESULT_FIELDS = {"result", "script", "output", "classification", "deciding_experiment"}
RECORDED_FIELDS = RESULT_FIELDS | {"recorded_at", "claim_statement_sha256"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def text_hash(value: str) -> str:
    return digest(value.encode("utf-8"))


def object_hash(value: object) -> str:
    return text_hash(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def nonblank(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def sha256_value(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def timestamp(value: str) -> datetime:
    moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("journal time must include a timezone")
    return moment


def now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def project_path(root: Path, value: str) -> Path:
    root = root.resolve()
    if not nonblank(value) or "\\" in value:
        raise ValueError("artifact path must be a nonempty project-relative POSIX path")
    relative = PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("artifact path must stay inside the program")
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError("artifact symlink escapes the program")
    return path


def load_context(registry: Path):
    registry = registry.resolve()
    root = next((p for p in registry.parents if (p / "contracts/project.yaml").is_file()), None)
    if root is None:
        raise ValueError("claim=* family=* rule=project_root: no contracts/project.yaml above registry")
    project = (root / "contracts/project.yaml").read_text(encoding="utf-8")
    try:
        mode = json.loads(project)["mode"]
    except json.JSONDecodeError:
        match = re.search(r"^mode:\s*['\"]?(empirical|modeling|hybrid)['\"]?\s*(?:#.*)?$", project, re.M)
        mode = match.group(1) if match else None
    if mode not in MODES:
        raise ValueError("claim=* family=* rule=program_mode: expected empirical, modeling or hybrid")
    base = root / "contracts/adversary"
    manifest = read_json(base / "manifest.json")
    expected = {f"{name}.json" for name in MODES}
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "research_swarm.adversary_batteries.v1" or set(manifest.get("files", {})) != expected:
        raise ValueError("claim=* family=* rule=battery_manifest: expected all three battery hashes")
    batteries = {}
    for name in MODES:
        filename = f"{name}.json"
        path = base / "batteries" / filename
        pinned = manifest["files"][filename]
        if not sha256_value(pinned) or digest(path.read_bytes()) != pinned:
            raise ValueError(f"claim=* family={name} rule=battery_manifest: sha256 mismatch")
        rows = read_json(path)
        if not isinstance(rows, list) or not rows or any(
            not isinstance(row, dict) or any(not nonblank(row.get(k)) for k in ("id", "description", "prompt"))
            for row in rows
        ):
            raise ValueError(f"claim=* family={name} rule=battery_format: invalid families")
        ids = [row["id"] for row in rows]
        if len(ids) != len(set(ids)) or "other" in ids:
            raise ValueError(f"claim=* family={name} rule=battery_format: duplicate/reserved family")
        batteries[name] = ids
    ledger = read_json(root / "contracts/claims.yaml")
    if not isinstance(ledger, dict) or not isinstance(ledger.get("claims"), list):
        raise ValueError("claim=* family=* rule=claim_ledger: expected a claims list (JSON-in-YAML)")
    claims = {}
    for row in ledger["claims"]:
        if not isinstance(row, dict) or not nonblank(row.get("claim_id")) or not nonblank(row.get("statement")):
            raise ValueError("claim=* family=* rule=claim_ledger: claim_id and statement required")
        if "headline" in row and not isinstance(row["headline"], bool):
            raise ValueError(f"claim={row['claim_id']} family=* rule=headline_boolean")
        if row["claim_id"] in claims:
            raise ValueError(f"claim={row['claim_id']} family=* rule=duplicate_claim")
        claims[row["claim_id"]] = row
    payload = read_json(registry)
    if not isinstance(payload, dict) or not isinstance(payload.get("rivals"), list):
        raise ValueError("claim=* family=* rule=registry_format: expected an object with rivals list")
    return root, payload, claims, batteries[mode]


def failure(row: dict, rule: str, detail: str = "") -> str:
    return f"claim={row.get('claim_id', '*')} family={row.get('family', '*')} rule={rule}" + (
        f" rival={row['id']}" if "id" in row else ""
    ) + (f": {detail}" if detail else "")


def validate_registry(payload: dict, claims: dict, families: list[str]) -> list[str]:
    errors = []
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append(failure({}, "schema_version"))
    if set(payload) - {"schema_version", "adversary_vendor", "author_vendor", "rivals"}:
        errors.append(failure({}, "registry_unknown_fields"))
    for vendor in ("adversary_vendor", "author_vendor"):
        if not nonblank(payload.get(vendor)):
            errors.append(failure({}, vendor))
    if nonblank(payload.get("adversary_vendor")) and nonblank(payload.get("author_vendor")):
        if payload["adversary_vendor"].strip().casefold() == payload["author_vendor"].strip().casefold():
            errors.append(failure({}, "different_vendor"))
    seen = set()
    for row in payload["rivals"]:
        if not isinstance(row, dict):
            errors.append(failure({}, "rival_object"))
            continue
        for field in sorted(BASE_FIELDS):
            if not nonblank(row.get(field)):
                errors.append(failure(row, f"required_{field}"))
        identity = row.get("id")
        if nonblank(identity):
            if identity in seen:
                errors.append(failure(row, "duplicate_id"))
            seen.add(identity)
        if row.get("claim_id") not in claims:
            errors.append(failure(row, "unknown_claim"))
        if row.get("family") not in [*families, "other"]:
            errors.append(failure(row, "unknown_family"))
        status = row.get("status")
        if status not in STATUSES:
            errors.append(failure(row, "status"))
        allowed = BASE_FIELDS
        if status == "tested":
            allowed = allowed | RECORDED_FIELDS
            for field in ("result", "script", "classification", "recorded_at"):
                if not nonblank(row.get(field)):
                    errors.append(failure(row, f"required_{field}"))
            if row.get("classification") not in CLASSIFICATIONS:
                errors.append(failure(row, "classification"))
            if not sha256_value(row.get("claim_statement_sha256")):
                errors.append(failure(row, "claim_statement_sha256"))
            output = row.get("output")
            if not isinstance(output, dict) or set(output) != {"path", "sha256"} or not nonblank(output.get("path")) or not sha256_value(output.get("sha256")):
                errors.append(failure(row, "output_reference"))
            if row.get("classification") == "undecidable_with_this_data" and not nonblank(row.get("deciding_experiment")):
                errors.append(failure(row, "deciding_experiment"))
        elif status in {"not_applicable", "untestable"}:
            allowed = allowed | {"reason"}
            if not nonblank(row.get("reason")):
                errors.append(failure(row, "reason_required"))
        if set(row) - allowed:
            errors.append(failure(row, "rival_unknown_or_incompatible_fields"))
    return errors


def journal_path(registry: Path) -> Path:
    return registry.parent / "declarations.jsonl"


def read_journal(registry: Path) -> list[dict]:
    path = journal_path(registry)
    if not path.exists():
        return []
    events = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            event = json.loads(line)
            if not isinstance(event, dict) or not nonblank(event.get("id")) or event.get("event") not in {"declared", "recorded"}:
                raise ValueError("invalid event")
            timestamp(event["time"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"claim=* family=* rule=journal_format line={number}: {exc}") from exc
        events.append(event)
    return events


def declaration_hash(row: dict) -> str:
    return object_hash({key: row[key] for key in sorted(BASE_FIELDS - {"status"})})


def result_hash(row: dict) -> str:
    return object_hash({key: row[key] for key in sorted(RECORDED_FIELDS) if key in row})


def declaration(row: dict, events: list[dict]):
    matches = [(i, e) for i, e in enumerate(events) if e["id"] == row["id"] and e["event"] == "declared"]
    if len(matches) != 1:
        raise ValueError(failure(row, "declaration_required", "expected exactly one journaled declaration"))
    index, event = matches[0]
    if event.get("decision_rule_sha256") != text_hash(row["decision_rule"]):
        raise ValueError(failure(row, "decision_rule_immutable"))
    if event.get("declaration_sha256") != declaration_hash(row):
        raise ValueError(failure(row, "declaration_immutable", "claim, family, explanation or test changed"))
    return index, event


def verify_tested(root: Path, row: dict, events: list[dict]) -> list[str]:
    errors = []
    try:
        index, declared = declaration(row, events)
        recorded = [(i, e) for i, e in enumerate(events) if e["id"] == row["id"] and e["event"] == "recorded"]
        if len(recorded) != 1:
            raise ValueError(failure(row, "result_record_required"))
        record_index, event = recorded[0]
        if index >= record_index or timestamp(declared["time"]) >= timestamp(event["time"]):
            raise ValueError(failure(row, "declaration_precedes_result"))
        if event.get("time") != row["recorded_at"] or event.get("result_sha256") != result_hash(row):
            raise ValueError(failure(row, "result_immutable"))
    except (ValueError, KeyError, TypeError) as exc:
        errors.append(str(exc))
    for field in ("script", "output"):
        try:
            value = row["script"] if field == "script" else row["output"]["path"]
            path = project_path(root, value)
            if not path.is_file():
                raise ValueError("file does not exist")
            if field == "output" and digest(path.read_bytes()) != row["output"]["sha256"]:
                raise ValueError("sha256 mismatch")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(failure(row, f"{field}_artifact", str(exc)))
    return errors


def check_registry(registry: Path) -> dict:
    root, payload, claims, families = load_context(registry)
    errors = validate_registry(payload, claims, families)
    events = read_journal(registry)
    # Invalid shapes must fail before indexing fields below.
    if errors:
        return {"ok": False, "status": "failed", "failures": errors}
    identities = {row["id"] for row in payload["rivals"]}
    for identity in sorted({event["id"] for event in events} - identities):
        errors.append(failure({"id": identity}, "journal_rival_missing"))
    for row in payload["rivals"]:
        if row["status"] == "tested":
            errors.extend(verify_tested(root, row, events))
            claim = claims[row["claim_id"]]
            if claim.get("headline", False) and row["classification"] == "supported" and row["claim_statement_sha256"] == text_hash(claim["statement"]):
                errors.append(failure(row, "supported_claim_must_change"))
        elif row["status"] == "declared" or any(e["id"] == row["id"] for e in events):
            try:
                declaration(row, events)
            except ValueError as exc:
                errors.append(str(exc))
            if any(e["id"] == row["id"] and e["event"] == "recorded" for e in events):
                errors.append(failure(row, "journal_status", "a recorded result cannot be removed or marked untested"))
    headlines = [key for key, claim in claims.items() if claim.get("headline", False)]
    for claim in sorted(headlines):
        for family in families:
            if not any(row["claim_id"] == claim and row["family"] == family and row["status"] in {"tested", "not_applicable", "untestable"} for row in payload["rivals"]):
                errors.append(failure({"claim_id": claim, "family": family}, "family_coverage", "declared alone does not address a family"))
    return {"ok": not errors, "status": "failed" if errors else "ok" if headlines else "no_headline_claims", "failures": errors}


def save_registry(registry: Path, payload: dict, event: dict | None = None) -> None:
    # Journal first: interrupted writes fail closed, rather than leave an unjournaled result.
    if event is not None:
        with journal_path(registry).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True, ensure_ascii=False) + "\n")
    registry.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def mutate(registry: Path, command: str, *, rival=None, identity=None, result=None, status=None, reason=None) -> dict:
    root, payload, claims, families = load_context(registry)
    errors = validate_registry(payload, claims, families)
    if errors:
        raise ValueError("\n".join(errors))
    events = read_journal(registry)
    event = None
    if command == "declare":
        if not isinstance(rival, dict) or set(rival) - BASE_FIELDS or rival.get("status", "declared") != "declared":
            raise ValueError("claim=* family=* rule=declaration_fields: supply declaration fields only")
        row = dict(rival, status="declared")
        if any(r.get("id") == row.get("id") for r in payload["rivals"]) or any(e["id"] == row.get("id") for e in events):
            raise ValueError(failure(row, "duplicate_id"))
        payload["rivals"].append(row)
        errors = validate_registry(payload, claims, families)
        if errors:
            raise ValueError("\n".join(errors))
        event = {"event": "declared", "id": row["id"], "decision_rule_sha256": text_hash(row["decision_rule"]), "declaration_sha256": declaration_hash(row), "time": now()}
    else:
        row = next((r for r in payload["rivals"] if r["id"] == identity), None)
        if row is None:
            raise ValueError(f"claim=* family=* rule=declaration_required rival={identity}")
        _, declared = declaration(row, events)
        if row["status"] != "declared" or any(e["id"] == identity and e["event"] == "recorded" for e in events):
            raise ValueError(failure(row, "terminal_status", "use a new rival id for another test"))
        if command == "mark":
            if status not in {"not_applicable", "untestable"} or not nonblank(reason):
                raise ValueError(failure(row, "reason_required"))
            row.update(status=status, reason=reason)
        else:
            if not isinstance(result, dict) or set(result) - RESULT_FIELDS:
                raise ValueError(failure(row, "result_fields"))
            moment = now()
            if timestamp(moment) <= timestamp(declared["time"]):
                raise ValueError(failure(row, "declaration_precedes_result"))
            row.update(result)
            row.update(status="tested", recorded_at=moment, claim_statement_sha256=text_hash(claims[row["claim_id"]]["statement"]))
            errors = validate_registry(payload, claims, families)
            if errors:
                raise ValueError("\n".join(errors))
            event = {"event": "recorded", "id": identity, "time": moment, "result_sha256": result_hash(row)}
            errors = verify_tested(root, row, [*events, event])
            if errors:
                raise ValueError("\n".join(errors))
    save_registry(registry, payload, event)
    return {"ok": True, "id": row["id"], "status": row["status"]}


def cell(value: object) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("|", "&#124;").replace("\r", "").replace("\n", "<br>")


def table(headers: list[str], rows: list[list]) -> str:
    return "\n".join("| " + " | ".join(cell(v) for v in row) + " |" for row in [headers, ["---"] * len(headers), *rows]) + "\n"


def rendered(registry: Path, *, report: bool) -> str:
    _, payload, claims, families = load_context(registry)
    errors = validate_registry(payload, claims, families)
    if errors:
        raise ValueError("\n".join(errors))
    rivals = sorted(payload["rivals"], key=lambda r: (r["claim_id"], r["family"], r["id"]))
    if not report:
        rows = []
        for claim in sorted(claims):
            for family in [*families, *(["other"] if any(r["family"] == "other" and r["claim_id"] == claim for r in rivals) else [])]:
                matches = [r for r in rivals if r["claim_id"] == claim and r["family"] == family]
                rows.append([claim, family, "; ".join(f"{r['id']}: {r['status']}" for r in matches) or "missing"])
        return table(["Claim", "Family", "Rivals and status"], rows)
    parts = ["# Adversary report\n", table(
        ["Claim", "Rival", "Test", "Decision rule", "Result", "Classification"],
        [[r["claim_id"], f"{r['id']}: {r['rival']}", r["test"], r["decision_rule"], r.get("result", ""), r.get("classification", r["status"])] for r in rivals],
    )]
    for claim in sorted(key for key, value in claims.items() if value.get("headline", False)):
        parts.append(f"## Headline claim: {cell(claim)}\n")
        for classification in ("supported", "undecidable_with_this_data"):
            parts.append(f"### {classification}\n")
            selected = [r for r in rivals if r["claim_id"] == claim and r.get("classification") == classification]
            parts.append(table(["Rival", "Result", "Deciding experiment"], [[r["id"], r["result"], r.get("deciding_experiment", "")] for r in selected]) if selected else "None.\n")
    parts.append("## Not applicable and untestable\n")
    parts.append(table(["Claim", "Rival", "Family", "Status", "Reason"], [[r["claim_id"], r["id"], r["family"], r["status"], r["reason"]] for r in rivals if r["status"] in {"not_applicable", "untestable"}]))
    return "\n".join(parts)


def rerun(registry: Path, identity: str | None = None) -> dict:
    root, payload, claims, families = load_context(registry)
    errors = validate_registry(payload, claims, families)
    if errors:
        return {"ok": False, "failures": errors, "reproduced": []}
    selected = [r for r in payload["rivals"] if r["status"] == "tested" and (identity is None or r["id"] == identity)]
    if identity is not None and not selected:
        raise ValueError(f"claim=* family=* rule=tested_rival_required rival={identity}")
    events = read_journal(registry)
    reproduced = []
    for row in sorted(selected, key=lambda r: r["id"]):
        invalid = verify_tested(root, row, events)
        if invalid:
            errors.extend(invalid)
            continue
        with tempfile.TemporaryDirectory(prefix="adversary-rerun-") as temporary:
            scratch = Path(temporary)
            copy = (scratch / "program").resolve()

            def ignore(directory, names):
                return [name for name in names if name in {".git", ".xv", ".venv", "__pycache__"} or (Path(directory) / name).is_symlink()]

            shutil.copytree(root, copy, ignore=ignore)
            try:
                script = project_path(copy, row["script"])
                output = project_path(copy, row["output"]["path"])
                if script == output:
                    raise ValueError("script and output must differ")
                # An unchanged, pre-existing output is not evidence of a fresh execution.
                output.unlink(missing_ok=True)
                env = dict(os.environ)
                env.pop("PYTHONPATH", None)
                env.pop("PYTHONHOME", None)
                env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", HOME=temporary, TMPDIR=temporary)
                completed = subprocess.run([sys.executable, "-B", str(script)], cwd=copy, env=env, capture_output=True, timeout=60, check=False)
                if completed.returncode:
                    raise ValueError(f"script exited {completed.returncode}")
                if not output.is_file() or digest(output.read_bytes()) != row["output"]["sha256"]:
                    raise ValueError("fresh output missing or sha256 mismatch")
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                errors.append(failure(row, "rerun_reproduction", str(exc)))
            else:
                reproduced.append(row["id"])
    return {"ok": not errors, "reproduced": reproduced, "failures": errors}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("declare", "record", "mark", "check", "coverage", "report", "rerun"):
        command = sub.add_parser(name)
        command.add_argument("--registry", type=Path, required=True)
        if name == "declare":
            command.add_argument("--rival", required=True, help="JSON object containing declaration fields")
        if name in {"record", "mark", "rerun"}:
            command.add_argument("--id", required=name != "rerun")
        if name == "record":
            command.add_argument("--result", required=True, help="JSON object containing result fields")
        if name == "mark":
            command.add_argument("--status", required=True, choices=("not_applicable", "untestable"))
            command.add_argument("--reason", required=True)
        if name == "report":
            command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.registry = args.registry.resolve()
    try:
        if args.command == "declare":
            result = mutate(args.registry, "declare", rival=json.loads(args.rival))
        elif args.command == "record":
            result = mutate(args.registry, "record", identity=args.id, result=json.loads(args.result))
        elif args.command == "mark":
            result = mutate(args.registry, "mark", identity=args.id, status=args.status, reason=args.reason)
        elif args.command == "check":
            result = check_registry(args.registry)
        elif args.command == "rerun":
            result = rerun(args.registry, args.id)
        else:
            content = rendered(args.registry, report=args.command == "report")
            if args.command == "coverage":
                print(content, end="")
                return 0
            target = args.out.resolve()
            if target in {args.registry.resolve(), journal_path(args.registry).resolve()}:
                raise ValueError("report output must differ from registry and journal")
            target.write_text(content, encoding="utf-8")
            result = {"ok": True, "out": str(args.out)}
        print(json.dumps(result, sort_keys=True))
        return 0 if result["ok"] else 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        detail = str(exc)
        print(json.dumps({"ok": False, "failures": [detail if detail.startswith("claim=") else failure({}, "input", detail)]}, sort_keys=True))
        return 1


if __name__ == "__main__":
    sys.exit(main())
