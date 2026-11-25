#!/usr/bin/env python3.11
"""Offline, renderer-supplied plain-text world-fact tripwire (stdlib only)."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata


FACTS_VERSION = "research_swarm.world_facts.v1"
EXEMPTIONS_VERSION = "research_swarm.world_facts_exemptions.v1"
SECTIONS_VERSION = "research_swarm.world_fact_sections.v1"
SWEEP_VERSION = "research_swarm.world_fact_model_sweep.v1"
RESULT_VERSION = "research_swarm.world_facts_result.v1"
TRIGGERS_PATH = Path(__file__).resolve().parents[1] / "contracts/world_facts/triggers.json"
CLASSES = {"ethics_approval", "licence_or_data_agreement", "funding", "acknowledgment",
           "submission_or_venue_status", "archive_deposit", "affiliation", "mixed_script_word"}
CATEGORIES = CLASSES - {"archive_deposit", "mixed_script_word"} | {"other"}
SHA = re.compile(r"[0-9a-f]{64}\Z")

# Unicode 14.0.0 Default_Ignorable_Code_Point (DerivedCoreProperties.txt),
# union all UCD 14.0.0 Cf ranges and the full reserved E0000-E0FFF block.
# Pinned explicitly, including reserved ranges; no runtime property downloads.
IGNORABLE_RANGES = (
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x0600, 0x0605),
    (0x061C, 0x061C), (0x06DD, 0x06DD), (0x070F, 0x070F),
    (0x0890, 0x0891), (0x08E2, 0x08E2), (0x115F, 0x1160),
    (0x17B4, 0x17B5), (0x180B, 0x180F), (0x200B, 0x200F),
    (0x202A, 0x202E), (0x2060, 0x206F), (0x3164, 0x3164),
    (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF), (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFFB), (0x110BD, 0x110BD), (0x110CD, 0x110CD),
    (0x13430, 0x13438), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
)
IGNORABLES = dict.fromkeys(n for lo, hi in IGNORABLE_RANGES for n in range(lo, hi + 1))
BLANK_SPACES = dict.fromkeys(map(ord, "\u115f\u1160\u3164\uffa0\u2800"), " ")


class Refusal(ValueError):
    pass


def require(condition, code):
    if not condition:
        raise Refusal(code)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def match_text(text):
    text = unicodedata.normalize("NFKC", text).translate(BLANK_SPACES).translate(IGNORABLES)
    text = "".join("-" if unicodedata.category(c) == "Pd" or c in "\u2053\u2212" else c
                   for c in text)
    return " ".join(text.casefold().split())


def unit_hash(text):
    return digest(match_text(text).encode("utf-8"))


def timestamp(value):
    if not nonempty(value) or "T" not in value:
        return False
    try:
        return datetime.fromisoformat(value).utcoffset() is not None
    except ValueError:
        return False


class Inputs:
    """Hash and parse the same bytes, once per resolved path."""
    def __init__(self):
        self.rows = []
        self.data = {}

    def read(self, path, role):
        path = Path(path).resolve()
        if path not in self.data:
            try:
                self.data[path] = path.read_bytes()
            except OSError:
                self.rows.append({"role": role, "file": str(path), "sha256": None})
                raise Refusal("input_unreadable") from None
        if not any(row["role"] == role and row["file"] == str(path) for row in self.rows):
            self.rows.append({"role": role, "file": str(path), "sha256": digest(self.data[path])})
        return self.data[path]

    def json(self, path, role):
        try:
            return json.loads(self.read(path, role).decode("utf-8"))
        except (UnicodeError, ValueError) as error:
            if isinstance(error, Refusal):
                raise
            raise Refusal("invalid_json_input") from None


def read_triggers(inputs, path=TRIGGERS_PATH):
    path = Path(path)
    manifest = inputs.json(path.with_name("manifest.json"), "trigger_manifest")
    require(isinstance(manifest, dict)
            and set(manifest) == {"schema_version", "path", "sha256"}
            and manifest["schema_version"] == "research_swarm.world_fact_triggers_manifest.v1"
            and manifest["path"] == path.name, "invalid_trigger_manifest")
    require(digest(inputs.read(path, "triggers")) == manifest["sha256"], "trigger_hash_mismatch")
    policy = inputs.json(path, "triggers")
    require(isinstance(policy, dict) and set(policy) == {"schema_version", "rules", "section_headings"}
            and policy["schema_version"] == "research_swarm.world_fact_triggers.v1"
            and isinstance(policy["rules"], dict)
            and set(policy["rules"]) == CLASSES - {"mixed_script_word"}, "invalid_trigger_rules")
    words = policy["section_headings"]
    require(isinstance(words, list) and words
            and all(nonempty(w) and w == match_text(w) for w in words)
            and len(words) == len(set(words)), "invalid_section_words")
    for rule in policy["rules"].values():
        require(isinstance(rule, dict) and set(rule) == {"stems", "identifier_patterns"},
                "invalid_trigger_rule")
        stems, patterns = rule["stems"], rule["identifier_patterns"]
        require(isinstance(stems, list) and stems
                and all(nonempty(s) and s == match_text(s) for s in stems)
                and len(stems) == len(set(stems)), "invalid_stems")
        require(isinstance(patterns, list) and all(nonempty(p) for p in patterns)
                and len(patterns) == len(set(patterns)), "invalid_identifier_patterns")
        try:
            for pattern in patterns:
                re.compile(pattern)
        except re.error:
            raise Refusal("invalid_identifier_pattern") from None
    return policy


# Unicode Script name exceptions for the letters known to Python 3.11 (UCD 14).
# Derived offline from Unicode Scripts.txt; no runtime package or network lookup.
# Common/Inherited letters do not contribute a script; combining marks stay in words.
MULTIWORD_SCRIPTS = (
    'INSCRIPTIONAL PARTHIAN',
    'NYIAKENG PUACHUE HMONG',
    'ANATOLIAN HIEROGLYPHS',
    'INSCRIPTIONAL PAHLAVI',
    'EGYPTIAN HIEROGLYPHS',
    'MEROITIC HIEROGLYPHS',
    'CANADIAN ABORIGINAL',
    'KHITAN SMALL SCRIPT',
    'CAUCASIAN ALBANIAN',
    'OLD NORTH ARABIAN',
    'OLD SOUTH ARABIAN',
    'IMPERIAL ARAMAIC',
    'MEROITIC CURSIVE',
    'ZANABAZAR SQUARE',
    'HANIFI ROHINGYA',
    'PSALTER PAHLAVI',
    'GUNJALA GONDI',
    'MASARAM GONDI',
    'MENDE KIKAKUI',
    'OLD HUNGARIAN',
    'CYPRO MINOAN',
    'MEETEI MAYEK',
    'PAHAWH HMONG',
    'SORA SOMPENG',
    'SYLOTI NAGRI',
    'DIVES AKURU',
    'NEW TAI LUE',
    'OLD PERSIAN',
    'OLD SOGDIAN',
    'PAU CIN HAU',
    'WARANG CITI',
    'OLD ITALIC',
    'OLD PERMIC',
    'OLD TURKIC',
    'OLD UYGHUR',
    'BASSA VAH',
    'KAYAH LI',
    'LINEAR A',
    'LINEAR B',
    'OL CHIKI',
    'PHAGS PA',
    'TAI THAM',
    'TAI VIET',
    'TAI LE',
)
SCRIPT_NAME_EXCEPTIONS = {
    'LATIN': 'AA-AA BA-BA 2B0-2B8 2E0-2E4 1D2C-1D5C 1D9B-1DBE 2071-2071 207F-207F 212A-212B 2132-2132 214E-214E 2183-2183 2C7D-2C7D A770-A770 A7F2-A7F4 A7F8-A7F9 AB5C-AB5F AB69-AB69 FF21-FF3A FF41-FF5A 10780-10785 10787-107B0 107B2-107BA',
    'COMMON': 'B5-B5 2B9-2C1 2C6-2D1 2EC-2EC 2EE-2EE 374-374 640-640 1CE9-1CEC 1CEE-1CF3 1CF5-1CF6 1CFA-1CFA 2102-2102 2107-2107 210A-2113 2115-2115 2119-211D 2124-2124 2128-2128 212C-212D 212F-2131 2133-2139 213C-213F 2145-2149 2E2F-2E2F 3006-3006 3031-3035 303C-303C 30FC-30FC A717-A71F A788-A788 A9CF-A9CF FF70-FF70 FF9E-FF9F 1D400-1D454 1D456-1D49C 1D49E-1D49F 1D4A2-1D4A2 1D4A5-1D4A6 1D4A9-1D4AC 1D4AE-1D4B9 1D4BB-1D4BB 1D4BD-1D4C3 1D4C5-1D505 1D507-1D50A 1D50D-1D514 1D516-1D51C 1D51E-1D539 1D53B-1D53E 1D540-1D544 1D546-1D546 1D54A-1D550 1D552-1D6A5 1D6A8-1D6C0 1D6C2-1D6DA 1D6DC-1D6FA 1D6FC-1D714 1D716-1D734 1D736-1D74E 1D750-1D76E 1D770-1D788 1D78A-1D7A8 1D7AA-1D7C2 1D7C4-1D7CB',
    'GEORGIAN': '10FC-10FC',
    'CANADIAN ABORIGINAL': '1401-166C 166F-167F 18B0-18F5 11AB0-11ABF',
    'GREEK': '1D5D-1D61 1DBF-1DBF 2126-2126',
    'CYRILLIC': '1D78-1D78 A69C-A69D',
    'HAN': '3005-3005 303B-303B 3400-4DBF 4E00-9FFF F900-FA6D FA70-FAD9 16FE3-16FE3 20000-2A6DF 2A700-2B738 2B740-2B81D 2B820-2CEA1 2CEB0-2EBE0 2F800-2FA1D 30000-3134A',
    'PHAGS PA': 'A840-A873',
    'KATAKANA': 'FF66-FF6F FF71-FF9D',
    'HANGUL': 'FFA0-FFBE FFC2-FFC7 FFCA-FFCF FFD2-FFD7 FFDA-FFDC',
    'MEROITIC HIEROGLYPHS': '10980-1099F',
    'CYPRO MINOAN': '12F90-12FF0',
    'EGYPTIAN HIEROGLYPHS': '13000-1342E',
    'ANATOLIAN HIEROGLYPHS': '14400-14646',
    'TANGUT': '17000-187F7 18D00-18D08',
    'HIRAGANA': '1B002-1B11E',
}
SCRIPT_RANGES = tuple(
    (int(bounds[0], 16), int(bounds[1], 16), script)
    for script, spans in SCRIPT_NAME_EXCEPTIONS.items()
    for span in spans.split() for bounds in [span.split("-")])


@lru_cache(maxsize=4096)
def letter_script(char):
    for low, high, script in SCRIPT_RANGES:
        if low <= ord(char) <= high:
            return None if script == "COMMON" else script
    name = unicodedata.name(char, "")
    return next((script for script in MULTIWORD_SCRIPTS if name.startswith(script + " ")),
                name.split(" ", 1)[0] or None)


def mixed_script_words(text):
    """Words are letter/digit/mark runs; punctuation, including _, separates them."""
    start = 0
    scripts = set()
    for i, char in enumerate(text + " "):
        if char.isalpha():
            script = letter_script(char)
            if script is not None:
                scripts.add(script)
        elif not (char.isdigit() or unicodedata.category(char).startswith("M")):
            if len(scripts) > 1:
                yield re.compile(re.escape(text[start:i])).match(text, start)
            scripts = set()
            start = i + 1



def word_start(text, position):
    return position == 0 or not (text[position - 1].isalpha() or text[position - 1].isdigit())


def trigger_classes(text, policy):
    """Exactly the three trigger alternatives; section/model selection is separate."""
    text = match_text(text)
    found = set()
    for kind, rule in policy["rules"].items():
        if (any(word_start(text, m.start()) for stem in rule["stems"]
                for m in re.finditer(re.escape(stem), text))
                or any(re.search(pattern, text) for pattern in rule["identifier_patterns"])):
            found.add(kind)
    if any(mixed_script_words(text)):
        found.add("mixed_script_word")
    return found


def split_units(paragraph):
    start = i = 0
    while i < len(paragraph):
        if paragraph[i] in ".!?":
            end = i + 1
            while end < len(paragraph) and (paragraph[end] in "\"'"
                    or unicodedata.category(paragraph[end]) in {"Pe", "Pf"}):
                end += 1
            if end == len(paragraph) or paragraph[end].isspace():
                yield paragraph[start:end].strip()
                start = end
                i = end - 1
        i += 1
    if paragraph[start:].strip():
        yield paragraph[start:].strip()


def paragraphs(text, file):
    rows, lines, first_line = [], [], 0
    for number, line in enumerate(text.splitlines() + [""], 1):
        if line.strip():
            if not lines:
                first_line = number
            lines.append(line.strip())
        elif lines:
            paragraph = " ".join(lines)
            rows.append({"file": str(file), "paragraph": len(rows) + 1,
                         "first_line": first_line, "text": paragraph,
                         "units": list(split_units(paragraph))})
            lines = []
    return rows


def read_registry(inputs, path):
    payload = inputs.json(path, "registry")
    require(isinstance(payload, dict) and set(payload) == {"schema_version", "entries"}
            and payload["schema_version"] == FACTS_VERSION
            and isinstance(payload["entries"], list), "invalid_registry")
    entries, ids = [], set()
    fields = {"id", "category", "statement", "evidence", "attested_by", "attested_at"}
    for entry in payload["entries"]:
        require(isinstance(entry, dict) and set(entry) == fields, "invalid_registry_entry")
        require(nonempty(entry["id"]) and entry["id"] not in ids, "invalid_or_duplicate_registry_id")
        ids.add(entry["id"])
        require(isinstance(entry["category"], str) and entry["category"] in CATEGORIES
                and nonempty(entry["statement"]), "invalid_registry_statement")
        statement = match_text(entry["statement"])
        require(len(statement.split()) >= 3, "registry_statement_too_short")
        require(nonempty(entry["attested_by"]) and timestamp(entry["attested_at"]),
                "registry_owner_attestation_required")
        evidence = entry["evidence"]
        require(isinstance(evidence, dict) and set(evidence) == {"path", "sha256"}
                and nonempty(evidence["path"]) and isinstance(evidence["sha256"], str)
                and SHA.fullmatch(evidence["sha256"]), "invalid_registry_evidence")
        require(digest(inputs.read(Path(path).parent / evidence["path"], "evidence"))
                == evidence["sha256"], "registry_evidence_hash_mismatch")
        entries.append((entry["id"], statement))
    return entries


def read_exemptions(inputs, path):
    if path is None:
        return {}
    payload = inputs.json(path, "exemptions")
    require(isinstance(payload, dict) and set(payload) == {"schema_version", "entries"}
            and payload["schema_version"] == EXEMPTIONS_VERSION
            and isinstance(payload["entries"], list), "invalid_exemptions")
    found = {}
    for index, entry in enumerate(payload["entries"], 1):
        require(isinstance(entry, dict)
                and set(entry) == {"unit_sha256", "reason", "reviewed_by", "attested_by", "attested_at"},
                "invalid_exemption")
        value = entry["unit_sha256"]
        require(isinstance(value, str) and SHA.fullmatch(value) and value not in found,
                "invalid_or_duplicate_exemption_hash")
        require(nonempty(entry["reason"]) and nonempty(entry["reviewed_by"])
                and nonempty(entry["attested_by"]) and timestamp(entry["attested_at"]),
                "exemption_owner_attestation_required")
        found[value] = index
    return found


def section_scope(inputs, headings_path, sections_path, paragraphs_, policy):
    declarations = []
    if sections_path is not None:
        payload = inputs.json(sections_path, "sections")
        require(isinstance(payload, dict) and set(payload) == {"schema_version", "sections"}
                and payload["schema_version"] == SECTIONS_VERSION
                and isinstance(payload["sections"], list), "invalid_sections")
        declarations = payload["sections"]
        require(all(nonempty(s) and match_text(s) for s in declarations)
                and len({match_text(s) for s in declarations}) == len(declarations),
                "invalid_or_duplicate_section")
    if headings_path is None:
        return set(), set(), []
    headings = inputs.json(headings_path, "headings")
    require(isinstance(headings, list), "invalid_headings")
    for heading in headings:
        require(isinstance(heading, dict) and set(heading) == {"level", "text"}
                and type(heading["level"]) is int and 1 <= heading["level"] <= 6
                and nonempty(heading["text"]) and match_text(heading["text"]), "invalid_heading")
    heading_counts = Counter(match_text(h["text"]) for h in headings)
    paragraph_counts = Counter(match_text(p["text"]) for p in paragraphs_)
    for key, count in heading_counts.items():
        # Too few paragraphs: a heading is missing from the text. Too many: a paragraph
        # repeats a heading's text and its position cannot be told apart.
        code = "heading_not_found" if paragraph_counts[key] < count else "heading_ambiguous"
        require(paragraph_counts[key] == count,
                f"{code}:heading_sha256={digest(key.encode('utf-8'))}"
                f":paragraphs={paragraph_counts[key]}:headings={count}")
    located, cursor = [], 0
    for heading in headings:
        key = match_text(heading["text"])
        position = next((i for i in range(cursor, len(paragraphs_))
                         if match_text(paragraphs_[i]["text"]) == key), None)
        require(position is not None, "heading_not_found")
        located.append((position, heading["level"], key))
        cursor = position + 1
    declared = {match_text(s) for s in declarations}
    errors = []
    if not declared <= {key for _, _, key in located}:
        errors.append("declared_world_fact_section_not_found")
    scoped = set()
    for n, (position, level, key) in enumerate(located):
        if any(word in key for word in policy["section_headings"]) and key not in declared:
            errors.append("undeclared_world_fact_section")
        if key in declared:
            end = next((pos for pos, other_level, _ in located[n + 1:] if other_level <= level),
                       len(paragraphs_))
            scoped.update(range(position + 1, end))
    heading_positions = {pos for pos, _, _ in located}
    return scoped - heading_positions, heading_positions, errors


def covering_entries(units, entries):
    """Equality of complete consecutive runs; never a substring test."""
    covered = {}
    by_statement = {}
    for entry_id, statement in entries:
        by_statement.setdefault(statement, entry_id)
    maximum = max((len(s) for s in by_statement), default=0)
    normalized = [match_text(unit) for unit in units]
    for start in range(len(units)):
        joined = ""
        for end in range(start, len(units)):
            joined = normalized[end] if end == start else joined + " " + normalized[end]
            if len(joined) > maximum:
                break
            if joined in by_statement:
                for i in range(start, end + 1):
                    covered.setdefault(i + 1, by_statement[joined])
    return covered


def read_model_sweep(inputs, path, files, units, author_vendor, result):
    payload = inputs.json(path, "model_sweep")
    require(isinstance(payload, dict)
            and set(payload) == {"schema_version", "manuscripts", "vendor", "sentences"}
            and payload["schema_version"] == SWEEP_VERSION, "invalid_model_sweep")
    if isinstance(payload["vendor"], str):
        result["model_sweep_vendor"] = payload["vendor"]
    require(nonempty(author_vendor) and nonempty(payload["vendor"]), "model_sweep_vendor_required")
    require(match_text(payload["vendor"]) != match_text(author_vendor), "model_sweep_same_vendor")
    require(isinstance(payload["manuscripts"], list), "invalid_model_sweep_manuscripts")
    bound = {}
    for item in payload["manuscripts"]:
        require(isinstance(item, dict) and set(item) == {"file", "sha256"}
                and nonempty(item["file"]) and isinstance(item["sha256"], str)
                and SHA.fullmatch(item["sha256"]), "invalid_model_sweep_binding")
        file = str((Path(path).parent / item["file"]).resolve())
        require(file not in bound, "duplicate_model_sweep_manuscript")
        bound[file] = item["sha256"]
    require(bound == {str(file): digest(inputs.data[file]) for file in files},
            "model_sweep_hash_mismatch")
    require(isinstance(payload["sentences"], list), "invalid_model_sweep_sentences")
    available = {(u["file"], u["paragraph"], u["unit_index"], u["unit_sha256"]) for u in units}
    listed, seen = {}, set()
    for row in payload["sentences"]:
        require(isinstance(row, dict)
                and set(row) == {"file", "paragraph", "unit_index", "unit_sha256", "pattern_class"}
                and nonempty(row["file"]) and type(row["paragraph"]) is int and row["paragraph"] >= 1
                and type(row["unit_index"]) is int and row["unit_index"] >= 1
                and isinstance(row["unit_sha256"], str) and SHA.fullmatch(row["unit_sha256"])
                and isinstance(row["pattern_class"], str) and row["pattern_class"] in CLASSES,
                "invalid_model_sweep_unit")
        key = (str((Path(path).parent / row["file"]).resolve()), row["paragraph"],
               row["unit_index"], row["unit_sha256"])
        require(key in available, "model_sweep_unit_not_found")
        require((*key, row["pattern_class"]) not in seen, "duplicate_model_sweep_unit_class")
        seen.add((*key, row["pattern_class"]))
        listed.setdefault(key, set()).add(row["pattern_class"])
    return listed


def empty_result(author_vendor):
    return {"schema_version": RESULT_VERSION, "inputs": [], "units": [],
              "counts": {"selected": 0, "triggered": 0, "in_section": 0, "model_listed": 0,
                         "covered": 0, "exempted": 0, "uncovered": 0},
              "author_vendor": author_vendor, "model_sweep_vendor": None,
              "sections": "unchecked", "model_sweep": "absent", "overall": "fail", "errors": []}


def check(registry, texts, *, headings=None, sections=None, exemptions=None, model_sweep=None,
          author_vendor=None, require_headings=False, require_model_sweep=False,
          listing=None, triggers_path=TRIGGERS_PATH):
    inputs = Inputs()
    result = empty_result(author_vendor)
    result["inputs"] = inputs.rows
    try:
        policy = read_triggers(inputs, triggers_path)  # Pinned policy is verified first.
        files = [Path(file).resolve() for file in texts]
        require(files and len(files) == len(set(files)), "text_files_must_be_nonempty_and_unique")
        # Bind every supplied input even when a subsequent semantic validation refuses it.
        for path, role in [(registry, "registry"), *((f, "text") for f in files),
                           (headings, "headings"), (sections, "sections"),
                           (exemptions, "exemptions"), (model_sweep, "model_sweep")]:
            if path is not None:
                inputs.read(path, role)
        require(not require_headings or headings is not None, "headings_required")
        require(not require_model_sweep or model_sweep is not None, "model_sweep_required")
        entries = read_registry(inputs, registry)
        exempt = read_exemptions(inputs, exemptions)
        paras = []
        for file in files:
            paras.extend(paragraphs(inputs.data[file].decode("utf-8"), file))
        scoped, _, errors = section_scope(inputs, headings, sections, paras, policy)
        result["errors"].extend(errors)
        if headings is not None:
            result["sections"] = "checked"
        units, raw = [], {}
        for position, para in enumerate(paras):
            covering = covering_entries(para["units"], entries)
            for index, text in enumerate(para["units"], 1):
                row = {k: para[k] for k in ("file", "paragraph", "first_line")}
                row.update(unit_index=index, unit_sha256=unit_hash(text),
                           classes=sorted(trigger_classes(text, policy)), in_section=position in scoped,
                           model_classes=[], status="uncovered", registry_entry=None, exemption=None)
                if index in covering:
                    row.update(status="covered", registry_entry=covering[index])
                elif row["unit_sha256"] in exempt:
                    row.update(status="exempted", exemption=exempt[row["unit_sha256"]])
                units.append(row)
                raw[(row["file"], row["paragraph"], index)] = text
        if model_sweep is not None:
            listed = read_model_sweep(inputs, model_sweep, files, units, author_vendor, result)
            for row in units:
                key = (row["file"], row["paragraph"], row["unit_index"], row["unit_sha256"])
                row["model_classes"] = sorted(listed.get(key, set()))
            result["model_sweep"] = "consumed"
        for row in units:
            if not (row["classes"] or row["in_section"] or row["model_classes"]):
                continue
            result["units"].append(row)
            counts = result["counts"]
            counts["selected"] += 1
            counts["triggered"] += bool(row["classes"])
            counts["in_section"] += row["in_section"]
            counts["model_listed"] += bool(row["model_classes"])
            counts[row["status"]] += 1
            if row["status"] == "uncovered" and listing is not None:
                listing(f"{row['file']}: paragraph={row['paragraph']} first_line={row['first_line']} "
                        f"unit={row['unit_index']} uncovered: "
                        + raw[(row["file"], row["paragraph"], row["unit_index"])])
        if not result["errors"] and not result["counts"]["uncovered"]:
            result["overall"] = ("pass" if headings is not None and model_sweep is not None
                                 else "advisory_pass")
    except Refusal as error:
        result["errors"].append(str(error))
    except UnicodeError:
        result["errors"].append("text_not_utf8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    hasher = commands.add_parser("unit-hash")
    hasher.add_argument("--text-string", required=True)
    checker = commands.add_parser("check")
    checker.add_argument("--registry", required=True)
    checker.add_argument("--text", action="append", required=True)
    for option in ("headings", "sections", "exemptions", "model-sweep", "author-vendor"):
        checker.add_argument("--" + option)
    for option in ("require-headings", "require-model-sweep", "allow-advisory"):
        checker.add_argument("--" + option, action="store_true")
    checker.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "unit-hash":
        print(unit_hash(args.text_string))
        return 0
    output = Path(args.out)
    result = empty_result(args.author_vendor)
    try:
        resolved_output = output.resolve()
        input_paths = [args.registry, *args.text, args.headings, args.sections, args.exemptions,
                       args.model_sweep, TRIGGERS_PATH, TRIGGERS_PATH.with_name("manifest.json")]
        require(resolved_output not in {Path(path).resolve() for path in input_paths
                                        if path is not None}, "output_would_overwrite_input")
        require(not output.exists() and not output.is_symlink(), "out_exists")
        result = check(args.registry, args.text, headings=args.headings, sections=args.sections,
                       exemptions=args.exemptions, model_sweep=args.model_sweep,
                       author_vendor=args.author_vendor, require_headings=args.require_headings,
                       require_model_sweep=args.require_model_sweep, listing=print)
        require(resolved_output not in {Path(row["file"]) for row in result["inputs"]},
                "output_would_overwrite_input")
    except Refusal as error:
        print(str(error))
        return 1
    except Exception as error:
        result["overall"] = "fail"
        result["errors"].append(f"internal_error:{type(error).__name__}")
    try:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    except FileExistsError:
        print("out_exists")
        return 1
    except OSError:
        print("output_unwritable")
        return 1
    for error in result["errors"]:
        print(error)
    print(result["overall"])
    return 0 if result["overall"] == "pass" or (result["overall"] == "advisory_pass" and args.allow_advisory) else 1


if __name__ == "__main__":
    raise SystemExit(main())
