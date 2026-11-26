#!/usr/bin/env python3
"""Private, append-only owner interface. No model calls and no network adapters."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / 'contracts' / 'owner'
SCHEMAS = ROOT / 'contracts' / 'schemas'
PROJECT = re.compile(r'^[a-z][a-z0-9_-]{1,39}$')
SAFE_ID = re.compile(r'^[a-z0-9_-]+$')
HASH = re.compile(r'^[a-f0-9]{64}$')
DISPOSITIONS = {'commit': 'committed', 'park': 'parked', 'stop': 'stopped'}
MULTILINE_FIELDS = {'consequence', 'reason', 'statement', 'decision', 'text', 'summary',
                    'what_would_change_it', 'note', 'change', 'consequence_for_results',
                    'why', 'access_needed', 'purpose', 'owner_checks'}
RENDER_PHRASES = ("No effect on the project's disposition", 'Owner action required:',
                  *(f'Effect on the project: {value}' for value in DISPOSITIONS.values()),
                  '# Decision needed', '## Class', '## Options', '## Recommendation',
                  '## Evidence', '## Default', '## How to answer', '# Owner brief',
                  '## Decisions waiting for the owner', '## Decided by the Principal in the period',
                  '## Owner decisions recorded in the period', '## Defaults applied in the period',
                  '## Latest triage recommendations in the period', '## Project',
                  '## Refused questions', '## Invalid snapshots', '## Failed notifications')


class Refusal(ValueError):
    pass


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=lambda s: fail('invalid_json:' + s))


def fail(reason):
    raise Refusal(reason)


def validate_text(value, where, field=''):
    """Validate all nested strings; only explicitly designated prose can span lines."""
    if isinstance(value, dict):
        for key, child in value.items():
            validate_text(key, where + '.key')
            validate_text(child, where + '.' + key, key)
    elif isinstance(value, list):
        for child in value:
            validate_text(child, where + '[]', field)
    elif isinstance(value, str):
        multiline = field in MULTILINE_FIELDS
        if any((unicodedata.category(c).startswith('C') or c in '\u2028\u2029')
               and not (multiline and c == '\n') for c in value):
            fail('text_structure_invalid:' + where)
        # Also as rendered: field_text collapses each line's whitespace (no-break spaces too).
        rendered = [' '.join(line.split()) for line in value.splitlines()]
        if any(phrase in text for phrase in RENDER_PHRASES for text in [value] + rendered):
            fail('text_structure_invalid:' + where)
        if any(line.lstrip().startswith('#') or re.fullmatch(r'[=-]+', line.strip())
               for line in value.splitlines()):
            fail('text_structure_invalid:' + where)


def field_text(label, value):
    # Even previously planted ledger text cannot start its own Markdown line.
    lines = [' '.join(line.split()) for line in str(value).splitlines()] or ['']
    return label + lines[0] + ''.join('\n    Continued: ' + line for line in lines[1:])


def option_text(option):
    effect = ('Effect on the project: ' + option['effect']['disposition'] if 'effect' in option
              else "No effect on the project's disposition")
    action = 'yes' if option['owner_action_required'] else 'no'
    return ('- Option: ' + option['id'] + ' | ' + effect + ' | Owner action required: ' + action
            + '\n' + field_text('  Label: ', option['label'])
            + '\n' + field_text('  Consequence: ', option['consequence']))


def moment(value=None):
    value = value or datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    try:
        parsed = datetime.strptime(value, '%Y-%m-%dT%H:%M:%SZ')
        if parsed.strftime('%Y-%m-%dT%H:%M:%SZ') != value:
            raise ValueError(value)
    except (ValueError, TypeError):
        fail('as_of_invalid')
    return value


def day(value):
    try:
        result = date.fromisoformat(value)
        if result.isoformat() != value:
            raise ValueError(value)
        return result
    except (ValueError, TypeError):
        fail('date_invalid')


def project_id(value, nullable=False):
    if value is None and nullable:
        return
    if not isinstance(value, str) or not PROJECT.fullmatch(value):
        fail('project_id_invalid')


def schema_validate(value, schema, where='value'):
    """Validate the deliberately small JSON Schema vocabulary used by this module."""
    if 'oneOf' in schema:
        matches = 0
        for variant in schema['oneOf']:
            try:
                schema_validate(value, variant, where)
                matches += 1
            except Refusal:
                pass
        if matches != 1:
            fail(where + ':oneOf')
    if 'not' in schema:
        try:
            schema_validate(value, schema['not'], where)
        except Refusal:
            pass
        else:
            fail(where + ':not')
    if 'const' in schema and value != schema['const']:
        fail(where + ':const')
    if 'enum' in schema and value not in schema['enum']:
        fail(where + ':enum')
    types = {'object': dict, 'array': list, 'string': str, 'boolean': bool,
             'integer': int, 'number': (int, float), 'null': type(None)}
    expected = schema.get('type', [])
    expected = [expected] if isinstance(expected, str) else expected
    if expected and not any(isinstance(value, types[t]) and not (t in ('integer', 'number') and isinstance(value, bool)) for t in expected):
        fail(where + ':type')
    if isinstance(value, dict):
        if any(k not in value for k in schema.get('required', [])):
            fail(where + ':required')
        props = schema.get('properties', {})
        for key, item in value.items():
            if key in props:
                schema_validate(item, props[key], where + '.' + key)
            elif schema.get('additionalProperties') is False:
                fail(where + ':extra:' + key)
    if isinstance(value, list):
        if not schema.get('minItems', 0) <= len(value) <= schema.get('maxItems', len(value)):
            fail(where + ':items')
        for item in value:
            schema_validate(item, schema.get('items', {}), where + '[]')
    if isinstance(value, str):
        if (len(value) < schema.get('minLength', 0) or len(value) > schema.get('maxLength', len(value))
                or ('pattern' in schema and not re.search(schema['pattern'], value))):
            fail(where + ':string')
    if type(value) in (int, float) and value < schema.get('minimum', value):
        fail(where + ':minimum')


def verify_contracts():
    names = ('question_classes.json', 'policy.json', 'MEMO_TEMPLATE.md', 'TRIAGE_INSTRUCTIONS.md')
    try:
        manifest = load(CONTRACTS / 'manifest.json')['sha256']
    except (OSError, ValueError, KeyError, TypeError):
        fail('manifest_mismatch:manifest.json')
    for name in names:
        try:
            good = digest((CONTRACTS / name).read_bytes()) == manifest[name]
        except (OSError, KeyError, TypeError):
            good = False
        if not good:
            fail('manifest_mismatch:' + name)
    return load(CONTRACTS / 'policy.json'), load(CONTRACTS / 'question_classes.json')


def home_path(value):
    value = value or os.environ.get('SWARM_PORTFOLIO_HOME')
    if not value:
        fail('portfolio_home_not_configured')
    home = Path(value).resolve()
    if not home.is_dir():
        fail('portfolio_home_missing')
    if any(os.path.lexists(p / '.git') for p in (home, *home.parents)):
        fail('portfolio_home_in_git_worktree')
    if home.stat().st_mode & 0o077:
        fail('portfolio_home_permissions')
    return home


def store_path(home, relative, create=False):
    parts = Path(relative).parts
    if not parts or any(p in ('..', '/') for p in parts):
        fail('store_path_invalid')
    path = home
    target = home / 'owner' / relative
    for part in ('owner', *parts):
        path = path / part
        if path.is_symlink():
            fail('private_store_symlink')
        if os.path.lexists(path / '.git'):
            fail('portfolio_home_in_git_worktree')
        if path.exists() and (path.stat().st_mode & 0o077 or (path.is_file() and path.stat().st_nlink != 1)):
            fail('private_store_permissions')
        if path != target and not path.exists() and create:
            path.mkdir(mode=0o700)
    return path


def write_once(home, relative, data):
    path = store_path(home, relative, True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        if path.read_bytes() != data:
            fail('immutable_artifact_exists:' + str(path))
        return path
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return path


def file_ref(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': digest(path.read_bytes())}


def verify_ref(ref, reason='evidence_hash_mismatch'):
    try:
        if not isinstance(ref['path'], str) or not HASH.fullmatch(ref['sha256']) or digest(Path(ref['path']).read_bytes()) != ref['sha256']:
            fail(reason)
    except (OSError, KeyError, TypeError):
        fail(reason)


def fact_ref(home, project, source):
    """Fact source paths are relative to the registered project, never to cwd."""
    try:
        path = Path(source['path'])
        if not path.is_absolute():
            registry = home / 'portfolio' / 'registry.jsonl'
            if registry.parent.is_symlink() or registry.is_symlink():
                fail('evidence_hash_mismatch')
            roots = [r['path'] for r in map(json.loads, registry.read_text().splitlines())
                     if r['event'] == 'registered' and r['project_id'] == project]
            root = Path(roots[-1])
            if not root.is_absolute():
                fail('evidence_hash_mismatch')
            path = (root / path).resolve()
            if not path.is_relative_to(root.resolve()):
                fail('evidence_hash_mismatch')
        ref = dict(source, path=str(path))
        verify_ref(ref)
        return ref
    except (OSError, KeyError, TypeError, IndexError, ValueError):
        fail('evidence_hash_mismatch')


def verify_rule_ref(home, project, source, facts):
    # A source in force binds both the project's root and the recorded digest.
    for fact in facts.get(project, []):
        for recorded in fact['sources']:
            if recorded['sha256'] == source.get('sha256'):
                resolved = fact_ref(home, project, recorded)
                if source.get('path') in (recorded['path'], resolved['path']):
                    verify_ref(dict(source, path=resolved['path']))
                    return
    verify_ref(source)


def append_json(home, relative, value):
    path = store_path(home, relative, True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    data = json.dumps(value, sort_keys=True, allow_nan=False) + '\n'
    with os.fdopen(fd, 'a', encoding='utf-8') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return {'path': str(path), 'sha256': digest(data.encode())}


@contextmanager
def locked(home):
    path = store_path(home, 'journal.lock', True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'a') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


def entry_hash(entry):
    return digest(encoded({k: v for k, v in entry.items() if k != 'sha256'}))


def ledger(home, strict=True):
    path = store_path(home, 'ledger.jsonl')
    rows, errors, previous, seen = [], [], None, set()
    schema = load(SCHEMAS / 'owner_ledger_v1.json')
    if not path.exists():
        return rows, errors
    for index, line in enumerate(path.read_text().splitlines(), 1):
        label = 'line:' + str(index)
        row = None
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                fail('ledger_entry_not_object')
            label = str(row.get('id', label))
            schema_validate(row, schema, label)
            if row['id'] in seen:
                fail('duplicate_id')
            if row['sha256'] != entry_hash(row):
                fail('entry_hash_mismatch')
            if row['previous_sha256'] != previous:
                fail('journal_chain_mismatch')
            moment(row['as_of'])
        except (Refusal, ValueError, TypeError, KeyError) as exc:
            errors.append(label + ':' + str(exc))
            if strict:
                fail(errors[-1])
            if not isinstance(row, dict):
                continue
        rows.append(row)
        if isinstance(row.get('id'), str):
            seen.add(row['id'])
        previous = row.get('sha256')
    return rows, errors


def append_entry(home, rows, stamp, kind, **fields):
    row = dict(schema_version='research_swarm.owner_ledger.v1', entry_type=kind,
               id=kind.replace('_', '-') + '-' + str(len(rows) + 1).zfill(6), as_of=stamp,
               previous_sha256=rows[-1]['sha256'] if rows else None, **fields)
    row['sha256'] = entry_hash(row)
    schema_validate(row, load(SCHEMAS / 'owner_ledger_v1.json'), row['id'])
    append_json(home, 'ledger.jsonl', row)
    rows.append(row)
    return row


def view_rows(rows, stamp):
    return [r for r in rows if r['as_of'] <= stamp]


def questions(rows, include_defaulted=False):
    closed = {r['question_id'] for r in rows if r['entry_type'] == 'owner_decision' and 'question_id' in r}
    if not include_defaulted:
        closed |= {r['question_id'] for r in rows if r['entry_type'] == 'default_applied'}
    return [r for r in rows if r['entry_type'] == 'question' and r['id'] not in closed]


def disposition(rows, project):
    found = [r for r in rows if r['entry_type'] == 'owner_decision' and r['project_id'] == project and 'effect' in r]
    latest = max(enumerate(found), key=lambda item: (item[1]['as_of'], item[0]))[1] if found else None
    return latest['effect']['disposition'] if latest else 'unrecorded'


def snapshot_shape(data, path):
    if not isinstance(data, dict) or set(data) != {'schema_version', 'project_id', 'producer', 'as_of', 'facts'}:
        fail('snapshot_shape')
    if data['schema_version'] != 'research_swarm.portfolio_facts.v1':
        fail('snapshot_schema_version')
    project_id(data['project_id'])
    moment(data['as_of'])
    if path.parent.name != data['project_id'] or not re.fullmatch(r'\d{8}T\d{6}Z', path.stem):
        fail('snapshot_path')
    try:
        datetime.strptime(path.stem, '%Y%m%dT%H%M%SZ')
    except ValueError:
        fail('snapshot_path')
    producer = data['producer']
    if not isinstance(producer, str) or not producer or ':' in producer or not isinstance(data['facts'], list):
        fail('snapshot_producer_or_facts')
    seen = set()
    for fact in data['facts']:
        if not isinstance(fact, dict) or not {'id', 'kind', 'status', 'value', 'sources'} <= set(fact) or set(fact) - {'id', 'kind', 'status', 'value', 'sources', 'reason'}:
            fail('fact_shape')
        if not isinstance(fact['kind'], str) or not fact['kind'] or not isinstance(fact['id'], str) or not re.fullmatch(re.escape(producer) + ':' + re.escape(fact['kind']) + r'(?::.+)?', fact['id']) or fact['id'] in seen:
            fail('fact_id')
        seen.add(fact['id'])
        if fact['status'] not in ('recorded', 'unknown') or not isinstance(fact['sources'], list):
            fail('fact_status_or_sources')
        if fact['status'] == 'unknown' and (fact['value'] is not None or not isinstance(fact.get('reason'), str) or not fact['reason'].strip()):
            fail('unknown_fact_shape')
        for source in fact['sources']:
            if not isinstance(source, dict) or set(source) != {'path', 'sha256'} or not isinstance(source['path'], str) or not isinstance(source['sha256'], str) or not HASH.fullmatch(source['sha256']):
                fail('fact_source_shape')


def facts_at(home, stamp, policy, snapshots=None):
    selected, invalid = {}, []
    for path in sorted(home.glob('*/facts/*/*.json')):
        try:
            # Check every component without following a planted module/facts link.
            cursor = home
            for part in path.relative_to(home).parts:
                cursor = cursor / part
                if cursor.is_symlink():
                    fail('snapshot_symlink')
            raw = path.read_bytes()
            data = json.loads(raw, parse_constant=lambda value: fail('invalid_json:' + value))
            snapshot_shape(data, path)
            if data['as_of'] > stamp:
                continue
            key = (data['project_id'], data['producer'])
            candidate = (data['as_of'], path.name, str(path), data, digest(raw))
            if key not in selected or candidate[:3] > selected[key][:3]:
                selected[key] = candidate
        except (OSError, ValueError, TypeError, KeyError) as exc:
            invalid.append({'path': str(path), 'sha256': digest(path.read_bytes()) if path.is_file() else None, 'reason': str(exc)})
    projects = {}
    now = datetime.strptime(stamp, '%Y-%m-%dT%H:%M:%SZ')
    for (project, _), (when, _, path, data, sha) in sorted(selected.items()):
        age = (now - datetime.strptime(when, '%Y-%m-%dT%H:%M:%SZ')).total_seconds() / 86400
        facts = projects.setdefault(project, [])
        if snapshots is not None:
            candidate = {'path': path, 'sha256': sha, 'as_of': when, 'fact_id': None}
            if project not in snapshots or (when, Path(path).name, path) > (snapshots[project]['as_of'], Path(snapshots[project]['path']).name, snapshots[project]['path']):
                snapshots[project] = candidate
        for fact in data['facts']:
            facts.append(dict(fact, reference=project + '/' + fact['id'], snapshot={'path': path, 'sha256': sha, 'as_of': when}, age_days=age, stale=age > policy['max_fact_age_days']))
    return projects, invalid


def complete_facts(facts, policy):
    result = list(facts)
    for kind in policy['triage_required_kinds']:
        if not any(f['kind'] == kind for f in facts):
            result.append({'kind': kind, 'status': 'unknown', 'value': None, 'reason': 'no_fact_recorded', 'reference': None, 'sources': []})
    return result


def principal(by, policy, reason):
    if by != {'role': policy['principal_role'], 'family': policy['principal_family']}:
        fail(reason)


def validate_evidence(evidence, facts):
    if not isinstance(evidence, list) or not evidence:
        fail('evidence_missing')
    known = {f['reference'] for ff in facts.values() for f in ff}
    for item in evidence:
        if not isinstance(item, dict) or not isinstance(item.get('statement'), str) or not item['statement'].strip():
            fail('evidence_missing')
        if 'fact_ref' in item:
            if not isinstance(item['fact_ref'], str) or item['fact_ref'] not in known:
                fail('evidence_unknown_fact')
        else:
            verify_ref(item)


def memo_text(question, qid):
    return (CONTRACTS / 'MEMO_TEMPLATE.md').read_text().format(
        decision_needed=field_text('Decision: ', question['decision_needed']), question_class=field_text('Class: ', question['class']),
        project=field_text('', question['project_id'] or 'portfolio'), class_fields=field_text('Class fields: ', json.dumps(question['class_fields'], sort_keys=True)),
        options='\n'.join(option_text(o) for o in question['options']),
        recommendation=field_text('Recommendation: ', '{option_id}: {reason} (principal/{family})'.format(**question['recommendation'], **question['recommendation']['by'])),
        evidence='\n'.join(field_text('- Evidence: ', e['statement'] + ' [' + (e['fact_ref'] if 'fact_ref' in e else e['path'] + ' sha256:' + e['sha256']) + ']') for e in question['evidence']),
        default=field_text('Default: ', '{option_id} on {applies_on}: {what_happens}'.format(**question['default'])),
        blocking=field_text('', question['blocking']),
        how_to_answer=('Record your chosen option using decide and your own words or a direct terminal session.\n'
                       'Record fields: entry_type owner_decision; decided_by owner; owner your supplied name; '
                       'question_id ' + field_text('', qid) + '; project_id ' + field_text('', question['project_id']) + '; option_id your choice; effect only as shown above.\n'
                       'Record capture: interactive_terminal or transcribed with statement path and sha256; note your supplied words; '
                       'default_was_applied says whether the default already ran.\n'
                       'Memo integrity: memo_sha256 binds this memo; a changed memo refuses the answer.\n'
                       'Journal provenance: schema_version, id, as_of, sha256, previous_sha256 identify and hash the entry.'))


def validate_question(home, q, rows, facts, classes, policy, qid):
    if not isinstance(q, dict) or not q.get('class'):
        fail('class_missing')
    if not isinstance(q['class'], str) or q['class'] not in classes:
        fail('class_not_permitted')
    fields = q.get('class_fields', {})
    for field in classes[q['class']]['class_fields']:
        if not isinstance(fields, dict) or field not in fields or (fields[field] is None and field != 'decision_rule'):
            fail('class_fields_missing:' + field)
    project_id(q.get('project_id'), True)
    if set(fields) != set(classes[q['class']]['class_fields']):
        fail('class_fields_invalid:unexpected_field')
    for field in classes[q['class']]['class_fields']:
        if field in ('amount', 'content', 'lock', 'release', 'rule_search', 'decision_rule', 'owner_checks'):
            continue
        if not isinstance(fields[field], str) or not fields[field].strip():
            fail('class_fields_invalid:' + field)
    if 'owner_checks' in fields:
        checks = fields['owner_checks']
        if not ((isinstance(checks, str) and checks.strip()) or
                (isinstance(checks, list) and checks and all(isinstance(v, str) and v.strip() for v in checks))):
            fail('class_fields_invalid:owner_checks')
    if q['class'] == 'direction_choice':
        if fields['decision_rule'] is not None:
            fail('decision_rule_on_record')
        if not isinstance(fields['rule_search'], list):
            fail('class_fields_invalid:rule_search')
        searched = {s.get('sha256') for s in fields['rule_search'] if isinstance(s, dict)}
        for fact in facts.get(q.get('project_id'), []):
            if fact['kind'] == 'design_lock' and fact['status'] == 'recorded' and isinstance(fact['value'], dict) and fact['value'].get('present') is True:
                if not fact['sources'] or any(s['sha256'] not in searched for s in fact['sources']):
                    fail('design_lock_not_searched')
        if not fields['rule_search']:
            fail('rule_search_empty')
        for source in fields['rule_search']:
            if not isinstance(source, dict):
                fail('class_fields_invalid:rule_search')
            verify_rule_ref(home, q.get('project_id'), source, facts)
            if not isinstance(source.get('looked_for'), str) or not source['looked_for'].strip():
                fail('class_fields_invalid:rule_search')
    for field in ('content', 'lock', 'release'):
        if field in fields:
            verify_ref(fields[field])
    if not isinstance(q.get('options'), list) or len(q['options']) < 2:
        fail('too_few_options')
    options = {o.get('id'): o for o in q['options'] if isinstance(o, dict) and isinstance(o.get('id'), str)}
    if len(options) != len(q['options']):
        fail('options_invalid')
    rec = q.get('recommendation', {})
    if not isinstance(rec, dict) or not isinstance(rec.get('option_id'), str) or rec['option_id'] not in options:
        fail('recommendation_unknown_option')
    principal(rec.get('by'), policy, 'recommender_not_principal')
    default = q.get('default')
    if not isinstance(default, dict) or not isinstance(default.get('option_id'), str) or default['option_id'] not in options or not default.get('what_happens'):
        fail('default_missing')
    if not default.get('applies_on'):
        fail('default_date_missing')
    day(default['applies_on'])
    default_option = options[default['option_id']]
    if default_option.get('owner_action_required') is not False or 'effect' in default_option:
        fail('default_requires_owner')
    if any('effect' in o for o in q['options']) and (q['class'] != 'direction_choice' or q.get('project_id') is None):
        fail('effect_not_permitted')
    validate_evidence(q.get('evidence'), facts)
    schema = load(SCHEMAS / 'owner_ledger_v1.json')['oneOf'][0]['properties']['question']
    schema_validate(q, schema, 'question_invalid')
    for field, value in fields.items():
        if field != 'decision_rule' and isinstance(value, str) and not value.strip():
            fail('class_fields_invalid:' + field)
    if q['class'] == 'payment' and (type(fields['amount']) not in (int, float) or fields['amount'] < 0):
        fail('class_fields_invalid:amount')
    validate_text(q, 'question')
    # The fixed headings are structural; user text cannot inject another heading.
    text = memo_text(q, qid)
    headings = [line for line in text.splitlines() if line.startswith('#')]
    expected = [line for line in (CONTRACTS / 'MEMO_TEMPLATE.md').read_text().splitlines() if line.startswith('#')]
    if len(text) > policy['memo_max_chars'] or len(text.splitlines()) > policy['memo_max_lines']:
        fail('memo_too_long')
    if headings != expected or '\n' in q['decision_needed']:
        fail('memo_shape_invalid')
    key = lambda question: (question['class'], question['project_id'], ' '.join(question['decision_needed'].split()))
    if any(key(r['question']) == key(q) for r in questions(rows)):
        fail('duplicate_open_question')
    return text


def sink_config(home):
    path = store_path(home, 'config.json')
    config = load(path) if path.exists() else {}
    if not isinstance(config, dict):
        fail('sink_config_invalid')
    sink = config.get('sink', {'type': 'file'})
    if not isinstance(sink, dict) or sink.get('type') not in ('file', 'command'):
        fail('sink_type_not_permitted')
    if config.get('payload', 'pointer') not in ('pointer', 'full'):
        fail('sink_payload_invalid')
    if sink['type'] == 'command' and (not isinstance(sink.get('argv'), list) or not sink['argv'] or not all(isinstance(v, str) and v for v in sink['argv'])):
        fail('sink_argv_invalid')
    if sink['type'] == 'command' and not Path(sink['argv'][0]).is_absolute():
        fail('sink_argv_invalid')
    return config


def file_sink(payload):
    return 'written:file'


def command_sink(payload, config):
    try:
        result = subprocess.run(config['argv'], input=json.dumps(payload, sort_keys=True), text=True,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, shell=False)
        return 'command_exit_0' if result.returncode == 0 else 'failed:command_exit_' + str(result.returncode)
    except subprocess.TimeoutExpired:
        return 'failed:timeout'
    except (OSError, ValueError) as exc:
        return 'failed:' + type(exc).__name__


def notify(home, rows, stamp, kind, about_id, config):
    if kind == 'question':
        row = next((r for r in rows if r['entry_type'] == 'question' and r['id'] == about_id), None)
        if row is None:
            fail('notification_target_unknown')
        q = row['question']
        values = (q['class'], q['project_id'], q['default']['applies_on'], row['memo']['path'], q['decision_needed'])
    elif kind == 'brief':
        row = next((r for r in rows if r['entry_type'] == 'brief_generated' and r['brief_id'] == about_id), None)
        if row is None:
            fail('notification_target_unknown')
        values = (None, None, None, row['brief']['path'], 'Review the recorded portfolio brief.')
    else:
        fail('notification_kind_not_permitted')
    nid = 'notification-' + str(len(rows) + 1).zfill(6)
    payload = dict(notification_id=nid, about_kind=kind, about_id=about_id,
                   **dict(zip(('class', 'project_id', 'default_date', 'local_path'), values[:4])))
    if config.get('payload', 'pointer') == 'full':
        payload['decision_needed'] = values[4]
        if kind == 'question':
            payload['options'] = [option_text(o) for o in q['options']]
    sink = config.get('sink', {'type': 'file'})
    # The outbox always receives the exact payload, even when the command fails.
    outbox = append_json(home, 'outbox.jsonl', payload)
    adapter = file_sink if sink['type'] == 'file' else lambda value: command_sink(value, sink)
    result = adapter(payload)
    return append_entry(home, rows, stamp, 'notification', notification_id=nid,
                        about_kind=kind, about_id=about_id, payload=payload, result=result, outbox=outbox)


def ask(home, rows, stamp, q, facts, classes, policy, config):
    qid = 'question-' + str(len(rows) + 1).zfill(6)
    try:
        text = validate_question(home, q, rows, facts, classes, policy, qid)
    except Refusal as exc:
        append_entry(home, rows, stamp, 'question_refused', submitted=q, reason=str(exc), route='principal')
        return None, str(exc)
    path = write_once(home, 'memos/' + qid + '.md', text.encode())
    entry = append_entry(home, rows, stamp, 'question', question=q, memo=file_ref(path),
                         question_sha256=digest(encoded(q)),
                         template_sha256=digest((CONTRACTS / 'MEMO_TEMPLATE.md').read_bytes()))
    notify(home, rows, stamp, 'question', entry['id'], config)
    return entry, None


def is_terminal():
    """Single replaceable tripwire, not an authentication mechanism."""
    return sys.stdin.isatty()


def capture_owner(home, rows, owner, transcription, config):
    if not isinstance(owner, str) or not owner.strip():
        fail('owner_name_missing')
    if config.get('owner_name') is not None and owner != config['owner_name']:
        fail('owner_name_mismatch')
    if transcription:
        data = Path(transcription).read_bytes()
        if not data.strip():
            fail('owner_statement_empty')
        path = write_once(home, 'statements/statement-' + str(len(rows) + 1).zfill(6) + '-' + digest(data)[:16] + '.txt', data)
        return {'mode': 'transcribed', 'statement': file_ref(path)}
    if is_terminal() and 'SWARM_ACTOR_SESSION' not in os.environ:
        return {'mode': 'interactive_terminal'}
    fail('owner_decision_capture_missing')


def triage_input(home, rows, stamp, facts, invalid, policy):
    tick = datetime.strptime(stamp, '%Y-%m-%dT%H:%M:%SZ')
    number = 1
    while True:
        rid = 'review-' + tick.strftime('%Y%m%dT%H%M%SZ').lower() + '-' + str(number).zfill(3)
        if not store_path(home, 'triage/' + rid).exists():
            break
        number += 1
    visible = view_rows(rows, stamp)
    projects = []
    for project, ff in sorted(facts.items()):
        projects.append({'project_id': project, 'facts': complete_facts(ff, policy),
                         'disposition': disposition(visible, project),
                         'open_questions': [dict(id=r['id'], question=r['question'], source={'ledger_sha256': r['sha256']}) for r in questions(visible) if r['question']['project_id'] == project]})
    data = dict(review_id=rid, as_of=stamp, policy=file_ref(CONTRACTS / 'policy.json'),
                projects=projects, invalid_snapshots=invalid)
    path = write_once(home, 'triage/' + rid + '/input.json', encoded(data))
    prompt = (CONTRACTS / 'TRIAGE_INSTRUCTIONS.md').read_text() + '\nInput sha256: ' + digest(path.read_bytes()) + '\n\n' + encoded(data).decode()
    write_once(home, 'triage/' + rid + '/prompt.md', prompt.encode())
    return path


def stored_review_input(home, rid):
    if not SAFE_ID.fullmatch(rid):
        fail('review_id_invalid')
    path = store_path(home, 'triage/' + rid + '/input.json')
    if not path.is_file():
        fail('review_input_unknown')
    return path, load(path)


def validate_review(home, review, rid, path, data, policy):
    if not isinstance(review, dict):
        fail('review_invalid:type')
    if review.get('input_sha256') != digest(path.read_bytes()):
        fail('input_sha256_mismatch')
    if review.get('review_id') != rid:
        fail('review_id_mismatch')
    principal(review.get('reviewer'), policy, 'reviewer_not_principal')
    projects = review.get('projects', [])
    if not isinstance(projects, list) or not all(isinstance(p, dict) for p in projects):
        fail('review_projects_invalid')
    ids = [p.get('project_id') for p in projects]
    if len(ids) != len(set(ids)):
        fail('duplicate_project')
    if set(ids) != {p['project_id'] for p in data['projects']}:
        fail('project_set_mismatch')
    ranks = [p.get('rank') for p in projects]
    if not all(type(r) is int for r in ranks) or sorted(ranks) != list(range(1, len(projects) + 1)):
        fail('ranks_invalid')
    known = {f['reference']: f for p in data['projects'] for f in p['facts'] if f['reference']}
    sources = {(s['path'], s['sha256']) for f in known.values() for s in f['sources']}
    sources.add((data['policy']['path'], data['policy']['sha256']))
    for project in projects:
        evidence = []
        for reason in project.get('reasons', []):
            if not reason.get('evidence'):
                fail('reason_evidence_missing')
            evidence.extend(reason['evidence'])
        basis = project.get('expected_value', {}).get('basis', [])
        if any(ref not in known for ref in [*evidence, *basis]):
            fail('review_unknown_fact')
        local_refs = {f['reference'] for p in data['projects'] if p['project_id'] == project['project_id'] for f in p['facts']}
        if project.get('recommendation') in ('park', 'stop') and not any(r in local_refs and known[r]['status'] == 'recorded' and not known[r]['stale'] for r in evidence):
            fail('park_stop_without_current_recorded_fact')
        rule = project.get('decision_rule')
        if rule is not None:
            try:
                verify_rule_ref(home, project['project_id'], rule,
                                {p['project_id']: p['facts'] for p in data['projects']})
            except Refusal:
                fail('decision_rule_hash_mismatch')
            if (rule['path'], rule['sha256']) not in sources:
                fail('decision_rule_not_in_input')
    if review.get('unrecorded_considerations'):
        fail('unrecorded_considerations_not_empty')
    schema_validate(review, load(SCHEMAS / 'triage_review_v1.json'), 'review_invalid')
    validate_text(review, 'triage_review')
    # A generated question uses what_would_change_it as an option consequence; refuse here,
    # before anything is recorded, what the question schema would refuse after.
    option = load(SCHEMAS / 'owner_ledger_v1.json')['oneOf'][0]['properties']['question']['properties']['options']['items']
    if any(len(p['what_would_change_it']) > option['properties']['consequence']['maxLength'] for p in projects):
        fail('review_invalid:what_would_change_it_too_long')


def review_question(home, project, input_project, data, stamp, policy):
    project_key = project['project_id']
    rule_search = [dict(data['policy'], looked_for='An existing rule deciding project disposition')]
    for fact in input_project['facts']:
        if fact['kind'] == 'design_lock' and fact['status'] == 'recorded' and isinstance(fact['value'], dict) and fact['value'].get('present') is True:
            # Resolution and hash verification happen at question intake so failure
            # is durably recorded as question_refused rather than escaping early.
            for source in fact['sources']:
                try:
                    source = fact_ref(home, project_key, source)
                except Refusal:
                    pass
                rule_search.append(dict(source, looked_for='A locked rule deciding project disposition'))
    evidence = [{'statement': reason['text'], 'fact_ref': ref} for reason in project['reasons'] for ref in reason['evidence']]
    return {'class': 'direction_choice', 'project_id': project_key,
            'decision_needed': 'Should project ' + project_key + ' adopt the recommendation to ' + project['recommendation'] + '?',
            'options': [{'id': 'keep', 'label': 'Keep ' + input_project['disposition'],
                         'consequence': 'No change is made.', 'owner_action_required': False},
                        {'id': 'adopt', 'label': 'Adopt ' + project['recommendation'],
                         'consequence': project['what_would_change_it'], 'owner_action_required': True,
                         'effect': {'disposition': DISPOSITIONS[project['recommendation']]}}],
            'recommendation': {'option_id': 'adopt', 'reason': project['expected_value']['summary'],
                               'by': {'role': policy['principal_role'], 'family': policy['principal_family']}},
            'evidence': evidence, 'default': {'option_id': 'keep', 'applies_on': (day(stamp[:10]) + timedelta(days=policy['triage_default_days'])).isoformat(), 'what_happens': 'The kernel makes no change.'},
            'blocking': 'none', 'class_fields': {'decision_rule': None, 'rule_search': rule_search},
            'raised_by': {'role': 'principal', 'family': policy['principal_family']}}


def record_triage(home, rows, stamp, rid, review_file, invocation, classes, policy, config):
    path, data = stored_review_input(home, rid)
    review = load(review_file)
    validate_review(home, review, rid, path, data, policy)
    if any(r['entry_type'] == 'triage_review' and r['review_id'] == rid for r in rows):
        fail('review_already_recorded')
    review_path = write_once(home, 'triage/' + rid + '/review.json', encoded(review))
    fields = dict(review_id=rid, input=file_ref(path), review=file_ref(review_path), projects=review['projects'],
                  review_origin='journaled_invocation' if invocation else 'supplied_file',
                  routed_to_program_rule=[{'project_id': p['project_id'], 'rule': p['decision_rule']} for p in review['projects'] if p['decision_rule'] is not None and DISPOSITIONS[p['recommendation']] != disposition(view_rows(rows, stamp), p['project_id'])])
    if invocation:
        copied = write_once(home, 'triage/' + rid + '/invocation.json', Path(invocation).read_bytes())
        fields['invocation_record'] = file_ref(copied)
    row = append_entry(home, rows, stamp, 'triage_review', **fields)
    input_projects = {p['project_id']: p for p in data['projects']}
    facts, _ = facts_at(home, stamp, policy)
    refused = []
    for project in sorted(review['projects'], key=lambda p: p['rank']):
        current = disposition(view_rows(rows, stamp), project['project_id'])
        if project['decision_rule'] is None and DISPOSITIONS[project['recommendation']] != current:
            ip = dict(input_projects[project['project_id']], disposition=current, facts=facts.get(project['project_id'], []))
            q = review_question(home, project, ip, data, stamp, policy)
            _, reason = ask(home, rows, stamp, q, facts, classes, policy, config)
            if reason:
                refused.append((rows[-1]['id'], project['project_id'], reason))
    return row, refused


def ledger_source(row):
    return {'ledger_sha256': row['sha256']}


def fact_source(fact):
    return dict(fact['snapshot'], fact_id=fact['id'])


def brief_data(home, rows, start, end, policy):
    first, last = start + 'T00:00:00Z', end + 'T23:59:59Z'
    visible = view_rows(rows, last)
    period = [r for r in visible if r['as_of'] >= first]
    snapshots = {}
    current, invalid = facts_at(home, last, policy, snapshots)
    before, _ = facts_at(home, first, policy)
    data = {'period': {'from': start, 'to': end}, 'waiting': [], 'principal_decisions': [],
            'owner_decisions': [], 'defaults': [], 'latest_triage': [], 'projects': [],
            'invalid_snapshots': invalid, 'failed_notifications': [], 'refused_questions': []}
    for row in questions(visible):
        q = row['question']
        data['waiting'].append({'id': row['id'], 'class': q['class'], 'project_id': q['project_id'],
                                'decision_needed': q['decision_needed'], 'default': q['default'],
                                'options': q['options'], 'memo': row['memo'], 'source': ledger_source(row)})
    for row in period:
        kind = row['entry_type']
        source = ledger_source(row)
        if kind == 'principal_decision':
            data['principal_decisions'].append({'decision': row['decision'], 'reason': row['reason'], 'project_id': row['project_id'], 'source': source})
        elif kind == 'owner_decision':
            data['owner_decisions'].append({k: v for k, v in dict(row, source=source).items() if k not in ('schema_version', 'sha256', 'previous_sha256')})
        elif kind == 'default_applied':
            data['defaults'].append({'question_id': row['question_id'], 'option_id': row['option_id'], 'as_of': row['as_of'], 'source': source})
        elif kind == 'notification' and row['result'].startswith('failed:'):
            data['failed_notifications'].append({'id': row['id'], 'result': row['result'], 'source': source})
        elif kind == 'question_refused':
            submitted = row['submitted'] if isinstance(row['submitted'], dict) else {}
            data['refused_questions'].append({'id': row['id'], 'project_id': submitted.get('project_id'),
                                             'reason': row['reason'], 'source': source})
    triages = [r for r in period if r['entry_type'] == 'triage_review']
    if triages:
        row = max(enumerate(triages), key=lambda item: (item[1]['as_of'], item[0]))[1]
        data['latest_triage'] = [{'review_id': row['review_id'], 'review_origin': row['review_origin'],
                                 'recommendations': sorted(row['projects'], key=lambda p: p['rank']), 'source': ledger_source(row)}]
    related = {}
    question_projects = {r['id']: r['question']['project_id'] for r in visible if r['entry_type'] == 'question'}
    for row in visible:
        ids = [row.get('project_id'), question_projects.get(row.get('question_id'))]
        if row['entry_type'] == 'question':
            ids.append(row['question']['project_id'])
        elif row['entry_type'] == 'question_refused' and isinstance(row['submitted'], dict):
            ids.append(row['submitted'].get('project_id'))
        elif row['entry_type'] == 'notification':
            ids.append(row['payload'].get('project_id'))
        elif row['entry_type'] == 'triage_review':
            ids.extend(p['project_id'] for p in row['projects'])
        for pid in {pid for pid in ids if isinstance(pid, str) and PROJECT.fullmatch(pid)}:
            related.setdefault(pid, []).append(row)
    project_ids = set(current) | set(related)
    for project in sorted(project_ids):
        ff = current.get(project, [])
        owner_rows = [r for r in visible if r['entry_type'] == 'owner_decision' and r['project_id'] == project and 'effect' in r]
        owner_row = max(enumerate(owner_rows), key=lambda item: (item[1]['as_of'], item[0]))[1] if owner_rows else None
        project_rows = related.get(project, [])
        latest = max(enumerate(project_rows), key=lambda item: (item[1]['as_of'], item[0]))[1] if project_rows else None
        anchor = ledger_source(latest) if latest else snapshots.get(project)
        block = {'project_id': project, 'disposition': disposition(visible, project), 'source': anchor,
                 'disposition_source': ledger_source(owner_row) if owner_row else None,
                 'facts': [], 'changed': [], 'not_recorded': []}
        for fact in complete_facts(ff, policy):
            source = fact_source(fact) if fact.get('reference') else anchor
            item = dict(fact, source=source)
            if fact['kind'] in policy['triage_required_kinds']:
                block['facts'].append(item)
            if fact['status'] == 'unknown':
                block['not_recorded'].append({'kind': fact['kind'], 'display': 'not recorded', 'reason': fact['reason'], 'source': source})
        old = {f['id']: f for f in before.get(project, [])}
        new = {f['id']: f for f in ff}
        for fid in sorted(set(old) | set(new)):
            a, b = old.get(fid), new.get(fid)
            if (a is None) != (b is None) or (a and b and (a['value'], a['status']) != (b['value'], b['status'])):
                block['changed'].append({'fact_id': fid, 'before': a, 'after': b,
                                         'source': fact_source(b or a), 'before_source': fact_source(a) if a else None})
        data['projects'].append(block)
    return data


def display_fact(fact):
    return 'not recorded' if fact['status'] == 'unknown' else json.dumps(fact['value'], sort_keys=True)


def render_brief(data):
    lines = ['# Owner brief', data['period']['from'] + ' to ' + data['period']['to'],
             '## Decisions waiting for the owner']
    for row in data['waiting']:
        default = row['default']
        lines.append(field_text('- Decision: ', '{class} | {project_id} | {decision_needed} Default: {option_id} on {applies_on}; {what_happens} Memo: {path}'.format(**row, **default, **row['memo'])))
        lines.extend(option_text(o) for o in row['options'])
    lines.append('## Decided by the Principal in the period')
    lines.extend(field_text('- Decision: ', r['decision'] + ' Reason: ' + r['reason']) for r in data['principal_decisions'])
    lines.append("## Owner decisions recorded in the period")
    lines.extend(field_text('- Owner: ', r['owner'] + ': ' + r.get('option_id', 'unprompted') + ' | ' + str(r['project_id']) + ' | ' + json.dumps(r.get('effect'), sort_keys=True) + ' | ledger sha256: ' + r['source']['ledger_sha256']) for r in data['owner_decisions'])
    lines.append('## Defaults applied in the period')
    lines.extend(field_text('- Default: ', r['question_id'] + ': ' + r['option_id'] + ' on ' + r['as_of'] + '; no disposition change.') for r in data['defaults'])
    lines.append('## Latest triage recommendations in the period')
    for review in data['latest_triage']:
        lines.append(field_text('Review ', review['review_id'] + ' | review_origin: ' + review['review_origin'] + ' | recommendations; see waiting and refused questions.'))
        lines.extend(field_text(str(p['rank']) + '. Project: ', p['project_id'] + ': recommendation ' + p['recommendation']) for p in review['recommendations'])
    for project in data['projects']:
        # Project ids are contract-validated; all other free text stays under labels.
        lines.extend([field_text('## Project ', project['project_id']), field_text('Disposition: ', project['disposition'])])
        lines.extend(field_text('- Fact: ', f['kind'] + ': ' + display_fact(f) + (' (stale)' if f.get('stale') else '')) for f in project['facts'])
        lines.append('What changed since the start:')
        for change in project['changed']:
            lines.append(field_text('- Fact: ', change['fact_id'] + ' changed: ' + (display_fact(change['before']) if change['before'] else 'not recorded') + ' -> ' + (display_fact(change['after']) if change['after'] else 'not recorded')))
        lines.append('What is not recorded:')
        lines.extend(field_text('- Fact: ', f['kind'] + ': not recorded (' + f['reason'] + ')') for f in project['not_recorded'])
    lines.append('## Refused questions')
    lines.extend(field_text('- Refused question: ', r['id'] + ' | ' + str(r['project_id']) + ' | ' + r['reason']) for r in data['refused_questions'])
    lines.append('## Invalid snapshots')
    lines.extend(field_text('- Snapshot: ', s['path'] + ': ' + s['reason']) for s in data['invalid_snapshots'])
    lines.append('## Failed notifications')
    lines.extend(field_text('- Notification: ', n['id'] + ': ' + n['result']) for n in data['failed_notifications'])
    return '\n'.join(lines) + '\n'


def status_view(rows, facts, invalid, policy, project=None):
    ids = set(facts)
    ids |= {r['project_id'] for r in rows if r['entry_type'] == 'owner_decision' and r['project_id']}
    ids |= {r['question']['project_id'] for r in questions(rows) if r['question']['project_id']}
    result = []
    for pid in sorted(ids):
        if project and pid != project:
            continue
        ff = facts.get(pid, [])
        def values(kind):
            selected = [f for f in ff if f['kind'] == kind]
            if not selected:
                return 'not recorded'
            return [f['value'] if f['status'] == 'recorded' else 'not recorded' for f in selected]
        deadlines = [f['value'] for f in ff if f['kind'] == 'deadlines' and f['status'] == 'recorded']
        dates = [d for value in deadlines if isinstance(value, list) for d in value if isinstance(d, dict) and isinstance(d.get('date'), str)]
        next_deadline = min(dates, key=lambda d: d['date']) if dates else values('deadlines')
        result.append({'project_id': pid, 'category': values('category'), 'disposition': disposition(rows, pid),
                       'stage': values('stage'), 'gates': values('gate_status'), 'verification': values('verification_status'),
                       'panel_concerns': values('panel_concerns_outstanding'), 'collisions': values('collisions'),
                       'next_deadline': next_deadline, 'spend_to_date': values('spend_to_date'),
                       'open_owner_questions': [r['id'] for r in questions(rows) if r['question']['project_id'] == pid],
                       'oldest_fact_age_days': max((f['age_days'] for f in ff), default=None)})
    return {'projects': result, 'portfolio_questions': [r['id'] for r in questions(rows) if r['question']['project_id'] is None], 'invalid_snapshots': invalid}


def stored_memo(question, reason='memo_changed_since_asked'):
    """Use the frozen bytes, independent of today's template and renderer."""
    verify_ref(question['memo'], reason)
    if digest(encoded(question['question'])) != question['question_sha256']:
        fail('memo_changed_since_asked')
    return Path(question['memo']['path']).read_text(encoding='utf-8')


def check(home, rows, errors):
    questions_by_id = {r['id']: r for r in rows if r.get('entry_type') == 'question' and isinstance(r.get('id'), str) and isinstance(r.get('question'), dict)}
    notification_ids = set()
    for row in rows:
        rid = str(row.get('id', 'unknown'))
        try:
            kind = row.get('entry_type')
            if kind == 'question':
                if not isinstance(row.get('question'), dict):
                    fail('question_not_object')
                if not row['question'].get('class'):
                    fail('class_missing')
                stored_memo(row, 'memo_hash_mismatch')
            elif kind == 'owner_decision':
                if not isinstance(row.get('capture'), dict) or not row['capture']:
                    fail('owner_decision_capture_missing')
                if not row.get('unprompted'):
                    q = questions_by_id.get(row.get('question_id'))
                    if not q:
                        fail('question_unknown')
                    schema_validate(q['question'], load(SCHEMAS / 'owner_ledger_v1.json')['oneOf'][0]['properties']['question'], 'question_invalid')
                    options = {o['id']: o for o in q['question']['options']}
                    if row.get('option_id') not in options or row.get('effect') != options[row['option_id']].get('effect') or row['project_id'] != q['question']['project_id']:
                        fail('owner_option_mismatch')
                    if row.get('memo_sha256') != q['memo']['sha256']:
                        fail('memo_changed_since_asked')
                    stored_memo(q)
                if row['capture']['mode'] == 'transcribed':
                    verify_ref(row['capture']['statement'], 'statement_hash_mismatch')
            elif kind == 'default_applied':
                if row['question_id'] not in questions_by_id:
                    fail('question_unknown')
            elif kind == 'triage_review':
                verify_ref(row['input'], 'input_hash_mismatch')
                verify_ref(row['review'], 'review_hash_mismatch')
                if 'invocation_record' in row:
                    verify_ref(row['invocation_record'], 'invocation_hash_mismatch')
            elif kind == 'brief_generated':
                verify_ref(row['brief'], 'brief_hash_mismatch')
                verify_ref(row['json'], 'brief_json_hash_mismatch')
            elif kind == 'notification':
                if row['notification_id'] in notification_ids:
                    fail('duplicate_notification_id')
                notification_ids.add(row['notification_id'])
                outbox = Path(row['outbox']['path']).read_bytes().splitlines(keepends=True)
                if not any(digest(line) == row['outbox']['sha256'] and json.loads(line) == row['payload'] for line in outbox):
                    fail('outbox_record_missing')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(rid + ':' + str(exc))
    return errors


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    def common(q, suppress=False):
        default = argparse.SUPPRESS if suppress else None
        q.add_argument('--home', default=default)
        q.add_argument('--as-of', default=default)
    common(p)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('ask', 'principal-decide', 'decide', 'sweep', 'triage-input', 'triage-record', 'brief', 'status', 'notify', 'check'):
        q = sub.add_parser(name)
        common(q, True)
        if name == 'ask':
            q.add_argument('--question', required=True)
        elif name == 'principal-decide':
            q.add_argument('--decision', required=True)
        elif name == 'decide':
            group = q.add_mutually_exclusive_group(required=True)
            group.add_argument('--question')
            group.add_argument('--unprompted', action='store_true')
            q.add_argument('--option')
            q.add_argument('--project')
            q.add_argument('--disposition', choices=tuple(DISPOSITIONS.values()))
            q.add_argument('--owner', required=True)
            q.add_argument('--note')
            q.add_argument('--transcribed-from')
        elif name == 'triage-record':
            q.add_argument('--review-id', required=True)
            q.add_argument('--review', required=True)
            q.add_argument('--invocation-record')
        elif name == 'brief':
            q.add_argument('--from', dest='start', required=True)
            q.add_argument('--to', dest='end', required=True)
        elif name == 'status':
            q.add_argument('--json', action='store_true')
            q.add_argument('--project')
        elif name == 'notify':
            q.add_argument('--about', required=True)
    return p


def dispatch(args, home, rows, stamp, policy, classes, config):
    name = args.command
    visible = view_rows(rows, stamp)
    facts, invalid = facts_at(home, stamp, policy)
    if name == 'ask':
        entry, reason = ask(home, rows, stamp, load(args.question), facts, classes, policy, config)
        if reason:
            print(reason, file=sys.stderr)
            return 3
        print(entry['id'])
    elif name == 'principal-decide':
        decision = load(args.decision)
        if not isinstance(decision, dict):
            fail('principal_decision_invalid')
        if not isinstance(decision.get('reason'), str) or not decision['reason'].strip():
            fail('principal_reason_missing')
        principal(decision.get('by'), policy, 'principal_family_mismatch')
        involves = decision.get('involves')
        if not isinstance(involves, list) or any(c not in classes for c in involves):
            fail('principal_involves_invalid')
        if involves:
            fail('owner_only:' + involves[0])
        if 'effect' in decision:
            fail('principal_effect_not_permitted')
        project_id(decision.get('project_id'), True)
        if decision.get('evidence'):
            validate_evidence(decision['evidence'], facts)
        validate_text(decision, 'principal_decision')
        print(append_entry(home, rows, stamp, 'principal_decision', **decision)['id'])
    elif name == 'decide':
        fields = dict(decided_by='owner', owner=args.owner)
        if args.unprompted:
            project_id(args.project)
            if not args.disposition or args.option:
                fail('unprompted_disposition_missing')
            fields.update(unprompted=True, project_id=args.project, effect={'disposition': args.disposition}, default_was_applied=False)
        else:
            if args.project or args.disposition:
                fail('prompted_disposition_not_permitted')
            question = next((r for r in rows if r['entry_type'] == 'question' and r['id'] == args.question), None)
            if question is None:
                fail('question_unknown')
            memo_hash = question['memo']['sha256']
            memo = stored_memo(question)
            option = next((o for o in question['question']['options'] if o['id'] == args.option), None)
            if option is None:
                fail('option_unknown')
            print(memo, end='')
            fields.update(question_id=args.question, option_id=args.option, project_id=question['question']['project_id'], memo_sha256=memo_hash,
                          default_was_applied=any(r['entry_type'] == 'default_applied' and r['question_id'] == args.question for r in rows))
            if 'effect' in option:
                fields['effect'] = option['effect']
        if args.note is not None:
            fields['note'] = args.note
        validate_text(fields, 'owner_decision')
        fields['capture'] = capture_owner(home, rows, args.owner, args.transcribed_from, config)
        print(append_entry(home, rows, stamp, 'owner_decision', **fields)['id'])
    elif name == 'sweep':
        applied = []
        already = {r['question_id'] for r in rows if r['entry_type'] == 'default_applied'}
        for question in questions(visible):
            default = question['question']['default']
            if default['applies_on'] <= stamp[:10] and question['id'] not in already:
                applied.append(append_entry(home, rows, stamp, 'default_applied', question_id=question['id'], option_id=default['option_id'])['id'])
        print(json.dumps(applied))
    elif name == 'triage-input':
        print(triage_input(home, rows, stamp, facts, invalid, policy))
    elif name == 'triage-record':
        row, refused = record_triage(home, rows, stamp, args.review_id, args.review, args.invocation_record, classes, policy, config)
        print(row['id'])
        for rid, project, reason in refused:
            print(rid + ' | ' + project + ' | ' + reason, file=sys.stderr)
        if refused:
            return 3
    elif name == 'brief':
        if day(args.start) > day(args.end):
            fail('period_invalid')
        data = brief_data(home, rows, args.start, args.end, policy)
        bid = 'brief-' + digest(encoded(data))[:24]
        path = write_once(home, 'briefs/' + bid + '.md', render_brief(data).encode())
        twin = write_once(home, 'briefs/' + bid + '.json', encoded(data))
        append_entry(home, rows, stamp, 'brief_generated', brief_id=bid, period=data['period'], brief=file_ref(path), json=file_ref(twin))
        notify(home, rows, stamp, 'brief', bid, config)
        print(path)
    elif name == 'status':
        if args.project:
            project_id(args.project)
        data = status_view(visible, facts, invalid, policy, args.project)
        if args.json:
            print(encoded(data).decode(), end='')
        else:
            columns = ('project_id', 'category', 'disposition', 'stage', 'gates', 'verification', 'panel_concerns', 'collisions', 'next_deadline', 'spend_to_date', 'open_owner_questions', 'oldest_fact_age_days')
            print('\t'.join(columns))
            for row in data['projects']:
                print('\t'.join(json.dumps(row[k], sort_keys=True) if isinstance(row[k], (dict, list)) else str(row[k]) for k in columns))
            if data['portfolio_questions']:
                print('portfolio_questions: ' + ', '.join(data['portfolio_questions']))
            for bad in invalid:
                print('invalid_snapshot: ' + json.dumps(bad, sort_keys=True))
    elif name == 'notify':
        if ':' not in args.about:
            fail('notification_target_invalid')
        kind, about_id = args.about.split(':', 1)
        print(notify(home, rows, stamp, kind, about_id, config)['result'])
    return 0


def main(argv=None):
    try:
        # Pinned contracts are checked before argument parsing, including help.
        policy, classes = verify_contracts()
        args = parser().parse_args(argv)
        stamp = moment(args.as_of)
        home = home_path(args.home)
        config = sink_config(home)
        with locked(home):
            if args.command == 'check':
                rows, errors = ledger(home, False)
                errors = check(home, rows, errors)
                for error in errors:
                    print(error, file=sys.stderr)
                if errors:
                    return 2
                print('ok')
                return 0
            rows, _ = ledger(home)
            return dispatch(args, home, rows, stamp, policy, classes, config)
    except (Refusal, OSError, ValueError, KeyError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:
        print('unexpected_error:' + type(exc).__name__, file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
