#!/usr/bin/env python3.11
"""Offline, append-only lessons and inspectable lexical retrieval. Context, never evidence."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import unicodedata
from datetime import date, datetime, timezone

CONTRACTS = Path(__file__).resolve().parents[1] / 'contracts/memory'
SCHEMAS = CONTRACTS.parent / 'schemas'
MODES = ('empirical', 'modeling', 'hybrid')
KINDS = ('method', 'data_source', 'referee_objection', 'defect_postmortem')
PINNED = ('providers.json', 'policy.json', 'stopwords.txt', 'RETRIEVAL_HEADER.md')
KIND_TEXT = {
    'referee_objection': ('objection', 'trigger', 'what_would_resolve'),
    'defect_postmortem': ('symptom', 'root_cause', 'detected_by', 'fix'),
    'method': ('method', 'use_when', 'do_not_use_when', 'failure_modes', 'diagnostics'),
    'data_source': ('source_label', 'access', 'coverage', 'known_defects', 'validation_checks'),
}
RENDER_LABELS = ('Origin:', 'Check (', 'date:', 'source category:', 'evidence origin:', 'source state:') + tuple(
    field + ':' for fields in KIND_TEXT.values() for field in fields
) + ('category:', 'severity_seen:', 'stage_introduced:', 'stage_should_catch:')


class Refusal(ValueError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def content_id(prefix, value, field):
    return prefix + digest(canonical({k: v for k, v in value.items() if k != field}))[:16]


def review_subject_sha256(card):
    """Exclude card_id and the entire standing_review; no other fields are derived."""
    return digest(canonical({k: v for k, v in card.items() if k not in ('card_id', 'standing_review')}))


def check(condition, error):
    if not condition:
        raise Refusal(error)


def timestamp(value=None):
    value = value or datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    check(bool(re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z', value)), 'invalid_as_of')
    datetime.strptime(value, '%Y-%m-%dT%H:%M:%SZ')
    return value


def project_id(value):
    check(isinstance(value, str) and bool(re.fullmatch(r'[a-z][a-z0-9_-]{1,39}', value)), 'invalid_project_id')
    return value


def verify_manifest():
    try:
        manifest = read_json(CONTRACTS / 'manifest.json')
        check(set(manifest['files']) == set(PINNED), 'manifest_mismatch:manifest.json')
        for name in PINNED:
            path = CONTRACTS / name
            check(path.is_file() and digest(path.read_bytes()) == manifest['files'][name], f'manifest_mismatch:{name}')
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise Refusal('manifest_mismatch:manifest.json') from exc
    return read_json(CONTRACTS / 'providers.json'), read_json(CONTRACTS / 'policy.json')


def validate_schema(value, schema, root=None, where='$'):
    """The small JSON Schema vocabulary used by this module, without dependencies."""
    root = root or schema
    if '$ref' in schema:
        target = root
        for key in schema['$ref'].removeprefix('#/').split('/'):
            target = target[key]
        validate_schema(value, target, root, where)
    if 'const' in schema:
        check(value == schema['const'], f'schema_violation:{where}:const')
    if 'enum' in schema:
        check(value in schema['enum'], f'schema_violation:{where}:enum')
    types = schema.get('type', [])
    types = [types] if isinstance(types, str) else types
    matches = {'object': isinstance(value, dict), 'array': isinstance(value, list),
               'string': isinstance(value, str), 'null': value is None,
               'boolean': isinstance(value, bool), 'integer': type(value) is int,
               'number': type(value) in (int, float)}
    if types:
        check(any(matches[t] for t in types), f'schema_violation:{where}:type')
    if isinstance(value, dict):
        for key in schema.get('required', []):
            check(key in value, f'schema_violation:{where}.{key}:required')
        props = schema.get('properties', {})
        if schema.get('additionalProperties') is False:
            check(not set(value) - set(props), f'schema_violation:{where}:unknown_field')
        for key in value.keys() & props.keys():
            validate_schema(value[key], props[key], root, f'{where}.{key}')
    if isinstance(value, list):
        check(len(value) >= schema.get('minItems', 0), f'schema_violation:{where}:minItems')
        if schema.get('uniqueItems'):
            check(len({canonical(v) for v in value}) == len(value), f'schema_violation:{where}:uniqueItems')
        for item in value:
            validate_schema(item, schema.get('items', {}), root, where + '[]')
    if isinstance(value, str):
        check(len(value) >= schema.get('minLength', 0), f'schema_violation:{where}:minLength')
        check(len(value) <= schema.get('maxLength', len(value)), f'schema_violation:{where}:maxLength')
        if 'pattern' in schema:
            pattern = schema['pattern']
            match = re.fullmatch(pattern, value) if pattern.startswith('^') else re.search(pattern, value)
            check(match is not None, f'schema_violation:{where}:pattern')
        if schema.get('format') == 'date':
            check(bool(re.fullmatch(r'\d{4}-\d{2}-\d{2}', value)), f'schema_violation:{where}:date')
            date.fromisoformat(value)
        if schema.get('format') == 'date-time':
            timestamp(value)
    if type(value) in (int, float) and 'minimum' in schema:
        check(value >= schema['minimum'], f'schema_violation:{where}:minimum')
    if 'not' in schema:
        try:
            validate_schema(value, schema['not'], root, where)
        except Refusal:
            pass
        else:
            raise Refusal(f'schema_violation:{where}:not')
    for branch in schema.get('allOf', []):
        validate_schema(value, branch, root, where)
    if 'if' in schema:
        try:
            validate_schema(value, schema['if'], root, where)
        except Refusal:
            validate_schema(value, schema.get('else', {}), root, where)
        else:
            validate_schema(value, schema.get('then', {}), root, where)


def provider_list(values, confidential, providers):
    check(isinstance(values, list) and all(isinstance(v, str) for v in values), 'unknown_provider')
    check(len(values) == len(set(values)) and set(values) <= set(providers.values()) | {'any'}, 'unknown_provider')
    check('any' not in values or values == ['any'], 'invalid_any_provider_list')
    check(not confidential or 'any' not in values, 'confidential_any_provider')


def private_directory(path):
    check(not path.is_symlink(), f'unsafe_store_path:{path.name}')
    if not path.exists():
        path.mkdir(mode=0o700)
    check(path.is_dir() and stat.S_IMODE(path.stat().st_mode) & 0o077 == 0, f'unsafe_store_path:{path.name}')


def immutable_write(path, data, identical_ok=False):
    check(not path.is_symlink(), f'unsafe_store_path:{path.name}')
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        check(identical_ok and path.read_bytes() == data, f'already_exists:{path.name}')
        return
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


class Store:
    def __init__(self, home, read_only=False):
        check(bool(home), 'portfolio_home_not_configured')
        self.home = Path(home).expanduser().resolve()
        check(self.home.is_dir(), 'portfolio_home_missing')
        check(not any(os.path.lexists(p / '.git') for p in (self.home, *self.home.parents)), 'portfolio_home_in_git_worktree')
        check(stat.S_IMODE(self.home.stat().st_mode) & 0o077 == 0, 'portfolio_home_permissions')
        self.root = self.home / 'memory'
        for path in (self.root, *(self.root / name for name in ('cards', 'candidates', 'retrievals', 'facts'))):
            if not read_only or path.exists() or path.is_symlink():
                private_directory(path)
        self.journal = self.root / 'journal.jsonl'
        check(not self.journal.is_symlink(), 'unsafe_store_path:journal.jsonl')
        if self.journal.exists():
            check(stat.S_IMODE(self.journal.stat().st_mode) & 0o077 == 0, 'unsafe_store_path:journal.jsonl')

    def events(self):
        return [json.loads(line) for line in self.journal.read_text(encoding='utf-8').splitlines()] if self.journal.exists() else []

    def append(self, event, moment, **values):
        fd = os.open(self.journal, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'ab') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(canonical({'event': event, 'as_of': moment, **values}) + b'\n')
            stream.flush()
            os.fsync(stream.fileno())

    def path(self, collection, identifier):
        prefix = {'cards': 'mc', 'candidates': 'mcan', 'retrievals': 'mr'}[collection]
        check(bool(re.fullmatch(prefix + r'-[0-9a-f]{16}', identifier)), f'invalid_{collection}_id')
        path = self.root / collection / (identifier + '.json')
        check(not path.is_symlink(), f'unsafe_store_path:{path.name}')
        return path

    def cards(self, moment, review_diagnostics=False):
        events = self.events()
        added = {e['card_id']: e for e in events if e['event'] == 'card_added' and e['as_of'] <= moment}
        retired = {e['card_id'] for e in events if e['event'] == 'card_retired' and e['as_of'] <= moment}
        rows = []
        for cid, event in sorted(added.items()):
            path = self.path('cards', cid)
            card = read_json(path)
            check(card.get('card_id') == cid, f'card_integrity:{cid}')
            intact = content_id('mc-', card, 'card_id') == cid and digest(path.read_bytes()) == event['card_sha256']
            # Only retrieve/verify may inspect this corruption, to withhold/report it.
            check(intact or (review_diagnostics and standing_review_state(card, event.get('standing_review'))
                             == 'standing_review_subject_mismatch'), f'card_integrity:{cid}')
            rows.append((card, cid in retired, event.get('source_base', str(Path.cwd()))))
        return rows


def source_path(source, base):
    path = Path(source['path'])
    return path if path.is_absolute() else Path(base) / path


def source_state(card, base):
    missing = False
    for source in card['sources']:
        path = source_path(source, base)
        if not path.is_file():
            missing = True
        elif digest(path.read_bytes()) != source['sha256']:
            return 'source_changed'
    return 'source_missing' if missing else 'verified'


def check_sources(card, base):
    for source in card['sources']:
        path = source_path(source, base)
        check(path.is_file(), f'source_missing:{source["path"]}')
        data = path.read_bytes()
        check(digest(data) == source['sha256'], f'source_changed:{source["path"]}')
        if source['locator'].startswith('lines='):
            match = re.fullmatch(r'lines=([1-9][0-9]*)-([1-9][0-9]*)', source['locator'])
            check(match is not None, f'locator_out_of_range:{source["path"]}')
            start, end = map(int, match.groups())
            check(start <= end <= len(data.splitlines()), f'locator_out_of_range:{source["path"]}')


def check_card_text(card):
    multiline = {('summary',)} | {(kind, field) for kind, fields in KIND_TEXT.items() for field in fields}
    def visit(value, path=()):
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, (*path, key))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, (*path, str(index)))
        elif isinstance(value, str):
            check(not any((unicodedata.category(char) == 'Cc' or char in '\u2028\u2029')
                          and not (char == '\n' and path in multiline) for char in value),
                  'card_control_character:' + '.'.join(path))
            if path in multiline:
                check(not any(line.lstrip().startswith(('[mc-', *RENDER_LABELS)) for line in value.split('\n')),
                      'card_reserved_line:' + '.'.join(path))
    visit(card)


def standing_review_state(card, proof):
    if not card.get('standing_review'):
        return 'standing_review_missing'
    if not proof:
        return 'standing_review_unrecorded'
    path = Path(proof['record_path'])
    if not path.is_file():
        return 'standing_review_missing'
    data = path.read_bytes()
    if digest(data) != proof['record_sha256']:
        return 'standing_review_changed'
    try:
        record = json.loads(data)
        schema = read_json(SCHEMAS / 'memory_card_v1.json')
        validate_schema(record, {'$ref': '#/$defs/standing_review_record'}, root=schema)
    except (ValueError, KeyError, TypeError):
        return 'standing_review_invalid'
    review = card['standing_review']
    if any(record[field] != review[field] for field in ('reviewed_by_family', 'verdict')):
        return 'standing_review_metadata_mismatch'
    if record['review_subject_sha256'] != review_subject_sha256(card):
        return 'standing_review_subject_mismatch'
    return 'verified'


def add(args, store, providers, policy):
    card = read_json(args.card)
    check(isinstance(card, dict), 'schema_violation:$:type')
    check_card_text(card)
    provider_list(card.get('providers_allowed'), card.get('confidential_source'), providers)
    validate_schema(card, read_json(SCHEMAS / 'memory_card_v1.json'))
    check(content_id('mc-', card, 'card_id') == card['card_id'], 'card_id_mismatch')
    check(all(c['stage'] in card['applies_to']['stages'] for c in card['checks']), 'check_stage_not_listed')
    check(not any(k in card for k in KINDS if k != card['kind']), 'schema_violation:unexpected_kind_block')
    for item in card['checks']:
        check(not any(match[1].isupper() for match in re.finditer(r'[.!?]\s+(\S)', item['text'])), 'check_must_be_one_sentence')
    check_sources(card, Path.cwd())
    warnings = []
    review = card.get('standing_review')
    review_proof = None
    if review:
        check(review['reviewed_by_family'] not in (card['distilled_by_family'], card['authored_by']['family']), 'standing_same_family_review')
        path = Path(review['record_path']).resolve()
        review_proof = {'record_path': str(path), 'record_sha256': review['record_sha256']}
        state = standing_review_state(card, review_proof)
        check(state == 'verified', state)
    if card['standing'] and not review:
        card['standing'] = False
        card['card_id'] = content_id('mc-', card, 'card_id')
        warnings.append('standing_requires_cross_family_review')
    candidate_id = args.from_candidate or card.get('candidate_id')
    if args.from_candidate and card.get('candidate_id'):
        check(args.from_candidate == card['candidate_id'], 'candidate_id_mismatch')
    if candidate_id:
        candidate = read_json(store.path('candidates', candidate_id))
        check(candidate_content_id(candidate) == candidate_id, 'candidate_integrity')
        check(all(s in candidate['sources'] for s in card['sources']), 'candidate_source_not_allowed')
        allowed = candidate['providers_allowed']
        check(allowed == ['any'] or set(card['providers_allowed']) <= set(allowed), 'candidate_provider_not_allowed')
        check(not candidate['confidential_source'] or card['confidential_source'], 'candidate_confidentiality_not_allowed')
        check(all(s['evidence_origin'] == candidate['evidence_origin'] for s in card['sources']), 'candidate_origin_not_allowed')
    else:
        check(not any(s['record_type'] == 'panel_report' for s in card['sources']), 'candidate_link_required')
        for path in sorted((store.root / 'candidates').glob('*.json')):
            candidate = read_json(path)
            check(not any(s['sha256'] == prior['sha256'] or source_path(s, Path.cwd()).resolve() == source_path(prior, store.home).resolve()
                          for s in card['sources'] for prior in candidate['sources']), 'candidate_link_required')
    path = store.path('cards', card['card_id'])
    data = canonical(card) + b'\n'
    recovered = path.exists()
    if recovered:
        check(path.read_bytes() == data and not any(e['event'] == 'card_added' and e['card_id'] == card['card_id'] for e in store.events()), 'duplicate_card_id')
    else:
        immutable_write(path, data)
    store.append('card_added', args.as_of, card_id=card['card_id'], card_sha256=digest(data), candidate_id=candidate_id,
                 source_base=str(Path.cwd()), standing_review=review_proof)
    return {'card_id': card['card_id'], 'warnings': warnings, 'standing': card['standing'], 'status': 'recovered_orphan' if recovered else 'added'}


def candidate_write(store, body):
    body['candidate_id'] = candidate_content_id(body)
    path = store.path('candidates', body['candidate_id'])
    if path.exists():
        existing = read_json(path)
        check(candidate_content_id(existing) == body['candidate_id'], 'candidate_integrity')
        check({k: v for k, v in existing.items() if k != 'as_of'} == {k: v for k, v in body.items() if k != 'as_of'}, 'candidate_integrity')
    else:
        immutable_write(path, canonical(body) + b'\n')
    return body['candidate_id']


def candidate_content_id(candidate):
    return content_id('mcan-', {k: v for k, v in candidate.items() if k != 'as_of'}, 'candidate_id')


def source_entry(path, locator, record_type, origin):
    return {'path': str(path.resolve()), 'sha256': digest(path.read_bytes()), 'locator': locator,
            'record_type': record_type, 'evidence_origin': origin}


def harvest(args, store, providers, policy):
    base = {'schema_version': 'research_swarm.memory_candidate.v1', 'project': {'project_id': project_id(args.project), 'category': args.category}, 'as_of': args.as_of}
    skipped, ids = [], []
    if args.source == 'panel-run':
        check(args.run_dir is not None, 'run_dir_required')
        run = Path(args.run_dir).resolve()
        plan = read_json(run / 'plan.json')
        groups = {}
        for seat in plan['seats']:
            sid = seat['id']
            check(bool(re.fullmatch(r'[a-zA-Z0-9_-]+', sid)), 'invalid_seat_id')
            try:
                allowed = seat['document_providers_allowed']
                provider_list(allowed, True, providers)
                meta = read_json(run / sid / 'meta.json')
                check(isinstance(meta, dict), 'invalid_seat_metadata')
                check(meta.get('status') == 'completed', 'seat_not_completed')
                check(meta.get('validated') is True, 'seat_not_validated')
                path = run / sid / 'report.json'
                check(digest(path.read_bytes()) == meta.get('report_sha256'), 'report_sha256_mismatch')
                report = read_json(path)
                backend = meta.get('backend', seat.get('backend'))
                check(not (meta.get('backend') is not None and seat.get('backend') is not None)
                      or meta['backend'] == seat['backend'], 'panel_backend_mismatch')
                check(backend in ('mock', 'claude', 'codex'), 'unknown_panel_backend')
                vendor = seat.get('vendor', meta.get('vendor')) if backend == 'mock' else {'claude': 'anthropic', 'codex': 'openai'}[backend]
                check(vendor in providers.values(), 'unknown_provider')
                local = []
                for concern in report['concerns']:
                    if concern['severity'] in ('fatal', 'major'):
                        check(all(isinstance(concern.get(k), str) and concern[k].strip() for k in
                                  ('id', 'category', 'claim', 'where_in_manuscript', 'what_would_resolve')), 'invalid_panel_concern')
                        local.append((sid, concern, path, backend, vendor, set(allowed)))
                for row in local:
                    groups.setdefault(row[1]['category'], []).append(row)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                skipped.append({'seat': sid, 'reason': str(exc)})
        for category, rows in sorted(groups.items()):
            allowed = sorted(set.intersection(*(r[5] for r in rows)))
            origin = 'mock_fixture' if any(r[3] == 'mock' for r in rows) else 'simulated_panel'
            body = {**base, 'kind': 'referee_objection', 'category': category, 'highest_severity': 'fatal' if any(r[1]['severity'] == 'fatal' for r in rows) else 'major',
                    'vendors': sorted({r[4] for r in rows}), 'evidence_origin': origin, 'confidential_source': True, 'providers_allowed': allowed,
                    'sources': [source_entry(r[2], f'seat={r[0]};concern={r[1]["id"]}', 'panel_report', origin) for r in rows],
                    'concerns': [{'seat': r[0], 'vendor': r[4], **r[1]} for r in rows]}
            ids.append(candidate_write(store, body))
    else:
        check(args.registry is not None and args.confidential_source is not None and args.providers_allowed is not None, 'registry_privacy_arguments_required')
        registry = Path(args.registry).resolve()
        root = next((p for p in registry.parents if (p / 'contracts/project.yaml').is_file()), None)
        check(root is not None, 'project_root_missing')
        allowed = split_list(args.providers_allowed)
        confidential = args.confidential_source == 'true'
        provider_list(allowed, confidential, providers)
        for rival in read_json(registry)['rivals']:
            rid = rival['id']
            if rival['status'] != 'tested' or rival.get('classification') not in ('supported', 'undecidable_with_this_data'):
                skipped.append({'rival': rid, 'reason': 'not_supported_or_undecidable_test'})
                continue
            try:
                relative = PurePosixPath(rival['output']['path'])
                check(not relative.is_absolute() and '..' not in relative.parts and bool(relative.parts) and '\\' not in str(relative), 'output_path_not_project_relative')
                output = root.joinpath(*relative.parts).resolve()
                check(output.is_relative_to(root), 'output_path_escapes_project')
                check(output.is_file(), 'output_missing')
                check(digest(output.read_bytes()) == rival['output']['sha256'], 'output_sha256_mismatch')
                kind = 'defect_postmortem' if rival['classification'] == 'supported' else 'method'
                if kind == 'method':
                    check(isinstance(rival.get('deciding_experiment', ''), str), 'deciding_experiment_not_string')
                    check(bool(rival.get('deciding_experiment', '').strip()), 'deciding_experiment_missing')
                body = {**base, 'kind': kind, 'rival_id': rid, 'classification': rival['classification'], 'rival': rival['rival'], 'result': rival['result'],
                        'evidence_origin': 'executed_test', 'confidential_source': confidential, 'providers_allowed': allowed,
                        'sources': [source_entry(registry, f'rival={rid}', 'rival_registry', 'executed_test'), source_entry(output, f'rival={rid}', 'run_record', 'executed_test')]}
                if kind == 'method':
                    body['diagnostics'] = rival['deciding_experiment']
                ids.append(candidate_write(store, body))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                skipped.append({'rival': rid, 'reason': str(exc)})
    return {'candidate_ids': ids, 'skipped': skipped}


def tokens(text, stopwords):
    text = unicodedata.normalize('NFKC', text).casefold()
    return {token for token in re.split(r'[\W_]+', text) if len(token) >= 3 and token not in stopwords}


def string_values(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from string_values(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from string_values(item)


def weighted_terms(card, policy, stopwords):
    fields = {'tags': ' '.join(card['applies_to']['tags']), 'title': card['title'],
              'checks': ' '.join(c['text'] for c in card['checks']), 'summary': card['summary']}
    primary = policy['primary_fields'][card['kind']]
    fields[primary] = card[card['kind']][primary]
    result = {}
    # Equal-weight field attribution is lexical; a term contributes only once.
    for field, text in sorted(fields.items()):
        weight = policy['field_weights']['primary' if field == primary else field]
        for term in tokens(text, stopwords):
            if term not in result or weight > result[term][1]:
                result[term] = (field, weight)
    return result


def render(selected, cards, header, stage):
    parts = [header.rstrip('\n')]
    for row in selected:
        card = cards[row['card_id']]
        origins = ','.join(sorted({s['evidence_origin'] for s in card['sources']}))
        parts.append(f"[{card['card_id']}] {card['kind']}: {card['title']}\nOrigin: {card['project']['project_id']}; date: {card['recorded_on']}; source category: {card['project']['category']}; evidence origin: {origins}; source state: {row['source_state']}")
        parts.extend(f"Check ({stage}): {c['text']}" for c in card['checks'] if c['stage'] == stage)
        parts.extend(f'{key}: ' + value.replace('\n', '\n    ') for key, value in sorted(card[card['kind']].items()))
    if not selected:
        parts.append('Memory was consulted and no card matched.')
    return '\n\n'.join(parts) + '\n'


def retrieve(args, store, providers, policy):
    check(args.family in providers, 'unknown_family')
    check(args.role in policy['roles'], 'unknown_role')
    check(args.stage in policy['stages'], 'unknown_stage')
    project_id(args.project)
    if args.exclude_project:
        project_id(args.exclude_project)
    kinds = sorted(set(split_list(args.kinds))) if args.kinds is not None else list(KINDS)
    check(set(kinds) <= set(KINDS), 'unknown_kind')
    limit = policy['limit'] if args.limit is None else args.limit
    standing_limit = policy['standing_limit'] if args.standing_limit is None else args.standing_limit
    check(limit >= 0 and standing_limit >= 0, 'invalid_limit')
    stopwords = set((CONTRACTS / 'stopwords.txt').read_text().splitlines())
    query_hash = None
    if args.query_file:
        data = Path(args.query_file).read_bytes()
        query_hash = digest(data)
        text = data.decode('utf-8')
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            check(Path(args.query_file).suffix.lower() != '.json', 'invalid_query_json')
        else:
            text = ' '.join(string_values(parsed))
    else:
        text = ' '.join(args.terms)
    terms = sorted(tokens(text, stopwords))
    rows = store.cards(args.as_of, review_diagnostics=True)
    reviews = {e['card_id']: e.get('standing_review') for e in store.events() if e['event'] == 'card_added' and e['as_of'] <= args.as_of}
    eligible, withheld = [], []
    for card, retired, base in rows:
        try:
            check_card_text(card)
            validate_schema(card, read_json(SCHEMAS / 'memory_card_v1.json'))
        except Refusal as exc:
            withheld.append({'card_id': card['card_id'], 'reason': str(exc).split(':')[0]})
            continue
        if (retired or args.stage not in card['applies_to']['stages'] or card['kind'] not in kinds
                or (args.mode != 'hybrid' and args.mode not in card['applies_to']['modes'])
                or card['project']['project_id'] == args.exclude_project):
            continue
        reasons = []
        if card['providers_allowed'] != ['any'] and providers[args.family] not in card['providers_allowed']:
            reasons.append('provider_not_allowed')
        if not args.allow_mock and any(s['evidence_origin'] == 'mock_fixture' for s in card['sources']):
            reasons.append('mock_fixture')
        if card['standing'] or card.get('standing_review'):
            state = standing_review_state(card, reviews.get(card['card_id']))
            if state != 'verified':
                reasons.append(state)
        withheld.extend({'card_id': card['card_id'], 'reason': reason} for reason in reasons)
        if not reasons:
            eligible.append((card, base))
    fields = {c['card_id']: weighted_terms(c, policy, stopwords) for c, _ in eligible}
    count = len(eligible)
    df = {t: sum(t in field for field in fields.values()) for t in terms}
    scores, matches = {}, {}
    for card, _ in eligible:
        cid = card['card_id']
        matches[cid] = [{'term': t, 'field': fields[cid][t][0], 'weight': fields[cid][t][1], 'idf': math.log(1 + count / df[t])} for t in terms if t in fields[cid]]
        scores[cid] = round(sum(m['weight'] * m['idf'] for m in matches[cid]), 6)
    newest = sorted(eligible, key=lambda row: row[0]['card_id'])
    newest.sort(key=lambda row: row[0]['recorded_on'], reverse=True)
    standing = [r for r in newest if r[0]['standing']]
    ranked = sorted(newest, key=lambda row: scores[row[0]['card_id']], reverse=True)
    selected, selected_ids, changed = [], set(), set()
    for selection, candidates, cap in [('standing', standing, standing_limit), ('ranked', ranked, limit)]:
        taken = 0
        for card, base in candidates:
            cid = card['card_id']
            if taken >= cap:
                break
            if cid in selected_ids or cid in changed or (selection == 'ranked' and scores[cid] <= 0):
                continue
            state = source_state(card, base)
            if state == 'source_changed':
                withheld.append({'card_id': cid, 'reason': state})
                changed.add(cid)
                continue
            selected.append({'card_id': cid, 'card_sha256': digest(store.path('cards', cid).read_bytes()), 'rank': len(selected) + 1,
                             'selection': selection, 'score': scores[cid], 'matched_terms': matches[cid], 'source_state': state,
                             'sources': [{**s, 'path': str(source_path(s, base).absolute())} for s in card['sources']]})
            selected_ids.add(cid)
            taken += 1
    cards = {c['card_id']: c for c, _ in eligible}
    block = render(selected, cards, (CONTRACTS / 'RETRIEVAL_HEADER.md').read_text(), args.stage)
    record = {'schema_version': 'research_swarm.memory_retrieval.v1', 'as_of': args.as_of,
              'consumer': {'stage': args.stage, 'mode': args.mode, 'role': args.role, 'family': args.family, 'provider': providers[args.family], 'provider_source': 'caller_declared'},
              'project_id': args.project, 'query': {'file_sha256': query_hash, 'terms': terms},
              'store_state': {'card_count': len(rows), 'eligible_count': count, 'journal_sha256': digest(store.journal.read_bytes() if store.journal.exists() else b'')},
              'ranking': {'limit': limit, 'standing_limit': standing_limit, 'policy_sha256': digest((CONTRACTS / 'policy.json').read_bytes()),
                          'header_sha256': digest((CONTRACTS / 'RETRIEVAL_HEADER.md').read_bytes()), 'manifest_sha256': digest((CONTRACTS / 'manifest.json').read_bytes()),
                          'kinds': kinds, 'exclude_project': args.exclude_project, 'allow_mock': args.allow_mock},
              'selected': selected, 'withheld': sorted(withheld, key=lambda r: (r['card_id'], r['reason'])),
              'contains_mock': any(s['evidence_origin'] == 'mock_fixture' for row in selected for s in row['sources']),
              'rendered_text': block, 'block_sha256': digest(block.encode('utf-8')), 'status': 'prepared'}
    record['retrieval_id'] = content_id('mr-', record, 'retrieval_id')
    validate_schema(record, read_json(SCHEMAS / 'memory_retrieval_v1.json'))
    data = canonical(record) + b'\n'
    immutable_write(store.path('retrievals', record['retrieval_id']), data, identical_ok=True)
    pointer = {'retrieval_id': record['retrieval_id'], 'record_sha256': digest(data), 'block_sha256': record['block_sha256'],
               'selected_card_ids': [s['card_id'] for s in selected], 'selected_count': len(selected), 'withheld_count': len(record['withheld'])}
    if args.out_pointer:
        target = Path(args.out_pointer).absolute()
        check(not target.resolve().is_relative_to(store.home), 'pointer_must_be_outside_store')
        immutable_write(target, canonical(pointer) + b'\n', identical_ok=True)
    return pointer


def load_retrieval(store, rid):
    record = read_json(store.path('retrievals', rid))
    check(content_id('mr-', record, 'retrieval_id') == rid, 'retrieval_record_changed')
    return record


def other_command(args, store, providers, policy):
    command = args.command
    if command == 'subject-hash':
        card = read_json(args.card)
        validate_schema(card, read_json(SCHEMAS / 'memory_card_v1.json'))
        return review_subject_sha256(card)
    if command == 'dismiss-candidate':
        check(bool(args.reason.strip()) and bool(args.by.strip()), 'dismissal_fields_blank')
        path = store.path('candidates', args.candidate)
        check(path.is_file(), 'candidate_not_found')
        store.append('candidate_dismissed', args.as_of, candidate_id=args.candidate, reason=args.reason, by=args.by)
        return {'candidate_id': args.candidate, 'status': 'dismissed'}
    if command == 'retire':
        check(bool(args.reason.strip()) and bool(args.by.strip()), 'retirement_fields_blank')
        check(store.path('cards', args.card).is_file(), 'card_not_found')
        if args.superseded_by:
            check(store.path('cards', args.superseded_by).is_file(), 'superseding_card_not_found')
        store.append('card_retired', args.as_of, card_id=args.card, reason=args.reason, by=args.by, superseded_by=args.superseded_by)
        return {'card_id': args.card, 'status': 'retired'}
    if command == 'verify':
        results = []
        rows = store.cards(args.as_of, review_diagnostics=True)
        reviews = {e['card_id']: e.get('standing_review') for e in store.events() if e['event'] == 'card_added' and e['as_of'] <= args.as_of}
        if args.card:
            check(any(c['card_id'] == args.card for c, _, _ in rows), 'card_not_found')
        for card, _, base in rows:
            if not args.card or args.card == card['card_id']:
                state = source_state(card, base)
                result = {'card_id': card['card_id'], 'status': state}
                if card.get('standing_review') or card['standing']:
                    result['standing_review_state'] = standing_review_state(card, reviews.get(card['card_id']))
                store.append('source_check', args.as_of, **result)
                results.append(result)
        return {'source_checks': results}, int(any(r['status'] != 'verified' or r.get('standing_review_state', 'verified') != 'verified' for r in results))
    if command == 'confirm-use':
        record = load_retrieval(store, args.retrieval)
        prompt = Path(args.prompt_file).read_bytes()
        check(record['rendered_text'].encode('utf-8') in prompt, 'block_not_in_prompt')
        check(args.as_of >= record['as_of'], 'use_before_preparation')
        store.append('retrieval_used', args.as_of, retrieval_id=args.retrieval, prompt_sha256=digest(prompt))
        return {'retrieval_id': args.retrieval, 'status': 'used', 'prompt_sha256': digest(prompt)}
    if command == 'show':
        record = load_retrieval(store, args.retrieval)
        if args.verify:
            cards = {}
            for row in record['selected']:
                path = store.path('cards', row['card_id'])
                check(path.is_file() and digest(path.read_bytes()) == row['card_sha256'], f'card_sha256_mismatch:{row["card_id"]}')
                cards[row['card_id']] = read_json(path)
            block = render(record['selected'], cards, (CONTRACTS / 'RETRIEVAL_HEADER.md').read_text(), record['consumer']['stage'])
            check(digest(block.encode('utf-8')) == record['block_sha256'] and block == record['rendered_text'], 'block_sha256_mismatch')
        used = any(e['event'] == 'retrieval_used' and e['retrieval_id'] == args.retrieval and e['as_of'] <= args.as_of for e in store.events())
        table = ['rank\tcard_id\tselection\tscore\tmatched_terms']
        table.extend(f"{r['rank']}\t{r['card_id']}\t{r['selection']}\t{r['score']:.6f}\t" + json.dumps(r['matched_terms'], sort_keys=True) for r in record['selected'])
        return '\n'.join([f"status: {'used' if used else 'prepared'}", *table])
    if command == 'list':
        if args.status == 'candidate':
            distilled = closed_candidates(store, args.as_of)
            rows = [read_json(p) for p in sorted((store.root / 'candidates').glob('*.json'))]
            rows = [r for r in rows if r['as_of'] <= args.as_of and r['candidate_id'] not in distilled and (not args.kind or r['kind'] == args.kind)]
        else:
            rows = [{**c, 'status': 'retired' if retired else 'active'} for c, retired, _ in store.cards(args.as_of)
                    if (not args.status or args.status == ('retired' if retired else 'active')) and (not args.kind or c['kind'] == args.kind)]
        if args.json:
            return rows
        return '\n'.join(f"{r.get('card_id', r.get('candidate_id'))}\t{r['kind']}\t{r.get('status', 'candidate')}" for r in rows)
    if command == 'facts':
        project_id(args.project)
        rows = [(c, retired) for c, retired, _ in store.cards(args.as_of) if c['project']['project_id'] == args.project]
        distilled = closed_candidates(store, args.as_of)
        paths = [store.path('cards', c['card_id']) for c, _ in rows]
        pending = 0
        for path in sorted((store.root / 'candidates').glob('*.json')):
            candidate = read_json(path)
            if candidate['as_of'] <= args.as_of and candidate['project']['project_id'] == args.project and candidate['candidate_id'] not in distilled:
                pending += 1
                paths.append(path)
        if store.journal.exists():
            paths.append(store.journal)
        value = {'active_by_kind': {kind: sum(not retired and c['kind'] == kind for c, retired in rows) for kind in KINDS},
                 'retired_count': sum(retired for _, retired in rows), 'undistilled_candidate_count': pending}
        snapshot = {'schema_version': 'research_swarm.portfolio_facts.v1', 'project_id': args.project, 'producer': 'memory', 'as_of': args.as_of,
                    'facts': [{'id': 'memory:memory_cards', 'kind': 'memory_cards', 'status': 'recorded', 'value': value,
                               'sources': [{'path': str(p), 'sha256': digest(p.read_bytes())} for p in paths]}]}
        directory = store.root / 'facts' / args.project
        private_directory(directory)
        path = directory / (args.as_of.replace('-', '').replace(':', '') + '.json')
        immutable_write(path, canonical(snapshot) + b'\n')
        return {'path': str(path), 'sha256': digest(path.read_bytes())}
    raise Refusal('unknown_command')


def split_list(value):
    if isinstance(value, str):
        value = [value]
    return [part for item in value for part in re.split(r'[,\s]+', item) if part]


def closed_candidates(store, moment):
    return {e['candidate_id'] for e in store.events() if e['event'] in ('card_added', 'candidate_dismissed')
            and e['as_of'] <= moment and e.get('candidate_id')}


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    def common(p):
        p.add_argument('--home', default=argparse.SUPPRESS)
        p.add_argument('--as-of', default=argparse.SUPPRESS)
    common(result)
    commands = result.add_subparsers(dest='command', required=True)
    def command(name):
        p = commands.add_parser(name)
        common(p)
        return p
    p = command('harvest')
    p.add_argument('--source', choices=('panel-run', 'rival-registry'), required=True)
    p.add_argument('--run-dir'); p.add_argument('--registry')
    p.add_argument('--project', required=True); p.add_argument('--category', choices=MODES, required=True)
    p.add_argument('--confidential-source', choices=('true', 'false'))
    p.add_argument('--providers-allowed', nargs='*')
    p = command('add'); p.add_argument('--card', required=True); p.add_argument('--from-candidate')
    p = command('subject-hash'); p.add_argument('--card', required=True)
    p = command('retire'); p.add_argument('--card', required=True); p.add_argument('--reason', required=True); p.add_argument('--by', required=True); p.add_argument('--superseded-by')
    p = command('dismiss-candidate'); p.add_argument('--candidate', required=True); p.add_argument('--reason', required=True); p.add_argument('--by', required=True)
    p = command('verify'); p.add_argument('--card')
    p = command('retrieve')
    for flag in ('stage', 'mode', 'project', 'role', 'family'):
        p.add_argument('--' + flag, required=True, **({'choices': MODES} if flag == 'mode' else {}))
    query = p.add_mutually_exclusive_group(required=True)
    query.add_argument('--query-file'); query.add_argument('--terms', nargs='+')
    p.add_argument('--kinds', nargs='+'); p.add_argument('--limit', type=int); p.add_argument('--standing-limit', type=int)
    p.add_argument('--exclude-project'); p.add_argument('--allow-mock', action='store_true'); p.add_argument('--out-pointer')
    p = command('confirm-use'); p.add_argument('--retrieval', required=True); p.add_argument('--prompt-file', required=True)
    p = command('show'); p.add_argument('--retrieval', required=True); p.add_argument('--verify', action='store_true')
    p = command('list'); p.add_argument('--kind', choices=KINDS); p.add_argument('--status', choices=('active', 'retired', 'candidate')); p.add_argument('--json', action='store_true')
    p = command('facts'); p.add_argument('--project', required=True)
    return result


def main(argv=None):
    try:
        providers, policy = verify_manifest()
        args = parser().parse_args(argv)
        args.as_of = timestamp(getattr(args, 'as_of', None))
        store = Store(getattr(args, 'home', None) or os.environ.get('SWARM_PORTFOLIO_HOME'), read_only=args.command == 'subject-hash')
        function = {'add': add, 'harvest': harvest, 'retrieve': retrieve}.get(args.command, other_command)
        output = function(args, store, providers, policy)
        code = 0
        if isinstance(output, tuple):
            output, code = output
        print(output if isinstance(output, str) else canonical(output).decode('utf-8'))
        return code
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
