#!/usr/bin/env python3.11
"""Frozen private source sampling; no transport implementation lives here."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import date, datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
import unicodedata
import uuid

sys.dont_write_bytecode = True
import calibration as core

Refusal = core.Refusal
require = core.require
canonical = core.canonical
digest = core.digest
read = core.read
HERE = Path(__file__).resolve().parent
EXCLUSION_REASONS = frozenset({
    'fetch_failed', 'xml_unparseable', 'xml_entity_declaration', 'xml_too_large',
    'xml_too_deep', 'article_type_not_allowed', 'unexpected_structure',
    'no_assessment', 'no_reviews', 'unknown_grade_term', 'licence_not_allowed',
    'manuscript_too_short', 'manuscript_too_long', 'leak_overlap', 'leak_paragraph',
    'marker_present', 'key_preparation_failed',
})
SINGLE_OPS = {'eq', 'in', 'not_in', 'gte', 'lte'}
LIST_OPS = {'any_in', 'none_in'}


def identifier(value):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value), 'invalid_id')
    return value


def private_path(corpus, relative):
    path = corpus.path / relative
    require(path.is_relative_to(corpus.path), 'outside_corpus')
    for parent in (path, *path.parents):
        if parent == corpus.path:
            break
        require(not parent.is_symlink(), 'unsafe_source_path')
    return corpus.private(path)


def directory(corpus, relative):
    path = private_path(corpus, relative)
    missing = []
    cursor = path
    while cursor != corpus.path and not cursor.exists():
        missing.append(cursor)
        cursor = cursor.parent
    for entry in reversed(missing):
        entry.mkdir(mode=0o700)
    require(path.is_dir() and path.stat().st_mode & 0o077 == 0, 'source_permissions')
    return path


def exclusive(corpus, relative, data):
    path = private_path(corpus, relative)
    directory(corpus, path.parent.relative_to(corpus.path))
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        raise Refusal('artifact_exists') from None
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return path


def json_bytes(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode() + b'\n'


def store(corpus, relative, value):
    return exclusive(corpus, relative, json_bytes(value))


@contextmanager
def locked(corpus):
    path = corpus.private(corpus.path / '.lock')
    require(not (corpus.path / '.lock').is_symlink(), 'unsafe_source_path')
    with path.open('a') as stream:
        os.chmod(path, 0o600)
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def check_frozen(corpus):
    for event in corpus.events():
        if event['event'] == 'sampling_frozen':
            for name in ('plan_path', 'frozen_path'):
                path = private_path(corpus, event[name])
                require(path.is_file() and digest(path.read_bytes()) == event['plan_sha256'], 'plan_changed')


def load_adapter(definition):
    name = definition['adapter']
    require(re.fullmatch(r'[a-z][a-z0-9_]*', name), 'invalid_adapter')
    path = HERE / ('calibration_adapter_' + name + '.py')
    require(path.is_file() and not path.is_symlink() and path.resolve().parent == HERE, 'adapter_missing')
    spec = importlib.util.spec_from_file_location('calibration_adapter_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(all(callable(getattr(module, name, None)) for name in
                ('validate_definition', 'validate_plan', 'probe', 'listing', 'item', 'build', 'request')), 'invalid_adapter')
    require(isinstance(module.EXCLUSION_REASONS, frozenset), 'invalid_adapter')
    return module


def definition_at(path):
    data = Path(path).read_bytes()
    value = json.loads(data)
    core.validate(value, 'calibration_source')
    identifier(value['id'])
    load_adapter(value).validate_definition(value)
    return value, digest(data), data


def remember_definition(corpus, path):
    definition, h, data = definition_at(path)
    target = Path('sources/definitions') / (h + '.json')
    existing = private_path(corpus, target)
    if existing.exists():
        require(existing.read_bytes() == data, 'definition_changed')
    else:
        exclusive(corpus, target, data)
    return definition, h


def find_definition(corpus, h):
    saved = private_path(corpus, Path('sources/definitions') / (h + '.json'))
    candidates = [saved, *sorted((core.ROOT / 'contracts/calibration/sources').glob('*.json'))]
    for path in candidates:
        if path.is_file() and digest(path.read_bytes()) == h:
            definition, found = remember_definition(corpus, path)
            require(found == h, 'definition_changed')
            return definition
    raise Refusal('source_definition_missing')


def predicate(entry, definition):
    require(entry['field'] in definition['listing_fields'], 'unknown_listing_field')
    kind = definition['listing_fields'][entry['field']]['kind']
    require(entry['op'] in (LIST_OPS if kind == 'list' else SINGLE_OPS), 'operator_field_kind')
    if entry['op'] in ('in', 'not_in', 'any_in', 'none_in'):
        require(isinstance(entry['value'], list), 'invalid_predicate_value')
    else:
        require(not isinstance(entry['value'], (list, dict)), 'invalid_predicate_value')


def passes(row, entries):
    for e in entries:
        v, op, wanted = row[e['field']], e['op'], e['value']
        try:
            ok = (v == wanted if op == 'eq' else v in wanted if op == 'in' else
                  v not in wanted if op == 'not_in' else v >= wanted if op == 'gte' else
                  v <= wanted if op == 'lte' else any(x in wanted for x in v) if op == 'any_in' else
                  not any(x in wanted for x in v))
        except TypeError:
            raise Refusal('invalid_predicate_value') from None
        if not ok:
            return False
    return True


def freeze(corpus, path, as_of=None):
    path = corpus.private(path)
    plan = read(path)
    core.validate(plan, 'calibration_sampling_plan')
    identifier(plan['id'])
    definition = find_definition(corpus, plan['source_definition_sha256'])
    current = datetime.now(timezone.utc).date()
    today = date.fromisoformat(as_of) if as_of else current
    require(today <= current, 'as_of_in_future')
    date.fromisoformat(plan['training_cutoff_assumed'])
    if 'window' in plan:
        start, end = (date.fromisoformat(plan['window'][k]) for k in ('start', 'end'))
        require(start <= end < today, 'window_not_past')
    require(('window' in plan) == definition['listing']['date_selected'], 'window_required')
    for entry in plan['eligibility'] + [e for s in plan['strata'] for e in s['where']]:
        predicate(entry, definition)
    require(len({s['name'] for s in plan['strata']}) == len(plan['strata']), 'duplicate_stratum')
    require(len({e['item_id'] for e in plan['excluded_ids']}) == len(plan['excluded_ids']), 'duplicate_exclusion')
    require(plan['limits']['min_manuscript_chars'] <= plan['limits']['max_manuscript_chars'], 'invalid_limits')
    case_schema = read(core.ROOT / 'contracts/schemas/calibration_case_v2.json')
    allowed = case_schema['properties']['providers_allowed']['properties']
    require(all(provider in allowed[kind]['items']['enum'] for kind, providers in plan['providers'].items()
                for provider in providers), 'provider_not_allowed')
    rules = plan['mode_rule']
    require(set(rules[-1]) == {'default'} and all(set(r) == {'field', 'any_of', 'mode'} for r in rules[:-1]), 'invalid_mode_rule')
    for rule in rules[:-1]:
        require(rule['field'] in definition['listing_fields'], 'unknown_listing_field')
    load_adapter(definition).validate_plan(definition, plan)
    require(not any(e['event'] == 'sampling_frozen' and e['plan_id'] == plan['id'] for e in corpus.events()), 'plan_already_frozen')
    h = digest(path.read_bytes())
    # A private, immutable byte copy retains the frozen plan as well as its input binding.
    store_dir = Path('sources/plans') / plan['id']
    if path != private_path(corpus, store_dir / 'plan.json'):
        exclusive(corpus, store_dir / 'plan.json', path.read_bytes())
    corpus.journal('sampling_frozen', plan_id=plan['id'], plan_sha256=h,
                   plan_path=str(path.relative_to(corpus.path)), frozen_path=str(store_dir / 'plan.json'),
                   definition_sha256=plan['source_definition_sha256'], as_of=today.isoformat())
    return {'plan_id': plan['id'], 'plan_sha256': h}


def context(corpus, plan_id):
    identifier(plan_id)
    check_frozen(corpus)
    events = [e for e in corpus.events() if e['event'] == 'sampling_frozen' and e['plan_id'] == plan_id]
    require(len(events) == 1, 'plan_not_frozen')
    event = events[0]
    plan = read(private_path(corpus, event['plan_path']))
    frozen = private_path(corpus, event['frozen_path'])
    require(digest(frozen.read_bytes()) == event['plan_sha256'], 'plan_changed')
    definition = find_definition(corpus, plan['source_definition_sha256'])
    return plan, event['plan_sha256'], definition, load_adapter(definition), Path('sources/plans') / plan_id


def validate_url(url, definition):
    require(isinstance(url, str) and '@' not in url and not re.search(r'[\x00-\x20\x7f]', url), 'unsafe_url')
    match = re.fullmatch(r'https://([A-Za-z0-9.-]+)(/[^#]*)?', url)
    require(bool(match) and match[1].lower() in definition['hosts_allowed'], 'url_not_allowed')
    query = url.partition('?')[2]
    for pair in query.split('&'):
        key = pair.partition('=')[0].replace('+', ' ')
        try:
            key = re.sub(r'%([0-9a-fA-F]{2})', lambda m: chr(int(m[1], 16)), key)
        except ValueError:
            raise Refusal('unsafe_url') from None
        require(key not in {'token', 'key', 'password', 'secret', 'auth'}, 'secret_in_url')


class Recorder:
    """Append a before/after pair for each attempt, and exclusively store its bytes."""
    def __init__(self, corpus, definition, transport, allow_network):
        self.corpus, self.definition = corpus, definition
        self.transport, self.allowed = transport, allow_network
        self.base = Path('sources/requests') / uuid.uuid4().hex
        self.records = []
        self.count = 0
        self.last = 0.0
        root = private_path(corpus, 'sources/requests')
        for log in root.glob('*/requests.jsonl') if root.exists() else []:
            for line in private_path(corpus, log.relative_to(corpus.path)).read_text().splitlines():
                row = json.loads(line)
                if row['phase'] == 'before':
                    self.last = max(self.last, row['sent_at'])

    def append(self, row):
        path = private_path(self.corpus, self.base / 'requests.jsonl')
        directory(self.corpus, self.base)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'ab') as stream:
            stream.write(canonical(row) + b'\n')
            stream.flush()
            os.fsync(stream.fileno())

    def get(self, url):
        require(self.allowed, 'network_not_allowed')
        validate_url(url, self.definition)
        unreachable = True
        for attempt in (1, 2):
            delay = self.definition['min_interval_seconds'] - (time.time() - self.last)
            if delay > 0:
                time.sleep(delay)
            self.count += 1
            self.last = time.time()
            self.append({'phase': 'before', 'url': url, 'time': core.now(), 'sent_at': self.last,
                         'attempt': attempt, 'request': self.count})
            try:
                status, payload, failure = self.transport(url, definition=self.definition, allow_network=self.allowed)
            except Exception:
                status, payload, failure = None, b'', 'fetch_failed'
            unreachable = unreachable and status is None
            if not isinstance(payload, bytes):
                status, payload, failure = None, b'', 'fetch_failed'
            if len(payload) > self.definition['max_response_bytes']:
                payload, failure = payload[:self.definition['max_response_bytes']], 'response_too_large'
            relative = self.base / f'response-{self.count:06d}.bin'
            exclusive(self.corpus, relative, payload)
            row = {'phase': 'after', 'request': self.count, 'attempt': attempt, 'status': status,
                   'byte_count': len(payload), 'sha256': digest(payload), 'stored_path': str(relative),
                   'failure': failure, 'time': core.now()}
            self.append(row)
            self.records.append(row)
            require(status not in (403, 429), 'source_refused')
            if status == 200 and not failure:
                return payload, row
            if attempt == 2:
                require(not unreachable, 'source_unreachable')
                raise Refusal('response_too_large' if failure == 'response_too_large' else 'fetch_failed')
        raise AssertionError

    def binding(self):
        path = self.base / 'requests.jsonl'
        return {'path': str(path), 'sha256': digest(private_path(self.corpus, path).read_bytes())}


def probe(corpus, source, item_id, version, allow_network, listing_page=1):
    identifier(item_id)
    definition, h = remember_definition(corpus, source)
    events = corpus.events()
    drawn_plans = {e['plan_id'] for e in events if e['event'] == 'draw_complete'}
    for event in events:
        if event['event'] == 'draw_complete':
            path = private_path(corpus, event['draw_path'])
            require(digest(path.read_bytes()) == event['draw_sha256'], 'draw_changed')
            draw = read(path)
            require(not any(r['item_id'] == item_id for r in draw['order']), 'item_in_draw')
        if event['event'] == 'listing_frozen' and event['plan_id'] not in drawn_plans:
            listing, _ = artifact(corpus, event['plan_id'], 'listing', 'listing_frozen')
            require(not any(r['item_id'] == item_id for r in listing['rows']), 'item_in_listing')
    adapter = load_adapter(definition)
    recorder = Recorder(corpus, definition, adapter.request, allow_network)
    corpus.journal('source_probe', definition_sha256=h, source_id=definition['id'], item_id=item_id,
                   version=version, results={'request': 'started'}, requests=None)
    try:
        results = adapter.probe(definition, item_id, version, recorder, listing_page=listing_page)
    except Refusal as exc:
        corpus.journal('source_probe', definition_sha256=h, source_id=definition['id'], item_id=item_id,
                       version=version, results={'request': str(exc)},
                       requests=recorder.binding() if recorder.records else None)
        raise
    require(isinstance(results, dict) and results and all(isinstance(v, str) for v in results.values()), 'invalid_probe')
    corpus.journal('source_probe', definition_sha256=h, source_id=definition['id'], item_id=item_id,
                   version=version, results=results, requests=recorder.binding())
    return results


def artifact(corpus, plan_id, name, event_kind):
    events = [e for e in corpus.events() if e['event'] == event_kind and e.get('plan_id') == plan_id]
    require(len(events) == 1, name + '_missing')
    event = events[0]
    path = private_path(corpus, event[name + '_path'])
    require(digest(path.read_bytes()) == event[name + '_sha256'], name + '_changed')
    return read(path), event[name + '_sha256']


def fetch_listing(corpus, plan_id, allow_network):
    plan, ph, definition, adapter, base = context(corpus, plan_id)
    require(allow_network, 'network_not_allowed')
    require(not any(e['event'] == 'listing_frozen' and e.get('plan_id') == plan_id for e in corpus.events()), 'listing_already_frozen')
    require(any(e['event'] == 'source_probe' and e['definition_sha256'] == plan['source_definition_sha256']
                and set(adapter.PROBE_FACTS) <= e['results'].keys()
                and all(x == 'ok' for x in e['results'].values()) for e in corpus.events()), 'source_not_probed')
    recorder = Recorder(corpus, definition, adapter.request, allow_network)
    rows, total = [], None
    page = 1
    while True:
        batch, stated = adapter.listing(definition, plan.get('window'), page, recorder)
        require(type(stated) is int and stated >= 0 and (total is None or total == stated), 'listing_incomplete')
        total = stated
        require(len(batch) <= definition['listing']['per_page'], 'listing_incomplete')
        rows.extend(batch)
        require(len(rows) <= total and len({r['item_id'] for r in rows}) == len(rows), 'listing_incomplete')
        if len(rows) == total:
            break
        require(bool(batch), 'listing_incomplete')
        page += 1
    listing = {'schema_version': 1, 'plan_sha256': ph, 'definition_sha256': plan['source_definition_sha256'],
               'total': total, 'rows': rows, 'requests': recorder.binding()}
    core.validate(listing, 'calibration_listing')
    path = store(corpus, base / 'listing.json', listing)
    corpus.journal('listing_frozen', plan_id=plan_id, listing_path=str(path.relative_to(corpus.path)), listing_sha256=digest(path.read_bytes()))
    return {'total': total, 'listing_sha256': digest(path.read_bytes())}


def mode_for(row, rules):
    for rule in rules:
        if 'default' in rule:
            return rule['default']
        value = row[rule['field']]
        if any(x in rule['any_of'] for x in (value if isinstance(value, list) else [value])):
            return rule['mode']
    raise Refusal('invalid_mode_rule')


def draw_value(plan, ph, listing, lh, probed):
    rows, ineligible = [], []
    excluded = {e['item_id'] for e in plan['excluded_ids']} | set(probed)
    for row in listing['rows']:
        if row.get('ineligibility_reasons'):
            ineligible.append({'item_id': row['item_id'], 'reasons': row['ineligibility_reasons']})
            continue
        if row['item_id'] in excluded or not passes(row, plan['eligibility']):
            continue
        stratum = next((s['name'] for s in plan['strata'] if passes(row, s['where'])), None)
        if stratum is not None:
            rows.append({'item_id': row['item_id'], 'key': digest((plan['seed'] + ':' + row['item_id']).encode()),
                         'stratum': stratum, 'mode': mode_for(row, plan['mode_rule'])})
    rows.sort(key=lambda r: r['key'])
    require(len({r['key'] for r in rows}) == len(rows), 'order_key_collision')
    for position, row in enumerate(rows):
        row['position'] = position
    return {'schema_version': 1, 'plan_sha256': ph, 'listing_sha256': lh,
            'probed_ids': sorted(set(probed)), 'ineligible': ineligible, 'order': rows}


def draw(corpus, plan_id):
    plan, ph, definition, _, base = context(corpus, plan_id)
    require(not any(e['event'] == 'draw_complete' and e.get('plan_id') == plan_id for e in corpus.events()), 'draw_already_complete')
    listing, lh = artifact(corpus, plan_id, 'listing', 'listing_frozen')
    probed = [e['item_id'] for e in corpus.events() if e['event'] == 'source_probe']
    value = draw_value(plan, ph, listing, lh, probed)
    for row in value['order']:
        home = Path('cases') / identifier(f"{definition['id']}_{row['item_id']}_v{plan['item_version']}")
        require(not private_path(corpus, home).exists(), 'case_id_taken')
    core.validate(value, 'calibration_draw')
    path = store(corpus, base / 'draw.json', value)
    corpus.journal('draw_complete', plan_id=plan_id, draw_path=str(path.relative_to(corpus.path)), draw_sha256=digest(path.read_bytes()))
    return {'candidates': len(value['order']), 'draw_sha256': digest(path.read_bytes())}


def state(corpus, plan_id, drawn, adapter):
    built, excluded = {}, {}
    for event in corpus.events():
        if event.get('plan_id') == plan_id and event['event'] in ('case_built', 'candidate_excluded'):
            item_id = event['item_id']
            require(item_id not in built and item_id not in excluded, 'duplicate_candidate_result')
            if event['event'] == 'case_built':
                record = private_path(corpus, event['build_path'])
                require(digest(record.read_bytes()) == event['build_sha256'], 'build_changed')
                built[item_id] = event['case_id']
            else:
                require(event['reason'] in EXCLUSION_REASONS | adapter.EXCLUSION_REASONS, 'unknown_exclusion_reason')
                excluded[item_id] = event['reason']
    # Key failures are outcomes of the key lane, never an operator CLI exclusion.
    by_case = {case: item for item, case in built.items()}
    for event in corpus.events():
        if event['event'] == 'key_prep_failed' and event.get('case_id') in by_case:
            excluded[by_case[event['case_id']]] = 'key_preparation_failed'
    require(set(built) | set(excluded) <= {r['item_id'] for r in drawn['order']}, 'candidate_not_in_draw')
    return built, excluded


def walk(plan, drawn, excluded):
    counts = {s['name']: 0 for s in plan['strata']}
    sizes = {s['name']: s['size'] for s in plan['strata']}
    selected = []
    for row in drawn['order']:
        s = row['stratum']
        if counts[s] == sizes[s] or row['item_id'] in excluded:
            continue
        selected.append(row)
        counts[s] += 1
        if counts == sizes:
            break
    return selected, counts == sizes


def next_candidate(corpus, plan_id, item_id=None):
    plan, ph, definition, adapter, base = context(corpus, plan_id)
    require(not any(e['event'] == 'selection_complete' and e.get('plan_id') == plan_id for e in corpus.events()), 'selection_already_complete')
    drawn, dh = artifact(corpus, plan_id, 'draw', 'draw_complete')
    built, excluded = state(corpus, plan_id, drawn, adapter)
    selected, _ = walk(plan, drawn, excluded)
    row = next((r for r in selected if r['item_id'] not in built), None)
    if item_id is not None:
        require(any(r['item_id'] == item_id for r in drawn['order']), 'item_not_in_draw')
        require(row is not None and row['item_id'] == item_id, 'out_of_order')
    return row, (plan, ph, definition, adapter, base)


def item_fetch(corpus, plan_id, item_id, allow_network):
    row, (plan, _, definition, adapter, base) = next_candidate(corpus, plan_id, item_id)
    require(allow_network, 'network_not_allowed')
    target = base / 'items' / (item_id + '.json')
    require(not private_path(corpus, target).exists(), 'item_already_fetched')
    recorder = Recorder(corpus, definition, adapter.request, allow_network)
    try:
        payload, response = adapter.item(definition, item_id, plan['item_version'], recorder)
        receipt = {'status': 'ok', 'response': response, 'requests': recorder.binding()}
    except Refusal as exc:
        if str(exc) not in ('fetch_failed', 'response_too_large'):
            raise
        receipt = {'status': 'xml_too_large' if str(exc) == 'response_too_large' else 'fetch_failed',
                   'requests': recorder.binding()}
    store(corpus, target, receipt)
    return {'item_id': item_id, 'status': receipt['status']}


def normalize(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text).casefold())


def leak_check(manuscript, marker_text, documents, references, parameters, markers):
    m = normalize(manuscript)
    n = parameters['window_chars']
    overlap_windows = short_paragraphs = 0
    for doc in [*documents, *references]:
        text = normalize(doc['text'])
        for i in range(max(0, len(text) - n + 1)):
            overlap_windows += 1
            require(text[i:i+n] not in m, 'leak_overlap')
        for paragraph in doc['text'].splitlines():
            value = normalize(paragraph)
            if parameters['min_paragraph_chars'] <= len(value) < n:
                short_paragraphs += 1
                require(value not in m, 'leak_paragraph')
    marker_hash = digest(marker_text.encode())
    marker_text = normalize(marker_text)
    for marker in markers:
        require(normalize(marker) not in marker_text, 'marker_present')
    return {'parameters': parameters, 'manuscript_sha256': digest(manuscript.encode()),
            'marker_text_sha256': marker_hash, 'document_sha256': [digest(d['text'].encode()) for d in documents],
            'reference_sha256': [digest(d['text'].encode()) for d in references],
            'overlap_windows_checked': overlap_windows, 'short_paragraphs_checked': short_paragraphs,
            'markers_checked': len(markers), 'result': 'ok'}


def build_case(corpus, plan_id, item_id):
    row, (plan, ph, definition, adapter, base) = next_candidate(corpus, plan_id, item_id)
    receipt_path = private_path(corpus, base / 'items' / (item_id + '.json'))
    require(receipt_path.exists(), 'item_not_fetched')
    receipt = read(receipt_path)
    require(receipt['status'] in ('ok', 'fetch_failed', 'xml_too_large'), 'invalid_item_receipt')
    try:
        require(receipt['status'] == 'ok', receipt['status'])
        response = receipt['response']
        raw = private_path(corpus, response['stored_path']).read_bytes()
        require(digest(raw) == response['sha256'], 'response_changed')
        require(digest(private_path(corpus, receipt['requests']['path']).read_bytes()) == receipt['requests']['sha256'], 'requests_changed')
        result = adapter.build(definition, raw, plan)
        require(result['licence'] in plan['licence_allow'], 'licence_not_allowed')
        manuscript = result['manuscript']
        require(len(manuscript) >= plan['limits']['min_manuscript_chars'], 'manuscript_too_short')
        require(len(manuscript) <= plan['limits']['max_manuscript_chars'], 'manuscript_too_long')
        leak = leak_check(manuscript, result['marker_text'], result['documents'], result['leak_references'], plan['leak'], definition['markers'])
    except Refusal as exc:
        reason = str(exc)
        require(reason in EXCLUSION_REASONS | adapter.EXCLUSION_REASONS, reason)
        corpus.journal('candidate_excluded', plan_id=plan_id, item_id=item_id, position=row['position'], reason=reason)
        return {'item_id': item_id, 'excluded': reason}
    case_id = identifier(f"{definition['id']}_{item_id}_v{plan['item_version']}")
    record = {'schema_version': 1, 'definition_sha256': plan['source_definition_sha256'], 'plan_sha256': ph,
              'item_id': item_id, 'version': str(plan['item_version']), 'requests': [receipt['requests']],
              'response_sha256': response['sha256'], 'licence': result['licence'], 'licence_matched': result['licence'],
              'parser': result['parser'], 'accounting': result['facts']['accounting'], 'facts': result['facts'], 'leak': leak,
              'training_cutoff_assumed': plan['training_cutoff_assumed'],
              'public_before_assumed_cutoff': result['manuscript_public_since'] <= plan['training_cutoff_assumed']}
    core.validate(record, 'calibration_source_record')
    record_bytes = json_bytes(record)
    docs = result['documents'] if plan['timing'] == 'retrospective' else []
    outcome = {'kind': plan['outcome_kind'], 'status': 'pending'}
    if plan['timing'] == 'retrospective':
        require(plan['outcome_kind'] == 'graded', 'adapter_outcome_kind')
        outcome.update(status='known', grades=result['grades'], decision_date=result['decision_date'])
    case = {'schema_version': 2, 'id': case_id, 'research_mode': row['mode'],
            'venue_profile_id': plan['venue_profile_id'], 'submission_round': 1, 'split': 'test', 'spent_at': None,
            'providers_allowed': plan['providers'], 'timing': plan['timing'], 'outcome': outcome,
            'manuscript': {'path': 'manuscript.txt', 'sha256': digest(manuscript.encode())},
            'decision_documents': [{'id': d['id'], 'role': d['role'], 'path': 'decision/' + d['id'] + '.txt',
                                    'sha256': digest(d['text'].encode())} for d in docs],
            'source': {'source_id': definition['id'], 'item_id': item_id, 'version': str(plan['item_version']),
                       'draw_position': row['position'], 'manuscript_public_since': result['manuscript_public_since'],
                       'record_sha256': digest(record_bytes)}}
    core.validate(case, 'calibration_case')
    home = Path('cases') / case_id
    case_files = {'manuscript.txt': manuscript.encode(), 'source.json': record_bytes, 'case.json': json_bytes(case)}
    case_files.update({'decision/' + d['id'] + '.txt': d['text'].encode() for d in docs})
    home_path = private_path(corpus, home)
    recovering = home_path.exists()
    if recovering:
        require(home_path.is_dir(), 'case_exists')
        entries = list(home_path.rglob('*'))
        expected_paths = set(case_files) | ({'decision'} if docs else set())
        require({str(p.relative_to(home_path)) for p in entries} <= expected_paths, 'case_exists')
        for name, data in case_files.items():
            path = private_path(corpus, home / name)
            if path.exists():
                require(path.is_file() and path.read_bytes() == data, 'case_exists')
        decision_path = private_path(corpus, home / 'decision')
        require(not decision_path.exists() or decision_path.is_dir(), 'case_exists')
    source_files = {}
    for i, reference in enumerate(result['leak_references']):
        source_files[base / 'leak_references' / item_id / f'{i:04d}.txt'] = reference['text'].encode()
    if plan['timing'] == 'prospective':
        for d in result['documents']:
            source_files[base / 'leak_references' / item_id / (d['id'] + '.txt')] = d['text'].encode()
    for relative, data in source_files.items():
        path = private_path(corpus, relative)
        if path.exists():
            require(path.is_file() and path.read_bytes() == data, 'artifact_exists')
        else:
            exclusive(corpus, relative, data)
    for name, data in case_files.items():
        if not private_path(corpus, home / name).exists():
            exclusive(corpus, home / name, data)
    build_relative = base / 'builds' / (item_id + '.json')
    build_path = private_path(corpus, build_relative)
    if build_path.exists():
        require(build_path.is_file() and build_path.read_bytes() == record_bytes, 'artifact_exists')
    else:
        exclusive(corpus, build_relative, record_bytes)
    corpus.journal('case_built', plan_id=plan_id, item_id=item_id, case_id=case_id, position=row['position'],
                   build_sha256=digest(record_bytes), build_path=str(build_path.relative_to(corpus.path)))
    return {'case_id': case_id, 'position': row['position'], 'build_sha256': digest(record_bytes)}


def selection_value(plan, ph, lh, dh, drawn, built, excluded):
    selected, full = walk(plan, drawn, excluded)
    require(full, 'stratum_short')
    require(all(r['item_id'] in built for r in selected), 'candidate_pending')
    return {'schema_version': 1, 'plan_sha256': ph, 'listing_sha256': lh, 'draw_sha256': dh,
            'selected': [{'case_id': built[r['item_id']], **{k: r[k] for k in ('item_id', 'position', 'stratum', 'mode')}} for r in selected],
            'excluded': [{'item_id': r['item_id'], 'position': r['position'], 'reason': excluded[r['item_id']]}
                         for r in drawn['order'] if r['item_id'] in excluded]}


def select(corpus, plan_id, verify=False):
    plan, ph, _, adapter, base = context(corpus, plan_id)
    listing, lh = artifact(corpus, plan_id, 'listing', 'listing_frozen')
    drawn, dh = artifact(corpus, plan_id, 'draw', 'draw_complete')
    draw_event = next(e for e in corpus.events() if e['event'] == 'draw_complete' and e['plan_id'] == plan_id)
    probed = [e['item_id'] for e in corpus.events() if e['event'] == 'source_probe' and e['sequence'] < draw_event['sequence']]
    require(drawn == draw_value(plan, ph, listing, lh, probed), 'draw_mismatch')
    built, excluded = state(corpus, plan_id, drawn, adapter)
    value = selection_value(plan, ph, lh, dh, drawn, built, excluded)
    core.validate(value, 'calibration_selection')
    for row in value['selected']:
        try:
            core_case, key = corpus.case(row['case_id'], include_key=plan['require_keys'])
            require(not plan['require_keys'] or key is not None, 'key_pending')
        except (OSError, ValueError, KeyError, TypeError):
            raise Refusal('key_pending' if plan['require_keys'] else 'case_changed') from None
        require(core_case['source']['draw_position'] == row['position'], 'case_changed')
    if verify:
        saved, _ = artifact(corpus, plan_id, 'selection', 'selection_complete')
        require(saved == value, 'selection_mismatch')
        return {'verified': True, 'selected': len(value['selected'])}
    require(not any(e['event'] == 'selection_complete' and e.get('plan_id') == plan_id for e in corpus.events()), 'selection_already_complete')
    path = store(corpus, base / 'selection.json', value)
    corpus.journal('selection_complete', plan_id=plan_id, plan_sha256=ph, listing_sha256=lh, draw_sha256=dh,
                   selection_sha256=digest(path.read_bytes()), selection_path=str(path.relative_to(corpus.path)), selected=value['selected'])
    return {'selected': len(value['selected']), 'selection_sha256': digest(path.read_bytes()), 'selection_path': str(path.relative_to(corpus.path))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('probe')
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--item', required=True)
    p.add_argument('--version', type=int, required=True)
    p.add_argument('--listing-page', type=int, default=1)
    p.add_argument('--allow-network', action='store_true')
    p = sub.add_parser('sampling').add_subparsers(dest='action', required=True).add_parser('freeze')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--as-of')
    p = sub.add_parser('listing').add_subparsers(dest='action', required=True).add_parser('fetch')
    p.add_argument('--plan-id', required=True)
    p.add_argument('--allow-network', action='store_true')
    for command in ('draw', 'item', 'build-case', 'build-next', 'select'):
        p = sub.add_parser(command)
        if command == 'item':
            p = p.add_subparsers(dest='action', required=True).add_parser('fetch')
        if command == 'select':
            nested = p.add_subparsers(dest='action', required=True)
            for action in ('finalize', 'verify'):
                nested.add_parser(action).add_argument('--plan-id', required=True)
            continue
        p.add_argument('--plan-id', required=True)
        if command in ('item', 'build-case'):
            p.add_argument('--item', required=True)
        if command in ('item', 'build-next'):
            p.add_argument('--allow-network', action='store_true')
    args = parser.parse_args(argv)
    try:
        corpus = core.Corpus(args.corpus)
        with locked(corpus):
            check_frozen(corpus)
            if args.command == 'probe':
                require(args.version >= 1, 'invalid_version')
                require(args.listing_page >= 1, 'invalid_listing_page')
                require(args.allow_network, 'network_not_allowed')
                result = probe(corpus, args.source, args.item, args.version, args.allow_network, args.listing_page)
            elif args.command == 'sampling':
                result = freeze(corpus, args.plan, args.as_of)
            elif args.command == 'listing':
                result = fetch_listing(corpus, args.plan_id, args.allow_network)
            elif args.command == 'draw':
                result = draw(corpus, args.plan_id)
            elif args.command == 'item':
                result = item_fetch(corpus, args.plan_id, args.item, args.allow_network)
            elif args.command == 'build-case':
                result = build_case(corpus, args.plan_id, args.item)
            elif args.command == 'select':
                result = select(corpus, args.plan_id, args.action == 'verify')
            else:
                require(args.allow_network, 'network_not_allowed')
                results = []
                consecutive_exclusions = 0
                while True:
                    row, ctx = next_candidate(corpus, args.plan_id)
                    if row is None:
                        break
                    receipt = private_path(corpus, ctx[4] / 'items' / (row['item_id'] + '.json'))
                    if not receipt.exists():
                        item_fetch(corpus, args.plan_id, row['item_id'], args.allow_network)
                    built = build_case(corpus, args.plan_id, row['item_id'])
                    results.append(built)
                    consecutive_exclusions = consecutive_exclusions + 1 if 'excluded' in built else 0
                    require(consecutive_exclusions < 3, 'consecutive_exclusions')
                result = {'results': results}
        print(json.dumps(result, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        print(str(exc) if isinstance(exc, Refusal) else 'invalid_source_input', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
