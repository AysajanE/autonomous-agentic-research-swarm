#!/usr/bin/env python3.11
"""Private, append-only literature watch. Lexical candidates require adjudication."""
import argparse
from collections import Counter
from datetime import date, datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

CONTRACTS = Path(__file__).resolve().parents[1] / 'contracts/litwatch'
MODES = ('empirical', 'modeling', 'hybrid')
VERDICTS = ('overlaps_contribution', 'related_not_overlapping', 'not_relevant')
PAPER_FIELDS = ('key', 'title', 'abstract', 'date', 'url', 'doi', 'authors')
MAX_JSON_DEPTH = 64


class Refusal(ValueError):
    pass


def check(condition, reason):
    if not condition:
        raise Refusal(reason)


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(',', ':')) + '\n').encode('utf-8')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    try:
        return json.loads(Path(path).read_bytes())
    except (OSError, ValueError, UnicodeError):
        raise Refusal('invalid_json_input') from None


def reference(path):
    return {'path': str(path), 'sha256': sha(Path(path).read_bytes())}


def timestamp(value=None):
    value = value or datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    check(bool(re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z', value)), 'invalid_as_of')
    try:
        datetime.strptime(value, '%Y-%m-%dT%H:%M:%SZ')
    except ValueError:
        raise Refusal('invalid_as_of') from None
    return value


def moment(value):
    return datetime.strptime(value, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)


def project_id(value):
    check(bool(re.fullmatch(r'[a-z][a-z0-9_-]{1,39}', value)), 'invalid_project_id')
    return value


def verify_manifest():
    try:
        manifest = read_json(CONTRACTS / 'manifest.json')
    except Refusal:
        raise Refusal('manifest_mismatch:manifest.json') from None
    check(isinstance(manifest, dict) and isinstance(manifest.get('files'), dict),
          'manifest_mismatch:manifest.json')
    for name in ('policy.json', 'stopwords.txt'):
        path = CONTRACTS / name
        check(path.is_file() and sha(path.read_bytes()) == manifest['files'].get(name),
              'manifest_mismatch:' + name)
    return read_json(CONTRACTS / 'policy.json'), set((CONTRACTS / 'stopwords.txt').read_text().split())


def term_spans(text, stopwords):
    normalized = unicodedata.normalize('NFKC', text).casefold()
    spans = []
    start = None
    for i, char in enumerate(normalized + ' '):
        if char.isalnum():
            if start is None:
                start = i
        elif start is not None:
            token = normalized[start:i]
            if len(token) >= 3 and token not in stopwords:
                spans.append((token, start, i))
            start = None
    return normalized, spans


def terms(text, stopwords):
    return [token for token, _, _ in term_spans(text, stopwords)[1]]


def normalized_title(text, stopwords):
    return ' '.join(terms(text, stopwords))


def private_directory(path):
    check(not path.is_symlink(), 'unsafe_store_path')
    if not path.exists():
        path.mkdir(mode=0o700)
    check(path.is_dir() and not path.stat().st_mode & 0o077, 'unsafe_store_permissions')
    check(not os.path.lexists(path / '.git'), 'portfolio_home_in_git_worktree')


class Store:
    def __init__(self, home):
        check(bool(home), 'portfolio_home_not_configured')
        self.home = Path(home).expanduser().resolve()
        check(self.home.is_dir(), 'portfolio_home_missing')
        check(not any(os.path.lexists(p / '.git') for p in (self.home, *self.home.parents)),
              'portfolio_home_in_git_worktree')
        check(not self.home.stat().st_mode & 0o077, 'portfolio_home_permissions')
        self.root = self.home / 'litwatch'
        private_directory(self.root)
        self.fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        fcntl.flock(self.fd, fcntl.LOCK_EX)

    def close(self):
        os.close(self.fd)

    def path(self, relative, parents=False):
        target = self.root / relative
        check(target.is_relative_to(self.root) and '..' not in target.parts, 'unsafe_store_path')
        current = self.root
        for part in target.relative_to(self.root).parts[:-1]:
            current = current / part
            if parents or current.exists() or current.is_symlink():
                private_directory(current)
        check(not target.is_symlink(), 'unsafe_store_path')
        if target.exists():
            check(not target.stat().st_mode & 0o077, 'unsafe_store_permissions')
        return target

    def write(self, relative, data):
        path = self.path(relative, parents=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        except FileExistsError:
            raise Refusal('record_already_exists') from None
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        return path

    def append(self, relative, value):
        self.append_bytes(relative, canonical(value))

    def append_bytes(self, relative, data):
        path = self.path(relative, parents=True)
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'ab') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())

    def journal(self, relative):
        path = self.path(relative)
        return [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []

    def records(self, pattern):
        return [(self.path(str(p.relative_to(self.root))), read_json(self.path(str(p.relative_to(self.root)))))
                for p in sorted(self.root.glob(pattern))]

    def identifier(self, prefix, stamp, folder, suffix='.json'):
        base = prefix + stamp.replace('-', '').replace(':', '')
        index = 1
        while self.path(f'{folder}/{base}-{index:04d}{suffix}').exists():
            index += 1
        return f'{base}-{index:04d}'


def contains_value(value, wanted):
    if isinstance(value, dict):
        return any(contains_value(v, wanted) for v in value.values())
    if isinstance(value, list):
        return any(contains_value(v, wanted) for v in value)
    return isinstance(value, str) and value == wanted


def current_profile(store, project):
    profiles = store.records(f'{project}/profiles/profile-*.json')
    check(profiles, 'no_profile')
    return max(profiles, key=lambda row: (row[1]['created_at'], row[0].name))


def derive(args, store, policy, stopwords, stamp):
    project = project_id(args.project)
    memo_path = Path(args.memo).resolve()
    memo = read_json(memo_path)
    check(isinstance(memo, dict) and all(isinstance(memo.get(k), str) and memo[k].strip()
          for k in ('title', 'question', 'central_claim', 'claim_type', 'mode'))
          and memo['mode'] in MODES and isinstance(memo.get('closest_work'), list), 'invalid_memo')
    memo_ref = reference(memo_path)
    lock_ref, lock_binding = None, None
    if args.lock:
        lock_path = Path(args.lock).resolve()
        lock = read_json(lock_path)
        check(contains_value(lock, memo_ref['sha256']), 'memo_not_in_lock')
        lock_binding = 'memo_listed_in_lock'
        if isinstance(lock, dict) and 'chosen_candidate' in lock:
            chosen = lock['chosen_candidate']
            check(isinstance(chosen, str) and bool(chosen) and memo.get('id') == chosen,
                  'memo_not_chosen_design')
            inventory = lock.get('sha256')
            check(isinstance(inventory, dict) and any(
                re.fullmatch(r'candidates/[^/]+\.json', name) and digest == memo_ref['sha256']
                for name, digest in inventory.items()), 'memo_not_chosen_design')
            lock_binding = 'chosen_candidate'
        lock_ref = reference(lock_path)
    stream = terms(' '.join(memo[k] for k in ('title', 'question', 'central_claim')), stopwords)
    check(stream, 'empty_claim_terms')
    counts = Counter(stream)
    ranked = sorted(counts, key=lambda word: (-counts[word], stream.index(word)))
    queries = [{'text': memo['title'], 'origin': 'derived'},
               {'text': ' '.join(ranked[:policy['top_terms']]), 'origin': 'derived'}]
    if args.add_query:
        check(all((args.reason, args.by_role, args.by_family)), 'added_query_attribution_required')
        queries.append({'text': args.add_query, 'origin': 'added', 'reason': args.reason,
                        'by_role': args.by_role, 'by_family': args.by_family})
    else:
        check(not any((args.reason, args.by_role, args.by_family)), 'added_query_required')
    anchors, supplied_by, anchor_ref = [], None, None
    if args.anchors_file:
        anchor_path = Path(args.anchors_file).resolve()
        value = read_json(anchor_path)
        check(isinstance(value, dict) and value.get('by_role') == 'principal'
              and isinstance(value.get('by_family'), str) and value['by_family'].strip()
              and isinstance(value.get('groups'), list), 'invalid_anchors')
        names = set()
        for group in value['groups']:
            check(isinstance(group, dict) and set(group) == {'name', 'any_of'}
                  and isinstance(group['name'], str) and group['name'].strip()
                  and group['name'] not in names and isinstance(group['any_of'], list)
                  and group['any_of'] and all(isinstance(p, str) and terms(p, stopwords)
                                            for p in group['any_of']), 'invalid_anchors')
            names.add(group['name'])
        anchors = value['groups']
        supplied_by = {k: value[k] for k in ('by_role', 'by_family')}
        anchor_ref = reference(anchor_path)
    known = {'dois': set(), 'titles': set(), 'keys': set()}
    skipped = dict.fromkeys(known, 0)

    def remember(kind, identity):
        if identity:
            known[kind].add(identity)
        else:
            skipped[kind] += 1

    for item in memo['closest_work']:
        key = item if isinstance(item, str) else item.get('literature_key') if isinstance(item, dict) else None
        check(isinstance(key, str), 'invalid_closest_work')
        remember('keys', key.strip().casefold())
    corpus_refs = []
    for name in args.corpus_manifest:
        path = Path(name).resolve()
        corpus = read_json(path)
        check(isinstance(corpus, dict) and corpus.get('schema_version') == 'research_swarm.literature_manifest.v1'
              and isinstance(corpus.get('entries'), list), 'invalid_corpus_manifest')
        for entry in corpus['entries']:
            check(isinstance(entry, dict) and isinstance(entry.get('title'), str)
                  and isinstance(entry.get('citekey'), str)
                  and (entry.get('doi') is None or isinstance(entry['doi'], str)), 'invalid_corpus_entry')
            remember('titles', normalized_title(entry['title'], stopwords))
            remember('keys', entry['citekey'].strip().casefold())
            remember('dois', (entry.get('doi') or '').strip().lower())
        corpus_refs.append(reference(path))
    cadence = args.cadence_days if args.cadence_days is not None else policy['cadence_days']
    check(cadence > 0, 'invalid_cadence')
    folder = f'{project}/profiles'
    identifier = store.identifier('profile-', stamp, folder)
    profile = {'schema_version': 'research_swarm.litwatch_profile.v1', 'profile_id': identifier,
               'project_id': project, 'created_at': stamp, 'basis': 'design_locked' if lock_ref else 'unlocked_draft',
               'memo': memo_ref, 'lock': lock_ref, 'lock_binding': lock_binding,
               'design': {k: memo[k] for k in ('title', 'question', 'central_claim', 'claim_type', 'mode', 'closest_work')},
               'rule': 'derive_v1', 'policy_sha256': sha((CONTRACTS / 'policy.json').read_bytes()),
               'stopwords_sha256': sha((CONTRACTS / 'stopwords.txt').read_bytes()), 'queries': queries,
               'claim_terms': sorted(set(stream)), 'anchors': anchors, 'anchors_supplied_by': supplied_by,
               'anchors_source': anchor_ref, 'known': {k: sorted(v) for k, v in known.items()},
               'skipped_empty_identities': skipped, 'corpus_manifests': corpus_refs, 'cadence_days': cadence}
    path = store.write(f'{folder}/{identifier}.json', canonical(profile))
    return {'path': str(path), 'profile': profile}


def dotted(value, path):
    for part in path.split('.') if path else []:
        if isinstance(value, list) and part.isdigit():
            value = value[int(part)]
        else:
            value = value[part]
    return value


def paper_list(items):
    check(isinstance(items, list), 'malformed_payload')
    pending = [items]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            try:
                value.encode('utf-8')
            except UnicodeError:
                raise Refusal('malformed_payload') from None
        elif isinstance(value, dict):
            pending.extend(value.keys())
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    papers = []
    for item in items:
        check(isinstance(item, dict) and isinstance(item.get('title'), str)
              and bool(item['title'].strip()), 'malformed_payload')
        paper = {field: item.get(field) for field in PAPER_FIELDS}
        for field in PAPER_FIELDS[:-1]:
            check(paper[field] is None or isinstance(paper[field], str), 'malformed_payload')
        paper['abstract'] = paper['abstract'] or ''
        paper['authors'] = paper['authors'] or []
        check(isinstance(paper['authors'], list) and all(isinstance(a, str) for a in paper['authors']),
              'malformed_payload')
        papers.append(paper)
    return papers


def payload_json(payload, maximum):
    """Bound bytes and structural nesting before invoking the JSON decoder."""
    check(len(payload) <= maximum, 'response_too_large')
    depth, quoted, escaped = 0, False, False
    for byte in payload:
        if quoted:
            if escaped:
                escaped = False
            elif byte == 92:
                escaped = True
            elif byte == 34:
                quoted = False
        elif byte == 34:
            quoted = True
        elif byte in (91, 123):
            depth += 1
            check(depth <= MAX_JSON_DEPTH, 'malformed_payload')
        elif byte in (93, 125):
            depth -= 1
    try:
        return json.loads(payload.decode('utf-8-sig'))
    except (ValueError, UnicodeError, RecursionError):
        raise Refusal('malformed_payload') from None


def safe_request(entry, query_text, since, limit):
    request = {'adapter': entry['adapter']}
    if entry['adapter'] == 'recorded':
        request.update(query=query_text, since=since, limit=limit)
    else:
        request.update(method='GET', url=entry['config']['url_template'].format(
            query=quote_query(query_text), since=since or '', limit=limit))
        secrets = [os.environ.get(name) for name in entry['config']['headers_env'].values()]
        description = json.dumps(request, ensure_ascii=False)
        check(not any(secret and (secret in request['url'] or secret in description)
                      for secret in secrets), 'secret_in_request')
    return request


class Recorded:
    def __init__(self, config, maximum):
        self.directory = Path(config['dir']).expanduser().resolve()
        self.maximum = maximum

    def search(self, query_text, *, since, limit):
        index = read_json(self.directory / 'index.json')
        check(isinstance(index, dict), 'invalid_recording_index')
        check(query_text in index, 'no_recording')
        check(isinstance(index[query_text], str), 'invalid_recording_index')
        path = (self.directory / index[query_text]).resolve()
        check(path.is_relative_to(self.directory), 'unsafe_recording_path')
        with path.open('rb') as stream:
            payload = stream.read(self.maximum + 1)
        return ({'adapter': 'recorded', 'query': query_text, 'since': since, 'limit': limit,
                 'path': str(path)}, payload, 'recorded')

    def parse(self, payload):
        return paper_list(payload_json(payload, self.maximum))


def _http_get(url, *, headers, timeout, maximum):
    """The only network import and call. Refuse redirects to unconfigured destinations."""
    import urllib.request

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, response_headers, newurl):
            return None

    try:
        opener = urllib.request.build_opener(NoRedirect)
        request = urllib.request.Request(url, headers=headers, method='GET')
        with opener.open(request, timeout=timeout) as response:
            return response.read(maximum + 1)
    except Exception:
        raise Refusal('http_request_failed') from None


def quote_query(text):
    # Percent encoding without importing any network module outside _http_get.
    return ''.join(chr(byte) if byte in b'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~'
                   else f'%{byte:02X}' for byte in text.encode('utf-8'))


class HttpJson:
    def __init__(self, config, maximum):
        self.config, self.maximum = config, maximum

    def search(self, query_text, *, since, limit):
        headers = {}
        for name, env_name in self.config['headers_env'].items():
            check(bool(os.environ.get(env_name)), 'header_env_missing')
            headers[name] = os.environ[env_name]
        request = safe_request({'adapter': 'http_json', 'config': self.config}, query_text, since, limit)
        url = request['url']
        try:
            payload = _http_get(url, headers=headers, timeout=self.config['timeout_seconds'], maximum=self.maximum)
        except Exception:
            raise Refusal('http_request_failed') from None
        # A response reflecting credentials is not safe to persist, even as raw evidence.
        secrets = [v for v in headers.values() if v]
        check(not any(s.encode() in payload for s in secrets), 'secret_in_response')
        decoded = json.dumps(payload_json(payload, self.maximum), ensure_ascii=False)
        check(not any(s in decoded for s in secrets), 'secret_in_response')
        return request, payload, 'live'

    def parse(self, payload):
        items = dotted(payload_json(payload, self.maximum), self.config['items_path'])
        check(isinstance(items, list), 'malformed_payload')
        return paper_list([{field: dotted(item, path) for field, path in self.config['fields'].items()}
                           for item in items])


ADAPTERS = {'recorded': Recorded, 'http_json': HttpJson}


def sources(store):
    path = store.path('sources.json')
    check(path.exists(), 'no_source_configured')
    entries = read_json(path)
    check(isinstance(entries, list), 'invalid_sources')
    result = {}
    for entry in entries:
        check(isinstance(entry, dict) and set(entry) == {'id', 'adapter', 'config'}, 'invalid_sources')
        identifier = entry['id']
        check(isinstance(identifier, str) and identifier.strip(), 'invalid_source_id')
        check(identifier not in result and entry['adapter'] in ADAPTERS
              and isinstance(entry['config'], dict), 'invalid_sources')
        config = entry['config']
        if entry['adapter'] == 'recorded':
            check(set(config) == {'dir'} and isinstance(config['dir'], str) and config['dir'], 'invalid_recorded_config')
        else:
            check(set(config) == {'url_template', 'items_path', 'fields', 'timeout_seconds', 'headers_env'},
                  'invalid_http_config')
            template = config['url_template']
            check(isinstance(template, str) and template.startswith('https://'), 'https_required')
            check(bool(re.fullmatch(r'https://[^/\s?#@{}:]+(?::[0-9]+)?(?:[/?][^\s#]*)?', template)), 'invalid_url_template')
            check(all(token in ('query', 'since', 'limit') for token in re.findall(r'\{([^{}]*)\}', template))
                  and '{' not in re.sub(r'\{(query|since|limit)\}', '', template)
                  and '}' not in re.sub(r'\{(query|since|limit)\}', '', template), 'invalid_url_template')
            check(isinstance(config['items_path'], str) and isinstance(config['fields'], dict)
                  and set(config['fields']) == set(PAPER_FIELDS)
                  and all(isinstance(v, str) and v for v in config['fields'].values()), 'invalid_http_fields')
            check(type(config['timeout_seconds']) in (int, float) and 0 < config['timeout_seconds'] <= 300,
                  'invalid_http_timeout')
            check(isinstance(config['headers_env'], dict) and all(
                isinstance(k, str) and bool(re.fullmatch(r'[A-Za-z0-9-]+', k))
                and isinstance(v, str) and bool(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', v))
                for k, v in config['headers_env'].items()), 'invalid_headers_env')
        result[identifier] = entry
    check(result, 'no_source_configured')
    return result


def overlap(paper, profile, policy, stopwords):
    text, spans = term_spans(paper['title'] + '\n' + paper['abstract'], stopwords)
    tokens = [row[0] for row in spans]
    matched = sorted(set(profile['claim_terms']) & set(tokens))
    raw_coverage = len(matched) / len(profile['claim_terms'])
    hits = []
    for group in profile['anchors']:
        hit = {'name': group['name'], 'phrase': None, 'excerpt': None}
        for phrase in group['any_of']:
            needle = terms(phrase, stopwords)
            index = next((i for i in range(len(tokens) - len(needle) + 1)
                          if tokens[i:i + len(needle)] == needle), None)
            if index is not None:
                start, end = spans[index][1], spans[index + len(needle) - 1][2]
                left = max(0, start - max(0, policy['excerpt_chars'] - (end - start)) // 2)
                hit.update(phrase=phrase, excerpt=text[left:left + policy['excerpt_chars']])
                break
        hits.append(hit)
    all_hit = all(hit['phrase'] is not None for hit in hits)
    level = None
    if raw_coverage >= policy['collision_coverage'] and all_hit:
        level = 'collision'
    elif raw_coverage >= policy['near_coverage'] or (bool(hits) and all_hit):
        level = 'near'
    return {'level': level, 'matched_terms': matched, 'coverage': round(raw_coverage, 6), 'anchors': hits}


def classify(paper, profile, stopwords, seen):
    title = normalized_title(paper['title'], stopwords)
    doi = (paper['doi'] or '').strip().lower()
    key = doi or sha(title.encode())
    known = profile['known']
    source_key = (paper['key'] or '').strip().casefold()
    if ((doi and doi in known['dois']) or (title and title in known['titles'])
            or ((doi or title) and key.casefold() in known['keys'])
            or (source_key and source_key in known['keys'])):
        category = 'known'
    else:
        category = 'seen' if key in seen else 'new'
    return key, category


def scan(args, store, policy, stopwords, stamp):
    project = project_id(args.project)
    profile_path, profile = current_profile(store, project)
    if profile['lock']:
        lock_path = Path(profile['lock']['path'])
        check(lock_path.is_file(), 'lock_missing')
        check(sha(lock_path.read_bytes()) == profile['lock']['sha256'], 'profile_stale')
    check(profile['policy_sha256'] == sha((CONTRACTS / 'policy.json').read_bytes())
          and profile['stopwords_sha256'] == sha((CONTRACTS / 'stopwords.txt').read_bytes()), 'profile_stale')
    configured = sources(store)
    sources_ref = reference(store.path('sources.json'))
    selected = list(dict.fromkeys(args.source))
    check(all(name in configured for name in selected), 'source_not_configured')
    check(args.allow_network or all(configured[name]['adapter'] != 'http_json' for name in selected), 'network_not_allowed')
    check(args.limit > 0, 'invalid_limit')
    if args.since:
        try:
            check(date.fromisoformat(args.since).isoformat() == args.since, 'invalid_since')
        except ValueError:
            raise Refusal('invalid_since') from None
    scan_id = store.identifier('scan-', stamp, f'{project}/scans', suffix='')
    folder = f'{project}/scans/{scan_id}'
    profile_ref = reference(profile_path)
    seen = {row['key'] for row in store.journal(f'{project}/seen.jsonl')}
    profile_seen = {paper['key'] for _, old in store.records(f'{project}/scans/*/scan.json')
                    if old['profile']['sha256'] == profile_ref['sha256']
                    for row in old['queries'] if row['status'] == 'ok' for paper in row['papers']}
    rows, unique, candidates = [], {}, {}
    responses = []
    live = any(configured[name]['adapter'] == 'http_json' for name in selected)
    # A secret in any request refuses the scan before the first request is sent.
    for query in profile['queries']:
        for source_id in selected:
            try:
                safe_request(configured[source_id], query['text'], args.since, args.limit)
            except Exception as exc:
                if isinstance(exc, Refusal) and str(exc) == 'secret_in_request':
                    raise
    for query_index, query in enumerate(profile['queries']):
        for source_index, source_id in enumerate(selected):
            entry = configured[source_id]
            row = {'query_index': query_index, 'text': query['text'], 'origin': query['origin'], 'source': source_id,
                   'request': None, 'response': None, 'result_count': 0, 'papers': [], 'status': 'ok'}
            try:
                row['request'] = safe_request(entry, query['text'], args.since, args.limit)
                adapter = ADAPTERS[entry['adapter']](entry['config'], policy['max_response_bytes'])
                request, payload, transport = adapter.search(query['text'], since=args.since, limit=args.limit)
                row['request'], row['transport'] = request, transport
                response_relative = f'{folder}/responses/q{query_index:03d}-s{source_index:03d}.bin'
                row['response'] = {'path': str(store.path(response_relative)), 'sha256': sha(payload), 'size': len(payload)}
                responses.append((response_relative, payload))
                check(len(payload) <= policy['max_response_bytes'], 'response_too_large')
                papers = adapter.parse(payload)
                row['result_count'] = len(papers)
                query_candidates = {}
                for item_index, paper in enumerate(papers):
                    key, category = classify(paper, profile, stopwords, seen)
                    evidence = overlap(paper, profile, policy, stopwords)
                    summary = {'key': key, 'classification': category, **evidence}
                    row['papers'].append(summary)
                    resurfaced = category == 'seen' and key not in profile_seen
                    if (category == 'new' or resurfaced) and evidence['level']:
                        old = query_candidates.get(key)
                        if old is None or (old['evidence']['level'] == 'near' and evidence['level'] == 'collision'):
                            query_candidates[key] = {'paper': {**paper, 'key': key}, 'evidence': evidence,
                                                     'resurfaced': resurfaced,
                                                     'response': {**row['response'], 'item_index': item_index}}
                # Validate a whole query before merging any of its results.
                canonical(row)
                canonical(query_candidates)
                for summary in row['papers']:
                    unique.setdefault(summary['key'], summary)
                for key, candidate in query_candidates.items():
                    old = candidates.get(key)
                    if old is None or (old['evidence']['level'] == 'near' and candidate['evidence']['level'] == 'collision'):
                        candidates[key] = candidate
            except Exception as exc:
                # Never persist source-controlled exception text; operator aborts propagate.
                if isinstance(exc, Refusal) and str(exc) == 'secret_in_request':
                    raise
                allowed = {'no_recording', 'invalid_recording_index', 'unsafe_recording_path', 'invalid_json_input',
                           'response_too_large', 'malformed_payload', 'http_request_failed', 'header_env_missing',
                           'secret_in_response'}
                if isinstance(exc, Refusal):
                    reason = str(exc) if str(exc) in allowed else 'query_failed'
                elif isinstance(exc, (OSError, ValueError, TypeError, KeyError, IndexError, UnicodeError, RecursionError)):
                    reason = 'malformed_payload'
                else:
                    reason = 'query_failed'
                row['status'] = 'failed:' + reason
                row['result_count'], row['papers'] = 0, []
            rows.append(row)
    # A recognized source key identifies the same canonical paper at other sources.
    known_keys = {p['key'] for row in rows for p in row['papers'] if p['classification'] == 'known'}
    for row in rows:
        for paper in row['papers']:
            if paper['key'] in known_keys:
                paper['classification'] = 'known'
    for key in known_keys:
        candidates.pop(key, None)
    alerts, alert_ids = [], []
    for key, candidate in candidates.items():
        alert_id = f'alert-{project}-{scan_id[5:]}-{sha(key.encode())[:16]}'
        evidence = candidate['evidence']
        alert = {'schema_version': 'research_swarm.litwatch_alert.v1', 'alert_id': alert_id,
                 'project_id': project, 'created_at': stamp, 'scan_id': scan_id,
                 'profile': profile_ref, 'design_basis': profile['basis'],
                 'level': evidence['level'], 'basis': 'lexical_v1', 'paper': candidate['paper'],
                 'evidence': {k: v for k, v in evidence.items() if k != 'level'}}
        alert['evidence'].update(thresholds={k: policy[k] for k in ('collision_coverage', 'near_coverage')},
                                 policy_sha256=sha((CONTRACTS / 'policy.json').read_bytes()),
                                 response=candidate['response'])
        if candidate['resurfaced']:
            alert['resurfaced_under_new_profile'] = True
        alerts.append((f'{project}/alerts/{alert_id}.json', alert))
        alert_ids.append(alert_id)
    failures = [{'query_index': row['query_index'], 'text': row['text'], 'source': row['source'],
                 'status': row['status']} for row in rows if row['status'] != 'ok']
    record = {'schema_version': 'research_swarm.litwatch_scan.v1', 'scan_id': scan_id,
              'project_id': project, 'created_at': stamp, 'profile': profile_ref,
              'lock': profile['lock'], 'basis': profile['basis'], 'sources': selected, 'since': args.since,
              'sources_config': sources_ref,
              'source_configurations': [configured[name] for name in selected],
              'limit': args.limit, 'queries': rows, 'papers_seen': len(unique),
              'new_keys': [k for k, v in unique.items() if v['classification'] == 'new'],
              'known_overlap': [dict(p, query_index=row['query_index'], source=row['source'])
                                for row in rows for p in row['papers']
                                if p['classification'] == 'known' and p['level']],
              'alert_ids': alert_ids, 'network': 'live' if live else 'recorded',
              'status': 'partial' if failures else 'complete', 'failures': failures}
    try:
        alert_bytes = [(relative, canonical(alert)) for relative, alert in alerts]
        seen_bytes = b''.join(canonical({'key': key, 'first_seen': stamp, 'scan_id': scan_id})
                              for key in unique if key not in seen)
        record_bytes = canonical(record)
    except Exception:
        # Nothing has been written. Preserve a failed scan, without alerts or sightings.
        for row in rows:
            if row['status'] == 'ok':
                row.update(status='failed:serialization_failed', papers=[], result_count=0)
        record.update(status='partial', papers_seen=0, new_keys=[], known_overlap=[], alert_ids=[],
                      failures=[{k: row[k] for k in ('query_index', 'text', 'source', 'status')}
                                for row in rows if row['status'] != 'ok'])
        alert_bytes, seen_bytes = [], b''
        record_bytes = canonical(record)
    # All serialization finishes before the first write; the scan record is last.
    for relative, payload in responses + alert_bytes:
        store.write(relative, payload)
    if seen_bytes:
        store.append_bytes(f'{project}/seen.jsonl', seen_bytes)
    path = store.write(f'{folder}/scan.json', record_bytes)
    return {'path': str(path), 'scan': record}


def adjudications(store, stamp=None):
    latest = {}
    for row in store.journal('adjudications.jsonl'):
        if stamp is None or row['created_at'] <= stamp:
            entry = latest.setdefault(row['alert_id'], {'adjudication': None, 'preliminary_adjudications': []})
            if row['preliminary']:
                entry['preliminary_adjudications'].append(row)
            else:
                entry['adjudication'] = row
    return latest


def alert_rows(store, project, status=None, stamp=None):
    latest = adjudications(store, stamp)
    rows = []
    for path, alert in store.records(f'{project}/alerts/alert-*.json'):
        if stamp is not None and alert['created_at'] > stamp:
            continue
        entry = latest.get(alert['alert_id'], {'adjudication': None, 'preliminary_adjudications': []})
        verdict = entry['adjudication']
        state = 'adjudicated' if verdict else 'open'
        if status is None or status == state:
            rows.append({'alert': alert, 'path': str(path), 'status': state, **entry})
    return rows


def adjudicate(args, store, stamp):
    check(bool(re.fullmatch(r'alert-[A-Za-z0-9_-]+', args.alert)), 'invalid_alert_id')
    matches = store.records(f'*/alerts/{args.alert}.json')
    check(len(matches) == 1, 'alert_not_found')
    check(all(v.strip() for v in (args.reason, args.by_role, args.by_family)), 'adjudication_attribution_required')
    row = {'alert_id': args.alert, 'project_id': matches[0][1]['project_id'], 'created_at': stamp,
           'verdict': args.verdict, 'reason': args.reason, 'by_role': args.by_role,
           'by_family': args.by_family, 'preliminary': args.by_role != 'principal',
           'alert': reference(matches[0][0])}
    store.append('adjudications.jsonl', row)
    return row


def schedule(store, project, stamp):
    profile_path, profile = current_profile(store, project)
    scans = [(p, r) for p, r in store.records(f'{project}/scans/*/scan.json') if r['created_at'] <= stamp]
    profile_sha = reference(profile_path)['sha256']
    complete = [(p, r) for p, r in scans if r['status'] == 'complete' and r['profile']['sha256'] == profile_sha]
    last = max(complete, key=lambda row: (row[1]['created_at'], row[0].parent.name)) if complete else None
    due_at = moment(last[1]['created_at']) + timedelta(days=profile['cadence_days']) if last else moment(profile['created_at'])
    result = {'project_id': project, 'cadence_days': profile['cadence_days'],
              'last_complete_scan': {'id': last[1]['scan_id'], 'time': last[1]['created_at']} if last else None,
              'next_due': due_at.strftime('%Y-%m-%dT%H:%M:%SZ'), 'due': moment(stamp) >= due_at}
    return result, scans, last, profile_path


def due(store, stamp):
    projects = sorted({p.parent.parent.name for p in store.root.glob('*/profiles/profile-*.json')})
    return [schedule(store, project_id(project), stamp)[0] for project in projects]


def facts(args, store, stamp):
    project = project_id(args.project)
    timing, scans, complete, profile_path = schedule(store, project, stamp)
    provenance = [reference(profile_path)] + [reference(p) for p, _ in scans]
    rows = []

    def add(kind, value, sources, reason=None):
        row = {'id': 'litwatch:' + kind, 'kind': kind, 'status': 'unknown' if reason else 'recorded',
               'value': None if reason else value, 'sources': sources}
        if reason:
            row['reason'] = reason
        rows.append(row)

    alerts = alert_rows(store, project, stamp=stamp)
    collision_sources = provenance + [reference(row['path']) for row in alerts]
    journal = store.path('adjudications.jsonl')
    if journal.exists():
        collision_sources.append(reference(journal))
    value = {'open_by_level': {level: [r['alert']['alert_id'] for r in alerts
                                     if r['status'] == 'open' and r['alert']['level'] == level]
                               for level in ('collision', 'near')},
             'overlaps_contribution': [{'alert_id': r['alert']['alert_id'],
                                       'preliminary': r['adjudication']['preliminary']}
                                      for r in alerts if r['adjudication']
                                      and r['adjudication']['verdict'] == 'overlaps_contribution'],
             'preliminary_overlaps': [entry for r in alerts if r['alert']['level'] == 'collision'
                                      for entry in r['preliminary_adjudications']
                                      if entry['verdict'] == 'overlaps_contribution'],
             'preliminary_dismissals': [entry for r in alerts if r['alert']['level'] == 'collision'
                                       for entry in r['preliminary_adjudications']
                                       if entry['verdict'] in ('not_relevant', 'related_not_overlapping')]}
    unscanned_reason = ('profile_not_yet_scanned' if any(r['status'] == 'complete' for _, r in scans)
                        else 'no_complete_scan')
    add('collisions', value, collision_sources, None if complete else unscanned_reason)
    if scans:
        path, last = max(scans, key=lambda row: (row[1]['created_at'], row[0].parent.name))
        add('litwatch_last_scan', {'id': last['scan_id'], 'status': last['status'], 'time': last['created_at'],
                                  'sources': last['sources'], 'failed_queries': last['failures']}, [reference(path)])
    else:
        add('litwatch_last_scan', None, provenance, 'no_scan')
    add('litwatch_next_due', {'date': timing['next_due'], 'overdue': timing['due']}, provenance)
    snapshot = {'schema_version': 'research_swarm.portfolio_facts.v1', 'project_id': project,
                'producer': 'litwatch', 'as_of': stamp, 'facts': rows}
    allocation = moment(stamp)
    name = allocation.strftime('%Y%m%dT%H%M%SZ') + '.json'
    while store.path(f'facts/{project}/{name}').exists():
        allocation += timedelta(seconds=1)
        name = allocation.strftime('%Y%m%dT%H%M%SZ') + '.json'
    path = store.write(f'facts/{project}/{name}', canonical(snapshot))
    return {'path': str(path), 'snapshot': snapshot}


def parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--home', default=argparse.SUPPRESS)
    common.add_argument('--as-of', default=argparse.SUPPRESS)
    root = argparse.ArgumentParser(description=__doc__, parents=[common])
    sub = root.add_subparsers(dest='command', required=True)
    derive_parser = sub.add_parser('derive', parents=[common])
    derive_parser.add_argument('--project', required=True)
    derive_parser.add_argument('--memo', required=True)
    lock = derive_parser.add_mutually_exclusive_group(required=True)
    lock.add_argument('--lock')
    lock.add_argument('--unlocked', action='store_true')
    derive_parser.add_argument('--corpus-manifest', action='append', default=[])
    derive_parser.add_argument('--anchors-file')
    for field in ('add-query', 'reason', 'by-role', 'by-family'):
        derive_parser.add_argument('--' + field)
    derive_parser.add_argument('--cadence-days', type=int)
    source_parser = sub.add_parser('sources', parents=[common])
    source_parser.add_argument('--check', required=True, action='store_true')
    scan_parser = sub.add_parser('scan', parents=[common])
    scan_parser.add_argument('--project', required=True)
    scan_parser.add_argument('--source', action='append', required=True)
    scan_parser.add_argument('--allow-network', action='store_true')
    scan_parser.add_argument('--since')
    scan_parser.add_argument('--limit', type=int, default=100)
    alert_parser = sub.add_parser('alerts', parents=[common])
    alert_parser.add_argument('--project', required=True)
    alert_parser.add_argument('--status', choices=('open', 'adjudicated'))
    alert_parser.add_argument('--json', action='store_true')
    adjudicate_parser = sub.add_parser('adjudicate', parents=[common])
    adjudicate_parser.add_argument('--alert', required=True)
    adjudicate_parser.add_argument('--verdict', choices=VERDICTS, required=True)
    for field in ('reason', 'by-role', 'by-family'):
        adjudicate_parser.add_argument('--' + field, required=True)
    due_parser = sub.add_parser('due', parents=[common])
    due_parser.add_argument('--json', action='store_true')
    facts_parser = sub.add_parser('facts', parents=[common])
    facts_parser.add_argument('--project', required=True)
    return root


def main(argv=None):
    store = None
    try:
        # Verify before even parsing a command: a damaged contract cannot be bypassed.
        policy, stopwords = verify_manifest()
        args = parser().parse_args(argv)
        stamp = timestamp(getattr(args, 'as_of', None))
        store = Store(getattr(args, 'home', None) or os.environ.get('SWARM_PORTFOLIO_HOME'))
        if args.command == 'derive':
            result = derive(args, store, policy, stopwords, stamp)
        elif args.command == 'scan':
            result = scan(args, store, policy, stopwords, stamp)
        elif args.command == 'sources':
            result = {'ok': True, 'sources': list(sources(store))}
        elif args.command == 'alerts':
            result = alert_rows(store, project_id(args.project), args.status, stamp)
        elif args.command == 'adjudicate':
            result = adjudicate(args, store, stamp)
        elif args.command == 'due':
            result = due(store, stamp)
        else:
            result = facts(args, store, stamp)
        print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False))
        return 0
    except Refusal as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        print('invalid_input_or_store', file=sys.stderr)
        return 2
    finally:
        if store is not None:
            store.close()


if __name__ == '__main__':
    sys.exit(main())
