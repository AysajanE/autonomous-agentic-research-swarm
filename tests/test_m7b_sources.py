"""Offline source contracts. All manuscript-like fixture bytes are invented."""
import ast
from contextlib import redirect_stdout, redirect_stderr
from datetime import timedelta
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'scripts'))
import calibration as core
import calibration_sources as sources
import calibration_adapter_jats_rest as adapter

AS_OF = '2026-11-26'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_bytes(json.dumps(value, indent=2, sort_keys=True).encode() + b'\n' if isinstance(value, dict) else value)
    path.chmod(0o600)
    return path


def source_definition():
    return {'schema_version': 1, 'id': 'synthetic', 'adapter': 'jats_rest',
            'hosts_allowed': ['archive.invalid'], 'user_agent': 'PublicCorpusClient/1.0',
            'min_interval_seconds': 1, 'max_response_bytes': 200000, 'max_xml_depth': 32,
            'listing': {'template': 'https://archive.invalid/list?page={page}&size={per_page}&start={start}&end={end}',
                        'probe_template': 'https://archive.invalid/probe/{item_id}?page={page}',
                        'date_selected': True, 'per_page': 100, 'items_path': 'items', 'total_path': 'total',
                        'required_paths': ['id', 'version', 'published', 'reviewedDate', 'versionDate', 'status', 'subjects', 'syntheticAssessment']},
            'listing_fields': {key: {'path': p, 'kind': kind, **({'casefold': True} if key.endswith('_terms') else {})}
                               for key, p, kind in [('item_id', 'id', 'single'), ('version', 'version', 'single'),
                                   ('published', 'published', 'single'), ('version_date', 'versionDate', 'single'),
                                   ('status', 'status', 'single'), ('subjects', 'subjects.*.id', 'list'),
                                   ('strength_terms', 'syntheticAssessment.strength', 'list'),
                                   ('significance_terms', 'syntheticAssessment.significance', 'list')]},
            'article_template': 'https://archive.invalid/items/{item_id}/v{item_version}.xml',
            'root': 'article', 'article_types': ['research-article'],
            'sub_article_roles': {'editor-report': 'assessment', 'referee-report': 'review'},
            'grade_keyword_types': {'strength': 'evidence-strength', 'significance': 'claim-importance'},
            'scales': {'strength': ['low', 'medium', 'high'], 'significance': ['small', 'large']},
            'licence': {'path': ['front', 'article-meta', 'permissions', 'license'], 'attribute': 'href'},
            'manuscript_parts': ['title', 'abstract', 'body', 'app-group', 'ref-list', 'sec'],
            'back_sec_types': ['data-availability', 'supplementary-material'],
            'publication_history': {'path': ['front', 'article-meta', 'pub-history', 'event', 'date'],
                                    'attribute': 'date-type', 'value': 'preprint', 'date_attribute': 'iso-8601-date'},
            'decision_date': {'path': ['front', 'article-meta', 'pub-date'],
                              'attribute': 'date-type', 'value': 'original-publication', 'date_attribute': 'iso-8601-date'},
            'markers': ['outcome marker']}


def plan_value(definition_hash):
    return {'schema_version': 1, 'id': 'sample', 'source_definition_sha256': definition_hash,
            'window': {'start': '2025-01-01', 'end': '2025-12-31'}, 'eligibility': [], 'excluded_ids': [],
            'seed': 'fixed-before-looking', 'strata': [{'name': 'all', 'where': [], 'size': 3}], 'item_version': 1,
            'mode_rule': [{'field': 'subjects', 'any_of': ['mixed'], 'mode': 'hybrid'},
                          {'field': 'subjects', 'any_of': ['theory'], 'mode': 'modeling'}, {'default': 'empirical'}],
            'providers': {'manuscript': [], 'decision': []}, 'licence_allow': ['urn:synthetic:licence'],
            'timing': 'retrospective', 'outcome_kind': 'graded', 'venue_profile_id': 'synthetic_profile',
            'limits': {'min_manuscript_chars': 30, 'max_manuscript_chars': 50000},
            'leak': {'window_chars': 80, 'min_paragraph_chars': 30}, 'require_keys': False,
            'training_cutoff_assumed': '2024-01-01'}


def listing_item(item_id, subject='observation'):
    return {'id': item_id, 'version': 2, 'published': '2025-04-01T12:00:00Z',
            'reviewedDate': '2025-04-08', 'versionDate': '2025-06-01', 'status': 'reviewed',
            'authorLine': 'Placeholder Q.', 'doi': '10.0000/synthetic-item', 'title': 'Invented listing title',
            'stage': 'reviewed-preprint', 'statusDate': '2025-06-01',
            'subjects': [{'id': subject, 'name': 'Invented subject'}],
            'syntheticAssessment': {'strength': ['MEDIUM', 'high'], 'significance': ['large'],
                                'content': [{'text': 'Invented assessment summary.', 'type': 'paragraph'}],
                                'doi': '10.0000/synthetic-assessment', 'id': 'synthetic-assessment',
                                'title': 'Invented assessment title'}}


def jats(mode='empirical'):
    # Per-mode tokens make accidental cross-case copies detectable too.
    return f'''<?xml version="1.0"?>
<!DOCTYPE article PUBLIC "Synthetic archiving 1.4" "https://archive.invalid/archiving.dtd">
<article article-type="research-article"><front><journal-meta><p>FRONTSECRET</p></journal-meta>
<article-meta><title-group><article-title>Invented {mode} study</article-title></title-group>
<contrib-group><p>NAMESECRET</p></contrib-group><abstract><p>Abstract {mode} observations.</p></abstract>
<abstract abstract-type="summary"><p>TYPEDSECRET</p></abstract>
<permissions><license href="urn:synthetic:licence"/></permissions>
<pub-date date-type="original-publication" iso-8601-date="2025-04-08"><day>8</day><month>4</month><year>2025</year></pub-date>
<history><date date-type="sent-for-review" iso-8601-date="2025-03-15"><day>15</day><month>3</month><year>2025</year></date></history>
<pub-history><event><event-desc>Invented preprint posting.</event-desc>
<date date-type="preprint" iso-8601-date="2025-03-01"/><self-uri content-type="preprint"/></event></pub-history>
</article-meta></front><body><sec><title>Methods</title><p>The {mode} sample has seven invented units.</p>
<p>Before<inline-graphic>DROPINLINE</inline-graphic>after.</p>
<table-wrap><table><tbody><tr><td>Cell alpha</td><td>Cell beta</td></tr></tbody></table></table-wrap>
<disp-formula><math>x = y + 7</math></disp-formula>
<fig><label>Figure 1</label><caption><title>Figure title</title><p>Figure narrative.</p></caption><graphic>DROPFIGURE</graphic></fig>
</sec></body><back><app-group><app><title>Appendix</title><p>Extra {mode} information.</p></app></app-group>
<ref-list><ref><label>1.</label><mixed-citation>Placeholder Q. Invented citation.</mixed-citation></ref></ref-list>
<sec sec-type="data-availability"><p>Invented data availability.</p></sec>
<sec sec-type="supplementary-material"><p>Invented supplement.</p></sec>
<sec sec-type="acknowledgments"><p>BACKSECRET</p></sec></back>
<floats-group><p>FLOATSECRET</p></floats-group>
<sub-article article-type="editor-report"><front-stub><article-id>synthetic-assessment</article-id>
<title-group><article-title>Invented assessment title</article-title></title-group><contrib-group/>
<kwd-group kwd-group-type="evidence-strength"><kwd> HIGH </kwd><kwd>medium</kwd></kwd-group>
<kwd-group kwd-group-type="claim-importance"><kwd>large</kwd></kwd-group></front-stub>
<body><p>ASSESSSECRET The invented analysis needs a clearer independent comparison.</p></body></sub-article>
<sub-article article-type="referee-report"><body><p>REVIEWONE The hypothetical control misses an important uncertainty analysis.</p></body></sub-article>
<sub-article article-type="referee-report"><body><p>REVIEWTWO More invented replications would clarify the proposed mechanism.</p></body></sub-article>
<sub-article article-type="author-response"><body><p>RESPONSESECRET</p></body></sub-article>
<response><p>ROOTRESPONSESECRET</p></response></article>'''.encode()


def network_owners(source):
    tree = ast.parse(source)
    modules = {'urllib', 'http', 'socket', 'requests', 'httpx', 'aiohttp', 'ftplib', 'ssl', 'asyncio'}
    aliases = set(modules)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update(a.asname or a.name.split('.')[0] for a in node.names if a.name.split('.')[0] in modules)
        elif isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] in modules:
            aliases.update(a.asname or a.name for a in node.names)
    owners = set()

    def visit(node, owner='<module>'):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            body = node.body if isinstance(node.body, list) else [node.body]
            for child in ast.iter_child_nodes(node):
                visit(child, getattr(node, 'name', '<lambda>') if child in body else owner)
            return
        if isinstance(node, ast.Name) and node.id in aliases:
            owners.add(owner)
        if isinstance(node, ast.Import) and any(a.name.split('.')[0] in modules for a in node.names):
            owners.add(owner)
        if isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] in modules:
            owners.add(owner)
        for child in ast.iter_child_nodes(node):
            visit(child, owner)
    visit(tree)
    return owners


class SourcesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.temp = Path(self.tmp.name)
        self.corpus_path = self.temp / 'corpus'
        self.corpus_path.mkdir(mode=0o700)
        self.corpus = core.Corpus(self.corpus_path)
        self.definition = source_definition()
        self.source = write(self.temp / 'source.json', self.definition)
        self.plan = plan_value(sha(self.source.read_bytes()))
        self.plan_path = write(self.corpus_path / 'input-plan.json', self.plan)
        self.rows = [listing_item(str(i), ('observation', 'theory', 'mixed')[i % 3]) for i in range(10)]
        self.xml = {str(i): jats(('empirical', 'modeling', 'hybrid')[i % 3]) for i in range(10)}
        self.xml['probe'] = jats()
        self.calls = []
        self.transport_patch = patch.object(adapter, '_http_get', side_effect=self.transport)
        self.transport_patch.start()
        self.addCleanup(self.transport_patch.stop)
        self.loader_patch = patch.object(sources, 'load_adapter', return_value=adapter)
        self.loader_patch.start()
        self.addCleanup(self.loader_patch.stop)
        self.sleep_patch = patch.object(sources.time, 'sleep')
        self.sleep_patch.start()
        self.addCleanup(self.sleep_patch.stop)

    def transport(self, url, **kwargs):
        self.calls.append(url)
        if url.startswith('https://archive.invalid/probe/'):
            item_id = url.split('/probe/')[1].split('?')[0]
            return 200, json.dumps({'total': 1, 'items': [listing_item(item_id)]}).encode(), None
        if '/list?' in url:
            return 200, json.dumps({'total': len(self.rows), 'items': self.rows}).encode(), None
        item_id = url.split('/items/')[1].split('/')[0]
        return 200, self.xml[item_id], None

    def cli(self, *args, code=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            actual = sources.main(['--corpus', str(self.corpus_path), *map(str, args)])
        self.assertEqual(actual, code, err.getvalue())
        return json.loads(out.getvalue()) if actual == 0 else err.getvalue().strip()

    def freeze(self):
        sources.remember_definition(self.corpus, self.source)
        write(self.plan_path, self.plan)
        return self.cli('sampling', 'freeze', '--plan', self.plan_path, '--as-of', AS_OF)

    def probe(self, item='probe', code=0):
        return self.cli('probe', '--source', self.source, '--item', item, '--version', 1, '--allow-network', code=code)

    def setup_draw(self):
        self.freeze()
        self.assertTrue(all(v == 'ok' for v in self.probe().values()))
        self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network')
        self.cli('draw', '--plan-id', 'sample')
        return core.read(self.corpus_path / 'sources/plans/sample/draw.json')['order']

    def fetch_build(self, item):
        self.cli('item', 'fetch', '--plan-id', 'sample', '--item', item, '--allow-network')
        return self.cli('build-case', '--plan-id', 'sample', '--item', item)

    def raw_build(self, raw=None):
        return adapter.build(self.definition, jats() if raw is None else raw, self.plan)

    def assert_refusal(self, code, fn, *args):
        with self.assertRaisesRegex(core.Refusal, '^' + code + '$'):
            fn(*args)

    def test_rule1_whole_tree_confinement(self):
        a = (ROOT / 'scripts/calibration_adapter_jats_rest.py').read_text()
        s = (ROOT / 'scripts/calibration_sources.py').read_text()
        self.assertEqual(network_owners(s), set())
        self.assertEqual(network_owners(a), {'_http_get'})
        for extra in ('\nif True:\n import socket\n', '\ntry:\n import http.client\nexcept ImportError:\n pass\n',
                      '\nasync def hidden():\n import urllib.request\n', '\ndef hidden():\n from socket import socket as s\n s()\n'):
            self.assertTrue(network_owners(s + extra))
            self.assertNotEqual(network_owners(a + extra), {'_http_get'})
        nested = a.replace('    import urllib.request', '    def nested():\n        import socket\n    import urllib.request', 1)
        self.assertIn('nested', network_owners(nested))
        shipped = core.read(ROOT / 'contracts/calibration/sources/reviewed_preprints_life_science.json')
        for host in shipped['hosts_allowed']:
            self.assertNotIn(host, s + a)

    def test_rule1_all_fetch_commands_need_opt_in(self):
        order = self.setup_draw()
        self.calls.clear()
        commands = [('probe', '--source', self.source, '--item', 'probe', '--version', 1),
                    ('listing', 'fetch', '--plan-id', 'sample'),
                    ('item', 'fetch', '--plan-id', 'sample', '--item', order[0]['item_id']),
                    ('build-next', '--plan-id', 'sample')]
        for cmd in commands:
            self.assertEqual(self.cli(*cmd, code=2), 'network_not_allowed')
        self.assertEqual(self.calls, [])

    def test_rule1_recorder_urls_hashes_exclusive_and_permissions(self):
        r = sources.Recorder(self.corpus, self.definition, adapter._http_get, True)
        for url in ('http://archive.invalid/a', 'https://elsewhere.invalid/a', 'https://archive.invalid/a@b',
                    'https://archive.invalid/a?token=', 'https://archive.invalid/a?%6bey=x'):
            with self.assertRaises(core.Refusal):
                r.get(url)
        self.assertEqual(self.calls, [])
        r.get('https://archive.invalid/items/0/v1.xml')
        log = [json.loads(l) for l in (self.corpus_path / r.base / 'requests.jsonl').read_text().splitlines()]
        self.assertEqual([x['phase'] for x in log], ['before', 'after'])
        rec = log[-1]
        self.assertEqual(rec['sha256'], sha((self.corpus_path / rec['stored_path']).read_bytes()))
        self.assert_refusal('artifact_exists', sources.exclusive, self.corpus, rec['stored_path'], b'changed')
        for p in self.corpus_path.rglob('*'):
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o700 if p.is_dir() else 0o600)

    def test_rule1_refusals_stop_and_other_failures_retry_once(self):
        for status, count, code in ((403, 1, 'source_refused'), (429, 1, 'source_refused'), (302, 2, 'fetch_failed'), (500, 2, 'fetch_failed')):
            with self.subTest(status=status):
                stub = unittest.mock.Mock(return_value=(status, b'', 'fetch_failed'))
                r = sources.Recorder(self.corpus, self.definition, stub, True)
                self.assert_refusal(code, r.get, 'https://archive.invalid/a')
                self.assertEqual(stub.call_count, count)
                self.assertEqual(len((self.corpus_path / r.base / 'requests.jsonl').read_text().splitlines()), 2 * count)

    def test_rule1_real_transport_headers_redirect_and_cap(self):
        # Restore the actual transport only for a fully stubbed standard-library opener.
        spec = importlib.util.spec_from_file_location('isolated_transport', ROOT / 'scripts/calibration_adapter_jats_rest.py')
        real = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(real)
        import urllib.request
        import urllib.error
        response = unittest.mock.MagicMock()
        response.status = 200
        response.headers = {}
        response.read.return_value = b'x' * 11
        response.__enter__.return_value = response
        opener = unittest.mock.Mock()
        opener.open.return_value = response
        definition = {**self.definition, 'max_response_bytes': 10}
        with patch.object(urllib.request, 'build_opener', return_value=opener) as build:
            status, payload, fail = real._http_get('https://archive.invalid/a', definition=definition, allow_network=True)
            self.assertEqual((status, payload, fail), (200, b'x' * 10, 'response_too_large'))
            response.read.assert_called_once_with(10)
            request = opener.open.call_args.args[0]
            self.assertEqual(dict(request.header_items()), {'User-agent': self.definition['user_agent']})
            handler = build.call_args.args[0]
            self.assertIsNone(handler.redirect_request(None, None, 302, '', {}, 'https://elsewhere.invalid/'))
            opener.open.side_effect = urllib.error.HTTPError('https://archive.invalid/a', 302, '', {}, io.BytesIO(b'redirect'))
            self.assertEqual(real._http_get('https://archive.invalid/a', definition=definition, allow_network=True)[0], 302)
            self.assertEqual(opener.open.call_count, 2)
            self.assert_refusal('network_not_allowed', lambda: real._http_get('https://archive.invalid/a', definition=definition, allow_network=False))

    def test_rule1_adapter_cannot_load_elsewhere(self):
        self.loader_patch.stop()
        for name in ('../outside', 'bad-name', 'Missing', 'missing_adapter'):
            with self.subTest(name=name), self.assertRaises(core.Refusal):
                sources.load_adapter({**self.definition, 'adapter': name})
        self.loader_patch.start()

    def test_rule1_response_cap_and_retry_success(self):
        stub = unittest.mock.Mock(side_effect=[(500, b'', 'fetch_failed'), (200, b'ok', None)])
        r = sources.Recorder(self.corpus, self.definition, stub, True)
        self.assertEqual(r.get('https://archive.invalid/a')[0], b'ok')
        self.assertEqual(stub.call_count, 2)
        r = sources.Recorder(self.corpus, {**self.definition, 'max_response_bytes': 2}, lambda *a, **kw: (200, b'xxxx', None), True)
        self.assert_refusal('response_too_large', r.get, 'https://archive.invalid/a')
        self.assertEqual([rec['byte_count'] for rec in r.records], [2, 2])

    def test_rule1_interval_spans_recorder_instances(self):
        stub = unittest.mock.Mock(return_value=(200, b'ok', None))
        with patch.object(sources.time, 'time', return_value=100.0), patch.object(sources.time, 'sleep') as sleep:
            sources.Recorder(self.corpus, self.definition, stub, True).get('https://archive.invalid/a')
            sources.Recorder(self.corpus, self.definition, stub, True).get('https://archive.invalid/b')
        sleep.assert_called_once_with(1.0)

    def test_rule1_short_content_length_retries_once(self):
        spec = importlib.util.spec_from_file_location('short_transport', ROOT / 'scripts/calibration_adapter_jats_rest.py')
        real = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(real)
        import urllib.request
        for declared in ('10', '2', '5', None):
            with self.subTest(declared=declared):
                response = unittest.mock.MagicMock()
                response.status = 200
                response.headers = {} if declared is None else {'Content-Length': declared}
                response.read.return_value = b'short'
                response.__enter__.return_value = response
                opener = unittest.mock.Mock()
                opener.open.return_value = response
                with patch.object(urllib.request, 'build_opener', return_value=opener):
                    recorder = sources.Recorder(self.corpus, self.definition, real.request, True)
                    if declared in ('10', '2'):
                        self.assert_refusal('fetch_failed', recorder.get, 'https://archive.invalid/a')
                        self.assertEqual(opener.open.call_count, 2)
                        self.assertEqual([r['failure'] for r in recorder.records], ['fetch_failed'] * 2)
                    else:
                        self.assertEqual(recorder.get('https://archive.invalid/a')[0], b'short')
                        self.assertEqual(opener.open.call_count, 1)

    def test_round2_declared_oversize_retains_xml_too_large_exclusion(self):
        order = self.setup_draw()
        item = order[0]['item_id']
        spec = importlib.util.spec_from_file_location('oversize_transport', ROOT / 'scripts/calibration_adapter_jats_rest.py')
        real = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(real)
        import urllib.request
        maximum = self.definition['max_response_bytes']
        response = unittest.mock.MagicMock()
        response.status = 200
        response.headers = {'Content-Length': str(maximum + 1)}
        response.read.return_value = b'x' * maximum
        response.__enter__.return_value = response
        opener = unittest.mock.Mock()
        opener.open.return_value = response
        with patch.object(urllib.request, 'build_opener', return_value=opener), patch.object(adapter, '_http_get', side_effect=real._http_get):
            self.assertEqual(real._http_get('https://archive.invalid/a', definition=self.definition, allow_network=True)[2],
                             'response_too_large')
            self.assertEqual(self.fetch_build(item)['excluded'], 'xml_too_large')
        self.assertEqual(opener.open.call_count, 3)
        event = self.corpus.events()[-1]
        self.assertEqual((event['event'], event['reason']), ('candidate_excluded', 'xml_too_large'))
        self.assertFalse((self.corpus_path / 'cases').exists())

    def test_rule1_unreachable_requires_both_attempts_without_status(self):
        for attempts in ([(None, b'', 'fetch_failed')] * 2,
                         [(500, b'', 'fetch_failed'), (None, b'', 'fetch_failed')],
                         [(None, b'', 'fetch_failed'), (500, b'', 'fetch_failed')]):
            with self.subTest(attempts=attempts):
                stub = unittest.mock.Mock(side_effect=attempts)
                recorder = sources.Recorder(self.corpus, self.definition, stub, True)
                expected = 'source_unreachable' if all(a[0] is None for a in attempts) else 'fetch_failed'
                self.assert_refusal(expected, recorder.get, 'https://archive.invalid/a')
                self.assertEqual(stub.call_count, 2)

    def test_rule3_adapter_rejects_unsupported_plan_before_network(self):
        self.plan['outcome_kind'] = 'decision'
        self.assertEqual(self.freeze_error(), 'adapter_outcome_kind')
        self.assertEqual(self.calls, [])

    def test_rule4_order_key_collision_refuses(self):
        rows = [{'item_id': 'a', 'subjects': []}, {'item_id': 'b', 'subjects': []}]
        with patch.object(sources, 'digest', return_value='0' * 64):
            self.assert_refusal('order_key_collision', sources.draw_value, self.plan, 'a' * 64,
                                {'rows': rows}, 'b' * 64, [])

    def test_rule4_unknown_exclusion_code_is_refused(self):
        order = self.setup_draw()
        self.corpus.journal('candidate_excluded', plan_id='sample', item_id=order[0]['item_id'], position=0, reason='operator_choice')
        self.assert_refusal('unknown_exclusion_reason', sources.next_candidate, self.corpus, 'sample')

    def test_rule5_length_exclusions(self):
        order = self.setup_draw()
        item = order[0]['item_id']
        self.cli('item', 'fetch', '--plan-id', 'sample', '--item', item, '--allow-network')
        real_build = adapter.build
        def short(*args):
            result = real_build(*args)
            result['manuscript'] = 'x'
            return result
        with patch.object(adapter, 'build', side_effect=short):
            self.assertEqual(self.cli('build-case', '--plan-id', 'sample', '--item', item)['excluded'], 'manuscript_too_short')
        item = order[1]['item_id']
        self.cli('item', 'fetch', '--plan-id', 'sample', '--item', item, '--allow-network')
        def long(*args):
            result = real_build(*args)
            result['manuscript'] = 'x' * 50001
            return result
        with patch.object(adapter, 'build', side_effect=long):
            self.assertEqual(self.cli('build-case', '--plan-id', 'sample', '--item', item)['excluded'], 'manuscript_too_long')
        self.assertFalse((self.corpus_path / 'cases').exists())

    def test_rule5_namespaces_multiple_abstracts_and_omitted_accounting(self):
        raw = jats().replace(b'<article article-type=', b'<article xmlns="urn:synthetic:jats" article-type=', 1)
        raw = raw.replace(b'<contrib-group>', b'<abstract><p>Second abstract.</p></abstract><contrib-group>', 1)
        result = self.raw_build(raw)
        self.assertIn('Second abstract.', result['manuscript'])
        self.assertEqual(result['facts']['selected_parts']['abstract'], 2)
        omitted = result['facts']['unselected']
        self.assertEqual(omitted['p']['characters'], sum(map(len, ('FRONTSECRET', 'NAMESECRET', 'TYPEDSECRET', 'BACKSECRET', 'FLOATSECRET'))))
        self.assertFalse(result['facts']['accounting']['selected_nonwhitespace'] == 0)

    def test_rule6_supplementary_reference_stored_only_under_sources(self):
        order = self.setup_draw()
        real_build = adapter.build
        def with_reference(*args):
            result = real_build(*args)
            result['leak_references'] = [{'text': 'A separate invented public critique about another hypothetical mechanism.'}]
            return result
        with patch.object(adapter, 'build', side_effect=with_reference):
            result = self.fetch_build(order[0]['item_id'])
        home = self.corpus_path / 'cases' / result['case_id']
        refs = list((self.corpus_path / 'sources/plans/sample/leak_references').rglob('*.txt'))
        self.assertEqual(len(refs), 1)
        self.assertNotIn(refs[0].read_text(), ''.join(p.read_text() for p in home.rglob('*') if p.is_file()))
        self.assertEqual(len(core.read(home / 'source.json')['leak']['reference_sha256']), 1)

    def test_rule6_short_paragraphs_are_checked_individually(self):
        copied = 'A shorter copied paragraph with enough ordinary invented characters.'
        doc = copied + '\n' + 'Unrelated ending text.'
        self.assert_refusal('leak_paragraph', sources.leak_check, copied, copied, [{'text': doc}], [], self.plan['leak'], [])

    def test_rule2_no_passing_probe(self):
        self.freeze()
        self.assertEqual(self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network', code=2), 'source_not_probed')
        self.assertEqual(self.calls, [])

    def test_rule2_decision_date_failure_blocks_listing(self):
        self.freeze()
        self.xml['probe'] = jats().replace(
            b'<pub-date date-type="original-publication" iso-8601-date="2025-04-08"><day>8</day><month>4</month><year>2025</year></pub-date>', b'')
        results = self.probe()
        self.assertEqual(results.get('decision_date'), 'unexpected_structure')
        self.assertEqual([k for k, v in results.items() if v != 'ok'], ['decision_date'])
        self.assertEqual(self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network', code=2), 'source_not_probed')
        self.assert_refusal('unexpected_structure', self.raw_build, self.xml['probe'])

    def test_rule2_old_probe_without_decision_date_cannot_open_listing(self):
        self.freeze()
        self.corpus.journal('source_probe', definition_sha256=self.plan['source_definition_sha256'],
                            item_id='probe', results={name: 'ok' for name in adapter.PROBE_FACTS if name != 'decision_date'})
        self.assertEqual(self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network', code=2), 'source_not_probed')
        self.assertEqual(self.calls, [])

    def test_rule2_probe_and_build_share_decision_date_extraction(self):
        with patch.object(adapter, 'decision_date', wraps=adapter.decision_date) as extract:
            self.assertEqual(self.probe()['decision_date'], 'ok')
            self.assertEqual(extract.call_count, 1)
            self.assertEqual(adapter.local(extract.call_args.args[0].tag), 'article')
            result = self.raw_build()
            self.assertEqual(result['decision_date'], '2025-04-08')
            self.assertEqual(result['facts']['decision_date_source'], 'iso-8601-date')
            self.assertEqual(extract.call_count, 2)

    def test_rule2_decision_date_attribute_precedence_and_fallback(self):
        base = jats()
        cases = [
            (base.replace(b'<day>8</day>', b'<day>9</day>', 1), 'iso-8601-date'),
            (base.replace(b' iso-8601-date="2025-04-08"', b'', 1), 'year_month_day'),
            (base.replace(b'iso-8601-date="2025-04-08"', b'iso-8601-date=""', 1), None),
            (base.replace(b'iso-8601-date="2025-04-08"', b'iso-8601-date="2025-02-30"', 1), None),
            (base.replace(b' iso-8601-date="2025-04-08"', b'', 1).replace(b'<day>8</day>', b'', 1), None),
            (base.replace(b'date-type="original-publication"', b'date-type="other"', 1), None),
            (base.replace(b'</pub-date>', b'</pub-date><pub-date date-type="other" iso-8601-date="2025-01-01"/>', 1), 'iso-8601-date'),
            (base.replace(b'</pub-date>', b'</pub-date><pub-date date-type="original-publication" iso-8601-date="2025-01-01"/>', 1), None),
        ]
        for index, (raw, source) in enumerate(cases):
            with self.subTest(case=index):
                self.xml['probe'] = raw
                self.assertEqual(self.probe()['decision_date'], 'ok' if source else 'unexpected_structure')
                if source:
                    result = self.raw_build(raw)
                    self.assertEqual(result['decision_date'], '2025-04-08')
                    self.assertEqual(result['facts']['decision_date_source'], source)
                else:
                    self.assert_refusal('unexpected_structure', self.raw_build, raw)
        self.xml['probe'] = base
        order = self.setup_draw()
        item = order[0]['item_id']
        self.xml[item] = self.xml[item].replace(b' iso-8601-date="2025-04-08"', b'', 1)
        built = self.fetch_build(item)
        home = self.corpus_path / 'cases' / built['case_id']
        self.assertEqual(core.read(home / 'case.json')['outcome']['decision_date'], '2025-04-08')
        self.assertEqual(core.read(home / 'source.json')['facts']['decision_date_source'], 'year_month_day')

    def test_rule2_publication_history_failure_blocks_listing(self):
        self.freeze()
        self.xml['probe'] = jats().replace(b'<date date-type="preprint" iso-8601-date="2025-03-01"/>', b'')
        results = self.probe()
        self.assertEqual(results['publication_history'], 'publication_history_missing')
        self.assertEqual([k for k, v in results.items() if v != 'ok'], ['publication_history'])
        self.assertEqual(self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network', code=2), 'source_not_probed')
        self.assert_refusal('unexpected_structure', self.raw_build, self.xml['probe'])

    def test_rule2_probe_and_build_share_publication_history_extraction(self):
        with patch.object(adapter, 'public_date', wraps=adapter.public_date) as extract:
            self.assertEqual(self.probe()['publication_history'], 'ok')
            self.assertEqual(extract.call_count, 1)
            self.assertEqual(self.raw_build()['manuscript_public_since'], '2025-03-01')
            self.assertEqual(extract.call_count, 2)
        for raw in (
                jats().replace(b'date-type="preprint"', b'date-type="other"', 1),
                jats().replace(b' iso-8601-date="2025-03-01"', b'', 1),
                jats().replace(b'iso-8601-date="2025-03-01"', b'iso-8601-date="invalid"', 1)):
            with self.subTest(raw_sha256=sha(raw)):
                self.xml['probe'] = raw
                self.assertEqual(self.probe()['publication_history'], 'publication_history_missing')
                self.assert_refusal('unexpected_structure', self.raw_build, raw)

    def test_rule2_interrupted_probe_is_excluded_from_draw(self):
        self.freeze()
        def interrupt_after_article(url, **kwargs):
            if '/probe/' in url:
                raise KeyboardInterrupt
            events = [e for e in self.corpus.events() if e['event'] == 'source_probe']
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]['results'], {'request': 'started'})
            return self.transport(url, **kwargs)
        with patch.object(adapter, '_http_get', side_effect=interrupt_after_article):
            with self.assertRaises(KeyboardInterrupt):
                self.probe('0')
        self.assertTrue(any('/items/0/' in url for url in self.calls))
        self.assertEqual(self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network', code=2), 'source_not_probed')
        self.probe()
        self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network')
        self.cli('draw', '--plan-id', 'sample')
        drawn = core.read(self.corpus_path / 'sources/plans/sample/draw.json')
        self.assertNotIn('0', [r['item_id'] for r in drawn['order']])
        self.assertEqual(drawn['probed_ids'], ['0', 'probe'])

    def test_rule2_undrawn_frozen_listing_blocks_probe(self):
        self.freeze()
        self.probe()
        self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network')
        before = len(self.calls), len(self.corpus.events())
        self.assertEqual(self.probe('0', code=2), 'item_in_listing')
        self.assertEqual((len(self.calls), len(self.corpus.events())), before)
        self.xml['outside'] = jats()
        self.assertTrue(all(v == 'ok' for v in self.probe('outside').values()))

    def test_rule2_refused_probe_is_journaled_and_excluded(self):
        self.freeze()
        with patch.object(adapter, '_http_get', return_value=(403, b'', 'fetch_failed')) as stub:
            self.assertEqual(self.probe('0', code=2), 'source_refused')
            self.assertEqual(stub.call_count, 1)
        self.assertEqual(self.corpus.events()[-1]['results'], {'request': 'source_refused'})
        self.probe()
        self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network')
        self.cli('draw', '--plan-id', 'sample')
        draw = core.read(self.corpus_path / 'sources/plans/sample/draw.json')
        self.assertNotIn('0', [r['item_id'] for r in draw['order']])
        self.assertFalse(any(e['event'] == 'candidate_excluded' for e in self.corpus.events()))

    def test_rule2_each_probe_fact_has_a_failing_control(self):
        base = jats()
        mutations = {
            'listing_fields': None,
            'file_served': None,
            'xml_parse': b'<article>',
            'root': base.replace(b'<article article-type', b'<other article-type').replace(b'</article>', b'</other>'),
            'children': base.replace(b'<floats-group>', b'<unknown>').replace(b'</floats-group>', b'</unknown>'),
            'article_type': base.replace(b'article-type="research-article"', b'article-type="other"', 1),
            'assessment': base.replace(b'article-type="editor-report"', b'article-type="other"'),
            'grade_groups': base.replace(b'<kwd>medium</kwd>', b'<kwd>alien</kwd>'),
            'reviews': base.replace(b'article-type="referee-report"', b'article-type="other"'),
            'licence': base.replace(b'href="urn:synthetic:licence"', b'other="urn:synthetic:licence"'),
            'publication_history': base.replace(b'date-type="preprint"', b'date-type="other"'),
            'decision_date': base.replace(b'<pub-date date-type="original-publication" iso-8601-date="2025-04-08"><day>8</day><month>4</month><year>2025</year></pub-date>', b''),
            'assessment_separate': base.replace(b'<body><sec>', b'<body><p>ASSESSSECRET The invented analysis needs a clearer independent comparison.</p><sec>', 1),
        }
        for fact, payload in mutations.items():
            with self.subTest(fact=fact):
                def serve(url, **kwargs):
                    if url.startswith('https://archive.invalid/probe/'):
                        item = listing_item('probe')
                        if fact == 'listing_fields':
                            del item['version']
                        return 200, json.dumps({'items': [item], 'total': 1}).encode(), None
                    return (404, b'', 'fetch_failed') if fact == 'file_served' else (200, payload or base, None)
                with patch.object(adapter, '_http_get', side_effect=serve):
                    results = self.probe()
                self.assertNotEqual(results[fact], 'ok')
                # Dependent facts are not checked when the XML or assessment is absent.
                if fact not in ('xml_parse', 'file_served', 'assessment'):
                    self.assertEqual([k for k, v in results.items() if v != 'ok'], [fact])
                for token in ('ASSESSSECRET', 'Invented', 'REVIEWONE'):
                    self.assertNotIn(token, json.dumps(results))

    def test_rule2_probed_excluded_and_draw_items_not_probeable(self):
        self.freeze()
        self.probe('0')
        self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network')
        self.cli('draw', '--plan-id', 'sample')
        draw = core.read(self.corpus_path / 'sources/plans/sample/draw.json')
        self.assertNotIn('0', [r['item_id'] for r in draw['order']])
        self.assertEqual(self.probe(draw['order'][0]['item_id'], code=2), 'item_in_draw')
        self.assertEqual(draw['probed_ids'], ['0'])

    def test_rule2_probe_is_bound_to_definition_bytes(self):
        self.probe()
        self.definition['user_agent'] = 'ChangedClient/1.0'
        write(self.source, self.definition)
        self.plan['source_definition_sha256'] = sha(self.source.read_bytes())
        self.freeze()
        self.assertEqual(self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network', code=2), 'source_not_probed')

    def test_rule3_plan_changes_refuse_all_commands(self):
        order = self.setup_draw()
        self.plan_path.write_bytes(self.plan_path.read_bytes() + b' ')
        commands = [('probe', '--source', self.source, '--item', 'probe', '--version', 1, '--allow-network'),
                    ('sampling', 'freeze', '--plan', self.plan_path, '--as-of', AS_OF),
                    ('listing', 'fetch', '--plan-id', 'sample', '--allow-network'), ('draw', '--plan-id', 'sample'),
                    ('item', 'fetch', '--plan-id', 'sample', '--item', order[0]['item_id'], '--allow-network'),
                    ('build-case', '--plan-id', 'sample', '--item', order[0]['item_id']),
                    ('build-next', '--plan-id', 'sample', '--allow-network'),
                    ('select', 'finalize', '--plan-id', 'sample'), ('select', 'verify', '--plan-id', 'sample')]
        for command in commands:
            self.assertEqual(self.cli(*command, code=2), 'plan_changed')

    def test_rule3_future_window_and_wrong_operator_kind(self):
        for date_value in (AS_OF, '2026-11-27'):
            self.plan['window']['end'] = date_value
            self.assertEqual(self.freeze_error(), 'window_not_past')
        self.plan['window']['end'] = '2025-12-31'
        for field, op, value in (('status', 'any_in', ['reviewed']), ('subjects', 'eq', 'theory')):
            self.plan['eligibility'] = [{'field': field, 'op': op, 'value': value}]
            self.assertEqual(self.freeze_error(), 'operator_field_kind')

    def test_rule3_as_of_cannot_be_in_future(self):
        sources.remember_definition(self.corpus, self.source)
        future = (sources.datetime.now(sources.timezone.utc).date() + timedelta(days=1)).isoformat()
        self.assertEqual(self.cli('sampling', 'freeze', '--plan', self.plan_path, '--as-of', future, code=2), 'as_of_in_future')
        self.assertFalse(any(e['event'] == 'sampling_frozen' for e in self.corpus.events()))

    def freeze_error(self):
        sources.remember_definition(self.corpus, self.source)
        write(self.plan_path, self.plan)
        return self.cli('sampling', 'freeze', '--plan', self.plan_path, '--as-of', AS_OF, code=2)

    def test_rule4_ten_row_hash_order_hand_computation(self):
        order = self.setup_draw()
        keys = [(hashlib.sha256(f'fixed-before-looking:{i}'.encode('utf-8')).hexdigest(), str(i)) for i in range(10)]
        expected = [i for k, i in sorted(keys)]
        self.assertEqual([r['item_id'] for r in order], expected)
        for pos, row in enumerate(order):
            self.assertEqual(row['position'], pos)
            self.assertEqual(row['key'], dict((i, k) for k, i in keys)[row['item_id']])
        self.assertEqual(self.cli('draw', '--plan-id', 'sample', code=2), 'draw_already_complete')

    def test_rule4_eligibility_strata_and_mode_branches(self):
        self.plan['eligibility'] = [{'field': 'version', 'op': 'gte', 'value': 2}, {'field': 'status', 'op': 'eq', 'value': 'reviewed'}]
        self.plan['excluded_ids'] = [{'item_id': '8', 'reason': 'fixed control'}]
        order = self.setup_draw()
        self.assertNotIn('8', [r['item_id'] for r in order])
        self.assertEqual({r['mode'] for r in order}, {'empirical', 'modeling', 'hybrid'})
        for row in order:
            self.assertEqual(row['mode'], ('empirical', 'modeling', 'hybrid')[int(row['item_id']) % 3])
        singles = {'x': 'a', 'n': 4, 'many': ['a', 'b']}
        for op, field, value in [('in', 'x', ['a']), ('not_in', 'x', ['z']), ('lte', 'n', 4),
                                 ('any_in', 'many', ['b']), ('none_in', 'many', ['z'])]:
            self.assertTrue(sources.passes(singles, [{'op': op, 'field': field, 'value': value}]))

    def test_rule4_selection_passes_exactly_recorded_exclusions(self):
        order = self.setup_draw()
        first = order[0]['item_id']
        self.xml[first] = self.xml[first].replace(b'urn:synthetic:licence', b'urn:synthetic:licencf')
        result = self.cli('build-next', '--plan-id', 'sample', '--allow-network')
        self.assertEqual(result['results'][0]['excluded'], 'licence_not_allowed')
        self.cli('select', 'finalize', '--plan-id', 'sample')
        selection = core.read(self.corpus_path / 'sources/plans/sample/selection.json')
        self.assertEqual([r['item_id'] for r in selection['selected']], [r['item_id'] for r in order[1:4]])
        self.assertEqual(selection['excluded'], [{'item_id': first, 'position': 0, 'reason': 'licence_not_allowed'}])
        self.assertEqual(self.cli('select', 'verify', '--plan-id', 'sample')['verified'], True)
        event = [e for e in self.corpus.events() if e['event'] == 'selection_complete'][0]
        self.assertEqual(event['selection_sha256'], sha((self.corpus_path / event['selection_path']).read_bytes()))

    def test_rule4_two_strata_skipped_unfetched_until_key_failure(self):
        self.plan['strata'] = [{'name': 'theory', 'where': [{'field': 'subjects', 'op': 'any_in', 'value': ['theory']}], 'size': 1},
                               {'name': 'rest', 'where': [], 'size': 2}]
        order = self.setup_draw()
        self.cli('build-next', '--plan-id', 'sample', '--allow-network')
        # Hand walk with explicit counts, independently of sources.walk.
        counts = {'theory': 0, 'rest': 0}
        chosen, skipped = [], []
        for row in order:
            if counts[row['stratum']] == {'theory': 1, 'rest': 2}[row['stratum']]:
                skipped.append(row)
            else:
                chosen.append(row)
                counts[row['stratum']] += 1
        for row in skipped:
            self.assertFalse(any('/items/' + row['item_id'] + '/' in u for u in self.calls))
        first = next(r for r in chosen if r['stratum'] == 'theory')
        self.corpus.journal('key_prep_failed', case_id='synthetic_' + first['item_id'] + '_v1')
        next_theory = next(r for r in skipped if r['stratum'] == 'theory')
        self.assertEqual(sources.next_candidate(self.corpus, 'sample')[0]['item_id'], next_theory['item_id'])
        self.fetch_build(next_theory['item_id'])
        self.cli('select', 'finalize', '--plan-id', 'sample')
        result = core.read(self.corpus_path / 'sources/plans/sample/selection.json')
        expected = [r['item_id'] for r in chosen if r != first] + [next_theory['item_id']]
        self.assertEqual({r['item_id'] for r in result['selected']}, set(expected))
        self.assertEqual(result['excluded'][0]['reason'], 'key_preparation_failed')

    def test_rule4_short_stratum_and_pending(self):
        self.plan['strata'][0]['size'] = 11
        self.setup_draw()
        self.assertEqual(self.cli('select', 'finalize', '--plan-id', 'sample', code=2), 'stratum_short')

    def test_rule4_out_of_order_unknown_and_pending(self):
        order = self.setup_draw()
        for command in ('item', 'build-case'):
            args = ['item', 'fetch'] if command == 'item' else ['build-case']
            if command == 'item':
                args.append('--allow-network')
            self.assertEqual(self.cli(*args, '--plan-id', 'sample', '--item', order[1]['item_id'], code=2), 'out_of_order')
            self.assertEqual(self.cli(*args, '--plan-id', 'sample', '--item', 'absent', code=2), 'item_not_in_draw')
        self.assertEqual(self.cli('select', 'finalize', '--plan-id', 'sample', code=2), 'candidate_pending')

    def test_rule4_selection_verifier_detects_each_byte_edit(self):
        self.setup_draw()
        self.cli('build-next', '--plan-id', 'sample', '--allow-network')
        self.cli('select', 'finalize', '--plan-id', 'sample')
        for name in ('draw', 'listing', 'selection'):
            path = self.corpus_path / 'sources/plans/sample' / (name + '.json')
            original = path.read_bytes()
            path.write_bytes(original + b' ')
            self.assertEqual(self.cli('select', 'verify', '--plan-id', 'sample', code=2), name + '_changed')
            path.write_bytes(original)

    def test_rule4_incomplete_listing_and_retry(self):
        self.freeze()
        self.probe()
        with patch.object(adapter, 'listing', side_effect=[([], 10)]):
            self.assertEqual(self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network', code=2), 'listing_incomplete')
        self.assertFalse((self.corpus_path / 'sources/plans/sample/listing.json').exists())
        self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network')
        self.assertEqual(self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network', code=2), 'listing_already_frozen')

    def test_round2_missing_and_empty_terms_freeze_but_are_not_drawn(self):
        expected = []
        for index, (dimension, missing) in enumerate((('strength', True), ('significance', False),
                                                     ('significance', True), ('strength', False))):
            key, scale = self.definition['listing_fields'][dimension + '_terms']['path'].split('.')
            if missing:
                del self.rows[index][key][scale]
            else:
                self.rows[index][key][scale] = []
            expected.append({'item_id': str(index), 'reasons': {
                dimension: 'assessment_terms_missing' if missing else 'assessment_terms_empty'}})
        order = self.setup_draw()
        base = self.corpus_path / 'sources/plans/sample'
        listing = core.read(base / 'listing.json')
        drawn = core.read(base / 'draw.json')
        self.assertEqual(listing['total'], 10)
        self.assertEqual([row['item_id'] for row in listing['rows']], list(map(str, range(10))))
        for index, entry in enumerate(expected):
            self.assertEqual(listing['rows'][index]['ineligibility_reasons'], entry['reasons'])
        self.assertEqual(drawn['ineligible'], expected)
        self.assertEqual({row['item_id'] for row in order}, set(map(str, range(4, 10))))
        self.calls.clear()
        self.cli('build-next', '--plan-id', 'sample', '--allow-network')
        self.assertFalse(any('/items/' + str(i) + '/' in url for i in range(4) for url in self.calls))
        self.cli('select', 'finalize', '--plan-id', 'sample')
        self.assertTrue(self.cli('select', 'verify', '--plan-id', 'sample')['verified'])
        for field in ('id', 'version', 'published', 'versionDate', 'reviewedDate'):
            with self.subTest(missing_required_field=field):
                item = listing_item('required')
                del item[field]
                self.assert_refusal('listing_fields', adapter.normalize_listing,
                                    json.dumps({'items': [item], 'total': 1}).encode(), self.definition)

    def test_rule4_total_changes_between_pages(self):
        self.freeze()
        self.probe()
        row = {**self.rows[0], 'item_id': '0', 'response_sha256': 'a' * 64}
        with patch.object(adapter, 'listing', side_effect=[([row], 3), ([], 4)]):
            self.assertEqual(self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network', code=2), 'listing_incomplete')
        self.assertFalse((self.corpus_path / 'sources/plans/sample/listing.json').exists())

    def test_rule4_refusal_no_candidate_exclusion_or_receipt(self):
        order = self.setup_draw()
        with patch.object(adapter, '_http_get', return_value=(403, b'', 'fetch_failed')) as stub:
            self.assertEqual(self.cli('item', 'fetch', '--plan-id', 'sample', '--item', order[0]['item_id'], '--allow-network', code=2), 'source_refused')
            self.assertEqual(stub.call_count, 1)
        self.assertFalse(any(e['event'] == 'candidate_excluded' for e in self.corpus.events()))
        self.assertFalse((self.corpus_path / 'sources/plans/sample/items').exists())

    def test_rule4_outage_no_candidate_exclusion_or_receipt(self):
        order = self.setup_draw()
        item = order[0]['item_id']
        for command in (('item', 'fetch', '--item', item), ('build-next',)):
            for failure in (OSError('unreachable'), (None, b'', 'fetch_failed')):
                with self.subTest(command=command, failure=type(failure).__name__):
                    kwargs = {'side_effect': failure} if isinstance(failure, Exception) else {'return_value': failure}
                    with patch.object(adapter, '_http_get', **kwargs) as stub:
                        self.assertEqual(self.cli(*command, '--plan-id', 'sample', '--allow-network', code=2), 'source_unreachable')
                    self.assertEqual(stub.call_count, 2)
                    self.assertFalse(any(e['event'] == 'candidate_excluded' for e in self.corpus.events()))
                    self.assertFalse((self.corpus_path / 'sources/plans/sample/items').exists())
                    self.assertEqual(sources.next_candidate(self.corpus, 'sample')[0]['item_id'], item)

    def test_rule4_build_next_stops_after_three_consecutive_exclusions(self):
        order = self.setup_draw()
        for row in order[:3]:
            item = row['item_id']
            self.xml[item] = self.xml[item].replace(b'urn:synthetic:licence', b'urn:synthetic:licencf')
        self.calls.clear()
        self.cli('build-next', '--plan-id', 'sample', '--allow-network', code=2)
        self.assertEqual(len(self.calls), 3)
        exclusions = [e['item_id'] for e in self.corpus.events() if e['event'] == 'candidate_excluded']
        self.assertEqual(exclusions, [r['item_id'] for r in order[:3]])
        self.assertEqual(sources.next_candidate(self.corpus, 'sample')[0]['item_id'], order[3]['item_id'])
        self.cli('build-next', '--plan-id', 'sample', '--allow-network')
        self.cli('select', 'finalize', '--plan-id', 'sample')
        selection = core.read(self.corpus_path / 'sources/plans/sample/selection.json')
        self.assertEqual([r['item_id'] for r in selection['selected']], [r['item_id'] for r in order[3:6]])

    def test_rule4_build_next_success_resets_exclusion_streak(self):
        order = self.setup_draw()
        bad = [order[i]['item_id'] for i in (0, 1, 3, 4)]
        for item in bad:
            self.xml[item] = self.xml[item].replace(b'urn:synthetic:licence', b'urn:synthetic:licencf')
        self.cli('build-next', '--plan-id', 'sample', '--allow-network')
        self.assertEqual([e['item_id'] for e in self.corpus.events() if e['event'] == 'candidate_excluded'], bad)
        self.assertEqual(len([e for e in self.corpus.events() if e['event'] == 'case_built']), 3)

    def test_rule4_draw_refuses_existing_case_id(self):
        self.freeze()
        self.probe()
        self.cli('listing', 'fetch', '--plan-id', 'sample', '--allow-network')
        home = self.corpus_path / 'cases/synthetic_0_v1'
        home.mkdir(parents=True, mode=0o700)
        self.assertEqual(self.cli('draw', '--plan-id', 'sample', code=2), 'case_id_taken')
        self.assertFalse((self.corpus_path / 'sources/plans/sample/draw.json').exists())
        self.assertFalse(any(e['event'] == 'draw_complete' for e in self.corpus.events()))

    def test_rule4_fetch_failure_recorded_only_when_building(self):
        order = self.setup_draw()
        item_id = order[0]['item_id']
        with patch.object(adapter, '_http_get', return_value=(500, b'', 'fetch_failed')):
            self.cli('item', 'fetch', '--plan-id', 'sample', '--item', item_id, '--allow-network')
        self.assertFalse(any(e['event'] == 'candidate_excluded' for e in self.corpus.events()))
        self.assertEqual(self.cli('build-case', '--plan-id', 'sample', '--item', item_id)['excluded'], 'fetch_failed')
        self.assertEqual(self.cli('build-case', '--plan-id', 'sample', '--item', item_id, code=2), 'out_of_order')

    def test_rule5_all_modes_structural_split_accounting_and_core_case(self):
        self.plan['strata'][0]['size'] = 10
        order = self.setup_draw()
        for row in order:
            result = self.fetch_build(row['item_id'])
            home = self.corpus_path / 'cases' / result['case_id']
            manuscript = (home / 'manuscript.txt').read_text()
            for token in ('ASSESSSECRET', 'REVIEWONE', 'REVIEWTWO', 'RESPONSESECRET', 'ROOTRESPONSESECRET',
                          'FRONTSECRET', 'NAMESECRET', 'TYPEDSECRET', 'BACKSECRET', 'FLOATSECRET'):
                self.assertNotIn(token, manuscript)
            rec = core.read(home / 'source.json')
            self.assertEqual(rec['accounting']['selected_nonwhitespace'], rec['accounting']['manuscript_nonwhitespace'] + rec['accounting']['dropped_nonwhitespace'])
            self.assertEqual(rec['accounting']['dropped_nonwhitespace'], len('DROPINLINE') + len('DROPFIGURE'))
            self.assertEqual(rec['facts']['unknown_sub_articles'], {'author-response': 1})
            self.assertEqual(rec['facts']['typed_abstracts_omitted'], 1)
            self.assertEqual(rec['facts']['root_responses_omitted'], 1)
            quote = 'The invented analysis needs a clearer independent comparison.'
            write(home / 'key.json', {'schema_version': 2, 'case_id': result['case_id'], 'prepared_by': 'Synthetic preparer',
                                     'prepared_before_reading_manuscript': True, 'preparation': {'method': 'manual', 'fixture': True},
                                     'grounds': [{'id': 'g1', 'statement': 'Comparison is missing.', 'decisive': True,
                                                  'document_id': 'assessment_000', 'quote': quote, 'quote_sha256': sha(quote.encode())}]})
            case, key = self.corpus.case(result['case_id'])
            self.assertEqual(case['research_mode'], ('empirical', 'modeling', 'hybrid')[int(row['item_id']) % 3])
            self.assertEqual(case['source']['manuscript_public_since'], '2025-03-01')
            self.assertEqual(case['outcome']['grades']['strength'], {'terms': ['high', 'medium'], 'level': 'medium'})
            self.assertEqual(case['source']['record_sha256'], sha((home / 'source.json').read_bytes()))
        self.assertEqual(self.cli('build-next', '--plan-id', 'sample', '--allow-network')['results'], [])

    def test_rule5_paragraph_oracles(self):
        ps = self.raw_build()['manuscript'].split('\n\n')
        self.assertIn('1.Placeholder Q. Invented citation.', ps)
        self.assertIn('Cell alpha Cell beta', ps)
        self.assertIn('x = y + 7', ps)
        at = ps.index('Figure 1')
        self.assertEqual(ps[at:at+3], ['Figure 1', 'Figure title', 'Figure narrative.'])
        self.assertIn('Beforeafter.', ps)
        self.assertEqual(adapter.paragraphs(adapter.ET.fromstring('<body>head <i>inline</i><graphic>gone</graphic> tail<p>block <b>bold</b>.</p>end</body>')),
                         ['head inline tail', 'block bold.', 'end'])

    def test_rule5_forbidden_nested_parts_root_and_type(self):
        for tag in ('sub-article', 'response'):
            self.assert_refusal('unexpected_structure', self.raw_build, jats().replace(b'<body><sec>', f'<body><{tag}/><sec>'.encode(), 1))
        self.assert_refusal('article_type_not_allowed', self.raw_build, jats().replace(b'article-type="research-article"', b'article-type="other"', 1))
        self.assert_refusal('unexpected_structure', self.raw_build, jats().replace(b'<floats-group>', b'<unknown>').replace(b'</floats-group>', b'</unknown>'))

    def test_rule5_safe_parser_failures(self):
        cases = [('xml_entity_declaration', b'<!DOCTYPE article [<!ENTITY x "huge">]><article>&x;</article>'),
                 ('xml_entity_declaration', b'<!DOCTYPE article [<!ENTITY x SYSTEM "https://archive.invalid/x">]><article>&x;</article>'),
                 ('xml_entity_declaration', b'<!DOCTYPE article SYSTEM "https://archive.invalid/x"><article>&unknown;</article>'),
                 ('xml_too_large', b'x' * 200001), ('xml_too_deep', b'<x>' * 33 + b'</x>' * 33),
                 ('xml_unparseable', b'<article>')]
        for reason, payload in cases:
            with self.subTest(reason=reason):
                self.assert_refusal(reason, adapter.parse_xml, payload, self.definition)

    def test_rule5_unknown_encoding_is_a_journaled_exclusion(self):
        order = self.setup_draw()
        item = order[0]['item_id']
        self.xml[item] = jats().replace(b'version="1.0"', b'version="1.0" encoding="unknown-synthetic-encoding"', 1)
        self.assertEqual(self.fetch_build(item)['excluded'], 'xml_unparseable')
        self.assertEqual(self.corpus.events()[-1]['reason'], 'xml_unparseable')
        self.assertFalse((self.corpus_path / 'cases').exists())
        for error in (ValueError, LookupError):
            with patch.object(adapter.ET, 'fromstring', side_effect=error):
                self.assert_refusal('xml_unparseable', adapter.parse_xml, jats(), self.definition)

    def test_round2_overflow_year_is_a_journaled_exclusion(self):
        order = self.setup_draw()
        item = order[0]['item_id']
        self.xml[item] = self.xml[item].replace(b' iso-8601-date="2025-04-08"', b'', 1).replace(
            b'<year>2025</year>', b'<year>999999999999999999999999</year>', 1)
        self.assertEqual(self.fetch_build(item)['excluded'], 'unexpected_structure')
        event = self.corpus.events()[-1]
        self.assertEqual((event['event'], event['item_id'], event['reason']),
                         ('candidate_excluded', item, 'unexpected_structure'))
        self.assertEqual(sources.next_candidate(self.corpus, 'sample')[0]['item_id'], order[1]['item_id'])
        self.assertFalse((self.corpus_path / 'cases').exists())

    def test_rule5_identical_case_recovers_before_case_built_journal(self):
        self.check_case_recovery('retrospective')

    def test_rule5_identical_prospective_case_recovers(self):
        self.check_case_recovery('prospective')

    def test_rule5_identical_case_recovers_without_build_record(self):
        self.check_case_recovery('retrospective', before_build_record=True)

    def test_round2_partial_case_recovers_without_rewriting_existing_files(self):
        self.check_case_recovery('retrospective', after_case_files=2)

    def check_case_recovery(self, timing, before_build_record=False, after_case_files=None):
        self.plan['timing'] = timing
        order = self.setup_draw()
        item = order[0]['item_id']
        self.cli('item', 'fetch', '--plan-id', 'sample', '--item', item, '--allow-network')
        journal = self.corpus.journal
        exclusive = sources.exclusive
        def interrupt(kind, **fields):
            if kind == 'case_built':
                raise KeyboardInterrupt
            return journal(kind, **fields)
        def interrupt_write(corpus, relative, data):
            if before_build_record and 'builds' in relative.parts:
                raise KeyboardInterrupt
            path = exclusive(corpus, relative, data)
            if after_case_files and relative.parts[0] == 'cases':
                home = self.corpus_path / relative.parts[0] / relative.parts[1]
                if sum(p.is_file() for p in home.rglob('*')) == after_case_files:
                    raise KeyboardInterrupt
            return path
        with patch.object(self.corpus, 'journal', side_effect=interrupt), patch.object(sources, 'exclusive', side_effect=interrupt_write):
            with self.assertRaises(KeyboardInterrupt):
                sources.build_case(self.corpus, 'sample', item)
        home = self.corpus_path / f'cases/synthetic_{item}_v1'
        before = {p.relative_to(home): p.read_bytes() for p in home.rglob('*') if p.is_file()}
        timestamps = {p: (home / p).stat().st_mtime_ns for p in before}
        if after_case_files:
            self.assertEqual(len(before), after_case_files)
        result = self.cli('build-case', '--plan-id', 'sample', '--item', item)
        self.assertEqual(result['case_id'], home.name)
        for path, data in before.items():
            self.assertEqual((home / path).read_bytes(), data)
            self.assertEqual((home / path).stat().st_mtime_ns, timestamps[path])
        case = core.read(home / 'case.json')
        expected = {'manuscript.txt', 'source.json', 'case.json'} | {d['path'] for d in case['decision_documents']}
        self.assertEqual({str(p.relative_to(home)) for p in home.rglob('*') if p.is_file()}, expected)
        self.assertEqual(len([e for e in self.corpus.events() if e['event'] == 'case_built']), 1)
        self.cli('build-next', '--plan-id', 'sample', '--allow-network')
        self.cli('select', 'finalize', '--plan-id', 'sample')

    def test_rule5_different_existing_case_refuses_recovery(self):
        order = self.setup_draw()
        item = order[0]['item_id']
        self.cli('item', 'fetch', '--plan-id', 'sample', '--item', item, '--allow-network')
        home = self.corpus_path / f'cases/synthetic_{item}_v1'
        write(home / 'manuscript.txt', b'different')
        self.assertEqual(self.cli('build-case', '--plan-id', 'sample', '--item', item, code=2), 'case_exists')
        self.assertEqual((home / 'manuscript.txt').read_bytes(), b'different')
        self.assertFalse(any(e['event'] == 'case_built' for e in self.corpus.events()))

    def test_rule2_shipped_listing_shape_and_integer_version(self):
        definition = core.read(ROOT / 'contracts/calibration/sources/reviewed_preprints_life_science.json')
        item = {}
        def assign(node, path, value):
            head, *tail = path.split('.')
            if head == '*':
                node.append({})
                assign(node[-1], '.'.join(tail), value)
            elif tail:
                assign(node.setdefault(head, [] if tail[0] == '*' else {}), '.'.join(tail), value)
            else:
                node[head] = value
        for path in definition['listing']['required_paths']:
            descendants = [f['path'] for f in definition['listing_fields'].values() if f['path'].startswith(path + '.')]
            assign(item, path, [] if any(p.startswith(path + '.*') for p in descendants) else {} if descendants else '2025-04-08')
        values = {'item_id': 'probe', 'version': 2, 'published': '2025-04-01', 'version_date': '2025-06-01',
                  'status': 'reviewed', 'subjects': 'observation', 'strength_terms': ['MEDIUM', 'high'],
                  'significance_terms': ['large']}
        for name, field in definition['listing_fields'].items():
            assign(item, field['path'], values[name])
        payload = json.dumps({'items': [item], 'total': 1}).encode()
        rows, total = adapter.normalize_listing(payload, definition)
        self.assertEqual(total, 1)
        self.assertEqual(rows[0]['strength_terms'], ['medium', 'high'])
        self.assertEqual(rows[0]['significance_terms'], ['large'])
        self.assertIs(type(rows[0]['version']), int)
        for requested, expected in ((1, 'ok'), (2, 'ok'), (3, 'listing_fields')):
            recorder = unittest.mock.Mock()
            recorder.get.side_effect = [(jats(), {}), (payload, {})]
            self.assertEqual(adapter.probe(definition, 'probe', requested, recorder)['listing_fields'], expected)
        for invalid in ('2', 2.0, True):
            assign(item, definition['listing_fields']['version']['path'], invalid)
            self.assert_refusal('listing_fields', adapter.normalize_listing,
                                json.dumps({'items': [item], 'total': 1}).encode(), definition)

    def test_round2_real_assessment_key_is_only_in_shipped_definition(self):
        definition = core.read(ROOT / 'contracts/calibration/sources/reviewed_preprints_life_science.json')
        real_key = definition['listing_fields']['strength_terms']['path'].split('.')[0]
        for content in (json.dumps(source_definition()), json.dumps(listing_item('probe')),
                        (ROOT / 'docs/calibration_sources.md').read_text(), Path(__file__).read_text()):
            self.assertNotIn(real_key, content)

    def test_rule5_bad_licence_creates_no_case_and_unknown_grade(self):
        self.assert_refusal('unknown_grade_term', self.raw_build, jats().replace(b'<kwd>medium</kwd>', b'<kwd>unknown</kwd>'))
        order = self.setup_draw()
        item = order[0]['item_id']
        self.xml[item] = self.xml[item].replace(b'urn:synthetic:licence', b'urn:synthetic:licencf')
        self.assertEqual(self.fetch_build(item)['excluded'], 'licence_not_allowed')
        self.assertFalse((self.corpus_path / 'cases').exists())

    def test_rule5_own_permissions_are_checked_even_on_unknown_roles(self):
        raw = jats().replace(b'<body><p>RESPONSESECRET', b'<permissions><license href="forbidden"/></permissions><body><p>RESPONSESECRET')
        self.assert_refusal('licence_not_allowed', self.raw_build, raw)

    def test_rule5_missing_decision_documents(self):
        self.assert_refusal('no_assessment', self.raw_build, jats().replace(b'article-type="editor-report"', b'article-type="unknown"'))
        self.assert_refusal('no_reviews', self.raw_build, jats().replace(b'article-type="referee-report"', b'article-type="unknown"'))

    def test_rule5_require_keys_enforced(self):
        self.plan['require_keys'] = True
        self.setup_draw()
        self.cli('build-next', '--plan-id', 'sample', '--allow-network')
        self.assertEqual(self.cli('select', 'finalize', '--plan-id', 'sample', code=2), 'key_pending')

    def test_rule5_prospective_has_no_case_decisions(self):
        self.plan['timing'] = 'prospective'
        order = self.setup_draw()
        result = self.fetch_build(order[0]['item_id'])
        home = self.corpus_path / 'cases' / result['case_id']
        case, key = self.corpus.case(result['case_id'])
        self.assertEqual(case['outcome'], {'kind': 'graded', 'status': 'pending'})
        self.assertEqual(case['decision_documents'], [])
        self.assertFalse((home / 'decision').exists())
        refs = list((self.corpus_path / 'sources/plans/sample/leak_references' / order[0]['item_id']).glob('*.txt'))
        self.assertEqual(len(refs), 3)

    def test_rule6_exact_window_boundary(self):
        manuscript = 'abcdefghijklmnopqrstuvwxyz0123456789' * 4
        limits = {'window_chars': 80, 'min_paragraph_chars': 80}
        self.assert_refusal('leak_overlap', sources.leak_check, manuscript, manuscript,
                            [{'text': manuscript[:80]}], [], limits, [])
        self.assertEqual(sources.leak_check(manuscript, manuscript, [{'text': manuscript[:79]}], [], limits, [])['result'], 'ok')

    def test_rule6_short_paragraph_unicode_and_leak_references(self):
        manuscript = 'A synthetic copied paragraph long enough for the short check.'
        for docs, refs in (([{'text': manuscript}], []), ([], [{'text': manuscript}])):
            self.assert_refusal('leak_paragraph', sources.leak_check, manuscript, '', docs, refs, self.plan['leak'], [])
        self.assertEqual(sources.normalize(' ＡＢＣ\n  deF '), ' abc def ')
        self.assert_refusal('leak_paragraph', sources.leak_check, 'Ａ' * 40, '', [{'text': 'a' * 40}], [], self.plan['leak'], [])

    def test_rule6_markers_body_but_not_references(self):
        body = jats().replace(b'<title>Methods</title>', b'<title>outcome marker</title>')
        built = self.raw_build(body)
        self.assert_refusal('marker_present', sources.leak_check, built['manuscript'], built['marker_text'], built['documents'], [], self.plan['leak'], self.definition['markers'])
        refs = self.raw_build(jats().replace(b'Placeholder Q.', b'outcome marker'))
        self.assertEqual(sources.leak_check(refs['manuscript'], refs['marker_text'], refs['documents'], [], self.plan['leak'], self.definition['markers'])['result'], 'ok')
        refs = self.raw_build(jats().replace(b'<body><sec>', b'<body><ref-list><ref>outcome marker</ref></ref-list><sec>', 1))
        self.assertEqual(sources.leak_check(refs['manuscript'], refs['marker_text'], refs['documents'], [], self.plan['leak'], self.definition['markers'])['result'], 'ok')

    def test_rule6_case_excluded_on_verbatim_carry_over(self):
        order = self.setup_draw()
        item = order[0]['item_id']
        quote = b'Zorvani ' * 12
        self.xml[item] = self.xml[item].replace(b'<body><sec>', b'<body><p>' + quote + b'</p><sec>', 1).replace(b'REVIEWONE ', quote)
        self.assertEqual(self.fetch_build(item)['excluded'], 'leak_overlap')
        self.assertFalse((self.corpus_path / 'cases').exists())

    def test_records_contain_no_fixture_text(self):
        order = self.setup_draw()
        self.fetch_build(order[0]['item_id'])
        for path in self.corpus_path.rglob('*.json'):
            if path.name in ('case.json', 'source.json') and path == self.source:
                continue
            content = path.read_text()
            for forbidden in ('ASSESSSECRET', 'REVIEWONE', 'REVIEWTWO', 'Figure narrative', 'FRONTSECRET', 'BACKSECRET'):
                self.assertNotIn(forbidden, content)
        for path in self.corpus_path.rglob('*.jsonl'):
            self.assertNotIn('ASSESSSECRET', path.read_text())

    def test_schemas_validate_configuration_and_runtime_outputs(self):
        core.validate(self.definition, 'calibration_source')
        shipped = core.read(ROOT / 'contracts/calibration/sources/reviewed_preprints_life_science.json')
        core.validate(shipped, 'calibration_source')
        for field in ('decision_date', 'publication_history'):
            self.assertEqual(shipped[field], self.definition[field])
            for key in ('path', 'attribute', 'value', 'date_attribute'):
                with self.subTest(selector=field, missing=key):
                    invalid = {**self.definition, field: {k: v for k, v in self.definition[field].items() if k != key}}
                    self.assert_refusal('invalid_calibration_source', core.validate, invalid, 'calibration_source')
        self.setup_draw()
        self.cli('build-next', '--plan-id', 'sample', '--allow-network')
        self.cli('select', 'finalize', '--plan-id', 'sample')
        for kind in ('listing', 'draw', 'selection'):
            core.validate(core.read(self.corpus_path / 'sources/plans/sample' / (kind + '.json')), 'calibration_' + kind)
        for filename, schema in [('sample_build_record.json', 'calibration_source_record'),
                                 ('sample_selection.json', 'calibration_selection')]:
            core.validate(core.read(ROOT / 'tests/fixtures/m7b_sources' / filename), schema)

    def test_checkout_and_everything_outside_corpus_unchanged(self):
        checkout = self.temp / 'checkout'
        checkout.mkdir()
        subprocess.run(['git', 'init', '-q', str(checkout)], check=True)
        (checkout / 'sentinel').write_bytes(b'untouched')
        # The only pre-existing inputs outside the corpus remain byte-identical.
        def snapshot():
            return {str(p.relative_to(self.temp)): p.read_bytes() for p in self.temp.rglob('*')
                    if p.is_file() and not p.is_relative_to(self.corpus_path)}
        before = snapshot()
        cwd = Path.cwd()
        try:
            os.chdir(checkout)
            self.setup_draw()
            self.cli('build-next', '--plan-id', 'sample', '--allow-network')
            self.cli('select', 'finalize', '--plan-id', 'sample')
            self.cli('select', 'verify', '--plan-id', 'sample')
        finally:
            os.chdir(cwd)
        self.assertEqual(snapshot(), before)
        self.assert_refusal('corpus_inside_git', core.Corpus, checkout)

    def test_corpus_symlink_escape_refused(self):
        outside = self.temp / 'outside'
        outside.mkdir(mode=0o700)
        (self.corpus_path / 'sources').symlink_to(outside, target_is_directory=True)
        self.assert_refusal('unsafe_source_path', sources.exclusive, self.corpus, 'sources/a', b'a')
        self.assertEqual(list(outside.iterdir()), [])


@unittest.skipUnless(os.environ.get('SWARM_LIVE_SOURCE_TESTS') == '1' and os.environ.get('SWARM_LIVE_SOURCE_ITEM'),
                     'live opt-in and operator item required')
class LiveProbeTests(unittest.TestCase):
    def test_optional_live_probe(self):
        with tempfile.TemporaryDirectory() as temporary:
            home = Path(temporary) / 'corpus'
            home.mkdir(mode=0o700)
            code = sources.main(['--corpus', str(home), 'probe', '--source',
                                 str(ROOT / 'contracts/calibration/sources/reviewed_preprints_life_science.json'),
                                 '--item', os.environ['SWARM_LIVE_SOURCE_ITEM'], '--version', '1',
                                 '--listing-page', os.environ.get('SWARM_LIVE_SOURCE_PAGE', '1'), '--allow-network'])
            self.assertEqual(code, 0)
            event = [e for e in core.Corpus(home).events() if e['event'] == 'source_probe'][-1]
            self.assertTrue(all(v == 'ok' for v in event['results'].values()), event['results'])


if __name__ == '__main__':
    unittest.main()
