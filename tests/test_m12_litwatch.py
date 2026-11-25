"""Synthetic CLI and adapter acceptance checks; every mutable path is temporary."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/fixtures/m12_litwatch'
EARLY = '2026-01-03T00:00:00Z'
NEXT = '2026-01-04T00:00:00Z'
LATE = '2026-01-18T00:00:00Z'
EXPECTED = {
    'empirical': ['velora', 'talven', 'patterns', 'reveal', 'neral', 'shifts', 'beyond', 'lumer', 'drift'],
    'modeling': ['zerith', 'morven', 'bounds', 'constrain', 'pelun', 'cycles', 'beyond', 'darven', 'drift'],
    'hybrid': ['avren', 'kelith', 'bridges', 'connect', 'sorven', 'states', 'beyond', 'timora', 'drift'],
}


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + '\n')
    path.chmod(0o600)
    return path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class LitwatchTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='litwatch-test-')
        self.addCleanup(temporary.cleanup)
        self.temp = Path(temporary.name).resolve()
        self.checkout = self.temp / 'checkout'
        self.checkout.mkdir()
        subprocess.run(['git', 'init', '--quiet', str(self.checkout)], check=True, capture_output=True)
        (self.checkout / 'scripts').mkdir()
        shutil.copy2(ROOT / 'scripts/litwatch.py', self.checkout / 'scripts/litwatch.py')
        shutil.copytree(ROOT / 'contracts/litwatch', self.checkout / 'contracts/litwatch')
        self.home = self.temp / 'private'
        self.home.mkdir(mode=0o700)
        self.input = self.temp / 'inputs'
        shutil.copytree(FIXTURES, self.input)
        self.before = self.snapshot()
        spec = importlib.util.spec_from_file_location('litwatch_under_test', self.checkout / 'scripts/litwatch.py')
        self.module = importlib.util.module_from_spec(spec)
        previous = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            spec.loader.exec_module(self.module)
        finally:
            sys.dont_write_bytecode = previous

    def snapshot(self):
        return {str(p.relative_to(self.checkout)): p.read_bytes() for p in self.checkout.rglob('*') if p.is_file()}

    def tearDown(self):
        self.assertEqual(self.snapshot(), self.before, 'temporary checkout changed')
        for path in self.home.rglob('*'):
            if not path.is_symlink():
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700 if path.is_dir() else 0o600, str(path))

    def cli(self, *args, as_of=EARLY, code=0, home=True, env=None):
        command = [sys.executable, '-B', str(self.checkout / 'scripts/litwatch.py'), *map(str, args), '--as-of', as_of]
        if home:
            command += ['--home', str(self.home)]
        environment = {k: v for k, v in os.environ.items() if k != 'SWARM_PORTFOLIO_HOME'}
        environment.update(env or {})
        output = subprocess.run(command, cwd=self.checkout, env=environment, text=True, capture_output=True)
        self.assertEqual(output.returncode, code, output.stdout + output.stderr)
        return json.loads(output.stdout) if code == 0 else output.stderr.strip()

    def in_process(self, *args, code=0, as_of=EARLY):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            result = self.module.main([*map(str, args), '--home', str(self.home), '--as-of', as_of])
        self.assertEqual(result, code, stdout.getvalue() + stderr.getvalue())
        return json.loads(stdout.getvalue()) if code == 0 else stderr.getvalue().strip()

    def derive(self, mode='empirical', *extra, project=None, unlocked=False, as_of=EARLY):
        directory = self.input / mode
        lock = ['--unlocked'] if unlocked else ['--lock', directory / 'lock.json']
        return self.cli('derive', '--project', project or mode, '--memo', directory / 'memo.json',
                        *lock, '--corpus-manifest', directory / 'corpus.json', *extra, as_of=as_of)

    def configure(self, entries=None, mode='empirical'):
        (self.home / 'litwatch').mkdir(mode=0o700, exist_ok=True)
        return write(self.home / 'litwatch/sources.json', entries if entries is not None else [
            {'id': 'fixture', 'adapter': 'recorded', 'config': {'dir': str(self.input / mode / 'recorded')}}])

    def scan(self, project='empirical', **kwargs):
        return self.cli('scan', '--project', project, '--source', 'fixture', **kwargs)['scan']

    def alerts(self, project='empirical', **kwargs):
        return self.cli('alerts', '--project', project, '--json', **kwargs)

    def http_config(self, **changes):
        config = {'url_template': 'https://source.invalid/search?q={query}&since={since}&limit={limit}',
                  'items_path': 'data.items', 'fields': {k: 'record.' + k for k in self.module.PAPER_FIELDS},
                  'timeout_seconds': 5, 'headers_env': {'Authorization': 'SYNTHETIC_HEADER'}}
        config.update(changes)
        self.configure([{'id': 'remote', 'adapter': 'http_json', 'config': config}])
        return config

    def http_payload(self):
        return json.dumps({'data': {'items': [{'record': p} for p in read(self.input / 'empirical/recorded/payload.json')]}}).encode()

    def assert_schema(self, value, schema):
        if 'anyOf' in schema:
            for branch in schema['anyOf']:
                try:
                    self.assert_schema(value, branch)
                    break
                except AssertionError:
                    pass
            else:
                self.fail('no schema alternative matched')
        if 'const' in schema:
            self.assertEqual(value, schema['const'])
        if 'enum' in schema:
            self.assertIn(value, schema['enum'])
        if 'type' in schema:
            types = {'object': dict, 'array': list, 'string': str, 'integer': int,
                     'number': (int, float), 'null': type(None)}
            self.assertIsInstance(value, types[schema['type']])
        if isinstance(value, dict):
            self.assertTrue(set(schema.get('required', [])) <= value.keys())
            properties = schema.get('properties', {})
            if schema.get('additionalProperties') is False:
                self.assertTrue(value.keys() <= properties.keys())
            for key in value.keys() & properties.keys():
                self.assert_schema(value[key], properties[key])
        if isinstance(value, list):
            self.assertGreaterEqual(len(value), schema.get('minItems', 0))
            for item in value:
                self.assert_schema(item, schema.get('items', {}))
        if isinstance(value, str) and 'pattern' in schema:
            self.assertRegex(value, schema['pattern'])
        if isinstance(value, (int, float)):
            self.assertGreaterEqual(value, schema.get('minimum', value))
            self.assertLessEqual(value, schema.get('maximum', value))

    def test_derive_hand_calculation_all_modes(self):
        for mode, expected in EXPECTED.items():
            with self.subTest(mode=mode):
                result = self.derive(mode)
                profile = result['profile']
                title = read(self.input / mode / 'memo.json')['title']
                self.assertEqual(profile['queries'], [{'text': title, 'origin': 'derived'},
                                  {'text': ' '.join(expected[:8]), 'origin': 'derived'}])
                self.assertEqual(profile['claim_terms'], sorted(expected))
                self.assertEqual(profile['lock']['sha256'], digest(self.input / mode / 'lock.json'))
                self.assertEqual(profile['memo']['sha256'], digest(self.input / mode / 'memo.json'))
                self.assert_schema(profile, read(ROOT / 'contracts/schemas/litwatch_profile_v1.json'))

    def test_lock_binding_bad_hash_and_immutable_profiles(self):
        for mode in EXPECTED:
            lock = self.input / mode / 'lock.json'
            write(lock, {'hashes': ['0' * 64]})
            self.assertEqual(self.cli('derive', '--project', mode, '--memo', self.input / mode / 'memo.json',
                                     '--lock', lock, code=2), 'memo_not_in_lock')
        first = self.derive(unlocked=True)
        original = Path(first['path']).read_bytes()
        second = self.derive(unlocked=True)
        self.assertNotEqual(first['path'], second['path'])
        self.assertEqual(Path(first['path']).read_bytes(), original)

    def test_unlocked_label_and_added_query_attribution(self):
        for mode in EXPECTED:
            with self.subTest(mode=mode):
                profile = self.derive(mode, unlocked=True)['profile']
                self.configure(mode=mode)
                scan = self.scan(mode)
                self.assertEqual(profile['basis'], 'unlocked_draft')
                self.assertEqual(scan['basis'], 'unlocked_draft')
                self.assertTrue(all(row['alert']['design_basis'] == 'unlocked_draft' for row in self.alerts(mode)))
                added = self.derive(mode, '--add-query', 'Extra invented phrase', '--reason', 'Broaden terms',
                                    '--by-role', 'principal', '--by-family', 'reasoner')['profile']['queries'][-1]
                self.assertEqual(added, {'text': 'Extra invented phrase', 'origin': 'added', 'reason': 'Broaden terms',
                                         'by_role': 'principal', 'by_family': 'reasoner'})

    def test_scan_all_modes_evidence_and_deduplication(self):
        for mode in EXPECTED:
            with self.subTest(mode=mode):
                self.derive(mode)
                self.configure(mode=mode)
                scan = self.scan(mode)
                self.assertEqual(scan['status'], 'complete')
                self.assertEqual(scan['papers_seen'], 4)
                self.assertEqual(len(scan['new_keys']), 3)
                self.assertEqual(len(scan['known_overlap']), 2)
                alerts = self.alerts(mode)
                self.assertEqual(sorted(r['alert']['level'] for r in alerts), ['collision', 'near'])
                for row in alerts:
                    alert = row['alert']
                    evidence = alert['evidence']
                    self.assertEqual(evidence['response']['sha256'], digest(evidence['response']['path']))
                    payload = read(evidence['response']['path'])
                    self.assertEqual(payload[evidence['response']['item_index']]['title'], alert['paper']['title'])
                    self.assertEqual(evidence['policy_sha256'], digest(self.checkout / 'contracts/litwatch/policy.json'))
                    self.assertEqual(evidence['thresholds'], {'collision_coverage': .5, 'near_coverage': .3})
                    self.assertEqual(evidence['coverage'], 1 if alert['level'] == 'collision' else .333333)
                    self.assertEqual(len(evidence['matched_terms']), 9 if alert['level'] == 'collision' else 3)
                    self.assert_schema(alert, read(ROOT / 'contracts/schemas/litwatch_alert_v1.json'))
                self.assert_schema(scan, read(ROOT / 'contracts/schemas/litwatch_scan_v1.json'))
                seen = self.home / f'litwatch/{mode}/seen.jsonl'
                before = seen.read_bytes()
                again = self.scan(mode, as_of=NEXT)
                self.assertEqual(again['alert_ids'], [])
                self.assertEqual(again['new_keys'], [])
                self.assertEqual(seen.read_bytes(), before)
                self.assertEqual(len(before.splitlines()), 4)

    def test_anchor_contiguity_missing_group_and_excerpt(self):
        anchors = write(self.temp / 'anchors.json', {'by_role': 'principal', 'by_family': 'reasoner', 'groups': [
            {'name': 'first', 'any_of': ['Velora and talven']},
            {'name': 'missing', 'any_of': ['Absent invented phrase']}]})
        profile = self.derive('empirical', '--anchors-file', anchors)['profile']
        self.configure()
        self.scan()
        self.assertTrue(all(r['alert']['level'] == 'near' for r in self.alerts()))
        alert = next(r['alert'] for r in self.alerts() if r['alert']['paper']['doi'])
        self.assertEqual(alert['evidence']['coverage'], 1)
        self.assertEqual(alert['evidence']['anchors'][0]['phrase'], 'Velora and talven')
        self.assertLessEqual(len(alert['evidence']['anchors'][0]['excerpt']), 240)
        self.assertIsNone(alert['evidence']['anchors'][1]['phrase'])
        self.assertEqual(profile['anchors_supplied_by'], {'by_role': 'principal', 'by_family': 'reasoner'})
        anchors_value = read(anchors)
        anchors_value['groups'] = [{'name': 'gap', 'any_of': ['velora patterns']}]
        write(anchors, anchors_value)
        self.derive('empirical', '--anchors-file', anchors, project='gap')
        self.scan('gap')
        self.assertTrue(all(r['alert']['level'] == 'near' for r in self.alerts('gap')))

    def test_anchors_alone_can_make_near_and_threshold_boundary(self):
        policy, stopwords = self.module.verify_manifest()
        profile = {'claim_terms': ['one', 'two', 'three', 'four', 'five', 'six'],
                   'anchors': [{'name': 'group', 'any_of': ['invented phrase']}]}
        paper = {'title': 'invented phrase', 'abstract': ''}
        result = self.module.overlap(paper, profile, policy, stopwords)
        self.assertEqual((result['coverage'], result['level']), (0, 'near'))
        profile['anchors'] = []
        paper['title'] = 'one two three'
        self.assertEqual(self.module.overlap(paper, profile, policy, stopwords)['level'], 'collision')

    def test_partial_due_unknown_facts_and_later_complete(self):
        self.derive()
        self.configure()
        index_path = self.input / 'empirical/recorded/index.json'
        index = read(index_path)
        write(index_path, {next(iter(index)): 'payload.json'})
        scan = self.scan()
        self.assertEqual(scan['status'], 'partial')
        self.assertEqual(scan['failures'][0]['status'], 'failed:no_recording')
        self.assertIn('text', scan['failures'][0])
        self.assertTrue(self.cli('due', '--json')[0]['due'])
        snapshot = self.cli('facts', '--project', 'empirical')['snapshot']
        self.assertEqual(snapshot['facts'][0]['status'], 'unknown')
        self.assertEqual(snapshot['facts'][0]['reason'], 'no_complete_scan')
        self.assertIsNone(snapshot['facts'][0]['value'])
        self.assertEqual(snapshot['facts'][1]['value']['status'], 'partial')
        write(index_path, index)
        self.assertEqual(self.scan(as_of=NEXT)['status'], 'complete')
        self.assertEqual(self.cli('facts', '--project', 'empirical', as_of=NEXT)['snapshot']['facts'][0]['status'], 'recorded')

    def test_due_never_scanned_before_and_after_cadence(self):
        self.derive()
        never = self.cli('due', '--json')[0]
        self.assertTrue(never['due'])
        self.assertIsNone(never['last_complete_scan'])
        self.assertEqual(never['next_due'], EARLY)
        self.configure()
        self.scan()
        self.assertFalse(self.cli('due', '--json', as_of=NEXT)[0]['due'])
        self.assertTrue(self.cli('due', '--json', as_of=LATE)[0]['due'])
        self.assertEqual(self.cli('due', '--json')[0]['next_due'], '2026-01-17T00:00:00Z')
        self.assertTrue(self.cli('due', '--json', as_of='2026-01-17T00:00:00Z')[0]['due'])

    def test_stale_and_missing_lock(self):
        self.derive()
        self.configure()
        lock = self.input / 'empirical/lock.json'
        lock.write_text('{}')
        self.assertEqual(self.cli('scan', '--project', 'empirical', '--source', 'fixture', code=2), 'profile_stale')
        lock.unlink()
        self.assertEqual(self.cli('scan', '--project', 'empirical', '--source', 'fixture', code=2), 'lock_missing')

    def test_sources_opt_in_and_validation(self):
        self.assertEqual(self.cli('scan', '--project', 'empirical', '--source', 'fixture', code=2), 'no_profile')
        self.derive()
        self.assertEqual(self.cli('scan', '--project', 'empirical', '--source', 'fixture', code=2), 'no_source_configured')
        self.configure()
        self.assertTrue(self.cli('sources', '--check')['ok'])
        self.assertEqual(self.cli('scan', '--project', 'empirical', '--source', 'absent', code=2), 'source_not_configured')
        self.http_config(url_template='http://source.invalid/{query}')
        self.assertEqual(self.cli('sources', '--check', code=2), 'https_required')

    def test_http_refused_before_call(self):
        self.derive()
        self.http_config()
        with patch.object(self.module, '_http_get', side_effect=AssertionError('must not be called')) as stub:
            self.assertEqual(self.in_process('scan', '--project', 'empirical', '--source', 'remote', code=2), 'network_not_allowed')
            stub.assert_not_called()
        self.assertFalse((self.home / 'litwatch/empirical/scans').exists())

    def test_http_url_and_secret_confinement(self):
        self.derive('empirical', '--add-query', 'Invented & Ｗord?', '--reason', 'Encoding test', '--by-role', 'principal', '--by-family', 'reasoner')
        self.http_config()
        secret = 'PRIVATE_HEADER_SENTINEL'
        with patch.dict(os.environ, {'SYNTHETIC_HEADER': secret}), patch.object(self.module, '_http_get', return_value=self.http_payload()) as stub:
            result = self.in_process('scan', '--project', 'empirical', '--source', 'remote', '--allow-network', '--since', '2026-01-01', '--limit', '7')
        self.assertEqual(result['scan']['status'], 'complete')
        self.assertEqual(stub.call_count, 3)
        self.assertEqual(stub.call_args.args[0], 'https://source.invalid/search?q=Invented%20%26%20%EF%BC%B7ord%3F&since=2026-01-01&limit=7')
        self.assertEqual(stub.call_args.kwargs['headers'], {'Authorization': secret})
        self.assertNotIn(secret, json.dumps(result))
        self.assertTrue(all(secret.encode() not in p.read_bytes() for p in self.home.rglob('*') if p.is_file()))

    def test_secret_in_request_is_refused_before_send_and_not_recorded(self):
        profile = self.derive()['profile']
        config = self.http_config()
        built_url = config['url_template'].format(
            query=self.module.quote_query(profile['queries'][0]['text']), since='', limit=100)
        cases = [(built_url, config['url_template']), ('GET', config['url_template']),
                 ('PRIVATE_HEADER_SENTINEL', 'https://source.invalid/search?token=PRIVATE_HEADER_SENTINEL&q={query}')]
        for secret, template in cases:
            with self.subTest(template=template, secret=secret):
                config = self.http_config(url_template=template)
                before = {p: p.read_bytes() for p in self.home.rglob('*') if p.is_file()}
                stdout, stderr = io.StringIO(), io.StringIO()
                with patch.dict(os.environ, {'SYNTHETIC_HEADER': secret}), patch.object(
                        self.module, '_http_get', return_value=self.http_payload()) as stub:
                    with self.assertRaisesRegex(self.module.Refusal, 'secret_in_request'):
                        self.module.HttpJson(config, 5000000).search(profile['queries'][0]['text'], since=None, limit=100)
                    stub.assert_not_called()
                    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                        code = self.module.main(['scan', '--project', 'empirical', '--source', 'remote',
                                                 '--allow-network', '--home', str(self.home), '--as-of', EARLY])
                    stub.assert_not_called()
                self.assertEqual(code, 2)
                self.assertEqual(stdout.getvalue(), '')
                self.assertEqual(stderr.getvalue().strip(), 'secret_in_request')
                self.assertNotIn(secret, stdout.getvalue() + stderr.getvalue())
                self.assertEqual({p: p.read_bytes() for p in self.home.rglob('*') if p.is_file()}, before)

    def test_secret_in_a_later_request_is_refused_before_any_send(self):
        # Only the last query's request carries the header value; no earlier query may leave first.
        self.derive('empirical', '--add-query', 'Zqxsentinel later query', '--reason', 'Order test',
                    '--by-role', 'principal', '--by-family', 'reasoner')
        self.http_config()
        before = {p: p.read_bytes() for p in self.home.rglob('*') if p.is_file()}
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, {'SYNTHETIC_HEADER': 'Zqxsentinel'}), patch.object(
                self.module, '_http_get', return_value=self.http_payload()) as stub:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = self.module.main(['scan', '--project', 'empirical', '--source', 'remote',
                                         '--allow-network', '--home', str(self.home), '--as-of', EARLY])
            stub.assert_not_called()
        self.assertEqual((code, stdout.getvalue(), stderr.getvalue().strip()), (2, '', 'secret_in_request'))
        self.assertEqual({p: p.read_bytes() for p in self.home.rglob('*') if p.is_file()}, before)

    def test_utf8_bom_payloads_complete_in_both_adapters(self):
        self.derive()
        self.configure()
        path = self.input / 'empirical/recorded/payload.json'
        recorded_payload = b'\xef\xbb\xbf' + path.read_bytes()
        path.write_bytes(recorded_payload)
        with self.subTest(adapter='recorded'):
            record = self.scan()
            self.assertEqual(record['status'], 'complete')
            self.assertEqual(record['papers_seen'], 4)
            self.assertEqual(Path(record['queries'][0]['response']['path']).read_bytes(), recorded_payload)
        self.http_config()
        live_payload = b'\xef\xbb\xbf' + self.http_payload()
        with self.subTest(adapter='http_json'), patch.dict(
                os.environ, {'SYNTHETIC_HEADER': 'PRIVATE_HEADER_SENTINEL'}), patch.object(
                self.module, '_http_get', return_value=live_payload):
            record = self.in_process('scan', '--project', 'empirical', '--source', 'remote', '--allow-network')['scan']
            self.assertEqual(record['status'], 'complete')
            self.assertEqual(record['papers_seen'], 4)
            self.assertEqual(Path(record['queries'][0]['response']['path']).read_bytes(), live_payload)

    def test_http_payload_failures_and_secret_exception_redaction(self):
        self.derive()
        self.http_config()
        for payload, reason in [(b'x' * 5000001, 'response_too_large'),
                                (b'{broken', 'malformed_payload'),
                                (b'{"data":{"items":{}}}', 'malformed_payload'),
                                (b'{"echo":"PRIVATE_HEADER_SENTINEL"}', 'secret_in_response')]:
            with self.subTest(reason=reason), patch.dict(os.environ, {'SYNTHETIC_HEADER': 'PRIVATE_HEADER_SENTINEL'}), patch.object(self.module, '_http_get', return_value=payload):
                result = self.in_process('scan', '--project', 'empirical', '--source', 'remote', '--allow-network')
                self.assertEqual(result['scan']['status'], 'partial')
                self.assertTrue(all(q['status'] == 'failed:' + reason for q in result['scan']['queries']))
        with patch.dict(os.environ, {'SYNTHETIC_HEADER': 'PRIVATE_HEADER_SENTINEL'}), patch.object(self.module, '_http_get', side_effect=ValueError('PRIVATE_HEADER_SENTINEL')):
            result = self.in_process('scan', '--project', 'empirical', '--source', 'remote', '--allow-network')
            self.assertNotIn('PRIVATE_HEADER_SENTINEL', json.dumps(result))
        self.assertTrue(all(b'PRIVATE_HEADER_SENTINEL' not in p.read_bytes() for p in self.home.rglob('*') if p.is_file()))

    def assert_bad_live_payload_isolated(self, payload):
        self.derive('empirical', '--add-query', 'Third synthetic query', '--reason', 'Isolation control',
                    '--by-role', 'principal', '--by-family', 'reasoner')
        self.http_config()
        for stamp in (EARLY, NEXT):
            with patch.dict(os.environ, {'SYNTHETIC_HEADER': 'PRIVATE_HEADER_SENTINEL'}), patch.object(
                    self.module, '_http_get', side_effect=[self.http_payload(), payload, self.http_payload()]):
                result = self.in_process('scan', '--project', 'empirical', '--source', 'remote',
                                         '--allow-network', as_of=stamp)
            record = read(result['path'])
            self.assertEqual(record['status'], 'partial')
            self.assertEqual([q['status'] for q in record['queries']],
                             ['ok', 'failed:malformed_payload', 'ok'])
            self.assertEqual(record['papers_seen'], 4)
            self.assertEqual(record['queries'][2]['result_count'], 4)
            self.assertEqual(len(record['alert_ids']), 2 if stamp == EARLY else 0)
        self.assertEqual(len(self.alerts(as_of=NEXT)), 2)
        for row in self.alerts(as_of=NEXT):
            scan_id = row['alert']['scan_id']
            self.assertTrue((self.home / f'litwatch/empirical/scans/{scan_id}/scan.json').is_file())

    def test_deep_payload_keeps_scan_and_other_queries_without_duplicate_alerts(self):
        self.assert_bad_live_payload_isolated(b'[' * 1500 + b'0' + b']' * 1500)

    def test_surrogate_payload_keeps_scan_and_other_queries_without_duplicate_alerts(self):
        payload = json.loads(self.http_payload())
        payload['data']['items'][1]['record']['authors'] = ['\ud800']
        payload['data']['items'][1]['record']['doi'] = '10.0000/surrogate-control'
        self.assert_bad_live_payload_isolated(json.dumps(payload).encode())

    def test_json_bounds_apply_before_decoding_in_both_adapters(self):
        maximum = 5000000
        recorded = self.module.Recorded({'dir': str(self.input)}, maximum)
        remote = self.module.HttpJson(self.http_config(), maximum)
        for adapter in (recorded, remote):
            for payload, reason in [(b'[' * 1500 + b'0' + b']' * 1500, 'malformed_payload'),
                                    (b' ' * (maximum + 1), 'response_too_large')]:
                with self.subTest(adapter=type(adapter).__name__, reason=reason), patch.object(
                        self.module.json, 'loads', side_effect=AssertionError('decoder must not run')) as decoder:
                    with self.assertRaisesRegex(self.module.Refusal, reason):
                        adapter.parse(payload)
                    decoder.assert_not_called()
        # Structural characters and escaped quotes inside strings do not count toward depth.
        text = '["' * 100 + '\\' + '"' + ']' * 100
        payload = json.dumps([{'title': text}]).encode()
        self.assertEqual(recorded.parse(payload)[0]['title'], text)

    def test_paper_list_rejects_surrogates_in_every_string(self):
        paper = read(self.input / 'empirical/recorded/payload.json')[0]
        for field in self.module.PAPER_FIELDS:
            with self.subTest(field=field), self.assertRaisesRegex(self.module.Refusal, 'malformed_payload'):
                self.module.paper_list([{**paper, field: ['\udfff'] if field == 'authors' else '\udfff'}])

    def test_adapter_construction_and_unexpected_exceptions_are_query_failures(self):
        self.derive()
        self.configure()
        adapter = self.module.Recorded
        secret = 'PRIVATE_HEADER_SENTINEL'
        class SourceAbort(BaseException):
            pass

        for exception in (RuntimeError, MemoryError):
            with self.subTest(exception=exception.__name__), patch.dict(self.module.ADAPTERS, {'recorded': unittest.mock.Mock(
                    side_effect=[exception(secret), adapter({'dir': str(self.input / 'empirical/recorded')}, 5000000)])}):
                result = self.in_process('scan', '--project', 'empirical', '--source', 'fixture')
            self.assertEqual(read(result['path'])['queries'][0]['status'], 'failed:query_failed')
            self.assertEqual(result['scan']['queries'][1]['status'], 'ok')
            self.assertEqual(len(self.alerts()), 2)
            self.assertNotIn(secret, json.dumps(result))
        before = {p: p.read_bytes() for p in self.home.rglob('*') if p.is_file()}
        with patch.dict(self.module.ADAPTERS, {'recorded': unittest.mock.Mock(side_effect=SourceAbort(secret))}) as registry:
            with self.assertRaises(SourceAbort):
                self.in_process('scan', '--project', 'empirical', '--source', 'fixture')
            self.assertEqual(registry['recorded'].call_count, 1)
        self.assertEqual({p: p.read_bytes() for p in self.home.rglob('*') if p.is_file()}, before)

    def test_live_operator_abort_stops_queries_without_writing_staged_results(self):
        self.derive('empirical', '--add-query', 'Third synthetic query', '--reason', 'Abort control',
                    '--by-role', 'principal', '--by-family', 'reasoner')
        self.http_config()
        before = {p: p.read_bytes() for p in self.home.rglob('*') if p.is_file()}
        for exception in (KeyboardInterrupt, SystemExit):
            stdout, stderr = io.StringIO(), io.StringIO()
            with self.subTest(exception=exception.__name__), patch.dict(
                    os.environ, {'SYNTHETIC_HEADER': 'PRIVATE_HEADER_SENTINEL'}), patch.object(
                    self.module, '_http_get', side_effect=[self.http_payload(), exception(), self.http_payload()]) as stub:
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr), self.assertRaises(exception):
                    self.module.main(['scan', '--project', 'empirical', '--source', 'remote', '--allow-network',
                                      '--home', str(self.home), '--as-of', EARLY])
                self.assertEqual(stub.call_count, 2)
                self.assertEqual(stdout.getvalue() + stderr.getvalue(), '')
                self.assertEqual({p: p.read_bytes() for p in self.home.rglob('*') if p.is_file()}, before)

    def test_serialization_precedes_every_scan_write(self):
        self.derive()
        self.configure()
        canonical = self.module.canonical
        writes = []
        original = self.module.Store.write

        def capture(store, relative, data):
            writes.append(relative)
            return original(store, relative, data)

        def reject_alert(value):
            if isinstance(value, dict) and value.get('schema_version') == 'research_swarm.litwatch_alert.v1':
                self.assertEqual(writes, [])
                raise UnicodeError('synthetic serialization failure')
            return canonical(value)

        with patch.object(self.module, 'canonical', side_effect=reject_alert), patch.object(
                self.module.Store, 'write', new=capture):
            result = self.in_process('scan', '--project', 'empirical', '--source', 'fixture')
        self.assertEqual(read(result['path'])['status'], 'partial')
        self.assertTrue(all(q['status'] == 'failed:serialization_failed' for q in result['scan']['queries']))
        self.assertEqual(self.alerts(), [])
        self.assertFalse((self.home / 'litwatch/empirical/seen.jsonl').exists())
        self.assertEqual(writes[-1], 'empirical/scans/' + result['scan']['scan_id'] + '/scan.json')
        self.assertEqual(len(self.scan(as_of=NEXT)['alert_ids']), 2)

    def test_failed_request_and_source_configuration_are_recorded_without_secrets(self):
        self.derive()
        config = self.http_config()
        config_path = self.home / 'litwatch/sources.json'
        with patch.dict(os.environ, {'SYNTHETIC_HEADER': 'PRIVATE_HEADER_SENTINEL'}), patch.object(
                self.module, '_http_get', side_effect=RuntimeError('PRIVATE_HEADER_SENTINEL')):
            record = self.in_process('scan', '--project', 'empirical', '--source', 'remote',
                                     '--allow-network', '--since', '2026-01-01', '--limit', '7')['scan']
        self.assertEqual(record['sources_config']['sha256'], digest(config_path))
        self.assertEqual(record['source_configurations'], [{'id': 'remote', 'adapter': 'http_json', 'config': config}])
        for query in record['queries']:
            self.assertEqual(query['request'], {'adapter': 'http_json', 'method': 'GET',
                'url': config['url_template'].format(query=self.module.quote_query(query['text']),
                                                   since='2026-01-01', limit=7)})
        self.assertTrue(all(b'PRIVATE_HEADER_SENTINEL' not in p.read_bytes() for p in self.home.rglob('*') if p.is_file()))

    def test_preliminary_dismissal_keeps_collision_open_in_alerts_and_facts(self):
        self.derive()
        self.configure()
        self.scan()
        alert_id = next(r['alert']['alert_id'] for r in self.alerts() if r['alert']['level'] == 'collision')
        self.cli('adjudicate', '--alert', alert_id, '--verdict', 'not_relevant', '--reason', 'Proposed dismissal',
                 '--by-role', 'worker', '--by-family', 'breadth')
        selected = self.cli('alerts', '--project', 'empirical', '--status', 'open')
        row = next(r for r in selected if r['alert']['alert_id'] == alert_id)
        self.assertIsNone(row['adjudication'])
        self.assertEqual(row['preliminary_adjudications'][-1]['verdict'], 'not_relevant')
        value = self.cli('facts', '--project', 'empirical')['snapshot']['facts'][0]['value']
        self.assertIn(alert_id, value['open_by_level']['collision'])
        self.assertEqual([r['alert_id'] for r in value['preliminary_dismissals']], [alert_id])

    def test_preliminary_overlap_is_listed_in_facts_while_collision_stays_open(self):
        self.derive()
        self.configure()
        self.scan()
        alert_id = next(r['alert']['alert_id'] for r in self.alerts() if r['alert']['level'] == 'collision')
        proposal = self.cli('adjudicate', '--alert', alert_id, '--verdict', 'overlaps_contribution',
                            '--reason', 'Proposed overlap', '--by-role', 'worker', '--by-family', 'breadth', as_of=NEXT)
        row = next(r for r in self.alerts(as_of=NEXT) if r['alert']['alert_id'] == alert_id)
        self.assertEqual(row['status'], 'open')
        self.assertIsNone(row['adjudication'])
        value = self.cli('facts', '--project', 'empirical', as_of=NEXT)['snapshot']['facts'][0]['value']
        self.assertEqual(value['preliminary_overlaps'], [proposal])
        self.assertIn(alert_id, value['open_by_level']['collision'])
        self.assertEqual(value['overlaps_contribution'], [])
        self.assertEqual(self.cli('facts', '--project', 'empirical')['snapshot']['facts'][0]['value']['preliminary_overlaps'], [])

    def test_preliminary_entry_never_supersedes_principal_overlap(self):
        self.derive()
        self.configure()
        self.scan()
        alert_id = next(r['alert']['alert_id'] for r in self.alerts() if r['alert']['level'] == 'collision')
        self.cli('adjudicate', '--alert', alert_id, '--verdict', 'overlaps_contribution', '--reason', 'Principal decision',
                 '--by-role', 'principal', '--by-family', 'reasoner')
        self.cli('adjudicate', '--alert', alert_id, '--verdict', 'not_relevant', '--reason', 'Later preliminary view',
                 '--by-role', 'worker', '--by-family', 'breadth', as_of=NEXT)
        row = next(r for r in self.alerts(as_of=NEXT) if r['alert']['alert_id'] == alert_id)
        self.assertEqual(row['adjudication']['verdict'], 'overlaps_contribution')
        self.assertEqual(row['preliminary_adjudications'][-1]['verdict'], 'not_relevant')
        value = self.cli('facts', '--project', 'empirical', as_of=NEXT)['snapshot']['facts'][0]['value']
        self.assertEqual(value['overlaps_contribution'], [{'alert_id': alert_id, 'preliminary': False}])
        self.assertEqual([r['alert_id'] for r in value['preliminary_dismissals']], [alert_id])

    def test_new_profile_resets_due_and_collision_fact(self):
        self.derive()
        self.configure()
        self.scan()
        self.derive('empirical', '--add-query', 'New synthetic query', '--reason', 'New watch',
                    '--by-role', 'principal', '--by-family', 'reasoner', as_of=NEXT)
        due = self.cli('due', '--json', as_of=NEXT)[0]
        self.assertTrue(due['due'])
        self.assertIsNone(due['last_complete_scan'])
        self.assertEqual(due['next_due'], NEXT)
        fact = self.cli('facts', '--project', 'empirical', as_of=NEXT)['snapshot']['facts'][0]
        self.assertEqual((fact['status'], fact['reason']), ('unknown', 'profile_not_yet_scanned'))

    def test_multiple_profiles_without_complete_scan_keep_no_complete_scan_reason(self):
        self.configure()
        write(self.input / 'empirical/recorded/index.json', {})
        for project in ('never', 'partial'):
            self.derive(project=project)
            if project == 'partial':
                self.assertEqual(self.scan(project)['status'], 'partial')
            self.derive(project=project, as_of=NEXT)
            fact = self.cli('facts', '--project', project, as_of=NEXT)['snapshot']['facts'][0]
            self.assertEqual((fact['status'], fact['reason'], fact['value']), ('unknown', 'no_complete_scan', None))

    def test_earlier_profile_complete_scan_counts_only_at_as_of_time(self):
        self.derive()
        self.configure()
        self.scan(as_of=LATE)
        self.derive(as_of=NEXT)
        for stamp, reason in ((NEXT, 'no_complete_scan'), (LATE, 'profile_not_yet_scanned')):
            with self.subTest(as_of=stamp):
                fact = self.cli('facts', '--project', 'empirical', as_of=stamp)['snapshot']['facts'][0]
                self.assertEqual((fact['status'], fact['reason'], fact['value']), ('unknown', reason, None))

    def test_new_profile_reclassifies_seen_papers_and_resurfaces_once_even_after_partial(self):
        first = self.derive()
        self.configure()
        self.scan()
        first_alerts = self.alerts()
        # Change the actual claim: a former collision becomes near and the former near becomes collision.
        memo_path = self.input / 'empirical/memo.json'
        memo = read(memo_path)
        memo['question'] = memo['central_claim'] = 'Velora talven patterns elsewhere further another'
        write(memo_path, memo)
        second = self.derive('empirical', '--add-query', 'Missing synthetic query', '--reason', 'Partial control',
                             '--by-role', 'principal', '--by-family', 'reasoner', unlocked=True, as_of=NEXT)
        self.assertNotEqual(first['path'], second['path'])
        payload_path = self.input / 'empirical/recorded/payload.json'
        payload = read(payload_path)
        payload[0]['title'] = 'Reveal neral'
        payload[0]['abstract'] = 'Velora patterns drift'
        write(payload_path, payload)
        index_path = self.input / 'empirical/recorded/index.json'
        write(index_path, {q['text']: 'payload.json' for q in second['profile']['queries'][:2]})
        scan = self.scan(as_of=NEXT)
        self.assertEqual(scan['status'], 'partial')
        self.assertEqual(len(scan['alert_ids']), 2)
        rows = [r['alert'] for r in self.alerts(as_of=NEXT) if r['alert']['alert_id'] in scan['alert_ids']]
        self.assertTrue(all(r['resurfaced_under_new_profile'] for r in rows))
        self.assertEqual({r['level'] for r in rows}, {'collision', 'near'})
        self.assertEqual({r['paper']['key'] for r in rows}, {r['alert']['paper']['key'] for r in first_alerts})
        self.assertEqual(self.scan(as_of=NEXT)['alert_ids'], [])
        index = read(index_path)
        index['Missing synthetic query'] = 'payload.json'
        write(index_path, index)
        self.assertEqual(self.scan(as_of=NEXT)['status'], 'complete')
        self.assertEqual(len(self.alerts(as_of=NEXT)), 4)
        self.assertFalse(self.cli('due', '--json', as_of=NEXT)[0]['due'])

    def test_empty_known_identities_are_skipped_and_never_suppress_alerts(self):
        corpus_path = self.input / 'empirical/corpus.json'
        corpus = read(corpus_path)
        corpus['entries'].append({'title': 'the --- xy', 'citekey': '', 'doi': '  '})
        write(corpus_path, corpus)
        profile = self.derive()['profile']
        self.configure()
        self.assertEqual(len(self.scan()['alert_ids']), 2)
        self.assertTrue(all('' not in identities for identities in profile['known'].values()))
        self.assertEqual(profile['skipped_empty_identities']['titles'], 1)
        self.assertEqual(profile['skipped_empty_identities']['keys'], 1)
        self.assertGreaterEqual(profile['skipped_empty_identities']['dois'], 1)
        # Old profiles may already contain empty values; classification must still guard them.
        profile['known'] = {'titles': [''], 'keys': ['', '  '], 'dois': ['']}
        paper = {'title': 'the -- xy', 'doi': None, 'key': ''}
        _, stopwords = self.module.verify_manifest()
        self.assertEqual(self.module.classify(paper, profile, stopwords, set())[1], 'new')

    def test_lock_binds_chosen_candidate_and_records_opaque_limit(self):
        directory = self.input / 'empirical'
        chosen = write(directory / 'different-stem.json', {**read(directory / 'memo.json'), 'id': 'chosen'})
        rejected = write(directory / 'rejected.json', {**read(directory / 'memo.json'), 'id': 'rejected'})
        lock = write(directory / 'choice-lock.json', {'chosen_candidate': 'chosen', 'sha256': {
            'candidates/different-stem.json': digest(chosen), 'candidates/rejected.json': digest(rejected)}})
        self.assertEqual(self.cli('derive', '--project', 'rejected', '--memo', rejected, '--lock', lock, code=2),
                         'memo_not_chosen_design')
        profile = self.cli('derive', '--project', 'chosen', '--memo', chosen, '--lock', lock)['profile']
        self.assertEqual(profile['lock_binding'], 'chosen_candidate')
        self.assertEqual(profile['basis'], 'design_locked')
        write(lock, {'chosen_candidate': 'chosen', 'sha256': {'decision.md': digest(chosen)}})
        self.assertEqual(self.cli('derive', '--project', 'chosen', '--memo', chosen, '--lock', lock, code=2),
                         'memo_not_chosen_design')
        self.assertEqual(self.derive()['profile']['lock_binding'], 'memo_listed_in_lock')

    def test_network_confinement_rejects_nested_and_conditional_references(self):
        source = (ROOT / 'scripts/litwatch.py').read_text()
        mutations = [
            '\nif True:\n    import socket\n',
            '\ntry:\n    import http.client\nexcept ImportError:\n    pass\n',
            '\nasync def hidden():\n    import socket\n    socket.socket()\n',
            '\ndef hidden():\n    from urllib.request import urlopen as fetch\n    fetch("x")\n',
        ]
        nested = source.replace('def _http_get(url, *, headers, timeout, maximum):',
            'def _http_get(url, *, headers, timeout, maximum):\n'
            '    def hidden():\n        import socket\n        socket.socket()')
        for mutated in [source + extra for extra in mutations] + [nested]:
            with self.subTest(mutation=mutated[-120:]), patch.object(Path, 'read_text', return_value=mutated):
                with self.assertRaises(AssertionError):
                    self.test_network_confinement_ast()

    def test_adjudications_append_supersede_all_verdicts_and_facts(self):
        self.derive()
        self.configure()
        self.scan()
        alert_id = self.alerts()[0]['alert']['alert_id']
        journal = self.home / 'litwatch/adjudications.jsonl'
        before = b''
        for index, verdict in enumerate(self.module.VERDICTS):
            row = self.cli('adjudicate', '--alert', alert_id, '--verdict', verdict, '--reason', 'Synthetic judgment',
                           '--by-role', 'principal', '--by-family', 'reasoner')
            self.assertFalse(row['preliminary'])
            self.assertTrue(journal.read_bytes().startswith(before))
            before = journal.read_bytes()
            selected = self.cli('alerts', '--project', 'empirical', '--status', 'adjudicated')
            self.assertEqual(selected[0]['adjudication']['verdict'], verdict)
        self.cli('adjudicate', '--alert', alert_id, '--verdict', 'overlaps_contribution', '--reason', 'Needs Principal',
                 '--by-role', 'worker', '--by-family', 'breadth', as_of=NEXT)
        self.assertEqual(len(journal.read_bytes().splitlines()), 4)
        self.assertEqual(len(self.cli('alerts', '--project', 'empirical', '--status', 'open')), 1)
        facts = self.cli('facts', '--project', 'empirical', as_of=NEXT)['snapshot']['facts'][0]
        self.assertEqual(facts['value']['overlaps_contribution'], [])
        selected = next(r for r in self.alerts(as_of=NEXT) if r['alert']['alert_id'] == alert_id)
        self.assertEqual(selected['adjudication']['verdict'], 'not_relevant')
        self.assertEqual(selected['preliminary_adjudications'][-1]['verdict'], 'overlaps_contribution')
        earlier = self.cli('facts', '--project', 'empirical')['snapshot']['facts'][0]
        self.assertEqual(earlier['value']['overlaps_contribution'], [])

    def test_home_refusals_and_environment_selection(self):
        self.assertEqual(self.cli('due', home=False, code=2), 'portfolio_home_not_configured')
        self.assertEqual(self.cli('due', '--home', self.temp / 'missing', home=False, code=2), 'portfolio_home_missing')
        inside = self.checkout / 'private'
        inside.mkdir(mode=0o700)
        self.assertEqual(self.cli('due', '--home', inside, home=False, code=2), 'portfolio_home_in_git_worktree')
        inside.rmdir()
        for mode in (0o710, 0o701):
            self.home.chmod(mode)
            self.assertEqual(self.cli('due', code=2), 'portfolio_home_permissions')
        self.home.chmod(0o700)
        link = self.temp / 'link'
        link.symlink_to(self.home, target_is_directory=True)
        self.assertEqual(self.cli('due', home=False, env={'SWARM_PORTFOLIO_HOME': str(link)}), [])

    def test_store_symlink_cannot_escape(self):
        outside = self.temp / 'outside'
        outside.mkdir(mode=0o700)
        (self.home / 'litwatch').symlink_to(outside, target_is_directory=True)
        self.assertEqual(self.cli('due', code=2), 'unsafe_store_path')
        self.assertEqual(list(outside.iterdir()), [])
        (self.home / 'litwatch').unlink()

    def test_manifest_tampering_refuses_every_command(self):
        commands = [('derive', '--project', 'aa', '--memo', 'unused', '--unlocked'), ('sources', '--check'),
                    ('scan', '--project', 'aa', '--source', 'fixture'), ('alerts', '--project', 'aa'),
                    ('adjudicate', '--alert', 'unused', '--verdict', 'not_relevant', '--reason', 'x', '--by-role', 'principal', '--by-family', 'reasoner'),
                    ('due',), ('facts', '--project', 'aa')]
        for name in ('policy.json', 'stopwords.txt'):
            path = self.checkout / 'contracts/litwatch' / name
            original = path.read_bytes()
            try:
                path.write_bytes(original + b'\n')
                for command in commands:
                    with self.subTest(file=name, command=command[0]):
                        self.assertEqual(self.cli(*command, code=2), 'manifest_mismatch:' + name)
            finally:
                path.write_bytes(original)

    def test_text_rule_unicode_and_first_occurrence_ties(self):
        _, stopwords = self.module.verify_manifest()
        self.assertEqual(self.module.terms('ＴＡＬＶＥＮ_Alpha—beta 42 ééé the AND xy', stopwords),
                         ['talven', 'alpha', 'beta', 'ééé'])
        memo_path = self.input / 'empirical/memo.json'
        memo = read(memo_path)
        memo.update(title='Zulu alpha', question='Beta alpha', central_claim='Beta zulu gamma')
        write(memo_path, memo)
        profile = self.derive(unlocked=True)['profile']
        self.assertEqual(profile['queries'][1]['text'], 'zulu alpha beta gamma')

    def test_closest_work_and_normalized_title_are_known(self):
        payload = read(self.input / 'empirical/recorded/payload.json')
        payload[0]['key'] = 'prior-b'
        payload[1]['title'] = 'PRIOR---Velora talven patterns'
        write(self.input / 'empirical/recorded/payload.json', payload)
        self.derive()
        self.configure()
        self.assertEqual(self.scan()['alert_ids'], [])

    def test_alert_ids_are_unique_across_projects_and_facts_append_only(self):
        self.derive(project='first')
        self.derive(project='second')
        self.configure()
        first, second = self.scan('first'), self.scan('second')
        self.assertFalse(set(first['alert_ids']) & set(second['alert_ids']))
        snapshot = self.cli('facts', '--project', 'first')
        original = Path(snapshot['path']).read_bytes()
        second_snapshot = self.cli('facts', '--project', 'first')
        self.assertNotEqual(snapshot['path'], second_snapshot['path'])
        self.assertEqual(second_snapshot['snapshot']['as_of'], EARLY)
        self.assertEqual(Path(snapshot['path']).read_bytes(), original)

    def test_known_identity_across_sources_and_safe_response_names(self):
        self.derive()
        second = self.temp / 'other-recording'
        shutil.copytree(self.input / 'empirical/recorded', second)
        payload = read(second / 'payload.json')
        payload[0]['key'] = 'prior-b'
        write(second / 'payload.json', payload)
        self.configure([{'id': 'first', 'adapter': 'recorded', 'config': {'dir': str(self.input / 'empirical/recorded')}},
                        {'id': '../second', 'adapter': 'recorded', 'config': {'dir': str(second)}}])
        result = self.cli('scan', '--project', 'empirical', '--source', 'first', '--source', '../second')['scan']
        alerts = self.alerts()
        self.assertEqual([r['alert']['level'] for r in alerts], ['near'])
        self.assertEqual(len(result['known_overlap']), 8)
        for query in result['queries']:
            self.assertTrue(Path(query['response']['path']).is_relative_to(self.home / 'litwatch'))

    def test_valid_project_names_do_not_collide_with_fact_directories(self):
        for project in ('facts', 'profiles', 'alerts'):
            self.derive(project=project)
            self.cli('facts', '--project', project)
        self.configure()
        for project in ('facts', 'profiles', 'alerts'):
            self.assertEqual(self.scan(project)['status'], 'complete')
            self.assertEqual(len(self.alerts(project)), 2)
        self.assertEqual([row['project_id'] for row in self.cli('due', '--json')], ['alerts', 'facts', 'profiles'])

    def test_adjudication_accepts_project_underscores(self):
        self.derive(project='other_project')
        self.configure()
        alert_id = self.scan('other_project')['alert_ids'][0]
        row = self.cli('adjudicate', '--alert', alert_id, '--verdict', 'not_relevant',
                       '--reason', 'Synthetic judgment', '--by-role', 'principal', '--by-family', 'reasoner')
        self.assertEqual(row['project_id'], 'other_project')

    def test_network_confinement_ast(self):
        tree = ast.parse((ROOT / 'scripts/litwatch.py').read_text())
        network = {'urllib', 'http', 'socket', 'requests', 'httpx', 'aiohttp', 'ftplib'}
        aliases = set(network)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                aliases.update(a.asname or a.name.split('.')[0] for a in node.names
                               if a.name.split('.')[0] in network)
            elif isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] in network:
                aliases.update(a.asname or a.name for a in node.names)
        owners = []

        def visit(node, owner='<module>'):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                # Defaults, annotations and decorators execute in the enclosing scope.
                body = node.body if isinstance(node.body, list) else [node.body]
                for child in ast.iter_child_nodes(node):
                    visit(child, getattr(node, 'name', '<lambda>') if child in body else owner)
                return
            if isinstance(node, ast.Name) and node.id in aliases:
                owners.append(owner)
            if isinstance(node, ast.Import) and any(a.name.split('.')[0] in network for a in node.names):
                owners.append(owner)
            if isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] in network:
                owners.append(owner)
            for child in ast.iter_child_nodes(node):
                visit(child, owner)

        visit(tree)
        self.assertEqual(set(owners), {'_http_get'})

    def test_portable_samples_have_matching_schemas_and_hashes(self):
        for kind in ('profile', 'scan', 'alert'):
            self.assert_schema(read(FIXTURES / f'sample_{kind}.json'),
                               read(ROOT / f'contracts/schemas/litwatch_{kind}_v1.json'))
        scan = read(FIXTURES / 'sample_scan.json')
        alert = read(FIXTURES / 'sample_alert.json')
        self.assertEqual(scan['profile']['sha256'], digest(FIXTURES / 'sample_profile.json'))
        self.assertEqual(alert['profile'], scan['profile'])
        self.assertEqual(scan['sources_config']['sha256'], digest(FIXTURES / 'sample_sources.json'))
        self.assertEqual(scan['source_configurations'], read(FIXTURES / 'sample_sources.json'))
        for query in scan['queries']:
            path = query['response']['path'].replace('@HOME@/litwatch/empirical/scans/' + scan['scan_id'] + '/responses/', '')
            self.assertRegex(path, r'^q\d{3}-s\d{3}\.bin$')
            self.assertEqual(query['response']['sha256'], digest(FIXTURES / 'empirical/recorded/payload.json'))
        self.assertEqual(alert['evidence']['response']['sha256'], scan['queries'][0]['response']['sha256'])


if __name__ == '__main__':
    unittest.main()
